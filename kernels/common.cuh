// Helpers shared by the decode and prompt kernels.
#pragma once
#include <cstdint>
#include <cuda_fp16.h>

constexpr int WARP = 32;
constexpr int THREADS = 256;  // all kernels use 256-thread blocks
constexpr int WARPS = THREADS / WARP;
constexpr uint32_t FULL = 0xffffffffu;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v, int width) {
    for (int o = width / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(FULL, v, o));
    return v;
}

// Sum over the block. `tmp` is shared memory with one float per warp.
__device__ __forceinline__ float block_sum(float v, float* tmp) {
    v = warp_sum(v);
    if (threadIdx.x % WARP == 0) tmp[threadIdx.x / WARP] = v;
    __syncthreads();
    const int lane = threadIdx.x % WARP;
    return warp_sum(lane < WARPS ? tmp[lane] : 0.0f);
}

__device__ __forceinline__ int32_t quant(float x, float inv) { return (int32_t)rintf(x * inv); }

__device__ __forceinline__ uint32_t pack(float4 v, float inv) {
    return (quant(v.x, inv) & 0xff) | (quant(v.y, inv) & 0xff) << 8 |
           (quant(v.z, inv) & 0xff) << 16 | (uint32_t)quant(v.w, inv) << 24;
}

// RMS-normalizes h and quantizes it. Thread t owns values 4t..4t+3 of each 1024-value chunk, so
// 8 neighbouring lanes hold one 32-value quantization group. d must be a multiple of 32.
__device__ __forceinline__ void norm_quant(const float4* h, const float4* weight, uint32_t d,
                                           float eps, uint32_t* xq, float* xs, float* tmp) {
    const uint32_t t = threadIdx.x, n = d / 4;
    float ss = 0.0f;
    for (uint32_t i = t; i < n; i += THREADS) {
        const float4 v = h[i];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv_rms = 1.0f / sqrtf(block_sum(ss, tmp) / d + eps);
    for (uint32_t c = 0; c < n; c += THREADS) {
        // All lanes take part in the shuffles; those past the end store nothing.
        const uint32_t i = c + t;
        const bool in = i < n;
        const float4 zero = {}, v = in ? h[i] : zero, w = in ? weight[i] : zero;
        const float4 x = make_float4(v.x * inv_rms * w.x, v.y * inv_rms * w.y,
                                     v.z * inv_rms * w.z, v.w * inv_rms * w.w);
        const float m = warp_max(
            fmaxf(fmaxf(fabsf(x.x), fabsf(x.y)), fmaxf(fabsf(x.z), fabsf(x.w))), 8);
        const float scale = m / 127.0f;
        if (!in) continue;
        xq[i] = pack(x, m > 0.0f ? 1.0f / scale : 0.0f);
        if (t % 8 == 0) xs[i / 8] = scale;
    }
}

// Sums N values over each group of WIDTH lanes with few shuffles. Result j ends up on the lanes
// whose low bits are j.
// A recursion instead of a loop, because nvcc does not unroll the loop for N = 16 and then selects
// registers at run time.
template <int N, int WIDTH = WARP, int DISTANCE = 1>
__device__ __forceinline__ float warp_sums(float* v) {
    if constexpr (N == 1) {
        float r = v[0];
#pragma unroll
        for (int o = DISTANCE; o < WIDTH; o *= 2) r += __shfl_xor_sync(FULL, r, o);
        return r;
    } else {
        const bool hi = threadIdx.x & DISTANCE;
#pragma unroll
        for (int i = 0; i < N / 2; ++i) {
            const float keep = hi ? v[2 * i + 1] : v[2 * i], send = hi ? v[2 * i] : v[2 * i + 1];
            v[i] = keep + __shfl_xor_sync(FULL, send, DISTANCE);
        }
        return warp_sums<N / 2, WIDTH, DISTANCE * 2>(v);
    }
}
