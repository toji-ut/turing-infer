// variants: FORMAT=8,80
// Variants of the decode step for the ablation study (E8 in docs/experiments.md). They compute the
// same values as decode.cuh with less fusion. The engine never uses them by default.
#include "decode.cuh"

// y = W * x, with x already quantized.
extern "C" __global__ void gemv(const int4* __restrict__ w, const __half* __restrict__ ws,
                                const int4* __restrict__ xq, const float* __restrict__ xs,
                                float* __restrict__ y, uint32_t rows, uint32_t cols,
                                uint32_t rows_per_warp) {
    const uint32_t first = (blockIdx.x * WARPS + threadIdx.x / WARP) * rows_per_warp;
    for (uint32_t r = first; r < min(first + rows_per_warp, rows); ++r) {
        const float v = row_dot(w, ws, xq, xs, r, cols);
        if (threadIdx.x % WARP == 0) y[r] = v;
    }
}

// m = quant(silu(gate) * (up * quant(norm(h)))), with the gate values already computed.
extern "C" __global__ void gemv_up(const int4* __restrict__ w, const __half* __restrict__ ws,
                                   const float4* __restrict__ h, const float4* __restrict__ norm,
                                   const float* __restrict__ gate, int8_t* __restrict__ mq,
                                   float* __restrict__ ms, uint32_t cols, float eps) {
    __shared__ int4 xq[MAX_EMBD / 16];
    __shared__ float xs[MAX_EMBD / 32];
    __shared__ float tmp[WARP];
    norm_quant(h, norm, cols, eps, (uint32_t*)xq, xs, tmp);
    __syncthreads();
    constexpr int PER_WARP = WARP / WARPS;
    const int warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const uint32_t base = blockIdx.x * WARP;
    for (int j = 0; j < PER_WARP; ++j) {
        const int i = warp * PER_WARP + j;
        const float u = row_dot(w, ws, xq, xs, base + i, cols);
        const float g = gate[base + i];
        if (lane == 0) tmp[i] = g / (1.0f + expf(-g)) * u;
    }
    __syncthreads();
    if (warp == 0) {
        const float m = warp_max(fabsf(tmp[lane]), WARP);
        const float scale = m / 127.0f;
        mq[base + lane] = (int8_t)quant(tmp[lane], m > 0.0f ? 1.0f / scale : 0.0f);
        if (lane == 0) ms[blockIdx.x] = scale;
    }
}

// x = norm(h), one block.
extern "C" __global__ void norm_only(const float4* __restrict__ h, const float4* __restrict__ weight,
                                     float4* __restrict__ x, uint32_t d, float eps) {
    __shared__ float tmp[WARPS];
    const int t = threadIdx.x;
    float ss = 0.0f;
    for (uint32_t c = 0; c < d / 1024; ++c) {
        const float4 v = h[c * THREADS + t];
        ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    const float inv = 1.0f / sqrtf(block_sum(ss, tmp) / d + eps);
    for (uint32_t c = 0; c < d / 1024; ++c) {
        const float4 v = h[c * THREADS + t], w = weight[c * THREADS + t];
        x[c * THREADS + t] =
            make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    }
}

extern "C" __global__ void quant_only(const float* __restrict__ x, int8_t* __restrict__ q,
                                      float* __restrict__ s, uint32_t d) {
    const uint32_t i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= d) return;
    const float m = warp_max(fabsf(x[i]), WARP), scale = m / 127.0f;
    q[i] = (int8_t)quant(x[i], m > 0.0f ? 1.0f / scale : 0.0f);
    if (threadIdx.x % WARP == 0) s[i / 32] = scale;
}

// m = silu(gate) * up, with `gu` holding the gate values followed by the up values.
extern "C" __global__ void swiglu_only(const float* __restrict__ gu, float* __restrict__ m,
                                       uint32_t ff) {
    const uint32_t i = blockIdx.x * THREADS + threadIdx.x;
    if (i < ff) m[i] = gu[i] / (1.0f + expf(-gu[i])) * gu[ff + i];
}

extern "C" __global__ void add_only(float* __restrict__ h, const float* __restrict__ y, uint32_t d) {
    const uint32_t i = blockIdx.x * THREADS + threadIdx.x;
    if (i < d) h[i] += y[i];
}
