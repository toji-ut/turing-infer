// Kernels of a decode step for GPUs with dp4a and no tensor cores. See docs/architecture.md.
//
// Every matrix kernel absorbs the small operations around it (RMS norm, activation quantization,
// SwiGLU, residual add), because on TU116 a separate small kernel costs 2-3 us.
//
// Activations are quantized like llama.cpp's Q8_1: per 32 values, scale = max|x| / 127.
#pragma once
#include "format.cuh"

constexpr int MAX_EMBD = 4096;

// h = embedding[token]
extern "C" __global__ void embed(const int8_t* w, const __half* ws, const uint32_t* token, float* h,
                                 uint32_t d) {
    const uint32_t i = blockIdx.x * THREADS + threadIdx.x;
    if (i >= d) return;
    h[i] = row_value(w, ws, *token, i, d);
}

// y = W * quant(norm(h)). Used for the merged q, k, v projection.
extern "C" __global__ void gemv_norm(const int4* __restrict__ w, const __half* __restrict__ ws,
                                     const float4* __restrict__ h, const float4* __restrict__ norm,
                                     float* __restrict__ y, uint32_t rows, uint32_t cols, float eps,
                                     uint32_t rows_per_warp) {
    __shared__ int4 xq[MAX_EMBD / 16];
    __shared__ float xs[MAX_EMBD / 32];
    __shared__ float tmp[WARPS];
    norm_quant(h, norm, cols, eps, (uint32_t*)xq, xs, tmp);
    __syncthreads();
    const uint32_t first = (blockIdx.x * WARPS + threadIdx.x / WARP) * rows_per_warp;
    for (uint32_t r = first; r < min(first + rows_per_warp, rows); ++r) {
        const float v = row_dot(w, ws, xq, xs, r, cols);
        if (threadIdx.x % WARP == 0) y[r] = v;
    }
}

// h += W * x, with x already quantized.
extern "C" __global__ void gemv_residual(const int4* __restrict__ w, const __half* __restrict__ ws,
                                         const int4* __restrict__ xq, const float* __restrict__ xs,
                                         float* __restrict__ h, uint32_t rows, uint32_t cols,
                                         uint32_t rows_per_warp) {
    const uint32_t first = (blockIdx.x * WARPS + threadIdx.x / WARP) * rows_per_warp;
    for (uint32_t r = first; r < min(first + rows_per_warp, rows); ++r) {
        const float v = row_dot(w, ws, xq, xs, r, cols);
        if (threadIdx.x % WARP == 0) h[r] += v;
    }
}

// m = quant(silu(gate * x) * (up * x)) with x = quant(norm(h)). Each block makes one 32-value
// group of m. `w` holds the gate rows followed by the up rows.
extern "C" __global__ void gemv_swiglu(const int4* __restrict__ w, const __half* __restrict__ ws,
                                       const float4* __restrict__ h,
                                       const float4* __restrict__ norm, int8_t* __restrict__ mq,
                                       float* __restrict__ ms, uint32_t ff, uint32_t cols,
                                       float eps) {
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
        const float g = row_dot(w, ws, xq, xs, base + i, cols);
        const float u = row_dot(w, ws, xq, xs, ff + base + i, cols);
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

// Final norm, written to global memory because the output matrix needs many blocks.
extern "C" __global__ void final_norm(const float4* __restrict__ h, const float4* __restrict__ norm,
                                      uint32_t* __restrict__ xq, float* __restrict__ xs, uint32_t d,
                                      float eps) {
    __shared__ float tmp[WARPS];
    norm_quant(h, norm, d, eps, xq, xs, tmp);
}

// logits = W * x, also folding the running maximum into `best` as (ordered value, ~token).
extern "C" __global__ void lm_head(const int4* __restrict__ w, const __half* __restrict__ ws,
                                   const int4* __restrict__ xq, const float* __restrict__ xs,
                                   float* __restrict__ logits, unsigned long long* __restrict__ best,
                                   uint32_t rows, uint32_t cols, uint32_t rows_per_warp) {
    __shared__ unsigned long long local[WARPS];
    const uint32_t warp = threadIdx.x / WARP;
    const uint32_t first = (blockIdx.x * WARPS + warp) * rows_per_warp;
    unsigned long long top = 0;
    for (uint32_t r = first; r < min(first + rows_per_warp, rows); ++r) {
        const float v = row_dot(w, ws, xq, xs, r, cols);
        if (threadIdx.x % WARP == 0) logits[r] = v;
        const int32_t bits = __float_as_int(v);
        const uint32_t key = bits < 0 ? ~(uint32_t)bits : (uint32_t)bits | 0x80000000u;
        top = max(top, (unsigned long long)key << 32 | (uint32_t)~r);
    }
    if (threadIdx.x % WARP == 0) local[warp] = top;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < WARPS; ++i) top = max(top, local[i]);
        atomicMax(best, top);
    }
}

// Selects the greedy token, records it and moves to the next position.
extern "C" __global__ void advance(uint32_t* token, uint32_t* pos, uint32_t* history,
                                   unsigned long long* best) {
    if (threadIdx.x != 0) return;
    const uint32_t next = ~(uint32_t)*best;
    history[*pos] = next;
    *token = next;
    *pos += 1;
    *best = 0;
}
