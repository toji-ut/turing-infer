// variants: FORMAT=8,4,6
// Prompt processing: the same arithmetic as decode.cuh for many tokens at once.
// All per-token buffers are [token][...].
#include "gemm.cuh"

extern "C" __global__ void embed_batch(const int8_t* w, const __half* ws, const uint32_t* tokens,
                                       float* h, uint32_t d) {
    for (uint32_t i = threadIdx.x; i < d; i += THREADS) {
        h[(size_t)blockIdx.x * d + i] = row_value(w, ws, tokens[blockIdx.x], i, d);
    }
}

// One block per token.
extern "C" __global__ void norm_batch(const float4* __restrict__ h, const float4* __restrict__ norm,
                                      uint32_t* __restrict__ xq, float* __restrict__ xs, uint32_t d,
                                      float eps) {
    __shared__ float tmp[WARPS];
    const size_t t = blockIdx.x;
    norm_quant(h + t * (d / 4), norm, d, eps, xq + t * (d / 4), xs + t * (d / 32), tmp);
}

// Quantizes x per 32 values. One warp handles 32 values; blocks cover tokens * d values.
extern "C" __global__ void quant_batch(const float* __restrict__ x, int8_t* __restrict__ q,
                                       float* __restrict__ s, uint32_t d, uint32_t tokens) {
    const size_t i = (size_t)blockIdx.x * THREADS + threadIdx.x;
    if (blockIdx.x * (size_t)THREADS + threadIdx.x / WARP * WARP >= (size_t)d * tokens) return;
    const float v = x[i], m = warp_max(fabsf(v), WARP), scale = m / 127.0f;
    q[i] = (int8_t)quant(v, m > 0.0f ? 1.0f / scale : 0.0f);
    if (threadIdx.x % WARP == 0) s[i / 32] = scale;
}

#if FORMAT != 6  // Q6_K only occurs in the embedding and output matrix

// y[token] = W * x[token], or += when `add` is set.
template <class Mm>
__device__ __forceinline__ void gemm(const int4* __restrict__ w, const __half* __restrict__ ws,
                                     const int4* __restrict__ xq, const float* __restrict__ xs,
                                     float* __restrict__ y, uint32_t rows, uint32_t cols,
                                     uint32_t tokens, uint32_t add) {
    __shared__ typename Mm::Shared sh;
    const uint32_t tiles = (tokens + Mm::BLOCK_TOKENS - 1) / Mm::BLOCK_TOKENS;
    const uint32_t row0 = blockIdx.x / tiles * Mm::BLOCK_ROWS;
    const uint32_t tok0 = blockIdx.x % tiles * Mm::BLOCK_TOKENS;
    float out[Mm::TILE_ROWS][Mm::TILE_TOKENS];
    Mm::run(w, ws, xq, xs, cols, tok0, tokens, [=](uint32_t r) { return min(row0 + r, rows - 1); },
            sh, out);
    const uint32_t a = threadIdx.x % Mm::RG, b = threadIdx.x / Mm::RG;
#pragma unroll
    for (int c = 0; c < Mm::TILE_TOKENS; ++c)
#pragma unroll
        for (int r = 0; r < Mm::TILE_ROWS; ++r) {
            const uint32_t token = tok0 + c * Mm::TG + b, row = row0 + r * Mm::RG + a;
            if (token >= tokens || row >= rows) continue;
            float* at = y + (size_t)token * rows + row;
            *at = add ? *at + out[r][c] : out[r][c];
        }
}

// m[token] = silu(gate * x) * (up * x). `w` holds the gate rows followed by the up rows; each
// block computes the same number of rows of both.
template <class Mm>
__device__ __forceinline__ void swiglu(const int4* __restrict__ w, const __half* __restrict__ ws,
                                       const int4* __restrict__ xq, const float* __restrict__ xs,
                                       float* __restrict__ m, uint32_t ff, uint32_t cols,
                                       uint32_t tokens) {
    __shared__ typename Mm::Shared sh;
    constexpr uint32_t HALF = Mm::BLOCK_ROWS / 2, TILE_HALF = Mm::TILE_ROWS / 2;
    const uint32_t tiles = (tokens + Mm::BLOCK_TOKENS - 1) / Mm::BLOCK_TOKENS;
    const uint32_t row0 = blockIdx.x / tiles * HALF;
    const uint32_t tok0 = blockIdx.x % tiles * Mm::BLOCK_TOKENS;
    float out[Mm::TILE_ROWS][Mm::TILE_TOKENS];
    Mm::run(w, ws, xq, xs, cols, tok0, tokens,
            [=](uint32_t r) { return min(row0 + r % HALF, ff - 1) + (r < HALF ? 0 : ff); }, sh, out);
    const uint32_t a = threadIdx.x % Mm::RG, b = threadIdx.x / Mm::RG;
#pragma unroll
    for (int c = 0; c < Mm::TILE_TOKENS; ++c)
#pragma unroll
        for (int r = 0; r < TILE_HALF; ++r) {
            const uint32_t token = tok0 + c * Mm::TG + b, row = row0 + r * Mm::RG + a;
            if (token >= tokens || row >= ff) continue;
            const float g = out[r][c], u = out[r + TILE_HALF][c];
            m[(size_t)token * ff + row] = g / (1.0f + expf(-g)) * u;
        }
}

// The shapes in `SHAPES` in src/engine/prompt.rs, which also chooses among them. Written out because
// build.rs reads the parameter lists from this file.

using Shape128x96 = Gemm<6, 8, 96, 128, 128>;
extern "C" __global__ void gemm_128x96(const int4* w, const __half* ws, const int4* xq,
                                       const float* xs, float* y, uint32_t rows, uint32_t cols,
                                       uint32_t tokens, uint32_t add) {
    gemm<Shape128x96>(w, ws, xq, xs, y, rows, cols, tokens, add);
}
extern "C" __global__ void swiglu_128x96(const int4* w, const __half* ws, const int4* xq,
                                         const float* xs, float* m, uint32_t ff, uint32_t cols,
                                         uint32_t tokens) {
    swiglu<Shape128x96>(w, ws, xq, xs, m, ff, cols, tokens);
}

using Shape64x96 = Gemm<6, 4, 96, 64, 128>;
extern "C" __global__ void gemm_64x96(const int4* w, const __half* ws, const int4* xq,
                                      const float* xs, float* y, uint32_t rows, uint32_t cols,
                                      uint32_t tokens, uint32_t add) {
    gemm<Shape64x96>(w, ws, xq, xs, y, rows, cols, tokens, add);
}
extern "C" __global__ void swiglu_64x96(const int4* w, const __half* ws, const int4* xq,
                                        const float* xs, float* m, uint32_t ff, uint32_t cols,
                                        uint32_t tokens) {
    swiglu<Shape64x96>(w, ws, xq, xs, m, ff, cols, tokens);
}

using Shape64x128 = Gemm<8, 4, 128, 64, 128>;
extern "C" __global__ void gemm_64x128(const int4* w, const __half* ws, const int4* xq,
                                       const float* xs, float* y, uint32_t rows, uint32_t cols,
                                       uint32_t tokens, uint32_t add) {
    gemm<Shape64x128>(w, ws, xq, xs, y, rows, cols, tokens, add);
}
extern "C" __global__ void swiglu_64x128(const int4* w, const __half* ws, const int4* xq,
                                         const float* xs, float* m, uint32_t ff, uint32_t cols,
                                         uint32_t tokens) {
    swiglu<Shape64x128>(w, ws, xq, xs, m, ff, cols, tokens);
}

using Shape64x192 = Gemm<12, 4, 192, 64, 128>;
extern "C" __global__ void gemm_64x192(const int4* w, const __half* ws, const int4* xq,
                                       const float* xs, float* y, uint32_t rows, uint32_t cols,
                                       uint32_t tokens, uint32_t add) {
    gemm<Shape64x192>(w, ws, xq, xs, y, rows, cols, tokens, add);
}
extern "C" __global__ void swiglu_64x192(const int4* w, const __half* ws, const int4* xq,
                                         const float* xs, float* m, uint32_t ff, uint32_t cols,
                                         uint32_t tokens) {
    swiglu<Shape64x192>(w, ws, xq, xs, m, ff, cols, tokens);
}

using Shape32x128 = Gemm<4, 4, 128, 32, 128>;
extern "C" __global__ void gemm_32x128(const int4* w, const __half* ws, const int4* xq,
                                       const float* xs, float* y, uint32_t rows, uint32_t cols,
                                       uint32_t tokens, uint32_t add) {
    gemm<Shape32x128>(w, ws, xq, xs, y, rows, cols, tokens, add);
}
extern "C" __global__ void swiglu_32x128(const int4* w, const __half* ws, const int4* xq,
                                         const float* xs, float* m, uint32_t ff, uint32_t cols,
                                         uint32_t tokens) {
    swiglu<Shape32x128>(w, ws, xq, xs, m, ff, cols, tokens);
}

using Shape32x192 = Gemm<6, 4, 192, 32, 128>;
extern "C" __global__ void gemm_32x192(const int4* w, const __half* ws, const int4* xq,
                                       const float* xs, float* y, uint32_t rows, uint32_t cols,
                                       uint32_t tokens, uint32_t add) {
    gemm<Shape32x192>(w, ws, xq, xs, y, rows, cols, tokens, add);
}
extern "C" __global__ void swiglu_32x192(const int4* w, const __half* ws, const int4* xq,
                                         const float* xs, float* m, uint32_t ff, uint32_t cols,
                                         uint32_t tokens) {
    swiglu<Shape32x192>(w, ws, xq, xs, m, ff, cols, tokens);
}
#endif
