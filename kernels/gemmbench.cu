// variants: FORMAT=8,4
// Variants of the matrix-matrix product, for src/bin/gemmbench.rs.
#include "gemm.cuh"
#include "several.cuh"

// y[token][row] = W * x[token]
template <int RT, int TT, int BR, int BT, int KC>
__device__ __forceinline__ void gemm(const int4* __restrict__ w, const __half* __restrict__ ws,
                                     const int4* __restrict__ xq, const float* __restrict__ xs,
                                     float* __restrict__ y, uint32_t rows, uint32_t cols,
                                     uint32_t tokens) {
    using G = Gemm<RT, TT, BR, BT, KC>;
    __shared__ typename G::Shared sh;
    const uint32_t tiles = (tokens + BT - 1) / BT;
    const uint32_t row0 = blockIdx.x / tiles * BR, tok0 = blockIdx.x % tiles * BT;
    float out[RT][TT];
    G::run(w, ws, xq, xs, cols, tok0, tokens, [=](uint32_t r) { return min(row0 + r, rows - 1); },
           sh, out);
    const uint32_t a = threadIdx.x % G::RG, b = threadIdx.x / G::RG;
#pragma unroll
    for (int c = 0; c < TT; ++c)
#pragma unroll
        for (int r = 0; r < RT; ++r) {
            const uint32_t token = tok0 + c * G::TG + b, row = row0 + r * G::RG + a;
            if (token < tokens && row < rows) y[(size_t)token * rows + row] = out[r][c];
        }
}

#define VARIANT(RT, TT, BR, BT, KC)                                                             \
    extern "C" __global__ void gemm_##RT##x##TT##_##BR##x##BT##_##KC(                           \
        const int4* w, const __half* ws, const int4* xq, const float* xs, float* y,             \
        uint32_t rows, uint32_t cols, uint32_t tokens) {                                        \
        gemm<RT, TT, BR, BT, KC>(w, ws, xq, xs, y, rows, cols, tokens);                         \
    }

VARIANT(4, 4, 64, 64, 128)
VARIANT(4, 8, 64, 128, 128)
VARIANT(6, 8, 96, 128, 128)
#if FORMAT == 8  // 4-bit weights need 128 columns per stage
VARIANT(6, 8, 96, 128, 64)
VARIANT(8, 8, 128, 128, 64)
#endif
// Fewer tokens per block, for short prompts.
VARIANT(6, 2, 96, 32, 128)
VARIANT(8, 2, 128, 32, 128)
VARIANT(12, 2, 192, 32, 128)
VARIANT(12, 1, 96, 32, 128)
VARIANT(6, 4, 96, 64, 128)
VARIANT(8, 4, 128, 64, 128)
VARIANT(12, 4, 192, 64, 128)
VARIANT(4, 4, 128, 32, 128)
VARIANT(6, 4, 192, 32, 128)
VARIANT(8, 4, 256, 32, 128)
// A handful of tokens, for checking guesses.
VARIANT(6, 1, 96, 16, 128)
VARIANT(12, 1, 192, 16, 128)
VARIANT(6, 1, 192, 8, 128)

// The same product with every weight read once for exactly N tokens. STAGED copies the activations
// into shared memory first; otherwise they are read through the cache for every row.
template <int N, int PER_WARP, bool STAGED>
__device__ __forceinline__ void several(const int4* __restrict__ w, const __half* __restrict__ ws,
                                        const int4* __restrict__ xq, const float* __restrict__ xs,
                                        float* __restrict__ y, uint32_t rows, uint32_t cols) {
    constexpr int MAX_COLS = 4096;  // wider inputs are read through the cache
    __shared__ int4 sx[STAGED ? N * MAX_COLS / 16 : 1];
    __shared__ float ss[STAGED ? N * MAX_COLS / 32 : 1];
    const bool staged = STAGED && cols <= MAX_COLS;
    const uint32_t vecs = cols / 16, scales = cols / 32;
    if (staged) {
        for (uint32_t i = threadIdx.x; i < N * vecs; i += THREADS) sx[i] = xq[i];
        for (uint32_t i = threadIdx.x; i < N * scales; i += THREADS) ss[i] = xs[i];
        __syncthreads();
    }
    const uint32_t first = (blockIdx.x * WARPS + threadIdx.x / WARP) * PER_WARP;
    const uint32_t lane = threadIdx.x % WARP;
    for (uint32_t r = first; r < min(first + PER_WARP, rows); ++r) {
        const float v =
            staged ? row_dots<N>(w, ws, [&](int n, uint32_t i) { return sx[n * vecs + i]; },
                                 [&](int n, uint32_t i) { return ss[n * scales + i]; }, r, cols)
                   : row_dots<N>(w, ws, [&](int n, uint32_t i) { return xq[n * vecs + i]; },
                                 [&](int n, uint32_t i) { return xs[n * scales + i]; }, r, cols);
        if (lane < N) y[(size_t)lane * rows + r] = v;
    }
}

#define SEVERAL(N, PER_WARP)                                                                    \
    extern "C" __global__ void cached_##N##_##PER_WARP(                                         \
        const int4* w, const __half* ws, const int4* xq, const float* xs, float* y,             \
        uint32_t rows, uint32_t cols, uint32_t) {                                               \
        several<N, PER_WARP, false>(w, ws, xq, xs, y, rows, cols);                              \
    }                                                                                           \
    extern "C" __global__ void staged_##N##_##PER_WARP(                                         \
        const int4* w, const __half* ws, const int4* xq, const float* xs, float* y,             \
        uint32_t rows, uint32_t cols, uint32_t) {                                               \
        several<N, PER_WARP, true>(w, ws, xq, xs, y, rows, cols);                               \
    }

#define SEVERAL_BOTH(N) SEVERAL(N, 1) SEVERAL(N, 4)
SEVERAL_BOTH(1)
SEVERAL_BOTH(2)
SEVERAL_BOTH(3)
SEVERAL_BOTH(4)
SEVERAL_BOTH(5)
SEVERAL_BOTH(6)
SEVERAL_BOTH(8)

// With the activations held in registers while R rows pass by, see held.cuh.
#define HELD_ROWS(N, R)                                                                         \
    extern "C" __global__ void held_##N##_##R(const int4* w, const __half* ws, const int4* xq,  \
                                              const float* xs, float* y, uint32_t rows,         \
                                              uint32_t cols, uint32_t) {                        \
        const uint32_t lane = threadIdx.x % WARP, r = lane / N;                                 \
        const uint32_t row0 = (blockIdx.x * WARPS + threadIdx.x / WARP) * R;                    \
        if (row0 >= rows) return;                                                               \
        const float v = held_dots<N, R>(w, ws, xq, xs, row0, rows, cols);                       \
        if (r < R && row0 + r < rows) y[(size_t)(lane % N) * rows + row0 + r] = v;              \
    }
HELD_ROWS(1, 8)
HELD_ROWS(1, 16)
HELD_ROWS(1, 32)
HELD_ROWS(2, 4)
HELD_ROWS(2, 8)
HELD_ROWS(2, 16)
HELD_ROWS(3, 5)
HELD_ROWS(3, 10)
HELD_ROWS(4, 4)
HELD_ROWS(4, 8)
HELD_ROWS(5, 3)
HELD_ROWS(5, 6)
HELD_ROWS(6, 5)
HELD_ROWS(8, 2)
HELD_ROWS(8, 4)

// The same for G x N tokens: G neighbouring warps take different tokens and the same rows, whose
// weights come from memory once and then from the L1 cache.
#define GANG(G, N, R)                                                                           \
    extern "C" __global__ void gang_##G##_##N##_##R(const int4* w, const __half* ws,            \
                                                    const int4* xq, const float* xs, float* y,  \
                                                    uint32_t rows, uint32_t cols,               \
                                                    uint32_t tokens) {                          \
        const uint32_t lane = threadIdx.x % WARP, warp = threadIdx.x / WARP, r = lane / N;      \
        const uint32_t row0 = (blockIdx.x * (WARPS / G) + warp / G) * R, tok0 = warp % G * N;   \
        if (row0 >= rows) return;                                                               \
        const float v = held_dots<N, R>(w, ws, xq + tok0 * (cols / 16), xs + tok0 * (cols / 32), \
                                        row0, rows, cols);                                      \
        const uint32_t token = tok0 + lane % N;                                                 \
        if (r < R && row0 + r < rows && token < tokens) y[(size_t)token * rows + row0 + r] = v; \
    }
GANG(2, 8, 4)
GANG(4, 8, 4)
GANG(4, 4, 8)
GANG(8, 4, 8)
GANG(8, 4, 4)
