// variants: FORMAT=8,4,6
// Matrix kernels for up to 16 tokens, which read every weight once; see held.cuh.
// All per-token buffers are [token][...].
#include "held.cuh"

constexpr int MAX_TOKENS = 8;  // for one warp; the gang at the end takes more

// Rows that pass by the activations of N tokens, chosen by measurement (E11). Also in
// `rows_together` in src/engine/prompt.rs.
template <int N>
constexpr int ROWS = N == 1   ? 8
                     : N == 2 ? (FORMAT == 8 ? 8 : 16)
                     : N == 3 ? (FORMAT == 8 ? 5 : 10)
                     : N == 5 ? 3
                     : N == 6 ? 5
                              : 4;

// Calls body(n) with n as a compile-time constant equal to `tokens`.
template <int N>
struct Count {
    static constexpr int value = N;
};
template <int N = 1, class Body>
__device__ __forceinline__ void with_count(uint32_t tokens, Body body) {
    if constexpr (N <= MAX_TOKENS) {
        if (tokens == N) body(Count<N>());
        else with_count<N + 1>(tokens, body);
    }
}

// y[token] = W * x[token], or += when `add` is set. Each warp computes ROWS rows.
extern "C" __global__ void several_gemm(const int4* __restrict__ w, const __half* __restrict__ ws,
                                        const int4* __restrict__ xq, const float* __restrict__ xs,
                                        float* __restrict__ y, uint32_t rows, uint32_t cols,
                                        uint32_t tokens, uint32_t add) {
    const uint32_t warp = blockIdx.x * WARPS + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    with_count(tokens, [&](auto n) {
        constexpr int N = decltype(n)::value, R = ROWS<N>;
        const uint32_t first = warp * R, row = first + lane / N;
        if (first >= rows) return;
        const float v = held_dots<N, R>(w, ws, xq, xs, first, rows, cols);
        if (lane >= N * R || row >= rows) return;
        float* at = y + (size_t)(lane % N) * rows + row;
        *at = add ? *at + v : v;
    });
}

// m[token] = silu(gate * x) * (up * x). `w` holds the gate rows followed by the up rows.
extern "C" __global__ void several_swiglu(const int4* __restrict__ w, const __half* __restrict__ ws,
                                          const int4* __restrict__ xq, const float* __restrict__ xs,
                                          float* __restrict__ m, uint32_t ff, uint32_t cols,
                                          uint32_t tokens) {
    const uint32_t warp = blockIdx.x * WARPS + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    with_count(tokens, [&](auto n) {
        constexpr int N = decltype(n)::value, R = ROWS<N>;
        const uint32_t first = warp * R, row = first + lane / N;
        if (first >= ff) return;
        const float g = held_dots<N, R>(w, ws, xq, xs, first, 2 * ff, cols);
        const float u = held_dots<N, R>(w, ws, xq, xs, ff + first, 2 * ff, cols);
        if (lane >= N * R || row >= ff) return;
        m[(size_t)(lane % N) * ff + row] = g / (1.0f + expf(-g)) * u;
    });
}

// logits[token] = W * x[token]. best[token] collects the maximum as `lm_head` does. Each warp
// computes `rounds` times ROWS rows.
extern "C" __global__ void several_head(const int4* __restrict__ w, const __half* __restrict__ ws,
                                        const int4* __restrict__ xq, const float* __restrict__ xs,
                                        float* __restrict__ logits,
                                        unsigned long long* __restrict__ best, uint32_t rows,
                                        uint32_t cols, uint32_t tokens, uint32_t rounds) {
    __shared__ unsigned long long local[WARPS][WARP];
    const uint32_t warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    with_count(tokens, [&](auto n) {
        constexpr int N = decltype(n)::value, R = ROWS<N>;
        unsigned long long top = 0;
#pragma unroll 1
        for (uint32_t i = 0; i < rounds; ++i) {
            const uint32_t first = ((blockIdx.x * WARPS + warp) * rounds + i) * R;
            const uint32_t row = first + lane / N;
            if (first >= rows) break;
            const float v = held_dots<N, R>(w, ws, xq, xs, first, rows, cols);
            if (lane >= N * R || row >= rows) continue;
            logits[(size_t)(lane % N) * rows + row] = v;
            const int32_t bits = __float_as_int(v);
            const uint32_t key = bits < 0 ? ~(uint32_t)bits : (uint32_t)bits | 0x80000000u;
            top = max(top, (unsigned long long)key << 32 | (uint32_t)~row);
        }
        local[warp][lane] = top;
        __syncthreads();
        if (threadIdx.x >= N) return;
#pragma unroll 1
        for (int i = 0; i < WARPS * R; ++i) top = max(top, local[i / R][i % R * N + lane]);
        atomicMax(best + lane, top);
    });
}

#if FORMAT != 6  // Q6_K only occurs in the output matrix, which prompts use for one token
// For 9 to 16 tokens, G neighbouring warps take N tokens each and share their rows, whose weights
// come from memory once and then from the L1 cache. Tokens past the end are computed but not stored,
// so the activations must have room for 16.
constexpr int GANG_N = FORMAT == 8 ? 4 : 8, GANG_G = 16 / GANG_N, GANG_R = 32 / GANG_N;

extern "C" __global__ void gang_gemm(const int4* __restrict__ w, const __half* __restrict__ ws,
                                     const int4* __restrict__ xq, const float* __restrict__ xs,
                                     float* __restrict__ y, uint32_t rows, uint32_t cols,
                                     uint32_t tokens, uint32_t add) {
    const uint32_t warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const uint32_t first = (blockIdx.x * (WARPS / GANG_G) + warp / GANG_G) * GANG_R;
    const uint32_t tok0 = warp % GANG_G * GANG_N, token = tok0 + lane % GANG_N;
    const uint32_t row = first + lane / GANG_N;
    if (first >= rows || tok0 >= tokens) return;
    const float v = held_dots<GANG_N, GANG_R>(w, ws, xq + tok0 * (cols / 16),
                                              xs + tok0 * (cols / 32), first, rows, cols);
    if (token >= tokens || row >= rows) return;
    float* at = y + (size_t)token * rows + row;
    *at = add ? *at + v : v;
}

extern "C" __global__ void gang_swiglu(const int4* __restrict__ w, const __half* __restrict__ ws,
                                       const int4* __restrict__ xq, const float* __restrict__ xs,
                                       float* __restrict__ m, uint32_t ff, uint32_t cols,
                                       uint32_t tokens) {
    const uint32_t warp = threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const uint32_t first = (blockIdx.x * (WARPS / GANG_G) + warp / GANG_G) * GANG_R;
    const uint32_t tok0 = warp % GANG_G * GANG_N, token = tok0 + lane % GANG_N;
    const uint32_t row = first + lane / GANG_N;
    if (first >= ff || tok0 >= tokens) return;
    const int4* x = xq + tok0 * (cols / 16);
    const float* s = xs + tok0 * (cols / 32);
    const float g = held_dots<GANG_N, GANG_R>(w, ws, x, s, first, 2 * ff, cols);
    const float u = held_dots<GANG_N, GANG_R>(w, ws, x, s, ff + first, 2 * ff, cols);
    if (token >= tokens || row >= ff) return;
    m[(size_t)token * ff + row] = g / (1.0f + expf(-g)) * u;
}
#endif
