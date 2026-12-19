// Matrix-matrix product for prompt processing. The design follows measurements in E6 of
// docs/experiments.md:
//  - On TU116, integer and float instructions share 64 lanes per clock per SM, and shared memory
//    delivers 64 bytes per clock. Large register tiles keep both low per dp4a.
//  - Stores and loads must touch neighbouring slots within a warp, or they serialize on one bank.
//  - The next chunk is fetched into registers while the current one is multiplied, so memory
//    latency is hidden even though only one such block fits on an SM.
//
// With FORMAT 4 the weights arrive as nibbles and are unpacked to bytes on the way into shared
// memory, so the arithmetic is the same. The bytes hold 16 times the value; the scales correct that.
#pragma once
#include "format.cuh"

// A block multiplies BR rows by BT tokens; each thread computes RT x TT of the results. Local row
// r * RG + a belongs to thread a = t % RG, so each warp writes contiguous rows. KC columns are
// staged in shared memory at a time.
template <int RT, int TT, int BR, int BT, int KC>
struct Gemm {
    static constexpr int TILE_ROWS = RT, TILE_TOKENS = TT, BLOCK_ROWS = BR, BLOCK_TOKENS = BT;
    static constexpr int RG = BR / RT, TG = BT / TT, V = KC / 16, S = KC / 32;
    // 16-byte pieces per stored weight row and stage.
    static constexpr int VW = FORMAT == 4 ? V / 2 : V;
    static_assert(RG * TG == THREADS && RT * RG == BR && TT * TG == BT);
    static_assert(BR % 8 == 0 && BT % 8 == 0 && VW % 4 == 0);
    struct Shared {
        int4 w[V][BR], x[V][BT];
        float ws[S][BR], xs[S][BT];
    };

    // A warp moves 8 neighbouring slots x 64 contiguous bytes per load. N is the number of 16-byte
    // pieces per slot.
    template <int B, int N>
    static constexpr int LOADS = (B / 8 * (N / 4) + WARPS - 1) / WARPS;
    template <int B>
    static constexpr int SCALES = (B * S + THREADS - 1) / THREADS;

    template <int B, int N, class Index>
    __device__ __forceinline__ static void load(const int4* src, uint32_t vecs, Index at, int4* v) {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
        for (int p = 0; p < LOADS<B, N>; ++p) {
            const int i = warp + p * WARPS, slot = i / (N / 4) * 8 + lane / 4;
            if (i < B / 8 * (N / 4))
                v[p] = src[(size_t)at(slot) * vecs + i % (N / 4) * 4 + lane % 4];
        }
    }
    template <int B, int N>
    __device__ __forceinline__ static void store(const int4* v, int4 (*dst)[B]) {
        const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
#pragma unroll
        for (int p = 0; p < LOADS<B, N>; ++p) {
            const int i = warp + p * WARPS, slot = i / (N / 4) * 8 + lane / 4;
            if (i >= B / 8 * (N / 4)) continue;
            const int at = i % (N / 4) * 4 + lane % 4;
            if (N == V) {
                dst[at][slot] = v[p];
            } else {
                const int4 a = v[p];
                dst[at * 2][slot] = make_int4(low4(a.x), low4(a.y), low4(a.z), low4(a.w));
                dst[at * 2 + 1][slot] = make_int4(high4(a.x), high4(a.y), high4(a.z), high4(a.w));
            }
        }
    }
    template <int B, class Src, class Index>
    __device__ __forceinline__ static void load_scales(const Src* src, uint32_t per_row, Index at,
                                                       Src* v) {
#pragma unroll
        for (int p = 0; p < SCALES<B>; ++p) {
            const int i = threadIdx.x + p * THREADS;
            if (i < B * S) v[p] = src[(size_t)at(i / S) * per_row + i % S];
        }
    }
    __device__ __forceinline__ static float as_float(__half v) { return __half2float(v); }
    __device__ __forceinline__ static float as_float(float v) { return v; }
    template <int B, class Src>
    __device__ __forceinline__ static void store_scales(const Src* v, float (*dst)[B],
                                                        float factor) {
#pragma unroll
        for (int p = 0; p < SCALES<B>; ++p) {
            const int i = threadIdx.x + p * THREADS;
            if (i < B * S) dst[i % S][i / S] = as_float(v[p]) * factor;
        }
    }

    // `row_of` maps a local row to a matrix row and must stay in range; tokens are clamped here.
    // Results for local rows or tokens past the end are garbage that the caller must not store.
    template <class RowOf>
    __device__ __forceinline__ static void run(const int4* __restrict__ w,
                                               const __half* __restrict__ ws,
                                               const int4* __restrict__ xq,
                                               const float* __restrict__ xs, uint32_t cols,
                                               uint32_t tok0, uint32_t tokens, RowOf row_of,
                                               Shared& sh, float (&out)[RT][TT]) {
        const uint32_t a = threadIdx.x % RG, b = threadIdx.x / RG;
        const bool active = tok0 + b < tokens;
        auto token_of = [=](uint32_t c) { return min(tok0 + c, tokens - 1); };
#pragma unroll
        for (int r = 0; r < RT; ++r)
#pragma unroll
            for (int c = 0; c < TT; ++c) out[r][c] = 0.0f;

        int4 wn[LOADS<BR, VW>], xn[LOADS<BT, V>];
        __half wsn[SCALES<BR>];
        float xsn[SCALES<BT>];
        auto fetch = [&](uint32_t k) {
            load<BR, VW>(w + k / KC * VW, cols / KC * VW, row_of, wn);
            load<BT, V>(xq + k / 16, cols / 16, token_of, xn);
            load_scales<BR>(ws + k / 32, cols / 32, row_of, wsn);
            load_scales<BT>(xs + k / 32, cols / 32, token_of, xsn);
        };
        fetch(0);
#pragma unroll 1
        for (uint32_t k = 0; k < cols; k += KC) {
            __syncthreads();
            store<BR, VW>(wn, sh.w);
            store<BT, V>(xn, sh.x);
            store_scales<BR>(wsn, sh.ws, FORMAT == 4 ? 1.0f / 16 : 1.0f);
            store_scales<BT>(xsn, sh.xs, 1.0f);
            __syncthreads();
            if (k + KC < cols) fetch(k + KC);
            if (!active) continue;
#pragma unroll 1
            for (int g = 0; g < S; ++g) {
                int32_t acc[RT][TT];
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    int4 wv[RT], xv[TT];
#pragma unroll
                    for (int r = 0; r < RT; ++r) wv[r] = sh.w[g * 2 + h][r * RG + a];
#pragma unroll
                    for (int c = 0; c < TT; ++c) xv[c] = sh.x[g * 2 + h][c * TG + b];
#pragma unroll
                    for (int r = 0; r < RT; ++r)
#pragma unroll
                        for (int c = 0; c < TT; ++c) {
                            int32_t s = __dp4a(wv[r].x, xv[c].x, h ? acc[r][c] : MAGIC_BITS);
                            s = __dp4a(wv[r].y, xv[c].y, s);
                            s = __dp4a(wv[r].z, xv[c].z, s);
                            acc[r][c] = __dp4a(wv[r].w, xv[c].w, s);
                        }
                }
                float wsv[RT], xsv[TT];
#pragma unroll
                for (int r = 0; r < RT; ++r) wsv[r] = sh.ws[g][r * RG + a];
#pragma unroll
                for (int c = 0; c < TT; ++c) xsv[c] = sh.xs[g][c * TG + b];
#pragma unroll
                for (int r = 0; r < RT; ++r)
#pragma unroll
                    for (int c = 0; c < TT; ++c)
                        out[r][c] += (__int_as_float(acc[r][c]) - MAGIC) * (wsv[r] * xsv[c]);
            }
        }
    }
};
