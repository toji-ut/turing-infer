// One matrix times the activations of a few tokens, reading each weight once. The first version of
// held.cuh, which reads the activations again for every row. Only gemmbench uses it, to show the
// difference (E11).
#pragma once
#include "held.cuh"

// Row `row` of the matrix times each token's x, called by a full warp. x_at(n, i) is 16-byte piece
// i of token n's values and s_at(n, i) its scale i. On return, the result of token n is the return
// value on lane n.
template <int N, class X, class S>
__device__ __forceinline__ float row_dots(const int4* w, const __half* ws, X x_at, S s_at,
                                          uint32_t row, uint32_t cols) {
    constexpr int P = CEIL_POW2<N>;
    float acc[P] = {};
#if FORMAT == 8
    const uint32_t vecs = cols / 16;
    const int4* wr = w + (size_t)row * vecs;
    const __half* sr = ws + (size_t)row * (cols / 32);
    for (uint32_t i = threadIdx.x % WARP; i < vecs; i += WARP) {
        const int4 a = wr[i];
        const float scale = __half2float(sr[i / 2]);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const int4 b = x_at(n, i);
            int32_t s = __dp4a(a.x, b.x, 0);
            s = __dp4a(a.y, b.y, s);
            s = __dp4a(a.z, b.z, s);
            s = __dp4a(a.w, b.w, s);
            acc[n] += (float)s * (scale * s_at(n, i / 2));
        }
    }
    return warp_sums<P>(acc);
#elif FORMAT == 4
    const uint32_t groups = cols / 32;
    const int4* wr = w + (size_t)row * groups;
    const __half* sr = ws + (size_t)row * groups;
    for (uint32_t i = threadIdx.x % WARP; i < groups; i += WARP) {
        const int4 a = wr[i];
        const int4 lo = make_int4(low4(a.x), low4(a.y), low4(a.z), low4(a.w));
        const int4 hi = make_int4(high4(a.x), high4(a.y), high4(a.z), high4(a.w));
        const float scale = __half2float(sr[i]);
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const int4 b = x_at(n, i * 2), c = x_at(n, i * 2 + 1);
            int32_t s = __dp4a(lo.x, b.x, 0);
            s = __dp4a(lo.y, b.y, s);
            s = __dp4a(lo.z, b.z, s);
            s = __dp4a(lo.w, b.w, s);
            s = __dp4a(hi.x, c.x, s);
            s = __dp4a(hi.y, c.y, s);
            s = __dp4a(hi.z, c.z, s);
            s = __dp4a(hi.w, c.w, s);
            acc[n] += (float)s * (scale * s_at(n, i));
        }
    }
    return warp_sums<P>(acc) * (1.0f / 16);
#else
#error "row_dots has no version for this format"
#endif
}
