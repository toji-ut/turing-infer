// One matrix times the activations of a few tokens, for checking guessed tokens. Reading the weights
// limits decoding, so each weight is read once and used for all N tokens. The activations stay in
// registers while several rows pass by: reading them again for every row, even from shared memory
// at 64 bytes per clock, takes longer than reading the weights from about 3 tokens on.
#pragma once
#include "format.cuh"

// Smallest power of two that is at least N.
template <int N>
constexpr int CEIL_POW2 = 2 * CEIL_POW2<(N + 1) / 2>;
template <>
constexpr int CEIL_POW2<1> = 1;

__device__ __forceinline__ int32_t dot4(int4 a, int4 b, int32_t s) {
    s = __dp4a(a.x, b.x, s);
    s = __dp4a(a.y, b.y, s);
    s = __dp4a(a.z, b.z, s);
    return __dp4a(a.w, b.w, s);
}

// Rows row0 .. row0 + R - 1 times each of N tokens' activations, called by a full warp. Row numbers
// past the end are clamped. Lane r * N + n returns the result of row r and token n; R * N <= 32.
template <int N, int R>
__device__ __forceinline__ float held_dots(const int4* w, const __half* ws, const int4* xq,
                                           const float* xs, uint32_t row0, uint32_t rows,
                                           uint32_t cols) {
    constexpr int P = CEIL_POW2<R * N>;
    static_assert(P <= WARP);
    const uint32_t lane = threadIdx.x % WARP, groups = cols / 32, vecs = cols / 16;
    float acc[P];
#pragma unroll
    for (int i = 0; i < P; ++i) acc[i] = 0.0f;

    // A lane's share of a stored row: 32 values, or with 8 bits 2 x 16 values.
    struct Weights {
        int4 a;
#if FORMAT == 8
        int4 b;
        __half sa, sb;
#elif FORMAT == 4
        __half s;
#elif FORMAT == 6
        int2 high;
        int16_t scales;
        __half s;
#endif
    };
    auto load = [&](uint32_t r, uint32_t i) {
        const size_t row = min(row0 + r, rows - 1);
        Weights v;
#if FORMAT == 8
        const int4* wr = w + row * vecs;
        const __half* sr = ws + row * groups;
        v.a = wr[i], v.sa = sr[i / 2];
        // Widths that are no multiple of 1024 leave lanes without a second part.
        if (i + WARP < vecs) v.b = wr[i + WARP], v.sb = sr[i / 2 + WARP / 2];
        else v.b = make_int4(0, 0, 0, 0), v.sb = v.sa;
#elif FORMAT == 4
        v.a = w[row * groups + i], v.s = ws[row * groups + i];
#elif FORMAT == 6
        const int8_t* extra = (const int8_t*)ws + row * q6_stride(cols);
        v.a = w[row * groups + i];
        v.high = ((const int2*)extra)[i];
        v.scales = ((const int16_t*)(extra + cols / 4))[i];
        v.s = ((const __half*)(extra + cols / 4 + cols / 16))[i / 8];
#endif
        return v;
    };

#if FORMAT == 8
    const uint32_t count = vecs, step = 2 * WARP;
#else
    const uint32_t count = groups, step = WARP;
#endif
#pragma unroll 1
    for (uint32_t i = lane; i < count; i += step) {
        int4 xa[N], xb[N];
        float sa[N], sb[N];
#pragma unroll
        for (int n = 0; n < N; ++n) {
            const int4* x = xq + n * vecs;
            const float* s = xs + n * groups;
#if FORMAT == 8
            const uint32_t j = min(i + WARP, vecs - 1);
            xa[n] = x[i], sa[n] = s[i / 2];
            xb[n] = x[j], sb[n] = s[j / 2];
#else
            xa[n] = x[i * 2], xb[n] = x[i * 2 + 1], sa[n] = s[i];
#endif
        }
        // The next row is fetched while the current one is multiplied.
        Weights next = load(0, i);
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const Weights v = next;
            if (r + 1 < R) next = load(r + 1, i);
#if FORMAT == 8
            const float fa = __half2float(v.sa), fb = __half2float(v.sb);
#pragma unroll
            for (int n = 0; n < N; ++n) {
                const float a = __int_as_float(dot4(v.a, xa[n], MAGIC_BITS)) - MAGIC;
                const float b = __int_as_float(dot4(v.b, xb[n], MAGIC_BITS)) - MAGIC;
                acc[r * N + n] += a * (fa * sa[n]) + b * (fb * sb[n]);
            }
#elif FORMAT == 4
            const int4 a = v.a;
            const int4 lo = make_int4(low4(a.x), low4(a.y), low4(a.z), low4(a.w));
            const int4 hi = make_int4(high4(a.x), high4(a.y), high4(a.z), high4(a.w));
            const float f = __half2float(v.s);
#pragma unroll
            for (int n = 0; n < N; ++n) {
                const int32_t s = dot4(hi, xb[n], dot4(lo, xa[n], MAGIC_BITS));
                acc[r * N + n] += (__int_as_float(s) - MAGIC) * (f * sa[n]);
            }
#elif FORMAT == 6
            const int4 a = v.a;
            const int2 h = v.high;
            const int32_t m = 0x3c3c3c3c, k = 0xc0c0c0c0;
            const int4 lo =
                make_int4((a.x << 2 & m) | (h.x << 6 & k), (a.y << 2 & m) | (h.x << 4 & k),
                          (a.z << 2 & m) | (h.x << 2 & k), (a.w << 2 & m) | (h.x & k));
            const int4 hi =
                make_int4((a.x >> 2 & m) | (h.y << 6 & k), (a.y >> 2 & m) | (h.y << 4 & k),
                          (a.z >> 2 & m) | (h.y << 2 & k), (a.w >> 2 & m) | (h.y & k));
            const float f = __half2float(v.s);
            const float fa = f * (int32_t)(int8_t)v.scales, fb = f * (v.scales >> 8);
#pragma unroll
            for (int n = 0; n < N; ++n) {
                const float s = __int_as_float(dot4(lo, xa[n], MAGIC_BITS)) - MAGIC;
                const float t = __int_as_float(dot4(hi, xb[n], MAGIC_BITS)) - MAGIC;
                acc[r * N + n] += (s * fa + t * fb) * sa[n];
            }
#endif
        }
    }
    constexpr float FACTOR = FORMAT == 4 ? 1.0f / 16 : FORMAT == 6 ? 1.0f / 4 : 1.0f;
    return warp_sums<P>(acc) * FACTOR;
}
