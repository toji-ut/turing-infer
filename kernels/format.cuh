// Weight formats. A module is compiled for one of them, chosen by FORMAT:
//   8   Q8_0: int8 values in `w`, one fp16 scale per 32 values in `ws`
//   4   Q4_0: 16 bytes per 32 values in `w`, byte j holding value j in its low and value j + 16 in
//       its high nibble, as two's complement; scales as above
//   6   Q6_K: `w` as for 4 with the low 4 of 6 bits. `ws` holds per row, padded to 8 bytes: the
//       high bits (8 bytes per 32 values), an int8 scale per 16 values, an fp16 scale per 256
//   80  Q8_0 in GGUF's own 34-byte blocks, for the ablation study only
// Splitting GGUF's blocks this way changes no value; it only makes every load aligned.
#pragma once
#include "common.cuh"
#ifndef FORMAT
#define FORMAT 8
#endif

// Adding an integer to the bits of 1.5 * 2^23 and reading them as a float converts it exactly
// while |value| < 2^22. The dot products of 32 values stay far below that.
constexpr int32_t MAGIC_BITS = 0x4B400000;
constexpr float MAGIC = 12582912.0f;

// Four values from packed bits, each shifted to the top of its byte. Working on the shifted values
// avoids sign extension; the factor 1/16 or 1/4 is applied once to the sum.
__device__ __forceinline__ int32_t low4(int32_t w) { return (w << 4) & 0xf0f0f0f0; }
__device__ __forceinline__ int32_t high4(int32_t w) { return w & 0xf0f0f0f0; }

__device__ __forceinline__ uint32_t q6_stride(uint32_t cols) {
    return (cols / 4 + cols / 16 + cols / 128 + 7) & ~7u;
}

// One matrix row times a quantized vector, called by a full warp. Lane i reads the 16-byte chunks
// i, i+32, ... so the warp reads 512 contiguous bytes at a time.
__device__ __forceinline__ float row_dot(const int4* w, const __half* ws, const int4* xq,
                                         const float* xs, uint32_t row, uint32_t cols) {
    float acc = 0.0f;
#if FORMAT == 8
    const uint32_t vecs = cols / 16;
    const int4* wr = w + (size_t)row * vecs;
    const __half* sr = ws + (size_t)row * (cols / 32);
    for (uint32_t i = threadIdx.x % WARP; i < vecs; i += WARP) {
        const int4 a = wr[i];
        const int4 b = xq[i];
        int32_t s = __dp4a(a.x, b.x, 0);
        s = __dp4a(a.y, b.y, s);
        s = __dp4a(a.z, b.z, s);
        s = __dp4a(a.w, b.w, s);
        acc += (float)s * (__half2float(sr[i / 2]) * xs[i / 2]);
    }
    return warp_sum(acc);
#elif FORMAT == 4
    const uint32_t groups = cols / 32;
    const int4* wr = w + (size_t)row * groups;
    const __half* sr = ws + (size_t)row * groups;
    for (uint32_t i = threadIdx.x % WARP; i < groups; i += WARP) {
        const int4 a = wr[i], b = xq[i * 2], c = xq[i * 2 + 1];
        int32_t s = __dp4a(low4(a.x), b.x, 0);
        s = __dp4a(low4(a.y), b.y, s);
        s = __dp4a(low4(a.z), b.z, s);
        s = __dp4a(low4(a.w), b.w, s);
        s = __dp4a(high4(a.x), c.x, s);
        s = __dp4a(high4(a.y), c.y, s);
        s = __dp4a(high4(a.z), c.z, s);
        s = __dp4a(high4(a.w), c.w, s);
        acc += (float)s * (__half2float(sr[i]) * xs[i]);
    }
    return warp_sum(acc) * (1.0f / 16);
#elif FORMAT == 6
    const uint32_t groups = cols / 32;
    const int4* wr = w + (size_t)row * groups;
    const int8_t* extra = (const int8_t*)ws + (size_t)row * q6_stride(cols);
    const int2* hi = (const int2*)extra;
    const int16_t* sc = (const int16_t*)(extra + cols / 4);
    const __half* sd = (const __half*)(extra + cols / 4 + cols / 16);
    for (uint32_t i = threadIdx.x % WARP; i < groups; i += WARP) {
        const int4 a = wr[i], b = xq[i * 2], c = xq[i * 2 + 1];
        const int2 h = hi[i];
        const int32_t m = 0x3c3c3c3c, n = 0xc0c0c0c0;
        int32_t s = __dp4a((a.x << 2 & m) | (h.x << 6 & n), b.x, 0);
        s = __dp4a((a.y << 2 & m) | (h.x << 4 & n), b.y, s);
        s = __dp4a((a.z << 2 & m) | (h.x << 2 & n), b.z, s);
        s = __dp4a((a.w << 2 & m) | (h.x & n), b.w, s);
        int32_t t = __dp4a((a.x >> 2 & m) | (h.y << 6 & n), c.x, 0);
        t = __dp4a((a.y >> 2 & m) | (h.y << 4 & n), c.y, t);
        t = __dp4a((a.z >> 2 & m) | (h.y << 2 & n), c.z, t);
        t = __dp4a((a.w >> 2 & m) | (h.y & n), c.w, t);
        const int32_t k = sc[i];
        const int32_t total = s * (int32_t)(int8_t)k + t * (k >> 8);
        acc += (float)total * (__half2float(sd[i / 8]) * xs[i]);
    }
    return warp_sum(acc) * (1.0f / 4);
#elif FORMAT == 80
    // As in llama.cpp, weights are read 16 bits at a time because they are only 2-byte aligned.
    const uint32_t blocks = cols / 32;
    const uint16_t* wr = (const uint16_t*)w + (size_t)row * blocks * 17;
    for (uint32_t i = threadIdx.x % WARP; i < blocks; i += WARP) {
        const uint16_t* b = wr + i * 17;
        const int32_t* x = (const int32_t*)(xq + i * 2);
        int32_t s = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k)
            s = __dp4a((int32_t)(b[1 + 2 * k] | (uint32_t)b[2 + 2 * k] << 16), x[k], s);
        acc += (float)s * (__half2float(*(const __half*)b) * xs[i]);
    }
    return warp_sum(acc);
#endif
}

// Value i of a matrix row, for embeddings.
__device__ __forceinline__ float row_value(const int8_t* w, const __half* ws, uint32_t row,
                                           uint32_t i, uint32_t cols) {
#if FORMAT == 8
    const size_t at = (size_t)row * cols + i;
    return w[at] * __half2float(ws[at / 32]);
#else
    const uint32_t group = i / 32, j = i % 32;
#if FORMAT == 80
    const int8_t* block = w + ((size_t)row * (cols / 32) + group) * 34;
    return block[2 + j] * __half2float(*(const __half*)block);
#else
    const uint32_t byte = (uint8_t)w[((size_t)row * (cols / 32) + group) * 16 + j % 16];
    const uint32_t low = j < 16 ? byte & 15 : byte >> 4;
#if FORMAT == 4
    return ((int8_t)(low << 4) >> 4) * __half2float(ws[(size_t)row * (cols / 32) + group]);
#else
    const int8_t* extra = (const int8_t*)ws + (size_t)row * q6_stride(cols);
    const uint32_t h = ((const uint32_t*)extra)[group * 2 + j / 16];
    const uint32_t top = h >> (j % 4 * 8 + j % 16 / 4 * 2) & 3;
    const int v = (int8_t)(low << 2 | top << 6) >> 2;
    const float d = __half2float(((const __half*)(extra + cols / 4 + cols / 16))[i / 256]);
    return d * extra[cols / 4 + group * 2 + j / 16] * v;
#endif
#endif
#endif
}
