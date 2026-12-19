// Q8_0 matrix-vector product for GPUs with dp4a and no tensor cores.
//
// Differs from the GGUF block layout (2-byte scale followed by 32 int8 values, 34 bytes) by
// keeping weights and scales in separate arrays, so weights are read with aligned 16-byte loads
// and each warp reads 512 contiguous bytes.
#include <cstdint>
#include <cuda_fp16.h>

constexpr int WARP = 32;

// w:  rows x cols int8, row-major          ws: rows x cols/32 scales
// xq: cols int8 (quantized activations)    xs: cols/32 scales
// cols must be a multiple of 512. Each warp computes `rows_per_warp` consecutive rows.
extern "C" __global__ void gemv_q8(const int4* __restrict__ w, const __half* __restrict__ ws,
                                   const int4* __restrict__ xq, const float* __restrict__ xs,
                                   float* __restrict__ y, uint32_t rows, uint32_t cols,
                                   uint32_t rows_per_warp) {
    const uint32_t lane = threadIdx.x & (WARP - 1);
    const uint32_t warp = blockIdx.x * (blockDim.x / WARP) + (threadIdx.x / WARP);
    const uint32_t vecs = cols / 16;
    const uint32_t first = warp * rows_per_warp;
    const uint32_t last = min(first + rows_per_warp, rows);
    for (uint32_t r = first; r < last; ++r) {
        const int4* wr = w + (size_t)r * vecs;
        const __half* sr = ws + (size_t)r * (cols / 32);
        float acc = 0.0f;
        for (uint32_t i = lane; i < vecs; i += WARP) {
            const int4 a = wr[i];
            const int4 b = xq[i];
            int32_t d = __dp4a(a.x, b.x, 0);
            d = __dp4a(a.y, b.y, d);
            d = __dp4a(a.z, b.z, d);
            d = __dp4a(a.w, b.w, d);
            acc += (float)d * (__half2float(sr[i / 2]) * xs[i / 2]);
        }
#pragma unroll
        for (int o = WARP / 2; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
        if (lane == 0) y[r] = acc;
    }
}
