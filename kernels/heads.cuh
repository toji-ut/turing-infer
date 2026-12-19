// Shape of the attention heads. A module is compiled for one of them, chosen by SHAPE:
//   2128, 4128  Qwen3: 2 or 4 query heads per KV head, 128 wide
//   4256        Qwen3.5: 4 query heads of 256, of which 64 are rotated by position, and an output
//               gate: every query head is followed by 256 gate values
#pragma once
#include "common.cuh"

constexpr int H = SHAPE / 1000;     // query heads per KV head
constexpr int HEAD = SHAPE % 1000;  // head dimension
constexpr bool GATED = HEAD == 256;
constexpr int ROPE = GATED ? 64 : HEAD;            // rotated dimensions
constexpr int Q_STRIDE = GATED ? 2 * HEAD : HEAD;  // distance between projected query heads
constexpr int DIMS = HEAD / WARP;                  // dimensions per lane
constexpr int QUADS = DIMS / 4;

__device__ __forceinline__ float sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

// A lane's part of one cached key or value.
__device__ __forceinline__ void unpack_half(const uint2* b, float* f) {
#pragma unroll
    for (int i = 0; i < QUADS; ++i) {
        const float2 x = __half22float2(*(const __half2*)&b[i].x);
        const float2 y = __half22float2(*(const __half2*)&b[i].y);
        f[i * 4 + 0] = x.x, f[i * 4 + 1] = x.y, f[i * 4 + 2] = y.x, f[i * 4 + 3] = y.y;
    }
}
__device__ __forceinline__ void load_half(const __half* row, int lane, float* f) {
    uint2 b[QUADS];
    if constexpr (QUADS == 1) {
        b[0] = ((const uint2*)row)[lane];
    } else {
        const uint4 v = ((const uint4*)row)[lane];
        b[0] = make_uint2(v.x, v.y), b[1] = make_uint2(v.z, v.w);
    }
    unpack_half(b, f);
}
