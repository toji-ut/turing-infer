// variants: SHAPE=2128,4128,4256
// Attention of one decode step.
#include "heads.cuh"

constexpr int AT_ONCE = THREADS / HEAD;  // heads a block has threads for
constexpr int ROUNDS = H / AT_ONCE;

// RMS norm and rotary embedding of one head held in shared memory, done by threads 0..HEAD-1.
__device__ __forceinline__ void norm_rope(float* x, const float* weight, const float* freq,
                                          float pos, float eps, float* tmp) {
    const int t = threadIdx.x;
    const float v = t < HEAD ? x[t] : 0.0f;
    const float inv = 1.0f / sqrtf(block_sum(v * v, tmp) / HEAD + eps);
    if (t < HEAD) x[t] = v * inv * weight[t];
    __syncthreads();
    if (t < ROPE / 2) {
        float s, c;
        sincosf(pos * freq[t], &s, &c);
        const float a = x[t], b = x[t + ROPE / 2];
        x[t] = a * c - b * s;
        x[t + ROPE / 2] = a * s + b * c;
    }
    __syncthreads();
}

// Partial attention result of one block.
struct Partial {
    float z[H][HEAD];
    float top[H];
    float sum[H];
};

// Attention for one KV head and its H query heads: q/k norm, RoPE, KV-cache append, softmax in
// one streaming pass, and quantization of the result.
//
// Up to `max_splits` blocks share the positions of a KV head. The number in use grows with the
// context; the others exit at once. Whichever block finishes last combines the partial results,
// so no block ever waits for another. Cache layout: [kv_head][position][HEAD] in fp16.
extern "C" __global__ void attention_step(const float* __restrict__ qkv,
                                          const float* __restrict__ qn,
                                          const float* __restrict__ kn,
                                          const float* __restrict__ freq, __half* __restrict__ kc,
                                          __half* __restrict__ vc,
                                          const uint32_t* __restrict__ pos_ptr, Partial* partials,
                                          uint32_t* arrived, int8_t* __restrict__ zq,
                                          float* __restrict__ zs, uint32_t kv_heads,
                                          uint32_t max_ctx, float eps, uint32_t max_splits,
                                          uint32_t split_size) {
    __shared__ float q[H][HEAD];
    __shared__ float k[HEAD];
    __shared__ float tmp[WARPS];
    __shared__ float part[H][WARPS][HEAD];
    __shared__ float part_top[H][WARPS];
    __shared__ float part_sum[H][WARPS];
    __shared__ uint32_t last;
    const int t = threadIdx.x, warp = t / WARP, lane = t % WARP;
    const uint32_t g = blockIdx.x / max_splits, split = blockIdx.x % max_splits, pos = *pos_ptr;
    const uint32_t splits = min(max_splits, pos / split_size + 1);
    if (split >= splits) return;
    const float* k_in = qkv + (size_t)kv_heads * H * Q_STRIDE;
    const float* v_in = k_in + (size_t)kv_heads * HEAD;
    kc += (size_t)g * max_ctx * HEAD;
    vc += (size_t)g * max_ctx * HEAD;

#pragma unroll
    for (int o = 0; o < ROUNDS; ++o) {
        const int h = o * AT_ONCE + t / HEAD;
        q[h][t % HEAD] = qkv[(g * H + h) * Q_STRIDE + t % HEAD];
    }
    if (t < HEAD) k[t] = k_in[g * HEAD + t];
    __syncthreads();
    for (int h = 0; h < H; ++h) norm_rope(q[h], qn, freq, pos, eps, tmp);
    if (split == 0) {
        norm_rope(k, kn, freq, pos, eps, tmp);
        if (t < HEAD) {
            kc[(size_t)pos * HEAD + t] = __float2half(k[t]);
            vc[(size_t)pos * HEAD + t] = __float2half(v_in[g * HEAD + t]);
        }
        // Make the new entry visible to the other threads of this block before they read it.
        __threadfence();
        __syncthreads();
    }

    // Each warp streams every (8 * splits)th past position; a lane holds DIMS dimensions.
    // The new position is read only by the block that wrote it.
    float acc[H][DIMS] = {};
    float top[H], sum[H] = {};
#pragma unroll
    for (int h = 0; h < H; ++h) top[h] = -INFINITY;
    const float inv_sqrt = 1.0f / sqrtf((float)HEAD);
    const uint32_t stride = WARPS * splits;
    uint32_t p = split * WARPS + warp;
    const bool takes_new = split == 0 && warp == 0;
    while (true) {
        if (p >= pos) {
            if (!takes_new || p == UINT32_MAX) break;
            p = pos;
        }
        float kp[DIMS], vp[DIMS];
        load_half(kc + (size_t)p * HEAD, lane, kp);
        load_half(vc + (size_t)p * HEAD, lane, vp);
#pragma unroll
        for (int h = 0; h < H; ++h) {
            const float* qh = q[h] + lane * DIMS;
            float dot = qh[0] * kp[0];
#pragma unroll
            for (int e = 1; e < DIMS; ++e) dot += qh[e] * kp[e];
            const float s = warp_sum(dot) * inv_sqrt;
            const float m = fmaxf(top[h], s);
            const float old = expf(top[h] - m), w = expf(s - m);
            top[h] = m;
            sum[h] = sum[h] * old + w;
#pragma unroll
            for (int e = 0; e < DIMS; ++e) acc[h][e] = acc[h][e] * old + w * vp[e];
        }
        p = p == pos ? UINT32_MAX : p + stride;
    }
#pragma unroll
    for (int h = 0; h < H; ++h) {
#pragma unroll
        for (int e = 0; e < DIMS; ++e) part[h][warp][lane * DIMS + e] = acc[h][e];
        if (lane == 0) {
            part_top[h][warp] = top[h];
            part_sum[h][warp] = sum[h];
        }
    }
    __syncthreads();

    // Combine the warps. A warp without positions has top = -inf and weight 0. If the whole block
    // has none, m is -inf too and the difference would be NaN, so that case is tested explicitly.
    // A block has threads for AT_ONCE heads at a time.
    const int e = t % HEAD;
    float m[ROUNDS], z[ROUNDS], total[ROUNDS];
#pragma unroll
    for (int o = 0; o < ROUNDS; ++o) {
        const int h = o * AT_ONCE + t / HEAD;
        m[o] = -INFINITY, z[o] = total[o] = 0.0f;
        for (int w = 0; w < WARPS; ++w) m[o] = fmaxf(m[o], part_top[h][w]);
        for (int w = 0; w < WARPS; ++w) {
            const float f = part_top[h][w] == -INFINITY ? 0.0f : expf(part_top[h][w] - m[o]);
            total[o] += part_sum[h][w] * f;
            z[o] += part[h][w][e] * f;
        }
    }

    if (splits > 1) {
        volatile Partial* mine = partials + g * max_splits;
#pragma unroll
        for (int o = 0; o < ROUNDS; ++o) {
            const int h = o * AT_ONCE + t / HEAD;
            mine[split].z[h][e] = z[o];
            if (e == 0) {
                mine[split].top[h] = m[o];
                mine[split].sum[h] = total[o];
            }
        }
        // Publish this block's partial before announcing it.
        __threadfence();
        __syncthreads();
        if (t == 0) {
            last = atomicAdd(arrived + g, 1) == splits - 1;
            if (last) arrived[g] = 0;
            __threadfence();
        }
        __syncthreads();
        if (!last) return;
#pragma unroll
        for (int o = 0; o < ROUNDS; ++o) {
            const int h = o * AT_ONCE + t / HEAD;
            m[o] = -INFINITY, z[o] = total[o] = 0.0f;
            for (uint32_t i = 0; i < splits; ++i) m[o] = fmaxf(m[o], mine[i].top[h]);
            for (uint32_t i = 0; i < splits; ++i) {
                const float f = expf(mine[i].top[h] - m[o]);
                total[o] += mine[i].sum[h] * f;
                z[o] += mine[i].z[h][e] * f;
            }
        }
    }
#pragma unroll
    for (int o = 0; o < ROUNDS; ++o) {
        const uint32_t h = g * H + o * AT_ONCE + t / HEAD, at = h * HEAD + e;
        float v = z[o] / total[o];
        if (GATED) v *= sigmoid(qkv[h * Q_STRIDE + HEAD + e]);
        const float peak = warp_max(fabsf(v), WARP), scale = peak / 127.0f;
        zq[at] = (int8_t)quant(v, peak > 0.0f ? 1.0f / scale : 0.0f);
        if (lane == 0) zs[at / 32] = scale;
    }
}
