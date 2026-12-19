// nvcc: -maxrregcount=128
// variants: SHAPE=2128,4128,4256
// Attention for prompt processing. The register cap lets two blocks share an SM (2 x 256 threads x
// 128 registers = the whole register file), which hides latency; see E6 in docs/experiments.md.
#include "heads.cuh"

__device__ __forceinline__ void load(const float4* row, int lane, float* f) {
#pragma unroll
    for (int i = 0; i < QUADS; ++i) {
        const float4 v = row[lane * QUADS + i];
        f[i * 4 + 0] = v.x, f[i * 4 + 1] = v.y, f[i * 4 + 2] = v.z, f[i * 4 + 3] = v.w;
    }
}

// RMS norm and rotary embedding of one head spread over a warp, DIMS values per lane.
__device__ __forceinline__ void head_norm_rope(float* x, const float* weight, const float* s,
                                               const float* c, float eps) {
    float ss = x[0] * x[0];
#pragma unroll
    for (int e = 1; e < DIMS; ++e) ss += x[e] * x[e];
    const float inv = 1.0f / sqrtf(warp_sum(ss) / HEAD + eps);
#pragma unroll
    for (int e = 0; e < DIMS; ++e) x[e] *= inv * weight[e];
    // Value i pairs with i + ROPE / 2, which is APART lanes away.
    constexpr int APART = ROPE / 2 / DIMS;
    const int lane = threadIdx.x % WARP;
#pragma unroll
    for (int e = 0; e < DIMS; ++e) {
        const float o = __shfl_xor_sync(FULL, x[e], APART);
        const float r = lane & APART ? o * s[e] + x[e] * c[e] : x[e] * c[e] - o * s[e];
        if (lane < 2 * APART) x[e] = r;
    }
}

__device__ __forceinline__ void store_half(uint2* row, int lane, const float* f) {
#pragma unroll
    for (int i = 0; i < QUADS; ++i) {
        const __half2 a = __floats2half2_rn(f[i * 4], f[i * 4 + 1]);
        const __half2 b = __floats2half2_rn(f[i * 4 + 2], f[i * 4 + 3]);
        row[lane * QUADS + i] = make_uint2(*(const uint32_t*)&a, *(const uint32_t*)&b);
    }
}

// Normalizes and rotates q and k, writes q to [kv_head][token][H][HEAD] and appends k and v to the
// cache at pos0 + token. One warp per token and KV head.
extern "C" __global__ void prepare_qkv(const float4* __restrict__ qkv,
                                       const float4* __restrict__ qn, const float4* __restrict__ kn,
                                       const float* __restrict__ freq, float4* __restrict__ q,
                                       uint2* __restrict__ kc, uint2* __restrict__ vc,
                                       uint32_t kv_heads, uint32_t max_ctx, float eps,
                                       uint32_t pos0, uint32_t tokens) {
    const uint32_t i = blockIdx.x * WARPS + threadIdx.x / WARP, lane = threadIdx.x % WARP;
    const uint32_t token = i / kv_heads, g = i % kv_heads, pos = pos0 + token;
    if (token >= tokens) return;
    // Lengths of a head and of a projected query in float4.
    constexpr int LEN = HEAD / 4, Q_LEN = Q_STRIDE / 4;
    qkv += (size_t)token * kv_heads * (H * Q_LEN + 2 * LEN);
    const float4* k_in = qkv + kv_heads * H * Q_LEN;
    float s[DIMS], c[DIMS], x[DIMS], w[DIMS];
#pragma unroll
    for (int e = 0; e < DIMS; ++e)
        sincosf(pos * freq[lane % (ROPE / 2 / DIMS) * DIMS + e], &s[e], &c[e]);
    load(qn, lane, w);
#pragma unroll
    for (int h = 0; h < H; ++h) {
        load(qkv + (g * H + h) * Q_LEN, lane, x);
        head_norm_rope(x, w, s, c, eps);
        float4* to = q + (((size_t)g * tokens + token) * H + h) * LEN + lane * QUADS;
#pragma unroll
        for (int i = 0; i < QUADS; ++i)
            to[i] = make_float4(x[i * 4], x[i * 4 + 1], x[i * 4 + 2], x[i * 4 + 3]);
    }
    const size_t at = ((size_t)g * max_ctx + pos) * (HEAD / 4);
    load(k_in + g * LEN, lane, x);
    load(kn, lane, w);
    head_norm_rope(x, w, s, c, eps);
    store_half(kc + at, lane, x);
    load(k_in + (kv_heads + g) * LEN, lane, x);
    store_half(vc + at, lane, x);
}

constexpr int CHUNK = 32 * 128 / HEAD;  // past positions staged at a time
constexpr int QW = 8 * 128 / HEAD;      // query vectors per warp
constexpr int TW = QW / H;              // tokens per warp
constexpr int TILE = WARPS * TW;        // tokens per block

// Attention of TILE tokens for one KV head. Each warp keeps its QW query vectors and results in
// registers, DIMS dimensions per lane, and streams the cache past them. Softmax uses a running
// maximum per query. The cache chunk after the current one is fetched ahead.
// `qkv` is the unprocessed projection, which holds the output gates.
//
// With SPLIT, `splits` blocks share the past positions, so that a few tokens can use the whole GPU.
// Each takes every `splits`th chunk. The one that finishes last combines the partial results, so no
// block waits for another.
struct Partial {
    float z[WARPS * QW][HEAD];
    float top[WARPS * QW], sum[WARPS * QW];
};
template <bool SPLIT>
__device__ __forceinline__ void attention(const float* __restrict__ qkv,
                                          const float4* __restrict__ q,
                                          const int4* __restrict__ kc, const int4* __restrict__ vc,
                                          uint32_t* __restrict__ zq, float* __restrict__ zs,
                                          uint32_t kv_heads, uint32_t max_ctx, uint32_t pos0,
                                          uint32_t tokens, uint32_t splits, Partial* partials,
                                          uint32_t* arrived) {
    __shared__ uint2 sk[CHUNK][WARP][QUADS], sv[CHUNK][WARP][QUADS];
    __shared__ float4 sp[WARPS][CHUNK][QW / 4];
    const int t = threadIdx.x, warp = t / WARP, lane = t % WARP;
    const uint32_t group = SPLIT ? blockIdx.x / splits : blockIdx.x;
    const uint32_t split = SPLIT ? blockIdx.x % splits : 0, step = SPLIT ? splits * CHUNK : CHUNK;
    const uint32_t tiles = (tokens + TILE - 1) / TILE, g = group / tiles;
    const uint32_t tile0 = group % tiles * TILE, first = tile0 + warp * TW;
    const uint32_t tile_end = pos0 + min(tile0 + TILE, tokens);  // positions any warp needs
    const uint32_t end = pos0 + min(first + TW, tokens);        // positions this warp needs
    const bool active = first < tokens;
    kc += (size_t)g * max_ctx * (HEAD / 8);
    vc += (size_t)g * max_ctx * (HEAD / 8);

    float qv[QW][DIMS], acc[QW][DIMS], top[QW], sum[QW];
#pragma unroll
    for (int j = 0; j < QW; ++j) {
        const uint32_t token = min(first + j / H, tokens - 1);
        load(q + (((size_t)g * tokens + token) * H + j % H) * (HEAD / 4), lane, qv[j]);
#pragma unroll
        for (int e = 0; e < DIMS; ++e) qv[j][e] *= 1.0f / sqrtf((float)HEAD), acc[j][e] = 0.0f;
        top[j] = -INFINITY, sum[j] = 0.0f;
    }

    // CHUNK positions x 2 HEAD bytes = 512 16-byte pieces, 2 per thread. Loops below always cover a
    // whole chunk, so positions past the end must be finite; their weight is 0.
    int4 kn[2], vn[2];
    auto fetch = [&](uint32_t p) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t at = p * (HEAD / 8) + i * THREADS + t;
            if (p + (i * THREADS + t) / (HEAD / 8) < tile_end)
                kn[i] = kc[at], vn[i] = vc[at];
            else
                kn[i] = vn[i] = make_int4(0, 0, 0, 0);
        }
    };
    fetch(split * CHUNK);
#pragma unroll 1
    for (uint32_t p0 = split * CHUNK; p0 < tile_end; p0 += step) {
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            ((int4*)sk)[i * THREADS + t] = kn[i];
            ((int4*)sv)[i * THREADS + t] = vn[i];
        }
        __syncthreads();
        if (p0 + step < tile_end) fetch(p0 + step);
        if (!active || p0 >= end) continue;

#pragma unroll 4
        for (uint32_t p = 0; p < CHUNK; ++p) {
            float k[DIMS], s[QW];
            unpack_half(sk[p][lane], k);
#pragma unroll
            for (int j = 0; j < QW; ++j) {
                s[j] = qv[j][0] * k[0];
#pragma unroll
                for (int e = 1; e < DIMS; ++e) s[j] += qv[j][e] * k[e];
            }
            const float r = warp_sums<QW>(s);
            ((float*)sp[warp][p])[lane % QW] = r;  // same value on 4 lanes; cheaper than a branch
        }

        // Softmax weights: lane p handles position p0 + p.
#pragma unroll
        for (int j = 0; j < QW; ++j) {
            const bool seen = lane < CHUNK && p0 + lane <= pos0 + first + j / H;
            float* at = (float*)sp[warp][lane % CHUNK] + j;
            const float s = seen ? *at : -INFINITY;
            const float m = fmaxf(top[j], warp_max(s, WARP));
            const float w = seen ? expf(s - m) : 0.0f;
            // top = -inf only before the first chunk, where acc and sum are 0. With SPLIT, a block
            // may see only positions after the token, so that m = -inf too.
            const float old = SPLIT && top[j] == -INFINITY ? 0.0f : expf(top[j] - m);
            top[j] = m;
            sum[j] = sum[j] * old + warp_sum(w);
#pragma unroll
            for (int e = 0; e < DIMS; ++e) acc[j][e] *= old;
            if (lane < CHUNK) *at = w;
        }

#pragma unroll 4
        for (uint32_t p = 0; p < CHUNK; ++p) {
            float v[DIMS];
            unpack_half(sv[p][lane], v);
#pragma unroll
            for (int i = 0; i < QW / 4; ++i) {
                const float4 w = sp[warp][p][i];
#pragma unroll
                for (int e = 0; e < DIMS; ++e) {
                    acc[i * 4 + 0][e] += w.x * v[e];
                    acc[i * 4 + 1][e] += w.y * v[e];
                    acc[i * 4 + 2][e] += w.z * v[e];
                    acc[i * 4 + 3][e] += w.w * v[e];
                }
            }
        }
    }
    if (SPLIT) {
        __shared__ uint32_t last;
        volatile Partial* all = partials + group * splits;
        if (active) {
#pragma unroll
            for (int j = 0; j < QW; ++j) {
                const int query = warp * QW + j;
#pragma unroll
                for (int e = 0; e < DIMS; ++e) all[split].z[query][lane * DIMS + e] = acc[j][e];
                if (lane == 0) all[split].top[query] = top[j], all[split].sum[query] = sum[j];
            }
        }
        // Publish this block's partial before announcing it.
        __threadfence();
        __syncthreads();
        if (t == 0) {
            last = atomicAdd(arrived + group, 1) == splits - 1;
            if (last) arrived[group] = 0;
            __threadfence();
        }
        __syncthreads();
        if (!last || !active) return;
#pragma unroll
        for (int j = 0; j < QW; ++j) {
            const int query = warp * QW + j;
            float m = -INFINITY;
            for (uint32_t i = 0; i < splits; ++i) m = fmaxf(m, all[i].top[query]);
            sum[j] = 0.0f;
#pragma unroll
            for (int e = 0; e < DIMS; ++e) acc[j][e] = 0.0f;
#pragma unroll 1
            for (uint32_t i = 0; i < splits; ++i) {
                const float f = expf(all[i].top[query] - m);
                sum[j] += all[i].sum[query] * f;
#pragma unroll
                for (int e = 0; e < DIMS; ++e) acc[j][e] += all[i].z[query][lane * DIMS + e] * f;
            }
        }
    }
    if (!active) return;

#pragma unroll
    for (int j = 0; j < QW; ++j) {
        const uint32_t token = first + j / H;
        const float f = 1.0f / sum[j];
        const uint32_t h = g * H + j % H;
        float z[DIMS], m = 0.0f;
        if (GATED) {
            const size_t width = (size_t)kv_heads * (H * Q_STRIDE + 2 * HEAD);
            load((const float4*)(qkv + min(token, tokens - 1) * width + h * Q_STRIDE + HEAD), lane,
                 z);
        }
#pragma unroll
        for (int e = 0; e < DIMS; ++e) {
            z[e] = acc[j][e] * f * (GATED ? sigmoid(z[e]) : 1.0f);
            m = fmaxf(m, fabsf(z[e]));
        }
        m = warp_max(m, WARP / DIMS);
        const float scale = m / 127.0f;
        if (token >= tokens) continue;
        const size_t at = ((size_t)token * kv_heads * H + h) * (HEAD / 4) + lane * QUADS;
#pragma unroll
        for (int i = 0; i < QUADS; ++i)
            zq[at + i] = pack(make_float4(z[i * 4], z[i * 4 + 1], z[i * 4 + 2], z[i * 4 + 3]),
                              m > 0.0f ? 1.0f / scale : 0.0f);
        if (lane % (WARP / DIMS) == 0) zs[at / 8] = scale;
    }
}

extern "C" __global__ void attention_batch(const float* qkv, const float4* q, const int4* kc,
                                           const int4* vc, uint32_t* zq, float* zs,
                                           uint32_t kv_heads, uint32_t max_ctx, uint32_t pos0,
                                           uint32_t tokens) {
    attention<false>(qkv, q, kc, vc, zq, zs, kv_heads, max_ctx, pos0, tokens, 1, nullptr, nullptr);
}

extern "C" __global__ void attention_split(const float* qkv, const float4* q, const int4* kc,
                                           const int4* vc, uint32_t* zq, float* zs,
                                           uint32_t kv_heads, uint32_t max_ctx, uint32_t pos0,
                                           uint32_t tokens, uint32_t splits, Partial* partials,
                                           uint32_t* arrived) {
    attention<true>(qkv, q, kc, vc, zq, zs, kv_heads, max_ctx, pos0, tokens, splits, partials,
                    arrived);
}
