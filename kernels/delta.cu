// nvcc: -maxrregcount=128 -prec-div=false -prec-sqrt=false
// Gated DeltaNet, the layer Qwen3.5 uses in place of most attention layers. Each head keeps a
// 128 x 128 matrix S that maps keys to values. For each token:
//   q, k, v   = silu(convolution over the last 4 tokens), q and k scaled to unit length
//   S         = decay * S
//   S        += strength * (v - S k) k^T     moves the value stored for k towards v
//   out       = rms_norm(S q / sqrt(128)) * silu(gate)
// decay and strength are one learned function of the token per head.
#include "common.cuh"

__device__ __forceinline__ void split(float4 v, float* f) {
    f[0] = v.x, f[1] = v.y, f[2] = v.z, f[3] = v.w;
}

constexpr int D = 128;
constexpr int ROWS = 8, COLS = 8;  // part of S that a thread holds
constexpr int MAX_TRY = 8;         // most tokens tried at once
constexpr int LOG = 3 * D + 2;     // q, k, v, alpha and beta of one tried token

// One block per head, for any number of tokens. S stays in registers between tokens: 16 lanes hold
// 8 rows, 8 x 8 values each. Only the product `fade * s` is meaningful; a running factor is cheaper
// than multiplying every value by the decay of every token. The output is quantized.
//
// `in` is [token][q | k | v | gate | alpha | beta], the stacked projections of the input, with
// `key_heads` heads in q and k and `heads` in the others. `past` holds the last 3 tokens' q, k and
// v per head, oldest first. S is stored as [head][warp][row][half of the 8 columns][lane], so that
// each warp reads contiguous memory. Heads that share a key head have copies, so blocks never interact.
//
// With TRY the tokens are guesses, so their effect on S must not last. S cannot be rewound, and a
// copy per token would take 50 MB on the 9B model. Instead, the inputs go to `log`, and the next
// call first repeats the `again` tokens of it that turned out right, stores S, and only then
// continues with its own. `log` is [head][token][LOG]. Without `tokens` this just settles S.
// NVIDIA's ReplaySSM (arXiv 2610.13778) uses the same principle.
template <bool TRY>
__device__ __forceinline__ void delta(const float* __restrict__ in, const float4* __restrict__ conv,
                                      const float* __restrict__ alpha_bias,
                                      const float* __restrict__ alpha_scale,
                                      const float* __restrict__ norm, float4* __restrict__ state,
                                      float* __restrict__ past, int8_t* __restrict__ zq,
                                      float* __restrict__ zs, uint32_t heads, uint32_t key_heads,
                                      uint32_t tokens, float eps, float* log, uint32_t again) {
    __shared__ float4 qk[2][D / 4], change[D / 4];
    __shared__ float value[D], out[D], qk_sum[WARPS], out_sum[WARPS];
    const int t = threadIdx.x, warp = t / WARP, lane = t % WARP, e = t % D;
    const bool upper = t >= D;
    const uint32_t head = blockIdx.x, kh = head % key_heads;
    const uint32_t width = (2 * key_heads + heads) * D, stride = width + heads * (D + 2);

    // Threads below 128 compute q and v, the others k and the final gate.
    const uint32_t a = (upper ? key_heads + kh : kh) * D + e;
    const uint32_t b = (upper ? width + head * D : (2 * key_heads + head) * D) + e;
    const float4 wa = conv[a], wb = conv[upper ? a : b];
    past += head * 3 * 3 * D;
    float pa[3], pb[3];
#pragma unroll
    for (int i = 0; i < 3; ++i) {
        pa[i] = past[i * 3 * D + t];
        pb[i] = upper ? 0.0f : past[i * 3 * D + 2 * D + e];
    }
    const int group = t / 16, col = lane % 16 * 2;  // rows group * 8.., columns col * 4..
    state += (head * WARPS + warp) * ROWS * 2 * WARP + lane;
    float s[ROWS][COLS], fade = 1.0f;
#pragma unroll
    for (int r = 0; r < ROWS; ++r) {
        split(state[r * 2 * WARP], s[r]);
        split(state[(r * 2 + 1) * WARP], s[r] + 4);
    }

    auto store = [&]() {
#pragma unroll
        for (int r = 0; r < ROWS; ++r) {
            const float* v = s[r];
            state[r * 2 * WARP] = make_float4(v[0] * fade, v[1] * fade, v[2] * fade, v[3] * fade);
            state[(r * 2 + 1) * WARP] =
                make_float4(v[4] * fade, v[5] * fade, v[6] * fade, v[7] * fade);
        }
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            past[i * 3 * D + t] = pa[i];
            if (!upper) past[i * 3 * D + 2 * D + e] = pb[i];
        }
    };

    // The next token's inputs are fetched while the current one is computed. The first `again`
    // come from the log.
    if (TRY) log += head * MAX_TRY * LOG;
    const uint32_t total = again + tokens;
    float na, nb, alpha, beta;
    auto fetch = [&](uint32_t i) {
        if (TRY && i < again) {
            const float* l = log + i * LOG;
            na = l[t], nb = l[2 * D + e], alpha = l[3 * D], beta = l[3 * D + 1];
            return;
        }
        const float* x = in + (i - again) * stride;
        na = x[a], nb = x[b];
        alpha = x[width + heads * D + head], beta = x[width + heads * (D + 1) + head];
        if (TRY) {
            // Threads replace only what nobody else reads. Alpha and beta follow at the end.
            float* l = log + (i - again) * LOG;
            l[t] = na;
        }
    };
    if (total > 0) fetch(0);
    const float bias = alpha_bias[head], rate = alpha_scale[head], weight = norm[e];
    for (uint32_t i = 0; i < total; ++i) {
        if (TRY && i == again && again > 0) store();
        const float ya = wa.x * pa[0] + wa.y * pa[1] + wa.z * pa[2] + wa.w * na;
        const float yb = wb.x * pb[0] + wb.y * pb[1] + wb.z * pb[2] + wb.w * nb;
        const float decay = expf(log1pf(expf(alpha + bias)) * rate);
        const float strength = 1.0f / (1.0f + expf(-beta));
        const float gate = nb / (1.0f + expf(-nb));
        pa[0] = pa[1], pa[1] = pa[2], pa[2] = na;
        pb[0] = pb[1], pb[1] = pb[2], pb[2] = nb;
        if (i + 1 < total) fetch(i + 1);

        const float x = ya / (1.0f + expf(-ya));
        ((float*)qk)[t] = x;
        if (!upper) value[e] = yb / (1.0f + expf(-yb));
        const float sum = warp_sum(x * x);
        if (lane == 0) qk_sum[warp] = sum;
        __syncthreads();
        float q[COLS], k[COLS];
        split(qk[0][col], q), split(qk[0][col + 1], q + 4);
        split(qk[1][col], k), split(qk[1][col + 1], k + 4);
        const float qi = 1.0f / sqrtf(qk_sum[0] + qk_sum[1] + qk_sum[2] + qk_sum[3] + eps);
        const float ki = 1.0f / sqrtf(qk_sum[4] + qk_sum[5] + qk_sum[6] + qk_sum[7] + eps);
#pragma unroll
        for (int e = 0; e < COLS; ++e) q[e] *= qi, k[e] *= ki;

        fade *= decay;
        if (fade < 1e-6f) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r)
#pragma unroll
                for (int e = 0; e < COLS; ++e) s[r][e] *= fade;
            fade = 1.0f;
        }
        // Of its group's rows, a lane gets the sums for row lane % 8.
        float dot[ROWS];
        auto times = [&](const float* x) {
#pragma unroll
            for (int r = 0; r < ROWS; ++r) {
                dot[r] = s[r][0] * x[0];
#pragma unroll
                for (int e = 1; e < COLS; ++e) dot[r] += s[r][e] * x[e];
            }
            return fade * warp_sums<ROWS, 16>(dot);
        };
        const int row = group * ROWS + lane % ROWS;
        ((float*)change)[row] = strength * (value[row] - times(k)) / fade;
        float c[ROWS];  // written by this warp just above
        split(change[group * 2], c), split(change[group * 2 + 1], c + 4);
#pragma unroll
        for (int r = 0; r < ROWS; ++r)
#pragma unroll
            for (int e = 0; e < COLS; ++e) s[r][e] += c[r] * k[e];
        const float y = times(q) / sqrtf((float)D);
        out[row] = y;
        const float squares = warp_sum(y * y) * 0.5f;
        if (lane == 0) out_sum[warp] = squares;
        __syncthreads();

        if (!upper || i < again) continue;
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) total += out_sum[w];
        const float z = out[e] / sqrtf(total / D + eps) * weight * gate;
        const float peak = warp_max(fabsf(z), WARP), scale = peak / 127.0f;
        const size_t at = ((size_t)(i - again) * heads + head) * D + e;
        zq[at] = (int8_t)quant(z, peak > 0.0f ? 1.0f / scale : 0.0f);
        if (lane == 0) zs[at / WARP] = scale;
    }

    if (!TRY) {
        store();
        return;
    }
    if (tokens == 0 && again > 0) store();
    // All threads are past their last read of the log.
    __syncthreads();
    for (uint32_t i = 0; i < tokens; ++i) {
        const float* x = in + i * stride;
        float* l = log + i * LOG;
        if (!upper) l[2 * D + e] = x[b];
        if (t == 0) l[3 * D] = x[width + heads * D + head];
        if (t == 1) l[3 * D + 1] = x[width + heads * (D + 1) + head];
    }
}

extern "C" __global__ void delta_net(const float* __restrict__ in, const float4* __restrict__ conv,
                                     const float* __restrict__ alpha_bias,
                                     const float* __restrict__ alpha_scale,
                                     const float* __restrict__ norm, float4* __restrict__ state,
                                     float* __restrict__ past, int8_t* __restrict__ zq,
                                     float* __restrict__ zs, uint32_t heads, uint32_t key_heads,
                                     uint32_t tokens, float eps) {
    delta<false>(in, conv, alpha_bias, alpha_scale, norm, state, past, zq, zs, heads, key_heads,
                 tokens, eps, nullptr, 0);
}

extern "C" __global__ void delta_try(const float* __restrict__ in, const float4* __restrict__ conv,
                                     const float* __restrict__ alpha_bias,
                                     const float* __restrict__ alpha_scale,
                                     const float* __restrict__ norm, float4* __restrict__ state,
                                     float* __restrict__ past, int8_t* __restrict__ zq,
                                     float* __restrict__ zs, uint32_t heads, uint32_t key_heads,
                                     uint32_t tokens, float eps, float* log, uint32_t again) {
    delta<true>(in, conv, alpha_bias, alpha_scale, norm, state, past, zq, zs, heads, key_heads,
                tokens, eps, log, again);
}
