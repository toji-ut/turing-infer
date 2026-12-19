// Small kernels for guessing tokens, see src/engine/draft.rs.
#include "common.cuh"

// y[token] = rms_norm(h[token]), one block per token.
extern "C" __global__ void norm_rows(const float* __restrict__ h, const float* __restrict__ norm,
                                     float* __restrict__ y, uint32_t d, float eps) {
    __shared__ float tmp[WARPS];
    h += (size_t)blockIdx.x * d, y += (size_t)blockIdx.x * d;
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < d; i += THREADS) ss += h[i] * h[i];
    const float inv = 1.0f / sqrtf(block_sum(ss, tmp) / d + eps);
    for (uint32_t i = threadIdx.x; i < d; i += THREADS) y[i] = h[i] * inv * norm[i];
}

// Takes the token that `lm_head` left in `best` and clears it.
extern "C" __global__ void pick(uint32_t* token, unsigned long long* best) {
    if (threadIdx.x != 0) return;
    *token = ~(uint32_t)*best;
    *best = 0;
}

// Adds exp(logit - largest logit) over the vocabulary to `sum`, in units of 2^-32, so that the
// order of the additions does not matter. The inverse is the probability of the best token.
extern "C" __global__ void confidence(const float* __restrict__ logits,
                                      const unsigned long long* __restrict__ best,
                                      unsigned long long* sum, uint32_t rows,
                                      uint32_t rows_per_block) {
    __shared__ unsigned long long local[WARPS];
    const float top = logits[~(uint32_t)*best];
    const uint32_t first = blockIdx.x * rows_per_block;
    unsigned long long v = 0;
    for (uint32_t i = first + threadIdx.x; i < min(first + rows_per_block, rows); i += THREADS)
        v += (unsigned long long)(expf(logits[i] - top) * 4294967296.0f);
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(FULL, v, o);
    if (threadIdx.x % WARP == 0) local[threadIdx.x / WARP] = v;
    __syncthreads();
    if (threadIdx.x != 0) return;
    for (int i = 1; i < WARPS; ++i) v += local[i];
    atomicAdd(sum, v);
}
