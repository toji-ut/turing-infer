// Hardware characterization kernels. See docs/experiments.md.
#include <cstdint>

// --- interop check -------------------------------------------------------
extern "C" __global__ void axpy(float a, const float* x, const float* y, float* out, uint32_t n) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = a * x[i] + y[i];
}

// --- launch overhead -----------------------------------------------------
extern "C" __global__ void null_kernel() {}

// --- sequential read bandwidth -------------------------------------------
// Thread t reads elements t, t+T, t+2T, ... so each warp reads 512 contiguous bytes.
extern "C" __global__ void read_bw(const uint4* p, uint32_t iters, uint32_t* sink) {
    const uint64_t T = (uint64_t)gridDim.x * blockDim.x;
    const uint64_t t = (uint64_t)blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t acc = 0;
    for (uint32_t i = 0; i < iters; ++i) {
        const uint4 v = p[t + T * i];
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    // Data dependent, so the loads cannot be removed; the host checks the total.
    atomicAdd(sink, acc);
}

// --- in-kernel global barrier --------------------------------------------
// All blocks must be resident at once. A spin longer than `max_cycles` sets *err instead of
// hanging the GPU.
extern "C" __global__ void barrier_loop(volatile uint32_t* counter, volatile uint32_t* epoch,
                                        volatile uint32_t* slots, uint32_t* err, uint32_t iters,
                                        uint32_t check, uint64_t max_cycles) {
    const uint32_t n = gridDim.x;
    const uint32_t b = blockIdx.x;
    for (uint32_t e = 1; e <= iters; ++e) {
        if (check && threadIdx.x == 0) {
            slots[b] = e;
            __threadfence();
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            if (atomicAdd((uint32_t*)counter, 1) == n - 1) {
                *counter = 0;
                __threadfence();
                *epoch = e;
            } else {
                const uint64_t t0 = clock64();
                while (*epoch < e) {
                    if (*err) break;
                    if (clock64() - t0 > max_cycles) {
                        atomicAdd(err, 1);
                        break;
                    }
                }
            }
            if (check && slots[(b + 1) % n] < e) atomicAdd(err, 1);
        }
        __syncthreads();
        if (*(volatile uint32_t*)err) return;
    }
}

// --- arithmetic throughput -----------------------------------------------
extern "C" __global__ void fma_tp(float* out, float a, float b, uint32_t iters) {
    float r[8];
    for (int k = 0; k < 8; ++k) r[k] = threadIdx.x + k;
    for (uint32_t i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int k = 0; k < 8; ++k) r[k] = fmaf(r[k], a, b);
    }
    float s = 0;
    for (int k = 0; k < 8; ++k) s += r[k];
    if (s == 12345.678f) out[0] = s;
}

extern "C" __global__ void dp4a_tp(int32_t* out, int32_t a, int32_t b, uint32_t iters) {
    int32_t r[8];
    for (int k = 0; k < 8; ++k) r[k] = threadIdx.x + k + a;
    for (uint32_t i = 0; i < iters; ++i) {
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int k = 0; k < 8; ++k) r[k] = __dp4a(r[k], b, r[(k + 1) & 7]);
    }
    int32_t s = 0;
    for (int k = 0; k < 8; ++k) s ^= r[k];
    if (s == 0x7badf00d) out[0] = s;
}

// --- what runs in parallel with dp4a -------------------------------------
// 64 dp4a per iteration, plus FP multiply-adds, LD 4-byte shared loads and SH shuffles per 8 of
// them. If the extra work shares an execution unit with dp4a, the time grows with it.
template <int FP, int LD, int SH>
__device__ __forceinline__ void mix(int32_t* out, uint32_t iters, int32_t seed) {
    __shared__ int32_t sh[2048];
    const int t = threadIdx.x + seed, lane = threadIdx.x % 32;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) sh[i] = i;
    __syncthreads();
    int32_t a[8], s = 0;
    float f[8], g[4];
#pragma unroll
    for (int i = 0; i < 8; ++i) a[i] = t + i, f[i] = t * 0.1f + i, g[i & 3] = t + i;
    const float c = t * 1.0001f, d = t * 0.3f;
    const int32_t x = t * 1234567;
#pragma unroll 1
    for (uint32_t k = 0; k < iters; ++k)
#pragma unroll
        for (int u = 0; u < 8; ++u)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                a[i] = __dp4a(a[(i + 1) & 7], x, a[i]);
                if (i < FP) f[i] = fmaf(f[i], c, d);
                if (i < LD) s ^= ((volatile int32_t*)sh)[lane + (u * 8 + i) * 32];
                if (i < SH) g[i & 3] = __shfl_xor_sync(~0u, g[i & 3], 1 << (u & 3));
            }
    float z = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) s ^= a[i], z += f[i] + g[i & 3];
    if (s == 0x1234567 || z == 1.234f) out[0] = s;
}
#define MIX(NAME, FP, LD, SH)                                                     \
    extern "C" __global__ void NAME(int32_t* out, uint32_t iters, int32_t seed) { \
        mix<FP, LD, SH>(out, iters, seed);                                        \
    }
MIX(mix_dp4a, 0, 0, 0)
MIX(mix_fma2, 2, 0, 0)
MIX(mix_fma4, 4, 0, 0)
MIX(mix_fma8, 8, 0, 0)
MIX(mix_load1, 0, 1, 0)
MIX(mix_load2, 0, 2, 0)
MIX(mix_load4, 0, 4, 0)
MIX(mix_shuffle1, 0, 0, 1)
MIX(mix_shuffle2, 0, 0, 2)
MIX(mix_shuffle4, 0, 0, 4)
MIX(mix_fma4_load2, 4, 2, 0)
