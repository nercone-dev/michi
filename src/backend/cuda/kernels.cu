// Device kernels of the CUDA backend: the shared kernels of
// `../kernels/common.h` and the softmax steps of the attention, whose matrix
// products run in cuBLASLt (see `mod.rs`).

#define SHFL_XOR(v, mask, width) __shfl_xor_sync(0xffffffffu, (v), (mask), (width))

#include "../kernels/common.h"

// Scores S (F32, already scaled) and probabilities P (BF16) are [heads, s, s];
// lse, delta are [heads, s]. Row i attends to keys j <= i; P is zero above
// the diagonal. grid = (s rows, heads), block = THREADS.

// lse[i] = log sum_{j <= i} exp(S[i, j]); P[i, j] = exp(S[i, j] - lse[i]).
extern "C" __global__ void causal_softmax_fwd(const float* S, bf16* P, float* lse, int s) {
    __shared__ float shared[64];
    const long row = (long)blockIdx.y * s + blockIdx.x;
    const int i = blockIdx.x;
    const float* sr = S + row * s;
    float m = -INFINITY;
    for (int j = threadIdx.x; j <= i; j += blockDim.x) m = fmaxf(m, sr[j]);
    m = block_max(m, shared);
    float sum = 0.0f;
    for (int j = threadIdx.x; j <= i; j += blockDim.x) sum += __expf(sr[j] - m);
    sum = block_sum(sum, shared);
    const float l = m + __logf(sum);
    if (threadIdx.x == 0) lse[row] = l;
    bf16* pr = P + row * s;
    for (int j = threadIdx.x; j < s; j += blockDim.x) pr[j] = j <= i ? f2bf(__expf(sr[j] - l)) : (bf16)0;
}

// P[i, j] = exp(S[i, j] - lse[i]) from a saved lse (the backward pass).
extern "C" __global__ void causal_softmax_p(const float* S, const float* lse, bf16* P, int s) {
    const long row = (long)blockIdx.y * s + blockIdx.x;
    const int i = blockIdx.x;
    const float* sr = S + row * s;
    const float l = lse[row];
    bf16* pr = P + row * s;
    for (int j = threadIdx.x; j < s; j += blockDim.x) pr[j] = j <= i ? f2bf(__expf(sr[j] - l)) : (bf16)0;
}

// dS[i, j] = P[i, j] * (dP[i, j] - delta[i]) with P recomputed from S in F32.
extern "C" __global__ void causal_softmax_ds(const float* S, const float* dP, const float* lse, const float* delta,
                                             bf16* dS, int s) {
    const long row = (long)blockIdx.y * s + blockIdx.x;
    const int i = blockIdx.x;
    const float* sr = S + row * s;
    const float* dr = dP + row * s;
    const float l = lse[row], d = delta[row];
    bf16* out = dS + row * s;
    for (int j = threadIdx.x; j < s; j += blockDim.x) {
        out[j] = j <= i ? f2bf(__expf(sr[j] - l) * (dr[j] - d)) : (bf16)0;
    }
}
