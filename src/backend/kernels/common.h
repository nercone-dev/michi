// Device kernels shared by the GPU runtimes (HIP and CUDA).
//
// Semantics of every kernel are defined by the matching operation of the
// `Backend` trait (src/backend/mod.rs); the CPU backend is the reference.
// BF16 values are handled as raw 16-bit patterns. Every reduction runs in a
// fixed order, so results are deterministic (no floating-point atomics).
//
// The including file provides the runtime headers and
// `SHFL_XOR(value, lane_mask, width)`: a butterfly shuffle over all lanes of
// a warp (wave).

#ifndef MICHI_KERNELS_COMMON_H
#define MICHI_KERNELS_COMMON_H

#ifndef SHFL_XOR
#error "define SHFL_XOR before including common.h"
#endif

#include <stdint.h>

typedef unsigned short bf16;

// Stop the kernel with an error (a launch that breaks a kernel's contract).
#if defined(__HIP__)
#define DEVICE_TRAP() __builtin_trap()
#else
#define DEVICE_TRAP() __trap()
#endif

__device__ __forceinline__ float bf2f(bf16 v) {
    return __uint_as_float(((unsigned int)v) << 16);
}

// Round to nearest even; NaN stays NaN (quiet). Written as a select rather
// than an early return, which compilers turn into a divergent branch.
__device__ __forceinline__ bf16 f2bf(float f) {
    const unsigned int u = __float_as_uint(f);
    const unsigned int rounded = (u + 0x7fffu + ((u >> 16) & 1u)) >> 16;
    const unsigned int nan = (u >> 16) | 0x40u;
    return (bf16)((u & 0x7fffffffu) > 0x7f800000u ? nan : rounded);
}

// Sum over the whole block. `shared` must hold at least 64 floats. All threads
// receive the result.
__device__ float block_sum(float v, float* shared) {
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    const int warps = (blockDim.x + warpSize - 1) / warpSize;
    for (int o = warpSize / 2; o > 0; o /= 2) v += SHFL_XOR(v, o, warpSize);
    __syncthreads();
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    float total = 0.0f;
    for (int i = 0; i < warps; i++) total += shared[i];
    return total;
}

__device__ float block_max(float v, float* shared) {
    const int lane = threadIdx.x % warpSize;
    const int warp = threadIdx.x / warpSize;
    const int warps = (blockDim.x + warpSize - 1) / warpSize;
    for (int o = warpSize / 2; o > 0; o /= 2) v = fmaxf(v, SHFL_XOR(v, o, warpSize));
    __syncthreads();
    if (lane == 0) shared[warp] = v;
    __syncthreads();
    float m = -INFINITY;
    for (int i = 0; i < warps; i++) m = fmaxf(m, shared[i]);
    return m;
}

extern "C" __global__ void to_bf16(const float* src, bf16* dst, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        dst[i] = f2bf(src[i]);
    }
}

// dst[i] += src[i]
extern "C" __global__ void add_f32(const float* src, float* dst, long n) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        dst[i] += src[i];
    }
}

// Split-K matrix products (`Gpu::gemm`): c = beta * c + sum of `parts`
// partial products in order. `parts` is [parts, m, n] packed; c is [m, n]
// with leading dimension ldc. beta == 0 ignores the previous c.
extern "C" __global__ void sum_parts(const float* part, float* c, long m, int n, long ldc, int parts, float beta) {
    const long total = m * n;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (long)gridDim.x * blockDim.x) {
        float acc = 0.0f;
        for (int p = 0; p < parts; p++) acc += part[p * total + i];
        float* dst = c + (i / n) * ldc + i % n;
        *dst = beta == 0.0f ? acc : beta * *dst + acc;
    }
}

// The same for partial products of the transposed problem: c[i][j] = beta *
// c[i][j] + sum over p of part[p][j][i], with `parts` [parts, n, m] packed.
// grid = (ceil(m / 32), ceil(n / 32)), block = 256
extern "C" __global__ void sum_parts_t(const float* part, float* c, int m, int n, long ldc, int parts, float beta) {
    __shared__ float tile[32][33];
    const int i0 = blockIdx.x * 32, j0 = blockIdx.y * 32;
    const int tx = threadIdx.x % 32, ty = threadIdx.x / 32;
    const long mn = (long)m * n;
    for (int r = ty; r < 32; r += 8) {
        const int j = j0 + r, i = i0 + tx;
        float acc = 0.0f;
        if (j < n && i < m) {
            for (int p = 0; p < parts; p++) acc += part[p * mn + (long)j * m + i];
        }
        tile[r][tx] = acc;
    }
    __syncthreads();
    for (int r = ty; r < 32; r += 8) {
        const int i = i0 + r, j = j0 + tx;
        if (i < m && j < n) {
            float* dst = c + (long)i * ldc + j;
            const float acc = tile[tx][r];
            *dst = beta == 0.0f ? acc : beta * *dst + acc;
        }
    }
}

// grid.x = ceil(n / chunk); partial[b] = sum of x[i]^2 over chunk b, in a
// fixed order.
extern "C" __global__ void sum_squares(const float* x, float* partial, long n, int chunk) {
    __shared__ float shared[64];
    const long start = (long)blockIdx.x * chunk;
    long end = start + chunk;
    if (end > n) end = n;
    float acc = 0.0f;
    for (long i = start + threadIdx.x; i < end; i += blockDim.x) acc += x[i] * x[i];
    acc = block_sum(acc, shared);
    if (threadIdx.x == 0) partial[blockIdx.x] = acc;
}

// Single IEEE operations (round to nearest even) that are never fused into
// FMAs. nvcc never fuses its `__f*_rn` intrinsics. HIP defines them as plain
// `a * b` and `a + b`, which clang fuses under hipcc's default
// `-ffp-contract=fast`, so under HIP the operations are written here with
// contraction off. (`__HIP__`, not `__clang__`: nvcc may define `__clang__`
// when its host compiler is clang, and ignores clang's pragma.) Division and `sqrtf` are correctly rounded under both
// compilers' default flags (hipcc `-fhip-fp32-correctly-rounded-divide-sqrt`,
// nvcc `-prec-div=true -prec-sqrt=true`); HIP's `__fsqrt_rn` is not (ROCm
// 7.2, measured on gfx1200).
#if defined(__HIP__)
__device__ __forceinline__ float add_rn(float a, float b) {
#pragma clang fp contract(off)
    return a + b;
}
__device__ __forceinline__ float mul_rn(float a, float b) {
#pragma clang fp contract(off)
    return a * b;
}
__device__ __forceinline__ float div_rn(float a, float b) {
#pragma clang fp contract(off)
    return a / b;
}
#else
__device__ __forceinline__ float add_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float mul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float div_rn(float a, float b) { return __fdiv_rn(a, b); }
#endif

// One AdamW update (`AdamWStep` in src/backend/mod.rs) with the operations of
// the CPU reference, in its order, so every element is bitwise equal to it.
extern "C" __global__ void adamw(float* p, float* m, float* v, const float* g, bf16* w, long n, float clip,
                                 float beta1, float beta2, float step, float bc2_sqrt, float eps, float decay) {
    const float c1 = add_rn(1.0f, -beta1), c2 = add_rn(1.0f, -beta2);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        const float gi = mul_rn(g[i], clip);
        const float mi = add_rn(mul_rn(beta1, m[i]), mul_rn(c1, gi));
        const float vi = add_rn(mul_rn(beta2, v[i]), mul_rn(mul_rn(c2, gi), gi));
        float pi = p[i];
        pi = add_rn(pi, -mul_rn(decay, pi));
        const float den = add_rn(div_rn(sqrtf(vi), bc2_sqrt), eps);
        pi = add_rn(pi, -div_rn(mul_rn(step, mi), den));
        m[i] = mi;
        v[i] = vi;
        p[i] = pi;
        w[i] = f2bf(pi);
    }
}

// One momentum step (`NesterovStep` in src/backend/mod.rs) with the
// operations of the CPU reference, in its order.
extern "C" __global__ void nesterov(float* m, const float* g, float* u, long n, float clip, float beta) {
    const float c = add_rn(1.0f, -beta);
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        const float gi = mul_rn(g[i], clip);
        const float mi = add_rn(mul_rn(beta, m[i]), mul_rn(c, gi));
        m[i] = mi;
        u[i] = add_rn(mul_rn(beta, mi), mul_rn(c, gi));
    }
}

// grid = (parts, batch). partial[b * parts + j] = sum of the squares of the
// elements of chunk j of vector b (each vector has n elements), in a fixed
// order.
extern "C" __global__ void sum_squares_batch(const float* x, float* partial, long n, int chunk, int parts) {
    __shared__ float shared[64];
    const float* xb = x + (long)blockIdx.y * n;
    const long start = (long)blockIdx.x * chunk;
    long end = start + chunk;
    if (end > n) end = n;
    float acc = 0.0f;
    for (long i = start + threadIdx.x; i < end; i += blockDim.x) acc += xb[i] * xb[i];
    acc = block_sum(acc, shared);
    if (threadIdx.x == 0) partial[(long)blockIdx.y * parts + blockIdx.x] = acc;
}

// grid = (blocks, batch). y = bf16(x / (sqrt(sum of the parts of the vector)
// + eps)) for each of the `batch` vectors of n elements (`Backend::normalize`);
// every block sums the parts of its vector in the same order.
extern "C" __global__ void normalize(const float* x, const float* partial, bf16* y, long n, int parts, float eps) {
    const float* pb = partial + (long)blockIdx.y * parts;
    float total = 0.0f;
    for (int j = 0; j < parts; j++) total += pb[j];
    const float den = add_rn(sqrtf(total), eps);
    const long base = (long)blockIdx.y * n;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        y[base + i] = f2bf(div_rn(x[base + i], den));
    }
}

// NorMuon's neuron-wise normalisation (`RowNormStep` in src/backend/mod.rs),
// in three kernels. grid = (rows, batch): for each row r of the `batch`
// matrices of rows x cols in o, the sum of squares (fixed order), the new
// statistic v[r], the denominator d[r] and the share t[r] = ss / d^2, with
// the operations of `RowNormStep::row` in its order.
extern "C" __global__ void row_stats(const bf16* o, float* v, float* d, float* t, int cols, float beta, float eps) {
    __shared__ float shared[64];
    const long r = (long)blockIdx.y * gridDim.x + blockIdx.x;
    const bf16* row = o + r * cols;
    float acc = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        const float x = bf2f(row[j]);
        acc += x * x;
    }
    acc = block_sum(acc, shared);
    if (threadIdx.x == 0) {
        const float vr = add_rn(mul_rn(beta, v[r]), mul_rn(add_rn(1.0f, -beta), div_rn(acc, (float)cols)));
        const float dr = add_rn(sqrtf(vr), eps);
        v[r] = vr;
        d[r] = dr;
        t[r] = div_rn(acc, mul_rn(dr, dr));
    }
}

// grid = (batch). den[b] = `RowNormStep::matrix` of the sum of the shares t
// of matrix b (fixed order).
extern "C" __global__ void row_total(const float* t, float* den, int rows, int cols, float eps) {
    __shared__ float shared[64];
    const float* tb = t + (long)blockIdx.x * rows;
    float acc = 0.0f;
    for (int r = threadIdx.x; r < rows; r += blockDim.x) acc += tb[r];
    acc = block_sum(acc, shared);
    if (threadIdx.x == 0) den[blockIdx.x] = add_rn(sqrtf(div_rn(acc, (float)((long)rows * cols))), eps);
}

// grid = (blocks, batch). o = bf16((o / d[row]) / den[b]).
extern "C" __global__ void row_scale(bf16* o, const float* d, const float* den, int rows, int cols) {
    const long n = (long)rows * cols;
    const long base = (long)blockIdx.y * n;
    const float db = den[blockIdx.y];
    const float* dr = d + (long)blockIdx.y * rows;
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        o[base + i] = f2bf(div_rn(div_rn(bf2f(o[base + i]), dr[i / cols]), db));
    }
}

// One step along a direction (`DescentStep` in src/backend/mod.rs) with the
// operations of the CPU reference, in its order.
extern "C" __global__ void descend(float* p, const bf16* d, bf16* w, long n, float step, float decay) {
    for (long i = (long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (long)gridDim.x * blockDim.x) {
        float pi = p[i];
        pi = add_rn(pi, -mul_rn(decay, pi));
        pi = add_rn(pi, -mul_rn(step, bf2f(d[i])));
        p[i] = pi;
        w[i] = f2bf(pi);
    }
}

// grid.x = rows
extern "C" __global__ void embedding(const int* ids, const bf16* table, bf16* out, long n, int e, int accumulate) {
    const long r = blockIdx.x;
    if (r >= n) return;
    const bf16* src = table + (long)ids[r] * e;
    bf16* dst = out + r * e;
    for (int c = threadIdx.x; c < e; c += blockDim.x) {
        float v = bf2f(src[c]);
        if (accumulate) v += bf2f(dst[c]);
        dst[c] = f2bf(v);
    }
}

// Embedding backward (`Backend::embedding_bwd`) as a counting sort of the
// rows by id followed by one sum per id over its rows. The sort is stable
// and integer-only, and the sum has a fixed order (`embed_sum`), so the
// result is deterministic.
//
// 1. embed_count:   counts[chunk][v] = rows of `chunk` with id v
// 2. embed_scan:    starts[chunk][v] = first sorted position of those rows;
//                   offsets[v] = first sorted position of id v (offsets[V] = n)
// 3. embed_scatter: sorted[starts[chunk][v] + rank] = row
// 4. embed_sum:     dtable[v] += sum of dout[sorted[offsets[v] .. offsets[v + 1]]]
//                   (frequent ids have thousands of rows: the sum runs as
//                   EMBED_LANES independent partial sums, the i-th row of an
//                   id going to partial i % EMBED_LANES, added in order at the
//                   end)
#define EMBED_CHUNK 256

// grid.x = ceil(n / EMBED_CHUNK), block = EMBED_CHUNK; `counts` [chunks, V].
extern "C" __global__ void embed_count(const int* ids, int* counts, long n, int vocab) {
    __shared__ int local[1024];
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) local[v] = 0;
    __syncthreads();
    if (blockDim.x != EMBED_CHUNK) DEVICE_TRAP();  // EMBED_CHUNK in gpu.rs must match
    const long r = (long)blockIdx.x * EMBED_CHUNK + threadIdx.x;
    // Integer counts do not depend on order. Ids outside 0..vocab (which
    // callers must not pass) are left out rather than written out of bounds.
    if (r < n && (unsigned int)ids[r] < (unsigned int)vocab) atomicAdd(&local[ids[r]], 1);
    __syncthreads();
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) counts[(long)blockIdx.x * vocab + v] = local[v];
}

// One block of 256 threads; `starts` [chunks, V], `offsets` [V + 1].
extern "C" __global__ void embed_scan(const int* counts, int* starts, int* offsets, int chunks, int vocab) {
    __shared__ int totals[1024];
    // Per id: exclusive running sum over the chunks (a thread per id).
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
        int acc = 0;
        for (int c = 0; c < chunks; c++) {
            starts[(long)c * vocab + v] = acc;
            acc += counts[(long)c * vocab + v];
        }
        totals[v] = acc;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int v = 0; v < vocab; v++) {
            offsets[v] = acc;
            acc += totals[v];
        }
        offsets[vocab] = acc;
    }
    __syncthreads();
    for (int v = threadIdx.x; v < vocab; v += blockDim.x) {
        const int base = offsets[v];
        for (int c = 0; c < chunks; c++) starts[(long)c * vocab + v] += base;
    }
}

// grid.x = ceil(n / EMBED_CHUNK), block = EMBED_CHUNK. The rank of a row is
// the number of earlier rows of its chunk with the same id.
extern "C" __global__ void embed_scatter(const int* ids, const int* starts, int* sorted, long n, int vocab) {
    __shared__ int chunk_ids[EMBED_CHUNK];
    const long r0 = (long)blockIdx.x * EMBED_CHUNK;
    const long r = r0 + threadIdx.x;
    chunk_ids[threadIdx.x] = r < n && (unsigned int)ids[r] < (unsigned int)vocab ? ids[r] : -1;
    __syncthreads();
    const int id = chunk_ids[threadIdx.x];
    if (id < 0) return;
    int rank = 0;
    for (int j = 0; j < (int)threadIdx.x; j++) rank += chunk_ids[j] == id;
    sorted[starts[(long)blockIdx.x * vocab + id] + rank] = (int)r;
}

#define EMBED_LANES 8

// grid.x = vocab, grid.y = column tiles of blockDim.x
extern "C" __global__ void embed_sum(const int* sorted, const int* offsets, const float* dout, float* dtable, int e) {
    const int v = blockIdx.x;
    const int c = blockIdx.y * blockDim.x + threadIdx.x;
    if (c >= e) return;
    const int start = offsets[v], end = offsets[v + 1];
    float acc[EMBED_LANES];
    for (int j = 0; j < EMBED_LANES; j++) acc[j] = 0.0f;
    int i = start;
    for (; i + EMBED_LANES <= end; i += EMBED_LANES) {
        for (int j = 0; j < EMBED_LANES; j++) acc[j] += dout[(long)sorted[i + j] * e + c];
    }
    for (int j = 0; i + j < end; j++) acc[j] += dout[(long)sorted[i + j] * e + c];
    float total = 0.0f;
    for (int j = 0; j < EMBED_LANES; j++) total += acc[j];
    dtable[(long)v * e + c] += total;
}

// grid.x = rows
extern "C" __global__ void rmsnorm(const bf16* x, const bf16* w, bf16* y, float* rstd, long rows, int d, float eps) {
    __shared__ float shared[64];
    const long r = blockIdx.x;
    if (r >= rows) return;
    const bf16* xr = x + r * d;
    float ss = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float v = bf2f(xr[c]);
        ss += v * v;
    }
    ss = block_sum(ss, shared);
    const float rs = rsqrtf(ss / (float)d + eps);
    if (threadIdx.x == 0) rstd[r] = rs;
    bf16* yr = y + r * d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        yr[c] = f2bf(bf2f(xr[c]) * rs * bf2f(w[c]));
    }
}

// grid.x = rows
extern "C" __global__ void rmsnorm_bwd_dx(const float* dy, const bf16* x, const bf16* w, const float* rstd, float* dx,
                                          long rows, int d) {
    __shared__ float shared[64];
    const long r = blockIdx.x;
    if (r >= rows) return;
    const float rs = rstd[r];
    float dot = 0.0f;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        dot += dy[r * d + c] * bf2f(w[c]) * bf2f(x[r * d + c]) * rs;
    }
    dot = block_sum(dot, shared) / (float)d;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        const float xhat = bf2f(x[r * d + c]) * rs;
        const float dxhat = dy[r * d + c] * bf2f(w[c]);
        dx[r * d + c] += rs * (dxhat - xhat * dot);
    }
}

// grid.x = column tiles, grid.y = row chunks of `chunk` rows. Writes partial sums.
extern "C" __global__ void rmsnorm_bwd_dw(const float* dy, const bf16* x, const float* rstd, float* partial, long rows,
                                          int d, int chunk) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    const long r0 = (long)blockIdx.y * chunk;
    long r1 = r0 + chunk;
    if (r1 > rows) r1 = rows;
    float acc = 0.0f;
    for (long r = r0; r < r1; r++) acc += dy[r * d + c] * bf2f(x[r * d + c]) * rstd[r];
    partial[(long)blockIdx.y * d + c] = acc;
}

// out[c] += sum_i partial[i * d + c], in order of i.
extern "C" __global__ void reduce_rows_add(const float* partial, float* out, int parts, int d) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= d) return;
    float acc = 0.0f;
    for (int i = 0; i < parts; i++) acc += partial[(long)i * d + c];
    out[c] += acc;
}

// Rotary embedding with the angles' cosines and sines from `table`
// ([pos_mod, head_dim / 2] pairs (cos, sin), built by the host).
// grid.x = rows
extern "C" __global__ void rope(bf16* x, const float* table, long rows, long row_stride, int heads, int head_dim,
                                int pos_mod, int inverse) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    const int half = head_dim / 2;
    const float* cs = table + (long)(r % pos_mod) * half * 2;
    bf16* row = x + r * row_stride;
    for (int t = threadIdx.x; t < heads * half; t += blockDim.x) {
        const int h = t / half;
        const int i = t % half;
        const float c = cs[2 * i];
        const float s = inverse ? -cs[2 * i + 1] : cs[2 * i + 1];
        bf16* v = row + h * head_dim;
        const float a = bf2f(v[i]);
        const float b = bf2f(v[i + half]);
        v[i] = f2bf(a * c - b * s);
        v[i + half] = f2bf(a * s + b * c);
    }
}

// grid.x = B*S rows. to_heads != 0: rows -> heads, else heads -> rows.
extern "C" __global__ void rows_heads(bf16* rows, long col, long row_stride, bf16* heads, int B, int S, int H, int hd,
                                      int to_heads) {
    const long r = blockIdx.x;
    if (r >= (long)B * S) return;
    const long b = r / S;
    const long s = r % S;
    for (int t = threadIdx.x; t < H * hd; t += blockDim.x) {
        const long h = t / hd;
        const long i = t % hd;
        bf16* rp = rows + r * row_stride + col + h * hd + i;
        bf16* hp = heads + ((b * H + h) * S + s) * hd + i;
        if (to_heads) *hp = *rp; else *rp = *hp;
    }
}

// Causal attention inside patches of P rows (`Backend::local_attn`). One
// group of 32 threads handles one (patch, head) pair. Thread `lane` holds the
// head dimensions 2 * lane, 2 * lane + 1, 64 + 2 * lane and 65 + 2 * lane
// (those below hd, which is even and at most 128) of every row of the patch
// in registers, read as pairs of BF16; dot products over the head are summed
// across the group with shuffles (`width` 32, so this also holds on wave64
// GPUs). The kernels are instantiated for every P in 1..=16, so that every
// array index is a compile-time constant and the arrays stay in registers.
#define LOCAL_MAX_P 16
#define LA_DIMS 4

__device__ __forceinline__ float group_sum(float v) {
    for (int o = 16; o > 0; o /= 2) v += SHFL_XOR(v, o, 32);
    return v;
}

// x[i][*] = this thread's dimensions of row `base + i * stride`.
template <int P>
__device__ __forceinline__ void la_load(float (&x)[P][LA_DIMS], const bf16* base, long stride, int hd, int lane) {
#pragma unroll
    for (int i = 0; i < P; i++) {
#pragma unroll
        for (int m = 0; m < 2; m++) {
            const int c = 2 * lane + 64 * m;
            float a = 0.0f, b = 0.0f;
            if (c < hd) {
                const unsigned int u = *(const unsigned int*)(base + i * stride + c);
                a = bf2f((bf16)(u & 0xffffu));
                b = bf2f((bf16)(u >> 16));
            }
            x[i][2 * m] = a;
            x[i][2 * m + 1] = b;
        }
    }
}

// Store this thread's dimensions of one row.
__device__ __forceinline__ void la_store(bf16* row, const float (&x)[LA_DIMS], int hd, int lane) {
#pragma unroll
    for (int m = 0; m < 2; m++) {
        const int c = 2 * lane + 64 * m;
        if (c < hd) {
            *(unsigned int*)(row + c) = (unsigned int)f2bf(x[2 * m]) | ((unsigned int)f2bf(x[2 * m + 1]) << 16);
        }
    }
}

__device__ __forceinline__ float la_dot(const float (&a)[LA_DIMS], const float (&b)[LA_DIMS]) {
    float acc = 0.0f;
#pragma unroll
    for (int e = 0; e < LA_DIMS; e++) acc += a[e] * b[e];
    return group_sum(acc);
}

// grid = ceil(n / P * h / groups), block = 32 * groups
template <int P>
__device__ void local_attn_p(const bf16* qkv, bf16* out, long n, int h, int hd, float scale) {
    const int lane = threadIdx.x % 32;
    const long pair = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (pair >= n / P * h) return;  // the whole group; no block barrier follows
    const long patch = pair / h;
    const int head = (int)(pair % h);
    const long d = (long)h * hd;
    const bf16* base = qkv + patch * P * 3 * d + (long)head * hd;
    float q[P][LA_DIMS], k[P][LA_DIMS], v[P][LA_DIMS];
    la_load<P>(q, base, 3 * d, hd, lane);
    la_load<P>(k, base + d, 3 * d, hd, lane);
    la_load<P>(v, base + 2 * d, 3 * d, hd, lane);
#pragma unroll
    for (int i = 0; i < P; i++) {
        float sc[P];
        float m = -INFINITY;
#pragma unroll
        for (int j = 0; j <= i; j++) {
            sc[j] = la_dot(q[i], k[j]) * scale;
            m = fmaxf(m, sc[j]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j <= i; j++) {
            sc[j] = __expf(sc[j] - m);
            sum += sc[j];
        }
        float o[LA_DIMS] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j <= i; j++) {
            const float pij = sc[j] / sum;
#pragma unroll
            for (int e = 0; e < LA_DIMS; e++) o[e] += pij * v[j][e];
        }
        la_store(out + (patch * P + i) * d + (long)head * hd, o, hd, lane);
    }
}

// grid and block as for local_attn_p
template <int P>
__device__ void local_attn_bwd_p(const bf16* qkv, const bf16* dout, bf16* dqkv, long n, int h, int hd, float scale) {
    const int lane = threadIdx.x % 32;
    const long pair = (long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (pair >= n / P * h) return;
    const long patch = pair / h;
    const int head = (int)(pair % h);
    const long d = (long)h * hd;
    const bf16* base = qkv + patch * P * 3 * d + (long)head * hd;
    float q[P][LA_DIMS], k[P][LA_DIMS], v[P][LA_DIMS], dO[P][LA_DIMS];
    la_load<P>(q, base, 3 * d, hd, lane);
    la_load<P>(k, base + d, 3 * d, hd, lane);
    la_load<P>(v, base + 2 * d, 3 * d, hd, lane);
    la_load<P>(dO, dout + patch * P * d + (long)head * hd, d, hd, lane);
    // pr[i][j] = softmax probabilities, ds[i][j] = P * (dP - dot) * scale
    // (the scale of the score product), for j <= i.
    float pr[P][P], ds[P][P];
#pragma unroll
    for (int i = 0; i < P; i++) {
        float m = -INFINITY;
#pragma unroll
        for (int j = 0; j <= i; j++) {
            pr[i][j] = la_dot(q[i], k[j]) * scale;
            m = fmaxf(m, pr[i][j]);
        }
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j <= i; j++) {
            pr[i][j] = __expf(pr[i][j] - m);
            sum += pr[i][j];
        }
        float dot = 0.0f;
#pragma unroll
        for (int j = 0; j <= i; j++) {
            pr[i][j] = pr[i][j] / sum;
            ds[i][j] = la_dot(dO[i], v[j]);
            dot += pr[i][j] * ds[i][j];
        }
#pragma unroll
        for (int j = 0; j <= i; j++) ds[i][j] = pr[i][j] * (ds[i][j] - dot) * scale;
    }
#pragma unroll
    for (int i = 0; i < P; i++) {
        float dq[LA_DIMS] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dk[LA_DIMS] = {0.0f, 0.0f, 0.0f, 0.0f};
        float dv[LA_DIMS] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j <= i; j++) {
#pragma unroll
            for (int e = 0; e < LA_DIMS; e++) dq[e] += ds[i][j] * k[j][e];
        }
#pragma unroll
        for (int a = i; a < P; a++) {
#pragma unroll
            for (int e = 0; e < LA_DIMS; e++) {
                dk[e] += ds[a][i] * q[a][e];
                dv[e] += pr[a][i] * dO[a][e];
            }
        }
        bf16* row = dqkv + (patch * P + i) * 3 * d + (long)head * hd;
        la_store(row, dq, hd, lane);
        la_store(row + d, dk, hd, lane);
        la_store(row + 2 * d, dv, hd, lane);
    }
}

#define LOCAL_ATTN_INSTANCES(P)                                                                                   \
    extern "C" __global__ void local_attn_p##P(const bf16* qkv, bf16* out, long n, int h, int hd, float scale) {  \
        local_attn_p<P>(qkv, out, n, h, hd, scale);                                                               \
    }                                                                                                             \
    extern "C" __global__ void local_attn_bwd_p##P(const bf16* qkv, const bf16* dout, bf16* dqkv, long n, int h, \
                                                   int hd, float scale) {                                         \
        local_attn_bwd_p<P>(qkv, dout, dqkv, n, h, hd, scale);                                                    \
    }

LOCAL_ATTN_INSTANCES(1)
LOCAL_ATTN_INSTANCES(2)
LOCAL_ATTN_INSTANCES(3)
LOCAL_ATTN_INSTANCES(4)
LOCAL_ATTN_INSTANCES(5)
LOCAL_ATTN_INSTANCES(6)
LOCAL_ATTN_INSTANCES(7)
LOCAL_ATTN_INSTANCES(8)
LOCAL_ATTN_INSTANCES(9)
LOCAL_ATTN_INSTANCES(10)
LOCAL_ATTN_INSTANCES(11)
LOCAL_ATTN_INSTANCES(12)
LOCAL_ATTN_INSTANCES(13)
LOCAL_ATTN_INSTANCES(14)
LOCAL_ATTN_INSTANCES(15)
LOCAL_ATTN_INSTANCES(16)

extern "C" __global__ void swiglu(const bf16* hx, bf16* a, long m, int f) {
    const long total = m * f;
    for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
        const long r = t / f;
        const long c = t % f;
        const float g = bf2f(hx[r * 2 * f + c]);
        const float u = bf2f(hx[r * 2 * f + f + c]);
        a[t] = f2bf(g / (1.0f + __expf(-g)) * u);
    }
}

extern "C" __global__ void swiglu_bwd(const bf16* hx, const bf16* da, bf16* dh, long m, int f) {
    const long total = m * f;
    for (long t = (long)blockIdx.x * blockDim.x + threadIdx.x; t < total; t += (long)gridDim.x * blockDim.x) {
        const long r = t / f;
        const long c = t % f;
        const float g = bf2f(hx[r * 2 * f + c]);
        const float u = bf2f(hx[r * 2 * f + f + c]);
        const float s = 1.0f / (1.0f + __expf(-g));
        const float d = bf2f(da[t]);
        dh[r * 2 * f + c] = f2bf(d * u * s * (1.0f + g * (1.0f - s)));
        dh[r * 2 * f + f + c] = f2bf(d * g * s);
    }
}

// grid.x = rows
extern "C" __global__ void cross_entropy(const float* logits, const int* targets, const float* weight, float* loss,
                                         bf16* dlogits, long n, int v) {
    __shared__ float shared[64];
    const long r = blockIdx.x;
    if (r >= n) return;
    const float* row = logits + r * v;
    float m = -INFINITY;
    for (int j = threadIdx.x; j < v; j += blockDim.x) m = fmaxf(m, row[j]);
    m = block_max(m, shared);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < v; j += blockDim.x) sum += __expf(row[j] - m);
    sum = block_sum(sum, shared);
    const int t = targets[r];
    const float lse = m + __logf(sum);
    if (threadIdx.x == 0) loss[r] = lse - row[t];
    const float w = weight[r];
    bf16* out = dlogits + r * v;
    for (int j = threadIdx.x; j < v; j += blockDim.x) {
        const float pj = __expf(row[j] - lse);
        out[j] = f2bf(w * (pj - (j == t ? 1.0f : 0.0f)));
    }
}

#define ROUTER_MAX_E 256

// One thread per token.
extern "C" __global__ void router(const float* logits, const float* bias, float* scores, int* idx, float* gate, long t,
                                  int e, int k) {
    const long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= t) return;
    const float* lr = logits + r * e;
    float* sr = scores + r * e;
    for (int j = 0; j < e; j++) sr[j] = 1.0f / (1.0f + __expf(-lr[j]));
    unsigned int taken[ROUTER_MAX_E / 32] = {0};
    float total = 0.0f;
    for (int a = 0; a < k; a++) {
        int best = -1;
        float best_v = -INFINITY;
        for (int j = 0; j < e; j++) {
            if (taken[j / 32] & (1u << (j % 32))) continue;
            const float v = sr[j] + bias[j];
            if (best < 0 || v > best_v) {
                best = j;
                best_v = v;
            }
        }
        taken[best / 32] |= 1u << (best % 32);
        idx[r * k + a] = best;
        total += sr[best];
    }
    // sigmoid can underflow to 0 for every selected expert; avoid 0 / 0.
    total = fmaxf(total, 1e-30f);
    for (int a = 0; a < k; a++) gate[r * k + a] = sr[idx[r * k + a]] / total;
}

// One thread per token. `aux` may be null.
extern "C" __global__ void router_bwd(const float* dgate, const float* gate, const float* scores, const int* idx,
                                      const float* aux, bf16* dlogits, long t, int e, int k) {
    const long r = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= t) return;
    const float* sr = scores + r * e;
    float total = 0.0f;
    float dot = 0.0f;
    for (int a = 0; a < k; a++) {
        total += sr[idx[r * k + a]];
        dot += dgate[r * k + a] * gate[r * k + a];
    }
    total = fmaxf(total, 1e-30f);
    float z = 0.0f;
    float cdot = 0.0f;
    if (aux) {
        for (int j = 0; j < e; j++) {
            z += sr[j];
            cdot += aux[j] * sr[j];
        }
        z = fmaxf(z, 1e-30f);
        cdot /= z;
    }
    bf16* out = dlogits + r * e;
    for (int j = 0; j < e; j++) {
        float ds = 0.0f;
        for (int a = 0; a < k; a++) {
            if (idx[r * k + a] == j) ds = (dgate[r * k + a] - dot) / total;
        }
        if (aux) ds += (aux[j] - cdot) / z;
        const float s = sr[j];
        out[j] = f2bf(ds * s * (1.0f - s));
    }
}

// grid.x = m
extern "C" __global__ void gather(const bf16* src, const int* rows, bf16* dst, long m, int d) {
    const long i = blockIdx.x;
    if (i >= m) return;
    const int r = rows[i];
    for (int c = threadIdx.x; c < d; c += blockDim.x) dst[i * d + c] = r < 0 ? (bf16)0 : src[(long)r * d + c];
}

// grid.x = tokens
extern "C" __global__ void combine_bf16(const bf16* y, const int* pos, const float* w, bf16* out, long tokens, int k,
                                        int d) {
    const long t = blockIdx.x;
    if (t >= tokens) return;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float acc = bf2f(out[t * d + c]);
        for (int j = 0; j < k; j++) {
            const float wj = w ? w[t * k + j] : 1.0f;
            acc += wj * bf2f(y[(long)pos[t * k + j] * d + c]);
        }
        out[t * d + c] = f2bf(acc);
    }
}

// grid.x = tokens
extern "C" __global__ void combine_f32(const float* y, const int* pos, const float* w, float* out, long tokens, int k,
                                       int d) {
    const long t = blockIdx.x;
    if (t >= tokens) return;
    for (int c = threadIdx.x; c < d; c += blockDim.x) {
        float acc = out[t * d + c];
        for (int j = 0; j < k; j++) {
            const float wj = w ? w[t * k + j] : 1.0f;
            acc += wj * y[(long)pos[t * k + j] * d + c];
        }
        out[t * d + c] = acc;
    }
}

// grid.x = tokens
extern "C" __global__ void combine_bwd(const float* dout, const bf16* y, const int* pos, const float* w, bf16* dy,
                                       float* dw, long tokens, int k, int d) {
    __shared__ float shared[64];
    const long t = blockIdx.x;
    if (t >= tokens) return;
    for (int j = 0; j < k; j++) {
        const long p = pos[t * k + j];
        const float wj = w[t * k + j];
        float dot = 0.0f;
        for (int c = threadIdx.x; c < d; c += blockDim.x) {
            const float g = dout[t * d + c];
            dot += g * bf2f(y[p * d + c]);
            dy[p * d + c] = f2bf(wj * g);
        }
        dot = block_sum(dot, shared);
        if (threadIdx.x == 0) dw[t * k + j] = dot;
    }
}

// delta[r] = dot(dout[r], o[r]); grid = rows, block = 32
extern "C" __global__ void attn_delta(const bf16* o, const bf16* dout, float* delta, long rows, int hd) {
    const long r = blockIdx.x;
    if (r >= rows) return;
    float acc = 0.0f;
    for (int c = threadIdx.x; c < hd; c += 32) acc += bf2f(o[r * hd + c]) * bf2f(dout[r * hd + c]);
    for (int off = 16; off > 0; off /= 2) acc += SHFL_XOR(acc, off, 32);
    if (threadIdx.x == 0) delta[r] = acc;
}

#endif
