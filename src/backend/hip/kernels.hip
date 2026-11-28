// Device kernels of the HIP backend: the shared kernels of
// `../kernels/common.h` and the gfx12 (RDNA 4) flash attention.

#include <hip/hip_runtime.h>

#define SHFL_XOR(v, mask, width) __shfl_xor((v), (mask), (width))

#include "../kernels/common.h"

// ---------------------------------------------------------------------------
// Causal flash attention with RDNA4 (gfx12) WMMA.
//
// q, k, v, o, dq, dk, dv: [heads, s, HD] BF16; lse, delta: [heads, s] F32.
// A workgroup is FA_WAVES waves of 32 lanes; each wave owns 16 rows (queries
// in the forward and dq kernels, keys in the dk/dv kernel).
//
// WMMA 16x16x16 operand layout on gfx12 (wave32), checked on hardware:
//   A (16x16, M x K): lane l holds row l % 16, K = (l / 16) * 8 + [0, 8)
//   B (16x16, K x N): lane l holds col l % 16, K = (l / 16) * 8 + [0, 8)
//   C/D (F32, M x N): lane l holds col l % 16, rows (l / 16) * 8 + [0, 8)
//
// The products are arranged so that a D tile can be fed back as a B operand
// without a transpose: with scores computed as S^T = K Q^T (keys x queries),
// lane l holds 8 keys of query l % 16, which is exactly the B layout of P^T in
// O^T += V^T P^T. Each lane therefore owns one query column, softmax
// statistics need one shuffle between the two half-waves, and operands are
// read from LDS with 16-byte loads (transposed copies are kept where needed).
// ---------------------------------------------------------------------------

typedef short v8s __attribute__((ext_vector_type(8)));
typedef float v8f __attribute__((ext_vector_type(8)));

// A workgroup is FA_WAVES waves of 32 lanes and owns FA_ROWS rows (queries
// in the forward and dq kernels, keys in the dk/dv kernel), 16 per wave.
// The rows it attends to are staged through LDS in tiles of FA_BLOCK.
// `FLASH_WAVES` in mod.rs must match.
#define FA_WAVES 8
#define FA_ROWS (16 * FA_WAVES)
#define FA_THREADS (32 * FA_WAVES)
#define FA_BLOCK 64

__device__ __forceinline__ v8f wmma_bf16(v8s a, v8s b, v8f c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}

// 2^x with the hardware instruction (v_exp_f32): no range reduction for
// results below the normal range, which the softmax does not need (such
// probabilities round to zero in BF16 anyway).
__device__ __forceinline__ float fast_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ v8f v8f_zero() {
    v8f z = {0, 0, 0, 0, 0, 0, 0, 0};
    return z;
}

__device__ __forceinline__ v8s v8s_zero() {
    v8s z = {0, 0, 0, 0, 0, 0, 0, 0};
    return z;
}

// 16-byte aligned load / store of 8 BF16 values.
__device__ __forceinline__ v8s ld8(const bf16* p) {
    return *(const v8s*)p;
}

__device__ __forceinline__ void st8(bf16* p, v8s v) {
    *(v8s*)p = v;
}

// LDS tiles are stored with rows padded by 8 BF16 (16 bytes). A wave reads
// a WMMA operand as 16-byte pieces of 16 consecutive rows; with unpadded
// rows of 128 or 256 bytes all of them fall into the same LDS banks.
#define FA_PAD 8

// xt[h][c][r] = x[h][r][c] for x [heads, s, hd]: the operands that the WMMA
// layout needs transposed are copied once per call instead of being
// transposed into LDS for every tile.
// grid = (ceil(s / 32), ceil(hd / 32), heads), block = 256
extern "C" __global__ void __launch_bounds__(256) heads_t(const bf16* x, bf16* xt, int s, int hd) {
    __shared__ bf16 tile[32][34];
    const long h = blockIdx.z;
    x += h * s * hd;
    xt += h * s * hd;
    const int r0 = blockIdx.x * 32, c0 = blockIdx.y * 32;
    const int tx = threadIdx.x % 32, ty = threadIdx.x / 32;
    for (int i = ty; i < 32; i += 8) {
        const int r = r0 + i, c = c0 + tx;
        if (r < s && c < hd) tile[i][tx] = x[(long)r * hd + c];
    }
    __syncthreads();
    for (int i = ty; i < 32; i += 8) {
        const int c = c0 + i, r = r0 + tx;
        if (r < s && c < hd) xt[(long)c * s + r] = tile[tx][i];
    }
}

// Rows [r0, r0 + n) of a [s, HD] matrix into LDS as [n][HD + FA_PAD] (zeros
// past s).
template <int HD>
__device__ __forceinline__ void lds_rows(bf16* dst, const bf16* src, int r0, int n, int s) {
    for (int t = threadIdx.x; t < n * HD / 8; t += blockDim.x) {
        const int r = t * 8 / HD, c = t * 8 % HD;
        st8(dst + r * (HD + FA_PAD) + c, r0 + r < s ? ld8(src + (long)(r0 + r) * HD + c) : v8s_zero());
    }
}

// Columns [r0, r0 + n) of a transposed [HD, s] matrix (from `heads_t`) into
// LDS as [HD][n + FA_PAD] (zeros past s). `n` is a multiple of 8.
template <int HD>
__device__ __forceinline__ void lds_cols(bf16* dst, const bf16* src_t, int r0, int n, int s) {
    const int per_row = n / 8;
    for (int t = threadIdx.x; t < HD * per_row; t += blockDim.x) {
        const int d = t / per_row, j = (t % per_row) * 8;
        const int r = r0 + j;
        const bf16* p = src_t + (long)d * s + r;
        v8s val;
        if (r + 8 <= s && (s & 7) == 0) {
            val = ld8(p);  // aligned: s, r0 and j are multiples of 8
        } else {
            for (int i = 0; i < 8; i++) val[i] = r + i < s ? (short)p[i] : (short)0;
        }
        st8(dst + d * (n + FA_PAD) + j, val);
    }
}

// The same copies split in two halves, so that the global loads of the next
// tile can be issued before the work on the current one and the stores to
// LDS after it: `fetch_*` loads this thread's 16-byte pieces of a tile of
// `N` rows (or columns) into registers, `store_*` writes them to LDS with
// the layout of `lds_rows` (`lds_cols`). The block has `FA_THREADS` threads.

template <int HD, int N>
struct Fetched {
    static constexpr int count = (N * HD / 8 + FA_THREADS - 1) / FA_THREADS;
    v8s v[count];
};

template <int HD, int N>
__device__ __forceinline__ void fetch_rows(Fetched<HD, N>& f, const bf16* src, int r0, int s) {
    for (int i = 0; i < Fetched<HD, N>::count; i++) {
        const int t = threadIdx.x + i * FA_THREADS;
        const int r = t * 8 / HD, c = t * 8 % HD;
        f.v[i] = t < N * HD / 8 && r0 + r < s ? ld8(src + (long)(r0 + r) * HD + c) : v8s_zero();
    }
}

template <int HD, int N>
__device__ __forceinline__ void store_rows(bf16* dst, const Fetched<HD, N>& f) {
    for (int i = 0; i < Fetched<HD, N>::count; i++) {
        const int t = threadIdx.x + i * FA_THREADS;
        if (t < N * HD / 8) st8(dst + (t * 8 / HD) * (HD + FA_PAD) + t * 8 % HD, f.v[i]);
    }
}

template <int HD, int N>
__device__ __forceinline__ void fetch_cols(Fetched<HD, N>& f, const bf16* src_t, int r0, int s) {
    constexpr int per_row = N / 8;
    for (int i = 0; i < Fetched<HD, N>::count; i++) {
        const int t = threadIdx.x + i * FA_THREADS;
        const int d = t / per_row, j = (t % per_row) * 8;
        const int r = r0 + j;
        const bf16* p = src_t + (long)d * s + r;
        v8s val = v8s_zero();
        if (t < HD * per_row) {
            if (r + 8 <= s && (s & 7) == 0) {
                val = ld8(p);
            } else {
                for (int e = 0; e < 8; e++) val[e] = r + e < s ? (short)p[e] : (short)0;
            }
        }
        f.v[i] = val;
    }
}

template <int HD, int N>
__device__ __forceinline__ void store_cols(bf16* dst, const Fetched<HD, N>& f) {
    constexpr int per_row = N / 8;
    for (int i = 0; i < Fetched<HD, N>::count; i++) {
        const int t = threadIdx.x + i * FA_THREADS;
        if (t < HD * per_row) st8(dst + (t / per_row) * (N + FA_PAD) + (t % per_row) * 8, f.v[i]);
    }
}

// Query blocks of the forward and dq kernels in decreasing order of work
// (a causal block attends to all earlier keys), so that the longest run
// first and the short ones fill the tail.
__device__ __forceinline__ int query_block() {
    return gridDim.x - 1 - blockIdx.x;
}

#define FA_LDK (HD + FA_PAD)
#define FA_LDB (FA_BLOCK + FA_PAD)

// grid = (ceil(s / FA_ROWS), heads), block = FA_THREADS. `vt` is V transposed
// (`heads_t`).
template <int HD>
__device__ void flash_fwd(const bf16* q, const bf16* k, const bf16* vt, bf16* o, float* lse, int s, float scale) {
    if (blockDim.x != FA_THREADS) DEVICE_TRAP();  // FLASH_WAVES in mod.rs must match FA_WAVES
    __shared__ __attribute__((aligned(16))) bf16 ks[FA_BLOCK * FA_LDK];   // [key][dim]
    __shared__ __attribute__((aligned(16))) bf16 vts[HD * FA_LDB];       // [dim][key]
    const long head = blockIdx.y;
    q += head * s * HD;
    k += head * s * HD;
    vt += head * s * HD;
    o += head * s * HD;
    lse += head * s;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, half = lane / 16, col = lane % 16;
    const int qblock = query_block();
    const int q0 = qblock * FA_ROWS + wave * 16;
    const int query = q0 + col;

    v8s qb[HD / 16];  // B operand of S^T = K Q^T
    for (int c = 0; c < HD / 16; c++) qb[c] = query < s ? ld8(q + (long)query * HD + c * 16 + half * 8) : v8s_zero();
    v8f ot[HD / 16];  // O^T: rows are dims, the lane's column is its query
    for (int c = 0; c < HD / 16; c++) ot[c] = v8f_zero();
    // Running maximum (log2 units) and sum of the query's exponentials.
    float m = -INFINITY, l = 0.0f;
    const float scale2 = scale * 1.44269504088896341f;
    const int kend = min(s, (qblock + 1) * FA_ROWS);
    Fetched<HD, FA_BLOCK> fk, fv;
    fetch_rows<HD, FA_BLOCK>(fk, k, 0, s);
    fetch_cols<HD, FA_BLOCK>(fv, vt, 0, s);
    for (int kb = 0; kb < kend; kb += FA_BLOCK) {
        __syncthreads();
        store_rows<HD, FA_BLOCK>(ks, fk);
        store_cols<HD, FA_BLOCK>(vts, fv);
        __syncthreads();
        if (kb + FA_BLOCK < kend) {
            fetch_rows<HD, FA_BLOCK>(fk, k, kb + FA_BLOCK, s);
            fetch_cols<HD, FA_BLOCK>(fv, vt, kb + FA_BLOCK, s);
        }
        for (int sub = 0; sub < FA_BLOCK; sub += 16) {
            const int key0 = kb + sub;
            if (key0 > q0 + 15 || key0 >= s) continue;  // uniform per wave; no block barrier inside
            v8f st = v8f_zero();
            for (int c = 0; c < HD / 16; c++) st = wmma_bf16(ld8(ks + (sub + col) * FA_LDK + c * 16 + half * 8), qb[c], st);
            // Scores in log2 units: exp(scale * s - m) = exp2(scale2 * s - m2).
            float x[8], mx = -INFINITY;
            if (key0 + 15 < q0 && key0 + 16 <= s) {
                // Every key of the sub-block precedes every query of the wave.
                for (int i = 0; i < 8; i++) {
                    x[i] = st[i] * scale2;
                    mx = fmaxf(mx, x[i]);
                }
            } else {
                for (int i = 0; i < 8; i++) {
                    const int key = key0 + half * 8 + i;
                    x[i] = (key > query || key >= s) ? -INFINITY : st[i] * scale2;
                    mx = fmaxf(mx, x[i]);
                }
            }
            mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
            const float mnew = fmaxf(m, mx);
            v8s pb;
            float ps = 0.0f;
            for (int i = 0; i < 8; i++) {
                // exp2(-inf) = 0 for masked keys (mnew is finite: every
                // query's first key is unmasked in its first sub-block).
                const float p = fast_exp2(x[i] - mnew);
                ps += p;
                pb[i] = (short)f2bf(p);
            }
            ps += __shfl_xor(ps, 16, 32);
            // Rescale the accumulator only when some lane's maximum grew
            // (later sub-blocks rarely raise it).
            if (__any(mnew > m)) {
                const float alpha = fast_exp2(m - mnew);  // m = -inf: 0
                l *= alpha;
                for (int c = 0; c < HD / 16; c++) ot[c] *= alpha;
            }
            l += ps;
            m = mnew;
            for (int c = 0; c < HD / 16; c++) {
                ot[c] = wmma_bf16(ld8(vts + (c * 16 + col) * FA_LDB + sub + half * 8), pb, ot[c]);
            }
        }
    }
    if (query < s) {
        const float inv = 1.0f / l;
        for (int c = 0; c < HD / 16; c++) {
            v8s out;
            for (int i = 0; i < 8; i++) out[i] = (short)f2bf(ot[c][i] * inv);
            st8(o + (long)query * HD + c * 16 + half * 8, out);
        }
        if (half == 0) lse[query] = (m + __log2f(l)) * 0.69314718055994531f;
    }
}


// dq; grid = (ceil(s / FA_ROWS), heads), block = FA_THREADS. `kt` is K
// transposed.
template <int HD>
__device__ void flash_bwd_dq(const bf16* q, const bf16* k, const bf16* v, const bf16* dout, const float* lse,
                             const float* delta, const bf16* kt, bf16* dq, int s, float scale) {
    if (blockDim.x != FA_THREADS) DEVICE_TRAP();  // FLASH_WAVES in mod.rs must match FA_WAVES
    __shared__ __attribute__((aligned(16))) bf16 ks[FA_BLOCK * FA_LDK];  // [key][dim]
    __shared__ __attribute__((aligned(16))) bf16 vs[FA_BLOCK * FA_LDK];  // [key][dim]
    __shared__ __attribute__((aligned(16))) bf16 kts[HD * FA_LDB];      // [dim][key]
    const long head = blockIdx.y;
    q += head * s * HD;
    k += head * s * HD;
    v += head * s * HD;
    kt += head * s * HD;
    dout += head * s * HD;
    dq += head * s * HD;
    lse += head * s;
    delta += head * s;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, half = lane / 16, col = lane % 16;
    const int qblock = query_block();
    const int q0 = qblock * FA_ROWS + wave * 16;
    const int query = q0 + col;
    const bool in = query < s;

    v8s qb[HD / 16], db[HD / 16];
    for (int c = 0; c < HD / 16; c++) {
        qb[c] = in ? ld8(q + (long)query * HD + c * 16 + half * 8) : v8s_zero();
        db[c] = in ? ld8(dout + (long)query * HD + c * 16 + half * 8) : v8s_zero();
    }
    const float ql = in ? lse[query] : 0.0f, qd = in ? delta[query] : 0.0f;
    v8f dqt[HD / 16];
    for (int c = 0; c < HD / 16; c++) dqt[c] = v8f_zero();
    const int kend = min(s, (qblock + 1) * FA_ROWS);
    // Two of the three tiles are fetched ahead; a third would not fit in
    // the registers next to the accumulators (it spills).
    Fetched<HD, FA_BLOCK> fk, fv;
    fetch_rows<HD, FA_BLOCK>(fk, k, 0, s);
    fetch_rows<HD, FA_BLOCK>(fv, v, 0, s);
    for (int kb = 0; kb < kend; kb += FA_BLOCK) {
        __syncthreads();
        store_rows<HD, FA_BLOCK>(ks, fk);
        store_rows<HD, FA_BLOCK>(vs, fv);
        lds_cols<HD>(kts, kt, kb, FA_BLOCK, s);
        __syncthreads();
        if (kb + FA_BLOCK < kend) {
            fetch_rows<HD, FA_BLOCK>(fk, k, kb + FA_BLOCK, s);
            fetch_rows<HD, FA_BLOCK>(fv, v, kb + FA_BLOCK, s);
        }
        for (int sub = 0; sub < FA_BLOCK; sub += 16) {
            const int key0 = kb + sub;
            if (key0 > q0 + 15 || key0 >= s) continue;
            v8f st = v8f_zero(), dpt = v8f_zero();
            for (int c = 0; c < HD / 16; c++) {
                st = wmma_bf16(ld8(ks + (sub + col) * FA_LDK + c * 16 + half * 8), qb[c], st);
                dpt = wmma_bf16(ld8(vs + (sub + col) * FA_LDK + c * 16 + half * 8), db[c], dpt);
            }
            v8s dsb;
            for (int i = 0; i < 8; i++) {
                const int key = key0 + half * 8 + i;
                const bool ok = in && key <= query && key < s;
                const float p = ok ? __expf(st[i] * scale - ql) : 0.0f;
                dsb[i] = (short)f2bf(p * (dpt[i] - qd));
            }
            for (int c = 0; c < HD / 16; c++) {
                dqt[c] = wmma_bf16(ld8(kts + (c * 16 + col) * FA_LDB + sub + half * 8), dsb, dqt[c]);
            }
        }
    }
    if (in) {
        for (int c = 0; c < HD / 16; c++) {
            v8s out;
            for (int i = 0; i < 8; i++) out[i] = (short)f2bf(dqt[c][i] * scale);
            st8(dq + (long)query * HD + c * 16 + half * 8, out);
        }
    }
}

#define FA_QBLOCK 32
#define FA_LDQ (FA_QBLOCK + FA_PAD)

// dk, dv; grid = (ceil(s / FA_ROWS) key blocks, heads), block = FA_THREADS. `qt` and
// `dot` are Q and dO transposed. Key block b works on the queries from b
// on, so lower blocks (which the grid issues first) are the longer ones.
template <int HD>
__device__ void flash_bwd_dkdv(const bf16* q, const bf16* k, const bf16* v, const bf16* dout, const float* lse,
                               const float* delta, const bf16* qt, const bf16* dot, bf16* dk, bf16* dv, int s,
                               float scale) {
    if (blockDim.x != FA_THREADS) DEVICE_TRAP();  // FLASH_WAVES in mod.rs must match FA_WAVES
    __shared__ __attribute__((aligned(16))) bf16 qs[FA_QBLOCK * FA_LDK];   // [query][dim]
    __shared__ __attribute__((aligned(16))) bf16 dos[FA_QBLOCK * FA_LDK];  // [query][dim]
    __shared__ __attribute__((aligned(16))) bf16 qts[HD * FA_LDQ];        // [dim][query]
    __shared__ __attribute__((aligned(16))) bf16 dots[HD * FA_LDQ];       // [dim][query]
    __shared__ float ls[FA_QBLOCK];
    __shared__ float dl[FA_QBLOCK];
    const long head = blockIdx.y;
    q += head * s * HD;
    k += head * s * HD;
    v += head * s * HD;
    qt += head * s * HD;
    dot += head * s * HD;
    dout += head * s * HD;
    dk += head * s * HD;
    dv += head * s * HD;
    lse += head * s;
    delta += head * s;
    const int lane = threadIdx.x % 32, wave = threadIdx.x / 32, half = lane / 16, col = lane % 16;
    const int k0 = blockIdx.x * FA_ROWS + wave * 16;
    const int key = k0 + col;
    const bool in = key < s;

    v8s kb[HD / 16], vb[HD / 16];  // B operands of S = Q K^T and dP = dO V^T
    for (int c = 0; c < HD / 16; c++) {
        kb[c] = in ? ld8(k + (long)key * HD + c * 16 + half * 8) : v8s_zero();
        vb[c] = in ? ld8(v + (long)key * HD + c * 16 + half * 8) : v8s_zero();
    }
    v8f dkt[HD / 16], dvt[HD / 16];  // rows are dims, the lane's column is its key
    for (int c = 0; c < HD / 16; c++) {
        dkt[c] = v8f_zero();
        dvt[c] = v8f_zero();
    }
    for (int qbase = blockIdx.x * FA_ROWS; qbase < s; qbase += FA_QBLOCK) {
        __syncthreads();
        lds_rows<HD>(qs, q, qbase, FA_QBLOCK, s);
        lds_rows<HD>(dos, dout, qbase, FA_QBLOCK, s);
        lds_cols<HD>(qts, qt, qbase, FA_QBLOCK, s);
        lds_cols<HD>(dots, dot, qbase, FA_QBLOCK, s);
        if (threadIdx.x < FA_QBLOCK) {
            const int r = qbase + threadIdx.x;
            ls[threadIdx.x] = r < s ? lse[r] : 0.0f;
            dl[threadIdx.x] = r < s ? delta[r] : 0.0f;
        }
        __syncthreads();
        for (int sub = 0; sub < FA_QBLOCK; sub += 16) {
            const int qr0 = qbase + sub;
            if (qr0 + 15 < k0 || qr0 >= s || k0 >= s) continue;  // uniform per wave
            v8f sc = v8f_zero(), dp = v8f_zero();
            for (int c = 0; c < HD / 16; c++) {
                sc = wmma_bf16(ld8(qs + (sub + col) * FA_LDK + c * 16 + half * 8), kb[c], sc);
                dp = wmma_bf16(ld8(dos + (sub + col) * FA_LDK + c * 16 + half * 8), vb[c], dp);
            }
            // sc[i]: query qr0 + half * 8 + i, key `key`
            v8s pb, dsb;
            for (int i = 0; i < 8; i++) {
                const int qi = sub + half * 8 + i;
                const int qr = qbase + qi;
                const bool ok = in && key <= qr && qr < s;
                const float p = ok ? __expf(sc[i] * scale - ls[qi]) : 0.0f;
                pb[i] = (short)f2bf(p);
                dsb[i] = (short)f2bf(p * (dp[i] - dl[qi]));
            }
            for (int c = 0; c < HD / 16; c++) {
                dvt[c] = wmma_bf16(ld8(dots + (c * 16 + col) * FA_LDQ + sub + half * 8), pb, dvt[c]);
                dkt[c] = wmma_bf16(ld8(qts + (c * 16 + col) * FA_LDQ + sub + half * 8), dsb, dkt[c]);
            }
        }
    }
    if (in) {
        for (int c = 0; c < HD / 16; c++) {
            v8s a, b;
            for (int i = 0; i < 8; i++) {
                a[i] = (short)f2bf(dkt[c][i] * scale);
                b[i] = (short)f2bf(dvt[c][i]);
            }
            st8(dk + (long)key * HD + c * 16 + half * 8, a);
            st8(dv + (long)key * HD + c * 16 + half * 8, b);
        }
    }
}

#define FLASH_INSTANCES(HD)                                                                                     \
    extern "C" __global__ void __launch_bounds__(FA_THREADS)                                                           \
        flash_fwd_hd##HD(const bf16* q, const bf16* k, const bf16* vt, bf16* o, float* lse, int s, float scale) { \
        flash_fwd<HD>(q, k, vt, o, lse, s, scale);                                                              \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(FA_THREADS)                                                           \
        flash_bwd_dq_hd##HD(const bf16* q, const bf16* k, const bf16* v, const bf16* dout, const float* lse,    \
                            const float* delta, const bf16* kt, bf16* dq, int s, float scale) {                 \
        flash_bwd_dq<HD>(q, k, v, dout, lse, delta, kt, dq, s, scale);                                          \
    }                                                                                                           \
    extern "C" __global__ void __launch_bounds__(FA_THREADS)                                                           \
        flash_bwd_dkdv_hd##HD(const bf16* q, const bf16* k, const bf16* v, const bf16* dout, const float* lse,  \
                              const float* delta, const bf16* qt, const bf16* dot, bf16* dk, bf16* dv, int s,   \
                              float scale) {                                                                    \
        flash_bwd_dkdv<HD>(q, k, v, dout, lse, delta, qt, dot, dk, dv, s, scale);                               \
    }

FLASH_INSTANCES(16)
FLASH_INSTANCES(32)
FLASH_INSTANCES(64)
FLASH_INSTANCES(128)
