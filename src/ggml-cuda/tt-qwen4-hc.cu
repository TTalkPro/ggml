#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cstdint>

// tt_qwen4_hc_read: the read side of the hyper connection head of qwen4exp
// (designs/private-ops.md §3.2 O1, the semantics are defined by the CPU reference in
// src/ggml-cpu/tt-ops.cpp).
//
// Two kernels, the second one depends on the first through PDL:
//
//   tt_hc_read_down  one CTA = 2 rows of W_down for one token (4 warps per row). The CTA
//                    recomputes R' of the token (the block output, gated by the injection of the
//                    previous read, is added to the residual streams), the norm of every stream and
//                    xn in shared memory, then does its rows. The first CTA of a token writes R'
//                    and rs, every CTA writes its part of lo / inj.
//   tt_hc_read_up    one CTA = 8 columns for one token. It reads lo, rs and R' from the output
//                    tensor and writes mixed.
//
//                    (2026-12-15, keelson S-66 C: the down kernel has a template HC = hc for
//                    hc ∈ {1, 2, 4, 8} with hc*d = 8192; its prologue loads every r / b / w_norm
//                    value of the thread with one round trip to memory instead of one per column,
//                    and the up kernel does 2 columns per warp with the loads of its epilogue
//                    issued before the dot products. HC = 0 is the generic path, hc at run time.)
//
// The output is one flat F32 tensor with per token contiguous blocks:
//
//   [ mixed d*n | r' hc*d*n | inj hc*n | lo r_lo*n | rs hc*n ]
//
// Every token is computed on its own, so the result does not depend on n. The reduction order of
// the dot products is fixed (lane strided, warp tree), so the result is deterministic.
//
// The kernels are latency bound (W_down is 260 rows of 8192 values, 1.4 MB, read by 33 CTAs; one
// round trip to memory is 0.3-0.5 us): the chunks of a row are loaded into registers by groups
// before the FMAs (tt_hc_dot_rows), one round trip per group instead of one per 32 values.
//
// The weights are constant (no preceding kernel writes them), they are prefetched into L2 before
// the PDL wait.

#define CUDA_TT_HC_NWARPS   8
#define CUDA_TT_HC_MAX_HC   8
#define CUDA_TT_HC_LO_CHUNK 2048 // floats of lo staged in shared memory per pass
#define CUDA_TT_HC_DOWN_N  16    // iterations of W_down chunks loaded before the first FMA
// the warps of a CTA that share a row of W_down: a row of W_down is 8192 values long and one warp
// alone cannot fill the memory pipes of an SM. The rows are split into WPR segments, one per
// warp, the partial sums of the segments are added in shared memory (in the order of the
// segments, so the result is deterministic).
#define CUDA_TT_HC_DOWN_WPR 2
#define CUDA_TT_HC_DOWN_ROWS_PER_CTA (CUDA_TT_HC_NWARPS / CUDA_TT_HC_DOWN_WPR)
// the columns of W_up done by one warp of tt_hc_read_up
#define CUDA_TT_HC_UP_COLS 2
// The tokens of one CTA of tt_hc_read_down / tt_hc_read_up (blockIdx.y*TPB is its first token):
// every chunk of the weights is read once and multiplied into the accumulator of every token;
// the FMA order of a token is the order of the plain loop, the same as with one token per CTA,
// so the results are the same.
// MEASURED SLOWER, kept at 1 (RTX 5060 Ti, Qwen4-35B-A3B Q4_K_M, 2026-12-15): the reads are
// bound by the prologue (every CTA recomputes R' and its norm: with one row of W_down per CTA
// instead of 4, n = 1 went 12 → 21 us) and by the FMAs / shared memory loads of the dot products
// (~5 us per token and read), not by the reads of the weights. The tokens of a CTA share the
// weight loads but pay the rest again: with TPB = 3 a read took 21 / 40 / 48 us for n = 1 / 2 / 3
// against 12 / 20 / 28 us with one token per CTA, and 19 / 23 / 24 us for the upstream graph
// (rms_norm → mmvq → silu → mmvq → dsv4_hc_pre, plus dsv4_hc_post after the block).
//   down: xs holds hc*d floats per token, 3 tokens of hc*d = 8192 are 96 KB: 2 CTAs per SM.
//   up:   part holds 2 columns × hc streams × token accumulators in registers, the launch
//         bounds cap the kernel at 64 registers per thread ⇒ 3 tokens for hc ≤ 4, 1 otherwise.
#define CUDA_TT_HC_DOWN_TPB 1
#define CUDA_TT_HC_UP_TPB   1

// A weight type: the bytes of a row of n elements, the byte offset of the element n of a row and
// one chunk of a row per lane (a block of 32 values for the quantized types, 4 values for the 16 bit
// and F32 types). The chunk is dequantized by load, fma adds its products into acc.
//
// A row of n elements is n/elems chunks; an iteration of a warp is warp_size/lanes consecutive
// chunks (lane/lanes is the chunk of the lane, the lanes of a group split the values of the chunk).

template <ggml_type T>
struct tt_hc_w;

// four 16 bit or F32 values of a row, loaded as float4 (F32) or uint2 (F16 / BF16)
template <ggml_type T>
struct tt_hc_w4 {
    static constexpr int elems = 4;
    static constexpr int lanes = 1;

    static __host__ __device__ __forceinline__ int row_bytes(int n) {
        if constexpr (T == GGML_TYPE_F32) {
            return 4*n;
        } else {
            return 2*n;
        }
    }

    // the byte offset of the element n of a row (n is a multiple of 4)
    static __host__ __device__ __forceinline__ int elem_offset(int n) {
        return row_bytes(n);
    }

    float v[4];

    static __device__ __forceinline__ tt_hc_w<T> load(const char * w, int chunk, int lane) {
        GGML_UNUSED(lane);
        if constexpr (T == GGML_TYPE_F32) {
            const float4 v = ((const float4 *) w)[chunk];
            return tt_hc_w<T>{ { v.x, v.y, v.z, v.w } };
        } else {
            const uint2 v = ((const uint2 *) w)[chunk];
            float2 a, b;
            if constexpr (T == GGML_TYPE_F16) {
                a = __half22float2(*(const half2 *) &v.x);
                b = __half22float2(*(const half2 *) &v.y);
            } else {
                a = __bfloat1622float2(*(const nv_bfloat162 *) &v.x);
                b = __bfloat1622float2(*(const nv_bfloat162 *) &v.y);
            }
            return tt_hc_w<T>{ { a.x, a.y, b.x, b.y } };
        }
    }

    // the chunk of the lane is the 4 values x[4*lane .. 4*lane + 3] of an iteration, i is their
    // offset (the lane offset is in the chunk index, lanes == 1)
    __device__ __forceinline__ void fma(const float * x, int i, int lane, float & acc) const {
        GGML_UNUSED(lane);
        const int xi = i;
        acc = ::fmaf(v[0], x[xi],     acc);
        acc = ::fmaf(v[1], x[xi + 1], acc);
        acc = ::fmaf(v[2], x[xi + 2], acc);
        acc = ::fmaf(v[3], x[xi + 3], acc);
    }
};

template <>
struct tt_hc_w<GGML_TYPE_F16> : tt_hc_w4<GGML_TYPE_F16> {};
template <>
struct tt_hc_w<GGML_TYPE_BF16> : tt_hc_w4<GGML_TYPE_BF16> {};
template <>
struct tt_hc_w<GGML_TYPE_F32> : tt_hc_w4<GGML_TYPE_F32> {};

template <>
struct tt_hc_w<GGML_TYPE_Q8_0> {
    static constexpr int elems = QK8_0;
    static constexpr int lanes = 16;                          // 2 quants per lane

    static __host__ __device__ __forceinline__ int row_bytes(int n) {
        return n/QK8_0*sizeof(block_q8_0);
    }

    // the byte offset of the element n of a row (n is a multiple of QK8_0)
    static __host__ __device__ __forceinline__ int elem_offset(int n) {
        return n/QK8_0*sizeof(block_q8_0);
    }

    int8_t q[2];
    float  d;

    static __device__ __forceinline__ tt_hc_w load(const char * w, int chunk, int lane) {
        const block_q8_0 * blk = (const block_q8_0 *) (w + chunk*sizeof(block_q8_0));
        const int o = 2*(lane % lanes);

        return { { blk->qs[o], blk->qs[o + 1] }, __half2float(blk->d) };
    }

    // the two values of the lane are x[2*lane] and x[2*lane + 1] of the chunk
    __device__ __forceinline__ void fma(const float * x, int i, int lane, float & acc) const {
        const int xi = i + 2*(lane % lanes);
        acc = ::fmaf(d*q[0], x[xi],     acc);
        acc = ::fmaf(d*q[1], x[xi + 1], acc);
    }
};

// Q5_0: the low 4 bits of the 16 values are in qs[0..15], the high bit is in qh
// (the same layout as ggml's dequantize_row_q5_0). The lane l of a warp takes the
// values l, l + 8, l + 16 and l + 24 of every block.
template <>
struct tt_hc_w<GGML_TYPE_Q5_0> {
    static constexpr int elems = QK5_0;
    static constexpr int lanes = 16;                          // 2 quants per lane

    static __host__ __device__ __forceinline__ int row_bytes(int n) {
        return n/QK5_0*sizeof(block_q5_0);
    }

    static __host__ __device__ __forceinline__ int elem_offset(int n) {
        return n/QK5_0*sizeof(block_q5_0);
    }

    int   q[2];
    float d;

    static __device__ __forceinline__ tt_hc_w load(const char * w, int chunk, int lane) {
        const block_q5_0 * blk = (const block_q5_0 *) (w + chunk*sizeof(block_q5_0));
        const int l = lane % lanes;

        // the high bits of the 32 values: bit j of qh belongs to the value j, bit j + 16 to j + 16
        // (the same as ggml's ((qh >> (j + 12)) & 0x10))
        const uint32_t qh = (uint32_t) blk->qh[0]        | ((uint32_t) blk->qh[1] << 8) |
                            ((uint32_t) blk->qh[2] << 16) | ((uint32_t) blk->qh[3] << 24);

        const uint8_t qs = blk->qs[l];
        const int x0 = ((qs & 0x0F) | (((qh >> (l +  0)) & 1) << 4)) - 16;
        const int x1 = ((qs >>    4) | (((qh >> (l + 16)) & 1) << 4)) - 16;

        return { { x0, x1 }, __half2float(blk->d) };
    }

    // the two values of the lane are x[l] and x[l + 16] of the chunk
    __device__ __forceinline__ void fma(const float * x, int i, int lane, float & acc) const {
        const int l   = lane % lanes;
        acc = ::fmaf(d*q[0], x[i + l],      acc);
        acc = ::fmaf(d*q[1], x[i + l + 16], acc);
    }
};

// four 16 bit or F32 values of a row
// The dot products of R rows (row r starts at row0 + r*row_stride) with x[0..n) accumulate into
// acc[r]. The chunks of N iterations of all the R rows are loaded into registers before the first
// FMA: a row is read with one round trip to memory per N*R chunks per lane instead of one per
// chunk (the kernels are latency bound: W_down is 260 rows of 8192 values, 1.4 MB). The FMA
// order of a row is the order of the plain loop, so the result does not depend on N and R.
// the dot products of R rows (row r starts at row0 + r*row_stride) with x[0..n) accumulate into
// acc[r]. The chunks of N iterations of all the R rows are loaded into registers before the first
// FMA: a row is read with one round trip to memory per N*R chunks per lane instead of one per
// chunk (the kernels are latency bound: W_down is 260 rows of 8192 values, 1.4 MB). The FMA
// order of a row is the order of the plain loop, so the result does not depend on N and R.
//
// The iterations of the row are split between the warps of a CTA: the warp does the iterations
// [it_begin, it_end) of the row, the partial sums of the warps are added in shared memory by the
// caller (in the order of the segments, so the result is deterministic).
// M = the tokens of the CTA (1 = one token per CTA): the chunk of every row is multiplied into
// acc[m] with the values of the token m at x + m*xs_stride; only the first nt tokens are valid.
template <ggml_type T, int N, int R, int M = 1>
static __device__ __forceinline__ void tt_hc_dot_rows_range(
        const char * row0, size_t row_stride, float * acc, const float * x, int n,
        int it_begin, int it_end, int lane, int warp_size, int xs_stride = 0, int nt = 1) {
    using W = tt_hc_w<T>;

    const int cpi    = warp_size / W::lanes;                   // chunks per iteration
    const int ci     = lane / W::lanes;                        // the chunk of this lane in an iteration
    const int nchunk = n / W::elems;

    W w[N][R];

    for (int it0 = it_begin; it0 < it_end; it0 += N) {
#pragma unroll
        for (int u = 0; u < N; ++u) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int chunk = (it0 + u)*cpi + ci;
                if (it0 + u < it_end && chunk < nchunk) {
                    w[u][r] = W::load(row0 + r*row_stride, chunk, lane);
                }
            }
        }

#pragma unroll
        for (int u = 0; u < N; ++u) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const int chunk = (it0 + u)*cpi + ci;
                if (it0 + u < it_end && chunk < nchunk) {
                    if constexpr (M == 1) {
                        w[u][r].fma(x, chunk*W::elems, lane, acc[r]);
                    } else {
#pragma unroll
                        for (int m = 0; m < M; ++m) {
                            if (m < nt) {
                                w[u][r].fma(x + m*xs_stride, chunk*W::elems, lane, acc[r*M + m]);
                            }
                        }
                    }
                }
            }
        }
    }
}

// the rows of W_down of one row, the whole row (the iterations of the row are not split)
template <ggml_type T, int N, int R>
static __device__ __forceinline__ void tt_hc_dot_rows(
        const char * row0, size_t row_stride, float * acc, const float * x, int n, int lane, int warp_size) {
    using W = tt_hc_w<T>;

    const int cpi    = warp_size / W::lanes;                   // chunks per iteration
    const int nchunk = n / W::elems;
    const int iters  = (nchunk + cpi - 1) / cpi;

    tt_hc_dot_rows_range<T, N, R>(row0, row_stride, acc, x, n, 0, iters, lane, warp_size);
}

static __device__ __forceinline__ float tt_hc_sigmoid(float x) {
    return 1.0f/(1.0f + expf(-x));
}

static __device__ __forceinline__ float tt_hc_silu(float x) {
    return x/(1.0f + expf(-x));
}

// HC = hc of the launch (1 / 2 / 4 / 8, see the batched prologue), 0 = generic (hc at run time)
template <ggml_type T, int HC>
static __global__ void __launch_bounds__(CUDA_TT_HC_NWARPS*ggml_cuda_get_physical_warp_size(), HC > 0 ? 2 : 1)
tt_hc_read_down(
        const float * r,
        const float * b,           // bo (BLOCK) or parts (PARTS)
        const float * inj_prev,
        const float * w,           // routing weights (PARTS)
        const float * shared,
        const float * sg,
        const float * w_norm,
        const char  * w_down,
        float       * dst,
        const int     mode,
        const int     has_shared,
        const int     d,
        const int     hc,
        const int     k,
        const int     r_lo,
        const int     r_inj,
        const int     rows,
        const int64_t n,
        const int64_t tpb,        // the tokens of one CTA (blockIdx.y*tpb is its first token)
        const int64_t inj_stride,  // floats between the tokens of inj_prev
        const float   eps) {

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int TPB = HC > 0 ? CUDA_TT_HC_DOWN_TPB : 1;      // the tokens of this CTA at most

    extern __shared__ float xs[]; // hc*d per token: R', then xn
    __shared__ float rs_s[TPB*CUDA_TT_HC_MAX_HC];
    __shared__ float warp_sum[CUDA_TT_HC_MAX_HC][CUDA_TT_HC_NWARPS];
    __shared__ float part_s[CUDA_TT_HC_DOWN_ROWS_PER_CTA][CUDA_TT_HC_DOWN_WPR][TPB];

    const int tid      = threadIdx.x;
    const int nthreads = CUDA_TT_HC_NWARPS*warp_size;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int t0       = blockIdx.y*tpb;                       // the first token of this CTA
    const int nt       = min((int) tpb, (int) (n - t0));      // its valid tokens
    const int rr       = warp / CUDA_TT_HC_DOWN_WPR;            // the row of this CTA
    const int seg      = warp % CUDA_TT_HC_DOWN_WPR;            // the segment of the row
    const int my_row   = blockIdx.x*CUDA_TT_HC_DOWN_ROWS_PER_CTA + rr;
    const bool first   = blockIdx.x == 0;

    const int     hcd      = hc*d;
    const int     row_bytes = tt_hc_w<T>::row_bytes(hcd);
    const int     nchunk    = hcd / tt_hc_w<T>::elems;
    const int     cpi       = warp_size / tt_hc_w<T>::lanes;
    const int     iters     = (nchunk + cpi - 1) / cpi;
    const int     it_begin  = (iters*seg) / CUDA_TT_HC_DOWN_WPR;
    const int     it_end    = (iters*(seg + 1)) / CUDA_TT_HC_DOWN_WPR;

    // the weights are constant, they can be read before the PDL wait
    if (my_row < rows) {
        const char * row = w_down + (size_t) my_row*row_bytes;
        const int bpc = row_bytes / nchunk;                     // the bytes of a chunk of a row
        const int off0 = it_begin*cpi*bpc;
        const int off1 = min(it_end*cpi, nchunk)*bpc;
        for (int off = off0 + 128*lane; off < off1; off += 128*warp_size) {
            ggml_cuda_prefetch_l2(row + off);
        }
    }

    ggml_cuda_pdl_sync();

    // the output blocks
    float * mixed = dst;
    float * rp    = mixed + (size_t) d*n;
    float * inj   = rp    + (size_t) hcd*n;
    float * lo    = inj   + (size_t) hc*n;
    float * rs    = lo    + (size_t) r_lo*n;

    // R' = r + bo * 2*sigmoid(inj_prev/hc). The square sum of every stream is accumulated on the
    // way for the norm. s is a compile time index, ss and the loaded values stay in registers.
    //
    // The tokens of the CTA are done one after the other (the values of a batch of one token are
    // in registers while they are used; the batch of the next token is loaded right after): xs
    // holds TPB blocks of hc*d floats, one per token. hc > 0 and hc*d = 8192: the batched
    // prologue (HC = hc), the generic path (HC = 0, TPB = 1) has one token per CTA.
    float gate[CUDA_TT_HC_MAX_HC] = { 0.0f };
    float ss[CUDA_TT_HC_MAX_HC] = { 0.0f };

    if constexpr (HC > 0) {
        // the columns per thread of one batch (every value of r of a token with hc*d = 8192
        //   is loaded by exactly one thread); the batches cover d
        constexpr int B = 8192/(CUDA_TT_HC_NWARPS*warp_size*HC);
        static_assert(HC == 0 || B >= 1, "hc*d = 8192 does not fit one value per thread");

#pragma unroll
        for (int tt = 0; tt < TPB; ++tt) {
            if (tt >= nt) {
                break;
            }
            const int t = t0 + tt;

            // the loads of inj_prev are issued first, the gates need them before the values of r
            float ip[HC] = { 0.0f };
            if (mode != GGML_TT_HC_NONE) {
#pragma unroll
                for (int s = 0; s < HC; ++s) {
                    ip[s] = inj_prev[s + t*inj_stride];
                }
            }
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                gate[s] = mode != GGML_TT_HC_NONE ? 2.0f*tt_hc_sigmoid(ip[s]/HC) : 0.0f;
                ss[s]   = 0.0f;
            }

            // the loads of a batch (b and the HC streams of the B columns) are issued together: one
            // round trip to memory per batch instead of one per column. With one column per round
            // trip the prologue was 8 dependent round trips for d = 2048 and most of the kernel
            // (16 us for the 4 rows of W_down of the CTA on the RTX 5060 Ti).
            for (int c0 = 0; c0 < d; c0 += B*nthreads) {
                const bool first_batch = (c0 == 0);
                float v[B][HC];
                float bo[B];

#pragma unroll
                for (int kk = 0; kk < B; ++kk) {
                    const int c = c0 + kk*nthreads + tid;
                    bo[kk] = 0.0f;
                    if (c < d) {
                        if (mode == GGML_TT_HC_BLOCK) {
                            bo[kk] = b[c + (size_t) t*d];
                        } else if (mode == GGML_TT_HC_PARTS) {
                            for (int j = 0; j < k; ++j) {
                                bo[kk] += w[j + (size_t) t*k]*b[c + j*d + (size_t) t*d*k];
                            }
                            if (has_shared) {
                                bo[kk] += sg[t]*shared[c + (size_t) t*d];
                            }
                        }
                    }
#pragma unroll
                    for (int s = 0; s < HC; ++s) {
                        v[kk][s] = 0.0f;
                        if (c < d) {
                            v[kk][s] = r[c + s*d + (size_t) t*hcd];
                        }
                    }
                }

#pragma unroll
                for (int kk = 0; kk < B; ++kk) {
                    const int c = c0 + kk*nthreads + tid;
                    if (c < d) {
#pragma unroll
                        for (int s = 0; s < HC; ++s) {
                            if (mode != GGML_TT_HC_NONE) {
                                v[kk][s] += bo[kk]*gate[s];
                            }
                            const int i = c + s*d;
                            xs[tt*hcd + i] = v[kk][s];
                            if (first && first_batch) {
                                rp[i + (size_t) t*hcd] = v[kk][s];
                            }
                            ss[s] = fmaf(v[kk][s], v[kk][s], ss[s]);
                        }
                    }
                }
            }

            // the norm of every stream: rs[s] = 1/sqrt(mean_c(R'^2) + eps)
#pragma unroll
            for (int s = 0; s < HC; ++s) {
                ss[s] = warp_reduce_sum<warp_size>(ss[s]);
                if (lane == 0) {
                    warp_sum[s][warp] = ss[s];
                }
            }
            __syncthreads();
            if (tid < HC) {
                float sum = 0.0f;
                for (int i = 0; i < CUDA_TT_HC_NWARPS; ++i) {
                    sum += warp_sum[tid][i];
                }
                rs_s[tt*HC + tid] = 1.0f/sqrtf(sum/d + eps);
                if (first) {
                    rs[tid + (size_t) t*hc] = rs_s[tt*HC + tid];
                }
            }
            __syncthreads();

            // xn[i] = R'[i] * rs[s] * w_norm[i]; the w_norm of a batch are loaded together
            for (int c0 = 0; c0 < d; c0 += B*nthreads) {
                float wn[B][HC];

#pragma unroll
                for (int kk = 0; kk < B; ++kk) {
                    const int c = c0 + kk*nthreads + tid;
#pragma unroll
                    for (int s = 0; s < HC; ++s) {
                        wn[kk][s] = 0.0f;
                        if (c < d) {
                            wn[kk][s] = w_norm[c + s*d];
                        }
                    }
                }

#pragma unroll
                for (int kk = 0; kk < B; ++kk) {
                    const int c = c0 + kk*nthreads + tid;
                    if (c < d) {
#pragma unroll
                        for (int s = 0; s < HC; ++s) {
                            xs[tt*hcd + c + s*d] *= rs_s[tt*HC + s]*wn[kk][s];
                        }
                    }
                }
            }
        }
    } else {
        // generic: one token per CTA, hc at run time
        const int t = t0;
#pragma unroll
        for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
            if (s < hc && mode != GGML_TT_HC_NONE) {
                gate[s] = 2.0f*tt_hc_sigmoid(inj_prev[s + t*inj_stride]/hc);
            }
        }

        // the loads of the streams of a column are issued together: one round trip to memory per
        // column instead of one per value
        for (int c = tid; c < d; c += nthreads) {
            float v[CUDA_TT_HC_MAX_HC];

#pragma unroll
            for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
                if (s < hc) {
                    v[s] = r[c + s*d + (size_t) t*hcd];
                }
            }

            float bo = 0.0f;
            if (mode == GGML_TT_HC_BLOCK) {
                bo = b[c + (size_t) t*d];
            } else if (mode == GGML_TT_HC_PARTS) {
                for (int j = 0; j < k; ++j) {
                    bo += w[j + (size_t) t*k]*b[c + j*d + (size_t) t*d*k];
                }
                if (has_shared) {
                    bo += sg[t]*shared[c + (size_t) t*d];
                }
            }

#pragma unroll
            for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
                if (s < hc) {
                    if (mode != GGML_TT_HC_NONE) {
                        v[s] += bo*gate[s];
                    }
                    const int i = c + s*d;
                    xs[i] = v[s];
                    if (first) {
                        rp[i + (size_t) t*hcd] = v[s];
                    }
                    ss[s] = fmaf(v[s], v[s], ss[s]);
                }
            }
        }
    }

    if constexpr (HC == 0) {
        // the norm of every stream: rs[s] = 1/sqrt(mean_c(R'^2) + eps)
#pragma unroll
        for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
            if (s < hc) {
                ss[s] = warp_reduce_sum<warp_size>(ss[s]);
                if (lane == 0) {
                    warp_sum[s][warp] = ss[s];
                }
            }
        }
        __syncthreads();
        if (tid < hc) {
            float sum = 0.0f;
            for (int i = 0; i < CUDA_TT_HC_NWARPS; ++i) {
                sum += warp_sum[tid][i];
            }
            rs_s[tid] = 1.0f/sqrtf(sum/d + eps);
            if (first) {
                rs[tid + (size_t) t0*hc] = rs_s[tid];
            }
        }
        __syncthreads();

        // xn[i] = R'[i] * rs[s] * w_norm[i]
        for (int c = tid; c < d; c += nthreads) {
            float wn[CUDA_TT_HC_MAX_HC];

#pragma unroll
            for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
                if (s < hc) {
                    wn[s] = w_norm[c + s*d];
                }
            }
#pragma unroll
            for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
                if (s < hc) {
                    xs[c + s*d] *= rs_s[s]*wn[s];
                }
            }
        }
    }
    __syncthreads();

    // the rows of W_down: di[m] = sum_i w_down[m, i]*xn[i]
    // The row is split between the warps of the CTA, the partial sums of the warps are added in
    // shared memory. One pass over the row for every token of the CTA: the chunk of the row is
    // loaded once and multiplied into the accumulator of every token (the loads are the cost, the
    // FMAs of the extra tokens are free).
    float acc[TPB] = { };
    if (my_row < rows) {
        const char * row = w_down + (size_t) my_row*row_bytes;
        if constexpr (TPB == 1) {
            tt_hc_dot_rows_range<T, CUDA_TT_HC_DOWN_N, 1>(row, 0, acc, xs, hcd, it_begin, it_end, lane, warp_size);
        } else {
            tt_hc_dot_rows_range<T, CUDA_TT_HC_DOWN_N, 1, TPB>(row, 0, acc, xs, hcd, it_begin, it_end, lane, warp_size, hcd, nt);
        }
#pragma unroll
        for (int tt = 0; tt < TPB; ++tt) {
            if (tt < nt) {
                acc[tt] = warp_reduce_sum<warp_size>(acc[tt]);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int tt = 0; tt < TPB; ++tt) {
            part_s[rr][seg][tt] = acc[tt];
        }
    }
    __syncthreads();

    ggml_cuda_pdl_lc();

    if (seg == 0 && lane == 0 && my_row < rows) {
#pragma unroll
        for (int tt = 0; tt < TPB; ++tt) {
            if (tt < nt) {
                float sum = 0.0f;
#pragma unroll
                for (int k = 0; k < CUDA_TT_HC_DOWN_WPR; ++k) {
                    sum += part_s[rr][k][tt];
                }
                const int t = t0 + tt;
                if (my_row < r_lo) {
                    lo[my_row + (size_t) t*r_lo] = tt_hc_silu(sum/hc);
                } else {
                    inj[my_row - r_lo + (size_t) t*hc] = sum;
                }
            }
        }
    }
}

// M = the tokens of the CTA (1 = one token per CTA): the chunk of a row is multiplied into
// acc[cc][r][m] with the values of the token m at x + m*xs_stride; only the first nt tokens are
// valid. RA is the stream dimension of the accumulator: R for the powers of two, CUDA_TT_HC_MAX_HC
// for the generic path (R = 0, indexed at run time).
template <ggml_type T, int N, int R, int RA, int M = 1>
static __device__ __forceinline__ void tt_hc_dot_rows_pair(
        const char * row0, size_t row_stride, size_t col_stride, float (&acc)[CUDA_TT_HC_UP_COLS][RA][M],
        const float * x, int n, int ncols, int lane, int warp_size, int xs_stride = 0, int nt = 1) {
    using W = tt_hc_w<T>;

    const int cpi    = warp_size / W::lanes;
    const int ci     = lane / W::lanes;
    const int nchunk = n / W::elems;
    const int iters  = (nchunk + cpi - 1) / cpi;

    W w[N][CUDA_TT_HC_UP_COLS][R];

    for (int it0 = 0; it0 < iters; it0 += N) {
#pragma unroll
        for (int u = 0; u < N; ++u) {
#pragma unroll
            for (int cc = 0; cc < CUDA_TT_HC_UP_COLS; ++cc) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int chunk = (it0 + u)*cpi + ci;
                    if (it0 + u < iters && chunk < nchunk && cc < ncols) {
                        w[u][cc][r] = W::load(row0 + cc*col_stride + r*row_stride, chunk, lane);
                    }
                }
            }
        }

#pragma unroll
        for (int u = 0; u < N; ++u) {
#pragma unroll
            for (int cc = 0; cc < CUDA_TT_HC_UP_COLS; ++cc) {
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    const int chunk = (it0 + u)*cpi + ci;
                    if (it0 + u < iters && chunk < nchunk && cc < ncols) {
                        if constexpr (M == 1) {
                            w[u][cc][r].fma(x, chunk*W::elems, lane, acc[cc][r][0]);
                        } else {
#pragma unroll
                            for (int m = 0; m < M; ++m) {
                                if (m < nt) {
                                    w[u][cc][r].fma(x + m*xs_stride, chunk*W::elems, lane, acc[cc][r][m]);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

// the CUDA_TT_HC_UP_COLS columns of the warp, one per stream (R = hc), dotted with lo in one go;
// a lane holds 4 chunks per column whichever hc is (the registers of a CTA are capped by the
// launch bounds, see tt_hc_read_up). l0 is the offset of the chunk of lo staged in lo_s (one
// chunk of CUDA_TT_HC_LO_CHUNK floats per token of the CTA, TPB of them). R = 0: hc is not 1 / 2 /
// 4 / 8, the columns are done one at a time (part is indexed at run time, it lives in local
// memory; the launch picks R per hc so that this path is not compiled into the kernels of the
// powers of two) and there is one token per CTA.
template <ggml_type T, int R, int TPB>
static __device__ __forceinline__ void tt_hc_up_dot_cols(
        const char * w_up, float (&part)[CUDA_TT_HC_UP_COLS][R > 0 ? R : CUDA_TT_HC_MAX_HC][TPB], const float * lo_s,
        int ln, int c, int nc, int d, int row_bytes, int l0, int hc, int nt, int lane, int warp_size) {
    if constexpr (R > 0) {
        // a lane holds 4 chunks per column whichever hc is (8 in all, the same as with one column
        // per warp; the launch bounds cap the kernel at 64 registers per thread)
        constexpr int N = 4/R < 1 ? 1 : 4/R;

        const char * row0 = w_up + (size_t) c*row_bytes + tt_hc_w<T>::elem_offset(l0);

        if constexpr (TPB == 1) {
            tt_hc_dot_rows_pair<T, N, R, R, 1>(row0, (size_t) d*row_bytes, (size_t) row_bytes, part, lo_s, ln, nc, lane, warp_size);
        } else {
            tt_hc_dot_rows_pair<T, N, R, R, TPB>(row0, (size_t) d*row_bytes, (size_t) row_bytes, part, lo_s, ln, nc, lane, warp_size,
                                                 CUDA_TT_HC_LO_CHUNK, nt);
        }
    } else {
        for (int cc = 0; cc < nc; ++cc) {
            for (int s = 0; s < hc; ++s) {
                tt_hc_dot_rows<T, 2, 1>(
                    w_up + (size_t) (c + cc + s*d)*row_bytes + tt_hc_w<T>::elem_offset(l0), 0, &part[cc][s][0], lo_s, ln, lane, warp_size);
            }
        }
    }
}

// R = hc (1 / 2 / 4 / 8), 0 for the other values (see tt_hc_up_dot_cols). One warp = 2 columns
// (CUDA_TT_HC_UP_COLS): the 128 CTAs of the launch (d = 2048) are one wave on the 36 SMs of the
// RTX 5060 Ti (256 CTAs of one column were two). At least 4 CTAs per SM: one wave instead of
// two with 255 registers per thread. TPB = the tokens of one CTA (blockIdx.y*tpb is its first
// token): 3 for hc ≤ 4, one token per CTA otherwise (the accumulators are 2 × hc × TPB registers).
template <ggml_type T, int R>
static __global__ void __launch_bounds__(CUDA_TT_HC_NWARPS*ggml_cuda_get_physical_warp_size(), 4)
tt_hc_read_up(
        const float * w_norm,
        const char  * w_up,
        float       * dst,
        const int     d,
        const int     hc,
        const int     r_lo,
        const int64_t n,
        const int64_t tpb) {

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int C = CUDA_TT_HC_UP_COLS;
    constexpr int TPB = (R > 0 && R <= 4) ? CUDA_TT_HC_UP_TPB : 1;
    constexpr int RA = R > 0 ? R : CUDA_TT_HC_MAX_HC;

    extern __shared__ float lo_s[]; // a chunk of lo per token of the CTA

    const int tid   = threadIdx.x;
    const int warp  = tid / warp_size;
    const int lane  = tid % warp_size;
    const int t0    = blockIdx.y*tpb;                          // the first token of this CTA
    const int nt    = min((int) tpb, (int) (n - t0));         // its valid tokens
    const int c     = (blockIdx.x*CUDA_TT_HC_NWARPS + warp)*C;  // the first column of this warp
    const int nc    = c < d ? min(C, d - c) : 0;                // the valid columns of this warp
    const int hcd   = hc*d;
    const int row_bytes = tt_hc_w<T>::row_bytes(r_lo);

    // the weights are constant, they can be read before the PDL wait
    for (int cc = 0; cc < nc; ++cc) {
        for (int s = 0; s < hc; ++s) {
            const char * row = w_up + (size_t) (c + cc + s*d)*row_bytes;
            for (int off = 128*lane; off < row_bytes; off += 128*warp_size) {
                ggml_cuda_prefetch_l2(row + off);
            }
        }
    }

    ggml_cuda_pdl_sync();

    // the output blocks
    float       * mixed = dst;
    const float * rp    = mixed + (size_t) d*n;
    const float * lo    = rp    + (size_t) hcd*n + (size_t) hc*n;
    const float * rs    = lo    + (size_t) r_lo*n;

    // the values of the epilogue (xn = R' * rs * w_norm of the columns of the warp) are staged in
    // shared memory by the lanes of the warp before the dot products: they do not depend on lo, so
    // the latency of their loads is hidden by the dot products, and they do not take registers
    // (the launch bounds cap the kernel at 64 registers per thread). epi[tt][warp][cc][s] = { rp, rs, w_norm }.
    __shared__ float epi[TPB][CUDA_TT_HC_NWARPS][CUDA_TT_HC_UP_COLS][CUDA_TT_HC_MAX_HC][3];

    if (nc > 0) {
#pragma unroll
        for (int tt = 0; tt < TPB; ++tt) {
            // nc*hc*3 values with 32 lanes: hc = 8 with two columns is 48, more than one per lane
            if (tt < nt) {
                for (int li = lane; li < nc*hc*3; li += warp_size) {
                    const int cc  = li/(hc*3);
                    const int rem = li%(hc*3);
                    const int s   = rem/3;
                    const int i   = c + cc + s*d;
                    const int t   = t0 + tt;
                    epi[tt][warp][cc][s][rem%3] = rem%3 == 0 ? rp[i + (size_t) t*hcd] : rem%3 == 1 ? rs[s + (size_t) t*hc] : w_norm[i];
                }
            }
        }
    }

    float part[C][RA][TPB] = { };

    for (int l0 = 0; l0 < r_lo; l0 += CUDA_TT_HC_LO_CHUNK) {
        const int ln = min(r_lo - l0, CUDA_TT_HC_LO_CHUNK);

        __syncthreads(); // lo_s is free to be written
#pragma unroll
        for (int tt = 0; tt < TPB; ++tt) {
            if (tt < nt) {
                for (int l = tid; l < ln; l += CUDA_TT_HC_NWARPS*warp_size) {
                    lo_s[tt*CUDA_TT_HC_LO_CHUNK + l] = lo[l0 + l + (size_t) (t0 + tt)*r_lo];
                }
            }
        }
        __syncthreads();

        if (nc > 0) {
            tt_hc_up_dot_cols<T, R, TPB>(w_up, part, lo_s, ln, c, nc, d, row_bytes, l0, hc, nt, lane, warp_size);
        }
    }

    if (nc == 0) {
        return;
    }

    // the streams with compile time indices (part stays in registers)
#pragma unroll
    for (int cc = 0; cc < C; ++cc) {
#pragma unroll
        for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
            if (s < hc && cc < nc) {
#pragma unroll
                for (int tt = 0; tt < TPB; ++tt) {
                    if (tt < nt) {
                        part[cc][s][tt] = warp_reduce_sum<warp_size>(part[cc][s][tt]);
                    }
                }
            }
        }
    }

    ggml_cuda_pdl_lc();

    if (lane == 0) {
#pragma unroll
        for (int tt = 0; tt < TPB; ++tt) {
            if (tt < nt) {
#pragma unroll
                for (int cc = 0; cc < C; ++cc) {
                    if (cc < nc) {
                        float acc = 0.0f;
#pragma unroll
                        for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
                            if (s < hc) {
                                const float xn = epi[tt][warp][cc][s][0]*epi[tt][warp][cc][s][1]*epi[tt][warp][cc][s][2];
                                acc += xn*tt_hc_sigmoid(part[cc][s][tt]);
                            }
                        }
                        mixed[c + cc + (size_t) (t0 + tt)*d] = acc/hc;
                    }
                }
            }
        }
    }
}

static bool tt_hc_w_type_ok(ggml_type type) {
    return type == GGML_TYPE_Q8_0 || type == GGML_TYPE_Q5_0 ||
           type == GGML_TYPE_BF16 || type == GGML_TYPE_F16 || type == GGML_TYPE_F32;
}

bool ggml_cuda_tt_qwen4_hc_read_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_QWEN4_HC_READ)) {
        return false;
    }

    const int32_t mode = ggml_tt_get_param_i32(op, GGML_TT_PARAM_HR_MODE);
    const int32_t r_inj = ggml_tt_get_param_i32(op, GGML_TT_PARAM_HR_R_INJ);

    if (op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op)) {
        return false;
    }

    int idx = 0;
    const ggml_tensor * r = op->src[idx++];
    if (r == NULL || r->type != GGML_TYPE_F32 || !ggml_is_contiguous(r) || r->ne[3] != 1) {
        return false;
    }

    const int64_t d  = r->ne[0];
    const int64_t hc = r->ne[1];
    const int64_t n  = r->ne[2];

    // one CTA keeps R' of a token in shared memory
    if (hc < 1 || hc > CUDA_TT_HC_MAX_HC || d < 1 || n < 1 || n > 8 || hc*d*4 > 32*1024 || (hc*d) % 4 != 0) {
        return false;
    }

    const ggml_tensor * b = NULL;
    const ggml_tensor * inj_prev = NULL;
    const ggml_tensor * w = NULL;

    if (mode == GGML_TT_HC_BLOCK) {
        b        = op->src[idx++];
        inj_prev = op->src[idx++];

        if (b == NULL || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) ||
            b->ne[0] != d || b->ne[1] != n || b->ne[2] != 1 || b->ne[3] != 1) {
            return false;
        }
    } else if (mode == GGML_TT_HC_PARTS) {
        b        = op->src[idx++];
        inj_prev = op->src[idx++];
        w        = op->src[idx++];

        if (b == NULL || b->type != GGML_TYPE_F32 || !ggml_is_contiguous(b) ||
            b->ne[0] != d || b->ne[2] != n || b->ne[3] != 1 || b->ne[1] < 1) {
            return false;
        }
        if (w == NULL || w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) ||
            w->ne[0] != b->ne[1] || w->ne[1] != n || w->ne[2] != 1 || w->ne[3] != 1) {
            return false;
        }
    } else if (mode != GGML_TT_HC_NONE) {
        return false;
    }

    if (inj_prev != NULL) {
        // only ne[0] has to be contiguous, the tokens may be strided
        if (inj_prev->type != GGML_TYPE_F32 || inj_prev->nb[0] != sizeof(float) || inj_prev->nb[1] % sizeof(float) != 0 ||
            inj_prev->ne[0] != hc || inj_prev->ne[1] != n || inj_prev->ne[2] != 1 || inj_prev->ne[3] != 1) {
            return false;
        }
    } else if (mode != GGML_TT_HC_NONE) {
        return false;
    }

    const ggml_tensor * w_norm = op->src[idx++];
    const ggml_tensor * w_down = op->src[idx++];
    const ggml_tensor * w_up   = op->src[idx++];

    if (w_norm == NULL || w_norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(w_norm) || w_norm->ne[0] != d*hc) {
        return false;
    }
    if (w_down == NULL || w_up == NULL || !tt_hc_w_type_ok(w_down->type) || !tt_hc_w_type_ok(w_up->type)) {
        return false;
    }
    if (!ggml_is_contiguous(w_down) || !ggml_is_contiguous(w_up)) {
        return false;
    }
    if (w_down->ne[0] != d*hc || w_up->ne[1] != d*hc) {
        return false;
    }

    const int64_t r_lo = w_up->ne[0];
    const int64_t rows = w_down->ne[1];

    if (r_lo < 1 || rows != r_lo + r_inj || r_inj < 0 || r_inj > hc) {
        return false;
    }
    // the rows are read as 4 elements at a time (16 B for F32, 8 B for F16 / BF16);
    // the quantized rows are read block by block (32 elements)
    if (r_lo % 4 != 0 ||
        ((w_up->type == GGML_TYPE_Q8_0 || w_up->type == GGML_TYPE_Q5_0) && r_lo % 32 != 0) ||
        ((w_down->type == GGML_TYPE_Q8_0 || w_down->type == GGML_TYPE_Q5_0) && (hc*d) % 32 != 0)) {
        return false;
    }

    const bool has_shared = (ggml_tt_get_param_i32(op, GGML_TT_PARAM_HR_FLAGS) & 1) != 0;
    if (has_shared) {
        if (mode != GGML_TT_HC_PARTS) {
            return false;
        }
        const ggml_tensor * shared = op->src[idx++];
        const ggml_tensor * sg     = op->src[idx++];

        if (shared == NULL || sg == NULL || shared->type != GGML_TYPE_F32 || sg->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(shared) || !ggml_is_contiguous(sg) ||
            shared->ne[0] != d || shared->ne[1] != n || shared->ne[2] != 1 || shared->ne[3] != 1 ||
            sg->ne[0] != 1 || sg->ne[1] != n || sg->ne[2] != 1 || sg->ne[3] != 1) {
            return false;
        }
    }

    return op->ne[0] == d*n + hc*d*n + hc*n + r_lo*n + hc*n;
}

template <ggml_type T, int HC>
static void tt_hc_read_launch_down(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * r, const ggml_tensor * b, const ggml_tensor * inj_prev, const ggml_tensor * w,
        const ggml_tensor * shared, const ggml_tensor * sg, const ggml_tensor * w_norm, const ggml_tensor * w_down,
        const int mode, const int has_shared, const int64_t d, const int64_t hc, const int64_t k, const int64_t r_lo,
        const int64_t r_inj, const int64_t rows, const int64_t n, const float eps) {

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const int block_size = CUDA_TT_HC_NWARPS*warp_size;

    const dim3 block_dims(block_size, 1, 1);
    // the tokens of one CTA: up to CUDA_TT_HC_DOWN_TPB with the batched prologue (xs holds
    // hc*d floats per token), one with the generic path
    const int tpb = (int) (HC > 0 ? std::min<int64_t>(n, CUDA_TT_HC_DOWN_TPB) : 1);
    const dim3 block_nums((rows + CUDA_TT_HC_DOWN_ROWS_PER_CTA - 1)/CUDA_TT_HC_DOWN_ROWS_PER_CTA, (n + tpb - 1)/tpb, 1);
    const size_t xs_bytes = (size_t) tpb*d*hc*sizeof(float);
    if (xs_bytes > 48*1024) {
        CUDA_SET_SHARED_MEMORY_LIMIT((tt_hc_read_down<T, HC>), CUDA_TT_HC_DOWN_TPB*d*hc*sizeof(float));
    }
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, xs_bytes, ctx.stream());

    ggml_cuda_kernel_launch(tt_hc_read_down<T, HC>, launch_params,
        (const float *) r->data,
        b ? (const float *) b->data : nullptr,
        inj_prev ? (const float *) inj_prev->data : nullptr,
        w ? (const float *) w->data : nullptr,
        shared ? (const float *) shared->data : nullptr,
        sg ? (const float *) sg->data : nullptr,
        (const float *) w_norm->data,
        (const char *) w_down->data,
        (float *) dst->data,
        mode, has_shared,
        (int) d, (int) hc, (int) k, (int) r_lo, (int) r_inj, (int) rows, n, (int64_t) tpb,
        inj_prev ? inj_prev->nb[1]/sizeof(float) : 0, eps);
}

// hc = HC of the kernel (1 / 2 / 4 / 8: the batched prologue), 0 = generic
template <ggml_type T, int HC>
static void tt_hc_read_launch_down_hc(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * r, const ggml_tensor * b, const ggml_tensor * inj_prev, const ggml_tensor * w,
        const ggml_tensor * shared, const ggml_tensor * sg, const ggml_tensor * w_norm, const ggml_tensor * w_down,
        const int mode, const int has_shared, const int64_t d, const int64_t hc, const int64_t k, const int64_t r_lo,
        const int64_t r_inj, const int64_t rows, const int64_t n, const float eps) {

    if (HC > 0 && hc*d != 8192) {
        // the batched prologue is sized for hc*d = 8192, other shapes take the generic path
        tt_hc_read_launch_down_hc<T, 0>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
        return;
    }
    tt_hc_read_launch_down<T, HC>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
}

template <ggml_type T>
static void tt_hc_read_launch_down_type(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * r, const ggml_tensor * b, const ggml_tensor * inj_prev, const ggml_tensor * w,
        const ggml_tensor * shared, const ggml_tensor * sg, const ggml_tensor * w_norm, const ggml_tensor * w_down,
        const int mode, const int has_shared, const int64_t d, const int64_t hc, const int64_t k, const int64_t r_lo,
        const int64_t r_inj, const int64_t rows, const int64_t n, const float eps) {

    switch (hc) {
        case 1:
            tt_hc_read_launch_down_hc<T, 1>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case 2:
            tt_hc_read_launch_down_hc<T, 2>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case 4:
            tt_hc_read_launch_down_hc<T, 4>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case 8:
            tt_hc_read_launch_down_hc<T, 8>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        default:
            tt_hc_read_launch_down_hc<T, 0>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
    }
}

template <ggml_type T, int R>
static void tt_hc_read_launch_up_r(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * w_norm, const ggml_tensor * w_up,
        const int64_t d, const int64_t hc, const int64_t r_lo, const int64_t n) {

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    const int block_size = CUDA_TT_HC_NWARPS*warp_size;

    const dim3 block_dims(block_size, 1, 1);
    // the tokens of one CTA (CUDA_TT_HC_UP_TPB for hc <= 4, see tt_hc_read_up)
    const int tpb = (int) std::min<int64_t>(n, R > 0 && R <= 4 ? CUDA_TT_HC_UP_TPB : 1);
    const dim3 block_nums((d + CUDA_TT_HC_NWARPS*CUDA_TT_HC_UP_COLS - 1)/(CUDA_TT_HC_NWARPS*CUDA_TT_HC_UP_COLS), (n + tpb - 1)/tpb, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, (size_t) tpb*CUDA_TT_HC_LO_CHUNK*sizeof(float), ctx.stream());

    ggml_cuda_kernel_launch(tt_hc_read_up<T, R>, launch_params,
        (const float *) w_norm->data,
        (const char *) w_up->data,
        (float *) dst->data,
        (int) d, (int) hc, (int) r_lo, n, (int64_t) tpb);
}

template <ggml_type T>
static void tt_hc_read_launch_up(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * w_norm, const ggml_tensor * w_up,
        const int64_t d, const int64_t hc, const int64_t r_lo, const int64_t n) {

    switch (hc) {
        case 1:
            tt_hc_read_launch_up_r<T, 1>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        case 2:
            tt_hc_read_launch_up_r<T, 2>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        case 4:
            tt_hc_read_launch_up_r<T, 4>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        case 8:
            tt_hc_read_launch_up_r<T, 8>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        default:
            tt_hc_read_launch_up_r<T, 0>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
    }
}

void ggml_cuda_tt_qwen4_hc_read(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int32_t mode       = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HR_MODE);
    const int32_t has_shared = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HR_FLAGS) & 1;
    const int32_t r_inj      = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HR_R_INJ);
    const float   eps        = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_HR_EPS);

    GGML_ASSERT(ggml_cuda_tt_qwen4_hc_read_supported(dst));

    int idx = 0;
    const ggml_tensor * r        = dst->src[idx++];
    const ggml_tensor * b        = nullptr;
    const ggml_tensor * inj_prev = nullptr;
    const ggml_tensor * w        = nullptr;
    if (mode != GGML_TT_HC_NONE) {
        b        = dst->src[idx++];
        inj_prev = dst->src[idx++];
        if (mode == GGML_TT_HC_PARTS) {
            w = dst->src[idx++];
        }
    }
    const ggml_tensor * w_norm = dst->src[idx++];
    const ggml_tensor * w_down = dst->src[idx++];
    const ggml_tensor * w_up   = dst->src[idx++];
    const ggml_tensor * shared = nullptr;
    const ggml_tensor * sg     = nullptr;
    if (has_shared) {
        shared = dst->src[idx++];
        sg     = dst->src[idx++];
    }

    const int64_t d    = r->ne[0];
    const int64_t hc   = r->ne[1];
    const int64_t n    = r->ne[2];
    const int64_t k    = w ? w->ne[0] : 0;
    const int64_t r_lo = w_up->ne[0];
    const int64_t rows = w_down->ne[1];

    switch (w_down->type) {
        case GGML_TYPE_Q8_0:
            tt_hc_read_launch_down_type<GGML_TYPE_Q8_0>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_Q5_0:
            tt_hc_read_launch_down_type<GGML_TYPE_Q5_0>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_BF16:
            tt_hc_read_launch_down_type<GGML_TYPE_BF16>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_F16:
            tt_hc_read_launch_down_type<GGML_TYPE_F16>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_F32:
            tt_hc_read_launch_down_type<GGML_TYPE_F32>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        default:
            GGML_ABORT("tt_qwen4_hc_read: unsupported weight type %s\n", ggml_type_name(w_down->type));
    }

    switch (w_up->type) {
        case GGML_TYPE_Q8_0:
            tt_hc_read_launch_up<GGML_TYPE_Q8_0>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        case GGML_TYPE_Q5_0:
            tt_hc_read_launch_up<GGML_TYPE_Q5_0>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        case GGML_TYPE_BF16:
            tt_hc_read_launch_up<GGML_TYPE_BF16>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        case GGML_TYPE_F16:
            tt_hc_read_launch_up<GGML_TYPE_F16>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        case GGML_TYPE_F32:
            tt_hc_read_launch_up<GGML_TYPE_F32>(ctx, dst, w_norm, w_up, d, hc, r_lo, n);
            break;
        default:
            GGML_ABORT("tt_qwen4_hc_read: unsupported weight type %s\n", ggml_type_name(w_up->type));
    }
}
