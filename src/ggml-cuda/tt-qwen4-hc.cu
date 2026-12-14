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
template <ggml_type T, int N, int R>
static __device__ __forceinline__ void tt_hc_dot_rows_range(
        const char * row0, size_t row_stride, float * acc, const float * x, int n,
        int it_begin, int it_end, int lane, int warp_size) {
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
                    w[u][r].fma(x, chunk*W::elems, lane, acc[r]);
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

// the rows of W_up of the column c, one per stream (R = hc), dotted with x in one go; the
// iterations are 8/R so that a lane holds 8 chunks whichever hc is (the registers of a CTA are
// capped by the launch bounds, see tt_hc_read_up). part is the part[] of the warp, R entries of
// it are accumulated into with compile time indices. R = 0: hc is not 1 / 2 / 4 / 8, one row at a
// time (part is indexed at run time, it lives in local memory; the launch picks R per hc so that
// this path is not compiled into the kernels of the powers of two).
template <ggml_type T, int R>
static __device__ __forceinline__ void tt_hc_up_dot(
        const char * w_up, float (&part)[CUDA_TT_HC_MAX_HC], const float * x, int n, int c, int d,
        int row_bytes, int l0, int hc, int lane, int warp_size) {
    if constexpr (R > 0) {
        constexpr int N = 8 / R < 1 ? 1 : 8 / R;

        const char * row0 = w_up + (size_t) c*row_bytes + tt_hc_w<T>::elem_offset(l0);

        tt_hc_dot_rows<T, N, R>(row0, (size_t) d*row_bytes, part, x, n, lane, warp_size);
    } else {
        for (int s = 0; s < hc; ++s) {
            tt_hc_dot_rows<T, 2, 1>(
                w_up + (size_t) (c + s*d)*row_bytes + tt_hc_w<T>::elem_offset(l0), 0, &part[s], x, n, lane, warp_size);
        }
    }
}

static __device__ __forceinline__ float tt_hc_sigmoid(float x) {
    return 1.0f/(1.0f + expf(-x));
}

static __device__ __forceinline__ float tt_hc_silu(float x) {
    return x/(1.0f + expf(-x));
}

template <ggml_type T>
static __global__ void __launch_bounds__(CUDA_TT_HC_NWARPS*ggml_cuda_get_physical_warp_size())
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
        const int64_t inj_stride,  // floats between the tokens of inj_prev
        const float   eps) {

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    extern __shared__ float xs[]; // hc*d: R', then xn
    __shared__ float rs_s[CUDA_TT_HC_MAX_HC];
    __shared__ float warp_sum[CUDA_TT_HC_MAX_HC][CUDA_TT_HC_NWARPS];
    __shared__ float part_s[CUDA_TT_HC_DOWN_ROWS_PER_CTA][CUDA_TT_HC_DOWN_WPR];

    const int tid      = threadIdx.x;
    const int nthreads = CUDA_TT_HC_NWARPS*warp_size;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int t        = blockIdx.y;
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
    // way for the norm (per stream the columns are taken in the order of the c loop, the same as
    // a separate pass). The loads of the streams of a column are issued together: one round trip
    // to memory per column instead of one per value. s is a compile time index, ss and the loaded
    // values stay in registers.
    float gate[CUDA_TT_HC_MAX_HC] = { 0.0f };
    float ss[CUDA_TT_HC_MAX_HC] = { 0.0f };
#pragma unroll
    for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
        if (s < hc && mode != GGML_TT_HC_NONE) {
            gate[s] = 2.0f*tt_hc_sigmoid(inj_prev[s + t*inj_stride]/hc);
        }
    }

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
            rs[tid + (size_t) t*hc] = rs_s[tid];
        }
    }
    __syncthreads();

    // xn[i] = R'[i] * rs[s] * w_norm[i], the w_norm of the streams of a column are loaded together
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
    __syncthreads();

    // the rows of W_down: di[m] = sum_i w_down[m, i]*xn[i]
    // the row is split between the warps of the CTA, the partial sums are added in shared memory
    float acc = 0.0f;
    if (my_row < rows) {
        const char * row = w_down + (size_t) my_row*row_bytes;
        tt_hc_dot_rows_range<T, CUDA_TT_HC_DOWN_N, 1>(row, 0, &acc, xs, hcd, it_begin, it_end, lane, warp_size);
        acc = warp_reduce_sum<warp_size>(acc);
    }
    if (lane == 0) {
        part_s[rr][seg] = acc;
    }
    __syncthreads();

    ggml_cuda_pdl_lc();

    if (seg == 0 && lane == 0 && my_row < rows) {
        float sum = 0.0f;
#pragma unroll
        for (int k = 0; k < CUDA_TT_HC_DOWN_WPR; ++k) {
            sum += part_s[rr][k];
        }
        if (my_row < r_lo) {
            lo[my_row + (size_t) t*r_lo] = tt_hc_silu(sum/hc);
        } else {
            inj[my_row - r_lo + (size_t) t*hc] = sum;
        }
    }
}

// R = hc (1 / 2 / 4 / 8), 0 for the other values (see tt_hc_up_dot). At least 4 CTAs per SM: the
// 256 CTAs of the launch (d = 2048) are 2 waves instead of 7 with 255 registers per thread.
template <ggml_type T, int R>
static __global__ void __launch_bounds__(CUDA_TT_HC_NWARPS*ggml_cuda_get_physical_warp_size(), 4)
tt_hc_read_up(
        const float * w_norm,
        const char  * w_up,
        float       * dst,
        const int     d,
        const int     hc,
        const int     r_lo,
        const int64_t n) {

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();

    extern __shared__ float lo_s[]; // a chunk of lo
    __shared__ float rs_s[CUDA_TT_HC_MAX_HC];

    const int tid   = threadIdx.x;
    const int warp  = tid / warp_size;
    const int lane  = tid % warp_size;
    const int t     = blockIdx.y;
    const int c     = blockIdx.x*CUDA_TT_HC_NWARPS + warp; // the column of this warp
    const int hcd   = hc*d;
    const int row_bytes = tt_hc_w<T>::row_bytes(r_lo);

    // the weights are constant, they can be read before the PDL wait
    if (c < d) {
        for (int s = 0; s < hc; ++s) {
            const char * row = w_up + (size_t) (c + s*d)*row_bytes;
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

    float part[CUDA_TT_HC_MAX_HC] = { 0.0f };

    for (int l0 = 0; l0 < r_lo; l0 += CUDA_TT_HC_LO_CHUNK) {
        const int ln = min(r_lo - l0, CUDA_TT_HC_LO_CHUNK);

        __syncthreads(); // lo_s and rs_s are free to be written
        for (int l = tid; l < ln; l += CUDA_TT_HC_NWARPS*warp_size) {
            lo_s[l] = lo[l0 + l + (size_t) t*r_lo];
        }
        if (l0 == 0 && tid < hc) {
            rs_s[tid] = rs[tid + (size_t) t*hc];
        }
        __syncthreads();

        if (c < d) {
            tt_hc_up_dot<T, R>(w_up, part, lo_s, ln, c, d, row_bytes, l0, hc, lane, warp_size);
        }
    }

    if (c >= d) {
        return;
    }

    // the streams with compile time indices (part stays in registers)
#pragma unroll
    for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
        if (s < hc) {
            part[s] = warp_reduce_sum<warp_size>(part[s]);
        }
    }

    ggml_cuda_pdl_lc();

    if (lane == 0) {
        float acc = 0.0f;
#pragma unroll
        for (int s = 0; s < CUDA_TT_HC_MAX_HC; ++s) {
            if (s < hc) {
                const int i = c + s*d;
                const float xn = rp[i + (size_t) t*hcd]*rs_s[s]*w_norm[i];
                acc += xn*tt_hc_sigmoid(part[s]);
            }
        }
        mixed[c + (size_t) t*d] = acc/hc;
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

template <ggml_type T>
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
    const dim3 block_nums((rows + CUDA_TT_HC_DOWN_ROWS_PER_CTA - 1)/CUDA_TT_HC_DOWN_ROWS_PER_CTA, n, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, d*hc*sizeof(float), ctx.stream());

    ggml_cuda_kernel_launch(tt_hc_read_down<T>, launch_params,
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
        (int) d, (int) hc, (int) k, (int) r_lo, (int) r_inj, (int) rows, n,
        inj_prev ? inj_prev->nb[1]/sizeof(float) : 0, eps);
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
    const dim3 block_nums((d + CUDA_TT_HC_NWARPS - 1)/CUDA_TT_HC_NWARPS, n, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, CUDA_TT_HC_LO_CHUNK*sizeof(float), ctx.stream());

    ggml_cuda_kernel_launch(tt_hc_read_up<T, R>, launch_params,
        (const float *) w_norm->data,
        (const char *) w_up->data,
        (float *) dst->data,
        (int) d, (int) hc, (int) r_lo, n);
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
            tt_hc_read_launch_down<GGML_TYPE_Q8_0>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_Q5_0:
            tt_hc_read_launch_down<GGML_TYPE_Q5_0>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_BF16:
            tt_hc_read_launch_down<GGML_TYPE_BF16>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_F16:
            tt_hc_read_launch_down<GGML_TYPE_F16>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
            break;
        case GGML_TYPE_F32:
            tt_hc_read_launch_down<GGML_TYPE_F32>(ctx, dst, r, b, inj_prev, w, shared, sg, w_norm, w_down, mode, has_shared, d, hc, k, r_lo, r_inj, rows, n, eps);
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
