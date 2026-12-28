#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cfloat>
#include <cstdint>

// tt_sol_attn: the block-sparse attention with a pooled summary tail (S-87 M3)
//
// The CPU reference (src/ggml-cpu/tt-ops.cpp) defines the semantics.  The inputs
// and the output are the contiguous [D, H, T, N] F32 tensors of the attention
// builders; the unit (head h, batch n) is the contiguous range
//
//   base = (h + H*n)*T*D,  row r, channel c  ->  base + r*D + c
//
// The computation is split into four kernels:
//
//   tt_sol_pool   the mean K and the sum V of every block
//   tt_sol_stats  the mean and the variance of the block means (over the blocks)
//   tt_sol_route  the routing: the score of every (query block, key block) pair
//                 and the exact/pooled decision
//   tt_sol_exact  the softmax: the exact blocks and the pooled tails in one sum
//
// The routing arithmetic follows the CPU reference operation by operation (the
// same summation order over the channels and over the blocks), so that the two
// backends make the same exact/pooled decision for the same input.

namespace {

constexpr int   CUDA_TT_SOL_MAX_D   = 128;
constexpr int   CUDA_TT_SOL_THREADS = 128;
constexpr float CUDA_TT_SOL_NEG     = -3.4e38f;

// the sum over the threads of the block (the result is broadcast to all of them)
static __device__ __forceinline__ float tt_sol_reduce_sum(float v, float * sm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    __syncthreads();

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, off);
    }

    if (lane == 0) {
        sm[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int i = 0; i < nw; ++i) {
            s += sm[i];
        }
        sm[0] = s;
    }
    __syncthreads();

    return sm[0];
}

// the maximum over the threads of the block
static __device__ __forceinline__ float tt_sol_reduce_max(float v, float * sm) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    __syncthreads();

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
    }

    if (lane == 0) {
        sm[warp] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float m = CUDA_TT_SOL_NEG;
        for (int i = 0; i < nw; ++i) {
            m = fmaxf(m, sm[i]);
        }
        sm[0] = m;
    }
    __syncthreads();

    return sm[0];
}

// the mean K and the sum V of every block
static __global__ void tt_sol_pool(
        const float * GGML_CUDA_RESTRICT k,
        const float * GGML_CUDA_RESTRICT v,
        float       * GGML_CUDA_RESTRICT km,
        float       * GGML_CUDA_RESTRICT vs,
        const int d,
        const int t,
        const int block,
        const int nk) {

    ggml_cuda_pdl_sync();

    const int c = threadIdx.x;
    if (c >= d) {
        return;
    }

    const int64_t b    = blockIdx.x;
    const int64_t bh   = blockIdx.y;
    const int64_t a    = (int64_t) b*block;
    const int64_t len  = min((int64_t) block, (int64_t) t - a);
    const size_t  base = (size_t) bh*t*d;

    float km_v = 0.0f;
    float vs_v = 0.0f;
    for (int64_t i = 0; i < len; ++i) {
        const size_t off = base + (size_t) (a + i)*d + c;
        km_v += k[off];
        vs_v += v[off];
    }

    const size_t out = ((size_t) bh*nk + b)*d + c;
    km[out] = km_v/(float) len;
    vs[out] = vs_v;
}

// the mean and the variance of the block means
static __global__ void tt_sol_stats(
        const float * GGML_CUDA_RESTRICT km,
        float       * GGML_CUDA_RESTRICT kmean,
        float       * GGML_CUDA_RESTRICT kvar,
        const int d,
        const int nk) {

    ggml_cuda_pdl_sync();

    const int c = threadIdx.x;
    if (c >= d) {
        return;
    }

    const int64_t bh = blockIdx.x;

    float sum = 0.0f;
    for (int64_t b = 0; b < nk; ++b) {
        sum += km[((size_t) bh*nk + b)*d + c];
    }
    const float mean = sum/(float) nk;

    float var = 0.0f;
    for (int64_t b = 0; b < nk; ++b) {
        const float x = km[((size_t) bh*nk + b)*d + c] - mean;
        var += x*x;
    }

    kmean[(size_t) bh*d + c] = mean;
    kvar[ (size_t) bh*d + c] = var/(float) nk;
}

// the routing of the (query block, key block) pairs
static __global__ void tt_sol_route(
        const float * GGML_CUDA_RESTRICT q,
        const float * GGML_CUDA_RESTRICT km,
        const float * GGML_CUDA_RESTRICT kmean,
        const float * GGML_CUDA_RESTRICT kvar,
        float       * GGML_CUDA_RESTRICT scores,
        uint8_t     * GGML_CUDA_RESTRICT exact,
        const int d,
        const int t,
        const int block,
        const int nk,
        const int nq,
        const float tau,
        const float log2s,
        const int sink_kv0,
        const int sink_kv1,
        const int sink_q0,
        const int sink_q1) {

    __shared__ float qm[CUDA_TT_SOL_MAX_D];
    __shared__ float s_thr;

    ggml_cuda_pdl_sync();

    const int     c    = threadIdx.x;
    const int     qb   = blockIdx.x;
    const int64_t bh   = blockIdx.y;
    const int64_t a    = (int64_t) qb*block;
    const int64_t qlen = min((int64_t) block, (int64_t) t - a);
    const size_t  base = (size_t) bh*t*d;

    // the centroid of the live query rows of this block
    float qsum = 0.0f;
    if (c < d) {
        for (int64_t i = 0; i < qlen; ++i) {
            qsum += q[base + (size_t) (a + i)*d + c];
        }
        qm[c] = qsum/(float) qlen;
    }
    __syncthreads();

    // the threshold: the same operations in the same order as the CPU reference
    if (threadIdx.x == 0) {
        float var = 0.0f;
        for (int j = 0; j < d; ++j) {
            var += qm[j]*qm[j]*kvar[(size_t) bh*d + j];
        }
        s_thr = tau*sqrtf(var*log2s*log2s + 1e-6f);
    }
    __syncthreads();

    const float threshold = s_thr;

    for (int64_t kb = c; kb < nk; kb += blockDim.x) {
        float score = 0.0f;
        for (int j = 0; j < d; ++j) {
            score += qm[j]*(km[((size_t) bh*nk + kb)*d + j] - kmean[(size_t) bh*d + j]);
        }
        score *= log2s;

        const int64_t band = kb - qb; // q_offset == 0 in this slice
        const bool forced = (band >= -1 && band <= 1) ||
            (kb >= sink_kv0 && kb < sink_kv1) ||
            (qb >= sink_q0 && qb < sink_q1);

        const size_t pair = ((size_t) bh*nq + qb)*nk + kb;
        exact[pair]  = (score > threshold || forced) ? 1 : 0;
        scores[pair] = score;
    }
}

// the softmax of one row: the exact blocks and the pooled tails in one sum
static __global__ void tt_sol_exact(
        const float * GGML_CUDA_RESTRICT q,
        const float * GGML_CUDA_RESTRICT k,
        const float * GGML_CUDA_RESTRICT v,
        const float * GGML_CUDA_RESTRICT vs,
        const float * GGML_CUDA_RESTRICT kmean,
        const float * GGML_CUDA_RESTRICT scores,
        const uint8_t * GGML_CUDA_RESTRICT exact,
        float       * GGML_CUDA_RESTRICT out,
        const int d,
        const int t,
        const int block,
        const int nk,
        const int nq,
        const float log2s) {

    extern __shared__ float sh[];

    float * qrow = sh;                      // CUDA_TT_SOL_MAX_D
    float * dots = sh + CUDA_TT_SOL_MAX_D;  // block
    float * red  = dots + block;            // 4

    ggml_cuda_pdl_sync();

    const int     c    = threadIdx.x;
    const int     row  = blockIdx.x;
    const int64_t bh   = blockIdx.y;
    const int     qb   = row/block;
    const size_t  base = (size_t) bh*t*d;

    const float qv = (c < d) ? q[base + (size_t) row*d + c] : 0.0f;
    if (c < d) {
        qrow[c] = qv;
    }
    __syncthreads();

    // dot(q, kmean_all)
    const float qdot = tt_sol_reduce_sum((c < d) ? qv*kmean[(size_t) bh*d + c] : 0.0f, red);

    float acc = 0.0f; // the accumulator of this channel
    float m   = CUDA_TT_SOL_NEG;
    float den = 0.0f;

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int nw   = blockDim.x >> 5;

    for (int kb = 0; kb < nk; ++kb) {
        const size_t pair = ((size_t) bh*nq + qb)*nk + kb;

        if (exact[pair] == 0) {
            // the pooled tail: the score of the block centroid, the value is the
            // sum of the V rows of the block, the weight is the number of rows
            const float score = scores[pair];

            const float m_new = fmaxf(m, score);
            const float rescale = exp2f(m - m_new);
            acc *= rescale;
            den *= rescale;
            m = m_new;

            const int64_t a   = (int64_t) kb*block;
            const int64_t len = min((int64_t) block, (int64_t) t - a);
            const float p = exp2f(score - m);

            den += p*(float) len;
            if (c < d) {
                acc += p*vs[((size_t) bh*nk + kb)*d + c];
            }
            continue;
        }

        // the exact block: the dot products of the row with the rows of the block
        const int64_t a   = (int64_t) kb*block;
        const int64_t len = min((int64_t) block, (int64_t) t - a);

        for (int64_t i = warp; i < len; i += nw) {
            float s = 0.0f;
            const float * kr = k + base + (size_t) (a + i)*d;
            for (int j = lane; j < d; j += 32) {
                s += qrow[j]*kr[j];
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                s += __shfl_down_sync(0xffffffffu, s, off);
            }
            if (lane == 0) {
                dots[i] = s;
            }
        }
        __syncthreads();

        float lm = CUDA_TT_SOL_NEG;
        for (int64_t i = c; i < len; i += blockDim.x) {
            lm = fmaxf(lm, dots[i]);
        }
        const float m_block = tt_sol_reduce_max(lm, red);

        const float m_new = fmaxf(m, m_block);
        const float rescale = exp2f(m - m_new);
        acc *= rescale;
        den *= rescale;
        m = m_new;

        for (int64_t i = 0; i < len; ++i) {
            const float score = (dots[i] - qdot)*log2s;
            const float p = exp2f(score - m);
            den += p;
            if (c < d) {
                acc += p*v[base + (size_t) (a + i)*d + c];
            }
        }

        __syncthreads();
    }

    const float inv = den > 1e-30f ? 1.0f/den : 0.0f;
    if (c < d) {
        out[base + (size_t) row*d + c] = acc*inv;
    }
}

} // namespace

bool ggml_cuda_tt_sol_attn_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_SOL_ATTN)) {
        return false;
    }

    if (op->type != GGML_TYPE_F32) {
        return false;
    }

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];

    if (q == NULL || k == NULL || v == NULL) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(q) || !ggml_is_contiguous(k) || !ggml_is_contiguous(v) || !ggml_is_contiguous(op)) {
        return false;
    }
    if (q->ne[0] != k->ne[0] || q->ne[0] != v->ne[0]) {
        return false;
    }
    if (q->ne[1] != k->ne[1] || q->ne[1] != v->ne[1]) {
        return false;
    }
    if (q->ne[2] != k->ne[2] || q->ne[2] != v->ne[2]) {
        return false;
    }
    if (q->ne[3] != k->ne[3] || q->ne[3] != v->ne[3]) {
        return false;
    }
    if (op->ne[0] != q->ne[0] || op->ne[1] != q->ne[1] || op->ne[2] != q->ne[2] || op->ne[3] != q->ne[3]) {
        return false;
    }

    const int64_t d = q->ne[0];
    const int64_t t = q->ne[2];

    if (d < 1 || d > CUDA_TT_SOL_MAX_D || t < 1) {
        return false;
    }

    const int32_t block = ggml_tt_get_param_i32(op, GGML_TT_PARAM_SOL_BLOCK);
    if (block < 1 || block > 256) {
        return false;
    }

    const int32_t sink_kv0 = ggml_tt_get_param_i32(op, GGML_TT_PARAM_SOL_SINK_KV0);
    const int32_t sink_kv1 = ggml_tt_get_param_i32(op, GGML_TT_PARAM_SOL_SINK_KV1);
    const int32_t sink_q0  = ggml_tt_get_param_i32(op, GGML_TT_PARAM_SOL_SINK_Q0);
    const int32_t sink_q1  = ggml_tt_get_param_i32(op, GGML_TT_PARAM_SOL_SINK_Q1);
    if (sink_kv0 < 0 || sink_kv1 < sink_kv0 || sink_q0 < 0 || sink_q1 < sink_q0) {
        return false;
    }

    const int64_t nk = (t + block - 1)/block;
    if (sink_kv1 > nk || sink_q1 > nk) {
        return false;
    }

    // the grid of the kernels has one block per (unit, ...)
    if (q->ne[1]*q->ne[3] > 65535) {
        return false;
    }

    return true;
}

void ggml_cuda_tt_sol_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * v = dst->src[2];

    const int64_t d  = q->ne[0];
    const int64_t t  = q->ne[2];
    const int64_t bh = q->ne[1]*q->ne[3];

    const int32_t block    = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_BLOCK);
    const int32_t sink_kv0 = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_KV0);
    const int32_t sink_kv1 = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_KV1);
    const int32_t sink_q0  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_Q0);
    const int32_t sink_q1  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_SINK_Q1);
    const float   tau      = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_SOL_TAU);
    const float   scale    = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_SOL_SCALE);

    const float log2s = scale*1.4426950408889634f;

    const int64_t nk = (t + block - 1)/block;
    const int64_t nq = nk;

    ggml_cuda_pool_alloc<float>   km    (ctx.pool(), (size_t) bh*nk*d);
    ggml_cuda_pool_alloc<float>   vs    (ctx.pool(), (size_t) bh*nk*d);
    ggml_cuda_pool_alloc<float>   kmean (ctx.pool(), (size_t) bh*d);
    ggml_cuda_pool_alloc<float>   kvar  (ctx.pool(), (size_t) bh*d);
    ggml_cuda_pool_alloc<float>   scores(ctx.pool(), (size_t) bh*nq*nk);
    ggml_cuda_pool_alloc<uint8_t> exact (ctx.pool(), (size_t) bh*nq*nk);

    ggml_cuda_kernel_launch(
        tt_sol_pool,
        ggml_cuda_kernel_launch_params(dim3(nk, bh, 1), dim3(CUDA_TT_SOL_THREADS, 1, 1), 0, ctx.stream()),
        (const float *) k->data,
        (const float *) v->data,
        km.get(),
        vs.get(),
        d, t, block, nk);

    ggml_cuda_kernel_launch(
        tt_sol_stats,
        ggml_cuda_kernel_launch_params(dim3(bh, 1, 1), dim3(CUDA_TT_SOL_THREADS, 1, 1), 0, ctx.stream()),
        km.get(),
        kmean.get(),
        kvar.get(),
        d, nk);

    ggml_cuda_kernel_launch(
        tt_sol_route,
        ggml_cuda_kernel_launch_params(dim3(nq, bh, 1), dim3(CUDA_TT_SOL_THREADS, 1, 1), 0, ctx.stream()),
        (const float *) q->data,
        km.get(),
        kmean.get(),
        kvar.get(),
        scores.get(),
        exact.get(),
        d, t, block, nk, nq, tau, log2s, sink_kv0, sink_kv1, sink_q0, sink_q1);

    const size_t shmem = (CUDA_TT_SOL_MAX_D + block + 4)*sizeof(float);

    ggml_cuda_kernel_launch(
        tt_sol_exact,
        ggml_cuda_kernel_launch_params(dim3(t, bh, 1), dim3(CUDA_TT_SOL_THREADS, 1, 1), shmem, ctx.stream()),
        (const float *) q->data,
        (const float *) k->data,
        (const float *) v->data,
        vs.get(),
        kmean.get(),
        scores.get(),
        exact.get(),
        (float *) dst->data,
        d, t, block, nk, nq, log2s);
}
