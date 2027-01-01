#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cfloat>
#include <cstdint>

// tt_sol_attn: the block-sparse attention with a pooled summary tail (S-87 M3)
//
// The CPU reference (src/ggml-cpu/tt-ops.cpp) defines the semantics.  The inputs
// and the output are the contiguous [D, H, T, N] F32 tensors of the attention
// builders.  In that layout a token row is D contiguous floats, the heads of a
// token follow each other, so the unit (head h, batch n) owns
//
//   base = (h + H*n)*D,  row r, channel c  ->  base + r*(D*H) + c
//
// i.e. the rows of one head are D*H floats apart (rs below).  The pooled
// work spaces (km, vs, kmean, kvar, scores, exact) are per unit and keep the
// dense D stride.
//
// The computation is split into four kernels:
//
//   tt_sol_pool   the mean K and the sum V of every block
//   tt_sol_stats  the mean and the variance of the block means (over the blocks)
//   tt_sol_route  the routing: the score of every (query block, key block) pair
//                 and the exact/pooled decision
//   tt_sol_exact  the softmax: the exact blocks and the pooled tails in one sum
//   tt_sol_qblock the fast path of the same (one CTA per query block, D == 128)
//
// The routing arithmetic follows the CPU reference operation by operation (the
// same summation order over the channels and over the blocks), so that the two
// backends make the same exact/pooled decision for the same input.

namespace {

constexpr int   CUDA_TT_SOL_MAX_D   = 128;
constexpr int   CUDA_TT_SOL_THREADS = 128;
constexpr float CUDA_TT_SOL_NEG     = -3.4e38f;

// The inputs are F32 (the CPU reference / graph A/B) or BF16 (the H3 video DiT's bf16
// activation tier).  The kernels take void * plus a uniform bf16 flag and convert to F32 on
// load; the arithmetic stays F32.  (A templated kernel here trips nvcc 13.5 sm_121a stub
// generation: __wrapper__device_stub drops a parameter, so we keep it non-template.)
__device__ __forceinline__ float tt_sol_ld(const void * p, size_t i, bool bf16) {
    return bf16 ? __bfloat162float(((const nv_bfloat16 *) p)[i]) : ((const float *) p)[i];
}
__device__ __forceinline__ float4 tt_sol_ld4(const void * p, size_t i, bool bf16) {
    if (bf16) {
        const nv_bfloat16 * q = (const nv_bfloat16 *) p + i;
        const float2 a = __bfloat1622float2(*(const __nv_bfloat162 *) q);
        const float2 b = __bfloat1622float2(*(const __nv_bfloat162 *) (q + 2));
        return make_float4(a.x, a.y, b.x, b.y);
    }
    const float * f = (const float *) p + i;
    return *(const float4 *) f;
}

// the fast path: one CTA per (query block, unit)
constexpr int   CUDA_TT_SOL_QB_THREADS = 256;   // 8 warps
constexpr int   CUDA_TT_SOL_QB_ROWS    = 64;    // the rows of a query/key block
constexpr int   CUDA_TT_SOL_QB_DC      = 32;    // the chunk of the head dimension
constexpr int   CUDA_TT_SOL_QB_COLS    = 4;     // the columns of a thread in the score tile
constexpr int   CUDA_TT_SOL_COL_STRIDE = 16;    // the stride of the key rows of a thread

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
__global__ void tt_sol_pool(
        const void * k,
        const void * v,
        float       * GGML_CUDA_RESTRICT km,
        float       * GGML_CUDA_RESTRICT vs,
        const int d,
        const bool bf16,
        const int rs,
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
    const size_t  base = (size_t) bh*d;

    float km_v = 0.0f;
    float vs_v = 0.0f;
    for (int64_t i = 0; i < len; ++i) {
        const size_t off = base + (size_t) (a + i)*rs + c;
        km_v += tt_sol_ld(k, off, bf16);
        vs_v += tt_sol_ld(v, off, bf16);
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
__global__ void tt_sol_route(
        const void * q,
        const float * GGML_CUDA_RESTRICT km,
        const float * GGML_CUDA_RESTRICT kmean,
        const float * GGML_CUDA_RESTRICT kvar,
        float       * GGML_CUDA_RESTRICT scores,
        uint8_t     * GGML_CUDA_RESTRICT exact,
        const int d,
        const bool bf16,
        const int rs,
        const int t,
        const int block,
        const int nk,
        const int nq,
        const float tau,
        const float log2s,
        const int sink_kv0,
        const int sink_kv1,
        const int sink_q0,
        const int sink_q1,
        const int token_aug) {

    __shared__ float qm[CUDA_TT_SOL_MAX_D];
    __shared__ float qm_peer[CUDA_TT_SOL_MAX_D];
    __shared__ int   s_token_peer;
    __shared__ float s_thr;
    __shared__ float s_thr_peer;

    ggml_cuda_pdl_sync();

    const int     c    = threadIdx.x;
    const int     qb   = blockIdx.x;
    const int64_t bh   = blockIdx.y;
    const int64_t a    = (int64_t) qb*block;
    const int64_t qlen = min((int64_t) block, (int64_t) t - a);
    const size_t  base = (size_t) bh*d;

    // the centroid of the live query rows of this block
    float qsum = 0.0f;
    if (c < d) {
        for (int64_t i = 0; i < qlen; ++i) {
            qsum += tt_sol_ld(q, base + (size_t) (a + i)*rs + c, bf16);
        }
        qm[c] = qsum/(float) qlen;
    }
    __syncthreads();

    // Comfy's token routing sends a block to token-wise exact attention only when
    // both members of the adjacent query-block pair left it unrouted.  We do not
    // need the histogram/list split: the listed tokens and the remaining candidate
    // tokens are all exact, so making the shared unrouted blocks exact produces the
    // same attention set.
    if (token_aug > 0) {
        const int peer_qb  = qb ^ 1;
        const int64_t peer_a = (int64_t) peer_qb*block;
        const int64_t peer_len = min((int64_t) block, (int64_t) t - peer_a);
        if (c < d) {
            float qsum_peer = 0.0f;
            for (int64_t i = 0; i < peer_len; ++i) {
                qsum_peer += tt_sol_ld(q, base + (size_t) (peer_a + i)*rs + c, bf16);
            }
            qm_peer[c] = peer_len > 0 ? qsum_peer/(float) peer_len : 0.0f;
        }
        if (threadIdx.x == 0) {
            s_token_peer = peer_len > 0 ? 1 : 0;
            if (peer_len > 0) {
                float var = 0.0f;
                for (int j = 0; j < d; ++j) {
                    var += qm_peer[j]*qm_peer[j]*kvar[(size_t) bh*d + j];
                }
                s_thr_peer = tau*sqrtf(var*log2s*log2s + 1e-6f);
            }
        }
        __syncthreads();
    }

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

        bool is_exact = score > threshold || forced;
        if (token_aug > 0 && s_token_peer && !is_exact) {
            float peer_score = 0.0f;
            for (int j = 0; j < d; ++j) {
                peer_score += qm_peer[j]*(km[((size_t) bh*nk + kb)*d + j] - kmean[(size_t) bh*d + j]);
            }
            peer_score *= log2s;
            const int peer_band = kb - (qb ^ 1);
            const bool peer_forced = (peer_band >= -1 && peer_band <= 1) ||
                (kb >= sink_kv0 && kb < sink_kv1) ||
                ((qb ^ 1) >= sink_q0 && (qb ^ 1) < sink_q1);
            if (!(peer_score > s_thr_peer || peer_forced)) {
                is_exact = true;
            }
        }

        const size_t pair = ((size_t) bh*nq + qb)*nk + kb;
        exact[pair]  = is_exact ? 1 : 0;
        scores[pair] = score;
    }
}

// the softmax of one row: the exact blocks and the pooled tails in one sum
__global__ void tt_sol_exact(
        const void * q,
        const void * k,
        const void * v,
        const float * GGML_CUDA_RESTRICT vs,
        const float * GGML_CUDA_RESTRICT kmean,
        const float * GGML_CUDA_RESTRICT scores,
        const uint8_t * GGML_CUDA_RESTRICT exact,
        float       * GGML_CUDA_RESTRICT out,
        const int d,
        const int rs,
        const int t,
        const int block,
        const int nk,
        const int nq,
        const float log2s,
        const bool bf16) {

    extern __shared__ float sh[];

    float * qrow = sh;                      // CUDA_TT_SOL_MAX_D
    float * dots = sh + CUDA_TT_SOL_MAX_D;  // block
    float * red  = dots + block;            // 4

    ggml_cuda_pdl_sync();

    const int     c    = threadIdx.x;
    const int     row  = blockIdx.x;
    const int64_t bh   = blockIdx.y;
    const int     qb   = row/block;
    const size_t  base = (size_t) bh*d;

    const float qv = (c < d) ? tt_sol_ld(q, base + (size_t) row*rs + c, bf16) : 0.0f;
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
            
            for (int j = lane; j < d; j += 32) {
                s += qrow[j]*tt_sol_ld(k, base + (size_t) (a + i)*rs + j, bf16);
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
                acc += p*tt_sol_ld(v, base + (size_t) (a + i)*rs + c, bf16);
            }
        }

        __syncthreads();
    }

    const float inv = den > 1e-30f ? 1.0f/den : 0.0f;
    if (c < d) {
        out[base + (size_t) row*rs + c] = acc*inv;
    }
}

// tt_sol_qblock: the fast path of tt_sol_attn
//
// One CTA per (query block, unit).  The whole query block (up to 64 rows) and
// the whole key block (up to 64 rows) are processed together, so the weights of
// a key block are read once for the 64 query rows instead of once per row.
//
// The pooled tail is row independent: its score is the score of the centroid of
// the query block against the centroid of the key block, so the tail is summed
// once per query block and added to every row at the end.
//
// The three phases of one key block:
//
//   1. the score tile S[64][64] = Q_block * K_block^T (4x4 register tiling)
//   2. the online softmax update of the 64 rows (one warp per 8 rows)
//   3. the value accumulation: acc[64][128] += P * V_block (8 rows x 4 channels)
//
// The head dimension of the fast path is 128 (the H3 layout); the other shapes
// fall back to tt_sol_exact (one CTA per row).
__global__ void tt_sol_qblock(
        const void * q,
        const void * k,
        const void * v,
        const float * GGML_CUDA_RESTRICT vs,
        const float * GGML_CUDA_RESTRICT kmean,
        const float * GGML_CUDA_RESTRICT scores,
        const uint8_t * GGML_CUDA_RESTRICT exact,
        float       * GGML_CUDA_RESTRICT out,
        const int d,
        const int rs,
        const int t,
        const int block,
        const int nk,
        const int nq,
        const float log2s,
        const bool bf16) {

    extern __shared__ float sh[];

    // the shared tiles.  The row stride of the Q and of the K tile is 36 floats
    // (not 32): a stride of 32 floats would put every row of a tile in the same bank
    // group (8-way conflict on the LDS.128 of the tile).  The padding of 4
    // floats rotates the rows over the bank groups.
    float * qc    = sh;                                  // 64*36: the chunk of Q
    float * kc    = qc + CUDA_TT_SOL_QB_ROWS*36;         // 64*36: the chunk of K
    float * ss    = kc + CUDA_TT_SOL_QB_ROWS*36;         // 64*66: the score tile
    float * kms   = ss + CUDA_TT_SOL_QB_ROWS*66;         // 128: the mean of K
    float * apool = kms + CUDA_TT_SOL_MAX_D;             // 128: the pooled tail
    float * mrow  = apool + CUDA_TT_SOL_MAX_D;          // 64: the maximum of every row
    float * drow  = mrow + CUDA_TT_SOL_QB_ROWS;          // 64: the denominator of every row
    float * resc  = drow + CUDA_TT_SOL_QB_ROWS;          // 64: the rescale of every row
    float * sscore = resc + CUDA_TT_SOL_QB_ROWS;         // nk: the scores of the query block
    uint8_t * sexact = (uint8_t *) (sscore + nk);        // nk: the exact flags

    ggml_cuda_pdl_sync();

    const int     tid   = threadIdx.x;
    const int     qb    = blockIdx.x;
    const int64_t bh    = blockIdx.y;
    const int64_t qa    = (int64_t) qb*block;
    const int     qlen  = (int) min((int64_t) block, (int64_t) t - qa);
    const size_t  base  = (size_t) bh*d;
    const size_t  pair0 = (size_t) bh*nq + qb;

    // the roles of the thread in the score tile (4 rows x 4 columns)
    const int rg1  = tid/16;                             // 16 row groups of 4 rows
    const int cg1  = tid%16;                             // 16 column groups of 4 columns
    const int r0   = rg1*CUDA_TT_SOL_QB_COLS;
    // The four key rows of a thread are strided by 16, not consecutive: the K
    // tile is read with float4 loads whose addresses are then 36 floats apart
    // between the lanes of a phase (36 = 4 mod 8), which puts every lane of the
    // phase on its own bank group.  With consecutive rows the lanes would be
    // 4 rows = 144 floats apart (144 = 16 mod 32) and four lanes would share
    // the same four banks: a 4-way conflict on every K load.
    const int j0   = cg1;

    // the roles of the thread in the value accumulation (8 rows x 4 channels)
    const int rg3  = tid/32;                             // 8 row groups of 8 rows
    const int cg3  = tid%32;                             // 32 channel groups of 4 channels
    const int r3   = rg3*8;
    const int c0   = cg3*4;

    // the initialization of the shared state
    for (int idx = tid; idx < CUDA_TT_SOL_QB_ROWS; idx += CUDA_TT_SOL_QB_THREADS) {
        mrow[idx] = CUDA_TT_SOL_NEG;
        drow[idx] = 0.0f;
        resc[idx] = 1.0f;
    }
    for (int idx = tid; idx < CUDA_TT_SOL_MAX_D; idx += CUDA_TT_SOL_QB_THREADS) {
        kms  [idx] = (idx < d) ? kmean[(size_t) bh*d + idx] : 0.0f;
        apool[idx] = 0.0f;
    }
    __syncthreads();

    // the pooled tail: the same for every row of the query block.
    // The scores of the query block are staged in shared first: read from the
    // global memory one by one, the chain of the dependent loads costs more than
    // the arithmetic of the tail itself.
    for (int idx = tid; idx < nk; idx += CUDA_TT_SOL_QB_THREADS) {
        sscore[idx] = scores[pair0*nk + idx];
        sexact[idx] = exact[pair0*nk + idx];
    }
    __syncthreads();

    float m_pool = CUDA_TT_SOL_NEG;
    for (int kb = 0; kb < nk; ++kb) {
        if (sexact[kb] == 0) {
            m_pool = fmaxf(m_pool, sscore[kb]);
        }
    }

    float den_pool = 0.0f;
    for (int kb = 0; kb < nk; ++kb) {
        if (sexact[kb] != 0) {
            continue;
        }
        const int64_t a   = (int64_t) kb*block;
        const int64_t len = min((int64_t) block, (int64_t) t - a);
        const float p = exp2f(sscore[kb] - m_pool);
        den_pool += p*(float) len;
        if (tid < d) {
            apool[tid] += p*vs[((size_t) bh*nk + kb)*d + tid];
        }
    }

    // the dot of the query rows with the mean of K (it does not depend on the key block)
    float qdot[CUDA_TT_SOL_QB_COLS];
#pragma unroll
    for (int i = 0; i < CUDA_TT_SOL_QB_COLS; ++i) {
        qdot[i] = 0.0f;
        const int64_t row = qa + r0 + i;
        if (row < t) {
            float s = 0.0f;
            for (int c = 0; c < d; ++c) {
                s += tt_sol_ld(q, base + (size_t) row*rs + c, bf16)*kms[c];
            }
            qdot[i] = s;
        }
    }

    // the accumulator of the 4 output channels of this thread (8 rows)
    float accv[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            accv[i][j] = 0.0f;
        }
    }

    for (int kb = 0; kb < nk; ++kb) {
        if (exact[pair0*nk + kb] == 0) {
            continue;
        }

        const int64_t ka   = (int64_t) kb*block;
        const int     klen = (int) min((int64_t) block, (int64_t) t - ka);

        // phase 1: the score tile
        float sacc[CUDA_TT_SOL_QB_COLS][CUDA_TT_SOL_QB_COLS];
#pragma unroll
        for (int i = 0; i < CUDA_TT_SOL_QB_COLS; ++i) {
#pragma unroll
            for (int jj = 0; jj < CUDA_TT_SOL_QB_COLS; ++jj) {
                sacc[i][jj] = 0.0f;
            }
        }

        for (int dc = 0; dc < d; dc += CUDA_TT_SOL_QB_DC) {
            __syncthreads();

            // the chunk of Q and the chunk of K, read coalesced
            for (int idx = tid; idx < CUDA_TT_SOL_QB_ROWS*CUDA_TT_SOL_QB_DC; idx += CUDA_TT_SOL_QB_THREADS) {
                const int r  = idx/CUDA_TT_SOL_QB_DC;
                const int dd = idx%CUDA_TT_SOL_QB_DC;
                qc[r*36 + dd] = (r < qlen && dc + dd < d) ? tt_sol_ld(q, base + (size_t) (qa + r)*rs + dc + dd, bf16) : 0.0f;

                const int64_t krow = ka + r;
                kc[r*36 + dd] = (krow < t) ? tt_sol_ld(k, base + (size_t) krow*rs + dc + dd, bf16) : 0.0f;
            }
            __syncthreads();

            for (int dd = 0; dd < CUDA_TT_SOL_QB_DC && dc + dd < d; dd += 4) {
                float4 kv[CUDA_TT_SOL_QB_COLS];
#pragma unroll
                for (int jj = 0; jj < CUDA_TT_SOL_QB_COLS; ++jj) {
                    kv[jj] = *(const float4 *) (kc + (j0 + jj*CUDA_TT_SOL_COL_STRIDE)*36 + dd);
                }

                float4 qv[CUDA_TT_SOL_QB_COLS];
#pragma unroll
                for (int i = 0; i < CUDA_TT_SOL_QB_COLS; ++i) {
                    qv[i] = *(const float4 *) (qc + (r0 + i)*36 + dd);
                }

#pragma unroll
                for (int i = 0; i < CUDA_TT_SOL_QB_COLS; ++i) {
#pragma unroll
                    for (int jj = 0; jj < CUDA_TT_SOL_QB_COLS; ++jj) {
                        sacc[i][jj] += qv[i].x*kv[jj].x + qv[i].y*kv[jj].y +
                                       qv[i].z*kv[jj].z + qv[i].w*kv[jj].w;
                    }
                }
            }
        }

        // the score tile of this key block
        __syncthreads();
#pragma unroll
        for (int i = 0; i < CUDA_TT_SOL_QB_COLS; ++i) {
            const int r = r0 + i;
#pragma unroll
            for (int jj = 0; jj < CUDA_TT_SOL_QB_COLS; ++jj) {
                const int j = j0 + jj*CUDA_TT_SOL_COL_STRIDE;
                ss[r*66 + j] = (r < qlen && j < klen) ? (sacc[i][jj] - qdot[i])*log2s
                             : (r < qlen ? -INFINITY : 0.0f);
            }
        }
        __syncthreads();

        // phase 2: the online softmax update of the rows
        {
            const int warp = tid/32;
            const int lane = tid%32;

            for (int r = warp; r < CUDA_TT_SOL_QB_ROWS; r += CUDA_TT_SOL_QB_THREADS/32) {
                if (r >= qlen) {
                    continue;
                }

                const float2 s2 = *(const float2 *) (ss + r*66 + lane*2);

                float lm = fmaxf(s2.x, s2.y);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, off));
                }

                const float mold = mrow[r];
                const float mnew = fmaxf(mold, lm);
                const float rs   = exp2f(mold - mnew);

                const float p0 = exp2f(s2.x - mnew);
                const float p1 = exp2f(s2.y - mnew);
                *(float2 *) (ss + r*66 + lane*2) = make_float2(p0, p1);

                float ssum = p0 + p1;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    ssum += __shfl_xor_sync(0xffffffffu, ssum, off);
                }

                if (lane == 0) {
                    drow[r] = drow[r]*rs + ssum;
                    mrow[r] = mnew;
                    resc[r] = rs;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // phase 3: the value accumulation (8 rows x 4 channels per thread)
        {
            float rsc[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                rsc[i] = resc[r3 + i];
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    accv[i][j] *= rsc[i];
                }
            }

            for (int j = 0; j < klen; ++j) {
                const float4 vv = tt_sol_ld4(v, base + (size_t) (ka + j)*rs + c0, bf16);

                float p[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    p[i] = ss[(r3 + i)*66 + j];
                }

#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    accv[i][0] += p[i]*vv.x;
                    accv[i][1] += p[i]*vv.y;
                    accv[i][2] += p[i]*vv.z;
                    accv[i][3] += p[i]*vv.w;
                }
            }
        }
    }

    // the combination of the exact part and of the pooled tail
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = r3 + i;
        if (r >= qlen) {
            continue;
        }

        const float M      = fmaxf(mrow[r], m_pool);
        const float w_ex   = exp2f(mrow[r] - M);
        const float w_pool = exp2f(m_pool - M);
        const float den    = drow[r]*w_ex + den_pool*w_pool;
        const float inv    = den > 1e-30f ? 1.0f/den : 0.0f;

        float * orow_out = out + base + (size_t) (qa + r)*rs + c0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            orow_out[j] = (accv[i][j]*w_ex + apool[c0 + j]*w_pool)*inv;
        }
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
    if (q->type != k->type || q->type != v->type ||
        (q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_BF16)) {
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
    const int32_t token_aug = ggml_tt_get_param_i32(op, GGML_TT_PARAM_SOL_FLAGS);
    if (sink_kv0 < 0 || sink_kv1 < sink_kv0 || sink_q0 < 0 || sink_q1 < sink_q0) {
        return false;
    }
    if (token_aug < 0 || token_aug > 256 || token_aug % 64 != 0) {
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
    const int32_t token_aug = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_SOL_FLAGS);
    const float   tau      = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_SOL_TAU);
    const float   scale    = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_SOL_SCALE);

    const float log2s = scale*1.4426950408889634f;

    const int64_t nk = (t + block - 1)/block;
    const int64_t nq = nk;
    // the rows of one head are d*H floats apart in the [D, H, T, N] layout
    const int64_t rs = d*q->ne[1];

    ggml_cuda_pool_alloc<float>   km    (ctx.pool(), (size_t) bh*nk*d);
    ggml_cuda_pool_alloc<float>   vs    (ctx.pool(), (size_t) bh*nk*d);
    ggml_cuda_pool_alloc<float>   kmean (ctx.pool(), (size_t) bh*d);
    ggml_cuda_pool_alloc<float>   kvar  (ctx.pool(), (size_t) bh*d);
    ggml_cuda_pool_alloc<float>   scores(ctx.pool(), (size_t) bh*nq*nk);
    ggml_cuda_pool_alloc<uint8_t> exact (ctx.pool(), (size_t) bh*nq*nk);

    const bool bf16 = q->type == GGML_TYPE_BF16;

    ggml_cuda_kernel_launch(
        tt_sol_pool,
        ggml_cuda_kernel_launch_params(dim3(nk, bh, 1), dim3(CUDA_TT_SOL_THREADS, 1, 1), 0, ctx.stream()),
        k->data,
        v->data,
        km.get(),
        vs.get(),
        d, bf16, rs, t, block, nk);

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
        q->data,
        km.get(),
        kmean.get(),
        kvar.get(),
        scores.get(),
        exact.get(),
        d, bf16, rs, t, block, nk, nq, tau, log2s, sink_kv0, sink_kv1, sink_q0, sink_q1,
        token_aug);

    // the fast path: the head dimension of 128 and the blocks of at most 64 rows
    if (d == CUDA_TT_SOL_MAX_D && block <= CUDA_TT_SOL_QB_ROWS) {
        const size_t shmem = (2*CUDA_TT_SOL_QB_ROWS*36 +
                              CUDA_TT_SOL_QB_ROWS*66 +
                              2*CUDA_TT_SOL_MAX_D + 3*CUDA_TT_SOL_QB_ROWS)*sizeof(float) +
                              nk*(sizeof(float) + sizeof(uint8_t));

        ggml_cuda_kernel_launch(
            tt_sol_qblock,
            ggml_cuda_kernel_launch_params(dim3(nq, bh, 1), dim3(CUDA_TT_SOL_QB_THREADS, 1, 1), shmem, ctx.stream()),
            q->data,
            k->data,
            v->data,
            vs.get(),
            kmean.get(),
            scores.get(),
            exact.get(),
            (float *) dst->data,
            d, rs, t, block, nk, nq, log2s, bf16);

        return;
    }

    const size_t shmem = (CUDA_TT_SOL_MAX_D + block + 4)*sizeof(float);

    ggml_cuda_kernel_launch(
        tt_sol_exact,
        ggml_cuda_kernel_launch_params(dim3(t, bh, 1), dim3(CUDA_TT_SOL_THREADS, 1, 1), shmem, ctx.stream()),
        q->data,
        k->data,
        v->data,
        vs.get(),
        kmean.get(),
        scores.get(),
        exact.get(),
        (float *) dst->data,
        d, rs, t, block, nk, nq, log2s, bf16);
}
