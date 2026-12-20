#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cstdint>
#include <type_traits>

#define CUDA_TT_CANDIDATE_PATH_MAX_BLOCK 1024

template <typename T>
static __device__ __forceinline__ float tt_to_float(T x) {
    return x;
}

template <>
__device__ __forceinline__ float tt_to_float<nv_bfloat16>(nv_bfloat16 x) {
    return __bfloat162float(x);
}

// Keelson S-73 P3c: the dot product over i is a dependent chain (fmaf i + 1 needs fmaf i), so the
// latency of the succ load sits in the chain: ~30 cycles per element against 4 for the fmaf. The
// loads of UNROLL elements are issued first and the fmafs run in the same order on the same values
// => bitwise identical. TT_CANDIDATE_PATH_UNROLL = 1 restores the interleaved form.
static int tt_candidate_path_unroll() {
    static const int env = [] {
        const char * e = getenv("TT_CANDIDATE_PATH_UNROLL");
        return e ? atoi(e) : 8;
    }();
    return env < 1 ? 1 : (env > 16 ? 16 : env);
}

// tt_candidate_path: the greedy selector of the draft model
//
//   v_k     = sum_i pred[i, prev] * h[i, p] * succ[i, cand[k, p]]   (i ascending)
//   score_k = lp[k, p] + v_k
//   k*      = argmax_k score_k (the smallest k on a tie)
//   out[p]  = (cand[k*, p], 1 / sum_k exp(score_k - score_k*))
//   prev    = cand[k*, p]
//
// the candidates with cand[k, p] < 0 are skipped.
//
// one block, R threads: the products pred[i, prev] * h[i, p] are computed once per
// position and the sums are accumulated in the order of i, so that the result is the
// same as the one of the CPU reference implementation.
//
// the codebook tables are [R, rows] (pred[i, r] is at r*R + i): the row stride is R,
// not rows (keelson S-65 D7: with the real tables [256, 24001] the stride `rows` read
// past the end of the table; the cross-backend test could not see it because both
// implementations used the same wrong stride).
template <typename T, int UNROLL>
static __global__ void tt_candidate_path_kernel(
        const float   * lp_ptr,
        const int32_t * cand_ptr,
        const float   * h_ptr,
        const T       * pred_ptr,
        const T       * succ_ptr,
        const int32_t * anchor_ptr,
        float         * dst_ptr,
        const int K, const int P, const int R) {

    // the restrict qualifiers are applied to the local pointers, they must not be part
    // of the signature of a template kernel (the signature has to be the same in the
    // host and in the device pass, see GGML_CUDA_RESTRICT)
    const float   * GGML_CUDA_RESTRICT lp     = lp_ptr;
    const int32_t * GGML_CUDA_RESTRICT cand   = cand_ptr;
    const float   * GGML_CUDA_RESTRICT h      = h_ptr;
    const T       * GGML_CUDA_RESTRICT pred   = pred_ptr;
    const T       * GGML_CUDA_RESTRICT succ   = succ_ptr;
    const int32_t * GGML_CUDA_RESTRICT anchor = anchor_ptr;
    float         * GGML_CUDA_RESTRICT dst    = dst_ptr;

    extern __shared__ float smem[];
    float   * prod   = smem;         // R
    float   * scores = smem + R;     // K
    int32_t * s_prev = (int32_t *) (smem + R + K);

    const int tid = threadIdx.x;

    ggml_cuda_pdl_sync();

    if (tid == 0) {
        s_prev[0] = anchor[0];
    }
    __syncthreads();

    for (int p = 0; p < P; p++) {
        if (tid < R) {
            prod[tid] = tt_to_float(pred[tid + s_prev[0]*R]) * h[tid + p*R];
        }
        __syncthreads();

        if (tid < K) {
            const int32_t c = cand[tid + p*K];
            if (c < 0) {
                scores[tid] = -INFINITY;
            } else {
                float v = 0.0f;
                if constexpr (UNROLL > 1) {
                    int i = 0;
                    for (; i + UNROLL <= R; i += UNROLL) {
                        float s[UNROLL];
#pragma unroll
                        for (int u = 0; u < UNROLL; u++) {
                            s[u] = tt_to_float(succ[(i + u) + c*R]);
                        }
#pragma unroll
                        for (int u = 0; u < UNROLL; u++) {
                            v = fmaf(prod[i + u], s[u], v);
                        }
                    }
                    for (; i < R; i++) {
                        v = fmaf(prod[i], tt_to_float(succ[i + c*R]), v);
                    }
                } else {
                    for (int i = 0; i < R; i++) {
                        v = fmaf(prod[i], tt_to_float(succ[i + c*R]), v);
                    }
                }
                scores[tid] = lp[tid + p*K] + v;
            }
        }
        __syncthreads();

        if (tid == 0) {
            int   best       = -1;
            float best_score = 0.0f;

            for (int k = 0; k < K; k++) {
                const float s = scores[k];
                if (s == -INFINITY) {
                    continue;
                }
                if (best < 0 || s > best_score) {
                    best       = k;
                    best_score = s;
                }
            }

            if (best < 0) {
                dst[p]     = 0.0f;
                dst[P + p] = 0.0f;
            } else {
                float sum = 0.0f;
                for (int k = 0; k < K; k++) {
                    const float s = scores[k];
                    if (s == -INFINITY) {
                        continue;
                    }
                    sum += expf(s - best_score);
                }
                dst[p]     = (float) cand[best + p*K];
                dst[P + p] = 1.0f/sum;
                s_prev[0]  = cand[best + p*K];
            }
        }
        __syncthreads();
    }
}

bool ggml_cuda_tt_candidate_path_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_CANDIDATE_PATH)) {
        return false;
    }

    const ggml_tensor * lp     = op->src[0];
    const ggml_tensor * cand   = op->src[1];
    const ggml_tensor * h      = op->src[2];
    const ggml_tensor * pred   = op->src[3];
    const ggml_tensor * succ   = op->src[4];
    const ggml_tensor * anchor = op->src[5];

    if (op->type != GGML_TYPE_F32 || lp->type != GGML_TYPE_F32 || h->type != GGML_TYPE_F32) {
        return false;
    }
    if (cand->type != GGML_TYPE_I32 || anchor->type != GGML_TYPE_I32) {
        return false;
    }
    if (pred->type != succ->type || (pred->type != GGML_TYPE_BF16 && pred->type != GGML_TYPE_F32)) {
        return false;
    }

    if (!ggml_is_contiguous(lp) || !ggml_is_contiguous(cand) || !ggml_is_contiguous(h) ||
        !ggml_is_contiguous(pred) || !ggml_is_contiguous(succ) || !ggml_is_contiguous(anchor) ||
        !ggml_is_contiguous(op)) {
        return false;
    }

    const int64_t K = lp->ne[0];
    const int64_t P = lp->ne[1];
    const int64_t R = h->ne[0];

    if (cand->ne[0] != K || cand->ne[1] != P || h->ne[1] != P) {
        return false;
    }
    if (pred->ne[0] != R || succ->ne[0] != R || succ->ne[1] != pred->ne[1]) {
        return false;
    }
    if (anchor->ne[0] != 1) {
        return false;
    }
    if (op->ne[0] != P || op->ne[1] != 2) {
        return false;
    }

    // the block has R threads, the shared memory holds R + K + 1 elements
    if (R > CUDA_TT_CANDIDATE_PATH_MAX_BLOCK || K > CUDA_TT_CANDIDATE_PATH_MAX_BLOCK) {
        return false;
    }

    return true;
}

void ggml_cuda_tt_candidate_path(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * lp     = dst->src[0];
    const ggml_tensor * cand   = dst->src[1];
    const ggml_tensor * h      = dst->src[2];
    const ggml_tensor * pred   = dst->src[3];
    const ggml_tensor * succ   = dst->src[4];
    const ggml_tensor * anchor = dst->src[5];

    const int K    = lp->ne[0];
    const int P    = lp->ne[1];
    const int R    = h->ne[0];

    const int block_size = R >= K ? R : K;

    const size_t shmem = (R + K + 1)*sizeof(float);

    const int unroll = tt_candidate_path_unroll();
    const ggml_cuda_kernel_launch_params params = ggml_cuda_kernel_launch_params(1, block_size, shmem, ctx.stream());
    const auto launch = [&](auto type_tag, auto unroll_tag) {
        using U = std::remove_cv_t<std::remove_pointer_t<decltype(type_tag)>>;
        constexpr int UNROLL = decltype(unroll_tag)::value;
        ggml_cuda_kernel_launch(
            tt_candidate_path_kernel<U, UNROLL>,
            params,
            (const float *) lp->data,
            (const int32_t *) cand->data,
            (const float *) h->data,
            (const U *) pred->data,
            (const U *) succ->data,
            (const int32_t *) anchor->data,
            (float *) dst->data,
            K, P, R);
    };
    const auto dispatch = [&](auto type_tag) {
        if (unroll == 1)      launch(type_tag, std::integral_constant<int, 1>{});
        else if (unroll == 2) launch(type_tag, std::integral_constant<int, 2>{});
        else if (unroll == 4) launch(type_tag, std::integral_constant<int, 4>{});
        else if (unroll == 8) launch(type_tag, std::integral_constant<int, 8>{});
        else                  launch(type_tag, std::integral_constant<int, 16>{});
    };
    if (pred->type == GGML_TYPE_BF16) {
        dispatch((const nv_bfloat16 *) nullptr);
    } else {
        dispatch((const float *) nullptr);
    }
}
