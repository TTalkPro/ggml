#include "moe-weighted-reduction.cuh"

// tt (private-ops.md §3.4 K2): launched with PDL, so the kernel waits for the producer grid before
// reading it and the pointers are plain (__restrict__ and PDL are mutually exclusive, see GGML_CUDA_RESTRICT).
static __global__ void moe_weighted_reduction_f32(const float * experts,
                                                  const float * expert_scale,
                                                  const float * weights,
                                                  float *       dst,
                                                  const int64_t n_embd,
                                                  const int     n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y * blockDim.x + threadIdx.x;
    if (col >= n_embd) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float * GGML_CUDA_RESTRICT experts_r      = experts;
    const float * GGML_CUDA_RESTRICT expert_scale_r = expert_scale;
    const float * GGML_CUDA_RESTRICT weights_r      = weights;
    float       * GGML_CUDA_RESTRICT dst_r          = dst;

    const uint64_t first_row   = (uint64_t) token * n_expert_used;
    const float    first_scale = expert_scale_r != nullptr ? expert_scale_r[first_row] : 1.0f;
    float          sum         = (experts_r[first_row * n_embd + col] * first_scale) * weights_r[first_row];

    for (int expert = 1; expert < n_expert_used; ++expert) {
        const uint64_t row   = first_row + expert;
        const float   scale = expert_scale_r != nullptr ? expert_scale_r[row] : 1.0f;
        sum += (experts_r[row * n_embd + col] * scale) * weights_r[row];
    }

    ggml_cuda_pdl_lc();
    dst_r[token * n_embd + col] = sum;
}

static void launch_moe_weighted_reduction(const float * experts,
                                          const float * expert_scale,
                                          const float * weights,
                                          float *       dst,
                                          int64_t       n_embd,
                                          int64_t       n_tokens,
                                          int           n_expert_used,
                                          cudaStream_t  stream) {
    constexpr int threads = 256;
    const dim3 blocks(n_tokens, (n_embd + threads - 1) / threads, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(blocks, threads, 0, stream);
    ggml_cuda_kernel_launch(moe_weighted_reduction_f32, launch_params, experts, expert_scale, weights, dst, n_embd, n_expert_used);
}

void ggml_cuda_op_moe_weighted_reduction(ggml_backend_cuda_context & ctx,
                                         const ggml_tensor *         experts,
                                         const ggml_tensor *         expert_scale,
                                         const ggml_tensor *         weights,
                                         ggml_tensor *               dst) {
    GGML_ASSERT(experts->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(expert_scale == nullptr || expert_scale->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(experts));
    GGML_ASSERT(ggml_is_contiguous(weights));
    GGML_ASSERT(expert_scale == nullptr || ggml_is_contiguous(expert_scale));
    GGML_ASSERT(ggml_is_contiguous(dst));

    const int64_t n_embd        = experts->ne[0];
    const int64_t n_expert_used = experts->ne[1];
    const int64_t n_tokens      = experts->ne[2] * experts->ne[3];
    cudaStream_t  stream        = ctx.stream();

    launch_moe_weighted_reduction((const float *) experts->data,
                                  expert_scale ? (const float *) expert_scale->data : nullptr,
                                  (const float *) weights->data,
                                  (float *) dst->data, n_embd, n_tokens, (int) n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}
