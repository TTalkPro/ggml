#include "common-context.cuh"
#include "mm.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"

// Keelson S-64 K10b (private-ops.md §3.1): the expert-grouped MMVQ path for
// MUL_MAT_ID with 2 <= T <= 8 tokens. It takes the MMVQ branch of
// ggml_cuda_mul_mat_id and the fused gate/up entries in fusion.cu when the
// weights are NVFP4 / Q4_K / Q8_0; everything else falls back to the
// regular paths unchanged.

// the dispatch condition: F32 activations, few tokens, the three supported
// weight types and at most 64 slots (k*T)
bool ggml_cuda_tt_mmid_grouped_ok(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, int cc);

// Keelson S-72 K9: per-graph runtime switch for the dispatch above. `enabled`
// < 0 restores the GGML_CUDA_MMID_GROUPED env default; 1 forces the grouped
// kernel on, 0 forces it off (the host uses 0 to send the MoE experts of a
// batched verify window to the true window-row batch path).
void ggml_cuda_set_mmid_grouped(int enabled);
int  ggml_cuda_get_mmid_grouped(void);

// the launch entry for the dispatch in ggml_cuda_mul_mat_vec_q; the strides and the
// channel counts are the MUL_MAT_ID ones of the mmvq MoE kernel (mmvq.cu):
// ncols_dst = the tokens, ids_k = the slots per token, ids_stride = the ids row
// stride in elements (>= ids_k)
void ggml_cuda_tt_mmid_grouped_launch(
        ggml_cuda_pool & pool, cudaStream_t stream,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        int ncols_x, int nchannels_y, int nrows_x,
        int stride_row_x, int stride_col_y,
        int stride_channel_x, int stride_channel_y, int stride_channel_dst,
        int ncols_dst, int ids_k, int ids_stride, int n_expert, ggml_type type, int warp_size);
