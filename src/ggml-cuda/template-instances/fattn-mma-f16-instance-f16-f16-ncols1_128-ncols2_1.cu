// [KEELSON S-87 M6] 128 query rows per CTA, see fattn.cu ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1.

#include "../fattn-mma-f16.cuh"

DECL_FATTN_MMA_F16_CASE(128, 128, 128, 1, GGML_TYPE_F16, GGML_TYPE_F16);
