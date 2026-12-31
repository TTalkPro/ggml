#pragma once

// CPU reference implementations of this fork's private ops.
//
// The CPU implementation defines the semantics of the op, the CUDA implementation must
// match it (see tests/test-backend-ops-tt.inc).

#include "ggml-cpu-impl.h"
#include "ggml-tt.h"
#include "moe-pool.h"

#ifdef __cplusplus
extern "C" {
#endif

void ggml_compute_forward_tt_dyn_conv2     (const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_candidate_path(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_qwen4_hc_read(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_q8_head_screen(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_sol_attn(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_adaln(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_h3v_qkv_prep(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_gdn_step(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_moe_ffn(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_moe_route_publish(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_moe_wait_combine(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_tt_moe_route_count(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
