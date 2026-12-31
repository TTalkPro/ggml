#pragma once

// This fork's private ops (CUDA).
//
// The implementations are in the tt-*.cu files, the declarations are here so that they
// can be referenced from the internal op table (src/ggml-cuda/internal-ops.cu).

#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "common-fastdiv.cuh"
#include "common-math.cuh"
#include "common-float.cuh"

#include "ggml-tt.h"

// true if the op is disabled by the GGML_TT_DISABLE environment variable
//
//   GGML_TT_DISABLE=<op id>,...|all
//
// the CUDA backend then reports the op as unsupported and the scheduler falls back to
// the CPU reference implementation.
bool ggml_cuda_tt_op_disabled(const char * id);

bool ggml_cuda_tt_dyn_conv2_supported(const ggml_tensor * op);
void ggml_cuda_tt_dyn_conv2(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_candidate_path_supported(const ggml_tensor * op);
void ggml_cuda_tt_candidate_path(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_qwen4_hc_read_supported(const ggml_tensor * op);
void ggml_cuda_tt_qwen4_hc_read(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_q8_head_screen_supported(const ggml_tensor * op);
void ggml_cuda_tt_q8_head_screen(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_sol_attn_supported(const ggml_tensor * op);
void ggml_cuda_tt_sol_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_adaln_supported(const ggml_tensor * op);
void ggml_cuda_tt_adaln(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_h3v_qkv_prep_supported(const ggml_tensor * op);
void ggml_cuda_tt_h3v_qkv_prep(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_gdn_step_supported(const ggml_tensor * op);
void ggml_cuda_tt_gdn_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_moe_ffn_supported(const ggml_tensor * op);
void ggml_cuda_tt_moe_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
