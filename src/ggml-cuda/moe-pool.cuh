#pragma once

// CUDA implementations for the MoE expert-pool doorbell (Keelson S-68).

#include "common-context.cuh"
#include "ggml-moe-pool.h"

bool ggml_cuda_tt_moe_route_publish_supported(const ggml_tensor * op);
void ggml_cuda_tt_moe_route_publish(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_moe_wait_combine_supported(const ggml_tensor * op);
void ggml_cuda_tt_moe_wait_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_tt_moe_route_count_supported(const ggml_tensor * op);
void ggml_cuda_tt_moe_route_count(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
