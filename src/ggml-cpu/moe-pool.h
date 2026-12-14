#pragma once

// CPU reference implementations for the MoE expert-pool doorbell (Keelson S-68).

#include "ggml-cpu-impl.h"
#include "ggml-moe-pool.h"

#ifdef __cplusplus
extern "C" {
#endif

void ggml_compute_forward_tt_moe_route_publish(const struct ggml_compute_params * params,
                                               struct ggml_tensor * dst);
void ggml_compute_forward_tt_moe_wait_combine(const struct ggml_compute_params * params,
                                              struct ggml_tensor * dst);
void ggml_compute_forward_tt_moe_route_count(const struct ggml_compute_params * params,
                                             struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
