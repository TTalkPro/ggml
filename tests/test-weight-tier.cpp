#include "ggml.h"
#include "ggml-backend.h"

#include <cstring>
#include <vector>

namespace {

struct assigned_record {
    const struct ggml_tensor * tensor;
    enum ggml_weight_tier tier;
    size_t tier_offset;
    size_t disk_offset;
};

void on_tensor_assigned(const struct ggml_tensor * tensor,
                        const struct ggml_weight_tier_info * info, void * user_data) {
    auto * records = (std::vector<assigned_record> *)user_data;
    records->push_back({ tensor, info->tier, info->tier_offset, info->disk_offset });
}

void expect_info(const struct ggml_tensor * tensor,
                 ggml_backend_buffer_type_t buft,
                 enum ggml_weight_tier tier,
                 size_t tier_offset,
                 size_t disk_offset,
                 size_t size) {
    struct ggml_weight_tier_info info;
    std::memset(&info, 0, sizeof(info));

    GGML_ASSERT(ggml_backend_weight_tier_get_info(buft, tensor, &info));
    GGML_ASSERT(info.tier == tier);
    GGML_ASSERT(info.tier_offset == tier_offset);
    GGML_ASSERT(info.disk_offset == disk_offset);
    GGML_ASSERT(info.size == size);
    GGML_ASSERT(info.type == tensor->type);
    GGML_ASSERT(info.ne[0] == tensor->ne[0]);
    GGML_ASSERT(info.ne[1] == tensor->ne[1]);
}

} // namespace

int main() {
    struct ggml_init_params ctx_params = {
        /* .mem_size   = */ 256*1024,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };

    struct ggml_context * ctx = ggml_init(ctx_params);
    GGML_ASSERT(ctx != NULL);

    struct ggml_tensor * tensors[4] = {
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1), // 256 bytes
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1), // 512 bytes
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1), // 2048 bytes
        ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1), // 16384 bytes
    };
    ggml_set_name(tensors[0], "tier0.a");
    ggml_set_name(tensors[1], "tier0.b");
    ggml_set_name(tensors[2], "tier1.a");
    ggml_set_name(tensors[3], "tier2.a");

    const size_t disk_offsets[4] = { 0x1000, 0x1200, 0x1500, 0x1d00 };

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    std::vector<assigned_record> assigned;
    struct ggml_weight_tier_params params = {
        /* .vram_buft            = */ cpu_buft,
        /* .host_buft            = */ cpu_buft,
        /* .vram_limit           = */ 768,
        /* .host_limit           = */ 2048,
        /* .on_tensor_assigned   = */ on_tensor_assigned,
        /* .user_data            = */ &assigned,
    };
    ggml_backend_buffer_type_t buft = ggml_backend_weight_tier_buffer_type(&params);
    GGML_ASSERT(buft != NULL);
    GGML_ASSERT(strcmp(ggml_backend_buft_name(buft), "WEIGHT_TIER") == 0);

    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(ggml_backend_weight_tier_set_disk_offset(buft, tensors[i], disk_offsets[i]));
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, 4);
    GGML_ASSERT(buffer != NULL);

    // The first two tensors consume the bounded tier0 pool. The third misses tier0 and is
    // admitted to tier1. The fourth misses both pools and falls through to tier2.
    expect_info(tensors[0], buft, GGML_WEIGHT_TIER_0_VRAM, 0, disk_offsets[0], 256);
    expect_info(tensors[1], buft, GGML_WEIGHT_TIER_0_VRAM, 256, disk_offsets[1], 512);
    expect_info(tensors[2], buft, GGML_WEIGHT_TIER_1_HOST, 0, disk_offsets[2], 2048);
    expect_info(tensors[3], buft, GGML_WEIGHT_TIER_2_DISK, SIZE_MAX, disk_offsets[3], 16384);

    GGML_ASSERT(tensors[0]->data != NULL);
    GGML_ASSERT(tensors[1]->data != NULL);
    GGML_ASSERT(tensors[2]->data != NULL);
    GGML_ASSERT(tensors[3]->data == NULL); // B3 owns the disk mapping.

    GGML_ASSERT(assigned.size() == 4);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(assigned[i].tensor == tensors[i]);
        GGML_ASSERT(assigned[i].disk_offset == disk_offsets[i]);
    }

    // A single late registration also falls through both exhausted pools.
    struct ggml_tensor * late = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 1);
    GGML_ASSERT(ggml_backend_weight_tier_register_tensor(buft, late, 0x4000) == GGML_STATUS_SUCCESS);
    expect_info(late, buft, GGML_WEIGHT_TIER_2_DISK, SIZE_MAX, 0x4000, 128);

    struct ggml_weight_tier_info missing;
    GGML_ASSERT(!ggml_backend_weight_tier_get_info(buft, NULL, &missing));

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);

    printf("test-weight-tier: OK\n");
    return 0;
}
