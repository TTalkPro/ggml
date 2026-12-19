#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

void fill_tensor_bytes(std::vector<unsigned char> & data, unsigned char seed) {
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = (unsigned char) ((i * 31u + seed) & 0xffu);
    }
}

void expect_bytes(const struct ggml_tensor * tensor,
                  const std::vector<unsigned char> & expected,
                  const char * label) {
    std::vector<unsigned char> actual(expected.size());
    ggml_backend_tensor_get(tensor, actual.data(), 0, actual.size());
    if (std::memcmp(actual.data(), expected.data(), expected.size()) != 0) {
        size_t first = SIZE_MAX;
        for (size_t i = 0; i < expected.size(); ++i) {
            if (actual[i] != expected[i]) {
                first = i;
                break;
            }
        }
        fprintf(stderr, "%s: byte mismatch at %zu, got %02x want %02x\n",
                label, first, actual[first], expected[first]);
        GGML_ASSERT(false);
    }
}

void resident_readback_test() {
    const int64_t n = 256;
    struct ggml_init_params ctx_params = {
        /* .mem_size   = */ ggml_tensor_overhead()*8,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ctx_params);
    GGML_ASSERT(ctx != NULL);

    const ggml_type types[] = {
        GGML_TYPE_NVFP4,
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q8_0,
        GGML_TYPE_F16,
    };
    const char * labels[] = {
        "nvfp4",
        "q4_0",
        "q8_0",
        "f16",
    };

    struct ggml_tensor * tensors[4];
    std::vector<std::vector<unsigned char>> expected(4);
    for (int i = 0; i < 4; ++i) {
        tensors[i] = ggml_new_tensor_2d(ctx, types[i], n, 1);
        ggml_set_name(tensors[i], labels[i]);
        expected[i].resize(ggml_nbytes(tensors[i]));
        fill_tensor_bytes(expected[i], (unsigned char) (i + 1));
    }

    // vram_limit == cache_reserve, so every tensor gets a tier1 home but the runtime
    // cache pool still has enough capacity for the largest padded one-tensor slot.
    ggml_backend_buffer_type_t buft = ggml_backend_vk_weight_tier_buffer_type(0, 4096, 128*1024, 4096);
    GGML_ASSERT(buft != NULL);
    GGML_ASSERT(strcmp(ggml_backend_buft_name(buft), "WEIGHT_TIER") == 0);

    ggml_backend_buffer_t admission = ggml_backend_buft_alloc_buffer_n(buft, tensors, 4);
    GGML_ASSERT(admission != NULL);
    for (int i = 0; i < 4; ++i) {
        struct ggml_weight_tier_info info {};
        GGML_ASSERT(ggml_backend_weight_tier_get_info(buft, tensors[i], &info));
        GGML_ASSERT(info.tier == GGML_WEIGHT_TIER_1_HOST);
        // Load into the tier1 home first. Eviction never writes back: the home copy is
        // authoritative, and the cache slot is only refilled from it.
        ggml_backend_tensor_set(tensors[i], expected[i].data(), 0, expected[i].size());
        GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, tensors[i]) == GGML_STATUS_SUCCESS);
        GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, tensors[i]));
        expect_bytes(tensors[i], expected[i], labels[i]);
        GGML_ASSERT(ggml_backend_weight_tier_evict(buft, tensors[i]));
        GGML_ASSERT(!ggml_backend_weight_tier_is_resident(buft, tensors[i]));
        GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, tensors[i]) == GGML_STATUS_SUCCESS);
        expect_bytes(tensors[i], expected[i], labels[i]);
    }

    ggml_backend_buffer_free(admission);
    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(ggml_backend_weight_tier_evict(buft, tensors[i]));
    }
    ggml_backend_weight_tier_buffer_type_free(buft);
    ggml_free(ctx);
}

void disabled_by_default_test() {
    unsetenv("GGML_VK_WEIGHT_TIER");
    GGML_ASSERT(ggml_backend_vk_weight_tier_buffer_type(0, 4096, 4096, 0) == NULL);
    setenv("GGML_VK_WEIGHT_TIER", "0", 1);
    GGML_ASSERT(ggml_backend_vk_weight_tier_buffer_type(0, 4096, 4096, 0) == NULL);
}

}

int main() {
    if (ggml_backend_vk_get_device_count() == 0) {
        fprintf(stderr, "test-vulkan-weight-tier: no Vulkan devices\n");
        return 77;
    }
    disabled_by_default_test();
    setenv("GGML_VK_WEIGHT_TIER", "1", 1);
    resident_readback_test();
    printf("test-vulkan-weight-tier: PASS\n");
    return 0;
}
