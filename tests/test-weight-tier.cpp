#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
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

void expect_stats(ggml_backend_buffer_type_t buft,
                  size_t vram_permanent,
                  size_t cache_used,
                  size_t cache_capacity,
                  size_t host_used,
                  size_t disk_used,
                  uint64_t cache_hits,
                  uint64_t cache_misses,
                  uint64_t evictions,
                  uint64_t disk_reads) {
    struct ggml_weight_tier_stats stats;
    GGML_ASSERT(ggml_backend_weight_tier_get_stats(buft, &stats));
    if (stats.vram_permanent != vram_permanent || stats.cache_used != cache_used ||
        stats.cache_capacity != cache_capacity || stats.host_used != host_used ||
        stats.disk_used != disk_used || stats.cache_hits != cache_hits ||
        stats.cache_misses != cache_misses || stats.evictions != evictions ||
        stats.disk_reads != disk_reads) {
        fprintf(stderr,
            "stats mismatch: vram_permanent %zu (want %zu), cache_used %zu (want %zu), "
            "cache_capacity %zu (want %zu), host_used %zu (want %zu), disk_used %zu (want %zu), "
            "hits %llu (want %llu), misses %llu (want %llu), evictions %llu (want %llu), "
            "disk_reads %llu (want %llu)\n",
            stats.vram_permanent, vram_permanent, stats.cache_used, cache_used,
            stats.cache_capacity, cache_capacity, stats.host_used, host_used,
            stats.disk_used, disk_used, (unsigned long long)stats.cache_hits,
            (unsigned long long)cache_hits, (unsigned long long)stats.cache_misses,
            (unsigned long long)cache_misses, (unsigned long long)stats.evictions,
            (unsigned long long)evictions, (unsigned long long)stats.disk_reads,
            (unsigned long long)disk_reads);
        GGML_ASSERT(false);
    }
    GGML_ASSERT(stats.vram_used == stats.vram_permanent + stats.cache_used);
}

void expect_bytes(const struct ggml_tensor * tensor, unsigned char value) {
    const unsigned char * bytes = (const unsigned char *)tensor->data;
    GGML_ASSERT(bytes != NULL);
    for (size_t i = 0; i < ggml_nbytes(tensor); ++i) {
        if (bytes[i] != value) {
            fprintf(stderr, "tensor %s byte %zu is %02x, want %02x\n",
                tensor->name, i, bytes[i], value);
            GGML_ASSERT(false);
        }
    }
}

bool write_disk_fixture(const char * path) {
    FILE * file = fopen(path, "wb");
    if (file == NULL) {
        return false;
    }
    std::vector<unsigned char> data(8192, 0x00);
    std::memset(data.data() + 4096, 0xBB, 1024);
    std::memset(data.data() + 5120, 0xCC, 1024);
    std::memset(data.data() + 6144, 0xDD, 2048);
    const bool ok = fwrite(data.data(), 1, data.size(), file) == data.size();
    return fclose(file) == 0 && ok;
}

// B5: host-written spill file. The host writes the raw bytes of a tensor into a file of its
// own and reports (path, offset, size); the pool refills the tensor from that file.
bool write_spill_fixture(const char * path, const std::vector<unsigned char> & data) {
    FILE * file = fopen(path, "wb");
    if (file == NULL) {
        return false;
    }
    const bool ok = fwrite(data.data(), 1, data.size(), file) == data.size();
    return fclose(file) == 0 && ok;
}

void admission_test() {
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
        /* .cache_reserve        = */ 0,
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
    ggml_backend_weight_tier_buffer_type_free(buft);
    ggml_free(ctx);
}

void runtime_cache_test() {
    const char * disk_path = "test-weight-tier-disk.bin";
    GGML_ASSERT(write_disk_fixture(disk_path));

    struct ggml_init_params ctx_params = {
        /* .mem_size   = */ 256*1024,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ctx_params);
    GGML_ASSERT(ctx != NULL);

    // vram_limit 4352 with a 2304-byte cache reserve leaves a 2048-byte tier0 budget, so
    // t0 and t2 are permanent tier0 residents, t1 gets a tier1 home, and t3/t4 fall to
    // tier2. The leftover 3072-byte cache pool fits t1 + t3 but not a third entry, which
    // exercises both first-fit gap reuse and LRU eviction.
    struct ggml_tensor * t0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);   // 256 B
    struct ggml_tensor * t1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1);  // 2048 B
    struct ggml_tensor * t2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);  // 1024 B
    struct ggml_tensor * t3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);  // 1024 B
    struct ggml_tensor * t4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 512, 1);  // 2048 B
    ggml_set_name(t0, "run.tier0.a");
    ggml_set_name(t1, "run.tier1");
    ggml_set_name(t2, "run.tier0.b");
    ggml_set_name(t3, "run.tier2.a");
    ggml_set_name(t4, "run.tier2.b");

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    struct ggml_weight_tier_params params = {
        /* .vram_buft            = */ cpu_buft,
        /* .host_buft            = */ cpu_buft,
        /* .vram_limit           = */ 4352,
        /* .host_limit           = */ 2048,
        /* .cache_reserve        = */ 2304,
        /* .on_tensor_assigned   = */ NULL,
        /* .user_data            = */ NULL,
    };
    ggml_backend_buffer_type_t buft = ggml_backend_weight_tier_buffer_type(&params);
    GGML_ASSERT(buft != NULL);

    GGML_ASSERT(ggml_backend_weight_tier_set_disk_offset(buft, t3, 4096));
    GGML_ASSERT(ggml_backend_weight_tier_set_disk_offset(buft, t4, 6144));

    struct ggml_tensor * tensors[5] = { t0, t1, t2, t3, t4 };
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, 5);
    GGML_ASSERT(buffer != NULL);

    expect_info(t0, buft, GGML_WEIGHT_TIER_0_VRAM, 0, SIZE_MAX, 256);
    expect_info(t1, buft, GGML_WEIGHT_TIER_1_HOST, 0, SIZE_MAX, 2048);
    expect_info(t2, buft, GGML_WEIGHT_TIER_0_VRAM, 256, SIZE_MAX, 1024);
    expect_info(t3, buft, GGML_WEIGHT_TIER_2_DISK, SIZE_MAX, 4096, 1024);
    expect_info(t4, buft, GGML_WEIGHT_TIER_2_DISK, SIZE_MAX, 6144, 2048);

    void * t1_home = t1->data;
    ggml_backend_buffer_t t1_home_buffer = t1->buffer;

    // Fill the tier1 home copy so every pool copy can be validated against it.
    std::vector<unsigned char> aa(2048, 0xAA);
    ggml_backend_tensor_set(t1, aa.data(), 0, aa.size());

    GGML_ASSERT(ggml_backend_weight_tier_set_disk_path(buft, disk_path));

    expect_stats(buft, 1280, 0, 0, 2048, 3072, 0, 0, 0, 0);

    // Tier0 tensors are permanent: ensure_resident is a no-op and evict fails.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t0) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t2) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(!ggml_backend_weight_tier_evict(buft, t0));
    GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, t0));
    GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, t2));

    // Tier1 miss: copies the home bytes into the bounded cache pool.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t1) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(t1->data != t1_home);
    GGML_ASSERT(t1->buffer != t1_home_buffer);
    expect_bytes(t1, 0xAA);
    GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, t1));
    expect_stats(buft, 1280, 2048, 3072, 2048, 3072, 0, 1, 0, 0);

    // Explicit eviction restores the tier1 home pointers; the data never moved.
    GGML_ASSERT(ggml_backend_weight_tier_evict(buft, t1));
    GGML_ASSERT(t1->data == t1_home);
    GGML_ASSERT(t1->buffer == t1_home_buffer);
    expect_bytes(t1, 0xAA);
    expect_stats(buft, 1280, 0, 3072, 2048, 3072, 0, 1, 1, 0);

    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t1) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t1) == GGML_STATUS_SUCCESS);
    expect_stats(buft, 1280, 2048, 3072, 2048, 3072, 1, 2, 1, 0);

    // Tier2 miss: copies bytes from map + disk_offset (page faults stream from disk).
    // The tail gap behind t1 fits t3 exactly, so no eviction is needed yet.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t3) == GGML_STATUS_SUCCESS);
    expect_bytes(t3, 0xBB);
    expect_stats(buft, 1280, 3072, 3072, 2048, 3072, 1, 3, 1, 1);

    // Refill t3 after an explicit evict: the freed tail gap is reused (first fit).
    GGML_ASSERT(ggml_backend_weight_tier_evict(buft, t3));
    // An evicted tier2 tensor keeps its mmap-backed CPU home view, so a graph whose
    // working set exceeds the cache can still treat it as a host weight.
    GGML_ASSERT(t3->data != NULL);
    GGML_ASSERT(t3->buffer != NULL);
    GGML_ASSERT(ggml_backend_buffer_is_host(t3->buffer));
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t3) == GGML_STATUS_SUCCESS);
    expect_bytes(t3, 0xBB);
    expect_stats(buft, 1280, 3072, 3072, 2048, 3072, 1, 4, 2, 2);

    // The pool is full (t1 2048 + t3 1024). t4 evicts the LRU entry (t1) and takes the
    // gap at offset 0 in front of t3.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t4) == GGML_STATUS_SUCCESS);
    expect_bytes(t4, 0xDD);
    GGML_ASSERT(!ggml_backend_weight_tier_is_resident(buft, t1));
    GGML_ASSERT(t1->data == t1_home);
    GGML_ASSERT(t1->buffer == t1_home_buffer);
    expect_bytes(t1, 0xAA);
    GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, t3));
    expect_stats(buft, 1280, 3072, 3072, 2048, 3072, 1, 5, 3, 3);

    // t1 (2048 B) cannot fit behind t4 + t3; both are evicted LRU-first before t1 lands.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t1) == GGML_STATUS_SUCCESS);
    expect_bytes(t1, 0xAA);
    GGML_ASSERT(!ggml_backend_weight_tier_is_resident(buft, t3));
    GGML_ASSERT(t3->data != NULL);
    GGML_ASSERT(ggml_backend_buffer_is_host(t3->buffer));
    GGML_ASSERT(!ggml_backend_weight_tier_is_resident(buft, t4));
    GGML_ASSERT(t4->data != NULL);
    GGML_ASSERT(ggml_backend_buffer_is_host(t4->buffer));
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t1) == GGML_STATUS_SUCCESS);
    expect_stats(buft, 1280, 2048, 3072, 2048, 3072, 2, 6, 5, 3);

    // Home metadata is untouched by residency churn.
    expect_info(t3, buft, GGML_WEIGHT_TIER_2_DISK, SIZE_MAX, 4096, 1024);

    // B4 async entry points on a CPU-backed pool: no copy stream is available, so they fall
    // back to the synchronous copy and nothing is ever in flight.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident_group_async(buft, &t3, 1) == GGML_STATUS_SUCCESS);
    expect_bytes(t3, 0xBB);
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident_async(buft, t4) == GGML_STATUS_SUCCESS);
    expect_bytes(t4, 0xDD);
    struct ggml_weight_tier_stats stats;
    GGML_ASSERT(ggml_backend_weight_tier_get_stats(buft, &stats));
    GGML_ASSERT(stats.async_copies == 0);
    GGML_ASSERT(stats.inflight == 0);
    GGML_ASSERT(ggml_backend_weight_tier_get_event(buft) == NULL);
    ggml_backend_weight_tier_notify_graph_done(buft, NULL);
    ggml_backend_weight_tier_wait(buft);
    ggml_backend_weight_tier_wait_tensor(buft, t3);

    GGML_ASSERT(!ggml_backend_weight_tier_get_stats(buft, NULL));

    ggml_backend_buffer_free(buffer);
    ggml_backend_weight_tier_buffer_type_free(buft);
    ggml_free(ctx);
    remove(disk_path);
}

// B4 async residency on a real copy-stream backend (CUDA). The tier1 home copy lives in a
// host buffer, the cache pool on the GPU; ensure_resident_async returns with the upload in
// flight, the done event orders the consumer, and the landed bytes match the home copy.
void async_cuda_test() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == NULL) {
        printf("test-weight-tier: no GPU device, async_cuda_test skipped\n");
        return;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
    GGML_ASSERT(backend != NULL);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == NULL) {
        host_buft = ggml_backend_cpu_buffer_type();
    }

    struct ggml_init_params ctx_params = {
        /* .mem_size   = */ 256*1024,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ctx_params);
    GGML_ASSERT(ctx != NULL);

    // tier0 budget 0 (vram_limit == cache_reserve): both tensors get a tier1 home and a
    // 8 KiB cache pool that fits exactly both.
    struct ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1); // 4096 B
    struct ggml_tensor * b = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1); // 4096 B
    struct ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1); // 4096 B
    ggml_set_name(a, "async.t1.a");
    ggml_set_name(b, "async.t1.b");
    ggml_set_name(c, "async.t1.c");

    struct ggml_weight_tier_params params = {
        /* .vram_buft            = */ gpu_buft,
        /* .host_buft            = */ host_buft,
        /* .vram_limit           = */ 8192,
        /* .host_limit           = */ 16384,
        /* .cache_reserve        = */ 8192,
        /* .on_tensor_assigned   = */ NULL,
        /* .user_data            = */ NULL,
        /* .async_backend        = */ backend,
    };
    ggml_backend_buffer_type_t buft = ggml_backend_weight_tier_buffer_type(&params);
    GGML_ASSERT(buft != NULL);
    struct ggml_tensor * tensors[3] = { a, b, c };
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, 3);
    GGML_ASSERT(buffer != NULL);

    struct ggml_weight_tier_info info;
    GGML_ASSERT(ggml_backend_weight_tier_get_info(buft, a, &info) && info.tier == GGML_WEIGHT_TIER_1_HOST);
    std::vector<unsigned char> pattern(4096);
    for (size_t i = 0; i < pattern.size(); i++) {
        pattern[i] = (unsigned char) (i * 7 + 3);
    }
    for (int i = 0; i < 3; i++) {
        ggml_backend_tensor_set(tensors[i], pattern.data(), 0, pattern.size());
    }

    // The caller enqueued nothing before the first group: notify is a no-op on a fresh event.
    ggml_backend_weight_tier_notify_graph_done(buft, backend);
    struct ggml_tensor * group[2] = { a, b };
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident_group_async(buft, group, 2) == GGML_STATUS_SUCCESS);
    struct ggml_weight_tier_stats stats;
    GGML_ASSERT(ggml_backend_weight_tier_get_stats(buft, &stats));
    if (stats.async_copies == 0) {
        // The GPU backend has no copy-stream path (cpy_host_weight_async): the call fell back
        // to the synchronous copy, which is the documented behavior.
        printf("test-weight-tier: GPU backend without cpy_host_weight_async, async path fell back (inflight %llu)\n",
               (unsigned long long) stats.inflight);
        GGML_ASSERT(stats.inflight == 0);
        std::vector<unsigned char> got(4096);
        ggml_backend_tensor_get(a, got.data(), 0, got.size());
        GGML_ASSERT(got == pattern);
        ggml_backend_tensor_get(b, got.data(), 0, got.size());
        GGML_ASSERT(got == pattern);
        ggml_backend_buffer_free(buffer);
        ggml_backend_weight_tier_buffer_type_free(buft);
        ggml_backend_free(backend);
        ggml_free(ctx);
        return;
    }
    GGML_ASSERT(stats.async_copies == 2);
    GGML_ASSERT(stats.inflight == 2);
    ggml_backend_event_t done = ggml_backend_weight_tier_get_event(buft);
    GGML_ASSERT(done != NULL);

    // The consumer orders its stream after the upload instead of blocking the host.
    ggml_backend_event_wait(backend, done);
    ggml_backend_synchronize(backend);
    std::vector<unsigned char> got(4096);
    ggml_backend_tensor_get(a, got.data(), 0, got.size());
    GGML_ASSERT(got == pattern);

    // wait_tensor is a no-op for a tensor that is not in flight.
    ggml_backend_weight_tier_wait_tensor(buft, c);
    GGML_ASSERT(ggml_backend_weight_tier_get_stats(buft, &stats) && stats.inflight == 2);
    ggml_backend_weight_tier_wait(buft);
    GGML_ASSERT(ggml_backend_weight_tier_get_stats(buft, &stats) && stats.inflight == 0);
    GGML_ASSERT(ggml_backend_weight_tier_get_event(buft) == NULL);

    // c does not fit behind a + b: the LRU entry (a) is evicted and its slot reused.
    ggml_backend_weight_tier_notify_graph_done(buft, backend);
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident_async(buft, c) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(ggml_backend_weight_tier_get_stats(buft, &stats));
    GGML_ASSERT(stats.async_copies == 3 && stats.evictions == 1);
    ggml_backend_weight_tier_wait(buft);
    ggml_backend_tensor_get(c, got.data(), 0, got.size());
    GGML_ASSERT(got == pattern);
    GGML_ASSERT(!ggml_backend_weight_tier_is_resident(buft, a));
    GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, b));
    GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, c));

    ggml_backend_buffer_free(buffer);
    ggml_backend_weight_tier_buffer_type_free(buft);
    ggml_backend_free(backend);
    ggml_free(ctx);
}

} // namespace

namespace {

// B5: tier2 tensors whose authoritative copy lives in a host-written spill file.
// CPU fallback: the pool copies the mapped bytes into the cache pool, evict/refill cycles
// are byte-for-byte identical, and a blob size that does not match the tensor is rejected.
void spill_blob_cpu_test() {
    const char * spill_path = "test-weight-tier-spill.bin";
    std::vector<unsigned char> spill(8192);
    for (size_t i = 0; i < spill.size(); i++) {
        spill[i] = (unsigned char) (i * 31 + 7);
    }
    GGML_ASSERT(write_spill_fixture(spill_path, spill));

    struct ggml_init_params ctx_params = {
        /* .mem_size   = */ 256*1024,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ctx_params);
    GGML_ASSERT(ctx != NULL);

    // vram_limit 4096 with a 3584-byte cache reserve leaves a 512-byte tier0 budget: t0
    // (256 B) is a permanent tier0 resident, t1 (1024 B) gets a tier1 home and t2/t3
    // (3072 B / 512 B) fall through to tier2. The leftover 3840-byte cache pool fits the
    // biggest tier2 tensor.
    struct ggml_tensor * t0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);    // 256 B
    struct ggml_tensor * t1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);   // 1024 B
    struct ggml_tensor * t2 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 768, 1);   // 3072 B
    struct ggml_tensor * t3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1);   // 512 B
    ggml_set_name(t0, "spill.tier0");
    ggml_set_name(t1, "spill.tier1");
    ggml_set_name(t2, "spill.tier2.a");
    ggml_set_name(t3, "spill.tier2.b");

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    struct ggml_weight_tier_params params = {
        /* .vram_buft            = */ cpu_buft,
        /* .host_buft            = */ cpu_buft,
        /* .vram_limit           = */ 4096,
        /* .host_limit           = */ 1024,
        /* .cache_reserve        = */ 3584,
        /* .on_tensor_assigned   = */ NULL,
        /* .user_data            = */ NULL,
    };
    ggml_backend_buffer_type_t buft = ggml_backend_weight_tier_buffer_type(&params);
    GGML_ASSERT(buft != NULL);

    // A blob reported before registration is applied when the tensor is admitted.
    GGML_ASSERT(ggml_backend_weight_tier_set_disk_blob(buft, t3, spill_path, 1024, 512));

    struct ggml_tensor * tensors[4] = { t0, t1, t2, t3 };
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, 4);
    GGML_ASSERT(buffer != NULL);

    struct ggml_weight_tier_info info;
    GGML_ASSERT(ggml_backend_weight_tier_get_info(buft, t2, &info));
    GGML_ASSERT(info.tier == GGML_WEIGHT_TIER_2_DISK);
    GGML_ASSERT(info.size == 3072);

    // A blob reported after registration moves the tier2 tensor to that file/offset.
    GGML_ASSERT(ggml_backend_weight_tier_set_disk_blob(buft, t2, spill_path, 4096, 3072));
    GGML_ASSERT(ggml_backend_weight_tier_get_info(buft, t2, &info));
    GGML_ASSERT(info.disk_offset == 4096);
    GGML_ASSERT(info.size == 3072);

    // The blob size must match the tensor size, and only tier2 tensors can have one.
    GGML_ASSERT(!ggml_backend_weight_tier_set_disk_blob(buft, t2, spill_path, 4096, 123));
    GGML_ASSERT(!ggml_backend_weight_tier_set_disk_blob(buft, t0, spill_path, 0, 256));
    GGML_ASSERT(!ggml_backend_weight_tier_set_disk_blob(buft, t2, "", 0, 3072));

    // Fill in from the spill file: the bytes must be the file's bytes, bit for bit.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t2) == GGML_STATUS_SUCCESS);
    const unsigned char * t2_bytes = (const unsigned char *)t2->data;
    GGML_ASSERT(t2_bytes != NULL);
    GGML_ASSERT(std::memcmp(t2_bytes, spill.data() + 4096, 3072) == 0);

    // Evict and refill: the bytes come back unchanged.
    GGML_ASSERT(ggml_backend_weight_tier_evict(buft, t2));
    // The mmap view is a different address from the fixture vector, but its contents are
    // the same authoritative spill bytes.
    GGML_ASSERT(t2->data != NULL);
    GGML_ASSERT(t2->buffer != NULL);
    GGML_ASSERT(ggml_backend_buffer_is_host(t2->buffer));
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t2) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(std::memcmp(t2_bytes, spill.data() + 4096, 3072) == 0);

    // The blob reported before registration works the same way.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t3) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(std::memcmp(t3->data, spill.data() + 1024, 512) == 0);

    // The async entry points fall back to the synchronous copy-in for tier2.
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident_async(buft, t2) == GGML_STATUS_SUCCESS);
    GGML_ASSERT(std::memcmp(t2_bytes, spill.data() + 4096, 3072) == 0);

    struct ggml_weight_tier_stats stats;
    GGML_ASSERT(ggml_backend_weight_tier_get_stats(buft, &stats));
    GGML_ASSERT(stats.disk_used == 3072 + 512);
    GGML_ASSERT(stats.disk_reads == 3);

    ggml_backend_buffer_free(buffer);
    ggml_backend_weight_tier_buffer_type_free(buft);
    ggml_free(ctx);
    remove(spill_path);
}

// B5 with a real GPU: the tier2 tensor is refilled into the GPU cache pool from the
// host-written spill file and the bytes read back are identical.
void spill_blob_cuda_test() {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == NULL) {
        printf("test-weight-tier: no GPU device, spill_blob_cuda_test skipped\n");
        return;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, NULL);
    GGML_ASSERT(backend != NULL);
    ggml_backend_buffer_type_t gpu_buft = ggml_backend_get_default_buffer_type(backend);
    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == NULL) {
        host_buft = ggml_backend_cpu_buffer_type();
    }

    const char * spill_path = "test-weight-tier-spill-cuda.bin";
    std::vector<unsigned char> spill(4096);
    for (size_t i = 0; i < spill.size(); i++) {
        spill[i] = (unsigned char) (i * 17 + 5);
    }
    GGML_ASSERT(write_spill_fixture(spill_path, spill));

    struct ggml_init_params ctx_params = {
        /* .mem_size   = */ 256*1024,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ctx_params);
    GGML_ASSERT(ctx != NULL);

    struct ggml_tensor * t0 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64, 1);  // 256 B, tier0
    struct ggml_tensor * t1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1024, 1); // 4096 B, tier2
    ggml_set_name(t0, "spill.cuda.tier0");
    ggml_set_name(t1, "spill.cuda.tier2");

    struct ggml_weight_tier_params params = {
        /* .vram_buft            = */ gpu_buft,
        /* .host_buft            = */ host_buft,
        /* .vram_limit           = */ 8192,
        /* .host_limit           = */ 0,
        /* .cache_reserve        = */ 4096,
        /* .on_tensor_assigned   = */ NULL,
        /* .user_data            = */ NULL,
        /* .async_backend        = */ backend,
    };
    ggml_backend_buffer_type_t buft = ggml_backend_weight_tier_buffer_type(&params);
    GGML_ASSERT(buft != NULL);

    struct ggml_tensor * tensors[2] = { t0, t1 };
    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, 2);
    GGML_ASSERT(buffer != NULL);

    struct ggml_weight_tier_info info;
    GGML_ASSERT(ggml_backend_weight_tier_get_info(buft, t1, &info));
    GGML_ASSERT(info.tier == GGML_WEIGHT_TIER_2_DISK);
    GGML_ASSERT(ggml_backend_weight_tier_set_disk_blob(buft, t1, spill_path, 0, 4096));

    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t1) == GGML_STATUS_SUCCESS);
    std::vector<unsigned char> got(4096);
    ggml_backend_tensor_get(t1, got.data(), 0, got.size());
    GGML_ASSERT(got == spill);

    // Evict and refill through the GPU pool: the bytes must not drift and the host view
    // remains valid while the tensor is not in the GPU cache.
    GGML_ASSERT(ggml_backend_weight_tier_evict(buft, t1));
    GGML_ASSERT(t1->data != NULL);
    GGML_ASSERT(ggml_backend_buffer_is_host(t1->buffer));
    GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, t1) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(t1, got.data(), 0, got.size());
    GGML_ASSERT(got == spill);

    ggml_backend_buffer_free(buffer);
    ggml_backend_weight_tier_buffer_type_free(buft);
    ggml_backend_free(backend);
    ggml_free(ctx);
    remove(spill_path);
}

} // namespace

namespace {

// A graph can reference more tier2 weights than the cache pool can hold. Each tensor is
// made resident, then evicted by a later tensor in the same logical working set. The
// scheduler must still see a valid host home view and reads must return the exact spill
// bytes, not ordinary compute-buffer garbage.
void spill_blob_overcommit_cpu_test() {
    const char * spill_path = "test-weight-tier-spill-overcommit.bin";
    std::vector<unsigned char> spill(4096);
    for (size_t i = 0; i < spill.size(); i++) {
        spill[i] = (unsigned char) (i * 53 + 11);
    }
    GGML_ASSERT(write_spill_fixture(spill_path, spill));

    struct ggml_init_params ctx_params = {
        /* .mem_size   = */ 256*1024,
        /* .mem_buffer = */ NULL,
        /* .no_alloc   = */ true,
    };
    struct ggml_context * ctx = ggml_init(ctx_params);
    GGML_ASSERT(ctx != NULL);

    ggml_backend_buffer_type_t cpu_buft = ggml_backend_cpu_buffer_type();
    struct ggml_weight_tier_params params = {
        /* .vram_buft            = */ cpu_buft,
        /* .host_buft            = */ cpu_buft,
        /* .vram_limit           = */ 512,
        /* .host_limit           = */ 0,
        /* .cache_reserve        = */ 512,
        /* .on_tensor_assigned   = */ NULL,
        /* .user_data            = */ NULL,
    };
    ggml_backend_buffer_type_t buft = ggml_backend_weight_tier_buffer_type(&params);
    GGML_ASSERT(buft != NULL);

    // Tier0 is reserved and the cache pool is only large enough for one 512-byte tensor.
    // Every registered tensor therefore falls to tier2 and evicts the previous one.
    struct ggml_tensor * tensors[4];
    for (int i = 0; i < 4; ++i) {
        tensors[i] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 128, 1); // 512 B
        ggml_set_name(tensors[i], "spill.overcommit");
        GGML_ASSERT(ggml_backend_weight_tier_set_disk_blob(
            buft, tensors[i], spill_path, i * 512, 512));
    }

    ggml_backend_buffer_t buffer = ggml_backend_buft_alloc_buffer_n(buft, tensors, 4);
    GGML_ASSERT(buffer != NULL);

    for (int i = 0; i < 4; ++i) {
        GGML_ASSERT(ggml_backend_weight_tier_ensure_resident(buft, tensors[i]) ==
                    GGML_STATUS_SUCCESS);
    }
    GGML_ASSERT(ggml_backend_weight_tier_is_resident(buft, tensors[3]));
    for (int i = 0; i < 3; ++i) {
        struct ggml_weight_tier_info info;
        GGML_ASSERT(ggml_backend_weight_tier_get_info(buft, tensors[i], &info));
        GGML_ASSERT(info.tier == GGML_WEIGHT_TIER_2_DISK);
        GGML_ASSERT(!ggml_backend_weight_tier_is_resident(buft, tensors[i]));
        GGML_ASSERT(tensors[i]->buffer != NULL);
        GGML_ASSERT(ggml_backend_buffer_is_host(tensors[i]->buffer));
        GGML_ASSERT(std::memcmp(tensors[i]->data, spill.data() + i * 512, 512) == 0);
    }

    ggml_backend_buffer_free(buffer);
    ggml_backend_weight_tier_buffer_type_free(buft);
    ggml_free(ctx);
    remove(spill_path);
}

} // namespace

int main() {
    ggml_backend_load_all(); // dynamic backends (CUDA) for async_cuda_test
    admission_test();
    runtime_cache_test();
    async_cuda_test();
    spill_blob_cpu_test();
    spill_blob_cuda_test();
    spill_blob_overcommit_cpu_test();
    printf("test-weight-tier: OK\n");
    return 0;
}
