// Integration test for the mapped MoE expert-pool doorbell (Keelson S-68).
//
// This is the CUDA-side complement to the loopback cases in test-backend-ops:
// a host service thread answers the doorbell after PUBLISH, WAIT reads the y rows
// from mapped memory, and separate graphs exercise the no-wait, timeout, abort and
// change-table paths.

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-backend.h"
#include "ggml-moe-pool.h"

#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

namespace {

constexpr int32_t  D = 32;
constexpr int32_t  K = 4;
constexpr int32_t  T = 2;
constexpr int32_t  E = 8;
constexpr uint32_t RING    = 1;
constexpr uint32_t N_RINGS = 4;
constexpr uint32_t LAYER   = 3;

struct fail_count {
    int n = 0;
};

bool check(bool ok, const char * what, fail_count & fails) {
    if (!ok) {
        printf("FAIL: %s\n", what);
        fails.n++;
    }
    return ok;
}

uint64_t load_u64(const ggml_moe_pool_word & w) {
    return __atomic_load_n((const volatile uint64_t *) &w.value, __ATOMIC_ACQUIRE);
}

void store_u64(ggml_moe_pool_word & w, uint64_t v) {
    __atomic_store_n((volatile uint64_t *) &w.value, v, __ATOMIC_RELEASE);
}

void set_i32(ggml_tensor * t, const std::vector<int32_t> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(int32_t));
}

void set_f32(ggml_tensor * t, const std::vector<float> & v) {
    ggml_backend_tensor_set(t, v.data(), 0, v.size()*sizeof(float));
}

std::vector<int32_t> get_i32(ggml_tensor * t) {
    std::vector<int32_t> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(int32_t));
    return v;
}

std::vector<float> get_f32(ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size()*sizeof(float));
    return v;
}

// Every test starts from a quiet channel.
void reset_channel(void * chan) {
    memset(chan, 0, ggml_moe_pool_size(N_RINGS, T, D));
}

// The service reads x after the GPU release store, writes the missing y rows and rings done.
// spin=true answers with a busy poll (S-68h: the real service must not sleep between polls).
void service(void * chan, const std::vector<float> & x_host, uint32_t delay_ms, std::atomic<bool> & x_ok, bool spin) {
    while (load_u64(*ggml_moe_pool_seq(chan)) < RING) {
        if (spin) {
            std::this_thread::yield();
        } else {
            std::this_thread::sleep_for(std::chrono::microseconds(100));
        }
    }
    if (delay_ms > 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(delay_ms));
    }

    const ggml_moe_pool_ring * ring = ggml_moe_pool_ring_at(chan, RING);
    for (int t = 0; t < T; t++) {
        for (int c = 0; c < D; c++) {
            if (ggml_moe_pool_x_at(chan, N_RINGS, T, D, RING, t)[c] != x_host[t*D + c]) {
                x_ok.store(false, std::memory_order_release);
            }
        }

        for (int j = 0; j < K; j++) {
            const uint32_t e = ring->ids_cpu[j + t*K];
            if ((int32_t) e < 0) {
                continue;
            }
            float * y = ggml_moe_pool_y_at(chan, N_RINGS, T, D, RING, j + t*K);  // y is indexed by entry, not by expert
            for (int c = 0; c < D; c++) {
                y[c] = 1000.0f + 10.0f*e + c;
            }
        }
    }

    std::atomic_thread_fence(std::memory_order_release);
    store_u64(*ggml_moe_pool_done(chan), RING);
}

// PUBLISH -> WAIT_COMBINE through the mapped channel. n_resident = E means every slot
// hits and nobody rings the doorbell; delay_ms > 0 makes the service arrive late.
int run_combine_test(ggml_backend_t backend, void * chan, fail_count & fails,
                     int n_resident, bool weighted, uint32_t delay_ms) {
    reset_channel(chan);

    const char * tag = weighted ? "weighted" : "unweighted";
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> x_host(T*D);
    std::vector<float> ex_host(K*T*D);
    std::vector<float> w_host(K*T);
    for (float & v : x_host)  v = dist(rng);
    for (float & v : ex_host) v = dist(rng);
    for (float & v : w_host)  v = dist(rng);

    // sel covers every expert once, so both tokens mix hits and misses
    std::vector<int32_t> sel(K*T);
    for (int i = 0; i < K*T; i++) {
        sel[i] = (i*5) % E;
    }
    std::vector<int32_t> res_row(E, -1);
    for (int e = 0; e < n_resident; e++) {
        res_row[e] = e;
    }

    ggml_init_params ip = {
        ggml_tensor_overhead()*32 + ggml_graph_overhead(),
        nullptr,
        true,
    };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());

    ggml_tensor * t_sel     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, T);
    ggml_tensor * t_x       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, D, T);
    ggml_tensor * t_res_row = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, E);
    ggml_tensor * t_ex      = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, D, K, T);
    ggml_tensor * t_w       = weighted ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, T) : nullptr;

    const uint32_t wflags = weighted ? GGML_MOE_WAIT_WEIGHTED : 0;
    ggml_tensor * slot = ggml_moe_route_publish(ctx.get(), t_sel, t_x, t_res_row, nullptr,
        RING, LAYER, GGML_MOE_PUBLISH_WRITE_X, T, N_RINGS, chan);
    ggml_tensor * out = ggml_moe_wait_combine(ctx.get(), t_ex, slot, t_w, nullptr,
        RING, LAYER, wflags, GGML_MOE_POOL_DEFAULT_TIMEOUT_US, T, N_RINGS, chan);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    char what[128];
    snprintf(what, sizeof(what), "allocate tensors (%s, %d resident)", tag, n_resident);
    if (!check(buf != nullptr, what, fails)) {
        return 1;
    }

    set_i32(t_sel, sel);
    set_f32(t_x, x_host);
    set_i32(t_res_row, res_row);
    set_f32(t_ex, ex_host);
    if (t_w) {
        set_f32(t_w, w_host);
    }

    std::atomic<bool> x_ok{true};
    std::thread host;
    if (n_resident < E) {
        host = std::thread(service, chan, std::cref(x_host), delay_ms, std::ref(x_ok), false);
    }

    const auto t0 = std::chrono::steady_clock::now();
    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    const double elapsed_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    if (host.joinable()) {
        host.join();
    }

    snprintf(what, sizeof(what), "service graph compute (%s, %d resident)", tag, n_resident);
    if (!check(status == GGML_STATUS_SUCCESS, what, fails)) {
        return 1;
    }

    const ggml_moe_pool_ring * ring = ggml_moe_pool_ring_at(chan, RING);
    snprintf(what, sizeof(what), "ring header (%s, %d resident)", tag, n_resident);
    check(ring->n_tok == (uint32_t) T && ring->layer == LAYER &&
          ring->flags == GGML_MOE_PUBLISH_WRITE_X && ring->n_miss == (uint32_t) (E - n_resident),
          what, fails);
    snprintf(what, sizeof(what), "release store (%s, %d resident)", tag, n_resident);
    check(load_u64(*ggml_moe_pool_seq(chan)) == RING, what, fails);

    if (n_resident < E) {
        snprintf(what, sizeof(what), "PUBLISH wrote x rows (%s, %d resident)", tag, n_resident);
        check(x_ok.load(), what, fails);
        if (delay_ms > 0) {
            snprintf(what, sizeof(what), "WAIT blocked until the late service (%s)", tag);
            check(elapsed_ms >= 0.9*delay_ms, what, fails);
        }
    } else {
        // nobody rings: returning well before the timeout proves the wait was bypassed
        snprintf(what, sizeof(what), "all hits do not wait (%s)", tag);
        check(load_u64(*ggml_moe_pool_done(chan)) < RING && elapsed_ms < 100.0, what, fails);
    }

    // hits use ex, misses use the service-written y rows; j order is 0..k-1
    std::vector<int32_t> got_slot = get_i32(slot);
    std::vector<float> got = get_f32(out);
    bool slot_ok = true, out_ok = true;
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < K; j++) {
            slot_ok = slot_ok && got_slot[j + t*K] == res_row[sel[j + t*K]];
        }
        for (int c = 0; c < D; c++) {
            float expected = 0.0f, magnitude = 0.0f;
            for (int j = 0; j < K; j++) {
                const int32_t s = got_slot[j + t*K];
                const float row = s >= 0 ? ex_host[j*D + t*K*D + c]
                                         : 1000.0f + 10.0f*sel[j + t*K] + c;
                const float v = weighted ? w_host[j + t*K]*row : row;
                magnitude += std::fabs(v);
                if (!weighted) {
                    // unweighted output is [d, k, T]: one row per slot
                    out_ok = out_ok && std::fabs(got[c + j*D + t*K*D] - v) <= 1e-6f*(1.0f + std::fabs(v));
                }
                expected += v;
            }
            if (weighted) {
                out_ok = out_ok && std::fabs(got[c + t*D] - expected) <= 1e-6f*(1.0f + magnitude);
            }
        }
    }
    snprintf(what, sizeof(what), "PUBLISH slots (%s, %d resident)", tag, n_resident);
    check(slot_ok, what, fails);
    snprintf(what, sizeof(what), "WAIT combined service rows in j order (%s, %d resident)", tag, n_resident);
    check(out_ok, what, fails);
    return 0;
}

int run_timeout_test(ggml_backend_t backend, void * chan, fail_count & fails) {
    reset_channel(chan);

    ggml_init_params ip = {
        ggml_tensor_overhead()*64 + 2*ggml_graph_overhead(),
        nullptr,
        true,
    };
    ggml_context_ptr ctx(ggml_init(ip));

    const uint32_t timeout_us = 100000;
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_tensor * slot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, T);
    ggml_tensor * ex   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, D, K, T);
    ggml_tensor * w    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, T);

    // ring 2 waits until timeout, ring 3 must see abort and return immediately
    ggml_tensor * out2 = ggml_moe_wait_combine(ctx.get(), ex, slot, w, nullptr,
        2, LAYER, GGML_MOE_WAIT_WEIGHTED, timeout_us, T, N_RINGS, chan);
    ggml_build_forward_expand(gf, out2);

    ggml_cgraph * gf3 = ggml_new_graph(ctx.get());
    ggml_tensor * slot3 = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, T);
    ggml_tensor * ex3   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, D, K, T);
    ggml_tensor * w3    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, T);
    ggml_tensor * out3 = ggml_moe_wait_combine(ctx.get(), ex3, slot3, w3, nullptr,
        3, LAYER, GGML_MOE_WAIT_WEIGHTED, 1000000000u, T, N_RINGS, chan);
    ggml_build_forward_expand(gf3, out3);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!check(buf != nullptr, "allocate timeout tensors", fails)) {
        return 1;
    }

    set_i32(slot, std::vector<int32_t>(K*T, -1));
    set_f32(ex, std::vector<float>(K*T*D, 1.0f));
    set_f32(w, std::vector<float>(K*T, 0.5f));
    set_i32(slot3, std::vector<int32_t>(K*T, -1));
    set_f32(ex3, std::vector<float>(K*T*D, 1.0f));
    set_f32(w3, std::vector<float>(K*T, 0.5f));

    // no PUBLISH is run for the timeout rings, so mark every slot as a miss
    for (uint32_t r : {2u, 3u}) {
        ggml_moe_pool_ring * rbuf = ggml_moe_pool_ring_at(chan, r);
        for (int m = 0; m < K*T; m++) {
            rbuf->ids_cpu[m] = 1;
        }
    }

    const auto t0 = std::chrono::steady_clock::now();
    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    const auto elapsed = std::chrono::steady_clock::now() - t0;
    check(status == GGML_STATUS_SUCCESS, "timeout graph compute", fails);
    check(elapsed >= std::chrono::microseconds(timeout_us) &&
          elapsed < std::chrono::microseconds(timeout_us + timeout_us/5),
          "timeout within 1.2x", fails);
    check(load_u64(*ggml_moe_pool_abort(chan)) == GGML_MOE_ABORT_TIMEOUT, "abort code", fails);

    const ggml_moe_pool_diag * diag = ggml_moe_pool_diag_word(chan, N_RINGS, T, D);
    check(diag->ring == 2 && diag->layer == LAYER && diag->ns != 0, "abort diagnostic word", fails);

    std::vector<float> got2 = get_f32(out2);
    check(got2 == std::vector<float>(got2.size(), 0.0f), "timed-out misses are zero", fails);

    const auto t3 = std::chrono::steady_clock::now();
    const enum ggml_status status3 = ggml_backend_graph_compute(backend, gf3);
    const auto elapsed3 = std::chrono::steady_clock::now() - t3;
    check(status3 == GGML_STATUS_SUCCESS, "post-abort graph compute", fails);
    check(elapsed3 < std::chrono::milliseconds(100), "post-abort does not wait", fails);
    std::vector<float> got3 = get_f32(out3);
    check(got3 == std::vector<float>(got3.size(), 0.0f), "post-abort misses are zero", fails);
    return 0;
}

// The host-chosen first ring of a channel applies the change table; multi-card layer split can start above ring 1.
int run_table_test(ggml_backend_t backend, void * chan, fail_count & fails) {
    reset_channel(chan);

    constexpr int L = 6;
    constexpr uint64_t TABLE_SEQ = 7;

    ggml_moe_pool_table * table = ggml_moe_pool_changes(chan, N_RINGS, T, D);
    table->n = 3;
    table->entries[0] = { (uint16_t) LAYER, 2, 20 };
    table->entries[1] = { 5,                        2, 99 };
    table->entries[2] = { (uint16_t) LAYER, 7, 27 };
    store_u64(*ggml_moe_pool_table_seq(chan), TABLE_SEQ);

    std::vector<int32_t> sel(K*T);
    for (int i = 0; i < K*T; i++) {
        sel[i] = (i*3) % E;
    }

    ggml_init_params ip = {
        ggml_tensor_overhead()*32 + ggml_graph_overhead(),
        nullptr,
        true,
    };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());

    ggml_tensor * t_sel     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, T);
    ggml_tensor * t_x       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, D, T);
    ggml_tensor * t_res_row = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, E);
    ggml_tensor * t_res_all = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, E, L + 1);

    constexpr uint32_t TABLE_RING = 2;  // APPLY_TABLE follows the flag, not a hard-coded ring 1
    ggml_tensor * slot = ggml_moe_route_publish(ctx.get(), t_sel, t_x, t_res_row, t_res_all,
        TABLE_RING, LAYER, GGML_MOE_PUBLISH_APPLY_TABLE, T, N_RINGS, chan);
    ggml_build_forward_expand(gf, slot);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!check(buf != nullptr, "allocate change-table tensors", fails)) {
        return 1;
    }

    set_i32(t_sel, sel);
    set_f32(t_x, std::vector<float>(T*D, 0.0f));
    set_i32(t_res_row, std::vector<int32_t>(E, -1));
    set_i32(t_res_all, std::vector<int32_t>(E*(L + 1), -1));

    const enum ggml_status status = ggml_backend_graph_compute(backend, gf);
    if (!check(status == GGML_STATUS_SUCCESS, "change-table graph compute", fails)) {
        return 1;
    }

    check(load_u64(*ggml_moe_pool_table_ack(chan)) == TABLE_SEQ, "change-table acknowledge", fails);

    std::vector<int32_t> res_row = get_i32(t_res_row);
    std::vector<int32_t> res_all = get_i32(t_res_all);
    bool row_ok = true, all_ok = true;
    for (int e = 0; e < E; e++) {
        const int32_t expect = e == 2 ? 20 : e == 7 ? 27 : -1;
        row_ok = row_ok && res_row[e] == expect;
        // res_all is [(L+1), E]: row l holds layer l (0-based, same layout the host uses)
        all_ok = all_ok && res_all[e + LAYER*E] == expect;
        for (int l = 0; l <= L; l++) {
            if (l != LAYER) {
                all_ok = all_ok && res_all[e + l*E] == (l == 5 && e == 2 ? 99 : -1);
            }
        }
    }
    check(row_ok, "res_row after the change table", fails);
    check(all_ok, "res_all after the change table", fails);

    std::vector<int32_t> got_slot = get_i32(slot);
    bool slot_ok = true;
    for (int i = 0; i < K*T; i++) {
        slot_ok = slot_ok && got_slot[i] == res_row[sel[i]];
    }
    check(slot_ok, "slots use the updated res_row", fails);
    return 0;
}

// CUDA graph capture + replay (Keelson S-68 P0 (e) / F1): the same graph computed many
// times with the service answering a real doorbell on every iteration, so the later
// iterations run the PUBLISH / WAIT spin inside a replayed graph. Prints the per-iteration
// wall time so the S-68 record gets the replay latency distribution.
int run_replay_test(ggml_backend_t backend, void * chan, fail_count & fails) {
    constexpr int    ITERS    = 64;
    constexpr double MS_LIMIT = 100.0;  // sanity bound; the service answers immediately

    reset_channel(chan);

    ggml_init_params ip = {
        ggml_tensor_overhead()*32 + ggml_graph_overhead(),
        nullptr,
        true,
    };
    ggml_context_ptr ctx(ggml_init(ip));
    ggml_cgraph * gf = ggml_new_graph(ctx.get());

    ggml_tensor * t_sel     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, K, T);
    ggml_tensor * t_x       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, D, T);
    ggml_tensor * t_res_row = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_I32, E);
    ggml_tensor * t_ex      = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, D, K, T);
    ggml_tensor * t_w       = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, K, T);

    ggml_tensor * slot = ggml_moe_route_publish(ctx.get(), t_sel, t_x, t_res_row, nullptr,
        RING, LAYER, GGML_MOE_PUBLISH_WRITE_X, T, N_RINGS, chan);
    ggml_tensor * out = ggml_moe_wait_combine(ctx.get(), t_ex, slot, t_w, nullptr,
        RING, LAYER, GGML_MOE_WAIT_WEIGHTED, GGML_MOE_POOL_DEFAULT_TIMEOUT_US, T, N_RINGS, chan);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!check(buf != nullptr, "allocate tensors (replay)", fails)) {
        return 1;
    }

    std::mt19937 rng(123);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x_host(T*D), ex_host(K*T*D), w_host(K*T);
    for (float & v : x_host)  v = dist(rng);
    for (float & v : ex_host) v = dist(rng);
    for (float & v : w_host)  v = dist(rng);
    std::vector<int32_t> sel(K*T);
    for (int i = 0; i < K*T; i++) {
        sel[i] = (i*5) % E;
    }
    std::vector<int32_t> res_row(E, -1);
    for (int e = 0; e < 2; e++) {  // 2 resident, 6 miss: a real doorbell every iteration
        res_row[e] = e;
    }

    set_i32(t_sel, sel);
    set_f32(t_x, x_host);
    set_i32(t_res_row, res_row);
    set_f32(t_ex, ex_host);
    set_f32(t_w, w_host);

    std::vector<double> ms(ITERS);
    std::atomic<bool> x_ok{true};
    enum ggml_status status = GGML_STATUS_SUCCESS;
    for (int it = 0; it < ITERS; it++) {
        reset_channel(chan);
        std::thread host(service, chan, std::cref(x_host), 0, std::ref(x_ok), true);
        const auto t0 = std::chrono::steady_clock::now();
        status = ggml_backend_graph_compute(backend, gf);
        ms[it] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        host.join();
    }
    check(status == GGML_STATUS_SUCCESS, "replay graph compute", fails);
    check(x_ok.load(std::memory_order_acquire), "PUBLISH wrote x rows (replay)", fails);

    // the last iteration's output: hits use ex, misses use the service rows, j order 0..k-1
    std::vector<int32_t> got_slot = get_i32(slot);
    std::vector<float> got = get_f32(out);
    bool slot_ok = true, out_ok = true;
    for (int t = 0; t < T; t++) {
        for (int j = 0; j < K; j++) {
            slot_ok = slot_ok && got_slot[j + t*K] == res_row[sel[j + t*K]];
        }
        for (int c = 0; c < D; c++) {
            float expected = 0.0f, magnitude = 0.0f;
            for (int j = 0; j < K; j++) {
                const int32_t s = got_slot[j + t*K];
                const float row = s >= 0 ? ex_host[j*D + t*K*D + c]
                                         : 1000.0f + 10.0f*sel[j + t*K] + c;
                const float v = w_host[j + t*K]*row;
                magnitude += std::fabs(v);
                expected += v;
            }
            out_ok = out_ok && std::fabs(got[c + t*D] - expected) <= 1e-6f*(1.0f + magnitude);
        }
    }
    check(slot_ok, "PUBLISH slots (replay)", fails);
    check(out_ok, "WAIT combined service rows in j order (replay)", fails);

    double lo = ms[0], hi = ms[0], sum = 0.0;
    for (double v : ms) {
        lo = std::min(lo, v);
        hi = std::max(hi, v);
        sum += v;
    }
    std::vector<double> sorted(ms);
    std::sort(sorted.begin(), sorted.end());
    const double med = sorted[ITERS/2], p95 = sorted[(ITERS*95)/100];
    printf("replay: %d iters, per-iter wall ms min %.3f / med %.3f / p95 %.3f / max %.3f\n",
           ITERS, lo, med, p95, hi);
    check(hi < MS_LIMIT, "every replay returns well before the timeout", fails);
    return 0;
}

} // namespace

int main() {
    fail_count fails;

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("CUDA0");
    if (dev == nullptr) {
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    }
    if (dev == nullptr) {
        printf("SKIP: no CUDA device\n");
        return 77;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        printf("FAIL: init backend\n");
        return 1;
    }

    ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
    if (host_buft == nullptr) {
        printf("SKIP: backend has no mapped host buffer type\n");
        ggml_backend_free(backend);
        return 77;
    }

    ggml_backend_buffer_ptr chan_buf(ggml_backend_buft_alloc_buffer(
        host_buft, ggml_moe_pool_size(N_RINGS, T, D)));
    if (chan_buf == nullptr) {
        printf("FAIL: allocate channel\n");
        ggml_backend_free(backend);
        return 1;
    }

    void * chan = ggml_backend_buffer_get_base(chan_buf.get());
    reset_channel(chan);

    // hits + misses through the channel, with and without weights
    run_combine_test(backend, chan, fails, 2, true, 0);
    run_combine_test(backend, chan, fails, 2, false, 0);
    // the service arrives 50 ms late: WAIT must block, not time out
    run_combine_test(backend, chan, fails, 2, true, 50);
    // every slot hits: nobody rings and WAIT must not wait
    run_combine_test(backend, chan, fails, E, true, 0);

    run_timeout_test(backend, chan, fails);
    run_table_test(backend, chan, fails);
    run_replay_test(backend, chan, fails);

    ggml_backend_free(backend);
    if (fails.n != 0) {
        printf("%d check(s) failed\n", fails.n);
        return 1;
    }
    printf("OK: test-moe-doorbell\n");
    return 0;
}
