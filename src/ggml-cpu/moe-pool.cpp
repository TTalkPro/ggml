#include "moe-pool.h"

#include "ggml-cpu.h"

#include <atomic>
#include <chrono>
#include <stdint.h>

#ifdef _MSC_VER
#include <intrin.h>
// MSVC 没有 GCC 风格的 __atomic_* 内建，与 ggml.c 的 ggml_graph_next_uid 同口径走 _Interlocked* 内建。
// Interlocked* 都是全屏障，强于调用点要求的 acquire / release，语义上只会更严。
static inline uint64_t moe_atomic_load_u64(const volatile void * p) {
    return (uint64_t) _InterlockedCompareExchange64((volatile int64_t *) p, 0, 0);
}

static inline void moe_atomic_store_u64(volatile void * p, uint64_t v) {
    _InterlockedExchange64((volatile int64_t *) p, (int64_t) v);
}

static inline bool moe_atomic_cas_u64(volatile void * p, uint64_t expected, uint64_t desired) {
    return (uint64_t) _InterlockedCompareExchange64((volatile int64_t *) p, (int64_t) desired, (int64_t) expected) == expected;
}

static inline int32_t moe_atomic_fetch_add_i32(volatile int32_t * p, int32_t v) {
    return (int32_t) _InterlockedExchangeAdd((volatile long *) p, (long) v);
}
#else
static inline uint64_t moe_atomic_load_u64(const volatile void * p) {
    return __atomic_load_n((const volatile uint64_t *) p, __ATOMIC_ACQUIRE);
}

static inline void moe_atomic_store_u64(volatile void * p, uint64_t v) {
    __atomic_store_n((volatile uint64_t *) p, v, __ATOMIC_RELEASE);
}

static inline bool moe_atomic_cas_u64(volatile void * p, uint64_t expected, uint64_t desired) {
    return __atomic_compare_exchange_n((volatile uint64_t *) p, &expected, desired,
                                       false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE);
}
#endif

static inline void moe_atomic_inc_i32(volatile int32_t * p) {
#ifdef _MSC_VER
    (void) moe_atomic_fetch_add_i32(p, 1);
#else
    __atomic_fetch_add(p, 1, __ATOMIC_RELAXED);
#endif
}

void ggml_compute_forward_tt_moe_route_publish(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * sel     = dst->src[0];
    const struct ggml_tensor * x       = dst->src[1];
    const struct ggml_tensor * res_row = dst->src[2];
    struct ggml_tensor       * res_all = dst->src[3]; // optional

    const uint32_t ring  = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_RING);
    const uint32_t flags = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_FLAGS);
    const uint32_t layer = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_LAYER);
    const uint32_t t_max = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_T_MAX);
    const uint32_t n_rings = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_N_RINGS);
    void * chan = (void *) (uintptr_t) ggml_moe_pool_get_chan(dst);

    const int64_t k = sel->ne[0];
    const int64_t t = sel->ne[1];
    const int64_t d = x->ne[0];
    const int64_t n_res = res_row->ne[0];

    if (params->ith == 0) {
        if (chan != NULL && (flags & GGML_MOE_PUBLISH_APPLY_TABLE) != 0) {
            ggml_moe_pool_table * table = ggml_moe_pool_changes(chan, n_rings, t_max, (uint32_t) d);
            const uint64_t table_seq = moe_atomic_load_u64(&ggml_moe_pool_table_seq(chan)->value);
            if (table_seq != 0 &&
                table_seq != moe_atomic_load_u64(&ggml_moe_pool_table_ack(chan)->value)) {
                for (uint32_t i = 0; i < table->n && i < GGML_MOE_POOL_TABLE_SIZE; i++) {
                    const ggml_moe_pool_change & ch = table->entries[i];
                    if (res_all != NULL && (int64_t) ch.layer + 1 < res_all->ne[1]) {
                        ggml_set_i32_nd(res_all, (int) ch.expert,
                                        (int) (ch.layer + 1), 0, 0, ch.slot);
                    }
                    if (ch.layer == layer && ch.expert < res_row->ne[0]) {
                        ggml_set_i32_nd(res_row, (int) ch.expert, 0, 0, 0, ch.slot);
                    }
                }
                std::atomic_thread_fence(std::memory_order_release);
                moe_atomic_store_u64(&ggml_moe_pool_table_ack(chan)->value, table_seq);
            }
        }

        uint32_t n_miss = 0;
        for (int64_t j = 0; j < k; j++) {
            for (int64_t tt = 0; tt < t; tt++) {
                const int64_t m = j + tt*k;
                const int32_t e = ggml_get_i32_nd(sel, (int) j, (int) tt, 0, 0);
                const int32_t s = e >= 0 && e < n_res ? ggml_get_i32_nd(res_row, e, 0, 0, 0) : -1;
                ggml_set_i32_nd(dst, (int) j, (int) tt, 0, 0, s);

                if (chan != NULL) {
                    ggml_moe_pool_ring * r = ggml_moe_pool_ring_at(chan, ring);
                    r->ids_all[m] = (uint32_t) e;
                    r->ids_cpu[m] = s >= 0 ? (uint32_t) -1 : (uint32_t) e;
                    if (s < 0) {
                        n_miss++;
                    }
                }
            }
        }

        if (chan != NULL) {
            ggml_moe_pool_ring * r = ggml_moe_pool_ring_at(chan, ring);
            r->n_tok  = (uint32_t) t;
            r->layer  = layer;
            r->n_miss = n_miss;
            r->flags  = flags;

            if (n_miss > 0 && (flags & GGML_MOE_PUBLISH_WRITE_X) != 0) {
                for (int64_t tt = 0; tt < t && (uint64_t) tt < t_max; tt++) {
                    float * xr = ggml_moe_pool_x_at(chan, n_rings, t_max, (uint32_t) d, ring, (uint32_t) tt);
                    for (int64_t c = 0; c < d; c++) {
                        xr[c] = ggml_get_f32_nd(x, (int) c, (int) tt, 0, 0);
                    }
                }
            }

            std::atomic_thread_fence(std::memory_order_release);
            moe_atomic_store_u64(&ggml_moe_pool_seq(chan)->value, ring);
        }
    }
}

void ggml_compute_forward_tt_moe_wait_combine(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    const struct ggml_tensor * ex   = dst->src[0];
    const struct ggml_tensor * slot = dst->src[1];
    const struct ggml_tensor * w    = dst->src[2];
    const struct ggml_tensor * rows = dst->src[3];

    const uint32_t ring       = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_RING);
    const uint32_t flags      = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_FLAGS);
    const uint32_t timeout_us = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_TIMEOUT);
    const uint32_t n_rings = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_N_RINGS);
    const uint32_t t_max = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_T_MAX);
    void * chan = (void *) (uintptr_t) ggml_moe_pool_get_chan(dst);

    const int64_t d = ex->ne[0];
    const int64_t k = slot->ne[0];
    const int64_t t = slot->ne[1];
    const bool weighted = (flags & GGML_MOE_WAIT_WEIGHTED) != 0;
    const bool loopback = (flags & GGML_MOE_WAIT_LOOPBACK) != 0;

    for (int64_t tt = params->ith; tt < t; tt += params->nth) {
        bool wait = false;
        if (chan != NULL && !loopback) {
            const ggml_moe_pool_ring * r = ggml_moe_pool_ring_at(chan, ring);
            for (int64_t j = 0; j < k; j++) {
                if ((int32_t) r->ids_cpu[j + tt*k] >= 0) {
                    wait = true;
                    break;
                }
            }
        }

        bool timed_out = false;
        uint64_t wait_ns = 0;
        if (wait) {
            const auto t_spin = std::chrono::steady_clock::now();
            const auto deadline = t_spin +
                std::chrono::microseconds(timeout_us ? timeout_us : GGML_MOE_POOL_DEFAULT_TIMEOUT_US);
            while (true) {
                const uint64_t done  = moe_atomic_load_u64(&ggml_moe_pool_done(chan)->value);
                const uint64_t abort = moe_atomic_load_u64(&ggml_moe_pool_abort(chan)->value);
                if (done >= ring || abort != 0) {
                    timed_out = done < ring && abort != 0;
                    break;
                }
                if (std::chrono::steady_clock::now() >= deadline) {
                    uint64_t expected = 0;
                    if (moe_atomic_cas_u64(&ggml_moe_pool_abort(chan)->value, expected,
                                           GGML_MOE_ABORT_TIMEOUT)) {
                        ggml_moe_pool_diag * diag = ggml_moe_pool_diag_word(chan, n_rings, t_max, (uint32_t) d);
                        diag->ring  = ring;
                        diag->layer = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_WAIT_LAYER);
                        diag->ns    = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                                          std::chrono::steady_clock::now().time_since_epoch()).count();
                    }
                    timed_out = true;
                    break;
                }
            }
            wait_ns = (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - t_spin).count();
            if (chan != NULL) {
                // S-68 H2-b: the host reads this back for the per-layer wait statistics
                ggml_moe_pool_ring * rw = const_cast<ggml_moe_pool_ring *>(ggml_moe_pool_ring_at(chan, ring));
                rw->wait_ns = wait_ns;
            }
        }

        if (weighted) {
            for (int64_t c = 0; c < d; c++) {
                float acc = 0.0f;
                for (int64_t j = 0; j < k; j++) {
                    const int32_t s = ggml_get_i32_nd(slot, (int) j, (int) tt, 0, 0);
                    const float weight = ggml_get_f32_nd(w, (int) j, (int) tt, 0, 0);
                    const float * row;
                    if (s >= 0) {
                        row = (const float *) ((const uint8_t *) ex->data +
                            (j*ex->ne[0] + tt*ex->ne[0]*ex->ne[1])*sizeof(float));
                    } else if (loopback && rows != NULL) {
                        row = (const float *) ((const uint8_t *) rows->data +
                            (j*rows->ne[0] + tt*rows->ne[0]*rows->ne[1])*sizeof(float));
                    } else if (chan != NULL && !timed_out) {
                        row = ggml_moe_pool_y_at(chan, n_rings, t_max, (uint32_t) d, ring, (uint32_t) (j + tt*k));
                    } else {
                        row = NULL;
                    }

                    const float v = row != NULL ? row[c] : 0.0f;
                    acc = acc + weight*v;
                }
                ggml_set_f32_nd(dst, (int) c, 0, (int) tt, 0, acc);
            }
        } else {
            for (int64_t j = 0; j < k; j++) {
                const int32_t s = ggml_get_i32_nd(slot, (int) j, (int) tt, 0, 0);
                const float * row;
                if (s >= 0) {
                    row = (const float *) ((const uint8_t *) ex->data +
                        (j*ex->ne[0] + tt*ex->ne[0]*ex->ne[1])*sizeof(float));
                } else if (loopback && rows != NULL) {
                    row = (const float *) ((const uint8_t *) rows->data +
                        (j*rows->ne[0] + tt*rows->ne[0]*rows->ne[1])*sizeof(float));
                } else if (chan != NULL && !timed_out) {
                    // y rows are indexed by entry (j + tt*k): one expert may serve several tokens of the ring
                    row = ggml_moe_pool_y_at(chan, n_rings, t_max, (uint32_t) d, ring, (uint32_t) (j + tt*k));
                } else {
                    row = NULL;
                }

                for (int64_t c = 0; c < d; c++) {
                    const float v = row != NULL ? row[c] : 0.0f;
                    ggml_set_f32_nd(dst, (int) c, (int) j, (int) tt, 0, v);
                }
            }
        }
    }
}

void ggml_compute_forward_tt_moe_route_count(
        const struct ggml_compute_params * params,
        struct ggml_tensor * dst) {

    if (params->ith != 0) {
        return;
    }

    const struct ggml_tensor * sel = dst->src[0];
    struct ggml_tensor * cnt = dst->src[1];

    const uint32_t layer    = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_LAYER);
    const uint32_t n_expert = (uint32_t) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_N_EXPERT);

    const int64_t n = ggml_nelements(sel);
    for (int64_t i = 0; i < n; i++) {
        const int32_t e = ggml_get_i32_nd(sel, (int) (i % sel->ne[0]),
                                          (int) (i / sel->ne[0]), 0, 0);
        if (e >= 0 && (uint32_t) e < n_expert) {
            const int64_t idx = (int64_t) layer*n_expert + e;
            moe_atomic_inc_i32((volatile int32_t *) cnt->data + idx);
        }
    }

    ggml_set_i32(dst, 0);
}
