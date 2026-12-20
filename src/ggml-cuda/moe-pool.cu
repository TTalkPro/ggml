#include "moe-pool.cuh"

#include "ggml-tt.h"
#include "tt-ops.cuh"

#include <cstdint>
#include <cstdlib>
#include <algorithm>

#define CUDA_MOE_BLOCK_SIZE 256

// The doorbell kernels are launched without the programmatic stream serialization
// attribute on purpose: they never execute griddepcontrol.wait, so an early start next
// to a kernel that releases its dependents would read unfinished inputs. The release /
// acquire pair on the mapped channel is their only synchronization.
template<typename Kernel, typename... Args>
static void moe_launch(Kernel kernel, dim3 grid, dim3 block, cudaStream_t stream, Args &&... args) {
    kernel<<<grid, block, 0, stream>>>(std::forward<Args>(args)...);
    CUDA_CHECK(cudaGetLastError());
}

// System-scope release/acquire is required because the host and other devices use the
// mapped doorbell channel. The regular __threadfence_system() orders the ordinary
// stores before the final release store.
static __device__ __forceinline__ void moe_st_release_sys_u32(uint32_t * p, uint32_t v) {
    asm volatile("st.release.sys.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
}

static __device__ __forceinline__ void moe_st_release_sys_u64(unsigned long long * p, unsigned long long v) {
    asm volatile("st.release.sys.u64 [%0], %1;" :: "l"(p), "l"(v) : "memory");
}

static __device__ __forceinline__ unsigned long long moe_ld_acquire_sys_u64(const unsigned long long * p) {
    unsigned long long v;
    asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(p) : "memory");
    return v;
}

static __device__ __forceinline__ long long moe_globaltimer_ns() {
    long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

static __device__ __forceinline__ int moe_i32_2d(const char * base, int i0, int i1, size_t nb0, size_t nb1) {
    int v;
    memcpy(&v, base + i0*nb0 + i1*nb1, sizeof(v));
    return v;
}

// One CTA publishes one routing decision. The k*T <= 256 constraint allows every slot
// to be handled by one lane; the change table and x rows are processed in strided loops.
static __global__ void __launch_bounds__(CUDA_MOE_BLOCK_SIZE) tt_moe_route_publish(
        const int32_t * sel,
        const float   * x,
        int32_t       * res_row,
        int32_t       * res_all,
        int32_t       * dst,
        uint8_t       * chan,
        const int      k,
        const int      t,
        const int      d,
        const int      ring,
        const int      layer,
        const unsigned flags,
        const int      t_max,
        const int      n_rings,
        const size_t   sel_nb0,
        const size_t   sel_nb1,
        const int64_t  res_row_ne0,
        const int64_t  res_all_ne0) {

    __shared__ uint32_t n_miss_sh;

    const int tid = threadIdx.x;

    if (chan != NULL && (flags & GGML_MOE_PUBLISH_APPLY_TABLE) != 0) {
        ggml_moe_pool_table * table = ggml_moe_pool_changes(chan, n_rings, t_max, d);
        const unsigned long long table_seq =
            moe_ld_acquire_sys_u64((const unsigned long long *) &ggml_moe_pool_table_seq(chan)->value);
        const unsigned long long table_ack =
            moe_ld_acquire_sys_u64((const unsigned long long *) &ggml_moe_pool_table_ack(chan)->value);
        if (table_seq != 0 && table_seq != table_ack) {
            const uint32_t n = table->n;
            for (uint32_t i = tid; i < n && i < GGML_MOE_POOL_TABLE_SIZE; i += CUDA_MOE_BLOCK_SIZE) {
                const ggml_moe_pool_change ch = table->entries[i];
                if (res_all != NULL && (int) ch.expert < res_all_ne0) {
                    res_all[(size_t) ch.expert + (size_t) ch.layer*res_all_ne0] = ch.slot;
                }
                if ((int) ch.layer == layer && (int) ch.expert < res_row_ne0) {
                    res_row[ch.expert] = ch.slot;
                }
            }
            __threadfence_system();
            __syncthreads();
            if (tid == 0) {
                moe_st_release_sys_u64((unsigned long long *) &ggml_moe_pool_table_ack(chan)->value,
                                       table_seq);
            }
        }
    }

    if (tid == 0) {
        n_miss_sh = 0;
    }
    __syncthreads();

    for (int m = tid; m < k*t; m += CUDA_MOE_BLOCK_SIZE) {
        const int tt = m/k;
        const int j  = m%k;
        const int e  = moe_i32_2d((const char *) sel, j, tt, sel_nb0, sel_nb1);
        const int s  = e >= 0 && e < res_row_ne0 ? res_row[e] : -1;

        dst[m] = s;

        if (chan != NULL) {
            ggml_moe_pool_ring * r = ggml_moe_pool_ring_at(chan, ring);
            r->ids_all[m] = (uint32_t) e;
            r->ids_cpu[m] = s >= 0 ? (uint32_t) -1 : (uint32_t) e;
            if (s < 0) {
                atomicAdd(&n_miss_sh, 1u);
            }
        }
    }

    __syncthreads();

    if (chan != NULL) {
        const uint32_t n_miss = n_miss_sh;
        if (n_miss > 0 && (flags & GGML_MOE_PUBLISH_WRITE_X) != 0) {
            const int64_t n = (int64_t) t*d;
            for (int64_t i = tid; i < n; i += CUDA_MOE_BLOCK_SIZE) {
                const int c  = i%d;
                const int tt = i/d;
                if (tt < t_max) {
                    ggml_moe_pool_x_at(chan, n_rings, t_max, d, ring, tt)[c] = x[i];
                }
            }
        }

        __threadfence_system();
        __syncthreads();

        if (tid == 0) {
            ggml_moe_pool_ring * r = ggml_moe_pool_ring_at(chan, ring);
            r->n_tok  = t;
            r->layer  = layer;
            r->n_miss = n_miss;
            r->flags  = flags;
        }
        __threadfence_system();
        if (tid == 0) {
            moe_st_release_sys_u32((uint32_t *) &ggml_moe_pool_seq(chan)->value, ring);
        }
    }
}

// Keelson S-73 P2g: the two knobs of the combine kernel, read once.
//   TT_MOE_WAIT_SLOTWAIT=0 : decide "is there a miss" from the mapped ring again (host memory read) instead of slot.
//   TT_MOE_WAIT_SPLIT=0    : one CTA per token again (the original shape).
static int moe_wait_knob(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}
static bool moe_wait_slotwait() {
    static const bool v = moe_wait_knob("TT_MOE_WAIT_SLOTWAIT", 1) != 0;
    return v;
}
static int moe_wait_split() {
    static const int v = moe_wait_knob("TT_MOE_WAIT_SPLIT", 1);
    return v;
}

// Columns per thread of the weighted combine when the token is split over several CTAs.
#define CUDA_MOE_WAIT_COLS_PER_THREAD 2

// One CTA row waits for one token and combines its k rows. If no slot needs the channel,
// the wait is completely bypassed.
// S-73 P2g: "is there a miss" comes from the slot rows themselves (device memory: the publish kernel
// stores s < 0 for a miss and writes -1 into ids_cpu from the same s), and a token with few rows
// (T=1..3 decode windows) is split over several CTAs in d. There the k row pointers are resolved
// once per thread and the k loads of a column group are issued before the FMAs.
static __global__ void __launch_bounds__(CUDA_MOE_BLOCK_SIZE) tt_moe_wait_combine(
        const float   * ex,
        const int32_t * slot,
        const float   * w,
        const float   * rows,
        const uint8_t * chan,
        float         * dst,
        const int      d,
        const int      k,
        const int      t,
        const int      ring,
        const int      layer,
        const unsigned flags,
        const unsigned timeout_us,
        const int      t_max,
        const int      n_rings,
        const size_t   slot_nb0,
        const size_t   slot_nb1,
        const bool     slotwait) {

    const bool weighted = (flags & GGML_MOE_WAIT_WEIGHTED) != 0;
    const bool loopback = (flags & GGML_MOE_WAIT_LOOPBACK) != 0;
    const int  tt  = blockIdx.x;
    const int  tid = threadIdx.x;
    const int  nys = gridDim.y;
    const int  ys  = nys > 1 && weighted ? blockIdx.y : 0;  // the unweighted copy path is not split

    // column range of this CTA
    const int cols = nys > 1 ? (d + nys - 1) / nys : d;
    const int c_lo = ys*cols;
    const int c_hi = nys > 1 ? (c_lo + cols < d ? c_lo + cols : d) : d;

    bool wait = false;
    // every CTA of the token decides and spins on its own: the spin reads the channel flags only
    if (chan != NULL && !loopback) {
        if (slotwait) {
            for (int j = tid; j < k; j += CUDA_MOE_BLOCK_SIZE) {
                // the publish kernel stored the slot of this entry, -1 for a miss (same s as ids_cpu)
                if (moe_i32_2d((const char *) slot, j, tt, slot_nb0, slot_nb1) < 0) {
                    wait = true;
                    break;
                }
            }
        } else {
            const ggml_moe_pool_ring * r = ggml_moe_pool_ring_at(chan, ring);
            for (int j = tid; j < k; j += CUDA_MOE_BLOCK_SIZE) {
                // ids_cpu holds the expert id for a miss and -1 for a hit
                if ((int) r->ids_cpu[j + tt*k] >= 0) {
                    wait = true;
                    break;
                }
            }
        }
    }
    wait = __syncthreads_or(wait);

    bool timed_out = false;
    unsigned long long wait_ns = 0;
    if (wait && tid == 0) {
        const unsigned long long deadline_ns =
            moe_globaltimer_ns() + (unsigned long long) (timeout_us ? timeout_us : GGML_MOE_POOL_DEFAULT_TIMEOUT_US)*1000ull;
        const unsigned long long t_spin = moe_globaltimer_ns();  // S-68 H2-b: the device-side wait window
        while (true) {
            const unsigned long long done =
                moe_ld_acquire_sys_u64((const unsigned long long *) &ggml_moe_pool_done(chan)->value);
            const unsigned long long abort =
                moe_ld_acquire_sys_u64((const unsigned long long *) &ggml_moe_pool_abort(chan)->value);
            if (done >= (unsigned) ring || abort != 0) {
                timed_out = done < (unsigned) ring && abort != 0;
                break;
            }
            if ((unsigned long long) moe_globaltimer_ns() >= deadline_ns) {
                unsigned long long expected = 0;
                const unsigned long long desired = GGML_MOE_ABORT_TIMEOUT;
                if (atomicCAS((unsigned long long *) &ggml_moe_pool_abort(chan)->value,
                              expected, desired) == 0) {
                    ggml_moe_pool_diag * diag = ggml_moe_pool_diag_word(chan, n_rings, t_max, d);
                    diag->ring  = ring;
                    diag->layer = layer;
                    diag->ns    = (uint64_t) moe_globaltimer_ns();
                }
                timed_out = true;
                break;
            }
            __nanosleep(100);
        }
        wait_ns = moe_globaltimer_ns() - t_spin;
    }
    timed_out = __syncthreads_or(timed_out);
    if (wait && tid == 0 && chan != NULL) {
        // S-68 H2-b: the host reads this back for the per-layer wait statistics
        ggml_moe_pool_ring * rw = const_cast<ggml_moe_pool_ring *>(ggml_moe_pool_ring_at(chan, ring));
        rw->wait_ns = wait_ns;
    }

    if (weighted) {
        // the split fast path covers at most BLOCK_SIZE * COLS_PER_THREAD columns per CTA; wider column
        // ranges (very wide d, where nys is capped at 8) take the strided loop below instead
        if (nys > 1 && k <= 16 && cols <= CUDA_MOE_BLOCK_SIZE*CUDA_MOE_WAIT_COLS_PER_THREAD) {
            const float * rowp[16];
            float         wsh[16];
            for (int j = 0; j < k; ++j) {
                const int s = moe_i32_2d((const char *) slot, j, tt, slot_nb0, slot_nb1);
                wsh[j] = w[j + tt*k];
                if (s >= 0) {
                    rowp[j] = ex + (size_t) j*d + (size_t) tt*k*d;
                } else if (loopback && rows != NULL) {
                    rowp[j] = rows + (size_t) j*d + (size_t) tt*k*d;
                } else if (chan != NULL && !timed_out) {
                    // y rows are indexed by entry (j + tt*k): one expert may serve several tokens of the ring
                    rowp[j] = ggml_moe_pool_y_at(chan, n_rings, t_max, d, ring, (uint32_t) (j + tt*k));
                } else {
                    rowp[j] = NULL;
                }
            }
            constexpr int cps = CUDA_MOE_WAIT_COLS_PER_THREAD;
            float acc[cps] = {0.0f};
            float v[16][cps];
            const int c0 = c_lo + tid;
#pragma unroll
            for (int q = 0; q < cps; ++q) {
                const int c = c0 + q*CUDA_MOE_BLOCK_SIZE;
                const bool ok = c < c_hi;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    v[j][q] = (j < k && ok && rowp[j] != NULL) ? rowp[j][c] : 0.0f;
                }
            }
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j < k) {
#pragma unroll
                    for (int q = 0; q < cps; ++q) {
                        acc[q] = acc[q] + wsh[j]*v[j][q];
                    }
                }
            }
#pragma unroll
            for (int q = 0; q < cps; ++q) {
                const int c = c0 + q*CUDA_MOE_BLOCK_SIZE;
                if (c < c_hi) {
                    dst[c + (size_t) tt*d] = acc[q];
                }
            }
            return;
        }
        for (int c = c_lo + tid; c < c_hi; c += CUDA_MOE_BLOCK_SIZE) {
            float acc = 0.0f;
            for (int j = 0; j < k; j++) {
                const float weight = w[j + tt*k];
                const float * row = NULL;
                if (moe_i32_2d((const char *) slot, j, tt, slot_nb0, slot_nb1) >= 0) {
                    row = ex + (size_t) j*d + (size_t) tt*k*d;
                } else if (loopback && rows != NULL) {
                    row = rows + (size_t) j*d + (size_t) tt*k*d;
                } else if (chan != NULL && !timed_out) {
                    row = ggml_moe_pool_y_at(chan, n_rings, t_max, d, ring, (uint32_t) (j + tt*k));
                }
                acc = acc + weight*(row != NULL ? row[c] : 0.0f);
            }
            dst[c + (size_t) tt*d] = acc;
        }
    } else {
        const int64_t n = (int64_t) k*d;
        for (int64_t i = tid; i < n; i += CUDA_MOE_BLOCK_SIZE) {
            const int c = i%d;
            const int j = i/d;
            const int s = moe_i32_2d((const char *) slot, j, tt, slot_nb0, slot_nb1);
            const float * row = NULL;
            if (s >= 0) {
                row = ex + (size_t) j*d + (size_t) tt*k*d;
            } else if (loopback && rows != NULL) {
                row = rows + (size_t) j*d + (size_t) tt*k*d;
            } else if (chan != NULL && !timed_out) {
                row = ggml_moe_pool_y_at(chan, n_rings, t_max, d, ring, (uint32_t) (j + tt*k));
            }
            dst[i + (size_t) tt*k*d] = row != NULL ? row[c] : 0.0f;
        }
    }
}

static __global__ void tt_moe_route_count(
        const int32_t * GGML_CUDA_RESTRICT sel,
        int32_t       * GGML_CUDA_RESTRICT cnt,
        int32_t       * GGML_CUDA_RESTRICT dst,
        const size_t   sel_nb0,
        const size_t   sel_nb1,
        const int64_t  n,
        const int      k,
        const int      layer,
        const int      n_expert) {

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        dst[0] = 0;
    }

    for (int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x; i < n;
         i += (int64_t) blockDim.x*gridDim.x) {
        const int tt = i/k;
        const int j  = i%k;
        const int e  = moe_i32_2d((const char *) sel, j, tt, sel_nb0, sel_nb1);
        if (e >= 0 && e < n_expert) {
            atomicAdd(cnt + (size_t) layer*n_expert + e, 1);
        }
    }
}

bool ggml_cuda_tt_moe_route_publish_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_MOE_ROUTE_PUBLISH)) {
        return false;
    }

    const ggml_tensor * sel     = op->src[0];
    const ggml_tensor * x       = op->src[1];
    const ggml_tensor * res_row = op->src[2];
    const ggml_tensor * res_all = op->src[3];

    if (op->type != GGML_TYPE_I32 || sel->type != GGML_TYPE_I32 ||
        x->type != GGML_TYPE_F32 || res_row->type != GGML_TYPE_I32 ||
        (res_all != NULL && res_all->type != GGML_TYPE_I32)) {
        return false;
    }
    if (sel->ne[2] != 1 || sel->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->ne[1] != sel->ne[1] || op->ne[0] != sel->ne[0] || op->ne[1] != sel->ne[1]) {
        return false;
    }
    if ((uint64_t) sel->ne[0]*sel->ne[1] > GGML_MOE_POOL_MAX_IDS) {
        return false;
    }
    if (!ggml_is_contiguous(x) || !ggml_is_contiguous(res_row) ||
        (res_all != NULL && !ggml_is_contiguous(res_all)) || !ggml_is_contiguous(op)) {
        return false;
    }

    const uint32_t flags = (uint32_t) ggml_tt_get_param_i32(op, GGML_TT_PARAM_MOE_FLAGS);
    const uint32_t t_max = (uint32_t) ggml_tt_get_param_i32(op, GGML_TT_PARAM_MOE_T_MAX);
    if (ggml_moe_pool_get_chan(op) == NULL && (flags & GGML_MOE_PUBLISH_WRITE_X) != 0) {
        return false;
    }
    if (t_max < sel->ne[1]) {
        return false;
    }
    return true;
}

void ggml_cuda_tt_moe_route_publish(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * sel     = dst->src[0];
    const ggml_tensor * x       = dst->src[1];
    const ggml_tensor * res_row = dst->src[2];
    const ggml_tensor * res_all = dst->src[3];

    const int k = (int) sel->ne[0];
    const int t = (int) sel->ne[1];
    const int d = (int) x->ne[0];

    moe_launch(
        tt_moe_route_publish, dim3(1), dim3(CUDA_MOE_BLOCK_SIZE), ctx.stream(),
        (const int32_t *) sel->data,
        (const float *) x->data,
        (int32_t *) res_row->data,
        res_all ? (int32_t *) res_all->data : nullptr,
        (int32_t *) dst->data,
        (uint8_t *) (uintptr_t) ggml_moe_pool_get_chan(dst),
        k, t, d,
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_RING),
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_LAYER),
        (unsigned) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_FLAGS),
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_T_MAX),
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_N_RINGS),
        sel->nb[0], sel->nb[1],
        res_row->ne[0],
        res_all ? res_all->ne[0] : 0);
}

bool ggml_cuda_tt_moe_wait_combine_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_MOE_WAIT_COMBINE)) {
        return false;
    }

    const ggml_tensor * ex   = op->src[0];
    const ggml_tensor * slot = op->src[1];
    const ggml_tensor * w    = op->src[2];
    const ggml_tensor * rows = op->src[3];

    if (op->type != GGML_TYPE_F32 || ex->type != GGML_TYPE_F32 || slot->type != GGML_TYPE_I32 ||
        (w != NULL && w->type != GGML_TYPE_F32) || (rows != NULL && rows->type != GGML_TYPE_F32)) {
        return false;
    }
    if (ex->ne[2] != slot->ne[1] || ex->ne[3] != 1 || slot->ne[2] != 1 || slot->ne[3] != 1) {
        return false;
    }
    if (w != NULL && (w->ne[0] != slot->ne[0] || w->ne[1] != slot->ne[1])) {
        return false;
    }
    if (rows != NULL && (rows->ne[0] != ex->ne[0] || rows->ne[1] != ex->ne[1] || rows->ne[2] != ex->ne[2])) {
        return false;
    }
    if (!ggml_is_contiguous(ex) || !ggml_is_contiguous(op) ||
        (w != NULL && !ggml_is_contiguous(w)) || (rows != NULL && !ggml_is_contiguous(rows))) {
        return false;
    }

    const uint32_t flags = (uint32_t) ggml_tt_get_param_i32(op, GGML_TT_PARAM_MOE_FLAGS);
    if (((flags & GGML_MOE_WAIT_WEIGHTED) != 0) != (w != NULL)) {
        return false;
    }
    if (op->ne[0] != ex->ne[0] || op->ne[1] != ((flags & GGML_MOE_WAIT_WEIGHTED) ? 1 : ex->ne[1]) ||
        op->ne[2] != ex->ne[2]) {
        return false;
    }
    return true;
}

void ggml_cuda_tt_moe_wait_combine(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ex   = dst->src[0];
    const ggml_tensor * slot = dst->src[1];
    const ggml_tensor * w    = dst->src[2];
    const ggml_tensor * rows = dst->src[3];

    const int t = (int) slot->ne[1];

    // S-73 P2g: split the columns of a token over several CTAs when there are few tokens
    // (T=1..3 decode windows), so the combine does not sit on one SM behind its load latency.
    int nys = 1;
    if (w != nullptr && moe_wait_split() > 0) {
        const int d = (int) ex->ne[0];
        // one CTA of the split path covers BLOCK_SIZE * COLS_PER_THREAD columns: nys must stay >= ceil(d / that)
        // or the columns past c_lo + 512 are never computed (T = 17..32 windows left 171..1536 garbage columns
        // per token; keelson S-73 P3f found this with 19-row prompts through the doorbell path).
        const int nys_min = (d + CUDA_MOE_BLOCK_SIZE*CUDA_MOE_WAIT_COLS_PER_THREAD - 1) / (CUDA_MOE_BLOCK_SIZE*CUDA_MOE_WAIT_COLS_PER_THREAD);
        nys = nys_min;
        if (nys > 8) nys = 8;
        if (t*nys > 64) nys = std::max(std::min(nys_min, 8), 64 / t);
    }

    moe_launch(
        tt_moe_wait_combine, dim3(t, nys), dim3(CUDA_MOE_BLOCK_SIZE), ctx.stream(),
        (const float *) ex->data,
        (const int32_t *) slot->data,
        w ? (const float *) w->data : nullptr,
        rows ? (const float *) rows->data : nullptr,
        (const uint8_t *) (uintptr_t) ggml_moe_pool_get_chan(dst),
        (float *) dst->data,
        (int) ex->ne[0], (int) slot->ne[0], t,
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_RING),
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_WAIT_LAYER),
        (unsigned) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_FLAGS),
        (unsigned) ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_TIMEOUT),
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_T_MAX),
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_N_RINGS),
        slot->nb[0], slot->nb[1],
        moe_wait_slotwait());
}

bool ggml_cuda_tt_moe_route_count_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_MOE_ROUTE_COUNT)) {
        return false;
    }

    const ggml_tensor * sel = op->src[0];
    const ggml_tensor * cnt = op->src[1];
    return op->type == GGML_TYPE_I32 && sel->type == GGML_TYPE_I32 && cnt->type == GGML_TYPE_I32 &&
        ggml_is_contiguous(cnt) && op->ne[0] == 1 && op->ne[1] == 1 && op->ne[2] == 1 && op->ne[3] == 1;
}

void ggml_cuda_tt_moe_route_count(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * sel = dst->src[0];
    const ggml_tensor * cnt = dst->src[1];

    const int64_t n = ggml_nelements(sel);
    const int64_t blocks = (n + CUDA_MOE_BLOCK_SIZE - 1)/CUDA_MOE_BLOCK_SIZE;

    moe_launch(
        tt_moe_route_count, dim3(blocks), dim3(CUDA_MOE_BLOCK_SIZE), ctx.stream(),
        (const int32_t *) sel->data,
        (int32_t *) cnt->data,
        (int32_t *) dst->data,
        sel->nb[0], sel->nb[1],
        n,
        (int) sel->ne[0],
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_LAYER),
        ggml_tt_get_param_i32(dst, GGML_TT_PARAM_MOE_N_EXPERT));
}
