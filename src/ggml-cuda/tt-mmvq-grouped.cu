#include "tt-mmvq-grouped.cuh"
#include "quantize-types.cuh"
#include "common-arch.cuh"

#include "mmvq.cuh"
#include "unary.cuh"
#include "vecdotq.cuh"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <atomic>

// Keelson S-64 K10b: the expert-grouped MMVQ kernel for MUL_MAT_ID with
// 2 <= T <= 8 tokens (private-ops.md §3.1). The semantics are the ones of
// MUL_MAT_ID (a slot whose id is -1 is skipped, its dst row is zeroed by
// tt_mmid_zero_skipped_slots), it replaces the per-slot MoE kernel
// (mul_mat_vec_q_moe in mmvq.cu) when the weights are NVFP4 / Q4_K / Q8_0 / IQ4_XS.
//
// The grid is (row blocks, min(n_expert, k*T) [+1 with the shared expert]). Every
// block sorts the k*T slots by expert in shared memory and takes the group
// blockIdx.y (blocks past the number of distinct experts exit). A warp holds
// one output row and walks K in the step of the single-warp MoE kernel; the
// weight block it reads is dotted with the activations of every slot of the
// group, so the weights of an expert are read once per row instead of once
// per slot.
//
// T invariance (S-64 §6): the single-token MMVQ kernel (ncols_dst == 1) splits
// K over TT_MMID_GROUPED_NWARPS_T1 warps, thread tid = 32*w + x takes the
// blocks kbx = x/(qi/vdr) + w*W + NW*W*i (W = vdr*32/qi, i = the iteration) in
// that order, the partial sums are added warp by warp (0 + 1 + 2 + 3, per
// lane) and reduced over the lanes by warp_reduce_sum. With (qi/vdr) | 32 the
// blocks of warp w are the sub-sequence n = w + NW*i of n = 0.. of the
// sequence kbx = x/(qi/vdr) + W*n that one warp walks in the MoE kernel. So
// the warp keeps NW accumulators, adds block n to accumulator n % NW, sums
// the accumulators in warp order and reduces the lanes: every (token, expert,
// row) is summed in exactly the order of the T == 1 kernel, a window gives
// the same result bitwise as the tokens run one by one.
//
// A slot is s = j + tok*k (j = the slot in the token, tok = the token) as in
// the dst tensor; the ids rows may be strided wider than k (an ids view),
// the table build accounts for it. The slots of a group are processed in
// chunks (a group has up to 64 slots), the K loop runs once per chunk and
// the re-read weight blocks stay in L1.

#define TT_MMID_GROUPED_MAX_SLOTS 64
#define TT_MMID_GROUPED_CHUNK     2
// the block: one row per warp, the rows share the slot table of the block
#define TT_MMID_GROUPED_NWARPS    4
// two rows per warp: the same weight block is dotted for both rows, matching the
// row reuse of the MoE kernel while the slot table is shared by 8 rows per block.
// Keelson S-73: rows per warp and warps per block are template parameters (the
// K -> warp mapping and the sum order below do not depend on them), the launch
// picks a wider block for short rows, see tt_mmid_grouped_shape.
#define TT_MMID_GROUPED_ROWS      2
// calc_nwarps(type, ncols_dst = 1, MMVQ_PARAMETERS_GENERIC): the single-token
// kernel the sum order is taken from. The grouped kernel only dispatches on
// the GENERIC table (see ggml_cuda_tt_mmid_grouped_ok); the T-invariance test
// in test-backend-ops pins this.
#define TT_MMID_GROUPED_NWARPS_T1 4

namespace tt_mmid_grouped {

typedef float (*vec_dot_t)(const void * __restrict__ vbq, const block_q8_1 * __restrict__ bq8_1, const int & kbx, const int & iqs);

static constexpr __device__ vec_dot_t get_vec_dot(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q8_0:  return vec_dot_q8_0_q8_1;
        case GGML_TYPE_Q4_K:  return vec_dot_q4_K_q8_1;
        case GGML_TYPE_NVFP4: return vec_dot_nvfp4_q8_1;
        // Keelson S-65: IQ4_XS (qi = 32, vdr = 4 ⇒ qi/vdr = 8 | 32, 4 warps at T = 1 like Q4_K)
        case GGML_TYPE_IQ4_XS: return vec_dot_iq4_xs_q8_1;
        default:              return nullptr;
    }
}

// Build the expert -> slot table once. Without it every row block repeats the
// shared-memory sort and serial scan, which dominates the kernel for short K.
static __global__ void tt_mmvq_moe_grouped_table(
        const int32_t * __restrict__ ids_ptr, uint32_t * __restrict__ table_ptr,
        const uint32_t ncols_dst, const uint32_t ids_k, const uint32_t ids_stride) {
    const int tid    = 32*threadIdx.y + threadIdx.x;
    const int nslots = ids_k*ncols_dst;

    ggml_cuda_pdl_sync();

    __shared__ uint32_t sh_key[TT_MMID_GROUPED_MAX_SLOTS];
    if (tid < TT_MMID_GROUPED_MAX_SLOTS) {
        // the main kernel prefetches the whole table before it checks the group id
        table_ptr[1 + TT_MMID_GROUPED_MAX_SLOTS + tid] = 0;
        table_ptr[1 + 2*TT_MMID_GROUPED_MAX_SLOTS + tid] = 0;
        const int32_t e = tid < (int) nslots ?
            ids_ptr[tid + (tid / (int) ids_k)*((int) ids_stride - (int) ids_k)] : -1;
        sh_key[tid] = e >= 0 ? ((uint32_t) e << 6) | tid : 0xffffffffu;
    }
    __syncthreads();

    int npow2 = 2;
    while (npow2 < nslots) {
        npow2 <<= 1;
    }
    for (int k = 2; k <= npow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            if (tid < npow2) {
                const int l = tid ^ j;
                if (l > tid) {
                    const uint32_t a = sh_key[tid];
                    const uint32_t b = sh_key[l];
                    const bool asc = (tid & k) == 0;
                    if ((a > b) == asc) {
                        sh_key[tid] = b;
                        sh_key[l]   = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        int g = 0;
        for (int s = 0; s < nslots && sh_key[s] != 0xffffffffu; ) {
            const uint32_t e = sh_key[s] >> 6;
            int c = 0;
            table_ptr[1 + TT_MMID_GROUPED_MAX_SLOTS + g] = s;
            while (s < nslots && (sh_key[s] >> 6) == e) {
                s++;
                c++;
            }
            table_ptr[1 + 2*TT_MMID_GROUPED_MAX_SLOTS + g] = c;
            g++;
        }
        table_ptr[0] = g;
    }

    if (tid < TT_MMID_GROUPED_MAX_SLOTS) {
        table_ptr[1 + tid] = sh_key[tid];
    }
    ggml_cuda_pdl_lc();
}

// Keelson S-73 P2h: minimum resident blocks per SM (__launch_bounds__ second argument) = a register cap
// 65536 / (32*NWARPS*MINB). The kernel compiled to 126 registers (tmp[nw][nchunk][ROWS] + the gate twin) ⇒ 4 blocks
// per SM, 25 % occupancy; on short rows (down projection, K = 512: 4 K iterations per warp) the per-block prologue
// (PDL wait + table load + barrier) is then exposed in every wave: 225 GB/s against 420 GB/s for gate/up in the
// same layer (nsys, Qwen4-35B-A3B NVFP4, T = 2, RTX 5060 Ti). TT_MMID_GROUPED_MINB overrides the default (see the
// launch), 0/1 = off.
template <int MINB>
static constexpr int tt_mmid_grouped_minb_cap() { return MINB < 1 ? 1 : (MINB > 8 ? 8 : MINB); }

template <ggml_type type, bool has_fusion, bool has_gate, int ROWS, int NWARPS, int MINB = 1>
static __global__ __launch_bounds__(32*NWARPS, tt_mmid_grouped_minb_cap<MINB>()) void tt_mmvq_moe_grouped(
        const uint32_t * table_ptr, const void * vx_ptr, const void * vy_ptr,
        const ggml_cuda_mm_fusion_args_device fusion, float * dst_ptr,
        const uint32_t ncols_x, const uint3 nchannels_y, const uint32_t nrows_x, const uint32_t stride_row_x, const uint32_t stride_col_y,
        const uint32_t stride_channel_x, const uint32_t stride_channel_y, const uint32_t stride_channel_dst,
        const uint32_t ncols_dst, const uint32_t ids_k, const uint32_t ids_stride) {
    constexpr int qk  = ggml_cuda_type_traits<type>::qk;
    constexpr int qi  = ggml_cuda_type_traits<type>::qi;
    constexpr int vdr = get_vdr_mmvq(type);
    constexpr vec_dot_t vec_dot = get_vec_dot(type);
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nw   = TT_MMID_GROUPED_NWARPS_T1;
    constexpr int nchunk = TT_MMID_GROUPED_CHUNK;
    // the K step of one warp, the same as the single-token kernel
    static_assert(warp_size % (qi/vdr) == 0, "the T = 1 warp mapping must decompose into the lanes");
    constexpr int step = vdr*warp_size/qi;

    const int tid    = warp_size*threadIdx.y + threadIdx.x;
    ggml_cuda_pdl_sync();

    __shared__ uint32_t sh_key[TT_MMID_GROUPED_MAX_SLOTS];
    __shared__ int sh_goff[TT_MMID_GROUPED_MAX_SLOTS];
    __shared__ int sh_gcnt[TT_MMID_GROUPED_MAX_SLOTS];
    __shared__ int sh_ngroups;

    if (tid < TT_MMID_GROUPED_MAX_SLOTS) {
        sh_key[tid] = table_ptr[1 + tid];
        sh_goff[tid] = table_ptr[1 + TT_MMID_GROUPED_MAX_SLOTS + tid];
        sh_gcnt[tid] = table_ptr[1 + 2*TT_MMID_GROUPED_MAX_SLOTS + tid];
    }
    if (tid == 0) {
        sh_ngroups = table_ptr[0];
    }
    __syncthreads();

    // the last group is the shared expert: every token, no ids lookup
    const bool shared_expert = has_fusion && fusion.shared_up != nullptr && blockIdx.y == gridDim.y - 1;

    const void * GGML_CUDA_RESTRICT vx = vx_ptr;
    float * GGML_CUDA_RESTRICT dst = dst_ptr;
    int       expert = 0;
    int       n_g    = 0;
    int       off    = 0;

    if (shared_expert) {
        vx  = fusion.shared_up;
        dst = (float *) fusion.shared_dst; // the grouped path is F32 only
        n_g = ncols_dst;
    } else {
        if (blockIdx.y >= sh_ngroups) {
            return;
        }
        off    = sh_goff[blockIdx.y];
        n_g    = sh_gcnt[blockIdx.y];
        expert = sh_key[off] >> 6;
    }

    // past this point the warps run on their own (no more block-wide barriers)
    const int row0 = (NWARPS*ROWS)*blockIdx.x + ROWS*threadIdx.y;
    if (row0 >= (int) nrows_x) {
        return;
    }

    constexpr bool use_gate = has_gate;
    bool use_bias = false;
    bool use_gate_bias = false;
    bool use_scale = false;
    bool use_gate_scale = false;
    [[maybe_unused]] const void * vgate = nullptr;
    const float * x_bias = nullptr;
    const float * gate_bias = nullptr;
    const float * x_scale = nullptr;
    const float * gate_scale = nullptr;
    [[maybe_unused]] ggml_glu_op active_glu = GGML_GLU_OP_SWIGLU;
    [[maybe_unused]] float glu_limit = 0.0f;

    if constexpr (has_gate) {
        vgate = shared_expert ? fusion.shared_gate : fusion.gate;
    }

    if constexpr (has_fusion) {
        use_bias      = fusion.x_bias    != nullptr;
        use_gate_bias = fusion.gate_bias != nullptr && use_gate;
        x_bias        = (const float *) fusion.x_bias;
        gate_bias     = (const float *) fusion.gate_bias;
        active_glu    = fusion.glu_op;
        glu_limit     = fusion.glu_limit;
        if constexpr (type == GGML_TYPE_NVFP4) {
            use_scale      = fusion.x_scale    != nullptr;
            use_gate_scale = fusion.gate_scale != nullptr && use_gate;
            x_scale        = (const float *) fusion.x_scale;
            gate_scale     = (const float *) fusion.gate_scale;
        }
    }

    int kbx_offset[ROWS];
    bool row_valid[ROWS];
#pragma unroll
    for (int r = 0; r < ROWS; r++) {
        row_valid[r] = row0 + r < (int) nrows_x;
        kbx_offset[r] = expert*stride_channel_x + (row0 + r)*stride_row_x;
    }
    const int kbx_lane   = threadIdx.x / (qi/vdr);
    const int kqs        = vdr * (threadIdx.x % (qi/vdr));
    const int blocks_per_row_x = ncols_x / qk;

    for (int c0 = 0; c0 < n_g; c0 += nchunk) {
        const int ns = nchunk < n_g - c0 ? nchunk : n_g - c0;

        // the y rows of this chunk of slots: slot s = j + tok*k with j = s % k
        const block_q8_1 * y[nchunk];
#pragma unroll
        for (int c = 0; c < nchunk; c++) {
            if (shared_expert) {
                y[c] = (const block_q8_1 *) vy_ptr + (c0 + c)*stride_col_y;
            } else {
                const int s   = sh_key[off + c0 + c] & 63;
                const int j   = s % (int) ids_k;
                const int tok = s / (int) ids_k;
                y[c] = (const block_q8_1 *) vy_ptr + fastmodulo(j, nchannels_y)*stride_channel_y + tok*stride_col_y;
            }
        }

        // the partial sums of the nw warps of the T == 1 kernel, per slot
        float tmp[nw][nchunk][ROWS] = {};
        [[maybe_unused]] float tmp_gate[has_gate ? nw : 1][has_gate ? nchunk : 1][has_gate ? ROWS : 1] = {};

        // block n belongs to the warp n % nw of the T == 1 kernel: the loop is
        // unrolled by nw so that the accumulator index is a constant
        for (int n0 = 0; kbx_lane + step*n0 < blocks_per_row_x; n0 += nw) {
#pragma unroll
            for (int w = 0; w < nw; w++) {
                const int n = n0 + w;
                if (kbx_lane + step*n < blocks_per_row_x) {
                    const int kbx = kbx_lane + step*n;
                    const int kby = kbx * (qk/QK8_1);
#pragma unroll
#pragma unroll
                    for (int c = 0; c < nchunk; c++) {
                        if (c < ns) {
#pragma unroll
                            for (int r = 0; r < ROWS; r++) {
                                if (row_valid[r]) {
                                    tmp[w][c][r] += vec_dot(vx, y[c] + kby, kbx_offset[r] + kbx, kqs);
                                }
                            }
                            if constexpr (has_gate) {
                                if (use_gate) {
#pragma unroll
                                    for (int r = 0; r < ROWS; r++) {
                                        if (row_valid[r]) {
                                            tmp_gate[w][c][r] += vec_dot(vgate, y[c] + kby, kbx_offset[r] + kbx, kqs);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        // tt (private-ops.md §3.4 K2): the weight reads are done, let the next grid launch during the reduction.
        if (c0 + nchunk >= n_g) {
            ggml_cuda_pdl_lc();
        }

#pragma unroll
        for (int c = 0; c < nchunk; c++) {
            if (c < ns) {
                // the partial sums warp by warp, as the T == 1 kernel adds them
                float acc[ROWS] = {};
                [[maybe_unused]] float acc_gate[ROWS] = {};
#pragma unroll
                for (int r = 0; r < ROWS; r++) {
                    acc[r] = tmp[0][c][r];
                    if constexpr (has_gate) {
                        acc_gate[r] = tmp_gate[0][c][r];
                    }
                }
#pragma unroll
                for (int w = 1; w < nw; w++) {
                    for (int r = 0; r < ROWS; r++) {
                        acc[r] += tmp[w][c][r];
                    }
                    if constexpr (has_gate) {
                        if (use_gate) {
                            for (int r = 0; r < ROWS; r++) {
                                acc_gate[r] += tmp_gate[w][c][r];
                            }
                        }
                    }
                }

                // the lane reduction of the T == 1 kernel, every lane takes part
                for (int r = 0; r < ROWS; r++) {
                    acc[r] = warp_reduce_sum<warp_size, true>(acc[r]);
                }
                if constexpr (has_gate) {
                    if (use_gate) {
                        for (int r = 0; r < ROWS; r++) {
                            acc_gate[r] = warp_reduce_sum<warp_size, true>(acc_gate[r]);
                        }
                    }
                }

                if (threadIdx.x == 0) {
                    for (int r = 0; r < ROWS; r++) {
                        if (!row_valid[r]) {
                            continue;
                        }
                        float result = acc[r];
                        if constexpr (has_fusion) {
                            if constexpr (type == GGML_TYPE_NVFP4) {
                                if (use_scale) {
                                    result *= x_scale[expert];
                                }
                            }
                            if (use_bias) {
                                result += x_bias[expert*stride_channel_dst + row0 + r];
                            }
                            if constexpr (use_gate) {
                                float gate_value = acc_gate[r];
                                if constexpr (type == GGML_TYPE_NVFP4) {
                                    if (use_gate_scale) {
                                        gate_value *= gate_scale[expert];
                                    }
                                }
                                if (use_gate_bias) {
                                    gate_value += gate_bias[expert*stride_channel_dst + row0 + r];
                                }
                                switch (active_glu) {
                                    case GGML_GLU_OP_SWIGLU:
                                        result *= ggml_cuda_op_silu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_GEGLU:
                                        result *= ggml_cuda_op_gelu_single(gate_value);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_OAI:
                                        result = ggml_cuda_op_swiglu_oai_single(gate_value, result);
                                        break;
                                    case GGML_GLU_OP_SWIGLU_CLAMP:
                                        result = ggml_cuda_op_swiglu_clamp_single(gate_value, result, glu_limit);
                                        break;
                                    default:
                                        result = result * gate_value;
                                        break;
                                }
                            }
                        }
                        if (shared_expert) {
                            dst[(c0 + c)*fusion.shared_stride_col_dst + row0 + r] = result;
                        } else {
                            const int s = sh_key[off + c0 + c] & 63;
                            dst[s*stride_channel_dst + row0 + r] = result;
                        }
                    }
                }
            }
        }
    }
}

// Keelson S-73: the block shape for a weight of ncols_x columns. The (2, 4) block carries 8 rows = 1 KB at K = 512
// (NVFP4): the down projection of the routed experts ran at 238 GB/s against 437 GB/s for gate/up (K = 2048) in the
// same layer on RTX 5060 Ti. Short rows take 4 rows per warp (16 rows = 2 KB per block): the same weight block is
// dotted for 4 rows, the per-block prologue (table load + barrier) is paid half as often. Measured on 5060 Ti,
// Qwen4-35B-A3B NVFP4 layer2 (prose / chat / JSON tok/s, a and b rounds agree):
//   (2,4) 122.7 / 149.6 / 237.1   (4,2) 122.6 / 149.5 / 236.9   (4,4) 123.6 / 151.1 / 241.0  <- taken
//   (4,5) 122.6 / 149.6 / 237.5   (4,6) 120.4 / 146.4 / 229.8   (4,8) 123.0 / 150.2 / 238.9
//   (2,8) 119.2 / 144.0 / 227.0   8 rows per warp: 117.3–117.9 / 142.4–143.4 / 222–226 (register bound)
// TT_MMID_GROUPED_SHAPE = rows*100 + warps overrides the short-row choice.
struct tt_mmid_grouped_shape_t { int rows; int nwarps; };

static tt_mmid_grouped_shape_t tt_mmid_grouped_shape(const int ncols_x, const ggml_type type) {
    static const int env = [] {
        const char * e = getenv("TT_MMID_GROUPED_SHAPE");
        return e ? atoi(e) : 0;
    }();
    const int64_t bytes_per_row = int64_t(ncols_x) * ggml_type_size(type) / ggml_blck_size(type);
    // 2 rows of a long weight are >= 2 KB (K = 2048 at 4.5 bit): keep the tuned block
    if (2 * bytes_per_row >= 2048) {
        return { 2, 4 };
    }
    if (env >= 101) {
        return { env / 100, env % 100 };
    }
    return { 4, 4 };
}

template <ggml_type type, bool has_fusion, bool has_gate, int ROWS, int NWARPS, int MINB>
static void tt_mmvq_moe_grouped_launch(
        ggml_cuda_pool & pool, const int warp_size, cudaStream_t stream,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nchannels_y, const int nrows_x,
        const int stride_row_x, const int stride_col_y,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int ncols_dst, const int ids_k, const int ids_stride, const int n_expert) {
    const int64_t nslots   = (int64_t) ids_k*ncols_dst;
    const int64_t n_groups = std::min<int64_t>(n_expert, nslots) + (fusion.shared_up != nullptr);

    const dim3 block_nums((nrows_x + NWARPS*ROWS - 1) / (NWARPS*ROWS), (unsigned) n_groups, 1);
    const dim3 block_dims(warp_size, NWARPS, 1);
    ggml_cuda_pool_alloc<uint32_t> table(pool, 1 + 3*TT_MMID_GROUPED_MAX_SLOTS);
    const dim3 table_block_dims(warp_size, 2, 1);
    const ggml_cuda_kernel_launch_params table_params =
        ggml_cuda_kernel_launch_params(dim3(1, 1, 1), table_block_dims, 0, stream);
    ggml_cuda_kernel_launch(tt_mmvq_moe_grouped_table, table_params, ids, table.get(), ncols_dst, ids_k, ids_stride);

    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, stream);
    ggml_cuda_kernel_launch(tt_mmvq_moe_grouped<type, has_fusion, has_gate, ROWS, NWARPS, MINB>, launch_params,
        table.get(), vx, vy, fusion, dst, ncols_x, init_fastdiv_values(nchannels_y), nrows_x, stride_row_x, stride_col_y,
        stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride);
}

} // namespace tt_mmid_grouped

// A slot whose id is -1 selects no expert: the grouped kernel does not visit it,
// so its dst row has to be zeroed here (the same semantics as the upstream
// MUL_MAT_ID paths, which zero the skipped rows in the kernels themselves).
namespace tt_mmid_grouped {

static __global__ void tt_mmid_zero_skipped_slots(
        float * __restrict__ dst, const int32_t * __restrict__ ids,
        const int nrows_dst, const int64_t stride_channel_dst,
        const int ids_k, const int ids_stride) {
    const int slot = blockIdx.x;
    const int j    = slot % ids_k;
    const int tok  = slot / ids_k;

    if (ids[tok*ids_stride + j] >= 0) {
        return;
    }
    for (int r = threadIdx.x; r < nrows_dst; r += blockDim.x) {
        dst[slot*stride_channel_dst + r] = 0.0f;
    }
}

} // namespace tt_mmid_grouped

template <ggml_type type>
static void tt_mmvq_moe_grouped_launch(
        ggml_cuda_pool & pool, cudaStream_t stream, const int warp_size,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nchannels_y, const int nrows_x,
        const int stride_row_x, const int stride_col_y,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int ncols_dst, const int ids_k, const int ids_stride, const int n_expert) {
    const bool has_fusion = fusion.gate != nullptr || fusion.x_bias != nullptr || fusion.gate_bias != nullptr ||
                            fusion.x_scale != nullptr || fusion.gate_scale != nullptr;
    const bool has_gate = fusion.gate != nullptr;

    // TT_MMID_GROUPED_MINB (P2h): 0/1 = off; 2..4 => cap 128 regs (no-op for this kernel); 5..6 => 85; 7+ => 64
    //   (8 resident blocks per SM). Only the two default block shapes get the extra instantiations.
    //   Default: 8 for NVFP4 (measured, see P2h in keelson tasks/S-73.md), off for the other types.
    //   Qwen4-35B-A3B NVFP4, RTX 5060 Ti, T = 2 window: down 37.3 -> 29.5 us/layer (225 -> 285 GB/s), gate/up unchanged;
    //   T = 3: down 51.9 -> 40.6 us. 512-token prose e2e 89.7 -> 92.8 tok/s (same token path).
    static const int env_minb = [] {
        const char * e = getenv("TT_MMID_GROUPED_MINB");
        return e ? atoi(e) : 0;
    }();
    const int minb_env = env_minb ? env_minb : (type == GGML_TYPE_NVFP4 ? 8 : 0);
    const auto run = [&](auto rows_tag, auto nwarps_tag, auto minb_tag) {
        constexpr int R = decltype(rows_tag)::value;
        constexpr int W = decltype(nwarps_tag)::value;
        constexpr int M = decltype(minb_tag)::value;
        if (has_fusion) {
            if (has_gate) {
                tt_mmid_grouped::tt_mmvq_moe_grouped_launch<type, true, true, R, W, M>(pool, warp_size, stream,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride, n_expert);
            } else {
                tt_mmid_grouped::tt_mmvq_moe_grouped_launch<type, true, false, R, W, M>(pool, warp_size, stream,
                    vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
                    stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride, n_expert);
            }
        } else {
            tt_mmid_grouped::tt_mmvq_moe_grouped_launch<type, false, false, R, W, M>(pool, warp_size, stream,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride, n_expert);
        }
    };
    // the default block shapes with the P2h register cap selected by TT_MMID_GROUPED_MINB
    const auto run_tuned = [&](auto rows_tag, auto nwarps_tag) {
        constexpr int R = decltype(rows_tag)::value;
        constexpr int W = decltype(nwarps_tag)::value;
        if (minb_env <= 1) {
            run(rows_tag, nwarps_tag, std::integral_constant<int, 1>{});
        } else if (minb_env <= 4) {
            run(rows_tag, nwarps_tag, std::integral_constant<int, 4>{});
        } else if (minb_env <= 6) {
            run(rows_tag, nwarps_tag, std::integral_constant<int, 6>{});
        } else {
            run(rows_tag, nwarps_tag, std::integral_constant<int, 8>{});
        }
    };

    const tt_mmid_grouped::tt_mmid_grouped_shape_t shape = tt_mmid_grouped::tt_mmid_grouped_shape(ncols_x, type);
    switch (shape.rows*100 + shape.nwarps) {
        case 204:  run_tuned(std::integral_constant<int, 2>{},  std::integral_constant<int, 4>{});  break;
        case 404:  run_tuned(std::integral_constant<int, 4>{},  std::integral_constant<int, 4>{});  break;
        case 804:  run(std::integral_constant<int, 8>{},  std::integral_constant<int, 4>{},  std::integral_constant<int, 1>{});  break;
        case 1604: run(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{},  std::integral_constant<int, 1>{});  break;
        case 408:  run(std::integral_constant<int, 4>{},  std::integral_constant<int, 8>{},  std::integral_constant<int, 1>{});  break;
        case 208:  run(std::integral_constant<int, 2>{},  std::integral_constant<int, 8>{},  std::integral_constant<int, 1>{});  break;
        case 405:  run(std::integral_constant<int, 4>{},  std::integral_constant<int, 5>{},  std::integral_constant<int, 1>{});  break;
        case 406:  run(std::integral_constant<int, 4>{},  std::integral_constant<int, 6>{},  std::integral_constant<int, 1>{});  break;
        default:   run(std::integral_constant<int, 2>{},  std::integral_constant<int, 4>{},  std::integral_constant<int, 1>{});  break;
    }
}

// the launch entry for the dispatch in ggml_cuda_mul_mat_vec_q (the plain
// MUL_MAT_ID branch of ggml_cuda_mul_mat_id and the fused gate/up entries of
// fusion.cu both go through it)
void ggml_cuda_tt_mmid_grouped_launch(
        ggml_cuda_pool & pool, cudaStream_t stream,
        const void * vx, const void * vy, const int32_t * ids, const ggml_cuda_mm_fusion_args_device & fusion, float * dst,
        const int ncols_x, const int nchannels_y, const int nrows_x,
        const int stride_row_x, const int stride_col_y,
        const int stride_channel_x, const int stride_channel_y, const int stride_channel_dst,
        const int ncols_dst, const int ids_k, const int ids_stride, const int n_expert, const ggml_type type, const int warp_size) {
    // the slots with an id of -1 are not visited by the grouped kernel: zero their dst rows
    {
        const int nslots = ids_k*ncols_dst;
        const dim3 zero_block_nums(nslots, 1, 1);
        const dim3 zero_block_dims(256, 1, 1);
        const ggml_cuda_kernel_launch_params zero_params = ggml_cuda_kernel_launch_params(zero_block_nums, zero_block_dims, 0, stream);
        ggml_cuda_kernel_launch(tt_mmid_grouped::tt_mmid_zero_skipped_slots, zero_params,
            dst, ids, nrows_x, stride_channel_dst, ids_k, ids_stride);
    }

    switch (type) {
        case GGML_TYPE_Q8_0:
            tt_mmvq_moe_grouped_launch<GGML_TYPE_Q8_0>(pool, stream, warp_size,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride, n_expert);
            break;
        case GGML_TYPE_Q4_K:
            tt_mmvq_moe_grouped_launch<GGML_TYPE_Q4_K>(pool, stream, warp_size,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride, n_expert);
            break;
        case GGML_TYPE_NVFP4:
            tt_mmvq_moe_grouped_launch<GGML_TYPE_NVFP4>(pool, stream, warp_size,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride, n_expert);
            break;
        case GGML_TYPE_IQ4_XS:
            tt_mmvq_moe_grouped_launch<GGML_TYPE_IQ4_XS>(pool, stream, warp_size,
                vx, vy, ids, fusion, dst, ncols_x, nchannels_y, nrows_x, stride_row_x, stride_col_y,
                stride_channel_x, stride_channel_y, stride_channel_dst, ncols_dst, ids_k, ids_stride, n_expert);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// Keelson S-72 K9: the grouped kernel is opt-in, but the host (sextant) needs to
// turn it off per graph, not per process: a batched verify window with
// moe_window_grouped=1 wants the true window-row batch path (one weight pass for
// the whole window), while everything else keeps the env default. Same pattern as
// the TINV runtime switches (mmvq.cu): an atomic process flag, -1 = not
// initialized / env default (GGML_CUDA_MMID_GROUPED).
namespace {

std::atomic<int> g_mmid_grouped{-1};

int ggml_cuda_mmid_grouped_state() {
    int s = g_mmid_grouped.load(std::memory_order_acquire);
    if (s < 0) {
        int expected = -1;
        if (g_mmid_grouped.compare_exchange_strong(expected, 0, std::memory_order_acq_rel)) {
            const char * env = getenv("GGML_CUDA_MMID_GROUPED");
            g_mmid_grouped.store(env != nullptr && env[0] != '0' ? 1 : 0, std::memory_order_release);
        }
        s = g_mmid_grouped.load(std::memory_order_acquire);
    }
    return s;
}

} // namespace

void ggml_cuda_set_mmid_grouped(int enabled) {
    // < 0 restores the env default (same contract as ggml_cuda_set_tinv).
    if (enabled < 0) {
        g_mmid_grouped.store(-1, std::memory_order_release);
        ggml_cuda_mmid_grouped_state();
        return;
    }
    g_mmid_grouped.store(enabled ? 1 : 0, std::memory_order_release);
}

int ggml_cuda_get_mmid_grouped(void) {
    return ggml_cuda_mmid_grouped_state();
}

bool ggml_cuda_tt_mmid_grouped_ok(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, const ggml_tensor * dst, const int cc) {
    // Keelson S-73 P8h: GGML_CUDA_MMID_GROUPED_DEBUG=1 prints why a MUL_MAT_ID did not take the grouped kernel
    // (once per distinct reason; the verifier window is the only caller that can pass the gate).
    static const int dbg = getenv("GGML_CUDA_MMID_GROUPED_DEBUG") != nullptr;
    static std::atomic<unsigned> printed{0};
    const auto no = [&](const char * why) {
        if (dbg && printed.load(std::memory_order_acquire) < 16 && printed.fetch_add(1) < 16) {
            fprintf(stderr, "[ggml-cuda] tt_mmid_grouped off: %s (src0 %s ne=%lld/%lld/%lld/%lld src1 %s ne=%lld/%lld/%lld ids %s ne=%lld/%lld/%lld/%lld nb1=%zu dst %s ne=%lld/%lld/%lld/%lld)\n",
                    why, ggml_type_name(src0->type), (long long) src0->ne[0], (long long) src0->ne[1], (long long) src0->ne[2], (long long) src0->ne[3],
                    ggml_type_name(src1->type), (long long) src1->ne[0], (long long) src1->ne[1], (long long) src1->ne[2],
                    ids ? ggml_type_name(ids->type) : "-", ids ? (long long) ids->ne[0] : 0, ids ? (long long) ids->ne[1] : 0,
                    ids ? (long long) ids->ne[2] : 0, ids ? (long long) ids->ne[3] : 0, ids ? ids->nb[1] : 0,
                    ggml_type_name(dst->type), (long long) dst->ne[0], (long long) dst->ne[1], (long long) dst->ne[2], (long long) dst->ne[3]);
        }
        return false;
    };
    if (ggml_cuda_mmid_grouped_state() != 1) {
        return no("off by switch");
    }

    // the kernel is written for the GENERIC MMVQ parameter table (the single-token
    // kernel uses 4 warps there), 32-lane warps and a slot table of 64 entries
    if (!GGML_CUDA_CC_IS_NVIDIA(cc) ||
        ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_AMPERE ||
        ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_ORIN ||
        ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_GB10) {
        return no("arch");
    }

    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        ids == NULL || ids->type != GGML_TYPE_I32) {
        return no("types");
    }

    switch (src0->type) {
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_IQ4_XS:
            break;
        default:
            return no("src0 type");
    }

    const int64_t t = dst->ne[2];       // the tokens of the window
    const int64_t k = ids->ne[0];       // the slots per token

    GGML_ASSERT(ids->nb[1] >= ggml_type_size(ids->type)*k);

    if (t < 2 || t > MMVQ_MAX_BATCH_SIZE) {
        return t <= 16 ? no("t out of range") : false;  // prefill rows are not candidates, keep the debug quiet
    }
    if (t > get_mmvq_mmid_max_batch(src0->type, cc)) {
        return no("t > mmvq max batch");
    }
    if (k < 1 || k*t > TT_MMID_GROUPED_MAX_SLOTS) {
        return no("k*t > 64");
    }
    if (src0->ne[2] >= (1ll << 26) ||   // the expert id is packed with the slot into 32 bits
        ids->ne[1] != t || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        src0->ne[0] % ggml_blck_size(src0->type) != 0) {
        return no("shape");
    }

    return true;
}
