#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "argsort.cuh"
#include "top-k.cuh"

// Adjusted implementation thresholds from #28547, can be overridden at build time
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
// not measured on HIP/MUSA, keep the old split
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 1024
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC 512
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC

#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT
#    define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT 4096
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT

// bitonic up to this width while nrows fits in one wave of SMs, 0 disables
#ifndef GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS
#    if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 0
#    else
#        define GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS 1024
#    endif
#endif // GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS

#ifdef GGML_CUDA_USE_CUB
#    include <cub/cub.cuh>
// DeviceTopK has a race condition before CCCL 3.4.3.
// https://github.com/NVIDIA/cccl/pull/10627
#    if (CCCL_MAJOR_VERSION > 3 || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION > 4) || \
         (CCCL_MAJOR_VERSION == 3 && CCCL_MINOR_VERSION == 4 && CCCL_PATCH_VERSION >= 3))
#        define CUB_TOP_K_AVAILABLE
#        include <cuda/iterator>
using namespace cub;
#    endif  // CCCL >= 3.4.3
#endif      // GGML_CUDA_USE_CUB

// max rows for the per-row DeviceTopK / CUB argsort path before switching to radix / bitonic
#ifndef GGML_CUDA_TOP_K_NROWS_THRESHOLD
#    ifdef CUB_TOP_K_AVAILABLE
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 2
#    else
#        define GGML_CUDA_TOP_K_NROWS_THRESHOLD 1
#    endif
#endif // GGML_CUDA_TOP_K_NROWS_THRESHOLD

#ifdef CUB_TOP_K_AVAILABLE

static void top_k_cub(ggml_cuda_pool & pool,
                      const float *    src,
                      int *            dst,
                      const int        ncols,
                      const int        k,
                      cudaStream_t     stream) {
    auto requirements = cuda::execution::require(cuda::execution::determinism::not_guaranteed,
                                                 cuda::execution::output_ordering::unsorted);
    auto stream_env   = cuda::stream_ref{ stream };
    auto env          = cuda::std::execution::env{ stream_env, requirements };

    auto indexes_in = cuda::make_counting_iterator(0);

    size_t temp_storage_bytes = 0;
    CUDA_CHECK(DeviceTopK::MaxPairs(nullptr, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst, ncols, k,
                         env));

    ggml_cuda_pool_alloc<uint8_t> temp_storage_alloc(pool, temp_storage_bytes);
    void *                        d_temp_storage = temp_storage_alloc.get();

    CUDA_CHECK(DeviceTopK::MaxPairs(d_temp_storage, temp_storage_bytes, src, cuda::discard_iterator(), indexes_in, dst,
                         ncols, k, env));
}

#endif                            // CUB_TOP_K_AVAILABLE

static int next_power_of_2(int x) {
    int n = 1;
    while (n < x) {
        n *= 2;
    }
    return n;
}

static __device__ __forceinline__ uint32_t top_k_float_to_ordered(float value) {
    const uint32_t bits = __float_as_uint(value);
    const uint32_t mask = (uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U;
    return bits ^ mask;
}

// tt (S-69): the radix gather writes the elements above the threshold with an atomic counter,
// so their order depends on the thread schedule. The set of the selected columns is stable,
// but the order is not: the same input gives a different order on different runs. The
// consumers that sum over the picked elements (the DFlash2 selector sums the candidates in
// the order of the picks) then get a different result, which flips the near-tie candidates
// and the drafted tokens.
//
// The kernels below put the k selected columns of a row in a fixed order: by value
// descending, ties by column ascending. The order matches the CPU reference (which sorts
// by value descending), so the two backends agree on the order as well.
static __device__ __forceinline__ uint64_t top_k_sort_key(float value, int col) {
    const uint32_t u = top_k_float_to_ordered(value);
    // the complement of the ordered key reverses the order, the column breaks the ties
    return ((uint64_t) (~u) << 32) | (uint64_t) (uint32_t) col;
}

// bitonic sort of the k selected columns of a row, one block per row
static __global__ void top_k_radix_sort(
        const float * src,
        const int   * idx,
        int         * dst,
        int ncols,
        int k,
        int k_pad) {
    extern __shared__ uint64_t sh[];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * GGML_CUDA_RESTRICT src_r = src;
    const int   * GGML_CUDA_RESTRICT idx_r = idx;
    int         * GGML_CUDA_RESTRICT dst_r = dst;

    ggml_cuda_pdl_sync();

    for (int i = tid; i < k_pad; i += blockDim.x) {
        uint64_t key = UINT64_MAX;
        if (i < k) {
            const int col = idx_r[(size_t) row*k + i];
            key = top_k_sort_key(src_r[(size_t) row*ncols + col], col);
        }
        sh[i] = key;
    }
    __syncthreads();

    for (int size = 2; size <= k_pad; size *= 2) {
        for (int stride = size / 2; stride > 0; stride /= 2) {
            for (int i = tid; i < k_pad; i += blockDim.x) {
                const int j = i ^ stride;
                if (j > i) {
                    const uint64_t a = sh[i];
                    const uint64_t b = sh[j];
                    const bool ascending = (i & size) == 0;
                    if ((a > b) == ascending) {
                        sh[i] = b;
                        sh[j] = a;
                    }
                }
            }
            __syncthreads();
        }
    }

    for (int i = tid; i < k; i += blockDim.x) {
        dst_r[(size_t) row*k + i] = (int32_t) (uint32_t) (sh[i] & 0xFFFFFFFFU);
    }
}

// fallback for the rows that do not fit in the shared memory: the rank of a candidate is
// the number of the candidates that are better (by value, then by column), O(k^2) per row
static __global__ void top_k_radix_sort_rank(
        const float * src,
        const int   * idx,
        int         * dst,
        int ncols,
        int k) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;

    const float * GGML_CUDA_RESTRICT src_r = src;
    const int   * GGML_CUDA_RESTRICT idx_r = idx;
    int         * GGML_CUDA_RESTRICT dst_r = dst;

    ggml_cuda_pdl_sync();

    for (int j = tid; j < k; j += blockDim.x) {
        const int     col_j = idx_r[(size_t) row*k + j];
        const uint32_t u_j  = top_k_float_to_ordered(src_r[(size_t) row*ncols + col_j]);

        int rank = 0;
        for (int c = 0; c < k; ++c) {
            const int     col_c = idx_r[(size_t) row*k + c];
            const uint32_t u_c  = top_k_float_to_ordered(src_r[(size_t) row*ncols + col_c]);
            if (u_c > u_j || (u_c == u_j && col_c < col_j)) {
                rank++;
            }
        }

        dst_r[(size_t) row*k + rank] = col_j;
    }
}

// one state per cache line, so the gather atomics of different rows do not compete
struct alignas(128) top_k_radix_state {
    uint32_t prefix;
    uint32_t prefix_mask;
    int rank;
    int greater_count;
};

// tt (private-ops.md §3.4 K2): the radix kernels are launched with PDL. Each one waits for the
// producer grid before touching global memory and takes plain pointers (__restrict__ and PDL are
// mutually exclusive, see GGML_CUDA_RESTRICT).
static __global__ void top_k_radix_init(top_k_radix_state * states, int nrows, int k) {
    ggml_cuda_pdl_sync();

    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < nrows) {
        states[row] = {0, 0, k, 0};
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_histogram(
        const float * src,
        const top_k_radix_state * states,
        int * block_histograms,
        int ncols,
        int block_cols,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int tid = threadIdx.x;
    const float * row_src = src + (size_t) row * ncols;
    const int64_t col_begin = (int64_t) row_block * block_cols;
    const int64_t col_end   = min(col_begin + block_cols, (int64_t) ncols);
    __shared__ int histogram[NBINS];

    histogram[tid] = 0;
    __syncthreads();

    ggml_cuda_pdl_sync();

    const float * GGML_CUDA_RESTRICT row_src_r            = row_src;
    const top_k_radix_state * GGML_CUDA_RESTRICT states_r = states;
    int * GGML_CUDA_RESTRICT block_histograms_r           = block_histograms;

    const top_k_radix_state state = states_r[row];
    for (int64_t col = col_begin + tid; col < col_end; col += BLOCK_SIZE) {
        const uint32_t key = top_k_float_to_ordered(row_src_r[col]);
        if ((key & state.prefix_mask) == state.prefix) {
            atomicAdd(&histogram[(key >> shift) & (NBINS - 1)], 1);
        }
    }
    __syncthreads();

    ggml_cuda_pdl_lc();

    const size_t histogram_offset =
        ((size_t) row * blocks_per_row + row_block) * NBINS;
    block_histograms_r[histogram_offset + tid] = histogram[tid];
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_select(
        const int * block_histograms,
        top_k_radix_state * states,
        int blocks_per_row,
        int shift) {
    constexpr int NBINS = 1 << RADIX_BITS;

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ int histogram[NBINS];

    ggml_cuda_pdl_sync();

    const int * GGML_CUDA_RESTRICT block_histograms_r = block_histograms;
    top_k_radix_state * GGML_CUDA_RESTRICT states_r    = states;

    int count = 0;
    for (int row_block = 0; row_block < blocks_per_row; ++row_block) {
        const size_t offset = ((size_t) row * blocks_per_row + row_block) * NBINS;
        count += block_histograms_r[offset + tid];
    }
    histogram[tid] = count;
    __syncthreads();

    ggml_cuda_pdl_lc();

    if (tid == 0) {
        top_k_radix_state state = states_r[row];
        int bin = NBINS - 1;
        while (bin > 0 && histogram[bin] < state.rank) {
            state.rank -= histogram[bin--];
        }
        state.prefix |= (uint32_t) bin << shift;
        state.prefix_mask |= (uint32_t) (NBINS - 1) << shift;
        states_r[row] = state;
    }
}

template<int BLOCK_SIZE, int RADIX_BITS>
static __global__ void top_k_radix_gather(
        const float * src,
        int * dst,
        const int * block_histograms,
        top_k_radix_state * states,
        int ncols,
        int block_cols,
        int k,
        int blocks_per_row) {
    constexpr int NBINS     = 1 << RADIX_BITS;
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int nwarps    = BLOCK_SIZE / warp_size;
    __shared__ int warp_ties[nwarps];

    ggml_cuda_pdl_sync();

    const int row = blockIdx.x / blocks_per_row;
    const int row_block = blockIdx.x % blocks_per_row;
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;
    const float * GGML_CUDA_RESTRICT row_src = src + (size_t) row * ncols;
    int * GGML_CUDA_RESTRICT row_dst = dst + (size_t) row * k;
    top_k_radix_state * GGML_CUDA_RESTRICT state = &states[row];
    const int * GGML_CUDA_RESTRICT block_histograms_r = block_histograms;
    const uint32_t threshold = state->prefix;
    const int rank = state->rank;

    // each warp reads a contiguous part of the contiguous range of the block
    const int     warp_cols  = block_cols / nwarps;
    const int64_t warp_begin = (int64_t) row_block * block_cols + warp * warp_cols;
    const int64_t warp_end   = min(warp_begin + warp_cols, (int64_t) ncols);

    int nties = 0;
    for (int64_t col = warp_begin + lane; col < warp_end; col += warp_size) {
        const uint32_t key = top_k_float_to_ordered(row_src[col]);
        if (key > threshold) {
            const int pos = atomicAdd(&state->greater_count, 1);
            row_dst[pos] = col;
        } else if (key == threshold) {
            nties++;
        }
    }

    ggml_cuda_pdl_lc();

    // the ties fill the last rank slots in column order, the lowest columns win.
    // the histograms of the last pass count the ties of each block in the bin of the threshold.
    const int * block_ties = block_histograms_r + (size_t) row * blocks_per_row * NBINS + (threshold & (NBINS - 1));
    int pos = 0;
    for (int b = lane; b < row_block; b += warp_size) {
        pos += block_ties[b * NBINS];
    }
    pos = warp_reduce_sum<warp_size>(pos);
    if (pos >= rank || block_ties[row_block * NBINS] == 0) {
        return; // the same result in all threads of the block
    }

    nties = warp_reduce_sum<warp_size>(nties);
    if (lane == 0) {
        warp_ties[warp] = nties;
    }
    __syncthreads();
    for (int w = 0; w < warp; ++w) {
        pos += warp_ties[w];
    }

    // pos is the same in all lanes of the warp, so the lanes leave the loop together
    const int pos_end = min(pos + nties, rank);
    for (int64_t tile = warp_begin; tile < warp_end && pos < pos_end; tile += warp_size) {
        const int64_t col    = tile + lane;
        const bool    is_tie = col < warp_end && top_k_float_to_ordered(row_src[col]) == threshold;

        const ggml_cuda_thread_mask_t ties = ggml_cuda_ballot(is_tie);
        const int tie_pos = pos + ggml_cuda_popc(ties & (((ggml_cuda_thread_mask_t) 1 << lane) - 1));
        if (is_tie && tie_pos < pos_end) {
            row_dst[k - rank + tie_pos] = col;
        }
        pos += ggml_cuda_popc(ties);
    }
}

static void top_k_radix_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, cudaStream_t stream) {
    constexpr int BLOCK_SIZE = 256;
    constexpr int RADIX_BITS = 8;
    constexpr int NBINS = 1 << RADIX_BITS;
    const int blocks_per_row = (int) std::min<int64_t>(((int64_t) ncols + 1023) / 1024, 64);
    // each block of a row reads a contiguous range of whole tiles
    const int block_cols = (int) (((int64_t) ncols + blocks_per_row * BLOCK_SIZE - 1) / (blocks_per_row * BLOCK_SIZE) * BLOCK_SIZE);

    // chunk the rows to bound the histogram memory to 64 MB
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) blocks_per_row * NBINS * sizeof(int), nrows);

    ggml_cuda_pool_alloc<top_k_radix_state> states_alloc(pool, chunk_nrows);
    ggml_cuda_pool_alloc<int> histograms_alloc(pool, (size_t) chunk_nrows * blocks_per_row * NBINS);
    // the gathered columns are put in a fixed order before they are written to dst
    ggml_cuda_pool_alloc<int> gathered_alloc(pool, (size_t) chunk_nrows * k);
    top_k_radix_state * states = states_alloc.get();
    int * histograms = histograms_alloc.get();
    int * gathered   = gathered_alloc.get();

    // the bitonic sort of the k columns of a row needs shared memory, the rank based
    // fallback is used for the rows that do not fit (it is O(k^2) per row)
    const int    k_pad = next_power_of_2(k);
    const size_t shmem = (size_t) k_pad * sizeof(uint64_t);
    const bool   use_shared_sort = shmem <= 48*1024;

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        const ggml_cuda_kernel_launch_params init_params = ggml_cuda_kernel_launch_params(
            (int) ((iter_nrows + BLOCK_SIZE - 1) / BLOCK_SIZE), BLOCK_SIZE, 0, stream);
        ggml_cuda_kernel_launch(top_k_radix_init, init_params, states, (int) iter_nrows, (int) k);

        const dim3 row_grid(blocks_per_row * iter_nrows);
        const ggml_cuda_kernel_launch_params row_params = ggml_cuda_kernel_launch_params(row_grid, BLOCK_SIZE, 0, stream);
        const ggml_cuda_kernel_launch_params select_params = ggml_cuda_kernel_launch_params((int) iter_nrows, BLOCK_SIZE, 0, stream);
        for (int shift = 32 - RADIX_BITS; shift >= 0; shift -= RADIX_BITS) {
            ggml_cuda_kernel_launch(top_k_radix_histogram<BLOCK_SIZE, RADIX_BITS>, row_params,
                src, states, histograms, (int) ncols, block_cols, blocks_per_row, shift);
            ggml_cuda_kernel_launch(top_k_radix_select<BLOCK_SIZE, RADIX_BITS>, select_params,
                histograms, states, blocks_per_row, shift);
        }

        ggml_cuda_kernel_launch(top_k_radix_gather<BLOCK_SIZE, RADIX_BITS>, row_params,
            src, gathered, histograms, states, (int) ncols, block_cols, (int) k, blocks_per_row);

        if (use_shared_sort) {
            const ggml_cuda_kernel_launch_params sort_params =
                ggml_cuda_kernel_launch_params((int) iter_nrows, BLOCK_SIZE, shmem, stream);
            ggml_cuda_kernel_launch(top_k_radix_sort, sort_params,
                src, gathered, dst, (int) ncols, (int) k, k_pad);
        } else {
            const ggml_cuda_kernel_launch_params sort_params =
                ggml_cuda_kernel_launch_params((int) iter_nrows, BLOCK_SIZE, 0, stream);
            ggml_cuda_kernel_launch(top_k_radix_sort_rank, sort_params,
                src, gathered, dst, (int) ncols, (int) k);
        }

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

static void top_k_argsort_cuda(
        ggml_cuda_pool & pool,
        const float * src, int * dst, int ncols, int64_t nrows, int k, bool use_cub, cudaStream_t stream) {
    const int64_t chunk_nrows = ggml_cuda_chunk_nrows((size_t) ncols * sizeof(int), nrows);

    ggml_cuda_pool_alloc<int> tmp_alloc(pool, (size_t) ncols * chunk_nrows);
    int * tmp = tmp_alloc.get();

    for (int64_t i = 0; i < nrows; i += chunk_nrows) {
        const int iter_nrows = std::min(chunk_nrows, nrows - i);

        if (use_cub) {
#ifdef GGML_CUDA_USE_CUB
            argsort_f32_i32_cuda_cub(pool, src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
#else
            GGML_ABORT("CUB is not available");
#endif // GGML_CUDA_USE_CUB
        } else {
            argsort_f32_i32_cuda_bitonic(src, tmp, ncols, iter_nrows, GGML_SORT_ORDER_DESC, stream);
        }
        CUDA_CHECK(cudaMemcpy2DAsync(dst, k * sizeof(int), tmp, ncols * sizeof(int), k * sizeof(int), iter_nrows,
                                     cudaMemcpyDeviceToDevice, stream));

        src += (size_t) ncols * iter_nrows;
        dst += (size_t) k     * iter_nrows;
    }
}

void ggml_cuda_op_top_k(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0   = dst->src[0];
    const float *       src0_d = (const float *) src0->data;
    int *               dst_d  = (int *) dst->data;
    cudaStream_t        stream = ctx.stream();

    // are these asserts truly necessary?
    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t    ncols = src0->ne[0];
    const int64_t    nrows = ggml_nrows(src0);
    const int64_t    k     = dst->ne[0];
    ggml_cuda_pool & pool  = ctx.pool();

    const int device = ggml_cuda_get_device();

#ifdef CUB_TOP_K_AVAILABLE
    // a single row always uses DeviceTopK if available
    const bool bitonic_short    = nrows > 1 && ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#else
    const bool bitonic_short    = ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC;
#endif // CUB_TOP_K_AVAILABLE
    const bool bitonic_few_rows = nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD &&
                                  ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_BITONIC_FEW_ROWS &&
                                  nrows <= ggml_cuda_info().devices[device].nsm;

    if (bitonic_short || bitonic_few_rows) {
        // the padded row must fit in shared memory
        const int ncols_pad = next_power_of_2(ncols);
        if (ncols_pad * sizeof(int) <= ggml_cuda_info().devices[device].smpb) {
            top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, false, stream);
            return;
        }
    }

    if (nrows > GGML_CUDA_TOP_K_NROWS_THRESHOLD) {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
        return;
    }

#ifdef CUB_TOP_K_AVAILABLE
    // TODO: Assess perf of `DeviceBatchedTopK` for multi-row TopK & CCCL >= 3.5.0, re-running perf sweep of https://github.com/ggml-org/llama.cpp/pull/28713
    for (int64_t i = 0; i < nrows; i++) {
        top_k_cub(pool, src0_d + i * ncols, dst_d + i * k, ncols, k, stream);
    }
#elif defined(GGML_CUDA_USE_CUB)  // CUB_TOP_K_AVAILABLE
    if (ncols <= GGML_CUDA_TOP_K_NCOLS_THRESHOLD_ARGSORT) {
        top_k_argsort_cuda(pool, src0_d, dst_d, ncols, nrows, k, true, stream);
    } else {
        top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
    }
#else                             // GGML_CUDA_USE_CUB
    top_k_radix_cuda(pool, src0_d, dst_d, ncols, nrows, k, stream);
#endif                            // CUB_TOP_K_AVAILABLE
}
