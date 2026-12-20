#include <algorithm>
#include <cstdint>
#include <cstdlib>

#include "argmax.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "sum.cuh"

static __global__ void argmax_f32(const float * __restrict__ x, int32_t * __restrict__ dst, const int64_t ncols) {
    const int64_t row = blockIdx.x;

    float maxval = -INFINITY;
    int   argmax = -1;
    const float * rowx = x + row * ncols;

    for (int32_t col = threadIdx.x; col < ncols; col += blockDim.x) {
        const float val = rowx[col];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int n_warps = blockDim.x / WARP_SIZE;
    const int lane_id = threadIdx.x % WARP_SIZE;
    const int warp_id = threadIdx.x / WARP_SIZE;
    if (n_warps > 1) {
        constexpr int    max_warps = 1024 / WARP_SIZE;
        __shared__ float shared_maxval[max_warps];
        __shared__ int   shared_argmax[max_warps];
        if (lane_id == 0) {
            shared_maxval[warp_id] = maxval;
            shared_argmax[warp_id] = argmax;
        }

        __syncthreads();

        if (warp_id == 0) {
            if (lane_id < n_warps) {
                maxval = shared_maxval[lane_id];
                argmax = shared_argmax[lane_id];
            }
#pragma unroll
            for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
                const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
                const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
                if (val > maxval) {
                    maxval = val;
                    argmax = col;
                }
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

// keelson S-73 P2a: a long row is scanned by several blocks.
//
// The single block kernel above keeps 32 warps on one SM with one load in flight per thread, so the
// 248320-wide head of Qwen3.5 takes ~80 us (12 GB/s). The scan is split into `nblocks` chunks of
// `iters * 1024` columns; block b, thread t reads the columns b*chunk + i*1024 + t, i.e. the same
// stride pattern as the single block kernel restricted to its chunk.
//
// The result is bitwise the same as the one of the single block kernel, ties included:
// - inside a thread the first (smallest i) of equal values wins, and across the chunks of one thread
//   the lowest block wins on a tie (combine loop below, ascending b);
// - across threads the reduction is the original butterfly over the per-thread winners, so the same
//   thread wins a tie as before.
// GGML_CUDA_ARGMAX_NOSPLIT=1 forces the single block kernel.
#define CUDA_ARGMAX_SPLIT_BLOCK  1024
#define CUDA_ARGMAX_SPLIT_COLS   4096  // rows shorter than this keep the single block kernel
#define CUDA_ARGMAX_SPLIT_TARGET 32    // aim for this many blocks per row

static __global__ void __launch_bounds__(CUDA_ARGMAX_SPLIT_BLOCK)
argmax_f32_split_scan(const float * __restrict__ x, float * __restrict__ pval, int32_t * __restrict__ pcol,
                      const int64_t ncols, const int nblocks, const int iters) {
    const int64_t row = blockIdx.y;
    const int      bx  = blockIdx.x;
    const int      tid = threadIdx.x;
    const float * rowx = x + row * ncols;
    const int64_t base = (int64_t) bx * iters * CUDA_ARGMAX_SPLIT_BLOCK;

    float maxval = -INFINITY;
    int   argmax = -1;
    for (int i = 0; i < iters; i += 4) {
        float v[4];
        int   c[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            c[u] = (int) (base + (int64_t) (i + u) * CUDA_ARGMAX_SPLIT_BLOCK + tid);
            v[u] = c[u] < ncols ? rowx[c[u]] : 0.0f;
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            if (c[u] < ncols && (v[u] > maxval || (argmax < 0 && v[u] == maxval))) {
                maxval = v[u];
                argmax = c[u];
            }
        }
    }

    pval[(row * nblocks + bx) * CUDA_ARGMAX_SPLIT_BLOCK + tid] = maxval;
    pcol[(row * nblocks + bx) * CUDA_ARGMAX_SPLIT_BLOCK + tid] = argmax;
}

static __global__ void __launch_bounds__(CUDA_ARGMAX_SPLIT_BLOCK)
argmax_f32_split_reduce(const float * __restrict__ pval, const int32_t * __restrict__ pcol,
                        int32_t * __restrict__ dst, const int nblocks) {
    const int64_t row = blockIdx.x;
    const int      tid = threadIdx.x;

    float maxval = pval[row * nblocks * CUDA_ARGMAX_SPLIT_BLOCK + tid];
    int   argmax = pcol[row * nblocks * CUDA_ARGMAX_SPLIT_BLOCK + tid];
    for (int b = 1; b < nblocks; ++b) {
        const float val = pval[(row * nblocks + b) * CUDA_ARGMAX_SPLIT_BLOCK + tid];
        const int   col = pcol[(row * nblocks + b) * CUDA_ARGMAX_SPLIT_BLOCK + tid];
        if (val > maxval || (argmax < 0 && val == maxval)) {
            maxval = val;
            argmax = col;
        }
    }

#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
        const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
        if (val > maxval) {
            maxval = val;
            argmax = col;
        }
    }

    const int lane_id = tid % WARP_SIZE;
    const int warp_id = tid / WARP_SIZE;
    constexpr int    max_warps = 1024 / WARP_SIZE;
    __shared__ float shared_maxval[max_warps];
    __shared__ int   shared_argmax[max_warps];
    if (lane_id == 0) {
        shared_maxval[warp_id] = maxval;
        shared_argmax[warp_id] = argmax;
    }
    __syncthreads();
    if (warp_id == 0) {
        maxval = shared_maxval[lane_id];
        argmax = shared_argmax[lane_id];
#pragma unroll
        for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
            const float val = ggml_cuda_shfl_xor(maxval, offset, WARP_SIZE);
            const int   col = ggml_cuda_shfl_xor(argmax, offset, WARP_SIZE);
            if (val > maxval) {
                maxval = val;
                argmax = col;
            }
        }
    }

    if (warp_id == 0 && lane_id == 0) {
        dst[row] = argmax;
    }
}

void ggml_cuda_argmax(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];

    GGML_ASSERT(src0->type == GGML_TYPE_F32);
    GGML_ASSERT( dst->type == GGML_TYPE_I32);

    GGML_ASSERT(ggml_is_contiguous(src0));

    const int64_t ne00  = src0->ne[0];
    const int64_t nrows = ggml_nrows(src0);

    const float * src0_d = (const float *) src0->data;
    int32_t     * dst_d  = (int32_t     *) dst->data;

    cudaStream_t stream = ctx.stream();

    const int64_t num_blocks = nrows;
    const int64_t num_threads = std::min<int64_t>(1024, (ne00 + WARP_SIZE - 1) / WARP_SIZE * WARP_SIZE);
    const dim3 blocks_dim(num_threads, 1, 1);
    const dim3 blocks_num(num_blocks, 1, 1);

    static const bool nosplit = getenv("GGML_CUDA_ARGMAX_NOSPLIT") != nullptr;

    if (ne00 >= CUDA_ARGMAX_SPLIT_COLS && !nosplit) {
        constexpr int64_t chunk_unit = (int64_t) CUDA_ARGMAX_SPLIT_TARGET * CUDA_ARGMAX_SPLIT_BLOCK;
        const int iters   = (int) ((ne00 + chunk_unit - 1) / chunk_unit);
        const int nblocks = (int) ((ne00 + (int64_t) iters * CUDA_ARGMAX_SPLIT_BLOCK - 1) / ((int64_t) iters * CUDA_ARGMAX_SPLIT_BLOCK));

        ggml_cuda_pool_alloc<float>   pval(ctx.pool(), (size_t) nrows * nblocks * CUDA_ARGMAX_SPLIT_BLOCK);
        ggml_cuda_pool_alloc<int32_t> pcol(ctx.pool(), (size_t) nrows * nblocks * CUDA_ARGMAX_SPLIT_BLOCK);

        argmax_f32_split_scan<<<dim3(nblocks, num_blocks, 1), CUDA_ARGMAX_SPLIT_BLOCK, 0, stream>>>(
            src0_d, pval.get(), pcol.get(), ne00, nblocks, iters);
        argmax_f32_split_reduce<<<dim3(num_blocks, 1, 1), CUDA_ARGMAX_SPLIT_BLOCK, 0, stream>>>(
            pval.get(), pcol.get(), dst_d, nblocks);
        return;
    }

    argmax_f32<<<blocks_num, blocks_dim, 0, stream>>>(src0_d, dst_d, ne00);
}
