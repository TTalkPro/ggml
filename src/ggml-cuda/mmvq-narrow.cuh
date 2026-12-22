// Keelson S-73 P8l: narrow-K dense Q8_0 rows, one row per lane group.
//
// The stock ncols_dst = 2..8 kernel keeps the T = 1 mapping: a block holds 2 rows, a thread covers
// 2 weight blocks and redoes the decode for every token, so K = 256 becomes 64-thread blocks that
// move 2.2 MB of weights while the time grows with the token count (RTX 5060 Ti, Q8_0 256 x 8192,
// mmqfew_bench: 4.7 us at T = 1, 7.7 / 9.6 / 11.8 / 17.3 us at T = 2 / 3 / 4 / 8). The T = 8 shape
// is the hyper-connection up projection of Qwen4-35B-A3B, 81 launches per verify step = 1.4 ms.
//
// Here a group of G lanes owns one row (G = 2..8, a power of two), so every weight byte is
// read exactly once and the q8_1 activations (one padded row per token) are staged in shared memory
// and read once per token instead of once per weight block. The per-lane partial sums are reduced
// with a segmented shuffle inside the group: no cross-warp reduction, no shared memory for the
// result.
//
// GGML_CUDA_MMVQ_NARROW=1 opts in. The host sends Q8_0 only, with K <= 512 (G <= 16 lanes), no ids,
// no fusion, not under TINV (which pins the T = 1 grouping), contiguous weight rows and dst
// columns, and q8_1 columns that may be padded (the CUDA backend pads them to 512 values).
#pragma once

static bool mmvq_narrow_enabled() {
    static const bool v = [] {
        const char * env = getenv("GGML_CUDA_MMVQ_NARROW");
        return env && atoi(env) != 0;
    }();
    return v;
}

template <int ncols_dst>
static __global__ void mul_mat_vec_q_narrow_q8_0(
        const char * __restrict__ vx, const int * __restrict__ vy, void * __restrict__ dst, const ggml_type type_dst,
        const int nrows_x, const int nblk, const int stride_row_x, const int stride_col_y, const int stride_col_dst,
        const int G) {
    // one q8_1 block = { half2 ds; int8 qs[32] } = 9 ints: the scale first, then the quants
    extern __shared__ int sh_y[]; // ncols_dst * nblk * 9 ints

    ggml_cuda_pdl_sync();

    const int nsh = ncols_dst*nblk*9;
    for (int i = threadIdx.x; i < nsh; i += blockDim.x) {
        const int j = i / (nblk*9);
        const int r = i - j*nblk*9;
        sh_y[i] = vy[j*stride_col_y*9 + r];
    }
    __syncthreads();

    const int rpw  = 32/G;               // rows per warp
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int rpb  = (blockDim.x/32)*rpw; // rows per block
    const int lreg = lane % G;
    const int row  = blockIdx.x*rpb + warp*rpw + lane/G;

    float part[ncols_dst];
#pragma unroll
    for (int j = 0; j < ncols_dst; ++j) {
        part[j] = 0.0f;
    }

    if (row < nrows_x) {
        for (int b = lreg; b < nblk; b += G) {
            // block_q8_0 is 34 bytes (2 B scale + 32 B quants), so the blocks of a row are not
            // 4-byte aligned: read the aligned ints around the block and funnel-shift the quants.
            const char * wb  = vx + (size_t)(row*stride_row_x + b)*34;
            const int    off = (int) ((uintptr_t) wb & 3);
            const int *  A   = (const int *) (wb - off);
            int q[8];
            float d;
            if (off == 0) {
                const int a0 = A[0], a1 = A[1], a2 = A[2], a3 = A[3];
                const int a4 = A[4], a5 = A[5], a6 = A[6], a7 = A[7];
                // the 2 B scale always precedes the quants: aligned start -> the quants straddle
                // A[k] and A[k+1], 2-shifted start -> the quants are A[k+1]
                d = __half2float(*(const __half *) &a0);
                q[0] = __funnelshift_r(a0, a1, 16);
                q[1] = __funnelshift_r(a1, a2, 16);
                q[2] = __funnelshift_r(a2, a3, 16);
                q[3] = __funnelshift_r(a3, a4, 16);
                q[4] = __funnelshift_r(a4, a5, 16);
                q[5] = __funnelshift_r(a5, a6, 16);
                q[6] = __funnelshift_r(a6, a7, 16);
                // the last 4 quants: 2 bytes in A[7] and 2 bytes at wb + 32 (a 2 byte load, so the
                // 34 byte block is never over-read)
                const int s = *(const int *) (const short *) (wb + 32);
                q[7] = __funnelshift_r(a7, s, 16);
            } else {
                const int a0 = A[0], a1 = A[1], a2 = A[2], a3 = A[3];
                const int a4 = A[4], a5 = A[5], a6 = A[6], a7 = A[7], a8 = A[8];
                d = __half2float(*(const __half *) (((const unsigned short *) &a0) + 1));
                q[0] = a1; q[1] = a2; q[2] = a3; q[3] = a4;
                q[4] = a5; q[5] = a6; q[6] = a7; q[7] = a8;
            }
#pragma unroll
            for (int j = 0; j < ncols_dst; ++j) {
                const int * yb = sh_y + (j*nblk + b)*9;
                int sumi = 0;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sumi = ggml_cuda_dp4a(q[k], yb[1+k], sumi);
                }
                const float dy = __half2float(__low2half(*(const half2 *) yb));
                part[j] += d*dy*((float) sumi);
            }
        }
    }

    // segmented reduction inside the lane group: the lane with lreg == 0 holds the row sum
    for (int off = G/2; off > 0; off >>= 1) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            part[j] += __shfl_down_sync(0xffffffffu, part[j], off, G);
        }
    }

    ggml_cuda_pdl_lc();

    if (lreg == 0 && row < nrows_x) {
#pragma unroll
        for (int j = 0; j < ncols_dst; ++j) {
            const int64_t i_dst = (int64_t) j*stride_col_dst + row;
            switch (type_dst) {
                case GGML_TYPE_F32:
                    ((float *) dst)[i_dst] = part[j];
                    break;
                case GGML_TYPE_BF16:
                    ((nv_bfloat16 *) dst)[i_dst] = ggml_cuda_cast<nv_bfloat16>(part[j]);
                    break;
                default:
                    __trap(); // the host code allows F32 and BF16 results only
            }
        }
    }
}

template <int ncols_dst>
static void mul_mat_vec_q_narrow_launch(
        const void * vx, const void * vy, void * dst, const ggml_type type_dst, const int nrows_x, const int nblk,
        const int stride_row_x, const int stride_col_y, const int stride_col_dst, const int G, cudaStream_t stream) {
    const int nthreads = 256;
    const int rpw = 32/G;                  // rows per warp
    const int rpb = (nthreads/32)*rpw;     // rows per block
    const dim3 block_dims(nthreads, 1, 1);
    const dim3 block_nums((nrows_x + rpb - 1)/rpb, 1, 1);
    const size_t nbytes_shared = (size_t) ncols_dst*nblk*9*sizeof(int);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(block_nums, block_dims, nbytes_shared, stream);
    ggml_cuda_kernel_launch(mul_mat_vec_q_narrow_q8_0<ncols_dst>, launch_params,
        (const char *) vx, (const int *) vy, dst, type_dst, nrows_x, nblk, stride_row_x, stride_col_y, stride_col_dst, G);
}

// Launches the narrow kernel and returns true when it took the call.
static bool mul_mat_vec_q_narrow_dispatch(
        const ggml_type type, const void * vx, const void * vy, void * dst, const ggml_type type_dst,
        const int64_t ncols_dst, const int64_t nrows_x, const int64_t blocks_per_row_x,
        const int64_t stride_row_x, const int64_t stride_col_y, const int64_t stride_col_dst,
        const int64_t nchannels_y, const int64_t nchannels_dst, const int64_t nsamples_x, const int64_t nsamples_dst,
        const bool has_ids, const ggml_cuda_mm_fusion_args_device & fusion, cudaStream_t stream) {
    if (type != GGML_TYPE_Q8_0 || !mmvq_narrow_enabled() || has_ids || ggml_cuda_tinv_mmvq()) {
        return false;
    }
    if (fusion.gate || fusion.x_bias || fusion.gate_bias || fusion.x_scale || fusion.gate_scale || fusion.shared_up) {
        return false;
    }
    // G = blocks_per_row_x must be a power of two in [2, 16] (the lane group of the shuffle)
    if ((type_dst != GGML_TYPE_F32 && type_dst != GGML_TYPE_BF16) ||
        ncols_dst < 1 || ncols_dst > 8 ||
        blocks_per_row_x < 2 || blocks_per_row_x > 16 ||
        (blocks_per_row_x & (blocks_per_row_x - 1)) != 0 ||
        stride_row_x != blocks_per_row_x || stride_col_y < blocks_per_row_x || stride_col_dst != nrows_x ||
        nchannels_y != 1 || nchannels_dst != 1 || nsamples_x != 1 || nsamples_dst != 1 ||
        nrows_x < 1 || nrows_x > INT32_MAX) {
        return false;
    }

    // lanes per row: the lane group covers the row in strides of G, so a lane loads
    // blocks_per_row_x/G blocks (4 by default, which measured fastest on the RTX 5060 Ti:
    // K = 64/128/256/512 at 1.8/3.7/7.9/5.6 us against 2.3/4.7/8.2/5.4 us for the
    // one-block-per-lane mapping)
    int G = blocks_per_row_x/4;
    G = G < 2 ? 2 : (G > 8 ? 8 : G);
    {
        static const int env_g = [] {
            const char * e = getenv("GGML_CUDA_MMVQ_NARROW_G");
            return e ? atoi(e) : 0;
        }();
        if (env_g > 0) {
            G = env_g;
        }
    }
    if (G > blocks_per_row_x) {
        G = blocks_per_row_x;
    }

#define GGML_NARROW_LAUNCH(n)                                                                                           \
    case n:                                                                                                             \
        mul_mat_vec_q_narrow_launch<n>(vx, vy, dst, type_dst, (int) nrows_x, (int) blocks_per_row_x, (int) stride_row_x, \
            (int) stride_col_y, (int) stride_col_dst, G, stream);                                                       \
        break;
    switch (ncols_dst) {
        GGML_NARROW_LAUNCH(1)
        GGML_NARROW_LAUNCH(2)
        GGML_NARROW_LAUNCH(3)
        GGML_NARROW_LAUNCH(4)
        GGML_NARROW_LAUNCH(5)
        GGML_NARROW_LAUNCH(6)
        GGML_NARROW_LAUNCH(7)
        GGML_NARROW_LAUNCH(8)
        default:
            GGML_ABORT("fatal error");
    }
#undef GGML_NARROW_LAUNCH
    return true;
}
