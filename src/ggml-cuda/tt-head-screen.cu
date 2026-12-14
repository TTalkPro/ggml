#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cstdint>

// tt_q8_head_screen: the screening of the q8 heads (S-66 O2)
//
// The rows of the heads are stored in the q80p layout (bit planes, see
// ggml_tt_q80p_pack_rows in include/ggml-tt.h). The op computes the value of every
// row against the quantized activation of every token, but only computes the rows
// exactly that can be in the top-K: the other rows get a strict upper bound.
//
// The bounds are computed from the most significant bits of the weights: with
// u = q + 128 (q being the int8 value of the Q8_0 block) the screening only knows
// u_hi = u & 0xFC, so q = q_hi + e with 0 <= e <= 3. Therefore
//
//   L = sum_b d_b*d_y,b*sum_i q_hi,i*y_i                 <= value
//   U = L + 3*sum_b d_b*d_y,b*sum_i |y_i|                >= value
//
// The threshold of a token is the k-th largest L of the rows (the maximum of the
// local k-th largest of the CTAs), so every row of the true top-K has U >= tau and
// is computed exactly.
//
// The kernels:
//   tt_hs_quant_act  the activation is quantized like mmvq does (q8_1: one fp16
//                    scale per block of 32)
//   tt_hs_screen     the bounds, the per CTA top-K of the lower bounds and the
//                    threshold tau
//   tt_hs_exact      the exact values of the rows that are needed and the bounds
//                    of the others
//   tt_hs_lse        the approximate log-sum-exp row (flags & 1)

#define TT_HS_NWARPS        8
#define TT_HS_MAX_N         8
#define TT_HS_TOPK          64
#define TT_HS_ROWS_PER_CTA  64

// the atomic maximum of a double
static __device__ __forceinline__ void tt_hs_atomic_max(double * addr, double val) {
    unsigned long long int * addr_ull = (unsigned long long int *) addr;
    unsigned long long int old = *addr_ull;
    unsigned long long int assumed;

    do {
        assumed = old;
        const double cur = __longlong_as_double((long long) assumed);
        if (!(val > cur)) {
            break;
        }
        old = atomicCAS(addr_ull, assumed, (unsigned long long) __double_as_longlong(val));
    } while (assumed != old);
}

// insert a value into a list of TT_HS_TOPK values sorted in descending order
static __device__ __forceinline__ void tt_hs_insert(double * list, double v) {
    if (!(v > list[TT_HS_TOPK - 1])) {
        return;
    }
    int p = TT_HS_TOPK - 1;
    while (p > 0 && list[p - 1] < v) {
        list[p] = list[p - 1];
        p--;
    }
    list[p] = v;
}

static __global__ void tt_hs_quant_act(
        const float * x,
        int8_t      * y,
        float       * dy,
        const int     n_in,
        const int     nb,
        const int     n) {

    const int b    = blockIdx.x;
    const int j    = blockIdx.y;
    const int lane = threadIdx.x;

    const float * xj = x + (size_t) j*n_in + b*32;

    float amax = 0.0f;
    for (int i = lane; i < 32; i += 32) {
        amax = fmaxf(amax, fabsf(xj[i]));
    }
    amax = warp_reduce_max(amax);

    const float d  = amax/127.0f;
    const float id = d ? 1.0f/d : 0.0f;

    if (lane == 0) {
        // the scale of the activation is fp16 (like the q8_1 blocks of mmvq)
        dy[b + (size_t) j*nb] = __half2float(__float2half(d));
    }

    for (int i = lane; i < 32; i += 32) {
        float v = roundf(xj[i]*id);
        v = fminf(127.0f, fmaxf(-127.0f, v));
        y[(size_t) j*n_in + b*32 + i] = (int8_t) v;
    }
}

static __global__ void tt_hs_init(
        double * tau,
        const int  n) {

    if (threadIdx.x == 0 && blockIdx.x == 0) {
        for (int j = 0; j < n; j++) {
            tau[j] = -INFINITY;
        }
    }
}

static __global__ void tt_hs_screen(
        const uint8_t   * planes,
        const int8_t    * y,
        const float     * dy,
        double          * tau,
        const int        n_rows,
        const int        nb,
        const int        n,
        const int        n_in,
        const int32_t   * keep) {

    extern __shared__ double lists[]; // [NWARPS][n][TOPK], sorted in descending order

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    double * my_list = lists + warp*TT_HS_MAX_N*TT_HS_TOPK;

    for (int i = threadIdx.x; i < TT_HS_NWARPS*TT_HS_MAX_N*TT_HS_TOPK; i += TT_HS_NWARPS*32) {
        lists[i] = -INFINITY;
    }

    __syncthreads();

    for (int r = blockIdx.x*TT_HS_ROWS_PER_CTA + warp; r < n_rows; r += TT_HS_NWARPS) {
        const uint8_t * row = planes + (size_t) r*nb*34;

        double acc[TT_HS_MAX_N] = { 0.0 };

        for (int b = 0; b < nb; b++) {
            const float d = __half2float(*(const __half *) (row + 2*b)); // the scales are at the start of the row

            const uint8_t * pa = row + 2*nb + b*16;
            const uint8_t * pb = row + 2*nb + 16*nb + b*8;

            // the element of this lane
            const int i   = lane;
            const int nib = (i % 2) == 0 ? (pa[i/2] & 0xF) : (pa[i/2] >> 4);
            const int hb  = (pb[i/4] >> (2*(i % 4))) & 0x3;
            const int q   = ((nib << 2) | (hb << 6)) - 128; // q_hi

            for (int j = 0; j < n; j++) {
                const int sum = warp_reduce_sum(q*y[(size_t) j*n_in + b*32 + i]);
                if (lane == 0) {
                    const float prod = d*dy[b + (size_t) j*nb]*(float) sum;
                    acc[j] += (double) prod;
                }
            }
        }

        if (lane == 0) {
            for (int j = 0; j < n; j++) {
                if (keep[j] > 0) {
                    tt_hs_insert(my_list + j*TT_HS_TOPK, acc[j]);
                }
            }
        }
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        for (int j = 0; j < n; j++) {
            const int k = keep[j];
            if (k <= 0) {
                continue;
            }

            // merge the lists of the warps, the k-th largest of the result is the local threshold
            double tmp[TT_HS_TOPK];
            for (int i = 0; i < TT_HS_TOPK; i++) {
                tmp[i] = -INFINITY;
            }

            for (int w = 0; w < TT_HS_NWARPS; w++) {
                const double * src = lists + w*TT_HS_MAX_N*TT_HS_TOPK + j*TT_HS_TOPK;

                double out[TT_HS_TOPK];
                int a = 0;
                int b = 0;
                for (int i = 0; i < TT_HS_TOPK; i++) {
                    if (b >= TT_HS_TOPK || (a < TT_HS_TOPK && tmp[a] >= src[b])) {
                        out[i] = tmp[a++];
                    } else {
                        out[i] = src[b++];
                    }
                }
                for (int i = 0; i < TT_HS_TOPK; i++) {
                    tmp[i] = out[i];
                }
            }

            const double v = tmp[k - 1];
            if (isfinite(v)) {
                // the maximum of the local thresholds is the global k-th largest
                tt_hs_atomic_max(&tau[j], v);
            }
        }
    }
}

static __global__ void tt_hs_exact(
        const uint8_t     * planes,
        const int8_t      * y,
        const float       * dy,
        const double      * tau,
        float             * dst,
        const int          n_rows,
        const int          ne0,
        const int          nb,
        const int          n,
        const int          n_in,
        const int32_t     * keep) {

    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;

    for (int r = blockIdx.x*TT_HS_ROWS_PER_CTA + warp; r < n_rows; r += TT_HS_NWARPS) {
        const uint8_t * row = planes + (size_t) r*nb*34;

        double acc[TT_HS_MAX_N] = { 0.0 }; // the exact value
        double low[TT_HS_MAX_N] = { 0.0 }; // the lower bound
        double absa[TT_HS_MAX_N] = { 0.0 }; // the sum of |y|

        for (int b = 0; b < nb; b++) {
            const float d = __half2float(*(const __half *) (row + 2*b)); // the scales are at the start of the row

            const uint8_t * pa = row + 2*nb + b*16;
            const uint8_t * pb = row + 2*nb + 16*nb + b*8;
            const uint8_t * pc = row + 2*nb + 24*nb + b*8;

            const int i   = lane;
            const int nib = (i % 2) == 0 ? (pa[i/2] & 0xF) : (pa[i/2] >> 4);
            const int hb  = (pb[i/4] >> (2*(i % 4))) & 0x3;
            const int lb  = (pc[i/4] >> (2*(i % 4))) & 0x3;
            const int u   = (nib << 2) | (hb << 6) | lb;

            const int q    = u - 128;
            const int q_hi = ((nib << 2) | (hb << 6)) - 128;

            for (int j = 0; j < n; j++) {
                const int yv = y[(size_t) j*n_in + b*32 + i];

                const int se = warp_reduce_sum(q*yv);
                const int sh = warp_reduce_sum(q_hi*yv);
                const int sa = warp_reduce_sum(abs(yv));

                if (lane == 0) {
                    const float s = d*dy[b + (size_t) j*nb];
                    const float prod  = s*(float) se;
                    const float prods = s*(float) sh;
                    const float proda = s*(float) sa;

                    acc[j] += (double) prod;
                    low[j] += (double) prods;
                    absa[j] += (double) proda;
                }
            }
        }

        for (int j = 0; j < n; j++) {
            const double t = 3.0*absa[j];
            const double u = low[j] + t;

            const double v = (keep[j] <= 0 || u >= tau[j]) ? acc[j] : u;

            if (lane == 0) {
                dst[r + (size_t) j*ne0] = (float) v;
            }
        }
    }
}

static __global__ void tt_hs_lse(
        const float * dst,
        float       * dst_lse,
        const int     n_rows,
        const int     ne0,
        const int     n) {

    const int j = blockIdx.x;

    const float * col = dst + (size_t) j*ne0;

    __shared__ float s_max[32];
    __shared__ float s_sum[32];

    // the maximum of the column
    float m = -INFINITY;
    for (int r = threadIdx.x; r < n_rows; r += blockDim.x) {
        m = fmaxf(m, col[r]);
    }
    m = warp_reduce_max(m);

    if (threadIdx.x % 32 == 0) {
        s_max[threadIdx.x/32] = m;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        m = -INFINITY;
        for (int i = 0; i < blockDim.x/32; i++) {
            m = fmaxf(m, s_max[i]);
        }
        s_max[0] = m;
    }
    __syncthreads();
    m = s_max[0];

    // the sum of the exponentials (the terms are <= 1)
    float sum = 0.0f;
    for (int r = threadIdx.x; r < n_rows; r += blockDim.x) {
        sum += expf(col[r] - m);
    }
    sum = warp_reduce_sum(sum);

    if (threadIdx.x % 32 == 0) {
        s_sum[threadIdx.x/32] = sum;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        sum = 0.0f;
        for (int i = 0; i < blockDim.x/32; i++) {
            sum += s_sum[i];
        }
        dst_lse[(size_t) j*ne0] = m + logf(sum);
    }
}

static bool tt_hs_type_ok(ggml_type type) {
    return type == GGML_TYPE_I8 || type == GGML_TYPE_F32 || type == GGML_TYPE_I32;
}

bool ggml_cuda_tt_q8_head_screen_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_Q8_HEAD_SCREEN)) {
        return false;
    }

    // the rows are decoded with one element per lane
    const int device = ggml_cuda_get_device();
    if (ggml_cuda_info().devices[device].warp_size != 32) {
        return false;
    }

    const int32_t n_in = ggml_tt_get_param_i32(op, GGML_TT_PARAM_HS_N_IN);

    const ggml_tensor * planes = op->src[0];
    const ggml_tensor * x      = op->src[1];
    const ggml_tensor * keep   = op->src[2];

    if (planes == NULL || x == NULL || keep == NULL) {
        return false;
    }
    if (!tt_hs_type_ok(planes->type) || !tt_hs_type_ok(x->type) || !tt_hs_type_ok(keep->type)) {
        return false;
    }
    if (planes->type != GGML_TYPE_I8 || x->type != GGML_TYPE_F32 || keep->type != GGML_TYPE_I32) {
        return false;
    }
    if (!ggml_is_contiguous(planes) || !ggml_is_contiguous(x)) {
        return false;
    }
    if (n_in < 32 || n_in % 32 != 0) {
        return false;
    }
    if (planes->ne[0] != n_in/32*34 || planes->ne[2] != 1 || planes->ne[3] != 1) {
        return false;
    }
    if (planes->ne[1] < 1) {
        return false;
    }
    if (x->ne[0] != n_in || x->ne[1] < 1 || x->ne[1] > TT_HS_MAX_N || x->ne[2] != 1 || x->ne[3] != 1) {
        return false;
    }
    if (keep->ne[0] != x->ne[1] || keep->ne[1] != 1 || keep->ne[2] != 1 || keep->ne[3] != 1) {
        return false;
    }

    return true;
}

void ggml_cuda_tt_q8_head_screen(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_tt_q8_head_screen_supported(dst));

    const int32_t n_in  = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HS_N_IN);
    const int32_t flags = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_HS_FLAGS);

    const ggml_tensor * planes = dst->src[0];
    const ggml_tensor * x      = dst->src[1];
    const ggml_tensor * keep   = dst->src[2];

    const int n_rows = planes->ne[1];
    const int nb     = n_in/32;
    const int n      = x->ne[1];
    const int ne0    = dst->ne[0];

    const int device = ggml_cuda_get_device();
    const int warp_size = ggml_cuda_info().devices[device].warp_size;

    // the scratch: the quantized activation, its scales and the thresholds
    ggml_cuda_pool_alloc<char> scratch(ctx.pool(), (size_t) n_in*n*sizeof(int8_t) + (size_t) nb*n*sizeof(float) + (size_t) n*sizeof(double));
    int8_t * y   = (int8_t *) scratch.get();
    float  * dy  = (float *) (y + (size_t) n_in*n);
    double * tau = (double *) (dy + (size_t) nb*n);

    {
        const dim3 block_nums(nb, n, 1);
        const dim3 block_dims(32, 1, 1);
        ggml_cuda_kernel_launch(tt_hs_quant_act, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream()),
            (const float *) x->data, y, dy, n_in, nb, n);
    }

    {
        const dim3 block_nums(1, 1, 1);
        const dim3 block_dims(32, 1, 1);
        ggml_cuda_kernel_launch(tt_hs_init, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream()),
            tau, n);
    }

    {
        const int nwarps = TT_HS_NWARPS;
        const dim3 block_dims(nwarps*warp_size, 1, 1);
        const dim3 block_nums((n_rows + TT_HS_ROWS_PER_CTA - 1)/TT_HS_ROWS_PER_CTA, 1, 1);
        const size_t shmem = (size_t) TT_HS_NWARPS*TT_HS_MAX_N*TT_HS_TOPK*sizeof(double);
        ggml_cuda_kernel_launch(tt_hs_screen, ggml_cuda_kernel_launch_params(block_nums, block_dims, shmem, ctx.stream()),
            (const uint8_t *) planes->data, y, dy, tau, n_rows, nb, n, n_in, (const int32_t *) keep->data);
    }

    {
        const int nwarps = TT_HS_NWARPS;
        const dim3 block_dims(nwarps*warp_size, 1, 1);
        const dim3 block_nums((n_rows + TT_HS_ROWS_PER_CTA - 1)/TT_HS_ROWS_PER_CTA, 1, 1);
        ggml_cuda_kernel_launch(tt_hs_exact, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream()),
            (const uint8_t *) planes->data, y, dy, tau, (float *) dst->data, n_rows, ne0, nb, n, n_in,
            (const int32_t *) keep->data);
    }

    if (flags & 1) {
        const dim3 block_nums(n, 1, 1);
        const dim3 block_dims(256, 1, 1);
        ggml_cuda_kernel_launch(tt_hs_lse, ggml_cuda_kernel_launch_params(block_nums, block_dims, 0, ctx.stream()),
            (const float *) dst->data, (float *) dst->data + n_rows, n_rows, ne0, n);
    }
}
