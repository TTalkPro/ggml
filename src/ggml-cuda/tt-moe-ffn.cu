#include "tt-ops.cuh"
#include "mmq-config.cuh"

#include "ggml-tt.h"
#include "mma.cuh"

#include <cstdint>

// tt_moe_ffn: the NVFP4 routed expert FFN for T <= 8 tokens (S-69 K4).
//
// The semantics are defined by the CPU reference (src/ggml-cpu/tt-ops.cpp) and
// documented on ggml_tt_moe_ffn (include/ggml-tt.h). The design follows the split
// of the basalt expert kernels (rewritten, no code taken): three kernels on the
// stream, the tokens of a window are the columns of the mma, so the result of a
// token does not depend on the other tokens of the window (bitwise T invariance).
//
//   gate_up  one CTA per (expert, 64 rows): the token activations are staged in
//            shared memory per 64-value block, the NVFP4 weights are decoded
//            straight from global memory into the mma A fragments
//            (cvt.rn.f16x2.e2m1x2, the sub-block scale is folded into the f16
//            weights, which is exact), gate and up run the same tiles, the
//            SwiGLU epilogue writes h[e, r, t] as f16.
//   down     one CTA per (expert, 64 rows): down_e @ h with the same tiles, the
//            result is written to acc[(j, t), o] for every slot (j, t) that
//            routes to the expert.
//   reduce   the weighted sum over the slots in the fixed order j = 0..k-1 plus
//            the shared expert.
//
// Every CTA scans ids itself (k*T <= 64 values) and exits if no slot routes to
// its expert. All kernels go through ggml_cuda_kernel_launch (the PDL attribute
// is set for PTX >= 90) and start with ggml_cuda_pdl_sync() because they consume
// the results of the previous kernel and the inputs may have been written by the
// kernel before.
//
// NVFP4 block: 64 values = 4 sub-blocks of 16 with one UE4M3 scale each, 32
// bytes of packed e2m1. Byte qs[8*s + jj] holds the values 16*s + jj (low nibble)
// and 16*s + jj + 8 (high nibble). With the k16 mma steps aligned to the
// sub-blocks, lane m of a quad needs the two bytes 8*s + 2*m and 8*s + 2*m + 1
// of a row for its A fragment.

#define TT_MOE_T_MAX      8
#define TT_MOE_ROWS       64   // weight rows per CTA (4 warps x 16 rows)
#define TT_MOE_SA_STRIDE  72  // 64 + 8: the B fragment loads of the 8 tokens are then conflict free
#define TT_MOE_THREADS    128  // 4 warps per CTA

// gate_up: one CTA per (expert, 16 rows), the 4 warps of the CTA split the
// contraction (d) into 4 parts. The rows alone do not fill the card: only 8
// experts are routed, so 8 x 512 = 4096 rows = 256 warps, which is 7 warps
// per SM on a 36 SM card - not enough memory level parallelism to reach the
// bandwidth of the down kernel (which has 4x more rows and 1024 warps). The
// split of the contraction gives 4x more warps over the same weights.
#define TT_MOE_GU_WARPS   4
#define TT_MOE_GU_ROWS    16  // one mma tile of rows

// The kernels are declared for every architecture (the host side needs them for
// the launch), the bodies that use the e2m1 cvt are only compiled for Blackwell.

namespace tt_moe_ffn_kernels {

using namespace ggml_cuda_mma;

using a_tile = tile<16, 8, half2>;
using b_tile = tile<8, 8, half2>;
using d_tile = tile<16, 8, float>;

// the two e2m1 values of a byte: .lo = low nibble, .hi = high nibble
static __device__ __forceinline__ half2 cvt_fp4x2(uint32_t b) {
#if defined(BLACKWELL_MMA_AVAILABLE)
uint32_t r;
asm("{ .reg .b8 lo, hi;\n"
    " mov.b16 {lo, hi}, %1;\n"
    " cvt.rn.f16x2.e2m1x2 %0, lo; }\n"
    : "=r"(r) : "h"((uint16_t) b));
return *reinterpret_cast<half2 *>(&r);
#else
    GGML_UNUSED(b);
    NO_DEVICE_CODE;
    return __float2half2_rn(0.0f);
#endif
}

// the A fragment values of one row for the sub-block s of lane m (quad index):
// k = 16*s + 2*m + {0, 1} (lo) and k + 8 (hi), the sub-block scale folded in
static __device__ __forceinline__ void a_frag(const block_nvfp4 * blk, int s, int m, half2 & lo, half2 & hi) {
    const uint16_t qs = *(const uint16_t *) (blk->qs + 8*s + 2*m);
    const half2   sc = __half2half2(__float2half(2.0f*ggml_cuda_ue4m3_to_fp32(blk->d[s])));
    const half2   c0 = __hmul2(cvt_fp4x2(qs & 0xff), sc);
    const half2   c1 = __hmul2(cvt_fp4x2(qs >> 8), sc);
    lo = __halves2half2(__low2half(c0),  __low2half(c1));
    hi = __halves2half2(__high2half(c0), __high2half(c1));
}

// one CTA: expert blockIdx.y, the 16 rows [16*blockIdx.x, +16) of gate and up.
// The 4 warps of the CTA split the contraction: warp w sums the blocks
// [w*kbw, (w+1)*kbw) and the partial sums are added through shared memory at
// the end. The rows alone do not fill the card (only 8 experts are routed, so
// 8 x 512 rows = 256 warps = 7 warps per SM on a 36 SM card), the split gives
// 4x more warps over the same weights.
template <bool HAS_SCALES>
static __global__ __launch_bounds__(32*TT_MOE_GU_WARPS) void tt_moe_ffn_gate_up(
        const float * x,
        const int32_t * ids,
        const block_nvfp4 * gate,
        const block_nvfp4 * up,
        const float * scales,
        half * h,
        const int e_total,
        const int k,
        const int t,
        const int d,
        const int ff) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    ggml_cuda_pdl_sync();

    const int e   = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int m     = lane % 4;

    // the tokens routed to this expert (ids is [k, T]: slot idx belongs to
    // token idx / k). Only warp 0 scans ids: the scan used to run in every
    // thread with a runtime idx/k division per element, which dominated the
    // 7936 empty CTAs of the (ff/16, 256) grid. The mask is broadcast through
    // shared memory.
    __shared__ uint32_t s_used;
    if (warp == 0) {
        uint32_t u = 0;
        for (int tok = 0; tok < t; tok++) {
            for (int j = lane; j < k; j += WARP_SIZE) {
                u |= (uint32_t) (ids[j + k*tok] == e) << tok;
            }
        }
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off /= 2) {
            u |= __shfl_xor_sync(0xffffffff, u, off);
        }
        if (lane == 0) {
            s_used = u;
        }
    }
    __syncthreads();
    const uint32_t used = s_used;
    if (used == 0) {
        return;
    }

    const float sg = HAS_SCALES ? scales[e]           : 1.0f;
    const float su = HAS_SCALES ? scales[e_total + e] : 1.0f;

    const int64_t db  = d / QK_NVFP4;               // blocks per row
    const int64_t kbw = db / TT_MOE_GU_WARPS;       // blocks per warp
    const int64_t kb0 = warp*kbw;

    // the rows of this lane: row_l and row_l + 8
    const int row_l = TT_MOE_GU_ROWS*blockIdx.x + lane/4;
    const int64_t eb = (int64_t) e*d*ff / QK_NVFP4;
    const block_nvfp4 * ga = gate + row_l*db + eb;
    const block_nvfp4 * ua = up   + row_l*db + eb;

    // one accumulator per sub-block: the four mma of a block are then
    // independent, the accumulator dependency chain is 4x shorter
    d_tile dg[QK_NVFP4/QK_NVFP4_SUB] = {};
    d_tile du[QK_NVFP4/QK_NVFP4_SUB] = {};

    // the columns of the mma are the tokens; x is [d, T] f32 and is read by
    // every CTA of every expert, so it stays in L1/L2 and is converted on the
    // fly (the unused columns t < 8 read token 0, their results are dropped by
    // the epilogue)
    const int tok = lane/4 < t ? lane/4 : 0;

    // the weights of the next block are prefetched while the current block is
    // converted and multiplied (the a_frag loads are the latency critical path)
    a_tile ag_n;
    a_tile au_n;
    a_frag(ga + kb0,        0, m, ag_n.x[0], ag_n.x[2]);
    a_frag(ga + kb0 + 8*db, 0, m, ag_n.x[1], ag_n.x[3]);
    a_frag(ua + kb0,        0, m, au_n.x[0], au_n.x[2]);
    a_frag(ua + kb0 + 8*db, 0, m, au_n.x[1], au_n.x[3]);

    for (int64_t kb = kb0; kb < kb0 + kbw; kb++) {
        const float * xb = x + kb*QK_NVFP4 + (int64_t) tok*d;
        a_tile ag = ag_n;
        a_tile au = au_n;
        if (kb + 1 < kb0 + kbw) {
            a_frag(ga + kb + 1,        0, m, ag_n.x[0], ag_n.x[2]);
            a_frag(ga + kb + 1 + 8*db, 0, m, ag_n.x[1], ag_n.x[3]);
            a_frag(ua + kb + 1,        0, m, au_n.x[0], au_n.x[2]);
            a_frag(ua + kb + 1 + 8*db, 0, m, au_n.x[1], au_n.x[3]);
        }
#pragma unroll
        for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; s++) {
            a_tile ag_s;
            a_tile au_s;
            b_tile b;
            if (s == 0) {
                ag_s = ag;
                au_s = au;
            } else {
                a_frag(ga + kb,        s, m, ag_s.x[0], ag_s.x[2]);
                a_frag(ga + kb + 8*db, s, m, ag_s.x[1], ag_s.x[3]);
                a_frag(ua + kb,        s, m, au_s.x[0], au_s.x[2]);
                a_frag(ua + kb + 8*db, s, m, au_s.x[1], au_s.x[3]);
            }
            const float2 x0 = *(const float2 *) (xb + 16*s + 2*m);
            const float2 x1 = *(const float2 *) (xb + 16*s + 8 + 2*m);
            b.x[0] = __floats2half2_rn(x0.x, x0.y);
            b.x[1] = __floats2half2_rn(x1.x, x1.y);
            mma(dg[s], ag_s, b);
            mma(du[s], au_s, b);
        }
    }

    // the partial sums of the warps: sp[row within the tile][token][warp],
    // D.x[l] is row lane/4 + 8*(l/2) of the tile, column 2*m + (l % 2)
    __shared__ float spg[TT_MOE_GU_ROWS][TT_MOE_T_MAX][TT_MOE_GU_WARPS];
    __shared__ float spu[TT_MOE_GU_ROWS][TT_MOE_T_MAX][TT_MOE_GU_WARPS];
#pragma unroll
    for (int l = 0; l < 4; l++) {
        float g = 0.0f;
        float u = 0.0f;
#pragma unroll
        for (int q = 0; q < QK_NVFP4/QK_NVFP4_SUB; q++) {
            g += dg[q].x[l];
            u += du[q].x[l];
        }
        spg[lane/4 + (l/2)*8][2*m + (l % 2)][warp] = g;
        spu[lane/4 + (l/2)*8][2*m + (l % 2)][warp] = u;
    }
    __syncthreads();

    // SwiGLU epilogue: the partial sums are added in the order of the warps
    half * he = h + (int64_t) e*ff*t;
#pragma unroll
    for (int l = 0; l < 4; l++) {
        const int tok = 2*m + (l % 2);
        if (tok < t && (used & (1u << tok))) {
            float g = 0.0f;
            float u = 0.0f;
#pragma unroll
            for (int w = 0; w < TT_MOE_GU_WARPS; w++) {
                g += spg[lane/4 + (l/2)*8][tok][w];
                u += spu[lane/4 + (l/2)*8][tok][w];
            }
            g = sg*g;
            u = su*u;
            he[(row_l + (l/2)*8)*t + tok] = __float2half((g/(1.0f + expf(-g)))*u);
        }
    }
#else
    GGML_UNUSED_VARS(x, ids, gate, up, scales, h, e_total, k, t, d, ff);
    NO_DEVICE_CODE;
#endif
}

// one CTA: expert blockIdx.y, the rows [64*blockIdx.x, +64) of down
static __global__ __launch_bounds__(TT_MOE_THREADS) void tt_moe_ffn_down(
        const int32_t * ids,
        const half * h,
        const block_nvfp4 * down,
        float * acc,
        const int k,
        const int t,
        const int d,
        const int ff) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    ggml_cuda_pdl_sync();

    const int e   = blockIdx.y;
    const int tid = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    // only warp 0 scans ids (see the gate_up kernel), broadcast through shared
    __shared__ uint32_t s_used;
    if (warp == 0) {
        uint32_t u = 0;
        for (int tok = 0; tok < t; tok++) {
            for (int j = lane; j < k; j += WARP_SIZE) {
                u |= (uint32_t) (ids[j + k*tok] == e) << tok;
            }
        }
#pragma unroll
        for (int off = WARP_SIZE/2; off > 0; off /= 2) {
            u |= __shfl_xor_sync(0xffffffff, u, off);
        }
        if (lane == 0) {
            s_used = u;
        }
    }
    __syncthreads();
    if (s_used == 0) {
        return;
    }

    const int row_a = TT_MOE_ROWS*blockIdx.x + 16*warp + lane/4;
    const int m     = lane % 4;
    const int64_t fb = ff / QK_NVFP4;
    const block_nvfp4 * wb = down + row_a*fb + (int64_t) e*ff*d / QK_NVFP4;
    const half * he = h + (int64_t) e*ff*t;

    __shared__ half sa[TT_MOE_T_MAX][TT_MOE_SA_STRIDE];
    for (int i = tid; i < TT_MOE_T_MAX*TT_MOE_SA_STRIDE; i += TT_MOE_THREADS) {
        ((half *) sa)[i] = __float2half(0.0f);
    }
    __syncthreads();

    d_tile dd = {};

    for (int64_t kb = 0; kb < fb; kb++) {
        // the tokens of a row of h are contiguous: the loop walks the tokens
        // first so that the loads of a warp are contiguous (the rows of h are
        // strided by t, walking the rows first would fetch 16 B sectors for
        // 2 B of data when t = 8)
        for (int i = tid; i < t*QK_NVFP4; i += TT_MOE_THREADS) {
            const int tt = i % t;
            const int kk = i / t;
            sa[tt][kk] = he[(kb*QK_NVFP4 + kk)*t + tt];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < QK_NVFP4/QK_NVFP4_SUB; s++) {
            a_tile a;
            b_tile b;
            a_frag(wb + kb,        s, m, a.x[0], a.x[2]);
            a_frag(wb + kb + 8*fb, s, m, a.x[1], a.x[3]);
            b.x[0] = *(const half2 *) (sa[lane/4] + 16*s + 2*m);
            b.x[1] = *(const half2 *) (sa[lane/4] + 16*s + 8 + 2*m);
            mma(dd, a, b);
        }
        __syncthreads();
    }

    // the slot (j, tok) = (idx % k, idx / k) routes to this expert: write its rows of acc[j, tok]
    for (int idx = 0; idx < k*t; idx++) {
        if (ids[idx] != e) {
            continue;
        }
        const int j   = idx % k;
        const int tok = idx / k;
#pragma unroll
        for (int l = 0; l < 4; l++) {
            if (tok == 2*m + (l % 2)) {
                acc[(size_t) (j*t + tok)*d + row_a + (l/2)*8] = dd.x[l];
            }
        }
    }
#else
    GGML_UNUSED_VARS(ids, h, down, acc, k, t, d, ff);
    NO_DEVICE_CODE;
#endif
}

// one CTA: 256 rows of one token, the slots are summed in the order j = 0..k-1
template <bool HAS_SCALES, bool HAS_SH>
static __global__ void __launch_bounds__(256) tt_moe_ffn_reduce(
        const int32_t * ids,
        const float * wts,
        const float * acc,
        const float * scales,
        const float * sh,
        const float * sh_gate,
        float * dst,
        const int e_total,
        const int k,
        const int t,
        const int d) {
#if defined(BLACKWELL_MMA_AVAILABLE)
    ggml_cuda_pdl_sync();

    const int tok = blockIdx.y;
    const int o   = 256*blockIdx.x + threadIdx.x;

    float y = 0.0f;
    for (int j = 0; j < k; j++) {
        const int e = ids[j + k*tok];
        if (e >= 0) {
            const float sd = HAS_SCALES ? scales[2*e_total + e] : 1.0f;
            y += wts[j + k*tok]*sd*acc[(size_t) (j*t + tok)*d + o];
        }
    }
    if (HAS_SH) {
        y += sh[o + (size_t) tok*d]*(1.0f/(1.0f + expf(-sh_gate[tok])));
    }
    dst[o + (size_t) tok*d] = y;
#else
    GGML_UNUSED_VARS(ids, wts, acc, scales, sh, sh_gate, dst, e_total, k, t, d);
    NO_DEVICE_CODE;
#endif
}

} // namespace tt_moe_ffn_kernels

using namespace tt_moe_ffn_kernels;

static void tt_moe_ffn_launch(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const int t, const int d, const int ff, const int k, const int64_t e, const bool has_scales, const bool has_sh) {
    const float * x         = (const float *) dst->src[0]->data;
    const int32_t * ids     = (const int32_t *) dst->src[1]->data;
    const float * wts       = (const float *) dst->src[2]->data;
    const block_nvfp4 * gate = (const block_nvfp4 *) dst->src[3]->data;
    const block_nvfp4 * up   = (const block_nvfp4 *) dst->src[4]->data;
    const block_nvfp4 * down = (const block_nvfp4 *) dst->src[5]->data;
    const float * scales    = has_scales ? (const float *) dst->src[6]->data : nullptr;
    const float * sh        = has_sh ? (const float *) dst->src[7]->data : nullptr;
    const float * sh_gate   = has_sh ? (const float *) dst->src[8]->data : nullptr;

    // h[e, r, t] f16 (the SwiGLU output of the expert), acc[(j, t), o] f32 (the
    // down output of the slot before the weights)
    ggml_cuda_pool_alloc<half>  h(ctx.pool(), (size_t) e*ff*t);
    ggml_cuda_pool_alloc<float> acc(ctx.pool(), (size_t) k*t*d);

    const int e_total = (int) e;
    const cudaStream_t stream = ctx.stream();
    const dim3 grid_gu(ff / TT_MOE_GU_ROWS, (unsigned) e);
    const dim3 grid_dn(d / TT_MOE_ROWS,  (unsigned) e);
    const dim3 grid_rd(d / 256, (unsigned) t);
    const dim3 block(TT_MOE_THREADS);

    if (has_scales) {
        ggml_cuda_kernel_launch(
            tt_moe_ffn_gate_up<true>,
            ggml_cuda_kernel_launch_params(grid_gu, block, 0, stream),
            x, ids, gate, up, scales, h.get(), e_total, k, t, d, ff);
    } else {
        ggml_cuda_kernel_launch(
            tt_moe_ffn_gate_up<false>,
            ggml_cuda_kernel_launch_params(grid_gu, block, 0, stream),
            x, ids, gate, up, scales, h.get(), e_total, k, t, d, ff);
    }

    ggml_cuda_kernel_launch(
        tt_moe_ffn_down,
        ggml_cuda_kernel_launch_params(grid_dn, block, 0, stream),
        ids, (const half *) h.get(), down, acc.get(), k, t, d, ff);

    if (has_scales) {
        if (has_sh) {
            ggml_cuda_kernel_launch(
                tt_moe_ffn_reduce<true, true>,
                ggml_cuda_kernel_launch_params(grid_rd, dim3(256), 0, stream),
                ids, wts, acc.get(), scales, sh, sh_gate, (float *) dst->data, e_total, k, t, d);
        } else {
            ggml_cuda_kernel_launch(
                tt_moe_ffn_reduce<true, false>,
                ggml_cuda_kernel_launch_params(grid_rd, dim3(256), 0, stream),
                ids, wts, acc.get(), scales, sh, sh_gate, (float *) dst->data, e_total, k, t, d);
        }
    } else {
        if (has_sh) {
            ggml_cuda_kernel_launch(
                tt_moe_ffn_reduce<false, true>,
                ggml_cuda_kernel_launch_params(grid_rd, dim3(256), 0, stream),
                ids, wts, acc.get(), scales, sh, sh_gate, (float *) dst->data, e_total, k, t, d);
        } else {
            ggml_cuda_kernel_launch(
                tt_moe_ffn_reduce<false, false>,
                ggml_cuda_kernel_launch_params(grid_rd, dim3(256), 0, stream),
                ids, wts, acc.get(), scales, sh, sh_gate, (float *) dst->data, e_total, k, t, d);
        }
    }
}

bool ggml_cuda_tt_moe_ffn_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_MOE_FFN)) {
        return false;
    }

    const ggml_tensor * x        = op->src[0];
    const ggml_tensor * ids      = op->src[1];
    const ggml_tensor * wts      = op->src[2];
    const ggml_tensor * gate     = op->src[3];
    const ggml_tensor * up       = op->src[4];
    const ggml_tensor * down     = op->src[5];
    const ggml_tensor * scales   = op->src[6]; // optional
    const ggml_tensor * sh       = op->src[7]; // optional
    const ggml_tensor * sh_gate  = op->src[8]; // optional

    if ((sh == NULL) != (sh_gate == NULL)) {
        return false;
    }

    if (op->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        wts->type != GGML_TYPE_F32 || gate->type != GGML_TYPE_NVFP4 || up->type != GGML_TYPE_NVFP4 ||
        down->type != GGML_TYPE_NVFP4 ||
        (scales != NULL && scales->type != GGML_TYPE_F32) ||
        (sh != NULL && (sh->type != GGML_TYPE_F32 || sh_gate->type != GGML_TYPE_F32))) {
        return false;
    }

    const int64_t d  = x->ne[0];
    const int64_t t  = x->ne[1];
    const int64_t k  = ids->ne[0];
    const int64_t e  = gate->ne[2];
    const int64_t ff = gate->ne[1];
    const int32_t t_max = ggml_tt_get_param_i32(op, GGML_TT_PARAM_FFN_T_MAX);
    const int32_t flags = ggml_tt_get_param_i32(op, GGML_TT_PARAM_FFN_FLAGS);

    if (x->ne[2] != 1 || x->ne[3] != 1 ||
        ids->ne[1] != t || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        wts->ne[0] != 1 || wts->ne[1] != k || wts->ne[2] != t || wts->ne[3] != 1 ||
        gate->ne[0] != d || up->ne[0] != d || up->ne[1] != ff || up->ne[2] != e ||
        gate->ne[3] != 1 || up->ne[3] != 1 ||
        down->ne[0] != ff || down->ne[1] != d || down->ne[2] != e || down->ne[3] != 1 ||
        op->ne[0] != d || op->ne[1] != t || op->ne[2] != 1 || op->ne[3] != 1 ||
        (scales != NULL && (scales->ne[0] != 3 || scales->ne[1] != e || scales->ne[2] != 1 || scales->ne[3] != 1)) ||
        (sh != NULL && (sh->ne[0] != d || sh->ne[1] != t || sh->ne[2] != 1 || sh->ne[3] != 1 ||
                        sh_gate->ne[0] != 1 || sh_gate->ne[1] != t || sh_gate->ne[2] != 1 || sh_gate->ne[3] != 1))) {
        return false;
    }

    // the kernel is built for 64-row tiles of whole NVFP4 blocks and a window of at most 8 tokens
    if (d < 256 || d % 256 != 0 || ff < 256 || ff % 256 != 0 || k < 1 || e < 1 ||
        t < 1 || t > t_max || t_max > TT_MOE_T_MAX ||
        ((flags & 1) != 0) != (sh != NULL) || (sh == NULL) != (sh_gate == NULL)) {
        return false;
    }

    // the kernels are only compiled for Blackwell (the e2m1 cvt and the f16 mma)
    const int device = ggml_cuda_get_device();
    if (!blackwell_mma_available(ggml_cuda_info().devices[device].cc)) {
        return false;
    }

    return ggml_is_contiguous(x) && ggml_is_contiguous(ids) && ggml_is_contiguous(wts) &&
        ggml_is_contiguous(gate) && ggml_is_contiguous(up) && ggml_is_contiguous(down) &&
        ggml_is_contiguous(op) &&
        (scales == NULL || ggml_is_contiguous(scales)) &&
        (sh == NULL || (ggml_is_contiguous(sh) && ggml_is_contiguous(sh_gate)));
}

void ggml_cuda_tt_moe_ffn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];

    tt_moe_ffn_launch(ctx, dst,
        (int) x->ne[1], (int) x->ne[0], (int) dst->src[3]->ne[1], (int) dst->src[1]->ne[0],
        dst->src[3]->ne[2], dst->src[6] != nullptr, dst->src[7] != nullptr);
}
