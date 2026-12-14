#include "tt-ops.cuh"

#include "ggml-tt.h"

#include <cstdint>

// tt_gdn_step: the fused GDN single step (S-69 K5).
//
// The semantics are defined by the CPU reference (src/ggml-cpu/tt-ops.cpp) and
// documented on ggml_tt_gdn_step (include/ggml-tt.h). The kernels follow the
// split of the basalt fused_gdn kernel: the front end (conv + SiLU + l2 norm of
// q/k, one CTA per head of 128 channels, CTA 0 also computes the gates) and the
// recurrence + output norm (one CTA per v head, the state in registers). The
// recurrence numerics are the same as gated_delta_net.cu.
//
// Both kernels go through ggml_cuda_kernel_launch (the PDL attribute is set for
// PTX >= 90), so both start with ggml_cuda_pdl_sync() before they consume the
// results of the previous kernel.

#define TT_GDN_HEAD_SIZE 128  // kd == vd == 128 (enforced by supported)
#define TT_GDN_LPC       4    // lanes per state column in the recurrence
#define TT_GDN_CPW       8    // state columns per warp
#define TT_GDN_NWARP_128 (TT_GDN_HEAD_SIZE / WARP_SIZE)  // warps of the front end CTAs
#define TT_GDN_THREADS   (TT_GDN_LPC*TT_GDN_CPW*(TT_GDN_HEAD_SIZE/TT_GDN_CPW))
#define TT_GDN_NWARP     (TT_GDN_THREADS / WARP_SIZE)     // warps of the recurrence CTAs

static __device__ __forceinline__ float tt_gdn_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float tt_gdn_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float tt_gdn_softplus(float x) {
    return x > 20.0f ? x : log1pf(expf(x));
}

// block-wide sum of the per-thread values (blockDim.x == TT_GDN_HEAD_SIZE)
static __device__ __forceinline__ float tt_gdn_block_sum(float v, float * warp_ss) {
    const int tid = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;

    v = warp_reduce_sum(v);
    if (lane == 0) {
        warp_ss[warp] = v;
    }
    __syncthreads();
    float sum = 0.0f;
    for (int w = 0; w < TT_GDN_NWARP_128; w++) {
        sum += warp_ss[w];
    }
    return sum;
}

// front end: conv + SiLU (+ l2 norm of q/k), CTA 0 also computes the gates.
// one CTA owns 128 channels of one q/k/v head, so the l2 norm stays in the block.
static __global__ void tt_gdn_conv(
        const float   * qkvz,
        const float   * ba,
        const float   * conv_w,
        const float   * consts,
        float         * conv_state,
        const float   * pend,
        const int32_t * n_rep,
        float         * scratch,
        const int      hk,
        const int      hv,
        const int      conv_k,
        const int      conv_dim,
        const int      rows,
        const int      t,
        const int      n_pend,
        const int      gate_silu,
        const int      inplace,
        const float    eps_l2) {

    ggml_cuda_pdl_sync();

    constexpr int head_size = TT_GDN_HEAD_SIZE;

    const int b    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int n_r  = n_rep != nullptr ? *n_rep : 0;
    const int n_rs = n_r + t;
    const int pend_rows = rows + 2*hv; // a pend row: qkvz row | beta | alpha

    float * s_qkv = scratch;                     // [conv_dim, n_rs] post silu (q/k post l2)
    float * s_zg  = s_qkv + (size_t) conv_dim*n_rs; // [hv*vd, n_rs] the z gate
    float * s_gb  = s_zg + (size_t) hv*head_size*n_rs; // [2*hv, n_rs]: beta, then the gate

    int   head;
    int64_t base;
    bool  is_qk;
    if (b < hk) {
        head = b;        base = (int64_t) head*head_size;             is_qk = true;
    } else if (b < 2*hk) {
        head = b - hk;   base = (int64_t) hk*head_size + head*head_size; is_qk = true;
    } else {
        head = b - 2*hk; base = 2*(int64_t) hk*head_size + head*head_size; is_qk = false;
    }
    const int64_t c = base + tid;

    // the rows of sequence step r: the pend rows first, then the window rows
    auto row_ptr = [&](int r) -> const float * {
        return r < n_r ? pend + (size_t) r*pend_rows : qkvz + (size_t) (r - n_r)*rows;
    };

    for (int r = 0; r < n_rs; r++) {
        const float * row = row_ptr(r);
        const float x = row[c];

        float acc = 0.0f;
        for (int l = 0; l < conv_k; l++) {
            const float xv = l < conv_k - 1 ? conv_state[l*conv_dim + c] : x;
            acc += conv_w[c + l*conv_dim]*xv;
        }
        s_qkv[c + (size_t) r*conv_dim] = tt_gdn_silu(acc);

        if (inplace) {
            for (int l = 0; l < conv_k - 2; l++) {
                conv_state[l*conv_dim + c] = conv_state[(l + 1)*conv_dim + c];
            }
            conv_state[(conv_k - 2)*conv_dim + c] = x;
        }
    }

    __shared__ float warp_ss[TT_GDN_NWARP_128];

    if (is_qk) {
        for (int r = 0; r < n_rs; r++) {
            const float v = s_qkv[c + (size_t) r*conv_dim];
            const float ss = tt_gdn_block_sum(v*v, warp_ss);
            s_qkv[c + (size_t) r*conv_dim] = v*rsqrtf(ss + eps_l2);
            __syncthreads();
        }
    }

    if (b == 0) {
        // beta / gate per v head and sequence step (pend rows carry their own beta / alpha)
        for (int r = 0; r < n_rs; r++) {
            const float * row = r < n_r ? pend + (size_t) r*pend_rows : nullptr;
            const float * bar = ba + (size_t) (r - n_r)*2*hv;
            for (int h = tid; h < hv; h += head_size) {
                const float beta_raw  = row != nullptr ? row[rows + h]       : bar[h];
                const float alpha_raw = row != nullptr ? row[rows + hv + h] : bar[hv + h];
                s_gb[h + (size_t) r*2*hv] = tt_gdn_sigmoid(beta_raw);
                s_gb[hv + h + (size_t) r*2*hv] = tt_gdn_softplus(alpha_raw + consts[h])*consts[hv + h];
            }
        }

        const int64_t nz = (int64_t) hv*head_size;
        for (int64_t idx = tid; idx < nz*n_rs; idx += head_size) {
            const int   r  = idx/nz;
            const int   zi = idx % nz;
            const float z  = row_ptr(r)[conv_dim + zi];
            s_zg[zi + (size_t) r*nz] = gate_silu ? tt_gdn_silu(z) : tt_gdn_sigmoid(z);
        }
    }
}

// the recurrence + the gated rmsnorm of the output; one CTA per v head, the state
// transposed in registers (M[col][i] = S[i][col]), like gated_delta_net.cu
static __global__ void __launch_bounds__(TT_GDN_LPC*TT_GDN_CPW*(TT_GDN_HEAD_SIZE/TT_GDN_CPW)) tt_gdn_rec(
        const float   * scratch,
        const float   * consts,
        const int32_t * n_rep,
        const float   * ssm_state,
        float         * ssm_state_out,
        float         * dst,
        const int      hk,
        const int      hv,
        const int      conv_dim,
        const int      t,
        const int      inplace,
        const float    scale,
        const float    eps_norm) {

    constexpr int vd  = TT_GDN_HEAD_SIZE;
    constexpr int lpc = TT_GDN_LPC;
    constexpr int rpl = vd/lpc; // rows per lane

    const int h   = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid / WARP_SIZE;
    const int lane = tid % WARP_SIZE;
    const int col  = warp*TT_GDN_CPW + lane/lpc;
    const int lic  = lane % lpc;

    const int n_r  = n_rep != nullptr ? *n_rep : 0;
    const int n_rs = n_r + t;

    const float * s_qkv = scratch;
    const float * s_zg  = scratch + (size_t) conv_dim*n_rs;
    const float * s_gb  = s_zg + (size_t) hv*vd*n_rs;

    float s_sh[rpl];
    // the state is not written by the front end, it can be loaded before pdl_sync
    for (int r = 0; r < rpl; r++) {
        const int i = r*lpc + lic;
        s_sh[r] = ssm_state[(size_t) h*vd*vd + i*vd + col];
    }

    ggml_cuda_pdl_sync();

    __shared__ float o_sh[vd];
    __shared__ float red[TT_GDN_NWARP]; // one partial per warp

    const int   khead  = h / (hv/hk);
    const int   q_base = khead*vd;
    const int   k_base = hk*vd + khead*vd;
    const int   v_base = 2*hk*vd + h*vd;

    for (int r = 0; r < n_rs; r++) {
        const float * q_row = s_qkv + q_base + (size_t) r*conv_dim;
        const float * k_row = s_qkv + k_base + (size_t) r*conv_dim;
        const float * v_row = s_qkv + v_base + (size_t) r*conv_dim;

        float k_s[rpl];
        float q_s[rpl];
        for (int rr = 0; rr < rpl; rr++) {
            const int i = rr*lpc + lic;
            k_s[rr] = k_row[i];
            q_s[rr] = q_row[i];
        }

        const float v_col  = v_row[col];
        const float beta   = s_gb[h + (size_t) r*2*hv];
        const float g      = expf(s_gb[hv + h + (size_t) r*2*hv]);

        float kv_shard = 0.0f;
        for (int rr = 0; rr < rpl; rr++) {
            kv_shard += s_sh[rr]*k_s[rr];
        }
        const float kv_col = warp_reduce_sum<lpc>(kv_shard);
        const float delta  = (v_col - g*kv_col)*beta;

        for (int rr = 0; rr < rpl; rr++) {
            s_sh[rr] = g*s_sh[rr] + k_s[rr]*delta;
        }

        if (r >= n_r) {
            float o_shard = 0.0f;
            for (int rr = 0; rr < rpl; rr++) {
                o_shard += s_sh[rr]*q_s[rr];
            }
            const float o_col = warp_reduce_sum<lpc>(o_shard)*scale;

            if (lic == 0) {
                o_sh[col] = o_col;
            }
            __syncthreads();

            float ss_local = lic == 0 ? o_sh[col]*o_sh[col] : 0.0f;
            ss_local = warp_reduce_sum(ss_local);
            if (lane == 0) {
                red[warp] = ss_local;
            }
            __syncthreads();

            float ss = 0.0f;
            for (int w = 0; w < TT_GDN_NWARP; w++) {
                ss += red[w];
            }
            const float inv = rsqrtf(ss/vd + eps_norm);
            const int   tt  = r - n_r;

            dst[(h*vd + col) + (size_t) tt*hv*vd] =
                o_sh[col]*inv*consts[2*hv + col]*s_zg[(size_t) h*vd + col + (size_t) r*hv*vd];

            __syncthreads();
        }
    }

    if (inplace) {
        for (int r = 0; r < rpl; r++) {
            const int i = r*lpc + lic;
            ssm_state_out[(size_t) h*vd*vd + i*vd + col] = s_sh[r];
        }
    }
}

bool ggml_cuda_tt_gdn_step_supported(const ggml_tensor * op) {
    if (ggml_cuda_tt_op_disabled(GGML_TT_OP_GDN_STEP)) {
        return false;
    }

    const ggml_tensor * qkvz      = op->src[0];
    const ggml_tensor * ba        = op->src[1];
    const ggml_tensor * conv_w    = op->src[2];
    const ggml_tensor * consts    = op->src[3];
    const ggml_tensor * conv_state = op->src[4];
    const ggml_tensor * ssm_state = op->src[5];
    const ggml_tensor * pend      = op->src[6];
    const ggml_tensor * n_rep     = op->src[7];

    if (op->type != GGML_TYPE_F32 || qkvz->type != GGML_TYPE_F32 || ba->type != GGML_TYPE_F32 ||
        conv_w->type != GGML_TYPE_F32 || consts->type != GGML_TYPE_F32 ||
        conv_state->type != GGML_TYPE_F32 || ssm_state->type != GGML_TYPE_F32 ||
        (pend != NULL && pend->type != GGML_TYPE_F32) ||
        (n_rep != NULL && n_rep->type != GGML_TYPE_I32)) {
        return false;
    }

    const int64_t hk     = ggml_tt_get_param_i32(op, GGML_TT_PARAM_GDN_HK);
    const int64_t hv     = ggml_tt_get_param_i32(op, GGML_TT_PARAM_GDN_HV);
    const int64_t kd     = ggml_tt_get_param_i32(op, GGML_TT_PARAM_GDN_KD);
    const int64_t conv_k = ggml_tt_get_param_i32(op, GGML_TT_PARAM_GDN_CONV_K);
    const int64_t vd     = op->ne[0]/hv;
    const int64_t conv_dim = 2*hk*kd + hv*vd;

    if (qkvz->ne[1] > 8 || qkvz->ne[0] != conv_dim + hv*vd || qkvz->ne[2] != 1 || qkvz->ne[3] != 1 ||
        ba->ne[0] != 2*hv || ba->ne[1] != qkvz->ne[1] ||
        conv_w->ne[0] != conv_dim || conv_w->ne[1] != conv_k ||
        consts->ne[0] != 2*hv + vd ||
        conv_state->ne[0] != (conv_k - 1)*conv_dim ||
        ssm_state->ne[0] != vd || ssm_state->ne[1] != vd || ssm_state->ne[2] != hv ||
        op->ne[0] != hv*vd || op->ne[1] != qkvz->ne[1]) {
        return false;
    }

    // the kernel layout needs 128-channel heads and a kernel length of 4
    if (kd != TT_GDN_HEAD_SIZE || vd != TT_GDN_HEAD_SIZE || conv_k != 4 ||
        hv < hk || hv % hk != 0) {
        return false;
    }

    const int32_t gate = ggml_tt_get_param_i32(op, GGML_TT_PARAM_GDN_GATE);
    const int32_t mode = ggml_tt_get_param_i32(op, GGML_TT_PARAM_GDN_MODE);
    if ((gate != 0 && gate != 1) || (mode != 0 && mode != 1)) {
        return false;
    }
    if (mode == 1 && (pend != NULL || n_rep != NULL)) {
        return false;
    }
    if ((pend == NULL) != (n_rep == NULL)) {
        return false;
    }
    if (pend != NULL && (pend->ne[0] != conv_dim + hv*vd + 2*hv || pend->ne[1] < 1 ||
                         n_rep->ne[0] != 1 || n_rep->ne[1] != 1)) {
        return false;
    }

    return ggml_is_contiguous(qkvz) && ggml_is_contiguous(ba) && ggml_is_contiguous(conv_w) &&
        ggml_is_contiguous(consts) && ggml_is_contiguous(conv_state) && ggml_is_contiguous(ssm_state) &&
        ggml_is_contiguous(op) && (pend == NULL || (ggml_is_contiguous(pend) && ggml_is_contiguous(n_rep)));
}

void ggml_cuda_tt_gdn_step(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * qkvz      = dst->src[0];
    const ggml_tensor * ba        = dst->src[1];
    const ggml_tensor * conv_w    = dst->src[2];
    const ggml_tensor * consts    = dst->src[3];
    const ggml_tensor * conv_state = dst->src[4];
    const ggml_tensor * ssm_state = dst->src[5];
    const ggml_tensor * pend      = dst->src[6];
    const ggml_tensor * n_rep     = dst->src[7];

    const int   hk       = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_HK);
    const int   hv       = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_HV);
    const int   conv_k   = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_CONV_K);
    const float eps_l2  = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_GDN_EPS_L2);
    const float eps_norm = ggml_tt_get_param_f32(dst, GGML_TT_PARAM_GDN_EPS_NORM);
    const int   gate     = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_GATE);
    const int   mode     = ggml_tt_get_param_i32(dst, GGML_TT_PARAM_GDN_MODE);

    const int     vd       = (int) (dst->ne[0]/hv);
    const int     conv_dim = 2*hk*TT_GDN_HEAD_SIZE + hv*TT_GDN_HEAD_SIZE;
    const int     rows     = conv_dim + hv*TT_GDN_HEAD_SIZE;
    const int     t        = (int) qkvz->ne[1];
    const int     n_pend   = pend != nullptr ? (int) pend->ne[1] : 0;
    const int64_t n_rs_max = n_pend + t;

    // [qkv conv_dim | zg hv*vd | gb 2*hv] per sequence step
    ggml_cuda_pool_alloc<float> scratch(ctx.pool(),
        (size_t) (conv_dim + (int64_t) hv*vd + 2*hv)*n_rs_max);

    ggml_cuda_kernel_launch(
        tt_gdn_conv,
        ggml_cuda_kernel_launch_params(2*hk + hv, TT_GDN_HEAD_SIZE, 0, ctx.stream()),
        (const float *) qkvz->data,
        (const float *) ba->data,
        (const float *) conv_w->data,
        (const float *) consts->data,
        (float *) conv_state->data,
        pend != nullptr ? (const float *) pend->data : nullptr,
        n_rep != nullptr ? (const int32_t *) n_rep->data : nullptr,
        scratch.get(),
        hk, hv, conv_k, conv_dim, rows, t, n_pend, gate, mode == 0, eps_l2);

    ggml_cuda_kernel_launch(
        tt_gdn_rec,
        ggml_cuda_kernel_launch_params(hv, TT_GDN_THREADS, 0, ctx.stream()),
        scratch.get(),
        (const float *) consts->data,
        n_rep != nullptr ? (const int32_t *) n_rep->data : nullptr,
        (const float *) ssm_state->data,
        (float *) ssm_state->data,
        (float *) dst->data,
        hk, hv, conv_dim, t, mode == 0,
        1.0f/sqrtf((float) vd),
        eps_norm);
}
