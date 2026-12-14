# 反馈：Keelson sextant 跑 NVFP4 Qwen4-35B-A3B 需要本 fork 提供的私有算子与核路径

- 日期：2026-12-14
- 来自：Keelson S-63（basalt 主干 `9388e424e` 研究）拆出的 S-64～S-69；Keelson 侧的设计在 `designs/basalt-nvfp4-decode.md` 与各任务的设计稿。
- 设计（本 fork）：[designs/private-ops.md](../designs/private-ops.md)
- 仓主定（Keelson【问 S-63b】）：本 fork **可以加私有算子，不给上游提 PR，但要持续合并上游**。

## 问题

同一张 RTX 5060 Ti 上，basalt 跑 NVFP4 Qwen4-35B-A3B 对话 213 tok/s，sextant 双卡按层切 81、单卡 51–63。逐项算字节后，差距的大头在 sextant 的投机解码与单卡放置，
但落到 fork 上的有这几件：

1. **一步的核太多**：sextant 一步约 3,000 个核（估算），basalt 约 740。HC 混合器用通用算子拼，每层约 36 个；GDN 前后的逐元素段一串小核；
   CUDA graph 按 512 节点分块捕获，PDL 跨不过分块边界；dense `mmvq` 在 wait 之前什么都不读、也不提前放行下一个核；加权归约与非连续 `concat` 没接 PDL。
2. **T = 2..8 的验证窗按行重读专家**：`mul_mat_vec_q_moe` 一个 warp 一个 token、各读各的专家（`mmvq.cu:975-1060`）；`mmq_few` 在 sm_120 上对 `MUL_MAT_ID` 要 ≥ 9 列才开，且不支持 NVFP4 带 ids。
3. **NVFP4 专家解码走 W4A8（激活先量化成 q8_1 + dp4a）**：basalt 用 `cvt.rn.f16x2.e2m1x2` 在寄存器里解成 f16 走 `mma.sync`（W4A16），gate / up 同 tile、SwiGLU 在尾声、4 级 `cp.async` 流水，单行就到峰值带宽约 82%。
   ggml 的 `block_nvfp4` 与 basalt 的专家块**逐字节相同**，可以原地读。
4. **单卡放不下专家时 GPU / CPU 串行**：要在一张 CUDA graph 里让 GPU 算命中的专家、CPU 同时算未命中的（图内门铃），取代 S-57 的每层槽池与本 fork 的 G2–G4 设计。
5. **词表头整读**：248,320 行每 token 读 0.5 GB；basalt 用位平面 + 6 位精确上界筛，只精算可能进 top-k 的行。

## 希望 fork 提供（细节见设计 §3）

| 来自 | 内容 | 形式 |
|---|---|---|
| S-64 K10b | `mmvq_moe_grouped`：T = 2..8 每个不同专家每窗只读一次（NVFP4 / Q4_K / Q8_0），带 gate/up/GLU 融合与 id = −1 | `MUL_MAT_ID` 的核路径（例外挂接） |
| S-65 D7（可选） | `tt_dyn_conv2`（DFlash 2 两抽头动态卷积）、`tt_candidate_path`（草稿选择器） | 内部算子 |
| S-66 | `tt_qwen4_hc_read`（HC 读：norm + down/inject + SiLU + up + 门控混合，可折上一层 MoE 汇合）、`tt_q8_head_screen`（Q8_0 头位平面筛 + 精算） | 内部算子 |
| S-68 | `tt_moe_route_publish` / `tt_moe_wait_combine` / `tt_moe_route_count`（全局专家池的图内门铃） | 内部算子 |
| S-69 | `tt_moe_ffn`（NVFP4 W4A16，sm_120a）、`tt_gdn_step`（GDN 单步融合）、`tt_qsa_select` / `tt_qsa_attn`（条件立）；K2：PDL 覆盖与 wait 前取权重 | 内部算子 + 上游核文件的登记改动 |

S-66 的第一刀不需要 fork：上游已有 `ggml_dsv4_hc_pre_gated` / `ggml_dsv4_hc_post`（`7f32c83a`，llama/28901），sextant 改用即可。

## 顺带发现的问题（只记录，不修上游）

- **`ggml_fp32_to_ue4m3` 把 [256, 448) 全编成 448**（`src/ggml-impl.h:597-599`）。有每矩阵尺度时块尺度正好落在这段，量化误差变大。Keelson S-67 的转换器自带查表编码器绕开它；
  fork 要不要修待定（修了会改变 `quantize_nvfp4` 的输出，与上游不再逐位相同）。
- `GGML_OP_CUSTOM` 已不是「只有 CPU」：上游 `d90fb14b`（llama/33000）的内部算子在 CUDA 有自己的表——这是本 fork 私有算子的首选机制。
- meta 后端对 `GGML_OP_CUSTOM` 只按「全部输入镜像」处理（`ggml-backend-meta.cpp:1267-1272`），私有算子第一版都不在张量并行下发。
