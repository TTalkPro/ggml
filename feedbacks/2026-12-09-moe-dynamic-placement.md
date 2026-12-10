# 反馈：MoE 专家按需放置在 ggml 静态图下的四个障碍

- 日期：2026-12-09
- 来源：Keelson sextant（`native/sextant/`，子模块即本 fork）S-57「MoE 专家热缓存」；对照 basalt（<https://github.com/jesdga95/basalt>，MIT，自研引擎）
- 本 fork 基线：`master` = `8a04cdbf`，已含上游 ggml-org/ggml `master` `4b326040`（2026-12-04，v1.2.0 之后；2026-12-09 核对上游无新提交）
- 方案：[designs/moe-dynamic-placement.md](../designs/moe-dynamic-placement.md)

## 背景

Qwen4-35B-A3B（`qwen4exp`，40 层 × 256 专家，每 token 选 8 个）在单张 RTX 5060 Ti 16 GiB 上，专家放不全，要「热专家在卡上、其余在主机」。

| 引擎 | 单卡 5060 Ti | 说明 |
|---|---|---|
| sextant（ggml，Q4_K_M） | 49.4 tok/s（`cpu-moe-layers` 整层留主机）；槽池 R=160 43.2 tok/s | S-57 Y5 读数 |
| basalt（NVFP4，int8 KV，带草稿） | 228–235 tok/s（散文 113–122） | 社区跑分 `docs/community/runs/qwen4-35b-a3b/` |

差距大头是 basalt 的 Blackwell 专用内核与草稿模型，但**专家放置**这一块，basalt 每一步按路由结果现场决定（命中在卡上算、未命中交 CPU 或过总线拷上卡、旁路流换专家），
而 ggml 的图在建图时定形、CUDA graph 录下地址重放，主机要等整张图跑完才看得到路由结果。S-57 因此绕了四个弯，每个都有实测代价。

## 障碍

### F1 CUDA 的 `MUL_MAT_ID` 不支持 `id = -1` 跳过

- 上游 `568ba065`（llama/26631，2026-10-24）给 `ggml_mul_mat_id` 定了语义「id 为 -1 ⇒ 跳过该槽、结果行置零」，CPU / Metal / Vulkan / OpenCL / SYCL / WebGPU 都实现了，**CUDA 没有**：
  `tests/test-backend-ops.cpp` 里 `TODO: [TAG_MUL_MAT_ID_SKIP] … remove this once CUDA implements mul_mat_id with -1 = skipped`，CUDA 上这类用例报 not supported。
- S-57 的代价：GPU 侧只能让未命中行指向一个**全 0 的零槽**照算（每层 8 行恒算）；主机侧则另写了稀疏自定义算子（`ec_miss_up_gate_op` / `ec_miss_down_op`）跳过命中行。
  有了 -1，两侧都能直接用 `mul_mat_id`：GPU 的未命中行、CPU 的命中行都填 -1。

### F2 「专家号 → 槽号」映射插进图会打断 top-k MoE 融合

- 槽池需要 `sel → get_rows(map_l, sel) → mul_mat_id(槽权重)`。这一步 `get_rows` 打断了 ggml-cuda 的 topk-moe 融合，
  另需 `ggml_cont`（argsort_top_k 输出非连续）。S-57 Y1a 实测 −6.2%（42.19 ⇒ 39.57 tok/s，约 +0.11 ms/token）。

### F3 一层里 GPU 段与 CPU 段串行、每次跨界固定开销

- 专家一部分在主机 ⇒ sched 在该层切出一个 CPU split：`x` 拷到主机、CPU 算、结果拷回。S-57 实测每层约 0.15 ms 固定开销、与 miss 多少无关；
  40 层都有 CPU 节点时 +8 ms/token（86 ⇒ 50.7 tok/s）。同一层里 GPU 上的命中专家与 CPU 上的未命中专家**没有并行**。
- 结果：槽池让 40 层每层都付这笔钱，反而不如整层留主机（只有 18 层付）——S-57 结论「槽池赢显存、不赢吞吐」。

### F4 换专家没有「旁路流 + 事件」的现成用法

- 自适应换槽要在两次解码之间改槽内容与 `map_l`。图按固定地址录进 CUDA graph ⇒ 只能改内容不能改地址（S-57 已用固定槽池满足）；
  但拷贝目前与计算同一条流、串行。S-57 Y3a：换槽约 3.5 tok/s、图内 per-token 统计读回又吃掉约 10 tok/s，自适应净收益为 0。
- `ggml_backend_event_record / wait` 已有，但「同一张卡上第二条流做 H2D、与计算重叠、下一次图启动前等事件」没有文档化的做法，也没有验证过与 CUDA graph 重放的配合。

## 不是障碍的（已核对）

- NVFP4：上游已有 few-row MMQ for NVFP4（llama/32610）、量化 scale（llama/28898），本 fork 编 `120a-real`。
- 重复专家 id：本 fork `dd18c2bf` 已修 few-row MMQ；上游 llama/32505 实现了重复 id。

## 希望 fork 做的

按 [方案](../designs/moe-dynamic-placement.md) 的 G1–G4。G1 是上游明确的 TODO，可以考虑回馈上游（是否提 PR 由仓主定）。
所有 CUDA 项都要在有显卡的机器（linux01，2 × RTX 5060 Ti，sm_120）上构建与验证；.13 没有 nvcc，只能做 CPU 侧与代码审阅。
