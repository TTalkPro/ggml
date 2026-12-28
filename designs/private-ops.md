# 设计：本 fork 的私有算子（原则与清单）

- 状态：**原则已定（2026-12-14，仓主定 Keelson【问 S-63b】）**；清单里的算子都是设计，未开工。
- 问题陈述：[feedbacks/2026-12-14-qwen4exp-private-ops.md](../feedbacks/2026-12-14-qwen4exp-private-ops.md)
- 使用方：Keelson sextant S-64～S-69（总任务 S-63：basalt 主干研究，Qwen4-35B-A3B NVFP4 解码优化）。
- 与 [moe-dynamic-placement.md](moe-dynamic-placement.md) 的关系：G1 已完成且留用；G2–G4 由本稿 §3.3 的专家池门铃算子取代。

## 1. 定位

本 fork **不再以「可回馈上游」为目标**：私有算子不给 ggml / llama.cpp 提 PR。但**要持续合并上游**（S-56 那种整批合并照旧做），所以私有部分必须让合并便宜。
这改写了 `moe-dynamic-placement.md` 的原则 2（「先上游语义、后自有扩展」）——仍然是**上游已有的语义优先用**（例如上游的 `ggml_dsv4_hc_pre_gated` / `ggml_dsv4_hc_post` 已能表达 qwen4exp 的 HC 尾段，就先用它们），
上游没有的才做私有算子。

## 2. 规则

### 2.1 首选机制：上游的「内部算子」

上游 `d90fb14b`（ggml : add internal ops，llama/33000，2026-12-03，已在本 fork）给了一条不碰算子枚举的路：
`ggml_custom_4d(ctx, type, ne0..ne3, args, n_args, fun = NULL, n_tasks, userdata = "<算子 id>")` 建出的节点由各后端按 id 实现
（CPU 表 `ggml_internal_ops[]` 在 `src/ggml-cpu/ops.cpp`；CUDA 表 `ggml_cuda_internal_ops[]`（`{id, supported, forward}`）在 `src/ggml-cuda/internal-ops.cu`；
参数从 `op_params[GGML_INTERNAL_OP_PARAMS = 8]` 起放；输入最多 `GGML_MAX_SRC` 个；用例范本 `tests/test-backend-ops.cpp` 的 `test_internal_saxpy`）。
上游注释说得很清楚：内部算子「不属于 API、随时可改可删」——正合私有算子的身份。

⇒ **私有算子一律做成内部算子**：id 前缀 `tt_`（如 `tt_qwen4_hc_read`），不加 `GGML_OP_*` 枚举，`ggml.c` 的名字表与计数断言都不动。
只有确实需要时才退回真枚举算子，并在 §3 该算子一节写明理由：要进 `ggml_cuda_try_fuse` 的图级融合、要在 meta 后端（张量并行）登记切分规则、或参数超出内部算子能放的大小。

### 2.2 文件与挂接点（只允许这些；新增必须登记在此表）

私有代码的位置：CUDA 核 `src/ggml-cuda/tt-*.cu / .cuh`（`src/ggml-cuda/CMakeLists.txt` 的 `file(GLOB … "*.cu")` 自动收，不改 CMake）；
CPU 参考 `src/ggml-cpu/tt-ops.cpp / .h`；构造函数（给 sextant 调的薄封装）`include/ggml-tt.h` + `src/ggml-tt.c`；用例 `tests/test-backend-ops-tt.inc`。

| 文件 | 挂接 | 合并时的冲突面 |
|---|---|---|
| `src/ggml-cpu/ops.cpp` | 两行：顶部 `#include "tt-ops.h"`（表项引用的函数要先声明）；`ggml_internal_ops[]` 初始化表里 `#include "tt-internal-ops-cpu.inc"` | 低 |
| `src/ggml-cuda/internal-ops.cu` | 两行：顶部 `#include "tt-ops.cuh"`；`ggml_cuda_internal_ops[]` 表里 `#include "tt-internal-ops-cuda.inc"` | 低 |
| `src/ggml-cpu/CMakeLists.txt` | 加 `tt-ops.cpp` 一行 | 低 |
| `src/CMakeLists.txt`（ggml-base） | 加 `ggml-tt.c` 一行 | 低 |
| `tests/test-backend-ops.cpp` | 一行 `#include "test-backend-ops-tt.inc"` + 用例注册调用一行；另有 S-64 K10b 的 `MUL_MAT_ID_GROUPED` / `_TINV` 用例（§3.1） | 低 |
| `src/ggml-cuda/ggml-cuda.cu`（**例外：核路径，不是新算子**） | S-64 K10b：`ggml_cuda_mul_mat_id_needs_sync` 一条 `ok()` 判断 + `tt-mmvq-grouped.cuh` include（§3.1） | 中（上游常改这个函数）；要吃 `fusion.cu` 的 gate/up/GLU 融合与 tp 切分，所以不能做成内部算子 |
| `src/ggml-cuda/mmvq.cuh / mmvq.cu`（**例外：核路径，不是新算子**） | S-64 K10b：`get_vdr_mmvq` 移入头文件给分组核共用；`ggml_cuda_mul_mat_vec_q` 尾部一个 `ok()` 分派（普通 MUL_MAT_ID 与 fusion 入口都经它） | 中；上游若出了按专家分组的 mmvq，优先用上游、删我们的 |
| `src/ggml-cuda/mmvq.cu`（`mul_mat_vec_q` 的 small-K 分支 + `calc_rows_per_block_launch` + `mul_mat_vec_q_switch_ncols_dst` 的批量 case） | S-73 P2″：small_k 模式改成「lane 组 ↔ 行」映射（§3.4 的「S-73 P2″」一节）；非 small_k 路径逐字未动。S-73 P2i：small-K 对 `ncols_dst = 2..4` 开放，`GGML_CUDA_MMVQ_SMALLK_MAXN` 控制、**缺省 1（关）**（§3.4「S-73 P2i」） | 中；上游若重做 small-K 的 mmvq，优先用上游、删我们的 |
| 上游核文件（**例外：K2 的 PDL 改动**） | S-69 K2：mmvq / 加权归约 / 非连续 concat 等补 `griddepcontrol` 与 wait 前取权重，逐行登记在 §3.4「K2」一节 | 中；上游有同样改动时以上游为准、删我们的 |
| 仅限退回真枚举的算子 | `include/ggml.h` 的 `GGML_OP_COUNT` 前私有块、`src/ggml.c` 名字表与计数断言、`ggml-cuda.cu` 分派、`ggml-backend-meta.cpp` 切分规则 | 中；每加一个都要在 §3 写理由（目前**没有**） |

两条机制带来的限制（每个私有算子都受）：

- **CPU 表认全部 `tt_*`** ⇒ 在 Vulkan / Metal 等后端上，调度器会把私有节点**悄悄**甩到 CPU 参考实现上跑（对但很慢）。sextant 必须在建图时确认节点会落在 CUDA 后端、且 `supported` 为真，才发私有算子；否则建通用算子图。
- **张量并行（meta 后端）对 `GGML_OP_CUSTOM` 只按「全部输入镜像」处理**（`ggml-backend-meta.cpp:1267-1272`），输入被切开时会断言 ⇒ 第一版私有算子都**不在 tp 下发**；要支持时再加一张按 id 查的切分规则表（§3.2「张量并行」）。
- 内部算子最多 `GGML_MAX_SRC` − 1 个输入、8 个 int32 参数槽；放不下的靠装载时把小常量张量拼成一个合成张量。

其他后端（Vulkan / Metal / SYCL / OpenCL / Hexagon）**不加挂接**：不认识的内部算子 `supports_op` 返回 false，调度器退回 CPU（CPU 参考实现必须有）。
sextant 侧在非 CUDA 后端上一律构建通用算子图，不发私有算子。

### 2.3 每个私有算子必须有

1. **CPU 参考实现**：语义的唯一定义；数值上与 sextant 现在的通用算子图一致（容差写在用例里）。
2. **`test-backend-ops` 用例**：CUDA 对 CPU，覆盖量化类型、T = 1..8、边界（id = −1、空集合、keep = 0 / T 等）。
3. **运行时开关**：环境变量 `GGML_TT_DISABLE=<算子 id,…>|all` 让 CUDA 表的 `supported` 返回 false（调试用）；sextant 侧另有装载选项直接构建通用算子图（产品用）。
4. **本稿 §3 一节**：签名、语义、文件、挂接、测试、来源（借鉴 basalt / NInfer / ingine-batch 的要写明，`NOTICE` 同步）。
5. **sm_120 专用路径**（如 `cvt.rn.f16x2.e2m1x2`、FP4 / FP8 块缩放 MMA）放在 `#if` / 运行时架构判断之后，其他架构走通用核或报不支持。

### 2.4 合并上游的流程（补进 S-56 的做法）

1. 照常合并；冲突只应出现在 §2.2 的表里。出现在别处 ⇒ 说明私有改动越界了，先把它挪回私有文件。
2. 合并后跑 `test-backend-ops` 的全部 `tt_*` 用例 + 上游的 `MUL_MAT_ID / GATED_DELTA_NET / FLASH_ATTN_EXT / DSV4_HC_*`。
3. 检查上游这批有没有新增与某私有算子同语义的算子（含新的内部算子）：有 ⇒ sextant 改用上游的、私有的标记废弃、下一轮删掉。
4. 私有核依赖的上游内部接口（`ggml_cuda_pdl_config`、mmq tile 函数等）改了签名 ⇒ 在私有文件里适配，不回头改上游文件。

## 3. 清单

（各节由 Keelson S-64～S-69 的设计稿汇总；签名与细节以各设计稿为准。）

### 3.1 Keelson S-64 / S-65：验证窗分组读核 + DFlash 2 的两个可选算子
> 2026-12-14。政策（S-63b + 协调方 2026-12-14 补充）：fork 私有算子优先走上游的**内部算子**机制（`d90fb14b ggml : add internal ops (llama/33000)`）——
> 图里 `ggml_custom_4d(ctx, type, ne0..3, srcs, n_src, fun = NULL, n_tasks, userdata = "tt_<名>")`，参数从 `op_params[GGML_INTERNAL_OP_PARAMS]`（= 8，`include/ggml.h:2667`）起放；
> CPU 表 `ggml_internal_ops[]`（`src/ggml-cpu/ops.cpp:12250`）、CUDA 表 `ggml_cuda_internal_ops[]`（`src/ggml-cuda/internal-ops.cu`）各加**一行 `#include`**；核放新文件 `tt-*.cu` / `tt-*.cpp`；
> `test-backend-ops` 照 `test_internal_saxpy`（`tests/test-backend-ops.cpp:11241, 15154`）注册。只有要 `ggml_cuda_try_fuse` 或 meta 后端切分规则的才加枚举 / 改已有算子。

#### 0. 总表

| 任务 | 名 | 形式 | 必需？ | 为什么是这个形式 |
|---|---|---|---|---|
| S-64 K11（GDN 只读窗 + 提交） | — | **不需要** | — | 上游 `ggml_gated_delta_net_ext`（回放，`78848c59`）已在 fork，CPU / CUDA 都有；后备的掩码提交用现有 `ggml_gated_delta_net` + `ggml_mul` 拼 |
| S-64 K12（候选 / 贪心快路径 / MTP 链） | — | **不需要** | — | `ggml_top_k`、`ggml_argmax`、I32 `get_rows`、`soft_max` CUDA 都已有 |
| S-64 K10b（T ≤ 8 分组 MoE） | `mmvq_moe_grouped` | **已有 `GGML_OP_MUL_MAT_ID` 的一条 CUDA 核路径**（不是新算子） | 是（K10 的主体） | 要吃 `fusion.cu` 的 gate+up+GLU 融合（`fusion.cu:1044`）、NVFP4 per-expert 尺度折叠、meta 后端按 `MUL_MAT_ID` 的切分规则 ⇒ 不能做成内部算子 |
| S-64 K10d（槽池主机稀疏算子 n ≤ 8） | — | sextant 自己的 `ggml_custom_4d`（带 CPU `fun`），不进 fork | 否 | 只在主机上跑，已有 `ec_miss_*_op` 的推广 |
| S-65 D7（草稿器减核数） | `tt_dyn_conv2` | 内部算子 | 否（按 nsys：发射占草稿轮 ≥ 40% 才做） | 纯逐元素、无融合 / 切分需求 |
| S-65 D7 | `tt_candidate_path` | 内部算子 | 否（同上） | 单块顺序走，无融合 / 切分需求 |

#### 1. `mmvq_moe_grouped`（S-64 K10b）

- 文件：`src/ggml-cuda/tt-mmvq-grouped.cu/.cuh`（新）。钩子：`ggml-cuda.cu` 的 `ggml_cuda_mul_mat_id` 在 MMVQ 分支之前一个 `if (ggml_cuda_tt_mmid_grouped_ok(...)) return ggml_cuda_tt_mmid_grouped(...);`，
  `ggml_cuda_mul_mat_id_needs_sync` 同一条判断回 false（保 CUDA graph 可录）；`fusion.cu` 里 mmvq 的 gate/up 融合入口同样分派（一个钩子）。
- 适用：`src1` F32、`dst` F32、`2 ≤ ne2(T) ≤ 8`、`src0` ∈ {NVFP4, Q4_K, Q8_0}、`ids` I32 `[k, T]`、开关 `GGML_CUDA_MMID_GROUPED`（**缺省 0**；2026-12-15 按【问 S-64g】定：sm_120 上读数不快、略慢约 1%，核与开关留着，要开用 `=1`）。其余回落原路径（行为逐位不变）。
- 语义：与 `MUL_MAT_ID` 完全相同（含 `id = −1` ⇒ 该槽输出 0，`ggml_cuda_mul_mat_id_zero_skipped`）。
- 核：网格 `(⌈rows / rpb⌉, min(n_expert, k·T))`，每块先在共享内存把 `ids` 排成「专家 → 行表」（≤ 64 项），取第 `blockIdx.y` 个不同专家，没有则退出；
  warp 的 K 方向分工与 T=1 的 `mul_mat_vec_q` 相同，权重块读一次进寄存器，对该专家的每一行（q8_1 列）各点积一次；尾声照 `mul_mat_vec_q_moe`：gate·up 的 GLU、NVFP4 尺度、共享专家槽。
- 不变量：每 (token, 专家, 输出行) 的求和次序与 T=1 核相同 ⇒ 为「起草开 / 关逐位一致」铺路（S-64 §6）。
- 测试：`test-backend-ops` 加 `MUL_MAT_ID` 用例 T = 2..8 × {NVFP4, Q4_K, Q8_0} × {无重复、全重复、含 −1}；外加 T=1 对 T=k 的逐位比对（自写小测）。

**K10b 实施状态（2026-12-14）**

- 落点：`src/ggml-cuda/tt-mmvq-grouped.cu/.cuh`。**与设计的偏差**：分派只在 `mmvq.cu` 的
  `ggml_cuda_mul_mat_vec_q` 尾部一处，不直接钩 `ggml_cuda_mul_mat_id` 与 `fusion.cu`——两者的 MMVQ 路径都经过这里；
  `ggml-cuda.cu` 只改 `needs_sync`。`get_vdr_mmvq` 从 `mmvq.cu` 移到 `mmvq.cuh` 给私有核复用。ids 允许 `[n_used, T]` 视图
  （行 stride ≥ k），不再要求连续；`ok()` 检查 `src0->ne[2] < 2^26`（expert 与 slot 打包进 32 位）。
- 核：grid `(ceil(rows / 8), min(E, k·T) [+ shared])`、block `(32, 4)`；每个 warp 处理 2 个输出行，`TT_MMID_GROUPED_CHUNK = 2`
  个槽一趟能复用同一批权重块。PDL：table 核与主核都 `pdl_sync` 开头，table 建完即 `pdl_lc`，主核读完权重后 `pdl_lc`。
- **表只算一次**：1-block setup 核（双调排序 + 串行扫描）把「专家 → 槽表」写入 pool 里的 193 个 `uint32`
  （graph-safe），主核每 block 只读进 shared。若每 block 自己建表，表构建实测占大头（旧 v3：只建表即 28–142 µs）。
- T 不变性：为复现 T=1 核的求和次序，每个 lane 保留 `4 × 2 × 2` 个累加器（4 warp 的 partial、2 槽、2 行），
  权重块 n 加到 `tmp[n % 4]`，随后按 warp 0..3 相加再 `warp_reduce_sum`。NVFP4 的 scale 融合独立于 gate 融合模板
  （scale-only 路径不为 gate 保留 `tmp_gate`）。
- 性能（RTX 5060 Ti，`/tmp/bench/bench_mmid`，同图总时）：NVFP4 `kc2880 m2880 E32 k4`
  T2 / T4 / T6 = 46 / 132 / 196 µs（moe 42 / 108 / 196）；NVFP4 E8 T8 = 170 µs（moe 154）；
  Q4_K `kc3072 m2880` T4 / T8 = 138 / 170 µs（moe 116 / 142）；Q8_0 T8 形状 = 90 / 64 µs（moe 62 / 52）。
  大多数形状已接近 moe；T ≤ 2 的小窗口只慢 ~11%，但整体不保证每处更快。
- 测试：pattern 36/36、TINV 3/3；全量 `MUL_MAT_ID.*` CUDA0 1399/1399。TINV 已把 K 提到 65536：
  grouped（T=8）与 T=1 fallback 逐位为 0；关掉 grouped 时三个类型的 old moe 核分别偏差
  6.9e-5 / 8.0e-5 / 1.1e-4，实证 K10b 的存在意义。sanitizer memcheck / racecheck / synccheck / initcheck 0 error。

#### 2. `tt_dyn_conv2`（S-65 D7）

- 构建：`ggml_custom_4d(ctx, F32, H, B, 1, 1, {x, dyn, base[, acc]}, n, NULL, n_tasks, "tt_dyn_conv2")`。
- 输入：`x [H, B]` F32（块的行）；`dyn [4·G, B]` F32（`kernel_projection` 的输出，G = H / group）；`base [H, 4]` F32；`mode = add` 时第 4 个源 `acc [H, B]`（结果加到它上面并作为输出视图）。
- 参数：`op_params[8] = group`、`[9] = half`（0 = 准备半边：用 dyn 段 0..2G、base 行 0..1；1 = 收尾半边：dyn 段 2G..4G、base 行 2..3）、`[10] = mode`（0 set、1 add）、`[11] = seg_len`（多槽批时每段行数，段首没有 t−1；0 = 整块一段）。
- 语义：`out[t,c] = (base[c, 2h] + dyn[2hG + c/group, t])·x[c,t] + (t 不是段首 ? (base[c, 2h+1] + dyn[2hG + G + c/group, t])·x[c,t−1] : 0)`，`mode = add` 时再加 `acc[c,t]`。（与 basalt `dense_ops_attn_prep.cuh:181-195` 同式）
- CPU 参照：同式逐元素；`test-backend-ops` 用例 `H = 2048, B ∈ {1, 8, 16(两段)}`、group 16、两种 half × 两种 mode。

#### 3. `tt_candidate_path`（S-65 D7）

- 构建：`ggml_custom_4d(ctx, F32, P, 2, 1, 1, {lp, cand, h, pred, succ, anchor}, 6, NULL, 1, "tt_candidate_path")`，输出 `[P, 2]`：第 0 列 = 选中的草稿词表行号（F32 存整数，行数 < 2²⁴ 精确），第 1 列 = conf。
- 输入：`lp [K=16, P=7]` F32（每位候选的原始分数）；`cand [K, P]` I32（候选的草稿词表行号）；`h [R=256, P]` F32（选择器投影）；`pred / succ [R, rows]` BF16（码本短表，行号与草稿词表相同）；`anchor [1]` I32（锚的行号）。
- 语义：`prev = anchor; for p: v_k = Σ_i pred[i, prev]·h[i, p]·succ[i, cand[k,p]]（i 升序，先乘 pred·h 再 FMA）; score_k = lp[k,p] + v_k; k* = argmax（同分取小 k）; out[p] = (cand[k*,p], 1 / Σ_k exp(score_k − score_k*)); prev = cand[k*,p]`。
  `cand < 0` 的候选分数为 −∞。（与 basalt `dense_ops_candidates.cuh:19-132` 的贪心分支同式；不做温度抽样）
- CUDA：一个块、R 个线程，每位两次 barrier（照 basalt 的单块走法）；CPU 参照同序。
- 测试：随机小码本（rows 64、R 256、K 16、P 7），CPU / CUDA 选中行逐个相同、conf 相对误差 < 1e−5。

**S-65 D7 实施状态（2026-12-14）**

- `tt_dyn_conv2`：`3e932a09`。同一提交先落地内部算子机制（`ggml-tt.h` / `tt-ops.*` / CPU + CUDA 表 /
  `GGML_TT_DISABLE`），CUDA 核走 PDL 与 `GGML_CUDA_RESTRICT`；用例 H / B / group / half / mode / seg_len 组合，
  两张 sm_120 卡 28/28。
- `tt_candidate_path`：`122ddd05`。CPU 参考定语义；CUDA 一块、R 线程、每位置两次同步，`pred·h` 只算一次且 i 升序 FMA，
  与 CPU 逐位一致；pred/succ 支持 BF16 / F32。用例 rows/R/K/P × 两种类型 × 负候选，两卡 20/20。
  模板核签名不能用 `GGML_CUDA_RESTRICT`（host/device 两遍签名不一致），改为函数体内局部指针限定。
- `tt_candidate_path` 取表步长修正：CPU 与 CUDA 都把码本行按 `r*rows + i` 取（应为 `[R, rows]` 的 `r*R + i`），
  两边同错所以对拍查不出；keelson 接上真表 `[256, 24001]` 后 CUDA 越界读（sanitizer 定位到核内 `succ`）。
  两处改为步长 R；用例加 rows=2048、候选行号布满整表（错步长必越界），两卡 24/24；
  独立复现程序（真实形状 + cast/concat/fill 拼法）与手写 CPU 参考 7 位逐位相同。

#### 4. 合并上游时

- 内部算子：冲突面只有两张表各一行 `#include` 与测试注册；上游若改了内部算子的接口，按 `ggml_internal_saxpy` 的新样子跟。
- `mmvq_moe_grouped`：冲突面是 `ggml_cuda_mul_mat_id` / `needs_sync` / `fusion.cu` 三处各一个钩子；上游若出了按专家分组的 mmvq，先比读数，择优后删我们的。

### 3.2 Keelson S-66：`tt_qwen4_hc_read`、`tt_q8_head_screen`
- 状态：**O1 / O2 均已实现**（2026-12-14，CPU + CUDA + test-backend-ops 全绿；O2 实现状态见下文）。
  使用方：Keelson sextant S-66（[tasks/S-66.md]、`designs/qwen4exp-hc-head.md`）。
- 载体：上游的 **internal ops**（`d90fb14b`「ggml : add internal ops (llama/33000)」、CUDA 侧 `d205621e`「CUDA: add internal ops (llama/33600)」）：
  `ggml_custom_4d(ctx, type, ne0..ne3, args, n_args, fun = NULL, n_tasks, userdata = "<id>")` 建一个 `GGML_OP_CUSTOM` 节点，后端按 id 查表——
  CPU 表 `ggml_internal_ops[]`（`src/ggml-cpu/ops.cpp:12245-12261`，`supports_op` 见 `ggml-cpu.cpp:448-451`），CUDA 表 `ggml_cuda_internal_ops[]` `{id, supported, forward}`
  （`src/ggml-cuda/internal-ops.cu`，分发在 `ggml-cuda.cu:2977-2979`、`supports_op` 在 :4741-4742）。参数放在 `op_params[GGML_INTERNAL_OP_PARAMS = 8 …]` ⇒ **8 个 int32 槽**；
  `n_args < GGML_MAX_SRC` ⇒ **最多 9 个输入**；`ggml_op_desc()` 返回 id（nsys、`test-backend-ops -o` 都按 id 认）；范例 `test_internal_saxpy`。
- 原则：
  1. **不加 `GGML_OP_*` 枚举、不碰 `ggml.c` 的名字表与 `static_assert`、不改 `ggml-cuda.cu` / `ggml-cpu.c` 的分发**；id 统一前缀 `tt_`。
  2. **新文件为主**：构造、CPU、CUDA、测试都在新文件里；上游文件只留下面清单里的钩子，合并上游时逐条核。
  3. **CPU 参照定语义**：CPU 实现照数学定义写死循环，`test-backend-ops` 用它比 CUDA。
  4. **调用方可退回**：只有 CUDA 与 CPU 实现。⚠️ CPU 表认识的 internal op，CPU 的 `supports_op` 就返回 true ⇒ 在 Vulkan / Metal 模型上调度器会**静默**把它放到 CPU 上跑。
     所以 sextant 装载时必须用 CUDA 设备的 `ggml_backend_dev_supports_op` 探测，CUDA 不认就建通用图。
  5. 先用上游已有的：qwen4exp 的混合尾巴与散回由上游 `ggml_dsv4_hc_pre_gated` / `ggml_dsv4_hc_post`（`7f32c83a`，llama/28901）+ `fusion.cu` 的门链融合覆盖，**不重复造**。
- 都不需要枚举：两个算子本身就是融合后的粒度，不用接 `ggml_cuda_try_fuse`；以后真要把相邻节点并进来，融合匹配也能按 `GGML_OP_CUSTOM` + id 认，仍不需要枚举。
- 不搬 basalt / NInfer 代码；头的位平面排法与 basalt `include/basalt/kernels/q80p.cuh`（MIT）相同，按 sextant `NOTICE` 记出处。

#### O1 `tt_qwen4_hc_read`

```c
// include/ggml-tt.h(薄构造函数;实现在 src/ggml-tt.c,内部调 ggml_custom_4d(..., fun = NULL, GGML_N_TASKS_MAX, "tt_qwen4_hc_read"))
enum ggml_tt_hc_mode { GGML_TT_HC_NONE = 0, GGML_TT_HC_BLOCK = 1, GGML_TT_HC_PARTS = 2 };
// r [d, hc, n] F32;b: BLOCK ⇒ bo [d, n],PARTS ⇒ parts [d, k, n](未乘路由权重),NONE ⇒ NULL
// inj_prev [hc, n](可跨步 view;NONE ⇒ NULL);w [k, n] / shared [d, n] / sg [1, n](PARTS 才用,shared / sg 可同时为 NULL)
// w_norm [d·hc] F32;w_down [hc·d, r_lo + r_inj];w_up [r_lo, hc·d];权重类型 Q8_0 / Q5_0 / BF16 / F16 / F32
// 返回一维 F32,分块平铺:[mixed d·n | r' hc·d·n | inj hc·n | lo r_lo·n | rs hc·n](后两块是两个核之间的交接区)
GGML_API struct ggml_tensor * ggml_tt_qwen4_hc_read(struct ggml_context * ctx,
        struct ggml_tensor * r, struct ggml_tensor * b, struct ggml_tensor * inj_prev,
        struct ggml_tensor * w, struct ggml_tensor * shared, struct ggml_tensor * sg,
        struct ggml_tensor * w_norm, struct ggml_tensor * w_down, struct ggml_tensor * w_up,
        int32_t r_inj, float eps, enum ggml_tt_hc_mode mode);
```

- **输入按 mode 紧排、不留 NULL 洞**（上游有的地方遇到 NULL src 就停）：
  NONE `[r, w_norm, w_down, w_up]`（4）；BLOCK `[r, bo, inj_prev, w_norm, w_down, w_up]`（6）；PARTS `[r, parts, inj_prev, w, w_norm, w_down, w_up (, shared, sg)]`（7 或 9）。最多 9 个 ✓。
- **参数**（`op_params[8 + i]`）：`[0] mode`、`[1] flags`（bit0 = 有共享专家）、`[2] r_inj`、`[3] eps`（f32 位）；hc = `r->ne[1]`、d = `r->ne[0]`、r_lo = `w_up->ne[0]`、k = `parts->ne[1]` 从形状取。**用 4 / 8 槽** ✓。
- 数学（每 token 独立）：`bo = Σ_j w[j]·parts[j] (+ sg·shared)`；`R' = bo·2σ(inj_prev/hc) + R`；`rs_c = 1/sqrt(mean(R'_c²) + eps)`；`xn = (R'·rs)·w_norm`；
  `di = W_down·xn`；`lo = silu(di[:r_lo]/hc)`；`inj = di[r_lo:]`；`gate = W_up·lo`；`mixed = (1/hc)·Σ_c xn_c·σ(gate_c)`（c、j 都按下标顺序累加）。
- CUDA（`src/ggml-cuda/tt-qwen4-hc.cu`）：两核。`hc_down`：每 CTA ROWS 行 W_down，权重在 `ggml_cuda_pdl_sync()` 之前 `cp.async` 进共享内存；每 CTA 自己重算 R′ 与 4 个流的 norm（不做全网格同步），
  逐 token 在寄存器里算，写 lo / inj / rs 与 R′ 的一段。`hc_up`：PDL 依赖；每 CTA d 方向 D 列 × hc 个流的 W_up 行，wait 前取；写 mixed。W8A32；固定归约次序 ⇒ 结果确定、与窗宽无关。
  `supported`：类型组合合法、n ≤ 8；共享内存 ≤ 99 KB / block（sm_120）；照 `GGML_CUDA_RESTRICT` 的约定（PDL 与 `__restrict__` 互斥）；发射走 `ggml_cuda_kernel_launch`（带 PDL）。
- CPU（`src/ggml-cpu/tt-ops.cpp`）：逐 token 循环，权重行 `to_float` 后 f32 累加，按输出行在 `params->ith / nth` 间切。

**O1 实现状态（2026-12-14）**

- 落点：`include/ggml-tt.h`（`ggml_tt_qwen4_hc_read` 薄构造函数、参数槽、`ggml_tt_set/get_param_f32`）、
  `src/ggml-cpu/tt-ops.cpp`（CPU 参照实现）、`src/ggml-cuda/tt-qwen4-hc.cu`（两个核 + `supported`）、
  `tests/test-backend-ops-tt.inc`（52 个用例）。CPU 参照定语义，CUDA 与之逐位比较。
- 两核的分工：`tt_hc_read_down`（每 CTA 8 行 W_down，重算 R′ 与各流 norm，写 `r'` / `rs` / `lo` / `inj`）
  → `tt_hc_read_up`（每 CTA 8 列 W_up，PDL 等 down 核，算 `mixed`）。`down` 核把 W_down 行的常量权重
  在 `pdl_sync()` 之前预取（`prefetch.global.L2`），`up` 核同理预取 W_up。
- **已定假设（写进代码注释）**：
  1. `xn` 的展平按 `i = c + s·d`（流 s 的第 c 个分量在 `i` 上连续），即 `w_norm` / W_down / W_up 的列号是 `c + s·d`。
  2. `inj_prev` 的长度是 `hc`（每流一个标量），`r_inj ≤ hc`；`inj` 输出按 `q = m - r_lo` 存进 `hc·n` 区块。
  3. `r'` 的输出按 `r'[t·hc·d + c + s·d]` 平铺（与 `mixed` 同为 d 连续）。
  4. 每 token 独立、与 `n` 无关 ⇒ 结果确定。
- **Q5_0 权重**（2026-12-15 补，keelson S-66 C）：当时按「unsloth Q4_K_M / Q8_0 / NVFP4 的 HC 权重是 Q5_0」加的；
  **同日核对 GGUF 头后更正：这些包的 HC 权重是 Q8_0**（`hc_*_down_inject` 2 263 040 B / 2 129 920 值 = 1.0625 B/值），只有
  unsloth Q4_K_M 里 MTP 那层（`blk.40.*`）是 Q5_K。Q5_0 路径留着（`test-backend-ops` 仍覆盖），但下面的读数都走 Q8_0 路径：CPU 参照走 `dequantize_row_q5_0`，CUDA 核按 ggml 的位排法解 5 bit
  （低 4 bit 在 `qs[0..15]`、高 bit 在 `qh`，lane l 取第 l 与 l+16 个值），量化类型的行长要 32 的倍数。
- **核调优（2026-12-15，keelson S-66 C，RTX 5060 Ti / Qwen4-35B-A3B Q4_K_M）**：
  - down 核加模板 `HC`（hc ∈ {1, 2, 4, 8} 且 hc·d = 8192；其它走 HC = 0 的通用路径），prologue 一个线程的一批值一次往返；
    up 核每 warp 2 列（`CUDA_TT_HC_UP_COLS`），尾声的值先放共享内存；每 CTA 可带多个 token（`CUDA_TT_HC_DOWN_TPB` / `CUDA_TT_HC_UP_TPB`，
    权重块读一次、乘进每个 token 的累加器，FMA 次序不变 ⇒ 结果与单 token 相同）。
  - 读数（一次读 = down + up 的链跨度，nsys 按 n 分）：单 token / CTA **21 / 36 / 48 µs**（n = 1 / 2 / 3）；对 upstream 拼法 19 / 23 / 24 µs。
    多 token / CTA（TPB = 3）**21 / 40 / 48 µs**，每 CTA 一行 W_down（260 个 CTA）n = 1 **12 → 21 µs** ⇒ 两个方向都更慢，`*_TPB` 定为 1。
  - 原因：核的主项是每个 CTA 重算的 R′ / 范数（约 5 µs）与点积的 FMA / 共享内存读（每 token 约 5 µs），不是权重读（1.4 MB 一趟 ≈ 3 µs 下限）。
    再往下：prologue 不每 CTA 重算（单独的小核或跨 CTA 分摊）。（Q5_0 取数的扇区放大 4.4× 是代码上看到的，但本机包是 Q8_0 ⇒ 与上面的读数无关。）
    sextant 侧据此把缺省留在 upstream 拼法（`tasks/S-66.md` 2026-12-15）。
- **CUDA 限制**（`supported` 里挡掉，不静默算错）：`n ≤ 8`；`1 ≤ hc ≤ 8`；`hc·d ≤ 8192`（R′ 放共享内存，≤ 32 KB）；
  `hc·d % 4 == 0`（W_down 按 4 元素读）；`r_lo % 4 == 0`（Q8_0 还要 `% 32 == 0`）；
  权重类型 Q8_0 / Q5_0 / BF16 / F16 / F32（量化类型的行长要 32 的倍数）；`inj_prev` 允许 `nb[1]` 跨步（只要求 `nb[0] == 4`）。
- **共享专家**只在 PARTS mode 下可用（`flags` bit0），`shared` / `sg` 成对出现 ⇒ 最多 9 个输入，仍在 `GGML_MAX_SRC` 内。

#### O2 `tt_q8_head_screen`

```c
// planes:GGML_TYPE_I8 [34·n_in/32, n_rows],q80p 布局(下);x:F32 [n_in, n],n ≤ 8;keep:I32 [n],每列 0..64,0 = 全精算
// 返回 F32 [n_rows (+1), n]:每列真 top-K 的项是精算值;其余项要么是精算值,要么是严格低于第 K 名的上界;
// flags bit0 时多一项 = 近似 log-sum-exp(精算行用精确值,其余用区间中心;只给起草的把握度用)
GGML_API struct ggml_tensor * ggml_tt_q8_head_screen(struct ggml_context * ctx,
        struct ggml_tensor * planes, struct ggml_tensor * x, struct ggml_tensor * keep, int32_t flags);
// q80p 重排 / 还原(CPU,行独立;dst 与 src 必须是两个缓冲,字节数不变):Q8_0 行 ⇄ 平面行
GGML_API void ggml_tt_q80p_pack_rows  (void * dst, const void * src, int64_t n_in, int64_t n_rows);
GGML_API void ggml_tt_q80p_unpack_rows(void * dst, const void * src, int64_t n_in, int64_t n_rows);
```

- 输入 `[planes, x, keep]`（3）；参数 `[0] n_in`（与 `planes->ne[0] = 34·n_in/32` 互校）、`[1] flags` ⇒ **2 / 8 槽** ✓。keep 是设备输入张量，K 变不改图。
- q80p 一行（NB = n_in/32）：`[NB × fp16 尺度 | 每块 16 B：u = q+128 的第 2–5 位 | 每块 8 B：第 6–7 位 | 每块 8 B：第 0–1 位]`；筛选读前 26·NB 字节。存成 I8，通用算子误用时类型不合直接失败。
- 界：`D_b ∈ [c_b − w_b, c_b + w_b]`，`c_b = 4H_b + 1.5Y_b − 128Y_b`、`w_b = 1.5A_b`（H_b = Σ (u≫2)·y、Y_b = Σ y、A_b = Σ|y|，y 是 q8_1 激活）；
  行界 `Ĉ_r ± Ŵ_r`，Ŵ 按两侧 fp32 舍入加宽（γ_{NB+2}）⇒ 对精算核**算出来的**值严格成立。τ′ = 各 CTA 本地第 K 大下界的最大值；`U_r ≥ τ′` 的行精算。
- CUDA（`src/ggml-cuda/tt-head-screen.cu`）：激活量化（与 mmvq 同一口径）→ 筛选（warp 一行，dp4a，写 U_r，CTA 末本地第 K 大 + `atomicMax`）→ 精算（扫 U、warp 投票收拢、覆盖写）。
  τ′ 暂存走 ggml-cuda 池分配 + `cudaMemsetAsync`（可图捕获）。全接 PDL。精算核的 vec_dot 与归约树是否照搬 mmvq 待定（S-66【问 c】）。
- CPU：逐行 unpack、全精算（忽略 keep）。

**O2 实现状态（2026-12-14）**

- 落点：`include/ggml-tt.h`（构造函数 + q80p pack/unpack）、`src/ggml-cpu/tt-ops.cpp`（CPU 参照）、
  `src/ggml-cuda/tt-head-screen.cu`（4 个核）、`tests/test-backend-ops-tt.inc`（62 个用例）。
- **q80p 布局（本 fork 定死）**：每行 `[NB × fp16 尺度 | 平面 A NB×16 B（u 的 bit 2..5）| 平面 B NB×8 B（bit 6..7）| 平面 C NB×8 B（bit 0..1)]`，
  其中 `u = q + 128`、q 是该块 Q8_0 的 int8 值。筛选只读尺度与 A、B（26·NB B），精算读全部。
- **界**：筛选只知道 `u_hi = u & 0xFC` ⇒ `q = q_hi + e`、`e ∈ [0,3]` ⇒
  `L = Σ_b d_b·d_y,b·Σ q_hi·y ≤ 值`、`U = L + 3·Σ_b d_b·d_y,b·Σ|y| ≥ 值`。
  阈值 τ = 该列 L 的第 K 大（K = keep；每 CTA 取本地第 K 大再 atomicMax，即得全局第 K 大），
  `U ≥ τ` 的行精算，其余写 U（严格低于第 K 名的上界）。
- **激活量化与 mmvq 同口径**：每 32 个 x 一个块，`d = amax/127`（尺度按 fp16 存）、`y = round(x/d)` 截到 ±127。
  值 = Σ_b d_b·d_y,b·Σ q·y，即「量化激活的点积」，筛选的界对它严格成立。
- **逐位一致**：CPU 与 CUDA 都用 double 累加 + 先把 `(d·dy)·(int)` 取成 float 再累加，
  块内和是 int32（与次序无关）⇒ L / U / 值逐位一致，阈值不会因舍入差而翻面。
- **CUDA 核**：`quant_act`（量化激活）→ `init`（τ = -inf）→ `screen`（L 与每 CTA 的 top-K 列表，shared 32 KB double）→
  `exact`（精算 / 写界）→ `lse`（flags bit0，对输出行做 max 后求 Σexp）。τ 用 ggml-cuda 池分配。
- **限制**：warp 必须 32 条 lane（每 lane 一个元素）；keep ∈ [0,64]；n ≤ 8。
  CPU 参照对 L 全行计算（每线程重复，只为拿阈值），只做参照不做性能路径。
- test-backend-ops 62/62（CUDA0 与 CUDA1），`compute-sanitizer --tool memcheck` 0 error。

#### 张量并行（meta 后端）

`GGML_OP_CUSTOM` 在 meta 后端一律走 `handle_generic(scalar_only = true)`（`src/ggml-backend-meta.cpp:1266-1271`）：所有输入镜像时得到镜像，否则断言失败。
⇒ O1 的 BLOCK / PARTS（TP 下 `bo` / 专家输出是 PARTIAL）与 O2（planes 按行切）在 TP 模型上**不能用**。v1：sextant 在 TP 模型上不建 `tt_*`（退回 A0 拼法与通用头）。
以后要支持时，加一处钩子：meta 的 `GGML_OP_CUSTOM` case 里按 id 查一张 `tt-internal-ops-meta.inc` 的切分规则表（O2 = 同 `MUL_MAT`；O1 = 先要求输入归约成镜像），仍不需要枚举。

#### 新文件

| 文件 | 内容 |
|---|---|
| `include/ggml-tt.h` | O1 / O2 薄构造函数、`ggml_tt_hc_mode`、q80p 重排声明、id 常量 |
| `src/ggml-tt.c` | 构造函数（形状 / 类型断言、紧排输入、写 `op_params[8…]`、id 字符串是静态常量 ⇒ 比图长寿、CUDA graph 的节点属性比较稳定）、q80p 重排 / 还原 |
| `src/ggml-cpu/tt-ops.cpp` | `ggml_compute_forward_tt_qwen4_hc_read` / `_tt_q8_head_screen` |
| `src/ggml-cpu/tt-internal-ops-cpu.inc` | CPU 表的条目（X-宏：先展开成函数声明，再展开成 `{ id, fun }`） |
| `src/ggml-cuda/tt-qwen4-hc.cu`、`src/ggml-cuda/tt-head-screen.cu`（+ `.cuh`） | CUDA 实现与 `supported` 判定（CMake 用 `*.cu` glob，不用改） |
| `src/ggml-cuda/tt-internal-ops-cuda.inc` | CUDA 表的条目（同一 X-宏写法：声明 + `{ id, supported, forward }`） |
| `tests/test-backend-ops-tt.inc` | `test_tt_qwen4_hc_read`、`test_tt_q8_head_screen` 用例与注册函数 |

逐位类测试（HC 读的窗宽不变性、头筛选 K 对 K = 0 的 top-K、q80p 往返）放在 sextant 的 `native/sextant/tests/tt_ops_tests.cpp`（只 CUDA，linux01 跑），fork 不加测试目标。

#### 上游文件里的钩子（合并清单）

| # | 文件 | 改什么 |
|---|---|---|
| 1 | `src/ggml-cpu/ops.cpp` | `ggml_internal_ops[]` 之前一行 `#define TT_DECL` + `#include "tt-internal-ops-cpu.inc"`（函数声明），表内末尾一行 `#include "tt-internal-ops-cpu.inc"`（条目）。表初始化列表里没法写声明，所以是两行，不是一行 |
| 2 | `src/ggml-cuda/internal-ops.cu` | 同上：表前一行（声明）+ `ggml_cuda_internal_ops[]` 末尾一行（条目） |
| 3 | `src/ggml-cpu/CMakeLists.txt` | 源列表加 `ggml-cpu/tt-ops.cpp` |
| 4 | `src/CMakeLists.txt` | ggml-base 源列表加 `ggml-tt.c`；公共头加 `../include/ggml-tt.h` |
| 5 | `tests/test-backend-ops.cpp` | `#include "test-backend-ops-tt.inc"` 一行 + `make_test_cases_eval()` 里一行注册调用（放在 `test_internal_saxpy` 之后） |

不改：`include/ggml.h`、`src/ggml.c`、`src/ggml-cpu/ggml-cpu.c`（`GGML_OP_CUSTOM` 的计算与 `n_tasks` 已有）、`src/ggml-cuda/ggml-cuda.cu`（`CUSTOM` 已分发到 internal 表）、
`src/ggml-backend-meta.cpp`（v1 不支持 TP，见上）、`fusion.cu`、其余后端。合并上游时冲突只可能出在两张表的末尾（上游新增 internal op 时）与两份 CMake 列表。

#### 测试

- `test-backend-ops -o tt_qwen4_hc_read`：d ∈ {2048, 96}、hc = 4、r_lo ∈ {256, 32}、r_inj ∈ {0, 4}、n ∈ {1, 2, 5, 8}、权重 {Q8_0, Q5_0, BF16, F32}、mode {NONE, BLOCK, PARTS k = 8 ± shared}；NMSE ≤ 5e-4。
- `test-backend-ops -o tt_q8_head_screen`：n_in ∈ {2048, 256}、n_rows ∈ {4096, 248320}、n ∈ {1, 3, 8}、keep ∈ {0, 1, 40, 64}；图里接上游 `top_k` + `get_rows` 只比 top-K 的行号与值（keep = 0 时比整行 NMSE）；随机头取无并列的值。
- 验收：CUDA0 / CUDA1 全过；`compute-sanitizer --tool memcheck` 0 错；sextant `tt_ops_tests` 全过；`test_internal_saxpy`、`DSV4_HC_*`、`MUL_MAT`、`MUL_MAT_ID` 不受影响。

#### 风险

- 上游注明 internal ops「不是 API，可能随时改或删」：机制本身若改，跟着改两张表的钩子与构造函数（我们的 id 与实现不受影响）。
- CPU 表会让调度器把 `tt_*` 静默落到 CPU（原则 4）；sextant 的探测是唯一防线，要有测试覆盖（Vulkan 模型上不出现 `tt_*` 节点）。

#### 顺序

O1（S-66 刀 B，mode NONE / BLOCK）→ O1 PARTS（刀 D）；O2（刀 E）与 O1 并行。两者都只碰新文件 + 上表钩子，可分开提交、分开回退。

### 3.3 Keelson S-68：MoE 全局专家池的门铃算子（`tt_moe_*`，取代 G2–G4）
> 本节进 fork 的 `designs/private-ops.md`。使用方：Keelson sextant S-68（`designs/moe-global-pool-doorbell.md`）。
> **取代** `designs/moe-dynamic-placement.md` 的 G2–G4（G1「`MUL_MAT_ID` 的 id = −1」已完成，`966cf702`，本节依赖它）：
> - G2（映射融合）⇒ 不再需要：PUBLISH 直接输出槽号（含 −1），图里没有 `get_rows` 映射，topk-moe 融合不被打断；
> - G3（层内 GPU / CPU 并行，方案 A 用 `cudaLaunchHostFunc`）⇒ 改成映射内存门铃：host node 会把计算流挡住、回调里不能调 CUDA，门铃不挡流、卡上命中照算；G3-0 探针并入 S-68 P0(b)；
> - G4（旁路流换专家）⇒ fork 不用改：sextant 在同一张卡上再 `ggml_backend_dev_init` 一个实例做 H2D；路由计数由主机从门铃环里数（门铃图）或 `tt_moe_route_count`（prefill），不改 topk-moe 融合核。
> `moe-dynamic-placement.md` 顶上改状态：「G2–G4 作废，见 private-ops.md S-68 一节」。

#### 机制：internal op，不改枚举

上游 `d90fb14b`（llama/33000）起，`ggml_custom_4d(ctx, type, ne…, args, n, /*fun*/ NULL, n_tasks, /*userdata*/ "id")` 是 internal op：
CPU 在 `src/ggml-cpu/ops.cpp` 的 `ggml_internal_ops[]` 按 id 找实现，CUDA 在 `src/ggml-cuda/internal-ops.cu` 的 `ggml_cuda_internal_ops[]` 找 `supported` / `forward`；
参数放 `op_params[GGML_INTERNAL_OP_PARAMS = 8 .. 15]`（8 个 int32）。⇒ **`enum ggml_op` 与 `GGML_OP_COUNT` 断言一行不动**；id 字符串一律 `tt_` 前缀（防与上游 `ggml_internal_*` 撞名）；id 指向静态字符串（须活过图）。

#### 算子

| id | 输出 | src | `op_params[8..15]` |
|---|---|---|---|
| `tt_moe_route_publish` | `slot [k, T] I32`（槽号或 −1） | 0 `sel [k, T] I32`（可非连续）· 1 `x [d, T] F32` · 2 `res_row [E] I32` · 3 `res_all [(L+1)·E] I32`（b0 时按层步长应用；可空） | 8 环号 r（≥ 1）· 9 标志（b0 本通道首个门铃环应用改动表 · b1 写 x 行 · b2 写计时字）· 10 层号 · 12–13 通道指针（u64）· 14 T 上限 · 15 环数（实施时加，见「实施状态」） |
| `tt_moe_wait_combine` | 有 `w`：`[d, T] F32`；无：`[d, k, T] F32` | 0 `ex [d, k, T] F32`（池上 down 的输出，−1 行为 0）· 1 `slot [k, T] I32` · 2 `w [1, k, T] F32`（可空）· 3 `rows [d, k, T] F32`（回环测试，可空） | 8 环号 r · 9 标志（b0 带权汇合 · b1 回环）· 10 超时 µs（0 = 200 000）· 11 层号 · 12–13 通道指针 · 14 T 上限 · 15 环数（实施时加） |
| `tt_moe_route_count` | 1 个元素的 I32 占位（副作用：原地累加 src1 `cnt`；调用方要 `ggml_build_forward_expand` 它） | 0 `sel [k, T] I32` · 1 `cnt`（预分配） | 8 层号 · 9 E |

约束：PUBLISH 要求 `k·T ≤ 256`（一个 256 线程 block，一线程一条）；超过由调用方改走 prefill 路径（`route_count` + 普通 `mul_mat_id`）。WAIT 的 `[d, T]` 汇合按 j = 0..k−1 依次 `acc = acc + w_j·row_j`（fp32，与 `ggml_mul` + 逐个 `ggml_add` 的舍入次序相同）。

**通道**（调用方分配，映射锁页；CUDA 上用 `ggml_backend_dev_host_buffer_type` 即 cudaMallocHost，64 位 UVA 下主机指针 = 设备指针；CUDA 实现首次见到指针时 `cudaPointerGetAttributes` 校验一次并缓存）：
头（`seq` GPU 写、`done` 主机写、`abort`、改动表序号 / 回执，各占 64 B）+ 环 `[R] {n_tok, layer, n_miss, flags, ids_all[256], ids_cpu[256]}` + x 区 `[R][Tmax][d] f32` + y 区 `[R][256][d] f32` + 改动表 `{n, (u16 层, u16 专家, i32 槽)[4096]}` + 计时字。`ids_all` 始终写选中的专家号（命中 / 未命中都要给主机画像）；`ids_cpu` 仍是未命中专家号、命中 −1。改动表回执后同一序号不重放。
布局常量与访问函数放公开头 `include/ggml-moe-pool.h`（调用方与两端实现共用一份定义）。

**CUDA 语义**（`src/ggml-cuda/moe-pool.cu`）：
- PUBLISH：① b0 且改动表序号不等于回执 ⇒ 写 `res_all`、`__threadfence_system()`、写回执；② 查 `res_row[sel]` 写 `slot`，写 `ids_all`（专家号）/ `ids_cpu`（未命中 = 专家号，命中 = −1），块内归约 `n_miss`；
  ③ `n_miss > 0` 且 b1 ⇒ 把 T 行 `x` 写进 x 区；④ 写环头、`__threadfence_system()`、`st.release.sys.u32 seq = r`。门铃每层都响。
- WAIT_COMBINE：`slot` 无 −1 ⇒ 不等；否则每个 block 的 0 号线程 `ld.acquire.sys.u32` 轮询 `done ≥ r || abort`，`__nanosleep` 退避，`%globaltimer` 计时；
  超时 ⇒ `atomicCAS(abort, 0, code)` + 诊断字（环、层、ns），未命中行按 0；之后所有 WAIT 见 `abort` 直接过。然后合并 `ex` 与 y 区（零拷贝）里的未命中行。
  计时（2026-12-15，S-68 H2-b）：WAIT 等到后把本次自旋窗口写回环头 `wait_ns`（CPU 参考用 `steady_clock`、CUDA 用 `%globaltimer`，超时路径也写实际等待时长）；
  主机从环头读回做逐层等待统计，不新增算子参数。
- 两个核不作 PDL 早启（首版）；参数在捕获后恒定，CUDA graph 重放不需要更新；`graph_optimize` / 并发流不把它们分进并发组（屏障节点）。
- `route_count`：每条 `atomicAdd(&cnt[layer·E + e], 1)`。

**CPU 参考**（`src/ggml-cpu/moe-pool.cpp`，所有 internal op 都要有）：语义同上；门铃用 `std::atomic_thread_fence(release)` + 存；等待用 `steady_clock`；通道指针为 0 ⇒ PUBLISH 只查表、WAIT 走 `rows` 回环。

**构造函数**（`include/ggml-moe-pool.h`，header-only，`static inline`，内部调 `ggml_custom_4d(fun = NULL)` 后 `memcpy` 进 `op_params[8..]`）：
`ggml_moe_route_publish(ctx, sel, x, res_row, res_all, ring, layer, flags, chan)`、`ggml_moe_wait_combine(ctx, ex, slot, w, rows, ring, layer, timeout_us, chan)`、`ggml_moe_route_count(ctx, sel, cnt, layer)`。
`supported`：CUDA 要求类型 / 连续性（`sel` 可非连续）/ `k·T ≤ 256`；Vulkan 等其它后端不报支持 ⇒ sched 不会把它们放过去（sextant 在非 CUDA 上不建门铃图）。

#### 文件与挂接点（逐个登记）

| 文件 | 新 / 改 | 改动 |
|---|---|---|
| `include/ggml-moe-pool.h` | 新 | 通道布局、id 常量、构造函数 |
| `src/ggml-cuda/moe-pool.cu`、`moe-pool.cuh` | 新 | 三个核 + `supported` / `forward`（CMake 已 glob `*.cu`，不用改） |
| `src/ggml-cpu/moe-pool.cpp`、`moe-pool.h` | 新 | CPU 参考 |
| `tests/test-moe-doorbell.cpp` | 新 | 假主机服务线程的集成测试 |
| `src/ggml-cuda/internal-ops.cu` | **挂接** | `#include "moe-pool.cuh"` + 表里 3 行 |
| `src/ggml-cpu/ops.cpp` | **挂接** | `#include "moe-pool.h"` + 表里 3 行 |
| `src/ggml-cpu/CMakeLists.txt` | **挂接** | 源文件列表加 1 行 |
| `tests/CMakeLists.txt` | **挂接** | 加 1 个测试目标 |
| `tests/test-backend-ops.cpp` | **挂接** | `make_test_cases_eval` 末尾一个调用 `tt_moe_cases(test_cases)`，用例本身放 `tests/test-moe-pool-cases.inc`（新） |

合并上游时冲突面 = 上面 5 处，各 1–3 行。

#### 测试

- `test-backend-ops`（回环模式，CUDA 对 CPU）：PUBLISH 的 `slot` 逐值相同（T ∈ {1, 2, 4, 8, 16, 32}，k = 8，E = 256，驻留率 0 / 50% / 100%，含重复专家号）；
  WAIT_COMBINE 带权 / 不带权逐位相同（d = 2048、512）；`route_count` 计数相同。
- `test-moe-doorbell`（CUDA，起一个假主机服务线程，按环把 CPU 行写成已知值）：正常；全命中不等；服务迟到 50 ms；永不响（超时 ≤ 1.2 × 上限、`abort` 与诊断字正确、后续环不等）；
  主机释放（`done = 0xFFFFFFFF`）中途放行；改动表应用 + 回执；捕获成 CUDA graph 后重放 1000 次（每次主机清头）；两张卡共用一块映射内存；`compute-sanitizer --tool memcheck / racecheck` 0 error。
- 验收在 linux01（sm_120，CUDA 13.5）两张卡上各跑一遍；.13 只编 CPU 部分、跑 CPU 回环用例。

**S-68 实施状态（2026-12-14）**

- 落点：`include/ggml-moe-pool.h`（通道布局 + 构造函数）、`src/ggml-cuda/moe-pool.{cu,cuh}`、`src/ggml-cpu/moe-pool.{cpp,h}`、
  `tests/test-moe-doorbell.cpp`；挂接按上表（用例放在 `tests/test-backend-ops-tt.inc` 的 `tt_register_tests`，没有另开 `.inc`）。
- **与设计的偏差**：
  - x 区按 `[环数][T 上限][d]` 排布、y 区紧随其后 ⇒ 定位 y 区 / 改动表 / 诊断字都要 `n_rings`、`T 上限`、`d` 三个分配参数。
    所以 PUBLISH 与 WAIT 都多带环数（槽 15）与 T 上限（槽 14），构造函数相应为
    `ggml_moe_route_publish(ctx, sel, x, res_row, res_all, ring, layer, flags, t_max, n_rings, chan)`、
    `ggml_moe_wait_combine(ctx, ex, slot, w, rows, ring, layer, flags, timeout_us, t_max, n_rings, chan)`；
  - y 区的行按**条目序号**（`j + tt*k`，0 … k·T−1）索引，不按专家号：一个专家可能服务同一环里的多个 token，每个条目要自己的一行
    （S-68 H2 接线时发现并改正；CUDA 核 / CPU 参考 / `test-moe-doorbell` 同步）。`ggml_moe_pool_y_at(.., ring, entry)` 的最后一个参数就是它。
    WAIT 的层号在槽 11（槽 10 是超时）。**这些参数必须与分配通道时的一致**，传 0 会指到别的区。
  - 两个门铃核与 `route_count` 直接 `<<<>>>` 发，不走 `ggml_cuda_kernel_launch`：后者对 PTX ≥ 90 的核一律带
    programmatic stream serialization 属性，而门铃核不发 `griddepcontrol.wait`，前一个核（K2 改过的 mmvq 等）提前放行时
    会读到没写完的输入。
  - PUBLISH 的 release 前由**全线程** `__threadfence_system()` + `__syncthreads()`，再由 0 号线程写环头、`st.release.sys`：
    `ids` / x 行来自非 0 线程，只有 0 号线程的 fence 挡不住。
- 已验证（两张 RTX 5060 Ti，sm_120）：`test-backend-ops -o 'tt_'` 196/196（其中 `tt_moe` 32 个回环用例，CUDA 对 CPU 逐位相同）；
  `test-moe-doorbell`：带权 / 不带权（命中与未命中混在一个 token 里）、服务迟到 50 ms（WAIT 阻塞而非超时）、全命中不等、
  永不响（超时 ≤ 1.2×、`abort` 与诊断字、后续环不等）、改动表应用 + 回执（含非本层条目）；
  `compute-sanitizer` memcheck / racecheck / synccheck / initcheck 均 0。
- **未做**：标志 b2（写计时字）；`cudaPointerGetAttributes` 校验通道指针；主机 `done = 0xFFFFFFFF` 中途放行与两卡共用一块映射内存的用例；
  CUDA graph 捕获重放（本 fork 已无 graph capture API；参数在 `op_params` 里、捕获后不变，重放语义上没问题但没有实测）；linux01 验收。
- **2026-12-15 补**：CUDA graph 捕获重放已实测（S-68 P0 (e) / S-68h 第 5 条）——`test-moe-doorbell.cpp` 加 `run_replay_test`：
  同一图（PUBLISH + WAIT_WEIGHTED，2 常驻 6 未命中）连算 64 次、每轮重置通道 + 自旋服务线程应答；`GGML_CUDA_GRAPHS=ON` 的构建下
  第 2 次 compute 捕获、之后重放（nsys：1 次 `cudaGraphInstantiate` + 63 次 `cudaGraphLaunch`）。**重放下的门铃往返：
  每轮 wall 中位 13 µs、p95 14–21 µs、max 105–121 µs**（三次运行；慢的服务线程 sleep 100 µs 轮询时中位涨到 159 µs
  ⇒ S-68h 的「服务线程自旋」是对的）。注意 ggml 的 graph 要同图 ≥ 2 次 compute 才捕获（warmup 语义），
  H2 接线时每种图形状至少要跑 3 次才进重放。

### 3.4 Keelson S-69：qwen4exp 单步核（`tt_moe_ffn`、`tt_gdn_step`、`tt_qsa_*`，K2 的 PDL 改动）
> 汇总进 `designs/private-ops.md` §3。设计细节以 Keelson `designs/qwen4exp-step-kernels.md` 为准；行号按 fork `d0ef2a1c`。
> **机制：全部用上游的内部算子**（`d90fb14b`「ggml : add internal ops (llama/33000)」）——`ggml_custom_4d(ctx, type, ne0..3, args, n_args, /*fun=*/NULL, n_tasks, /*userdata=*/"tt_…")`。
> 不加 `enum ggml_op`、不改 `GGML_OP_COUNT` 断言、不碰 `ggml_cuda_compute_forward` / `supports_op` 的 switch（`GGML_OP_CUSTOM` 已接：`ggml-cuda.cu:2977-2978, 4741-4742`；CPU：`ops.cpp:12270-12286`）。
> 本节**没有**算子需要退回真枚举：都不进 `ggml_cuda_try_fuse`、都不登记 meta 后端切分规则（tp 下 sextant 不发；meta 把 `GGML_OP_CUSTOM` 当「标量 / 镜像」处理，`ggml-backend-meta.cpp:1267-1272`）。

#### 机制的限制（每个算子都受）

- 输入 ≤ 9 个（`ggml_custom_4d` 里 `GGML_ASSERT(n_args < GGML_MAX_SRC)`，`ggml.c:6341`）。
- 参数放 `op_params[GGML_INTERNAL_OP_PARAMS ..]`（= 8，`include/ggml.h:2667`），`GGML_MAX_OP_PARAMS` = 64 字节 ⇒ **8 个 int32 槽**（第 0–7 槽是 `ggml_custom_op_params`）。
- id 字符串必须活过图：用字符串字面量。
- 上游注明内部算子「不属 API、可随时改」（`include/ggml.h:2663-2664`）⇒ 表结构改了就在我们的 `.inc` 里跟着改。

#### 文件（全部新增）

| 文件 | 内容 |
|---|---|
| `include/ggml-tt.h` | `static inline` 包装 `ggml_tt_moe_ffn / ggml_tt_gdn_step / ggml_tt_qsa_select / ggml_tt_qsa_attn`：校验形状、打包参数、调 `ggml_custom_4d`；sextant 与用例共用。不进 ggml-base，不改 CMake |
| `src/ggml-cpu/tt-ops.cpp`、`tt-ops.h`、`tt-internal-ops-cpu.inc` | CPU 参考（语义的唯一定义）；`.inc` = 表项 `{ "tt_moe_ffn", ggml_compute_forward_tt_moe_ffn }, …` |
| `src/ggml-cuda/tt-ops.cuh`、`tt-internal-ops-cuda.inc` | 声明 + 表项 `{ "tt_moe_ffn", ggml_cuda_tt_moe_ffn_supported, ggml_cuda_tt_moe_ffn }, …`；`supported` 里先查 `GGML_TT_DISABLE` |
| `src/ggml-cuda/tt-moe-ffn.cu`、`tt-gdn-step.cu`、`tt-qsa.cu` | 核（`tt-qsa.cu` 只在 K7b 立刀后建） |
| `tests/test-backend-ops-tt.inc` | `test_tt_moe_ffn`、`test_tt_gdn_step`、（`test_tt_qsa_*`），仿 `test_internal_saxpy`（`test-backend-ops.cpp:11241`） |

#### 挂接（上游文件里的行；登记进 §2.2）

| 文件 | 行 | 冲突面 |
|---|---|---|
| `src/ggml-cpu/ops.cpp` | 顶部 `#include "tt-ops.h"`；`ggml_internal_ops[]`（`:12250-12252`）里 `#include "tt-internal-ops-cpu.inc"` | 低（表里只有 saxpy 一项） |
| `src/ggml-cpu/CMakeLists.txt` | 源列表加 `ggml-cpu/tt-ops.cpp`（`:51-58` 那一组） | 低 |
| `src/ggml-cuda/internal-ops.cu` | 顶部 `#include "tt-ops.cuh"`；`ggml_cuda_internal_ops[]`（`:44-46`）里 `#include "tt-internal-ops-cuda.inc"` | 低 |
| `tests/test-backend-ops.cpp` | 一行 `#include "test-backend-ops-tt.inc"`；注册处（`:15154` 附近）一行 `tt_register_tests(test_cases);` | 低 |

（表项要引用的函数得先声明，`.inc` 放在数组初始化里做不到，所以表文件各多一行声明头的 include。CUDA 的 `.cu` 由 `file(GLOB "*.cu")` 收进来，`src/ggml-cuda/CMakeLists.txt:118`。）

#### `tt_moe_ffn`（K4：NVFP4 W4A16 路由专家 FFN，T ≤ 8；Keelson【问 S-69b】已定走内部算子、【问 S-69d】验收 = B5 + T 不变性逐位）

```
ggml_tt_moe_ffn(ctx, x, ids, wts, gate, up, down, scales, sh /*nullable*/, sh_gate /*nullable*/) -> [d, T] F32
  x [d,T] F32 · ids [k,T] I32（-1 跳过）· wts [1,k,T] F32 · gate/up [d,ff,E] NVFP4 · down [ff,d,E] NVFP4
  scales [3,E] F32 {gate, up, down}（nullable ⇒ 1）· sh [d,T] F32 · sh_gate [1,T] F32
  y[:,t] = Σ_{j=0..k-1} wts[j,t] · s_d[e] · down_e · f16( silu(s_g[e]·gate_e·f16(x_t)) · s_u[e]·up_e·f16(x_t) )  (+ sh[:,t]·σ(sh_gate[t]))
  params[0] = T 上限（8）; params[1] = 标志（bit0 有 sh）
```

- 输入 9 个（满）。CUDA：三个核（gate_up：`cvt.rn.f16x2.e2m1x2` + `mma.sync m16n8k16 f16`，gate/up 同 tile、SwiGLU 尾声、h 写 f16；down；固定次序加权求和）；4 级 `cp.async.cg` 16 B + mbarrier 流水，常驻 block，按 (专家, 32+32 行) 切项；每个 CTA 自己按专家去重 ids，不另起计划核。
- `supported`：cc 12.x 且 `ggml_cuda_highest_compiled_arch(cc)` 是 120a / 121a；类型 NVFP4；`d % 256 == 0`、`ff % 256 == 0`；T ≤ 8；张量连续。核体在 `#if defined(BLACKWELL_MMA_AVAILABLE)` 里。
- PDL：gate_up wait 前只初始化 mbarrier、wait 后立刻放行；down 在 wait 前发第一项权重（专家号来自两核之前，依赖「gate_up 先 wait 再放行」）。不用带 L2 提示的 `cp.async`（sm_120 trap）。
- 来源：设计照 basalt `src/kernels/cuda/expert_tma.cuh`、`expert_tile.cuh`、`moe_tile.cu`（MIT；其调度照 NInfer TMA 专家核、tile 改自 ingine-batch `batch/moe.cu`，均 Apache-2.0）。重写不搬码；文件头注明。
- 用例：T = 1..8；ids 含 −1、重复专家、全不同；有 / 无 scales、sh；NMSE ≤ 5e-4（同 `MUL_MAT_ID`）。外加**T 不变性逐位**：同一 token 在不同 T / 不同位置 / 不同同伴下输出逐位相同（只比 CUDA）。CPU 参考：`to_float` 反量化、激活与 h 舍入 f16、求和次序按定义。

**K4 实施状态（2026-12-14）**

- 落点：`include/ggml-tt.h`（`GGML_TT_OP_MOE_FFN`、参数槽 0 = T 上限 / 1 = 标志、构造函数
  `ggml_tt_moe_ffn(ctx, x, ids, wts, gate, up, down, scales, sh, sh_gate, t_max)`）、`src/ggml-cuda/tt-moe-ffn.cu`、
  `src/ggml-cpu/tt-ops.{h,cpp}`（CPU 参考，`ith == 0` 单线程，是语义的唯一定义）；挂接按上表，用例在 `tests/test-backend-ops-tt.inc`。
- CUDA 三核照设计的切分：`tt_moe_ffn_gate_up<HAS_SCALES>`（grid (ff/64, E)、128 线程 = 4 warp，warp 管 16 行；gate 与 up 吃同一批
  B fragment；SwiGLU 尾声写 h `[E, ff, T]` f16）→ `tt_moe_ffn_down`（grid (d/64, E)，同 tile；结果写进池里的
  `acc [(k, T), d]` f32，按槽分开存）→ `tt_moe_ffn_reduce<HAS_SCALES, HAS_SH>`（grid (d/256, T)，按 j 升序加权求和 + 共享专家）。
  三个核都走 `ggml_cuda_kernel_launch` 并以 `ggml_cuda_pdl_sync()` 开头；每个 CTA 自己扫 `ids`（k·T ≤ 64 个值），没有槽路由到自己的
  专家就立刻退出。token 是 mma 的列，一个 token 的结果不依赖窗口里的其他 token（T 不变性逐位）。
- **与设计的偏差**：
  - **没有** cp.async + mbarrier 流水：一个 NVFP4 块的 `qs` 只有 32 B，奇数 k-block 的地址不是 16 B 对齐，`cp.async.cg` 16 B 用不上。
    改为 A fragment 直接从 global 解码（每线程每行每子块读 1 × `uint32` scale + 1 × `uint16` qs，
  `cvt.rn.f16x2.e2m1x2` 后 `__hmul2` 折入 UE4M3 子块 scale，精确），激活放 shared `sa[8][72]`（72 的 stride 使 8 个 token 的
    B fragment 读无 bank conflict），按块 `__syncthreads()`。
  - CTA tile 是 64 行（4 warp × 16）而不是「32 + 32 行」；K-tile = 64（1 个 NVFP4 块）。
  - **没有**专家去重后的算力复用：同一专家被多个 token 选中时只算一次（token 是列），这是 mma 布局自带的；
    down 核对每个路由到本专家的槽 (j, t) 各写一份 `acc`，`acc` 的大小 ∝ k·T·d，h ∝ E·ff·T（池里分配，用完即还）。
  - `sh_gate` 必须是 2D `[1, T]`（1D 张量的 `nb[1]` 是 32，后端 `view_2d` 会断言失败）；头文件断言与 `supported` 都按 2D 查。
  - `supported` 用 `blackwell_mma_available(cc)`（同 `tt-head-screen.cu` 的查法）而不是 `ggml_cuda_highest_compiled_arch`。
  - 参数槽只用 2 个（T 上限、标志）。
- 用例：d = 256、ff = 512、E = 6、k = 3；T ∈ {1, 2, 4, 8} × 有 / 无 scales × 有 / 无 sh（16 例），
  ids 含重复专家、全不同、−1（`initialize_tensors` 覆写 I32 的初始化）；T 不变性用例：同一批输入以 T = 8 整窗跑一遍，
  再以子窗 {0, 4} / {4, 4} / {7, 1} / {2, 3} 跑（`cont(view)` 拷出子窗，输出 concat 后比对），逐元素误差 ≤ 5e-4。
- 已验证（两张 RTX 5060 Ti，sm_120a）：`test-backend-ops -o 'tt_moe_ffn'` 17/17；`-o 'tt_'` 225/225；
  `compute-sanitizer` memcheck / racecheck / synccheck 均 0。独立复现程序（f32 逐值参考 vs CPU vs CUDA，d = 256、ff = 512、E = 6、k = 3）：
  CPU nmse ≈ 3e-15，CUDA nmse 3e-13（T = 3）/ 1e-13（T = 4）/ 9e-11（T = 8），差异来自 f32 求和次序（mma 的归约次序与参考的
  顺序累加不同），远在 5e-4 之下。
- **未做**：TMA / cp.async 流水；常驻 block；`d` / `ff` 非 256 倍数的形状（`supported` 直接拒）；linux01 验收。

**K4 核重写（2026-12-17，linux01，v3 定稿）**

- 动机：nsys 实测 fork 三核每层步 106 µs 对 upstream mmvq 28+47=75 µs（119 对 168 GB/s），sextant e2e base 84.83 vs tt 74.35
  tok/s（慢 12%）。perf 用例（`test_tt_moe_ffn_perf`，d=2048 / ff=512 / E=256 / k=8 真实形状，`op_size` 覆写让权重每轮冷读、
  每轮换 8 个专家，`GGML_TT_PERF_T` 只跑单档）：旧核 T=1 总 96.5 µs（gu 73.9 + down 16.7 + rd 1.3）、T=8 总 147.5 µs
  （gu 88.9 + down 52.0 + rd 1.4）。
- 定稿核 v3（相对 HEAD 的改动，gate_up 重写 + down 的 ids 扫描修）：
  - gate_up 16 行/CTA（`TT_MOE_GU_ROWS=16`，grid = ff/16，block 128 = 4 warp）、4 warp 切分 contraction（kbw = db/4）。
  - 每个 sub-block 独立累加器（dg/du 各 4 个）砍 acc 依赖链：T=1 95→80.7 µs（−14 µs，最有效的一刀）。
  - 下一个 block 的 a_frag 软件预取（s=0 of kb+1）：再 −2.5 µs。
  - **ids 扫描去运行时整除**：旧核里 `idx/k` 是运行时除法，T=8 时 64 次除法 × 128 线程 × ~7,900 个空 CTA ≈ 100+ µs
    （证据：让全部 8,192 CTA 都干活时核达 234 GB/s，与 down 的 251 GB/s 相当）。改为只有 warp 0 扫描 ids
    （tok/j 嵌套循环、无除法，`shfl_xor` 归约）→ shared 广播 s_used → `syncthreads`。gate_up 与 down 都改。
    down 同修后 T=8 52→41.8 µs（T=1 16.7→20.8 轻微回归，疑似 PDL 计时含自旋，未再追）。
  - x 直接从 global 读（`__floats2half2_rn`，T=1 时 tok 钳到 0），不经 shared；x 读实验证明不是 T=8 的瓶颈（去掉 x loads T=8 不变）。
  - spg/spu[16][8][4] shared 部分和按 warp 序相加；求和次序变化仍在 NMSE ≤ 5e-4 容差内，T 不变性逐位用例过。
- 排除项：16 行/CTA + 4 warp 切分本身（T=1 无提升，收益来自多累加器）；f16 累加器（无提升）；per-warp shared staging
  （`sx[GU_WARPS][T_MAX][72]`，B fragment 改读 shared）：T=1 96.0 / T=8 182 µs，两项都回归，放弃。
- 定稿读数（`test-backend-ops perf` 中位数，3 轮）：T=1 **82.5 µs**、T=8 **152.5 µs**（旧核 96.5 / 147.5）；
  nsys 分解：T=1 gu 54.6 + down 20.8 + rd 1.3 ≈ 76.7 µs（旧 91.9）。17/17 正确性过。

#### `tt_gdn_step`（K5：GDN 单步融合，T ≤ 8）

```
ggml_tt_gdn_step(ctx, qkvz, ba, conv_w, consts, conv_state, ssm_state, pend /*nullable*/, n_rep /*nullable*/) -> [vd·hv, T] F32
  qkvz [conv_dim + hv·vd, T] F32（q|k|v|z）· ba [2·hv, T] F32（β|α）· conv_w [conv_k, conv_dim]
  consts [2·hv + vd] F32 = dt_bias | a_log(=−exp(A_log)) | norm_w（装载时拼）
  conv_state [(conv_k−1)·conv_dim] F32、ssm_state [vd,vd,hv] F32：mode=inplace 就地读写；mode=window 只读
  pend [?] F32 + n_rep [n_seqs] I32：inplace 时先重放 n_rep 个挂起行（同 ggml_gated_delta_net_ext）；window 时写出本窗每行中间量（布局由 Keelson S-64 定）
  params[0..7] = hk, hv, kd, conv_k, eps_l2(f32), eps_norm(f32), gate(0 sigmoid / 1 silu), mode(0 inplace / 1 window)
  out = rmsnorm_vd( GDN( l2(silu(conv(q))), l2(silu(conv(k))), silu(conv(v)), g = softplus(α+dt)·a, β = σ(b) ) ) · norm_w · gate(z)
```

- 输入 8 个；参数 8 槽（满）。就地写输入张量：conv_state / ssm_state 是递归态缓冲里的持久张量（不归图分配器管），图里只有本节点碰它们。
- CUDA v1：两个核——前段（block 管 128 通道：conv + SiLU + q/k L2；block 0 顺带算门）→ 递推 + 输出 norm（block 管一个 value 头，512 线程，态在寄存器）；两核间 PDL。v2（可选）：每个 k 头一个 2-CTA cluster 的单核（cluster 屏障，不是跨 CTA 全局计数器）。
- `supported`：S_v = 128、conv_k = 4、hv % hk == 0、F32、T ≤ 8；全 CUDA 架构（不依赖 sm_120 指令）。
- 来源：切法照 basalt `include/basalt/models/qwen4exp/kernels/fused_gdn.hpp`、`src/models/qwen4exp/kernels/fused_gdn.cu`（basalt 自己的，MIT）；递推数值同 fork 的 `gated_delta_net.cu`。
- 用例：T = 1..8、两种门、inplace / window / 带 n_rep 重放；比 out、写回后的 conv_state / ssm_state、pend；NMSE ≤ 5e-4（同 GDN 用例）。

**K5 实施状态（2026-12-14）**

- 落点：`include/ggml-tt.h`（`GGML_TT_OP_GDN_STEP`、参数槽 0–7、构造函数 `ggml_tt_gdn_step(ctx, qkvz, ba, conv_w, consts,
  conv_state, ssm_state, pend, n_rep, hk, hv, kd, vd, conv_k, eps_l2, eps_norm, gate, mode)`）、`src/ggml-cuda/tt-gdn-step.cu`、
  `src/ggml-cpu/tt-ops.{h,cpp}`（CPU 参考，`ith == 0` 单线程，是语义的唯一定义）；挂接按上表，用例在 `tests/test-backend-ops-tt.inc`。
- CUDA v1 照设计：`tt_gdn_conv`（grid 2·hk + hv、128 线程，一块管一个 128 通道头的 conv + SiLU，q/k 块内做 L2；块 0 顺带算 β / g 与 z 门，
  写进池里的 scratch `[conv_dim | hv·vd | 2·hv] × R`，R = n_rep + T）→ `tt_gdn_rec`（grid hv、512 线程，态转置进寄存器 `M[col][i]`，
  `warp_reduce_sum<4>`，递推数值同 `gated_delta_net.cu`）。两核都走 `ggml_cuda_kernel_launch` 并以 `ggml_cuda_pdl_sync()` 开头；
  递推核在 sync **之前**把态读进寄存器（前段不写态）。
- **与设计的偏差**：
  - v1 只做单序列：`n_rep` 是 `[1] I32`（不是 `[n_seqs]`）；`pend` 的布局自定，不沿用 `ggml_gated_delta_net_ext`：
    `pend [conv_dim + hv·vd + 2·hv, n_pend]`，每行 = 该 token 的 qkvz 行 | β 行（hv）| α 行（hv），重放时依次取前 n_rep 行，
    再接窗口里的 T 行。重放行不产出输出，只推进两个状态。
  - window 模式（mode = 1）**不**写本窗每行中间量：两个状态只读，`pend` / `n_rep` 必须为 NULL。中间量回写留给 v2（布局待 Keelson S-64 定）。
  - q / k 的 L2 不减均值、eps 在根号内：`x / sqrt(Σx² + eps_l2)`，同上游 `gated_delta_net.cu`。
  - `conv_w` 按 `[conv_k, conv_dim]` 存（`ne = [conv_dim, conv_k]`）：行 l 对当前 token 往前 conv_k−1−l 个输入；
    `conv_state` oldest-first，槽 l 配行 l。
  - `supported` 在设计之上多要求：窗口行 β / α 来自 `ba` 而非 pend 行，所以 `ba->ne[1] == T`；mode = 1 时 `pend == NULL`；
    `pend->ne[1] >= 1`、`n_rep->ne == [1, 1]`。
- 用例：hk = 2、hv = 4、kd = vd = 128、conv_k = 4；T ∈ {1, 2, 4, 8} × 门 {sigmoid, silu} 就地；窗口 (T=3, 0) / (T=8, 1)；
  重放 n_pend = 3、n_rep ∈ {1, 3}。因为算子就地改状态，图里把 `out` / `conv_state` / `ssm_state` 展平后 concat 进被比较的结果，
  用例覆写 `op_desc` 返回算子名（同 `ROPE_SET_ROWS` 的做法）。`consts` 初始化时 a 段取负值（否则态爆炸）。
- 已验证（两张 RTX 5060 Ti，sm_120）：`test-backend-ops -o 'tt_gdn_step'` 12/12；`-o 'tt_'` 208/208（196 + 12）；
  `compute-sanitizer` memcheck / racecheck / synccheck 均 0。独立复现程序比对 scratch：q/k/v、z 门、β、g 与 CPU 参考差 ≤ 5e-7。
- **未做**：v2 cluster 单核；多序列 `n_seqs`；window 模式的中间量回写；linux01 验收。

#### `tt_qsa_select` / `tt_qsa_attn`（K7b：Keelson 已定做 QSA（【问 S-69a】，2026-12-14），K7a 落地且 r9 读数触发后才立）

```
ggml_tt_qsa_select(ctx, q_idx [128,4,T], k_pool [128,n_blk], w_head [4,T] /*nullable*/, n_valid [n_seqs] I32) -> [n_pick, T] I32
  params: n_pick(=512 块), block(=4 格), 打分形式（每头 relu 后加权求和）
ggml_tt_qsa_attn(ctx, q [hd,n_head,T], k [hd,n_kv_head,n_kv], v [..], picks [n_pick,T] I32, gate [hd·n_head,T], extra [n_extra,T] I32 /*nullable*/) -> [hd·n_head, T] F32
  = σ(gate) ⊙ softmax-attn over cells of picks ∪ extra; params: scale, block
```

- 先做 K7a：用上游已有的 `ggml_lightning_indexer`（CUDA 认 128 × 4 头，`lightning-indexer.cu:723-729`）+ `GGML_OP_TOP_K` + `ggml_top_k_mask(blocks)` + `ggml_flash_attn_ext_set_n_kv_max` 拼出同语义，**不加私有算子**；K7b 只在那条链占步长 ≥ 5% 时做。
- 来源：basalt `qk/qsa_select_seg.cuh`、`qsa_select_cluster.cuh`（MIT）；`qsa_dec_attn_body.inc`（改自 NInfer sparse_gqa，Apache-2.0）。
- 用例：n_kv ≤ 2,051 时与稠密 FA 一致；随机块分布、未满块、T = 1..8。

#### K2：上游核文件里的改动（不是算子；逐行登记进 §2.2，上游有同样改动时以上游为准——Keelson【问 S-69c】2026-12-14 已接受）

| 文件 | 改动 |
|---|---|
| `src/ggml-cuda/moe-weighted-reduction.cu:38` | `<<<>>>` → `ggml_cuda_kernel_launch`；核内 `pdl_sync` / `pdl_lc` |
| `src/ggml-cuda/concat.cu:76-79, 274-283` | 同上（非连续 / 连续 concat） |
| `src/ggml-cuda/mmvq.cu`（`mul_mat_vec_q`，`:717-…`） | 常量权重（判据同 `mmq_few_is_constant`，`mmq-few.cu:1203-1206`）时 wait 前对本 block 的行 `prefetch.global.L2`；主循环后 `pdl_lc` |
| `src/ggml-cuda/mmvf.cu`（`mul_mat_vec_f`） | 同 mmvq |
| `src/ggml-cuda/topk-moe.cu:192, 266` | `pdl_lc` 挪到 `pdl_sync` 之后 |
| `src/ggml-cuda/gated_delta_net.cu:87-` | 态读进寄存器后 `pdl_lc` |
| `src/ggml-cuda/top-k.cu`、`lightning-indexer.cu:492` | 随 K7a：改 `ggml_cuda_kernel_launch` + 核内 PDL |
| `src/ggml-cuda/ggml-cuda.cu:3281, 3308, 3333`（可选） | 实例化加 `cudaGraphInstantiateFlagUseNodePriority`，只在有旁路流时 |

图分块（`GGML_CUDA_GRAPH_CHUNK_SIZE`，缺省 512，`ggml-cuda.cu:3315-3321`）由 sextant 设环境变量，不改 fork。

**K2 实施状态（2026-12-14）**

- 已做（逐行登记进 §2.2 的上游核改动）：
  `moe-weighted-reduction.cu`（`pdl_sync` 在提前返回之后、`pdl_lc` 在最终写回之前，发射走 `ggml_cuda_kernel_launch`）、
  `concat.cu`（连续 / 非连续 concat 全部改发射 + 补 `pdl_sync` / `pdl_lc`）、
  `top-k.cu`（radix 四核 init / histogram / select / gather 全部补 PDL）、
  `lightning-indexer.cu`（三核补 `pdl_sync` / `pdl_lc`）、
  `gated_delta_net.cu`（态读进寄存器后 `pdl_lc`）、
  `mmvq.cu`（`mul_mat_vec_q` 主循环后 `pdl_lc`）。
- **不用改**：`topk-moe.cu` 的 `pdl_sync`（:192）本来就在 `pdl_lc`（:266）之前，已满足要求。
- **暂缓**：`mmvq` / `mmvf` 的「wait 之前取常量权重」需要把 `mmq_few_is_constant`（`mmq-few.cu:1203`）这个判据
  穿过 3 层 switch 传到核（约 60 行 / 文件），而 `test-backend-ops` 的 buffer 没有 `GGML_TENSOR_USAGE_WEIGHTS` 标志、
  测不到这条路径 ⇒ 收益无法验证，先不做；`pdl_lc` 部分已做。
- 模板核的 `__restrict__` 与 PDL 互斥：核签名改成普通指针 + 函数体里用 `GGML_CUDA_RESTRICT` 局部变量。
- 验证：`test-backend-ops -o 'CONCAT,TOP_K,LIGHTNING_INDEXER,GATED_DELTA_NET,tt_,MUL_MAT_ID,DSV4'` 在 CUDA0 / CUDA1 全过；
  `compute-sanitizer --tool memcheck` 对 `CONCAT,TOP_K$,LIGHTNING_INDEXER,tt_` 报 0 error。

#### S-73 P2″：mmvq 的 small-K 行映射（2026-12-20，上游核文件里的改动，不是算子）

**问题**：`small_k` 模式（`ncols_dst == 1` 且 K 小）沿用「tid → kbx」的映射，一个 block 里只有
`blocks_per_row_x · (qi/vdr)` 个线程干活，而且每个干活的线程要把 block 的全部行走一遍再做跨 warp 归约。
NVFP4 的 `qi/vdr = 8/4 = 2`：K=256 时 128 个线程里只有 **8 个**在算（Q8_0 是 32 个），
K=256×N=8192 的 dense 矩阵要 18.7 µs（Q8_0 5.0 µs，字节却只有一半）。

**改法**（只在 `small_k` 分支内，其余路径逐字不动）：
- lane 组 ↔ 行：`group = next_pow2(blocks_per_row_x · qi/vdr)`（下限 `qi/vdr`，上限 warp_size）；
  一组 lane 管一行、按 `kti`（K 线程序号）跨步走 K；一个 warp 管 `warp_size/group` 行，一个 block 管 `nwarps·warp_size/group` 行。
  K=256 / NVFP4 ⇒ group=8，每 block 16 行、128 线程全忙，block 数 2048 → 512；K ≥ 1024 自动退化成「每 warp 一行、整 K」。
- 归约改成组内的分段 shuffle（xor 16/8/4/2/1），不再用 shared memory 与 `__syncthreads`；
  bias / 尺度由每行的 lane 0 自己取；末行越界（`row0 + lane_row ≥ stride_col_dst`）不再读权重。
- host 侧 `calc_rows_per_block_launch` 是同一公式的孪生（grid 必须与核的行映射一致）；`calc_launch_params` 多一个 `ncols_x`。
- 求和次序与旧路径不同（浮点结合律），单 token 与批量窗走同一个核 ⇒ T 不变性（S-69）不受影响。

**读数**（RTX 5060 Ti，`native/sextant/tools/mmqfew_bench.cu`，nsys 核均值，T=1）：
NVFP4 K=256×8192 **18.7 → 2.9 µs**、512×2048 **5.3 → 2.0**、2048×8192 **20.4 → 13.2**、2048×12288 **29.7 → 19.2**；
8192×260、2048×248320（head）持平。Q8_0：K=256×8192 5.0 → 4.5 µs，其余持平。
正确性：`test-backend-ops -o MUL_MAT`（nvfp4 / mxfp4 / q8_0 / q4_0 / q4_1 / q5_0 / q5_1 / q6_k / iq4_nl）736/736；
微基准用「x 也经 Q8_1 量化」的精确参考（`MB_REF_Q8=1`）对拍，max_rel 5e-7 … 3e-5（含 K=320 / 768 / 1536 这些非 2 的幂）。

#### S-73 P2i：small-K 对批量核（ncols_dst = 2..4）开放（2026-12-20，缺省关）

**问题**：small-K 映射只在 `ncols_dst == 1` 时启用。T ≥ 2 的批量核仍是「tid → kbx」+ 2 行 / 块：Q8_0、K=256 时
128 个线程里 32 个在算，每块都带前奏与 `__syncthreads`；实测 `hc_up`（K256×8192）T1 4.69 µs、T2 7.70 µs（字节相同）。

**改法**：`switch (ncols_dst)` 的 case 2..8 并成 `mul_mat_vec_q_launch_batch<type, c_ncols_dst>`，运行时选
`mul_mat_vec_q<type, c_ncols_dst, false, small_k>`；只有 Q8_0 / NVFP4 / Q4_0 / Q4_1 多实例化 3 个 small-K 变体
（`mmvq_smallk_batch_type`），主机侧的 grid 计算与核的选择用同一个判据。
环境变量 `GGML_CUDA_MMVQ_SMALLK_MAXN`（1..4，缺省 1 = 上游行为）。

**读数**（`native/sextant/tools/mmqfew_bench.cu`，nsys 核均值）：K256×8192 T2 7.70 → 5.54 µs、T4 11.80 → 8.33；
K512×2048 T2 2.88 → 2.66；其余 10 个形状持平。实机 T2 验证窗 14.87 → 14.48 ms，但 13 条 prompt 的 e2e 均值
0.96×（舍入路径分岔，噪声内）⇒ 缺省不开，详见 keelson `tasks/S-73.md` §3.10。
副作用：开后批量核的第 j 列与 `ncols_dst = 1` 核逐位相同（`tinv_dense.cu`），包括此前 DIFFERS 的 K512×2048。

#### 合并上游后的回归（补进 §2.4 第 2 步）

`test-backend-ops -o CUSTOM`（含全部 `tt_*` 用例与 `test_internal_saxpy`）+ `MUL_MAT_ID`、`GATED_DELTA_NET`、`FLASH_ATTN_EXT`、`TOP_K`、`TOP_K_MASK`、`LIGHTNING_INDEXER`；
检查上游这批有没有与 `tt_*` 同语义的新算子（尤其 GDN 融合、MoE FFN 融合）——有就改用上游的、私有的标废弃。

#### S-69 跨跑分岔收口（2026-12-17，两处确定性修复）

1. **`top-k.cu`：radix top-k 输出确定化**。上游 `f22fc6a2` 只把并列确定化落到 Metal / ROCm，CUDA 的
   `top_k_radix_gather` 用 `atomicAdd` 放「大于阈值」的元素 ⇒ 集合相同、排列随调度变化；上游
   `test-backend-ops` 的确定性检查只比集合（`same_output` 里 `std::sort`）所以不报。修法：
   新增 `top_k_sort_key`（64 位键 = `(~top_k_float_to_ordered(v))<<32 | col`，升序排序 = 值降序、并列取列
   升序，与 CPU 参照一致）+ `top_k_radix_sort`（shared memory bitonic，`k_pad*8 ≤ 48KB`；PDL 约定：
   开头 `ggml_cuda_pdl_sync()`、指针 `GGML_CUDA_RESTRICT`）+ `top_k_radix_sort_rank`（`k>4096` 的
   O(k²) rank 兜底）；gather 改写新 pool 缓冲 `gathered` 再排序写 dst。
   验证：独立复现程序（ncols 24k/50k、k=16、并列 ndist 20/100）修前三组全「否」，修后全过；
   `test-backend-ops -b CUDA0 -o TOP_K` 534/534。
2. **`fusion.cu`：`gdn_cache` 融合的 pending 行 store 缺省停用**。`ggml_cuda_try_gdn_cache_fusion` 把
   k/v/g/beta 进 pending 行的 4 条 cpy 融进 GDN 核，但 pending 行是**同缓冲读改写**：核内回放读
   `[0, n_rep)` 行，store 写 `[0, len)` 行，同址且跨 CTA 无同步（不同 v 头共享 k 头、同头不同列块互读
   互写）⇒ `n_rep>0` 的窗调度相关地读到旧值或新值 = sextant 块草稿跨跑分岔的残余根因
   （`GGML_CUDA_FUSE_OFF=gdn_cache` 三跑即一致、PDL=0 仍分岔 ⇒ 与 PDL 无关）。不融合时这 4 条 cpy
   是 GDN 之后的独立核，流序保证先读后写。缺省改为不融合；`GGML_CUDA_FUSE_GDN_STORES=1` 显式
   opt-in 仅供无待定回放场景做性能对照。state 写 cache（同线程先读后写、分片互不重叠，MMA 核同）
   保留融合。
   验证（sextant smoke5 P=chat N=96，`/tmp/s65/fb.sh` 三跑逐位）：默认 fusion 修前「否 ✗ 首差 15」；
   只停 store 融合（`GGML_CUDA_FUSE_OFF=gdn_cache_in`）「是 ✓」；改为缺省后默认配置「是 ✓」。
3. 随本轮的调试设施：`GGML_CUDA_FUSE_OFF=<名字,...>` 逐 fusion 开关（`ggml_cuda_fuse_off`）与
   `GGML_CUDA_FUSE_DEBUG=1` 命中追踪（`ggml_cuda_fuse_hit`，按图构建记）。


### 3.5 Keelson S-87 M3：`tt_sol_attn`（H3 的块稀疏注意力）

H3（`minimax/MiniMax-H3`）的 10 s 视频 packed 序列是 **63080 token**，稠密注意力的显存
（T²·d·head）直接爆掉。ComfyUI 侧靠 comfy_kitchen 的 `sol_attn_chunked`（块稀疏 + 池化摘要尾）
跑通，本节把它的**第一刀**搬进 ggml。

#### 语义（CPU 参考为准：`src/ggml-cpu/tt-ops.cpp` 的 `ggml_compute_forward_tt_sol_attn`）

输入输出都是 contiguous F32 的 `[D, H, T, N]`（`ne = {D, H, T, N}`），自注意力，
`tail = true`、`topk_ratio = 0`、无 key_bias / block_len / coarse_gate、`q_offset = 0`、
`token_aug`（extra_tokens）忽略。块长 `block`（H3 = 64），阈值 `tau`（H3 = 1.3）：

- **块统计**：块内活行的 K 均值 `km[b]`、V 求和 `vs[b]`；全局 `kmean`（块均值的均值）、
  `kvar`（块均值相对 `kmean` 的方差）。
- **路由**（每个 query 块一次，用该块的 q 质心 `qm`）：
  `score_b = dot(qm, km_b - kmean) · log2(e·scale)`，
  `threshold = tau·sqrt(Σ_d qm_d²·kvar_d·log2² + 1e-6)`；
  `score_b > threshold` ⇒ **精确块**；此外强制精确：对角带 `|b - qb| ≤ 1`、
  sink KV 块 `[sink_kv0, sink_kv1)`、sink query 块 `[sink_q0, sink_q1)`。
- **softmax**（精确块与池化尾在**同一个** online softmax 里）：
  精确 token 的分数 `(dot(q_row, k_row) - dot(q_row, kmean)) · log2(e·scale)`，
  池化尾的分数用块质心（与路由同一式），尾的**值**是块内 V 求和 `vs[b]`、
  **权重**是块内活行数（与 Comfy 的 `tail=True` 口径一致）。

#### 文件与挂接点

| 文件 | 内容 |
|---|---|
| `include/ggml-tt.h` | `GGML_TT_OP_SOL_ATTN` + 8 个参数槽（block / flags / sink_kv0,1 / sink_q0,1 / tau / scale）+ 构造函数 `ggml_tt_sol_attn(ctx,q,k,v,block,tau,sink_kv0,sink_kv1,sink_q0,sink_q1)` |
| `src/ggml-cpu/tt-ops.cpp` | CPU 参考实现（语义的唯一定义） |
| `src/ggml-cuda/tt-sol-attn.cu` | CUDA 实现：`tt_sol_pool` / `tt_sol_stats` / `tt_sol_route` / `tt_sol_exact` 四个核 |
| `tests/test-backend-ops-tt.inc` | `test_tt_sol_attn` + 9 个用例 |

CUDA 的**路由算术逐操作照抄 CPU 参考**（求和顺序：通道升序、块升序），阈值用单线程顺序累加
（**不用 `atomicAdd`**）⇒ 两个后端对同一输入做**同一个**精确/池化判定；softmax 部分用
块内 warp 归约（顺序不同，误差 ~1e-7，`nmse` 门 1e-6）。

CUDA 侧限制：`D ≤ 128`、`1 ≤ block ≤ 256`、输入输出 contiguous、`H·N ≤ 65535`、
sink 区间合法；不满足时 `supported` 返回 false ⇒ 调度器退回 CPU 参考。

#### 测试

`test-backend-ops -o tt_sol_attn`：CUDA0 / CUDA1 各 **9/9 OK**（CPU 9/9），
覆盖 t = 1/3/64/65/70/129 的残块、无 sink、tau = 0、H3 口径的 sink 区间。

#### 遗留

1. `token_aug`（H3 `extra_tokens = 256`）的 token routing 未做 ⇒ 与 Comfy 的 CUDA 版**语义未完全对齐**。
2. `key_bias` / `block_len` / `coarse_gate` / 交叉注意力（`q_offset ≠ 0`）未做。
3. 性能：`tt_sol_exact` 目前是「一行一 CTA」的直白实现，下一刀可换 MMA / 稀疏 gather。
