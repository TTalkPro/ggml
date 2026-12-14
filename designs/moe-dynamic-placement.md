# 设计：MoE 专家按需放置（本 fork 的 G1–G4）

- 状态：**G1 已完成**（2026-12-10，linux01 / sm_120 / CUDA 13.5）；**G2–G4 已被取代**（2026-12-14）：改由 Keelson S-68 的全局专家池 + 图内门铃实现，fork 侧算子见 [private-ops.md](private-ops.md) §3.3；下文 G2–G4 只留作记录。
- 问题陈述：[feedbacks/2026-12-09-moe-dynamic-placement.md](../feedbacks/2026-12-09-moe-dynamic-placement.md)
- 使用方：Keelson sextant S-57（专家槽池）/ S-58（basalt 借鉴）。
- 原则：
  1. **不改图模型**：仍是建图 + 图缓存 + CUDA graph 重放；动态的只是**张量内容**（id、映射、槽内容），不是形状和地址。
  2. **先上游语义、后自有扩展**：能用上游已定的语义（`id = -1`）就不发明新算子。
  3. **每项独立可回退**：编译开关或运行时开关，关掉即回到现状；`test-backend-ops` 全过。
  4. 不搬 basalt 代码（自研引擎、与 ggml 结构不同）；只借「按路由结果分流」「旁路流换专家」的思路。

## G1 CUDA `MUL_MAT_ID` 支持 `id = -1`（上游 TODO，优先）—— **已完成**

- 语义照上游 `ggml.h`：「an id of -1 skips the slot and zeroes the matching row of the result」；`ADD_ID` 同样跳过（上游其他后端已改 `add_id`）。
- 涉及路径（逐个对齐 CPU 的行为）：
  - `mmid.cu` 的 ids 整理（`launch_mm_ids_helper` 把行按专家归组）：遇 -1 不入任何组、记下要置零的输出行；
  - MMQ / MMF（大批）、MMVQ / MMVF（少行）、few-row MMQ（含本 fork `dd18c2bf` 的重复 id 修复）、per-expert 回退（`4f6a070b` 那条）；
  - topk-moe 融合路径：融合核内部产生的 ids 不会是 -1，但融合判定要确认不会把带 -1 的图误判为可融合；
  - `ADD_ID`（偏置按 id 加）。
- 置零：在 ids 整理时生成「待置零行」列表，一个小核 memset；不要在每个 GEMM 核里加分支。
- 验收：`test-backend-ops -o MUL_MAT_ID`、`-o ADD_ID` 在 CUDA 上 `skip = true` 的用例全过，删掉 `TAG_MUL_MAT_ID_SKIP` 的跳过；量化类型至少 Q4_K / Q5_K / IQ4_XS / Q8_0 / NVFP4 / F16 / BF16。
- 对 sextant 的收益：S-57 去掉零槽 / 零专家扩充（主机省 18 GB 那份零扩充早已不分配，这里再省 GPU 每层的零槽计算），CPU 侧稀疏算子可以退回上游 `mul_mat_id`（上游 CPU 已支持 -1，且有 repack / tiled 路径）。
- 估计：中等（MMQ 的 ids 整理是主要改动）。可回馈上游。

### G1 完成情况（2026-12-10）

实现（都在 `src/ggml-cuda/`）：

- `mmid.cu`：`mm_ids_helper` 的 6 处取 id 统一走 `mm_ids_expert_found()`，`-1`（以及越界 id）映射成 `INT_MAX`，不入任何专家组 ⇒ 紧凑张量比 `n_tokens*n_expert_used` 短。
- 置零：**没有**按设计里「整理时生成待置零行列表」，而是加了独立小核 `mm_ids_zero_kernel`（`ggml_cuda_mul_mat_id_zero_skipped`）：每个 (token, slot) 一个 block，直接读 ids，`< 0` 就把对应 dst 行写 0，其余 block 立即返回。理由：行列表要额外设备缓冲 + 一次 compact，小核在没有跳过时开销也接近 0，且能在任意路径（含融合输出）复用。
- 调用点：MMQ、MMF、MMVQ、MMVF、few-row MMQ、per-expert 回退路径，以及稠密 scale 之后（见下）。
- MMQ 的 `ids_src1`（紧凑行 → src1 行）尾部由 `cudaMemsetAsync(0xFF)` 标成 `-1`；`quantize.cu` 三个 src1 量化核对 `-1` 取 src1 第 0 行（这些紧凑行不会被读，只要访问在界内），四个 scatter 分支直接 `continue`。
  - 坑：`ids ? ids[blockIdx.x] : blockIdx.x` 会因 `blockIdx.x` 是 `unsigned` 把整个三元式提升为无符号，`-1` 变 `0xFFFFFFFF`，判断 `< 0` 永不成立 ⇒ 必须显式转 `int32_t`。
- `mm_ids_helper` 由**最后一个 expert block** 把没人覆盖的尾部 `tile_spec` 写成空 tile（`col_low == col_high`，matmul block 直接返回）；它用 `nex_prev + n_dumped` 得到有效列总数。写成空 tile 的下标一定大于任何 expert 实际写过的下标，无竞争；没有跳过时循环为空，零开销。
- `add-id.cu`：`i11 < 0` 时只拷 src0 行（等价于加 0）。
- 稠密 scale（`scale_gran = 3`，整张量 scale）：CUDA 是在 MUL_MAT_ID 之后用 `mul_mat_scale_dense` 乘整块 dst，`0 * inf = NaN`，所以 `is_id` 时乘完再置零一次（per-expert 的 `mul_mat_scale_id` 本来就跳过 `-1`，不用改）。
- per-expert 回退路径（`ggml-cuda.cu`）：`expert_to_use == -1` 直接 `continue`，`ids_to_sorted` 用 0 补齐到 `ne_get_rows`（scatter 会往跳过行写垃圾），最后统一置零覆盖。

融合判定结论：topk-moe 融合要求 ids 节点是 gating 链上的 ARGSORT/VIEW，带 `-1` 的 ids（例如 G2 的 `GET_ROWS` 映射结果）不会被误判为可融合；shared-expert 融合（`MUL_MAT_ID_SHARED`）里 `dst` 是 swiglu 输出，行数仍是 (n_used, n_tokens)，置零照常成立。

测试：删掉了 `tests/test-backend-ops.cpp` 里的 `TAG_MUL_MAT_ID_SKIP` 跳过；新增 few-row MMQ 的 skip 用例（Q8_0 / Q4_K / IQ4_XS × 两种形状）和 shared-expert 融合的 skip 用例（Q4_K / Q8_0 × n = 1, 4）。
验收（linux01，CUDA0 与 CUDA1 一致）：`MUL_MAT_ID` 1323/1323（其中 `skip=1` 209 个）、`ADD_ID` 73/73、`MUL_MAT_ID_SHARED` 16/16、`MUL_MAT_ID_FUSION` 14/14、`MUL_MAT` 2845/2845；`compute-sanitizer --tool memcheck` 对上述 skip 用例 0 error。量化类型覆盖 Q8_0 / Q4_K / Q5_K / Q6_K / IQ4_XS / IQ3_S / MXFP4 / NVFP4 / F16 / BF16 / F8_E4M3 / F32。

## G2 「映射 + mul_mat_id」融合，不打断 topk-moe 融合

- 不加新算子：在 ggml-cuda 的图融合里识别模式 `GET_ROWS(map[I32], sel) → (CONT) → MUL_MAT_ID(as, b, ·)`，把映射折进 ids 整理（整理时读 `map[sel]`），
  并让 topk-moe 融合能「穿过」这一步（融合核直接输出映射后的 id）。
- 映射值允许 -1（= 本卡不驻留 ⇒ 跳过，依赖 G1）。这样 GPU 侧一条 `mul_mat_id` 同时完成「命中在槽里算、未命中跳过」。
- 验收：在 `test-backend-ops` 加一个组合用例（映射 + mul_mat_id，含 -1），融合开 / 关结果逐位一致；S-57 Y1a 的 −6.2% 回到 ≈ 0。
- 估计：小到中。属 fork 自有扩展（上游未必要）。

## G3 一层内 GPU / CPU 并行的混合专家（最大、风险最高，先做探针）

目标：消掉 F3 的「每层跨界固定开销 + 串行」，让命中专家在卡上算的同时，CPU 在算未命中专家。

- 方案 A（首选，先量）：**CUDA 后端内的混合算子**。一个 CUDA 后端的节点内完成：
  1. 卡上：G1 + G2 的 `mul_mat_id`（未命中 = -1）照常发到计算流；
  2. 同时：把 `sel` 与 `x` 的相关行异步拷到 pinned 主机缓冲（D2H，旁路流），用 `cudaLaunchHostFunc` 挂一个主机回调，
     回调唤醒 CPU 线程池用上游 CPU `mul_mat_id`（命中 = -1）算未命中行；
  3. CPU 结果 H2D 回来，与卡上结果相加（事件等待后一个 add 核）。
  - 主机回调可以被 stream capture 进 CUDA graph（host node）⇒ 图缓存 / 重放不变。
  - 约束：回调里不能调 CUDA API；线程池常驻；pinned 缓冲按最大批预分配（形状静态）。
- 方案 B（退路）：在 sched 层面允许「同一层的 CPU split 与下一段 GPU split 重叠」——改动面大、影响所有模型，不首选。
- **探针 G3-0（动手前先量）**：在 5060 Ti 上量 ① 图内 host node 的调度延迟；② 每层 D2H 8 行 × 2048 维 + H2D 回来的往返；③ CPU 算 0.7 行 / 层 miss 的耗时。
  三者之和若不比 0.15 ms / 层明显小，G3 不做，结论记进本文档。
- 验收：S-57 单卡槽池 R=160 从 43.2 tok/s 提到不低于 `cpu-moe-layers` 的 49.4（目标是超过）；贪心输出与无槽池路径一致（差异只在归约次序造成的近平局处，按 S-21 口径）。
- 估计：大。

## G4 旁路流换专家 + 事件

- 不改 ggml API：sextant 在同一张卡上再开一个 CUDA backend 实例（或用本 fork 暴露的「传输流」句柄），H2D 换槽在它的流上做，
  `ggml_backend_event_record(传输流)`，下一次解码图启动前 `ggml_backend_event_wait(计算后端, event)`。
- 本 fork 要做的：① 文档化并测试这一用法与 CUDA graph 重放的配合（槽地址不变、只改内容 ⇒ 图不需要重录）；
  ② 如果「第二个 backend 实例」在同一设备上不能拿到独立流，加一个最小接口 `ggml_backend_cuda_get_transfer_stream` 或等价物。
- 路由统计：不要再在图里每 token 复制 top-k（S-57 Y3a 吃掉约 10 tok/s）；改为 topk-moe 融合核顺手累加每层 `[n_expert]` 的计数（设备上的 I32 计数器，原子加），
  主机按窗口异步读回。这一点属 G2 的融合核扩展。
- 验收：换槽与解码重叠后，自适应（S-57 `SEXTANT_LM_EC_ADAPTIVE`）对比静态画像的净收益为正；读回不阻塞解码。
- 估计：中。

## 顺序与依赖

G1 → G2 → G4 → （G3-0 探针 → 决定是否做 G3）。G1 独立有价值；G2 依赖 G1 的 -1；G3 依赖 G1 + G2；G4 与 G3 独立。

## 不做

- 改动图形状或每步重建图（会失去图缓存与 CUDA graph，得不偿失）。
- 搬 basalt 的内核或 `.basalt` 格式。
- 张量并行下的专家槽（一个专家切两卡，槽装不下整个专家；S-57 已拒）。
