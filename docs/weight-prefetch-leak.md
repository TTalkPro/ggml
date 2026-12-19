# S-60: weight_prefetch 逐 forward 显存泄漏 — 排查记录（2026-12-19）

现象（H3-Image DiT NVFP4，单卡 CUDA，1024×1024，同 prompt 连跑）：预取开启时显存单调增长
13.7 → 14.5 → 15.6 → 15.85 GB，第 2 轮 `cudaMalloc 428 MiB failed`；`SEXTANT_DIFF_WEIGHT_PREFETCH=0`
时 10 轮稳态。`SEXTANT_DIFF_TRACE=1` 显示 compute buffer 恒定（1951 nodes ≈ 15.3 MB）⇒ 不是计算图变大。

## 结论

> **边界声明**：主泄漏（预取开、每 forward +0.8–1.0 GB）**未在合成复现器里复现**，本次提交修的是排查中
> 发现的另一个真实增长源（§2）。S-60 是否关闭，**最终以 keelson 真机验证为准**（1024² 预取开 10 连跑）。

1. **主泄漏未在合成复现中重现**。把复现器对齐到 keelson 的真实调用序列（`ggml_backend_sched_reset` +
   `ggml_backend_sched_alloc_graph` + `graph_compute_async` + `synchronize`，图每次重建、sched 跨 forward 复用、
   host 权重放 CUDA_Host pinned 缓冲、eval 回调、`op_offload_all`、`n_copies=1`）后，10 次前向显存平的
   （137.1 → 353.1 MiB 后恒定，预取开与关都一样）。预取调度器路径本身没有找到按 forward 的分配。
2. 复现中发现一个**与预取无关的真实增长源**：CUDA graph 缓存按 `cgraph->nodes[0]`（图内存里的张量地址）
   做 key（`ggml_cuda_graph_get_key`，src/ggml-cuda/ggml-cuda.cu:2541）。keelson 每次 forward 重建图上下文，
   张量地址会变 ⇒ 缓存 miss ⇒ 每个 view 重新捕获一个 CUDA graph，旧 entry 只靠「空闲 10s」的过期清理回收
   （`ggml_backend_cuda_context::cuda_graph`，src/ggml-cuda/ggml-cuda.cu:912）。合成复现（60 split × 40 forward）
   无补丁时 329 → 447 MiB 持续增长；修后见 §修复。
3. 之前记录的「CUDA_Host 权重 + CUDA graph 段错误（cache_reads_fill / `ggml_cuda_graph_update_required` 读已失效指针）」
   **是复现器自身违反 sched 合同**，不是 ggml bug：`ggml_backend_sched_graph_compute_async`
   （src/ggml-backend.cpp:2947）只在 `!is_alloc` 时重新 split；不先 `ggml_backend_sched_reset` 就喂新图会沿用上一
   forward 的 stale split（指向已释放的图上下文）。keelson（native/sextant/src/diffuse/model.hpp:1058）先 reset 再
   alloc，对齐后不再崩。该待办撤销。

## 已排除（都有针对性验证）

- `ggml_backend_sched_prefetch_host_weights` → `ggml_backend_sched_split_input_copy`
  （src/ggml-backend.cpp:2519/1340）：`n_copies == 1` 时直接返回 `split->inputs[i].copy`，幂等复用；
  copy 张量建在 `sched->ctx`（每次 forward 重建，但 gallocr 计划稳定，地址不变）。
- `ggml_gallocr_needs_realloc`（src/ggml-alloc.c:1085）按大小比较，稳定图不 realloc ⇒ 不会触发
  VMM 池（src/ggml-cuda/ggml-cuda.cu:700）的 `pool_size` 永久增长。
- 预取不改变 split input copy 的数量，只把下一 split 的拷贝提前一个 split 加入 graph copy
  （src/ggml-backend.cpp:2183）⇒ 计算缓冲一次性变大（预留已按最大块 +512 MiB 算，keelson
  native/sextant/src/diffuse/sextant_diffuse.cpp:818），不是逐 forward 增长。
- `ggml_backend_cuda_cpy_host_weight_async`（src/ggml-cuda/ggml-cuda.cu:2369）：只建一次 `host_copy_stream`/事件，
  每 forward 只有 `cudaMemcpyAsync` + 两个 event 操作，无设备分配。
- CUDA_Host pinned 权重 × 预取 × 大量 split（60 split × 10 forward）+ graphs 关：稳态。

## 修复（commit cb950915）

**改动**：只动 `src/ggml-cuda/ggml-cuda.cu`，+22 行，全部在 `#ifdef USE_CUDA_GRAPH` 内
（`GGML_CUDA_GRAPHS=OFF` 的构建不编这段）。

- `:912-921` 新增 `static size_t ggml_cuda_max_cached_graphs()`：读 env `GGML_CUDA_MAX_GRAPHS`
  （进程内读一次，缺省 **256**，最小 1）。语义 = **每个 backend 实例**最多缓存多少个 CUDA graph
  （entry = 一个 key 对应的 `ggml_cuda_graph`，含其若干 chunk 的 `cudaGraphExec`）。
- `:944-954` `ggml_backend_cuda_context::cuda_graph()`：仅当 key 未命中、要新建 entry 时，若缓存数 ≥ 上限，
  线性扫一遍找 `last_used_time` 最小的 entry 淘汰（LRU），腾出位置后再 `emplace`。命中路径不多做任何事。

**与原有 10s 空闲淘汰的关系**：两者叠加、互不替代。原有「空闲 ≥10s / 每 5s 扫一次淘汰 ≥10s 未用」
逻辑原样保留，负责释放闲置 graph；新上限只负责「持续使用、地址一直变」时的硬顶。
原有 `invalidate_cuda_graphs()`（池清空时整体作废）不受影响。

**作用域**：`cuda_graphs` 是 `ggml_backend_cuda_context` 的成员，每次 `ggml_backend_cuda_init` 都 `new`
一个独立 context（`ggml-cuda.cu:4460`）⇒ 上限是**每 backend 实例**一份：两张卡各自的 backend 各 256，
同卡上 text-large 与 diffusion 两套 `ggml_backend_dev_init` 出来的实例也各 256，互不挤占。
env 的**数值**是进程级静态（读一次），但只是个上限常量，不共享计数。

**验证**（GPU1 RTX 5060 Ti 16 GB，VMM 池，`build-dbg-sm120` graphs ON；复现器 `/tmp/test-prefetch-leak7.cpp`）：

- 无补丁，60 split × 40 forward，预取开：329 → 447 MiB 持续涨。
- 补丁，`GGML_CUDA_MAX_GRAPHS=8`，60 split × 12 forward：137.1 → 329.1 MiB 后恒定。
- 补丁，缺省 256，60 split × 20 forward：379.1 MiB 有界。
- 补丁，单 split 1950 nodes × 8 forward：1265 → 1271 MiB。
- 耗时三者无差（20 forward ≈ 1.33 s；这个负载 GPU 受限且 eval 回调每个 view 后同步，graphs 本来也省不到）。
- `build-cu-sm120` 已改回 `GGML_CUDA_GRAPHS=OFF` 重编通过。

## 取舍：LRU 上限 vs 直接关 graphs（keelson 的默认行为）

A = LRU 上限（cb950915）；B = `GGML_CUDA_DISABLE_GRAPHS=1`。

- 显存：A 有界（≤ 上限 × 每个 graph 的 exec 大小，实测每个 graph 约 50 KB 到几 MB）；B 为 0。
- 捕获开销：A 仍要付，keelson 地址变 ⇒ 每 forward 重新捕获 + instantiate（合成里量不出；
  1951 nodes × 61 view 可能是 ms 级）；B 无。
- graph 收益：A 在地址碰巧复用时有（合成里 20 forward 后地址开始重复）；B 无。但 keelson 的 eval 回调
  每 ≤32 节点同步一次，graph 本来就不能跨 view 流水，这条路径的收益本来就 ≈ 0。
- 影响面：A 只影响「缓存条目 ≥ 256」的用户，llama.cpp 图对象稳定、条目极少，无感；
  B 是**进程级**，同进程的 LLM/text 后端（图稳定、靠 graph 省 launch）会一起失去 graphs。
- 风险：A 可能淘汰仍在执行的 exec，CUDA 允许（销毁延迟到执行完成），且 keelson 每 forward 后
  `sched_synchronize`；B 无。

结论：**ggml 侧默认保留 A**（对所有用户安全、有界）。**keelson 不建议用 B 的进程级 env**，它会连带关掉
text/LLM 后端的 graphs；若真机显示捕获开销值得省，正确做法是加一个 per-backend 开关
（例如 `ggml_backend_cuda_set_graphs_enabled(backend, false)`，只关 diffusion 那个实例），而不是全局 env，
需要的话另开一个小补丁。根治是让缓存 key 不依赖张量地址（按 shape 签名做 key，属性比较剔除 host 指针），
那样重建图也能命中、不再重捕获；改动面大一些，留作后续。

## 现场（27 GiB 模型）还没做的区分实验（不动 keelson 也能跑）

预取开着连跑 3 轮，一次带 `GGML_CUDA_DISABLE_GRAPHS=1`、一次带 `GGML_CUDA_MAX_GRAPHS=16`：

- `DISABLE_GRAPHS=1` 稳 ⇒ 泄漏在 CUDA graph 路径（捕获期的池增长或缓存 churn），看 `GGML_CUDA_MAX_GRAPHS`
  那次是否也稳；
- 两个都还涨 ⇒ 泄漏在预取拷贝路径本身，这时再对 `host_copy_stream` 的 H2D（CUDA_Host → VMM gallocr 槽）
  与 `pool_vmm` 的 `pool_used` 峰值做插桩（`cuMemGetInfo` 而不是 `ggml_backend_dev_memory`，后者在本机
  返回值不对：1 MiB 的图也报 15.6 GB used）。
