# S-60: weight_prefetch 逐 forward 显存泄漏 — 排查记录（2026-12-19）

现象（H3-Image DiT NVFP4，单卡 CUDA，1024×1024，同 prompt 连跑）：预取开启时显存单调增长
13.7 → 14.5 → 15.6 → 15.85 GB，第 2 轮 `cudaMalloc 428 MiB failed`；`SEXTANT_DIFF_WEIGHT_PREFETCH=0`
时 10 轮稳态。`SEXTANT_DIFF_TRACE=1` 显示 compute buffer 恒定（1951 nodes ≈ 15.3 MB）⇒ 不是计算图变大。

## 结论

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

## 修复（本次提交）

给 CUDA graph 缓存加数量上限：新建 entry 时按 LRU 淘汰最久未用的 graph
（`GGML_CUDA_MAX_GRAPHS`，缺省 256；`ggml_cuda_max_cached_graphs`）。对 llama.cpp 这类图对象稳定
（缓存条目极少）的用法无影响；对「每次 forward 重建图」的用法把上面那条增长源压成有界稳态。
验证（GGML_CUDA_MAX_GRAPHS=8，60 split × 12 forward，预取开）：137.1 → 329.1 MiB 后恒定；
不带该 env（cap 256）为 355.1 MiB 恒定；无补丁同负载为 329 → 447 MiB 持续增长。

## 现场（27 GiB 模型）还没做的区分实验（不动 keelson 也能跑）

预取开着连跑 3 轮，一次带 `GGML_CUDA_DISABLE_GRAPHS=1`、一次带 `GGML_CUDA_MAX_GRAPHS=16`：

- `DISABLE_GRAPHS=1` 稳 ⇒ 泄漏在 CUDA graph 路径（捕获期的池增长或缓存 churn），看 `GGML_CUDA_MAX_GRAPHS`
  那次是否也稳；
- 两个都还涨 ⇒ 泄漏在预取拷贝路径本身，这时再对 `host_copy_stream` 的 H2D（CUDA_Host → VMM gallocr 槽）
  与 `pool_vmm` 的 `pool_used` 峰值做插桩（`cuMemGetInfo` 而不是 `ggml_backend_dev_memory`，后者在本机
  返回值不对：1 MiB 的图也报 15.6 GB used）。
