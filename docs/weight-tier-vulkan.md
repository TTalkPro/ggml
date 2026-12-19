# Vulkan three-tier weight residency

## Goal

Vulkan gets the same S-71 three-tier weight storage that CUDA already uses:

- **tier 0**: resident device weights;
- **tier 1**: host-resident authoritative weights;
- **tier 2**: disk-resident authoritative weights (mmap page-fault refill);
- runtime cache: bounded device pool with LRU eviction, group admission, pinning and prefetch.

The design deliberately does **not** introduce ncnn or a second tensor format. Vulkan sees
the same native ggml types as CUDA (`NVFP4`, `Q4_0`, `Q4_K`, `Q8_0`, `F16`, `BF16`). It also
does not change the default Vulkan load path: the feature is an explicit, separate buffer type.

## Public interface

The existing backend-neutral API remains the control plane
(`include/ggml-backend.h:517-699`). A caller creates the Vulkan admission type with:

```c
ggml_backend_buffer_type_t buft =
    ggml_backend_vk_weight_tier_buffer_type(dev_num, vram_limit,
                                            host_limit, cache_reserve);
```

The call is gated by `GGML_VK_WEIGHT_TIER=1`. Without it, it returns `NULL`; no global
Vulkan buffer type, backend registration, scheduler behavior, or model load path is changed.
It is also discoverable through the Vulkan registry proc address
`ggml_backend_vk_weight_tier_buffer_type`.

Internally, this only constructs the generic `ggml_weight_tier_params`:

```text
vram_buft  = ggml_backend_vk_buffer_type(dev_num)
host_buft  = ggml_backend_vk_host_buffer_type()
```

so tier admission, LRU, disk blobs and cache slots are implemented once in
`src/ggml-backend.cpp`, exactly as on CUDA. `async_backend == NULL` lets the generic pool
create a backend from `vram_buft->device` when it needs `cpy_host_weight_async`.

## Memory layout

### Tier 0 and cache

Tier 0 tensors and runtime cache slots use the normal Vulkan device storage buffer type.
The pool is one ordinary `Vulkan` backend buffer. Therefore kernels see normal Vulkan
tensor views, and the quantized padding zero-fix from S-71 still applies when a cache slot
is reused.

### Tier 1

Tier 1 uses `ggml_backend_vk_host_buffer_type()`. On a single device this allocates Vulkan
host-visible, host-coherent (cached when available) memory through `ggml_vk_host_malloc()`;
on multi-device it uses the portable host allocation plus per-device imported views. This
gives `ggml_vk_buffer_write_async()` the pinned-host source it needs. If that allocation
cannot be made, the existing Vulkan host buffer type falls back to a CPU buffer and the
generic tier falls back to synchronous copy-in.

### Tier 2

Tier 2 is unchanged from the backend-neutral design: a host-written spill blob or a mapped
GGUF/safetensors range is authoritative. `ensure_resident` copies those exact bytes into a
Vulkan cache slot. Eviction never writes back; weight bytes are immutable after admission.

## Quantized weights on Vulkan

No weight repacking or dequantization-on-load is required for the four target types. The
Vulkan backend already has native kernels and shader layout support:

| type | evidence in `src/ggml-vulkan/ggml-vulkan.cpp` |
|---|---|
| `NVFP4` | shader block/LUT size at lines 1899/1963/1981; cooperative-matrix path at 2027; fallback when `ocp_fp4` is absent at 2053; DMMV/MMVQ/get_rows/dequant at 6808/6874/6963 and 3754/3810/3876/3909 |
| `Q4_0` / `Q8_0` | MMQ layout and pipelines at 1955/2018, 2961+, 3684+, 3848+, 3887+ |
| `Q4_K` | MMQ layout/pipeline at 1966, 3733+, 3861+, 3891+ |
| `F16` / `BF16` | normal FP/FP16 matmul paths; `BF16` is device-feature dependent |

LLVMpipe/lavapipe reports `fp4: 0`, yet the `NVFP4` scalar/LUT path still passed `MUL_MAT`
backend-op comparison. NVIDIA RTX 5060 Ti reports `fp4: 1` and therefore has the faster OCP
path. No additional kernel list is needed for basic `MUL_MAT`; a full pass should still be
run on an actual GPU driver once NVIDIA Vulkan is allowed.

## Admission and scheduling

Loaders call `ggml_backend_weight_tier_alloc_buffer_n` (tensor-by-tensor admission) or
`ggml_backend_weight_tier_alloc_buffer_n_atomic` (one block group never split across tiers).
Runtime control is:

1. `ensure_resident[_group]_async` before a split consumes its weight block group;
2. `pin_group` while the current split can read those slots;
3. `prefetch_group` for the next group after the current graph is enqueued;
4. `notify_graph_done(compute_backend)` to record the consumer-ordering event;
5. `unpin` when that split is finished.

Vulkan has the necessary `cpy_host_weight_async` hook
(`src/ggml-vulkan/ggml-vulkan.cpp:16297`). With a separate transfer queue it can overlap the
next group upload; without one (common NVIDIA behavior) it queues on compute and does not
pretend to be an async upload.

## Default-off and safety

- `GGML_VK_WEIGHT_TIER=1` is required.
- No NVIDIA Vulkan validation is performed on this machine until the PMC bug is ruled out.
- Validation uses `VK_DRIVER_FILES=/usr/share/vulkan/icd.d/lvp_icd.json` and
  `GGML_VK_VISIBLE_DEVICES=0` so ggml selects the software CPU Vulkan device rather than
  filtering it out.
- The host machine is already memory-constrained; these tests use a few KiB, not models.

## Verification on lavapipe

### Weight-tier raw byte round-trip

`tests/test-vulkan-weight-tier.cpp` registers four 256-column tensors
(`NVFP4`, `Q4_0`, `Q8_0`, `F16`) with tier 0 admission budget zero, fills their tier 1 home
copies, makes each resident, reads them back byte-for-byte, evicts and refills them, and
reads them back again.

Result:

```text
test-vulkan-weight-tier: PASS
```

It also verifies that unset or non-`1` `GGML_VK_WEIGHT_TIER` returns `NULL`.

### Backend op smoke tests

`test-backend-ops` on `Vulkan0` / lavapipe:

- `NVFP4 x F32`: first four `n = 1..4, k = 256` cases passed.
- `Q4_0 x F32`: 11/11 selected cases passed.
- `Q8_0 x F32`: 12/12 selected cases passed.
- `F16 x F32`: 14/14 selected cases passed.
- `BF16 x F32`: 5/5 selected cases passed.

“not supported” entries in the Q4/Q8 output are existing non-contiguous/batched permutations
unsupported by the backend for that shape; they do not touch the new buffer type.

## Remaining work

1. Wire keelson's Vulkan model load path to this explicit API behind a user flag.
2. Once NVIDIA PMC safety is established, run the full `test-backend-ops` suite and H3 Image
   smoke cases on real 5060 Ti Vulkan, including async transfer-queue overlap.
3. Benchmark `NVFP4`/`Q4_K`/`Q8_0` on Vulkan; lavapipe timing is not meaningful.
4. If a real-driver path exposes a host-import/async edge case, use the documented
   synchronous fallback first; it preserves correctness at the cost of upload latency.
