# ONEMU Architecture & Technical Design

**ONEMU** (*On-demand NVMe-enabled Memory Unification*) adds an experimental 3-tier KV-cache paging subsystem to [Strata](https://github.com/Niko1221/Strata). A 35B MoE (`Qwen4-35B-A3B`) was exercised at up to **1,048,576 configured context** in K8V4 with MTP on an 8 GB VRAM / 32 GB RAM PC. This is not a general model compatibility or 1M quality claim.

---

## 1. Three-Tier Memory Hierarchy

```text
+-------------------------------------------------------------------+
| VRAM (Tier 1) — --kv-resident 4096                                |
|   32 MiB total for 10 QSA layers (K8V4)                           |
|   + Reclaimed 256 MiB float64 RoPE table -> MTP + VRAM experts    |
+-----------------------------^-------------------------------------+
                              | PCIe UVA / Coalesced uint4 copy
+-----------------------------v-------------------------------------+
| Host RAM Cache (Tier 2) — --kv-cache-mb N|auto (Exact-LRU)        |
|   Fixed-address CUDA-Graph-safe pinned pool + per-layer table     |
|   Block-Major (AoS) superpages (M=16 blocks = 64 cells):          |
|     Q4_0 : 36 KiB (0.0% pad) | K8V4 : 52 KiB (1.9% pad)           |
|     INT8 : 68 KiB (3.0% pad) | FP16 : 128 KiB (0.0% pad)          |
+-----------------------------^-------------------------------------+
                              | DirectFile Overlapped IOCP (QD=32)
                              | Condition-variable I/O wake
+-----------------------------v-------------------------------------+
| NVMe (Tier 3) — --kv-ssd-path (unbuffered direct I/O)             |
|   5.63 GiB (Q4_0) / 8.12 GiB (K8V4) at 1,048,576 context          |
+-------------------------------------------------------------------+
```

### Why the 1M RAM Cliff Happens on Stock Strata
In the recorded 32 GB RAM configuration, the 1M RAM-backed allocation left insufficient memory for the 19.92 GiB MoE expert arena. The benchmark document records throughput at differing depths and configurations; these do not establish a matched 1M speedup.

ONEMU caps pinned KV RAM to a bounded Host RAM Cache and pages KV superpages to NVMe, aiming to leave memory for MoE experts; the observed RAM residency is configuration-dependent.

---

## 2. Core Implementation Components

| Component | Files | Responsibility |
|---|---|---|
| **Superpage Pager & Exact-LRU** | `engine/include/strata/core/kv_ssd_tier.hpp`, `engine/src/core/kv_ssd_tier.cpp` | Block-major (AoS) superpage table across all 4 Strata KV formats (`Q4_0`, `K8V4`, `INT8`, `FP16`), global Exact-LRU eviction, QD=32 batched writeback, partial-superpage RMW, transactional prefetch, and optional 64-bit FNV-1a checksum verification. |
| **Unbuffered Direct I/O** | `engine/include/strata/platform/direct_file.hpp`, `engine/src/platform/direct_file.cpp` | Windows Overlapped IOCP (`FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED`) and POSIX `O_DIRECT` / `pread` / `pwrite`, with exact byte-count enforcement (short-I/O rejection). |
| **CUDA Engine Integration** | `engine/src/cuda/model_cuda.cpp`, `engine/src/cuda/model_cuda_kv.cu`, `engine/src/cuda/verify.cpp` | Fixed-address UVA pinned staging, `prepare_write_all_layers`, persistent pinned unstage buffers, 1M VRAM/RAM reclamation (+256 MiB RoPE VRAM, +1.0 GiB MTP host backup RAM), and condition-variable `wait_io_idle` wakeup. |
| **Standalone Verification** | `engine/tests/core/kv_ssd_tier_test.cpp` | 7 CPU + DirectFile NVMe unit test suites (no GPU or model weights required). |

---

## 3. Storage Design & Fault-Safety Mechanisms

The paging layer is designed to preserve the existing quantized KV bytes without additional approximation. Two ~256K greedy A/B samples produced identical generated token IDs; this does not prove bytewise equivalence for all workloads or end-to-end quality at 1M.

1. **AoS Superpages (`M = 16` blocks = 64 cells)**: Each superpage aligns cleanly to 4 KiB NVMe sectors across all 4 Strata KV formats (`Q4_0` 36 KiB, `K8V4` 52 KiB, `INT8` 68 KiB, `FP16` 128 KiB), reducing alignment-related overhead from scattered SoA planes.
2. **Partial-Superpage Read-Modify-Write (`layer_gen` / `sp_written_gen`)**: Writing new tokens into a partially populated superpage that was previously evicted fetches the existing prefix from NVMe before applying the partial update, while per-layer generation counters allow `O(1)` isolated `reset_layer()`.
3. **Failure-Safe Completions & Short-I/O Rejection**: On handled NVMe read/write failures or short transfer (`bytes_transferred != expected_bytes`) aborts state promotion, preserves dirty/disk flags, and marks the fault explicitly rather than exposing corrupt KV bytes.
4. **Transactional Prefetch**: `submit_prefetch()` / `finish_prefetch()` stages into pinned slots atomically and rolls back slot ownership and page-table mappings cleanly on failure.
5. **Round-Trip FNV-1a Checksums (`STRATA_KV_SSD_VERIFY=1`)**: Computes and verifies a 64-bit FNV-1a checksum on every NVMe write, read, and partial-superpage RMW.

---

## 4. Deterministic `--kv-cache-mb auto` Sizing

When `--kv-cache-mb auto` (the default) is set, ONEMU deterministically sizes Host RAM Cache (Tier 2):

```text
budget_mib = avail_host_ram_mib - moe_arena_mib - headroom_mib   # default headroom = 3072 MiB
ram_cache_mib = clamp(round_down_64(min(budget_mib, full_kv_mib, 4096)), 256, 4096)
```

- `headroom_mib` can be overridden via `STRATA_KV_CACHE_HEADROOM_MIB`.
- On a 32 GB RAM host with a 19.92 GiB MoE arena, this selects **~576 MiB** at 64K and **~2,176 MiB** at 1M, in the recorded configuration; residency is not guaranteed, especially if the minimum 256 MiB allocation exceeds the calculated budget.

---

## 5. Unit Test Coverage (`kv_ssd_tier_test`)

Run locally on Windows (`.\scripts\mflashkv\build_windows.ps1 -UnitTestOnly`) or Linux (GCC + `O_DIRECT`):

- **Suite 1**: `Q4_0` superpage paging, eviction, and exact readback (120/120).
- **Suite 2**: `K8V4` SoA→AoS planes, QD=32 eviction, partial-superpage RMW, `prepare_write_all_layers`, isolated `reset_layer` (64/64).
- **Suite 3**: Deterministic `--kv-cache-mb auto` sizing across 6 RAM/context regimes.
- **Suites 4–7**: Fault-injection & failure-safe completion, short-I/O rejection on reads/writes, transactional prefetch rollback, and checksum mismatch detection.

---

## 6. Open Optimization & Hardening Opportunities (For Forks & Upstream)

ONEMU is published as a reference implementation with GitHub Issues disabled; the high-impact engineering opportunities already identified during development and benchmarking are documented here for anyone forking ONEMU or upstreaming pieces into Strata:

### High-Impact Performance Opportunities
1. **Eliminate Quadratic Deep-Prefill NVMe Read Amplification (512K–1M)**:
   - *Observed*: Cold prefill of `994,974` tokens (`openai/mrcr` #108) currently reads `~8.03 TB` from NVMe (`145.7 tok/s`, ~114 min) because `kv_stage_from_host` re-stages full KV history per prefill chunk once active KV exceeds Host RAM Cache.
   - *Direction*: Double-buffered / chunk-tiled attention or sparse prefill staging across Host RAM Cache windows may reduce 1M cold-prefill I/O and wall time; this has not been benchmarked.
2. **VRAM Reclamation via FP16/BF16 `idx_pooled` (+~640 MiB VRAM)**:
   - *Observed*: At 1M context on an 8 GB VRAM GPU, only ~60–66 VRAM MoE expert slots remain after weights, K8V4 resident KV, and MTP.
   - *Direction*: Narrowing `idx_pooled` from FP32 to FP16/BF16 could reclaim ~640 MiB of VRAM (estimated, not validated for accuracy or throughput), directly expanding the VRAM expert cache at 1M context.
3. **Split Async NVMe Prefetch Overlapping GDN Compute Layers**:
   - *Observed*: `kv_ssd_tier` already implements transactional `submit_prefetch()` / `finish_prefetch()`, but decode currently waits synchronously before each QSA layer.
   - *Direction*: Issue `submit_prefetch()` for QSA layer `L+1` during Strata's 3-layer GDN compute window to hide Tier 3 NVMe latency behind GPU compute.
4. **Native Linux GPU Validation & `io_uring` Backend**:
   - *Observed*: POSIX `DirectFile` (`O_DIRECT` + `pread`/`pwrite`) passes all 7 unit test suites (`kv_ssd_tier_test`) on Linux CI, but has not been benchmarked on native Linux CUDA hardware.
   - *Direction*: Benchmark on Linux CUDA GPUs and optionally add an `io_uring` async path matching Windows IOCP QD=32 concurrency.

### Inherited Upstream Strata Hardening Notes
For production deployments exposing the inherited Strata HTTP/desktop server beyond localhost, three upstream Strata hardening items were noted during audit (outside ONEMU's KV-tier scope):
1. **Management listener trust boundary** (`app/host` GUI): enforce the management listener trust boundary independently of inference sharing.
2. **GGUF metadata bounds validation** (`engine`): validate GGUF metadata counts/dimensions before allocating buffers or calculating file offsets on untrusted model files.
3. **Inference request admission control** (`app/host` / server): bound pending inference queue depth to prevent unbounded memory growth under bursty clients.

