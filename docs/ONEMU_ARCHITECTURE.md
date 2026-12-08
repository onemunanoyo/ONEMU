# ONEMU Architecture & Technical Design

**ONEMU** (*On-demand NVMe-enabled Memory Unification*) adds a bit-exact, 3-tier KV-cache paging subsystem to [Strata](https://github.com/Niko1221/Strata), enabling 35B MoE models (`Qwen4-35B-A3B`) to run up to **1,048,576 tokens (1M context)** in **K8V4** precision with **MTP speculative decoding** on consumer **8 GB VRAM / 32 GB RAM** PCs.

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
On a 32 GB RAM machine running a 35B MoE model (`~19.92 GiB` MoE expert arena), requesting `--max-context 1048576` with `--kv-tier ram` pins **7.97 GiB** of K8V4 KV cache plus **~1 GiB** of MTP host backup in RAM. That leaves insufficient RAM for the MoE expert arena (`arena_mib = 0`), forcing MoE weights to spill to disk on every decode step and collapsing throughput from **89.45 tok/s → 3.11 tok/s**.

ONEMU caps pinned KV RAM to a bounded **Host RAM Cache (Tier 2)** (`256–4096 MiB`, auto-sized by default) and pages cold KV superpages out to **NVMe (Tier 3)**, keeping the full 19.92 GiB MoE expert arena resident in RAM.

---

## 2. Core Implementation Components

| Component | Files | Responsibility |
|---|---|---|
| **Superpage Pager & Exact-LRU** | `engine/include/strata/core/kv_ssd_tier.hpp`, `engine/src/core/kv_ssd_tier.cpp` | Block-major (AoS) superpage table across all 4 Strata KV formats (`Q4_0`, `K8V4`, `INT8`, `FP16`), global Exact-LRU eviction, QD=32 batched writeback, partial-superpage RMW, transactional prefetch, and optional 64-bit FNV-1a CRC verification. |
| **Unbuffered Direct I/O** | `engine/include/strata/platform/direct_file.hpp`, `engine/src/platform/direct_file.cpp` | Windows Overlapped IOCP (`FILE_FLAG_NO_BUFFERING \| FILE_FLAG_OVERLAPPED`) and POSIX `O_DIRECT` / `pread` / `pwrite`, with exact byte-count enforcement (short-I/O rejection). |
| **CUDA Engine Integration** | `engine/src/cuda/model_cuda.cpp`, `engine/src/cuda/model_cuda_kv.cu`, `engine/src/cuda/verify.cpp` | Fixed-address UVA pinned staging, `prepare_write_all_layers`, persistent pinned unstage buffers, 1M VRAM/RAM reclamation (+256 MiB RoPE VRAM, +1.0 GiB MTP host backup RAM), and condition-variable `wait_io_idle` wakeup. |
| **Standalone Verification** | `engine/tests/core/kv_ssd_tier_test.cpp` | 7 CPU + DirectFile NVMe unit test suites (no GPU or model weights required). |

---

## 3. Exactness & Fault-Safety Guarantees

ONEMU is **zero-approximation** at the KV-storage layer: `--kv-tier ssd` produces the exact same token stream bit-for-bit as `--kv-tier ram`.

1. **AoS Superpages (`M = 16` blocks = 64 cells)**: Each superpage aligns cleanly to 4 KiB NVMe sectors across all 4 Strata KV formats (`Q4_0` 36 KiB, `K8V4` 52 KiB, `INT8` 68 KiB, `FP16` 128 KiB), eliminating read/write amplification from scattered SoA planes.
2. **Partial-Superpage Read-Modify-Write (`layer_gen` / `sp_written_gen`)**: Writing new tokens into a partially populated superpage that was previously evicted fetches the existing prefix from NVMe before applying the partial update, while per-layer generation counters allow `O(1)` isolated `reset_layer()`.
3. **Failure-Safe Completions & Short-I/O Rejection**: Any NVMe read/write failure or short transfer (`bytes_transferred != expected_bytes`) aborts state promotion, preserves dirty/disk flags, and marks the fault explicitly rather than exposing corrupt KV bytes.
4. **Transactional Prefetch**: `submit_prefetch()` / `finish_prefetch()` stages into pinned slots atomically and rolls back slot ownership and page-table mappings cleanly on failure.
5. **Round-Trip FNV-1a Checksums (`STRATA_KV_SSD_VERIFY=1`)**: Computes and verifies a 64-bit FNV-1a CRC on every NVMe write, read, and partial-superpage RMW.

---

## 4. Deterministic `--kv-cache-mb auto` Sizing

When `--kv-cache-mb auto` (the default) is set, ONEMU deterministically sizes Host RAM Cache (Tier 2):

```text
budget_mib = avail_host_ram_mib - moe_arena_mib - headroom_mib   # default headroom = 3072 MiB
ram_cache_mib = clamp(round_down_64(min(budget_mib, full_kv_mib, 4096)), 256, 4096)
```

- `headroom_mib` can be overridden via `STRATA_KV_CACHE_HEADROOM_MIB`.
- On a 32 GB RAM host with a 19.92 GiB MoE arena, this selects **~576 MiB** at 64K and **~2,176 MiB** at 1M, keeping MoE experts 100% RAM-resident.

---

## 5. Unit Test Coverage (`kv_ssd_tier_test`)

Run locally on Windows (`.\scripts\mflashkv\build_windows.ps1 -UnitTestOnly`) or Linux (GCC + `O_DIRECT`):

- **Suite 1**: `Q4_0` superpage paging, eviction, and exact readback (120/120).
- **Suite 2**: `K8V4` SoA→AoS planes, QD=32 eviction, partial-superpage RMW, `prepare_write_all_layers`, isolated `reset_layer` (64/64).
- **Suite 3**: Deterministic `--kv-cache-mb auto` sizing across 6 RAM/context regimes.
- **Suites 4–7**: Fault-injection & failure-safe completion, short-I/O rejection on reads/writes, transactional prefetch rollback, and CRC mismatch detection.
