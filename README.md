# Jimoto-no-MFlashKV

**Bit-exact 3-tier NVMe KV cache (`VRAM L1 -> Pinned RAM Exact-LRU L2 -> DirectFile NVMe L3`) built on [Strata](https://github.com/Niko1221/Strata), running 35B MoE (`Qwen4-35B-A3B`) at 1M context (`ctx=1,048,576`) with K8V4 + MTP on an 8 GB VRAM GPU.**

> 🇯🇵 **日本語概要**: RTX 5060（8 GB VRAM）＋ 32 GB RAM の一般的なコンシューマ PC で、35B MoE モデルを **フル 1M コンテキスト（`1,048,000` トークン完走）・高精度 K8V4 KV キャッシュ・MTP 投機デコード有効** のまま **RAM 版と 100% ビット完全一致** で動かすための MFlashKV 風 3 階層 NVMe KV ページャ実装です。`--kv-cache-mb auto` で **256K＝55.5 tok/s、512K＝37.4 tok/s、768K＝32.2 tok/s、フル 1M（1,048,000 tok・8.12 GiB KV）＝19.8 tok/s** をゼロエラーで実測しています。
>
> Upstream Strata documentation is preserved at [docs/STRATA_UPSTREAM_README.md](docs/STRATA_UPSTREAM_README.md).

---

## Highlights & Measured Benchmarks

Measured on **Windows 11 x64 / NVIDIA RTX 5060 (8 GB VRAM, `sm_120`) / 32 GB System RAM / Gen4 NVMe SSD** with `Qwen4-35B-A3B` (`UD-Q4_K_XL`, 19.92 GiB MoE arena) + updated Dec 7 Unsloth MTP packed as `iq4_nl` (543 MiB VRAM), **`--kv k8v4`**, **`--kv-resident 4096`**, **`--prefill 512`**, identical prompts (`128` generated tokens):

### Head-to-Head: Stock Strata (`--kv-tier ram`) vs Jimoto-no-MFlashKV (`--kv-tier ssd`)

| Configuration | `--max-context` | Pinned KV RAM | MoE RAM Arena | VRAM Expert Slots | Depth 64 | Depth 65K | Depth 131K | Depth 262K |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Stock Strata (`ram`)** | **262,144 (262K)** | 1.99 GiB | 19.92 GiB (100% RAM) | 512 (1009 MiB) | **89.45 tok/s** | **82.99 tok/s** | **81.38 tok/s** | **68.58 tok/s** *(262K cap)* |
| **MFlashKV (`ssd`, L2=512M)** | **262,144 (262K)** | **0.50 GiB** | **19.92 GiB (100% RAM)** | **543** (1071 MiB) | **90.46 tok/s** | **68.00 tok/s** | **72.05 tok/s** | **23.28 tok/s** *(4.1× overflow)* |
| **MFlashKV (`ssd`, L2=2.0G)** | **262,144 (262K)** | **2.00 GiB** | **19.92 GiB (100% RAM)** | **543** (1071 MiB) | **90.15 tok/s** | **70.49 tok/s** | **97.17 tok/s** | **65.78 tok/s** *(L2 hit 99.6%)* |
| **Stock Strata (`ram`)** | **1,048,576 (1M)** | **7.97 GiB** (+1G MTP) | **0 GiB (SSD spill!)** | **0** | **3.11 tok/s** | *(~1 hr prefill)* | *(impractical)* | *(impractical)* |
| **MFlashKV (`ssd`, L2=512M)** | **1,048,576 (1M)** | **0.50 GiB** | **19.92 GiB (100% RAM)** | **64** (128 MiB) | **83.68 tok/s** | **76.96 tok/s** | **53.94 tok/s** | — |
| **MFlashKV (`ssd`, L2=1.5G)** | **1,048,576 (1M)** | **1.50 GiB** | **19.92 GiB (100% RAM)** | **62** (124 MiB) | — | — | **78.69 tok/s** | **42.85 tok/s** *(NVMe overflow)* |
| **MFlashKV (`ssd`, L2=2.0G)** | **1,048,576 (1M)** | **2.00 GiB** | **19.92 GiB (100% RAM)** | **60–66** | **81.59 tok/s** | **57.24 tok/s** | **57.41 tok/s** | **52.46 tok/s** *(L2 hit 99.4%)* |

> **Why this matters**: On a 32 GB RAM machine, requesting `--max-context 1048576` on stock Strata pins 7.97 GiB of KV + ~1 GiB of MTP host backup, starving the 19.92 GiB MoE expert arena (`arena_mib=0`) and collapsing decode from **89.45 → 3.11 tok/s** (reading 49.3 GB from SSD just for 128 tokens at a 64-token prompt). **Jimoto-no-MFlashKV eliminates the 1M RAM cliff completely — 26.9× faster at 1M context (3.11 → 83.68 tok/s)**, holding **97% of Stock 262K's speed at 131K (78.69 vs 81.38 tok/s)** and sustaining **52.46 tok/s at 262K** (`L2=2.0 GiB`, only 54 ms total NVMe overhead) or **42.85 tok/s** (`L2=1.5 GiB`) even while spilling active KV onto NVMe.

### Full 0 → 1,048,000 (~1M) Continuous Run (`--kv-cache-mb auto` → `L2 = 2,176 MiB`)

Single continuous session (`--prompt-cache 1 --prompt-cache-every 0`, `--kv k8v4`, `--max-context 1048576`, `arena_mib=20400` 100% RAM-resident MoE, `NVMe=8.12 GiB`, **0 errors / 0 timeouts** all the way to **1,048,128 tokens**):

| Context Depth | Live KV Size | Segment Prefill | Cumulative Prefill | **Decode (pure)** | MTP Accepted | Decode L2 Hit | Decode NVMe (`submit+wait`) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **65,536 (64K)** | 0.51 GiB | **659.3 tok/s** | 1.7 min | **56.57 tok/s** | 69 / 90 (76.7%) | **100.00%** | 19.9 ms (0.16 ms/tok) |
| **131,072 (128K)** | 1.02 GiB | **503.2 tok/s** | 3.8 min | **55.54 tok/s** | 76 / 91 (83.5%) | **100.00%** | 19.3 ms (0.15 ms/tok) |
| **262,144 (256K)** | 2.03 GiB | **454.7 tok/s** | 8.6 min | **55.49 tok/s** | 80 / 104 (76.9%) | **100.00%** | 22.9 ms (0.18 ms/tok) |
| **524,288 (512K)** | 4.06 GiB (2× L2) | **236.6 tok/s** | 27.1 min | **37.36 tok/s** | 96 / 141 (68.1%) | **80.17%** | **648.0 ms** (5.06 ms/tok) |
| **786,432 (768K)** | 6.09 GiB (3× L2) | **167.1 tok/s** | 53.2 min | **32.22 tok/s** | 93 / 146 (63.7%) | **77.74%** | **765.8 ms** (5.98 ms/tok) |
| **1,048,000 (~1M)** | **8.12 GiB (4× L2)** | **123.3 tok/s** | **88.6 min** | **19.82 tok/s** | 83 / 137 (60.6%) | **70.45%** | **1,187.8 ms** (9.28 ms/tok) |

> Even at **1,048,000 tokens** (8.12 GiB active K8V4 KV cache = 4× L2 capacity) on an **8 GB VRAM RTX 5060**, decode stays at **19.82 tok/s** — **6.4× faster** than Stock Strata 1M at just 64 tokens (3.11 tok/s) — with NVMe I/O accounting for only 18.4% of decode time (`1,187.8 ms / 6,459.3 ms`).

### Detailed 1M-Context K8V4 Curve & NVMe Breakdown (`--max-context 1048576`)

| Context Depth | L2 Pinned RAM | Prefill | **Decode (pure)** | MTP Accepted | Decode L2 Hit | Decode NVMe Overhead |
|---:|---:|---:|---:|---:|---:|---:|
| **64 tok** | 512 MiB | 112.6 tok/s | **83.68 tok/s** | 81 / 81 (100%) | 100.00% | 0.31 ms |
| **65,536 tok** | 512 MiB | 637.1 tok/s | **76.96 tok/s** | 79 / 83 (95.2%) | 99.62% | 18.5 ms |
| **131,072 tok** (2× L2 overflow) | 512 MiB | 505.6 tok/s | **53.94 tok/s** | 79 / 82 (96.3%) | 83.32% | 303.5 ms |
| **131,072 tok** | **1,536 MiB** | 573.2 tok/s | **78.69 tok/s** | 88 / 90 (97.8%) | 100.00% | 12.2 ms |
| **262,144 tok (256K)** (2.08 GiB KV > L2) | **1,536 MiB** | 448.7 tok/s | **42.85 tok/s** | 73 / 95 (76.8%) | **92.11%** | **328.8 ms** (2.57 ms/tok) |
| **64 tok** | **2,048 MiB** | 112.8 tok/s | **81.59 tok/s** | 81 / 81 (100%) | 100.00% | 0.43 ms |
| **65,536 tok** | **2,048 MiB** | 660.7 tok/s | **57.24 tok/s** | 70 / 83 (84.3%) | 100.00% | 20.2 ms |
| **131,072 tok** | **2,048 MiB** | 569.8 tok/s | **57.41 tok/s** | 67 / 81 (82.7%) | 100.00% | 22.6 ms |
| **262,144 tok (256K)** (near-full L2) | **2,048 MiB** | **498.2 tok/s** | **52.46 tok/s** | 66 / 90 (73.3%) | **99.37%** | **54.2 ms** (0.42 ms/tok) |

### Bit-Exact Verification (`--kv-tier ram` vs `--kv-tier ssd`)

Tested under forced heavy NVMe thrashing (`--kv-resident 4096`, `--kv-cache-mb 32`, `--pcie-frac 0`, 2 consecutive requests in `--serve`, `STRATA_KV_SSD_VERIFY=1` FNV-1a round-trip CRC):
- **`k8v4`**: **128 / 128 tokens 100% bit-exact** (29,933 NVMe reads, 3,120 QD=32 writes, 12 partial-superpage RMW reads, **0 CRC errors**)
- **`q4_0`**: **128 / 128 tokens 100% bit-exact**
- **CPU + NVMe unit test (`kv_ssd_tier_test`)**: Suite 1 (`Q4_0` 120/120 PASS) + Suite 2 (`K8V4` SoA→AoS planes, QD=32 eviction, partial-superpage RMW, `prepare_write_all_layers`, isolated `reset_layer`: 64/64 PASS) + Suite 3 (deterministic `--kv-cache-mb auto` sizing across 6 RAM/context regimes: PASS)

---

## Architecture Overview

```text
+-------------------------------------------------------------------+
| VRAM L1 (--kv-resident 4096)                                      |
|   32 MiB total for 10 QSA layers (K8V4)                           |
|   + Reclaimed 256 MiB float64 RoPE table -> MTP + VRAM experts    |
+-----------------------------^-------------------------------------+
                              | PCIe UVA / Coalesced uint4 copy
+-----------------------------v-------------------------------------+
| Pinned RAM L2 (--kv-cache-mb 512..2048, Global Exact-LRU)         |
|   Fixed-address CUDA-Graph-safe pool + per-layer page table       |
|   Block-Major (AoS) superpages (M=16 blocks = 64 cells):          |
|     Q4_0 : 36 KiB (0.0% pad) | K8V4 : 52 KiB (1.9% pad)           |
|     INT8 : 68 KiB (3.0% pad) | FP16 : 128 KiB (0.0% pad)          |
+-----------------------------^-------------------------------------+
                              | DirectFile Overlapped IOCP (QD=32)
                              | Condition-variable I/O wake (verify.cpp)
+-----------------------------v-------------------------------------+
| NVMe L3 (--kv-ssd-path, unbuffered FILE_FLAG_NO_BUFFERING)        |
|   5.63 GiB (Q4_0) / 8.12 GiB (K8V4) at 1,048,576 context          |
+-------------------------------------------------------------------+
```

Key engineering pieces:
- **Zero-approximation AoS superpage tiering** across all 4 Strata KV formats (`Q4_0`, `K8V4`, `INT8`, `FP16`) with exact partial-superpage Read-Modify-Write (`layer_gen` / `sp_written_gen`), UVA decode writeback pinning (`prepare_write_all_layers`), and isolated per-layer `reset_layer()`.
- **1M-context VRAM reclamation**: skips unused float64 RoPE tables when native RoPE is active (+256 MiB VRAM) and skips full-context pinned host backup for the MTP ring under `--kv-tier ssd` (+1.0 GiB RAM), keeping all MoE experts resident in RAM while unlocking MTP + VRAM expert cache slots on 8 GB GPUs.
- **High-throughput Windows NVMe I/O**: QD=32 parallel cold dirty writeback in `acquire_slot`, persistent pinned host staging in `kv_unstage_to_host`, and condition-variable `wait_io_idle` wakeup in `verify.cpp` to eliminate Windows IOCP starvation without timer-tick sleep overhead.

---

## Quick Start (Windows + CUDA)

### Prerequisites
- Windows 11 x64, NVIDIA GPU (tested on RTX 5060 `sm_120`, 8 GB VRAM), 32 GB RAM recommended for 35B MoE
- Visual Studio 2022 Build Tools (`Desktop development with C++`) + Ninja
- NVIDIA CUDA Toolkit (tested with CUDA 13.5)
- Python 3.10+ (for benchmark / parity / MTP conversion scripts)

### 1. Clone, Build & Run Unit Tests (One Command)

```powershell
git clone https://github.com/onemunanoyo/Jimoto-no-MFlashKV.git
cd Jimoto-no-MFlashKV

# Build strata.exe AND run standalone CPU + DirectFile NVMe unit tests:
.\scripts\mflashkv\build_windows.ps1 -RunUnitTest
```

To run only the standalone NVMe unit test + 1M trace microbenchmark without needing a model download:
```powershell
.\scripts\mflashkv\build_windows.ps1 -UnitTestOnly
```

### 2. (Recommended) Pack the Updated Unsloth MTP Draft Head as `iq4_nl`

Packing the standalone `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` from `unsloth/Qwen4-35B-A3B-GGUF` into Strata's `iq4_nl` runtime format reduces MTP VRAM from **929 MiB to 543 MiB** (+386 MiB freed for VRAM expert slots at 1M context):

```powershell
hf download unsloth/Qwen4-35B-A3B-GGUF MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf --local-dir .\mtp-download
python .\terminal\tools\qwen4_mtp_rt.py `
  --gguf .\mtp-download\MTP\mtp-Qwen4-35B-A3B-Q8_0.gguf `
  --out  .\mtp-rt-dec7-iq4nl `
  --experts iq4_nl
```

### 3. Launch 1M Context (K8V4 + NVMe Tier + MTP)

```powershell
.\scripts\mflashkv\run_1m_k8v4.ps1 `
  -Pack    "path\to\strata-pack-dir" `
  -Native  "path\to\trunk40.gguf" `
  -Ple     "path\to\model-00002-of-00002.gguf" `
  -Profile "path\to\expert-profile-40x256.bin" `
  -Mtp     ".\mtp-rt-dec7-iq4nl" `
  -KvCacheMb auto
```

> **Tip**: Always keep `-Prefill 512` (the script default) on 8 GB GPUs at 1M context; `--prefill auto` selects larger chunks that can spill into WDDM shared memory. `-KvCacheMb auto` (the default) deterministically sizes L2 from `available_RAM - MoE_arena - 3.0 GiB headroom` (capped by full-context KV and 4 GiB), e.g. selecting `576 MiB` at 64K (94.4 tok/s) and `~2,176 MiB` at 1M (85.1 tok/s) on 32 GB RAM hosts while guaranteeing the MoE arena stays in RAM.

### 4. Reproduce Benchmarks & Bit-Exact Parity Yourself

```powershell
# 1M-context curve benchmark (64 -> 65K -> 131K -> 256K):
python .\scripts\mflashkv\bench_1m_curve.py `
  --exe .\build-cuda\strata.exe `
  --pack "path\to\strata-pack-dir" `
  --native "path\to\trunk40.gguf" `
  --ple "path\to\model-00002-of-00002.gguf" `
  --profile "path\to\expert-profile-40x256.bin" `
  --mtp ".\mtp-rt-dec7-iq4nl" `
  --kv k8v4 --l2-mb 2048 --depths 64 65536 131072 262144

# Bit-exact RAM vs SSD parity + FNV-1a NVMe CRC test:
python .\scripts\mflashkv\test_parity.py `
  --exe .\build-cuda\strata.exe `
  --pack "path\to\strata-pack-dir" `
  --native "path\to\trunk40.gguf" `
  --ple "path\to\model-00002-of-00002.gguf" `
  --profile "path\to\expert-profile-40x256.bin" `
  --modes k8v4 q4_0 --l2-mb 32 --verify-crc
```

---

## New CLI Flags

| Flag | Default | Description |
|---|---:|---|
| `--kv-tier ram\|ssd` | `ram` | KV backing store when `--kv-resident` is active. `ssd` uses pinned RAM L2 LRU + DirectFile NVMe L3. |
| `--kv-cache-mb N\|auto` | `auto` | Pinned RAM L2 pool size in MiB. `auto` deterministically sizes L2 from `avail_RAM - MoE_arena - headroom` capped by full-context KV and 4,096 MiB (`[256..4096]` MiB, 64 MiB steps). |
| `--kv-ssd-path PATH` | OS temp file | NVMe backing file path (preallocated dynamically to active QSA layers × context). |

Environment variables:
- `STRATA_KV_SSD_VERIFY=1`: enables FNV-1a checksum verification on every NVMe write/read/RMW round-trip.
- `STRATA_KV_CACHE_HEADROOM_MIB=N`: overrides the RAM safety reserve (default `3072` MiB) used by `--kv-cache-mb auto`.

---

## Known Limitations & Roadmap

This is an active experimental project; please keep the following in mind:
1. **Benchmark workload**: The current 64–256K curve uses a deterministic synthetic token stream; real-document **Needle-in-a-Haystack (NIAH)** benchmarks on codebases/books are next on the list.
2. **Deep prefill (512K–1M)**: Prefill currently re-stages full KV history per chunk (`kv_stage_from_host`), which is fast up to ~256K (`448–637 tok/s`) but grows quadratically past L2 capacity. Double-buffered or sparse prefill staging is planned.
3. **Platform testing**: Windows 11 + CUDA 13.5 (`sm_120`) is thoroughly verified. POSIX `DirectFile::open_rw`/`submit_write` is implemented for Linux but awaits native Linux hardware testing.
4. **First-run NTFS VDL warm-up**: On Windows NTFS, the very first write pass to a newly created 8 GiB `.kv` file triggers NTFS Valid-Data-Length zero-fill once; subsequent runs on the same file run at full NVMe speed.
5. **Next performance targets**: FP16/BF16 `idx_pooled` (+640 MiB VRAM reclamation on 8 GB GPUs) and wiring split async `submit_prefetch`/`finish_prefetch` behind Strata's 3-layer GDN compute window.

---

## Credits & License

- Built on top of **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and the Strata contributors (MIT License).
- 3-tier superpage NVMe KV paging architecture inspired by MFlashKV.
- Licensed under the [MIT License](LICENSE).
