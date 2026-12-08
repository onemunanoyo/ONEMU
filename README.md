# ONEMU — On-demand NVMe-enabled Memory Unification

**English** | [日本語 (README.ja.md)](README.ja.md)

**Bit-exact 3-tier NVMe KV cache (`VRAM (Tier 1) -> Host RAM Cache (Tier 2) -> NVMe (Tier 3)`) built on [Strata](https://github.com/Niko1221/Strata), running 35B MoE (`Qwen4-35B-A3B`) at up to 1M context (`ctx=1,048,576`) with K8V4 + MTP on an 8 GB VRAM GPU.** *(Formerly `Jimoto-no-MFlashKV`.)*

[Architecture](docs/ONEMU_ARCHITECTURE.md) · [Full Benchmarks](docs/BENCHMARKS.md) · [Public Audit Report](bench/mflashkv_audit/AUDIT_REPORT.md) · [Quick Start](#quick-start-windows--cuda) · [Contributing](.github/CONTRIBUTING.md)

> [!NOTE]
> **Reference Implementation / No Maintenance Guarantee:** ONEMU is published as a personal experimental & reference implementation **as-is** under the MIT License. GitHub Issues are intentionally disabled and ongoing maintenance or support is **not guaranteed**. Forks, derivative projects, and upstream adoption (including into Strata or other engines) are warmly welcomed — see **[Open Optimization & Hardening Opportunities](docs/ONEMU_ARCHITECTURE.md#6-open-optimization--hardening-opportunities-for-forks--upstream)** for known next wins!

---

## Why ONEMU?

On a 32 GB RAM PC running a 35B MoE model (`19.92 GiB` expert arena), requesting 1M context on stock Strata pins **7.97 GiB** of K8V4 KV cache + **~1 GiB** of MTP host backup in RAM—starving the MoE arena to disk and collapsing decode from **89.45 → 3.11 tok/s**.

ONEMU eliminates the 1M RAM cliff by unifying **VRAM (Tier 1)**, a bounded **Host RAM Cache (Tier 2, Exact-LRU)**, and **unbuffered DirectFile NVMe (Tier 3)** behind zero-approximation Block-Major (AoS) superpages—keeping all MoE experts resident in RAM with **100% bit-exact parity** against `--kv-tier ram`.

### Key Results at a Glance

> **Tested Setup:** RTX 5060 (8 GB VRAM) / 32 GB RAM / Gen4 NVMe · **[`onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF) (`UD-Q4_K_XL`, `33.75 GiB` GGUF: `23.02 GiB` trunk + `10.73 GiB` PLE, `19.92 GiB` MoE arena)** + updated latest Unsloth MTP (`Q8_0` `1.87 GiB` → Strata `IQ4_NL`, `542 MiB` VRAM) · `--kv k8v4` (`8.12 GiB` at 1M).

| Benchmark | Result | Details |
|---|---|---|
| **262K Bit-Exact Proof** (`openai/mrcr` 242K & `RMT-team/babilong` 255K, 4× forced NVMe overflow) | **100% BIT-EXACT** (`341/341` & `14/14` tok), **0 CRC errors** | SSD decode **+21.3% faster** than RAM on MRCR 242K (`18.09` vs `14.91 tok/s`) |
| **262K Practical (5-Seed + 4-Turn)** (`openai/mrcr` 242K, MTP ON) | **`pass@5 = 5/5` (`1.0000`)**, **54.56 tok/s** median | Multi-turn resume TTFT `~1.5 s`, all turns PASS |
| **1M Continuous Scaling (`--kv-cache-mb auto`)** (`1,048,000` tok, `8.12 GiB` KV) | **19.82 tok/s** at 1M (**6.4×** faster than Stock 1M at 64 tok) | Zero OOM / zero errors from 0 → 1,048,128 tok |
| **~1M Public End-to-End** (`openai/mrcr` #108, `994,974` tok, 5-seed resume) | **12.13 tok/s** median (`<0.4 s` resume), **0 OOM/crashes** | Exact prefix/title/opening recalled; full breakdown in audit report |

> See **[`docs/BENCHMARKS.md`](docs/BENCHMARKS.md)** for full scaling curves and RAM-cache sweeps, and **[`bench/mflashkv_audit/AUDIT_REPORT.md`](bench/mflashkv_audit/AUDIT_REPORT.md)** for all 36 externally auditable JSON runs and sanitized raw logs.

---

## Architecture at a Glance

```text
+-------------------------------------------------------------------+
| VRAM (Tier 1) — --kv-resident 4096 (32 MiB K8V4 for 10 QSA layers)|
+-----------------------------^-------------------------------------+
                              | PCIe UVA / Coalesced uint4 copy
+-----------------------------v-------------------------------------+
| Host RAM Cache (Tier 2) — --kv-cache-mb N|auto (Exact-LRU)        |
|   Fixed-address pinned pool, AoS superpages (Q4_0/K8V4/INT8/FP16) |
+-----------------------------^-------------------------------------+
                              | DirectFile Overlapped IOCP (QD=32)
+-----------------------------v-------------------------------------+
| NVMe (Tier 3) — --kv-ssd-path (unbuffered direct I/O)             |
|   5.63 GiB (Q4_0) / 8.12 GiB (K8V4) at 1,048,576 context          |
+-------------------------------------------------------------------+
```

- **Zero-approximation paging**: Exact partial-superpage Read-Modify-Write (`layer_gen`), failure-safe I/O completions, short-I/O rejection, transactional prefetch, and optional FNV-1a CRC (`STRATA_KV_SSD_VERIFY=1`).
- **Automatic RAM budgeting**: `--kv-cache-mb auto` reserves headroom so MoE experts never spill to disk.
- **Standalone verification**: 7 CPU + NVMe unit test suites (`kv_ssd_tier_test`) run in CI on Windows (MSVC/IOCP) and Linux (GCC/`O_DIRECT`) without needing a GPU or model weights.

Read the full technical walkthrough in **[`docs/ONEMU_ARCHITECTURE.md`](docs/ONEMU_ARCHITECTURE.md)**.

---

## Quick Start (Windows + CUDA)

### Prerequisites
- Windows 11 x64, NVIDIA GPU (tested on RTX 5060 `sm_120`, 8 GB VRAM), 32 GB RAM recommended for 35B MoE
- Visual Studio 2022 Build Tools (`Desktop development with C++`) + Ninja + NVIDIA CUDA Toolkit (13.0+)
- Python 3.10+ (for benchmark, parity, and MTP conversion scripts)

### 1. Clone, Build & Run Unit Tests

```powershell
git clone https://github.com/onemunanoyo/ONEMU.git
cd ONEMU

# Build strata.exe AND run standalone CPU + DirectFile NVMe unit tests (Suites 1–7):
.\scripts\mflashkv\build_windows.ps1 -RunUnitTest

# Or run unit tests only (no GPU or model download required):
.\scripts\mflashkv\build_windows.ps1 -UnitTestOnly
```

### 2. (Optional) Pack the Latest Unsloth MTP Draft Head as `iq4_nl`

Packing the updated Dec 7 `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (`1.87 GiB`) from [`unsloth/Qwen4-35B-A3B-GGUF`](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) into Strata's `iq4_nl` format (used on top of [`onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/onemunanoyo/Qwen4-35B-A3B-Abliterated-GGUF) `UD-Q4_K_XL`) cuts MTP VRAM from **929 MiB → 542 MiB** (+387 MiB freed for VRAM expert slots at 1M context):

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

> **Tip**: Keep `-Prefill 512` (the default) on 8 GB GPUs at 1M context to avoid WDDM shared-memory spill.

---

## CLI Flags & Environment Variables

| Flag / Env Var | Default | Description |
|---|---:|---|
| `--kv-tier ram\|ssd` | `ram` | KV backing store when `--kv-resident` is active (`ssd` enables Host RAM Cache + DirectFile NVMe). |
| `--kv-cache-mb N\|auto` | `auto` | Host RAM Cache (Tier 2) pinned pool size in MiB (`auto` sizes deterministically in `[256..4096]` MiB). |
| `--kv-ssd-path PATH` | OS temp file | Unbuffered NVMe backing file path (preallocated dynamically to active QSA layers × context). |
| `STRATA_KV_SSD_VERIFY=1` | `0` | Enables 64-bit FNV-1a CRC verification on every NVMe write, read, and RMW round-trip. |
| `STRATA_KV_CACHE_HEADROOM_MIB` | `3072` | RAM safety reserve (MiB) preserved by `--kv-cache-mb auto`. |

---

## Documentation Map

| Document | Contents |
|---|---|
| [`docs/ONEMU_ARCHITECTURE.md`](docs/ONEMU_ARCHITECTURE.md) | 3-tier design, AoS superpages, fault-safety, auto-sizing formula, and Unit Test Suites 1–7 |
| [`docs/BENCHMARKS.md`](docs/BENCHMARKS.md) | Full public & synthetic benchmark tables, RAM Cache sweeps, and reproduction commands |
| [`bench/mflashkv_audit/AUDIT_REPORT.md`](bench/mflashkv_audit/AUDIT_REPORT.md) | Auto-generated 36-run public audit report with pinned HF revisions, JSONs, and sanitized logs |
| [`docs/STRATA_UPSTREAM_README.md`](docs/STRATA_UPSTREAM_README.md) | Preserved upstream Strata documentation |
| [`.github/CONTRIBUTING.md`](.github/CONTRIBUTING.md) & [`.github/SECURITY.md`](.github/SECURITY.md) | Contribution guidelines, CI validation policy, and security / NVMe backing-file notes |

---

## Status & Known Limitations

- **Primary target**: Verified end-to-end on Windows 11 + CUDA 13.0+ (`sm_120`). POSIX `O_DIRECT` passes Linux CI unit tests (`kv_ssd_tier_test`) and awaits native Linux GPU hardware testing.
- **Deep prefill (512K–1M)**: Prefill currently re-stages KV history per chunk; double-buffered/sparse prefill staging is planned.
- **First-run NTFS VDL warm-up**: On Windows NTFS, the first write pass to a newly created 8 GiB `.kv` file triggers NTFS VDL zero-fill once; subsequent runs on the same file run at full NVMe speed.
- **1M model extrapolation**: 262K public evaluation is 100% bit-exact (`pass@5 = 5/5`); at ~1M (`YaRN 4×`), storage and resume run with zero errors while long-output verbatim accuracy reflects the 262K-native base model's extrapolation limit.
- **Want to optimize ONEMU further?** See the concrete roadmap & known opportunities in [`docs/ONEMU_ARCHITECTURE.md`](docs/ONEMU_ARCHITECTURE.md#6-open-optimization--hardening-opportunities-for-forks--upstream) (quadratic 1M prefill I/O, +640 MiB VRAM reclamation, GDN-overlapped async prefetch, Linux `io_uring`, and inherited Strata hardening notes).

---

## Credits & License

- Built on **[Strata](https://github.com/Niko1221/Strata)** by Niko1221 and the Strata contributors (MIT License).
- 3-tier superpage NVMe KV paging architecture inspired by **MFlashKV**.
- Licensed under the [MIT License](LICENSE).
