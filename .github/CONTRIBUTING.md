# Contributing to ONEMU

> [!NOTE]
> **Reference Implementation / Best-Effort Only:** ONEMU is published as a personal experimental & reference implementation under the MIT License with **no guarantee of active maintenance, issue triage, or pull request review**. If you want to build on this work, **forking or upstreaming pieces directly into [Strata](https://github.com/Niko1221/Strata) or your own engine is strongly encouraged!**

**AI assistance is welcome. If you do open an issue or PR, you are responsible for understanding every changed line and providing real verification evidence.**

ONEMU (*On-demand NVMe-enabled Memory Unification*) builds a bit-exact 3-tier NVMe KV cache (`VRAM (Tier 1) -> Host RAM Cache (Tier 2) -> NVMe (Tier 3)`) on top of [Strata](https://github.com/Niko1221/Strata).

---

## Before Starting

1. Search existing [issues](https://github.com/onemunanoyo/ONEMU/issues) and [pull requests](https://github.com/onemunanoyo/ONEMU/pulls) (including closed threads).
2. Read [AGENTS.md](../AGENTS.md) and [docs/ONEMU_ARCHITECTURE.md](../docs/ONEMU_ARCHITECTURE.md) before modifying the NVMe KV pager or CUDA engine.
3. For large features, architecture changes, or changes to defaults, open an issue first to align on scope. Focused bug fixes, tests, docs, and benchmark reports can go straight to a PR.
4. Keep one problem per PR and avoid unrelated formatting churn.

---

## Issue & PR Title Format

Every issue and pull request title must start with an area prefix in square brackets (enforced by `.github/workflows/title-area.yml`):

- `[Engine]` — C++/CUDA engine, `kv_ssd_tier`, `DirectFile`, KV formats, and server API
- `[Benchmark]` — public/synthetic benchmark harnesses, audit runs, and reports
- `[Docs]` — README, architecture docs, guides, and comments
- `[GUI]` / `[TUI]` — Strata desktop app or terminal frontend changes
- `[Other]` — CI, build scripts, packaging, and repo hygiene

Example: `[Engine] fix(kv-ssd): reject short NVMe writes during eviction`

---

## Terminology Convention

Across docs, benchmark tables, and new user-facing logs, use the unified 3-tier naming:
- **`VRAM (Tier 1) -> Host RAM Cache (Tier 2) -> NVMe (Tier 3)`**
- **`RAM Cache`** and **`RAM Hit`** (instead of `L1/L2/L3`, while keeping existing CLI flags `--kv-tier`, `--kv-cache-mb`, and `STRATA_*` env vars backward compatible).

---

## Local Verification & Automatic CI

ONEMU currently scopes automatic CI to **CUDA 13.0 build** + **Windows (MSVC / IOCP) and Linux (GCC / O_DIRECT) `kv_ssd_tier_test`** unit tests:

```powershell
# Windows (MSVC + DirectFile IOCP unit tests, Suites 1–7, no GPU/model required):
.\scripts\mflashkv\build_windows.ps1 -UnitTestOnly

# Windows (full CUDA strata.exe build + unit tests):
.\scripts\mflashkv\build_windows.ps1 -RunUnitTest
```

```bash
# Linux (GCC + POSIX O_DIRECT unit tests, Suites 1–7):
g++ -O2 -std=c++20 -pthread -Iengine/include \
  engine/tests/core/kv_ssd_tier_test.cpp \
  engine/src/core/kv_ssd_tier.cpp \
  engine/src/platform/direct_file.cpp \
  -o build-kv-ssd-test/kv_ssd_tier_test
STRATA_KV_SSD_TEST_DIR=/tmp/kv_ssd_test ./build-kv-ssd-test/kv_ssd_tier_test
```

For engine changes touching KV storage, verify bit-exact parity (`--kv-tier ram` vs `--kv-tier ssd`) with `STRATA_KV_SSD_VERIFY=1` (64-bit FNV-1a CRC):

```powershell
python .\scripts\mflashkv\test_parity.py --exe .\build-cuda\strata.exe --modes k8v4 q4_0 --l2-mb 32 --verify-crc ...
```

---

## Reporting Validation Honestly

In your PR description, keep **Passed**, **Failed**, and **Not run** separate:
- List exact commands, commit/environment, and observed results.
- Never present compilation, mocks, or static analysis as hardware execution proof.
- Never fabricate logs, metrics, or test outcomes. If you cannot test on CUDA or Linux hardware locally, state clearly what remains unverified.

---

## Submitting Externally Auditable Benchmarks

Results-only benchmark PRs should be separate from engine code changes and must include:
1. Pinned dataset revision (e.g., Hugging Face commit SHA) and SHA-256 prompt/output hashes.
2. Machine-readable JSON run artifacts (`runs/*.json`) and sanitized raw engine logs (`logs/*.log`) with **zero local paths, usernames, hostnames, or GUIDs**.
3. Both good and poor/failed runs (no cherry-picking).
4. Deterministic summary tables generated via `python scripts/mflashkv/summarize_audit.py`.
