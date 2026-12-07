#!/usr/bin/env python3
"""Bit-exact parity test: Stock `--kv-tier ram` vs MFlashKV `--kv-tier ssd`.

Forces heavy L1 misses (--kv-resident 4096), heavy L2->NVMe evictions & RMW (--l2-mb 32),
multi-request session reset (2 consecutive requests), and optionally full FNV-1a NVMe CRC checks.

Example:
  python scripts/mflashkv/test_parity.py \
      --exe build-cuda/strata.exe \
      --pack /path/to/pack \
      --native /path/to/trunk40.gguf \
      --ple /path/to/model-00002-of-00002.gguf \
      --profile /path/to/expert-profile-40x256.bin \
      --modes k8v4 q4_0 --verify-crc
"""
from __future__ import annotations

import argparse
import os
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def make_prompt(n_tokens: int, seed_offset: int = 0) -> list[int]:
    prefix = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198]
    suffix = [151645, 198, 151644, 77091, 198]
    body_len = max(16, n_tokens - len(prefix) - len(suffix))
    x = 123456789 + seed_offset * 99991
    body = []
    for _ in range(body_len):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        body.append(1000 + (x % 30000))
    return prefix + body + suffix


def prepend_cuda_path(env: dict[str, str]) -> None:
    if platform.system() != "Windows":
        return
    cuda_root = env.get("CUDA_PATH", "")
    if not cuda_root:
        base = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        if base.exists():
            dirs = sorted([p for p in base.iterdir() if p.is_dir()], reverse=True)
            if dirs:
                cuda_root = str(dirs[0])
    if cuda_root:
        bins = [str(Path(cuda_root) / "bin" / "x64"), str(Path(cuda_root) / "bin")]
        bins = [b for b in bins if Path(b).exists()]
        if bins:
            env["PATH"] = os.pathsep.join(bins) + os.pathsep + env.get("PATH", "")


def run_serve(args: argparse.Namespace, kv_mode: str, tier: str, prompts: list[list[int]]) -> tuple[list[list[int]], list[str]]:
    cmd = [
        args.exe, "--serve",
        "--pack", args.pack,
        "--native", args.native,
        "--native-dense-gguf", args.native,
        "--ple-gguf", args.ple,
        "--expert-profile", args.profile,
        "--expert-cache", "512",
        "--pcie-frac", "0",
        "--prefill", "auto",
        "--vram-reserve-mib", "1536",
        "--kv", kv_mode,
        "--spec", "3",
        "--spec-min-p", "0.5",
        "--max-context", str(args.ctx),
        "--kv-resident", str(args.kv_resident),
        "--kv-tier", tier,
        "--host-core", "sibling",
        "--prompt-cache", "0",
        "--conversation-cache-mib", "0",
    ]
    if tier == "ssd":
        ssd_path = Path(tempfile.gettempdir()) / f"jimoto_parity_{kv_mode}.kv"
        if ssd_path.exists():
            ssd_path.unlink()
        cmd += ["--kv-cache-mb", str(args.l2_mb), "--kv-ssd-path", str(ssd_path)]

    env = os.environ.copy()
    env["STRATA_RESIDENT_HEADROOM_GIB"] = "4"
    if args.verify_crc:
        env["STRATA_KV_SSD_VERIFY"] = "1"
    prepend_cuda_path(env)

    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env, bufsize=1,
    )
    notes: list[str] = []
    outputs: list[list[int]] = []
    try:
        assert proc.stdout is not None and proc.stdin is not None
        for line in proc.stdout:
            s = line.rstrip()
            if "KvSsdTier" in s or "KV streaming" in s or "ERR" in s:
                notes.append(s)
            if s.startswith("READY"):
                break
        for idx, p in enumerate(prompts):
            proc.stdin.write(f"GEN {args.max_new} " + ",".join(map(str, p)) + "\n")
            proc.stdin.flush()
            toks: list[int] = []
            for line in proc.stdout:
                s = line.rstrip()
                if s.startswith("T "):
                    toks.append(int(s[2:].split()[0]))
                else:
                    if "KvSsdTier" in s or "CRC-" in s or s.startswith("DONE") or "ERR" in s or "failed" in s.lower():
                        notes.append(f"[req{idx}] {s}")
                    if s.startswith("DONE") or s.startswith("ERR") or s.startswith("END"):
                        break
            outputs.append(toks)
        try:
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
        except OSError:
            pass
    finally:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
    return outputs, notes


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default="build-cuda/strata.exe" if platform.system() == "Windows" else "build-cuda/strata")
    ap.add_argument("--pack", required=True)
    ap.add_argument("--native", required=True)
    ap.add_argument("--ple", required=True)
    ap.add_argument("--profile", required=True)
    ap.add_argument("--modes", nargs="+", default=["k8v4", "q4_0"], choices=("k8v4", "q4_0", "int8", "fp16"))
    ap.add_argument("--l2-mb", type=int, default=32, help="Small L2 forces heavy NVMe eviction/reload/RMW")
    ap.add_argument("--kv-resident", type=int, default=4096)
    ap.add_argument("--ctx", type=int, default=32768)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--verify-crc", action="store_true", help="Enable STRATA_KV_SSD_VERIFY=1 FNV-1a round-trip checks")
    a = ap.parse_args()

    prompts = [make_prompt(10500, seed_offset=0), make_prompt(9200, seed_offset=1)]
    all_ok = True
    for kv_mode in a.modes:
        print(f"\n================ PARITY TEST: kv={kv_mode} (prompts={[len(p) for p in prompts]}, L1={a.kv_resident}, L2={a.l2_mb}MiB) ================", flush=True)
        t0 = time.perf_counter()
        ram_out, ram_notes = run_serve(a, kv_mode, "ram", prompts)
        print(f"RAM tier finished in {time.perf_counter() - t0:.1f}s", flush=True)
        for n in ram_notes:
            print("  RAM:", n, flush=True)

        t1 = time.perf_counter()
        ssd_out, ssd_notes = run_serve(a, kv_mode, "ssd", prompts)
        print(f"SSD tier finished in {time.perf_counter() - t1:.1f}s", flush=True)
        for n in ssd_notes:
            print("  SSD:", n, flush=True)

        crc_errs = [n for n in ssd_notes if "CRC-" in n]
        if crc_errs:
            print(f"  FAIL: detected {len(crc_errs)} NVMe CRC errors!", flush=True)
            all_ok = False

        for i in range(len(prompts)):
            match = ram_out[i] == ssd_out[i] and len(ram_out[i]) == a.max_new
            n_same = sum(1 for x, y in zip(ram_out[i], ssd_out[i]) if x == y)
            status = "PASS (100% BIT-EXACT)" if match else "FAIL"
            print(f"  Req #{i} ({len(prompts[i])} prompt tok -> {len(ssd_out[i])} gen tok): {status} [{n_same}/{len(ram_out[i])} match]")
            if not match:
                all_ok = False
                for k, (x, y) in enumerate(zip(ram_out[i], ssd_out[i])):
                    if x != y:
                        print(f"    First mismatch at token {k}: RAM={x}, SSD={y}")
                        break
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
