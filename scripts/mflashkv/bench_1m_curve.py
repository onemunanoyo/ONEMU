#!/usr/bin/env python3
"""Benchmark MFlashKV 3-tier NVMe KV cache decode & prefill curve at up to 1M context.

Example:
  python scripts/mflashkv/bench_1m_curve.py \
      --exe build-cuda/strata.exe \
      --pack /path/to/pack \
      --native /path/to/trunk40.gguf \
      --ple /path/to/model-00002-of-00002.gguf \
      --profile /path/to/expert-profile-40x256.bin \
      --mtp /path/to/mtp-rt-dec7-iq4nl \
      --kv k8v4 --l2-mb auto --depths 64 65536 131072 262144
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


def make_prompt(n_tokens: int) -> list[int]:
    """Build a deterministic chat-framed prompt of exact length `n_tokens`."""
    sys_prefix = [151644, 8948, 198, 2610, 525, 264, 10950, 17847, 13, 151645, 198, 151644, 872, 198]
    tail_question = [
        198, 198, 791, 1657, 290, 264, 6548, 13, 7384, 5762, 11432, 1246, 264, 220, 18, 12, 11686,
        595, 53, 5773, 476, 10542, 4347, 304, 7716, 13, 151645, 198, 151644, 77091, 198,
    ]
    if n_tokens <= len(sys_prefix) + len(tail_question):
        return (sys_prefix + tail_question)[:n_tokens]
    body_len = n_tokens - len(sys_prefix) - len(tail_question)
    vocab_pool = [
        279, 315, 311, 323, 304, 264, 369, 448, 389, 374, 419, 439, 520, 504, 476, 553,
        624, 646, 686, 709, 773, 814, 922, 1052, 1184, 1265, 1378, 1495, 1618, 1781, 1920, 2055,
        2210, 2380, 2500, 2670, 2810, 2990, 3140, 3310, 3500, 3720, 3910, 4120, 4380, 4610, 4890, 5120,
        13, 11, 198, 5338, 6211, 7420, 8190, 9102, 10240, 11500, 12800, 14100, 15400, 16800, 18200, 19600,
    ]
    x = 20261208
    body = []
    for _ in range(body_len):
        x = (1103515245 * x + 12345) & 0x7FFFFFFF
        body.append(vocab_pool[(x >> 8) % len(vocab_pool)])
    return sys_prefix + body + tail_question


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exe", default="build-cuda/strata.exe" if platform.system() == "Windows" else "build-cuda/strata")
    ap.add_argument("--pack", required=True, help="Strata model pack directory")
    ap.add_argument("--native", required=True, help="Path to trunk40.gguf (native dense + routed weights)")
    ap.add_argument("--ple", required=True, help="Path to PLE GGUF shard")
    ap.add_argument("--profile", required=True, help="Path to expert-profile-*.bin")
    ap.add_argument("--mtp", default="", help="Optional path to Strata mtp-rt directory (recommended: iq4_nl)")
    ap.add_argument("--kv", default="k8v4", choices=("k8v4", "q4_0", "int8", "fp16"))
    ap.add_argument("--max-context", type=int, default=1048576)
    ap.add_argument("--kv-resident", type=int, default=4096)
    ap.add_argument("--l2-mb", default="auto", help="L2 pinned RAM MiB or 'auto' (default: auto)")
    ap.add_argument("--prefill", default="512")
    ap.add_argument("--vram-reserve-mib", type=int, default=1536)
    ap.add_argument("--spec", type=int, default=3)
    ap.add_argument("--max-new", type=int, default=128)
    ap.add_argument("--depths", type=int, nargs="+", default=[64, 65536, 131072])
    ap.add_argument("--ssd-path", default="", help="NVMe backing file path (defaults to OS temp dir)")
    ap.add_argument("--headroom-gib", type=int, default=4)
    a = ap.parse_args()

    ssd_path = a.ssd_path or str(Path(tempfile.gettempdir()) / f"strata_1m_{a.kv}.kv")
    cmd = [
        a.exe, "--serve",
        "--pack", a.pack,
        "--native", a.native,
        "--native-dense-gguf", a.native,
        "--ple-gguf", a.ple,
        "--expert-profile", a.profile,
        "--expert-cache", "auto",
        "--prefill", str(a.prefill),
        "--vram-reserve-mib", str(a.vram_reserve_mib),
        "--kv", a.kv,
        "--spec", str(a.spec),
        "--spec-min-p", "0.5",
        "--max-context", str(a.max_context),
        "--kv-resident", str(a.kv_resident),
        "--kv-tier", "ssd",
        "--kv-cache-mb", str(a.l2_mb),
        "--kv-ssd-path", ssd_path,
        "--host-core", "sibling",
        "--prompt-cache", "0",
        "--conversation-cache-mib", "0",
        "--rope-scaling", "yarn",
        "--rope-scale", "4",
    ]
    if a.mtp:
        cmd += ["--mtp", a.mtp]

    env = os.environ.copy()
    env["STRATA_RESIDENT_HEADROOM_GIB"] = str(a.headroom_gib)
    prepend_cuda_path(env)

    print(
        f"=== 1M-Ctx Curve: kv={a.kv}, ctx={a.max_context:,}, prefill={a.prefill}, "
        f"L1={a.kv_resident}, L2={a.l2_mb}MiB, depths={a.depths}, max_new={a.max_new} ===",
        flush=True,
    )
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=env, bufsize=1,
    )
    try:
        assert proc.stdout is not None and proc.stdin is not None
        for line in proc.stdout:
            s = line.rstrip()
            if any(k in s for k in ["KvSsdTier", "RoPE", "mtp:", "loaded ", "INFO ", "ERR", "short of GPU"]):
                print("[INIT]", s, flush=True)
            if s.startswith("READY "):
                print(f"[INIT] READY in {time.perf_counter() - t0:.2f}s", flush=True)
                break

        for depth in a.depths:
            prompt = make_prompt(depth)
            print(f"\n--- Depth: {len(prompt):,} prompt tokens -> generating {a.max_new} tokens ---", flush=True)
            t1 = time.perf_counter()
            proc.stdin.write(f"GEN {a.max_new} " + ",".join(map(str, prompt)) + "\n")
            proc.stdin.flush()
            last_pp = ""
            done_line = ""
            ssd_stats: list[str] = []
            for line in proc.stdout:
                s = line.rstrip()
                if s.startswith("PP "):
                    last_pp = s
                elif "KvSsdTier" in s:
                    ssd_stats.append(s)
                elif s.startswith("DONE "):
                    done_line = s
                    break
                elif s.startswith("ERR "):
                    print("  ERROR:", s, flush=True)
                    break
                elif any(k in s for k in ["timed out", "CRC-", "KvSsdTier: L2 pool", "verify:", "CUDA error", "nonfinite"]):
                    print("  [DIAG]", s, flush=True)
            dt = time.perf_counter() - t1
            parts = done_line.split()
            if len(parts) >= 8:
                gen_n = int(parts[1])
                p_ms = float(parts[3])
                d_ms = float(parts[4])
                acc = int(parts[6])
                off = int(parts[7])
                p_tps = (len(prompt) / (p_ms / 1000.0)) if p_ms > 0 else 0.0
                d_tps = (gen_n / (d_ms / 1000.0)) if d_ms > 0 else 0.0
                print(f"  Prefill : {p_ms:8.1f} ms ({p_tps:6.1f} tok/s) | {last_pp}", flush=True)
                print(
                    f"  Decode  : {d_ms:8.1f} ms ({d_tps:6.2f} tok/s pure) | {gen_n} tok | "
                    f"MTP {acc}/{off} accepted | wall={dt:.2f}s",
                    flush=True,
                )
            for st_line in ssd_stats:
                print(f"  Stats   : {st_line}", flush=True)

        proc.stdin.write("QUIT\n")
        proc.stdin.flush()
    finally:
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()


if __name__ == "__main__":
    main()
