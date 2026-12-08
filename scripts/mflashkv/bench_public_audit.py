"""Externally auditable public-dataset benchmark runner for ONEMU (On-demand NVMe-enabled Memory Unification).

Architecture terminology: VRAM (Tier 1) -> Host RAM Cache (Tier 2) -> NVMe (Tier 3).

Supports sequential overnight execution of:
  - lossless_256k   : 262K RAM vs SSD (RAM Cache=512 MiB forced 4x NVMe overflow, greedy, CRC=1)
  - practical_256k  : 262K public MRCR 5-seed (40..44) + 4-turn multi-turn + ITL P50/P95/P99
  - spec0_baselines : 64K (MTP ON vs --spec 0) + 262K (--spec 0) 5-seed baselines
  - sweep_256k      : 262K Host RAM Cache capacity sweep (256 / 512 / 1024 / 2048 MiB)
  - scale_1m        : ~1M public MRCR (995K tok) 1x prefill + --prompt-cache 5-seed + 3-turn multi-turn
                      (+ optional BABILong 1M qa1)

All logs and JSON records are automatically sanitized (masking local paths, username,
hostname, volume GUIDs; whitelisting only STRATA_* environment variables).
"""
from __future__ import annotations

import argparse
import difflib
import getpass
import hashlib
import json
import math
import os
import platform
import re
import socket
import subprocess
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer


MRCR_DATASET = "openai/mrcr"
MRCR_REVISION = "f4c69fae7cf81f7ca26b9fee34b392a50f6b8a1d"
BABILONG_DATASET = "RMT-team/babilong"
BABILONG_REVISION = "ee0d588794c7ac098062ee0d247c733d62e94fe2"

IM_START_ID = 248045
IM_END_ID = 248046
THINK_START_ID = 248068
THINK_END_ID = 248069
NEWLINE_ID = 198


@dataclass
class BenchmarkSample:
    sample_key: str
    dataset_id: str
    dataset_revision: str
    dataset_file: str
    row_index: int
    task_type: str
    context_band: str
    prompt_messages: list[dict[str, str]]
    prompt_token_ids: list[int]
    prompt_text_sha256: str
    token_ids_sha256: str
    gold_answer: str
    random_prefix: str
    max_new: int
    extra_meta: dict[str, Any]


class Sanitizer:
    """Masks local paths, OS username, hostname, and volume GUIDs from all artifacts."""

    _WIN_PATH_RE = re.compile(r"[A-Za-z]:\\[^\s\"'`,;)\]}>]+")
    _WIN_FWD_PATH_RE = re.compile(r"[A-Za-z]:/[^\s\"'`,;)\]}>]+")
    _POSIX_HOME_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+(?:/[^\s\"'`,;)\]}>]*)?")
    _GUID_RE = re.compile(r"\{[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\}")

    def __init__(self, known_paths: dict[str, str]) -> None:
        self._literal_map: list[tuple[str, str]] = []
        for placeholder, raw in known_paths.items():
            if not raw:
                continue
            for variant in {raw, raw.replace("\\", "/"), raw.replace("/", "\\")}:
                if variant:
                    self._literal_map.append((variant, placeholder))
        self._literal_map.sort(key=lambda kv: len(kv[0]), reverse=True)
        self._user = getpass.getuser() or ""
        self._host = socket.gethostname() or ""

    def sanitize_str(self, text: str) -> str:
        s = text
        for raw, placeholder in self._literal_map:
            if raw in s:
                s = s.replace(raw, placeholder)

        def _mask_path(m: re.Match[str]) -> str:
            val = m.group(0)
            base = re.split(r"[\\/]", val.rstrip("\\/"))[-1]
            return f"<LOCAL_PATH>/{base}" if base else "<LOCAL_PATH>"

        s = self._WIN_PATH_RE.sub(_mask_path, s)
        s = self._WIN_FWD_PATH_RE.sub(_mask_path, s)
        s = self._POSIX_HOME_RE.sub(_mask_path, s)
        s = self._GUID_RE.sub("<GUID>", s)

        if self._host and len(self._host) >= 3:
            s = re.sub(re.escape(self._host), "<HOST>", s, flags=re.IGNORECASE)
        if self._user:
            s = re.sub(rf"(Users[\\/]){re.escape(self._user)}(?=[\\/]|$)", r"\1<USER>", s, flags=re.IGNORECASE)
            if len(self._user) >= 4:
                s = re.sub(rf"(?<![A-Za-z0-9]){re.escape(self._user)}(?![A-Za-z0-9])", "<USER>", s)
        return s

    def sanitize_obj(self, obj: Any) -> Any:
        if isinstance(obj, str):
            return self.sanitize_str(obj)
        if isinstance(obj, list):
            return [self.sanitize_obj(v) for v in obj]
        if isinstance(obj, dict):
            return {str(k): self.sanitize_obj(v) for k, v in obj.items()}
        return obj

    def assert_clean(self, serialized_text: str) -> None:
        # Match actual Windows drive paths (e.g. C:\Users\...) without false-matching JSON-escaped
        # prose like `piece:\n\n-` or `note:\t...`.
        leak_re = re.compile(r"(?<![A-Za-z0-9_])[A-Za-z]:\\(?![ntr\"\\/])[^\s\"'`,;)\]}>]+")
        m = leak_re.search(serialized_text)
        if m:
            raise RuntimeError(f"Sanitization check failed: leaked Windows path {m.group(0)!r}")
        if self._host and len(self._host) >= 4 and self._host.lower() in serialized_text.lower():
            raise RuntimeError("Sanitization check failed: leaked hostname")


def percentile(vals: list[float], pct: float) -> float | None:
    if not vals:
        return None
    s = sorted(vals)
    if len(s) == 1:
        return round(s[0], 3)
    k = (len(s) - 1) * (pct / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(s[int(k)], 3)
    return round(s[f] + (s[c] - s[f]) * (k - f), 3)


def compute_latency_stats(t_start: float, tok_times: list[float]) -> dict[str, Any]:
    if not tok_times:
        return {"ttft_ms": None, "itl_ms": {}, "verify_step_ms": {}}
    ttft_ms = round((tok_times[0] - t_start) * 1000.0, 2)
    itls = [(tok_times[i] - tok_times[i - 1]) * 1000.0 for i in range(1, len(tok_times))]
    # Group MTP bursts arriving within 1.0 ms into verify-step latencies
    step_times = [tok_times[0]]
    for t in tok_times[1:]:
        if (t - step_times[-1]) * 1000.0 >= 1.0:
            step_times.append(t)
    steps = [(step_times[i] - step_times[i - 1]) * 1000.0 for i in range(1, len(step_times))]
    return {
        "ttft_ms": ttft_ms,
        "itl_ms": {
            "count": len(itls),
            "p50": percentile(itls, 50),
            "p95": percentile(itls, 95),
            "p99": percentile(itls, 99),
            "mean": round(sum(itls) / len(itls), 3) if itls else None,
            "max": round(max(itls), 3) if itls else None,
        },
        "verify_step_ms": {
            "count": len(steps),
            "p50": percentile(steps, 50),
            "p95": percentile(steps, 95),
            "p99": percentile(steps, 99),
            "mean": round(sum(steps) / len(steps), 3) if steps else None,
            "max": round(max(steps), 3) if steps else None,
        },
    }


def encode_qwen4_chat(tok: Tokenizer, messages: list[dict[str, str]], thinking_off: bool = True) -> list[int]:
    ids: list[int] = []
    for m in messages:
        role = m["role"]
        content = m["content"]
        ids.append(IM_START_ID)
        ids.extend(tok.encode(role + "\n", add_special_tokens=False).ids)
        if role == "assistant":
            ids.extend([THINK_START_ID, THINK_END_ID])
            content = content.strip()
        ids.extend(tok.encode(content, add_special_tokens=False).ids)
        ids.extend([IM_END_ID, NEWLINE_ID])
    ids.append(IM_START_ID)
    ids.extend(tok.encode("assistant\n", add_special_tokens=False).ids)
    ids.append(THINK_START_ID)
    if thinking_off:
        ids.append(THINK_END_ID)
    return ids


def sha256_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_ints(ids: list[int]) -> str:
    h = hashlib.sha256()
    h.update(",".join(str(x) for x in ids).encode("ascii"))
    return h.hexdigest()


def load_mrcr_sample(
    tok: Tokenizer,
    parquet_file: str,
    row_index: int,
    context_band: str,
    max_new: int,
) -> BenchmarkSample:
    ds = load_dataset(
        MRCR_DATASET,
        data_files=parquet_file,
        split="train",
        streaming=True,
        revision=MRCR_REVISION,
    )
    row = None
    for idx, r in enumerate(ds):
        if idx == row_index:
            row = r
            break
    if row is None:
        raise RuntimeError(f"MRCR row {row_index} not found in {parquet_file}")

    msgs = json.loads(row["prompt"])
    ids = encode_qwen4_chat(tok, msgs, thinking_off=True)
    return BenchmarkSample(
        sample_key=f"mrcr_{context_band}_row{row_index}",
        dataset_id=MRCR_DATASET,
        dataset_revision=MRCR_REVISION,
        dataset_file=parquet_file,
        row_index=row_index,
        task_type="mrcr",
        context_band=context_band,
        prompt_messages=msgs,
        prompt_token_ids=ids,
        prompt_text_sha256=sha256_str(row["prompt"]),
        token_ids_sha256=sha256_ints(ids),
        gold_answer=str(row["answer"]),
        random_prefix=str(row["random_string_to_prepend"]),
        max_new=max_new,
        extra_meta={
            "n_needles": int(row["n_needles"]),
            "desired_msg_index": int(row["desired_msg_index"]),
            "total_messages": int(row["total_messages"]),
            "n_chars": int(row["n_chars"]),
        },
    )


def load_babilong_sample(
    tok: Tokenizer,
    split_name: str,
    row_index: int,
    context_band: str,
    max_new: int = 32,
) -> BenchmarkSample:
    rel_file = f"data/qa1/{split_name}.json"
    local_path = hf_hub_download(
        BABILONG_DATASET,
        rel_file,
        repo_type="dataset",
        revision=BABILONG_REVISION,
    )
    data = json.load(open(local_path, "r", encoding="utf-8"))
    row = data[row_index]
    user_prompt = (
        "Read the following text carefully and answer the question using only the facts in the text. "
        "Reply with ONLY the short answer (one or two words, no explanation).\n\n"
        f"{row['input']}\n\n"
        f"Question: {row['question'].strip()}\nAnswer:"
    )
    msgs = [{"role": "user", "content": user_prompt}]
    ids = encode_qwen4_chat(tok, msgs, thinking_off=True)
    return BenchmarkSample(
        sample_key=f"babilong_qa1_{context_band}_row{row_index}",
        dataset_id=BABILONG_DATASET,
        dataset_revision=BABILONG_REVISION,
        dataset_file=rel_file,
        row_index=row_index,
        task_type="babilong",
        context_band=context_band,
        prompt_messages=msgs,
        prompt_token_ids=ids,
        prompt_text_sha256=sha256_str(user_prompt),
        token_ids_sha256=sha256_ints(ids),
        gold_answer=str(row["target"]).strip(),
        random_prefix="",
        max_new=max_new,
        extra_meta={"question": str(row["question"]).strip(), "split": split_name},
    )


def strip_thinking(text: str) -> str:
    if "</think>" in text:
        return text.split("</think>", 1)[1].strip()
    return text.strip()


def grade_sample(sample: BenchmarkSample, raw_output: str) -> dict[str, Any]:
    cleaned = strip_thinking(raw_output)
    if sample.task_type == "mrcr":
        prefix = sample.random_prefix
        gold = sample.gold_answer
        gold_body = gold[len(prefix):] if gold.startswith(prefix) else gold
        pred_stripped = cleaned.lstrip()
        prefix_match = pred_stripped.startswith(prefix)
        pred_body = pred_stripped[len(prefix):] if prefix_match else pred_stripped
        body_ratio = difflib.SequenceMatcher(None, pred_body, gold_body).ratio()
        official_score = body_ratio if prefix_match else 0.0
        return {
            "grader": "openai_mrcr_official_v1",
            "official_score": round(official_score, 6),
            "prefix_match": prefix_match,
            "body_similarity": round(body_ratio, 6),
            "passed": official_score >= 0.85,
            "pass_threshold": 0.85,
        }
    elif sample.task_type == "babilong":
        target = sample.gold_answer.lower().strip()
        pred_norm = re.sub(r"[^a-z0-9\s]+", " ", cleaned.lower()).strip()
        exact = pred_norm == target
        contains = bool(re.search(rf"\b{re.escape(target)}\b", pred_norm))
        return {
            "grader": "babilong_qa1_exact_v1",
            "official_score": 1.0 if contains else 0.0,
            "exact_match": exact,
            "target_present": contains,
            "passed": contains,
        }
    else:
        # Follow-up turn (check non-empty coherent output, plus optional expected substring)
        expected = sample.gold_answer.strip()
        has_exp = (expected.lower() in cleaned.lower()) if expected else (len(cleaned) >= 20)
        return {
            "grader": "multiturn_followup_v1",
            "official_score": 1.0 if has_exp else 0.0,
            "passed": has_exp,
            "expected_substring": expected,
        }


def collect_hardware_metadata(repo_root: Path) -> dict[str, Any]:
    meta: dict[str, Any] = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python": platform.python_version(),
        "cpu_count_logical": os.cpu_count(),
    }
    try:
        meta["repo_git_sha"] = subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "HEAD"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip()
    except Exception:
        meta["repo_git_sha"] = "unknown"

    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().splitlines()[0]
        parts = [p.strip() for p in smi.split(",")]
        meta["gpu_name"] = parts[0]
        meta["gpu_vram_mib"] = int(parts[1])
        meta["nvidia_driver"] = parts[2]
    except Exception:
        pass

    try:
        smi_hdr = subprocess.check_output(["nvidia-smi"], text=True, stderr=subprocess.DEVNULL, timeout=5)
        cm = re.search(r"CUDA Version:\s*([0-9.]+)", smi_hdr)
        if cm:
            meta["cuda_driver_version"] = cm.group(1)
    except Exception:
        pass

    if platform.system() == "Windows":
        try:
            ps = subprocess.check_output(
                [
                    "powershell", "-NoProfile", "-Command",
                    "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory;"
                    "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name;"
                    "$d = Get-PhysicalDisk | Where-Object { $_.BusType -eq 'NVMe' } | Select-Object -First 1;"
                    "if ($d) { \"$($d.BusType) $($d.MediaType) $($d.FriendlyName)\" } else { 'unknown' }",
                ],
                text=True, stderr=subprocess.DEVNULL, timeout=10,
            ).strip().splitlines()
            if len(ps) >= 1:
                meta["host_ram_gib"] = round(int(ps[0].strip()) / (1024**3), 2)
            if len(ps) >= 2:
                meta["cpu_model"] = ps[1].strip()
            if len(ps) >= 3:
                # Model/bus only — no serial numbers ever queried
                meta["storage_nvme"] = ps[2].strip()
        except Exception:
            pass
    return meta


def query_gpu_mem_mib() -> dict[str, int] | None:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.free", "--format=csv,noheader,nounits"],
            text=True, stderr=subprocess.DEVNULL, timeout=5,
        ).strip().splitlines()[0]
        used, free = [int(x.strip()) for x in out.split(",")]
        return {"vram_used_mib": used, "vram_free_mib": free}
    except Exception:
        return None


def ensure_no_strata_running() -> None:
    if platform.system() == "Windows":
        subprocess.run(
            ["powershell", "-NoProfile", "-Command", "Get-Process -Name strata -ErrorAction SilentlyContinue | Stop-Process -Force"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10,
        )


def parse_sp_disk_bytes(kv_init_line: str) -> int:
    # Example: "strata: KvSsdTier: layers=10 block=3264 B L2=512 MiB (10064 SP x 52 KiB) + NVMe 2.03 GiB ..."
    m = re.search(r"SP\s*x\s*(\d+)\s*KiB", kv_init_line)
    if m:
        return int(m.group(1)) * 1024
    return 52 * 1024


def parse_kv_ssd_line(line: str, sp_disk_bytes: int) -> dict[str, Any] | None:
    m = re.search(
        r"KvSsdTier \[(prefill|decode)\]: L2 hit=([0-9.]+)% \((\d+)/(\d+)\) "
        r"ssd_reads=(\d+) \(rmw=(\d+)\) ssd_writes=(\d+) evictions=(\d+) "
        r"wprep=(\d+)/(\d+) submit=([0-9.]+) ms wait=([0-9.]+) ms",
        line,
    )
    if not m:
        return None
    reads = int(m.group(5))
    writes = int(m.group(7))
    return {
        "phase": m.group(1),
        "ram_cache_hit_pct": float(m.group(2)),
        "ram_cache_hits": int(m.group(3)),
        "ram_cache_lookups": int(m.group(4)),
        "nvme_reads_sp": reads,
        "rmw_reads_sp": int(m.group(6)),
        "nvme_writes_sp": writes,
        "evictions_sp": int(m.group(8)),
        "wprep_hits": int(m.group(9)),
        "wprep_allocs": int(m.group(10)),
        "submit_ms": float(m.group(11)),
        "wait_ms": float(m.group(12)),
        "nvme_read_gb": round((reads * sp_disk_bytes) / 1e9, 4),
        "nvme_write_gb": round((writes * sp_disk_bytes) / 1e9, 4),
        # Preserve legacy keys for backward compatibility with existing summarize scripts
        "l2_hit_pct": float(m.group(2)),
        "ssd_reads": reads,
        "ssd_writes": writes,
        "evictions": int(m.group(8)),
    }


def parse_done_line(line: str) -> dict[str, Any] | None:
    parts = line.split()
    if len(parts) < 8 or parts[0] != "DONE":
        return None
    gen = int(parts[1])
    ptoks = int(parts[2])
    pms = float(parts[3])
    dms = float(parts[4])
    reason = parts[5]
    d_acc = int(parts[6])
    d_off = int(parts[7])
    rec: dict[str, Any] = {
        "generated_tokens": gen,
        "prompt_tokens": ptoks,
        "prompt_ms": pms,
        "decode_ms": dms,
        "prefill_tok_s": round(ptoks / (pms / 1000.0), 3) if pms > 0 else 0.0,
        "decode_tok_s": round(gen / (dms / 1000.0), 3) if dms > 0 else 0.0,
        "stop_reason": reason,
        "drafts_accepted": d_acc,
        "drafts_offered": d_off,
    }
    for tok in parts[8:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                rec[k] = int(v)
            except ValueError:
                rec[k] = v
    return rec


def parse_info_line(line: str) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for tok in line.split()[1:]:
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


class StrataServeRunner:
    def __init__(
        self,
        exe: str,
        cli_args: list[str],
        strata_env: dict[str, str],
        sanitizer: Sanitizer,
        ready_timeout_s: int = 300,
    ) -> None:
        ensure_no_strata_running()
        self.exe = exe
        self.cli_args = cli_args
        self.strata_env = strata_env
        self.sanitizer = sanitizer
        self.startup_lines: list[str] = []
        self.info: dict[str, Any] = {}
        self.kv_init_line: str = ""
        self.sp_disk_bytes: int = 52 * 1024

        env = os.environ.copy()
        for k, v in strata_env.items():
            env[k] = v
        cuda_bin = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin"
        cuda_x64 = r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5\bin\x64"
        if os.path.isdir(cuda_x64):
            env["PATH"] = cuda_x64 + os.pathsep + cuda_bin + os.pathsep + env.get("PATH", "")

        self.proc = subprocess.Popen(
            [exe] + cli_args,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            bufsize=1,
        )
        t0 = time.perf_counter()
        ready = False
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                break
            s = line.rstrip("\r\n")
            san = self.sanitizer.sanitize_str(s)
            self.startup_lines.append(san)
            if s.startswith("INFO "):
                self.info = parse_info_line(s)
            if "KvSsdTier:" in s:
                self.kv_init_line = san
                self.sp_disk_bytes = parse_sp_disk_bytes(s)
            if s.startswith("READY "):
                ready = True
                break
            if time.perf_counter() - t0 > ready_timeout_s:
                self.close()
                raise RuntimeError("Timeout waiting for strata --serve READY")
        if not ready:
            rc = self.proc.wait(timeout=10)
            tail = "\n".join(self.startup_lines[-25:])
            raise RuntimeError(f"strata exited before READY (rc={rc}):\n{tail}")

    def run_request(
        self,
        sample: BenchmarkSample,
        tok: Tokenizer,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        ckpt: int = 0,
        pin_tokens: int = 0,
        request_timeout_s: int = 10800,
    ) -> dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        opt_parts: list[str] = []
        if temperature > 0.0:
            opt_parts.append(f"temperature={temperature} top_p={top_p} top_k={top_k} seed={seed}")
        if pin_tokens > 0:
            opt_parts.append(f"pin={pin_tokens}")
        opt_parts.append(f"ckpt={ckpt}")
        opts = " ".join(opt_parts)
        ids_str = ",".join(str(x) for x in sample.prompt_token_ids)
        cmd = f"GEN {sample.max_new} {opts} {ids_str}\n"

        t0 = time.perf_counter()
        self.proc.stdin.write(cmd)
        self.proc.stdin.flush()

        out_tokens: list[int] = []
        tok_times: list[float] = []
        raw_req_lines: list[str] = []
        done_parsed: dict[str, Any] | None = None
        kv_stats: dict[str, Any] = {}
        crc_errors: list[str] = []
        resume_tokens = 0
        err_line: str | None = None

        while True:
            line = self.proc.stdout.readline()
            if not line:
                err_line = "EOF before DONE"
                break
            s = line.rstrip("\r\n")
            if s.startswith("T "):
                tok_times.append(time.perf_counter())
                out_tokens.append(int(s[2:].split()[0]))
                continue
            san = self.sanitizer.sanitize_str(s)
            raw_req_lines.append(san)
            if s.startswith("RESUME "):
                try:
                    resume_tokens = int(s.split()[1])
                except Exception:
                    pass
            if "CRC-MISMATCH" in s or "CRC-MISSING" in s:
                crc_errors.append(san)
            kv_p = parse_kv_ssd_line(s, self.sp_disk_bytes)
            if kv_p is not None:
                kv_stats[kv_p["phase"]] = kv_p
            if s.startswith("DONE "):
                done_parsed = parse_done_line(s)
                break
            if s.startswith("ERR "):
                err_line = san
                break
            if time.perf_counter() - t0 > request_timeout_s:
                err_line = f"Request timed out after {request_timeout_s}s"
                break

        wall_s = round(time.perf_counter() - t0, 3)
        dec_ids = [t for t in out_tokens if t != IM_END_ID]
        decoded_text = tok.decode(dec_ids)
        grade = grade_sample(sample, decoded_text)
        lat = compute_latency_stats(t0, tok_times)

        tot_read_gb = round(sum(v.get("nvme_read_gb", 0.0) for v in kv_stats.values()), 4)
        tot_write_gb = round(sum(v.get("nvme_write_gb", 0.0) for v in kv_stats.values()), 4)

        return {
            "wall_s": wall_s,
            "error": err_line,
            "resume_tokens": resume_tokens,
            "sampling": {
                "greedy": temperature <= 0.0,
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
                "seed": seed,
                "ckpt": ckpt,
                "pin_tokens": pin_tokens,
            },
            "done": done_parsed,
            "latency": lat,
            "kv_ssd_stats": kv_stats,
            "nvme_io_total": {
                "sp_disk_bytes": self.sp_disk_bytes,
                "total_read_gb": tot_read_gb,
                "total_write_gb": tot_write_gb,
            },
            "crc_error_count": len(crc_errors),
            "crc_error_lines": crc_errors,
            "gpu_mem_after": query_gpu_mem_mib(),
            "output_token_count": len(out_tokens),
            "output_token_ids": out_tokens,
            "output_token_ids_sha256": sha256_ints(out_tokens),
            "output_text": decoded_text,
            "grading": grade,
            "raw_request_lines": raw_req_lines,
        }

    def close(self) -> None:
        try:
            if self.proc.stdin:
                self.proc.stdin.write("QUIT\n")
                self.proc.stdin.flush()
        except OSError:
            pass
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait(timeout=5)
        ensure_no_strata_running()


def build_base_args(
    args: argparse.Namespace,
    tier: str,
    max_context: int,
    kv_cache_mb: str,
    expert_cache: str,
    spec: int,
    use_mtp: bool,
    prefill: str,
    pcie_frac: str | None,
    yarn_1m: bool,
    ssd_path: str,
    prompt_cache: int = 0,
) -> list[str]:
    cli = [
        "--serve",
        "--pack", args.pack,
        "--native", args.native,
        "--native-dense-gguf", args.native,
        "--ple-gguf", args.ple,
        "--expert-profile", args.profile,
        "--expert-cache", expert_cache,
        "--prefill", prefill,
        "--vram-reserve-mib", str(args.vram_reserve_mib),
        "--kv", args.kv,
        "--spec", str(spec),
        "--spec-min-p", "0.5",
        "--max-context", str(max_context),
        "--kv-resident", str(args.kv_resident),
        "--kv-tier", tier,
        "--host-core", "sibling",
        "--prompt-cache", str(prompt_cache),
        "--prompt-cache-every", "0",
        "--conversation-cache-mib", "0",
    ]
    if pcie_frac is not None:
        cli += ["--pcie-frac", pcie_frac]
    if tier == "ssd":
        if os.path.exists(ssd_path):
            try:
                os.remove(ssd_path)
            except OSError:
                pass
        cli += ["--kv-cache-mb", str(kv_cache_mb), "--kv-ssd-path", ssd_path]
    if use_mtp and args.mtp:
        cli += ["--mtp", args.mtp]
    else:
        # Disable prompt-lookup suffix drafting too so non-MTP baseline is pure 1-token/step decoding.
        cli += ["--lookup-max-t", "0"]
    if yarn_1m:
        cli += ["--rope-scaling", "yarn", "--rope-scale", "4"]
    return cli


def save_run_artifact(
    out_dir: Path,
    run_id: str,
    record: dict[str, Any],
    startup_lines: list[str],
    request_lines: list[str],
    sanitizer: Sanitizer,
) -> Path:
    runs_dir = out_dir / "runs"
    logs_dir = out_dir / "logs"
    runs_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    log_path = logs_dir / f"{run_id}.log"
    json_path = runs_dir / f"{run_id}.json"

    log_body = (
        "=== STARTUP ===\n"
        + "\n".join(startup_lines)
        + "\n\n=== REQUEST ===\n"
        + "\n".join(request_lines)
        + "\n"
    )
    log_body = sanitizer.sanitize_str(log_body)
    sanitizer.assert_clean(log_body)
    log_path.write_text(log_body, encoding="utf-8")

    clean_rec = sanitizer.sanitize_obj(record)
    clean_rec["sanitized_log_relpath"] = f"logs/{run_id}.log"
    json_text = json.dumps(clean_rec, indent=2, ensure_ascii=False) + "\n"
    sanitizer.assert_clean(json_text)
    json_path.write_text(json_text, encoding="utf-8")
    return json_path


def make_run_record(
    run_id: str,
    suite: str,
    config_label: str,
    hw_meta: dict[str, Any],
    sample: BenchmarkSample,
    runner: StrataServeRunner,
    req_result: dict[str, Any],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    strata_env_only = {k: v for k, v in sorted(runner.strata_env.items()) if k.startswith("STRATA_")}
    rec: dict[str, Any] = {
        "schema_version": "mflashkv_audit_v1",
        "run_id": run_id,
        "suite": suite,
        "config_label": config_label,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "hardware": hw_meta,
        "engine": {
            "cli_args_sanitized": runner.cli_args,
            "strata_env_whitelist": strata_env_only,
            "info": runner.info,
            "kv_ssd_init": runner.kv_init_line,
        },
        "dataset": {
            "sample_key": sample.sample_key,
            "dataset_id": sample.dataset_id,
            "dataset_revision": sample.dataset_revision,
            "dataset_file": sample.dataset_file,
            "row_index": sample.row_index,
            "task_type": sample.task_type,
            "context_band": sample.context_band,
            "prompt_tokens": len(sample.prompt_token_ids),
            "max_new": sample.max_new,
            "prompt_text_sha256": sample.prompt_text_sha256,
            "token_ids_sha256": sample.token_ids_sha256,
            "random_prefix": sample.random_prefix,
            "gold_answer_len_chars": len(sample.gold_answer),
            "gold_answer_sha256": sha256_str(sample.gold_answer),
            "gold_answer_preview": sample.gold_answer[:240],
            "extra_meta": sample.extra_meta,
        },
        "result": {k: v for k, v in req_result.items() if k != "raw_request_lines"},
    }
    if extra:
        rec["extra"] = extra
    return rec


def run_lossless_256k(args: argparse.Namespace, tok: Tokenizer, hw: dict[str, Any], san: Sanitizer, out_dir: Path) -> None:
    print("\n================ SUITE: lossless_256k (RAM vs SSD RAM Cache=512MiB 4x overflow, greedy, CRC=1) ================", flush=True)
    samples = [
        load_mrcr_sample(tok, "2needle/2needle_0.parquet", row_index=3, context_band="256k", max_new=512),
        load_babilong_sample(tok, "256k", row_index=0, context_band="256k", max_new=32),
    ]
    tier_results: dict[str, dict[str, dict[str, Any]]] = {"ram": {}, "ssd": {}}
    for tier in ["ram", "ssd"]:
        strata_env = {
            "STRATA_RESIDENT_HEADROOM_GIB": "4",
            "STRATA_ADAPT_FETCH": "0",
            "STRATA_PREFILL_CPU_SHARE": "0",
        }
        if tier == "ssd":
            strata_env["STRATA_KV_SSD_VERIFY"] = "1"
        ssd_file = str(Path(args.ssd_dir) / "audit_lossless_256k.kv")
        cli = build_base_args(
            args, tier=tier, max_context=262144, kv_cache_mb="512", expert_cache="512",
            spec=3, use_mtp=False, prefill="auto", pcie_frac="0", yarn_1m=False, ssd_path=ssd_file, prompt_cache=0,
        )
        runner = StrataServeRunner(args.exe, cli, strata_env, san)
        try:
            for s in samples:
                run_id = f"lossless_256k_{s.sample_key}_{tier}_greedy"
                print(f"  Running {run_id} ({len(s.prompt_token_ids)} tok) ...", flush=True)
                res = runner.run_request(s, tok, temperature=0.0, top_p=1.0, top_k=20, seed=0)
                tier_results[tier][s.sample_key] = res
                rec = make_run_record(run_id, "lossless_256k", f"262k_{tier}_ramcache_512m_greedy_crc1", hw, s, runner, res)
                save_run_artifact(out_dir, run_id, rec, runner.startup_lines, res["raw_request_lines"], san)
        finally:
            runner.close()

    parity_summary: dict[str, Any] = {
        "schema_version": "mflashkv_parity_v1",
        "suite": "lossless_256k",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pairs": [],
    }
    for s in samples:
        r_ram = tier_results["ram"][s.sample_key]
        r_ssd = tier_results["ssd"][s.sample_key]
        t_ram, t_ssd = r_ram["output_token_ids"], r_ssd["output_token_ids"]
        n_match = sum(1 for a, b in zip(t_ram, t_ssd) if a == b)
        first_diff = next((i for i in range(min(len(t_ram), len(t_ssd))) if t_ram[i] != t_ssd[i]), None)
        if first_diff is None and len(t_ram) != len(t_ssd):
            first_diff = min(len(t_ram), len(t_ssd))
        parity_summary["pairs"].append({
            "sample_key": s.sample_key,
            "prompt_tokens": len(s.prompt_token_ids),
            "ram_tokens": len(t_ram),
            "ssd_tokens": len(t_ssd),
            "matched_tokens": n_match,
            "exact_token_parity": (t_ram == t_ssd),
            "first_mismatch_idx": first_diff,
            "ram_score": r_ram["grading"]["official_score"],
            "ssd_score": r_ssd["grading"]["official_score"],
            "ssd_crc_errors": r_ssd["crc_error_count"],
            "ssd_kv_stats": r_ssd["kv_ssd_stats"],
            "ssd_nvme_io_total": r_ssd["nvme_io_total"],
        })
    p_path = out_dir / "runs" / "lossless_256k_parity_summary.json"
    p_txt = json.dumps(san.sanitize_obj(parity_summary), indent=2, ensure_ascii=False) + "\n"
    san.assert_clean(p_txt)
    p_path.write_text(p_txt, encoding="utf-8")


def run_multiturn_chain(
    suite_name: str,
    config_label: str,
    base_sample: BenchmarkSample,
    turn1_text: str,
    runner: StrataServeRunner,
    tok: Tokenizer,
    hw: dict[str, Any],
    san: Sanitizer,
    out_dir: Path,
    seed: int = 40,
) -> None:
    """Runs 3 follow-up turns continuing directly from Turn 1's live conversation session."""
    followups = [
        ("turn2_summary", "Briefly summarize the piece you just reproduced in three concise bullet points.", "", 192),
        ("turn3_prefix_check", "What exact 10-character random prefix was required at the beginning of your previous response, and what was the piece's topic?", base_sample.random_prefix, 128),
        ("turn4_style_critique", "Write a short 3-sentence critique of the writing style and tone of that piece.", "", 192),
    ]
    history = list(base_sample.prompt_messages) + [{"role": "assistant", "content": turn1_text}]
    for tag, q_text, exp_sub, max_new in followups:
        history.append({"role": "user", "content": q_text})
        ids = encode_qwen4_chat(tok, history, thinking_off=True)
        ft_sample = BenchmarkSample(
            sample_key=f"{base_sample.sample_key}_{tag}",
            dataset_id=base_sample.dataset_id,
            dataset_revision=base_sample.dataset_revision,
            dataset_file=base_sample.dataset_file,
            row_index=base_sample.row_index,
            task_type="multiturn_followup",
            context_band=base_sample.context_band,
            prompt_messages=list(history),
            prompt_token_ids=ids,
            prompt_text_sha256=sha256_str(q_text),
            token_ids_sha256=sha256_ints(ids),
            gold_answer=exp_sub,
            random_prefix="",
            max_new=max_new,
            extra_meta={"turn": tag, "base_sample": base_sample.sample_key},
        )
        run_id = f"{suite_name}_{ft_sample.sample_key}_{config_label}_seed{seed}"
        print(f"  [multi-turn] Running {run_id} (total_ctx={len(ids)} tok) ...", flush=True)
        res = runner.run_request(ft_sample, tok, temperature=0.6, top_p=0.95, top_k=20, seed=seed, ckpt=1)
        rec = make_run_record(run_id, f"{suite_name}_multiturn", config_label, hw, ft_sample, runner, res)
        save_run_artifact(out_dir, run_id, rec, runner.startup_lines, res["raw_request_lines"], san)
        d = res["done"] or {}
        lat = res["latency"]
        print(
            f"    done: resume={res['resume_tokens']} gen={d.get('generated_tokens')} "
            f"ttft={lat['ttft_ms']}ms decode={d.get('decode_tok_s')} tok/s "
            f"itl_p50/p95/p99={lat['itl_ms'].get('p50')}/{lat['itl_ms'].get('p95')}/{lat['itl_ms'].get('p99')}ms "
            f"nvme_r={res['nvme_io_total']['total_read_gb']}GB",
            flush=True,
        )
        history.append({"role": "assistant", "content": res["output_text"]})


def run_practical_256k(args: argparse.Namespace, tok: Tokenizer, hw: dict[str, Any], san: Sanitizer, out_dir: Path, seeds: list[int]) -> None:
    print("\n================ SUITE: practical_256k (MRCR 242K, RAM Cache=auto, MTP ON, 5 seeds + 4-turn multi-turn) ================", flush=True)
    sample = load_mrcr_sample(tok, "2needle/2needle_0.parquet", row_index=3, context_band="256k", max_new=512)
    pin_pos = len(sample.prompt_token_ids) - 1
    strata_env = {"STRATA_RESIDENT_HEADROOM_GIB": "4"}
    ssd_file = str(Path(args.ssd_dir) / "audit_practical_256k_mtp_on.kv")
    cli = build_base_args(
        args, tier="ssd", max_context=262144, kv_cache_mb="auto", expert_cache="auto",
        spec=3, use_mtp=True, prefill="512", pcie_frac=None, yarn_1m=False, ssd_path=ssd_file, prompt_cache=2,
    )
    runner = StrataServeRunner(args.exe, cli, strata_env, san)
    try:
        turn1_text = ""
        for idx, seed in enumerate(seeds):
            run_id = f"practical_256k_{sample.sample_key}_mtp_on_seed{seed}"
            print(f"  Running {run_id} ({len(sample.prompt_token_ids)} tok, pin={pin_pos}) ...", flush=True)
            res = runner.run_request(
                sample, tok, temperature=0.6, top_p=0.95, top_k=20, seed=seed,
                ckpt=1, pin_tokens=(pin_pos if idx == 0 else 0),
            )
            if idx == 0:
                turn1_text = res["output_text"]
            rec = make_run_record(run_id, "practical_256k", "mtp_on_spec3", hw, sample, runner, res)
            save_run_artifact(out_dir, run_id, rec, runner.startup_lines, res["raw_request_lines"], san)
            d = res["done"] or {}
            lat = res["latency"]
            print(
                f"    done: resume={res['resume_tokens']} gen={d.get('generated_tokens')} "
                f"prefill={d.get('prefill_tok_s')} decode={d.get('decode_tok_s')} tok/s "
                f"itl_p50/p95/p99={lat['itl_ms'].get('p50')}/{lat['itl_ms'].get('p95')}/{lat['itl_ms'].get('p99')}ms "
                f"score={res['grading']['official_score']} passed={res['grading']['passed']}",
                flush=True,
            )
        # Continue with 3 follow-up turns (4-turn total conversation) right on top of the 242K context!
        if turn1_text:
            run_multiturn_chain("practical_256k", "mtp_on_spec3", sample, turn1_text, runner, tok, hw, san, out_dir, seed=seeds[0])
    finally:
        runner.close()


def run_spec0_baselines(args: argparse.Namespace, tok: Tokenizer, hw: dict[str, Any], san: Sanitizer, out_dir: Path, seeds: list[int]) -> None:
    print("\n================ SUITE: spec0_baselines (64K MTP ON vs OFF + 262K MTP OFF) ================", flush=True)
    s64 = load_mrcr_sample(tok, "2needle/2needle_0.parquet", row_index=301, context_band="64k", max_new=384)
    s256 = load_mrcr_sample(tok, "2needle/2needle_0.parquet", row_index=3, context_band="256k", max_new=512)

    plans = [
        ("spec0_64k", 65536, s64, "mtp_on_spec3", 3, True, "auto"),
        ("spec0_64k", 65536, s64, "nodraft_baseline", 2, False, "auto"),
        ("spec0_256k", 262144, s256, "nodraft_baseline", 2, False, "auto"),
    ]
    for suite_tag, ctx, sample, cfg_label, spec, use_mtp, prefill in plans:
        # Skip configs whose all seed JSONs already exist (clean resume)
        if all((out_dir / "runs" / f"{suite_tag}_{sample.sample_key}_{cfg_label}_seed{s}.json").exists() for s in seeds):
            print(f"\n[{suite_tag}] Skipping already-completed {cfg_label}", flush=True)
            continue
        pin_pos = len(sample.prompt_token_ids) - 1
        strata_env = {"STRATA_RESIDENT_HEADROOM_GIB": "4"}
        ssd_file = str(Path(args.ssd_dir) / f"audit_{suite_tag}_{cfg_label}.kv")
        cli = build_base_args(
            args, tier="ssd", max_context=ctx, kv_cache_mb="auto", expert_cache="auto",
            spec=spec, use_mtp=use_mtp, prefill=prefill, pcie_frac=None, yarn_1m=False, ssd_path=ssd_file, prompt_cache=2,
        )
        print(f"\n[{suite_tag}] Starting {cfg_label} (seeds={seeds}) ...", flush=True)
        runner = StrataServeRunner(args.exe, cli, strata_env, san)
        try:
            for idx, seed in enumerate(seeds):
                run_id = f"{suite_tag}_{sample.sample_key}_{cfg_label}_seed{seed}"
                res = runner.run_request(
                    sample, tok, temperature=0.6, top_p=0.95, top_k=20, seed=seed,
                    ckpt=1, pin_tokens=(pin_pos if idx == 0 else 0),
                )
                rec = make_run_record(run_id, suite_tag, cfg_label, hw, sample, runner, res)
                save_run_artifact(out_dir, run_id, rec, runner.startup_lines, res["raw_request_lines"], san)
                d = res["done"] or {}
                lat = res["latency"]
                print(
                    f"  {run_id}: resume={res['resume_tokens']} gen={d.get('generated_tokens')} "
                    f"prefill={d.get('prefill_tok_s')} decode={d.get('decode_tok_s')} tok/s "
                    f"itl_p50/p95/p99={lat['itl_ms'].get('p50')}/{lat['itl_ms'].get('p95')}/{lat['itl_ms'].get('p99')}ms "
                    f"score={res['grading']['official_score']}",
                    flush=True,
                )
        finally:
            runner.close()


def run_sweep_256k(args: argparse.Namespace, tok: Tokenizer, hw: dict[str, Any], san: Sanitizer, out_dir: Path) -> None:
    print("\n================ SUITE: sweep_256k (RAM Cache = 256 / 512 / 1024 / 2048 MiB on MRCR 242K) ================", flush=True)
    sample = load_mrcr_sample(tok, "2needle/2needle_0.parquet", row_index=3, context_band="256k", max_new=512)
    for ram_mb in [256, 512, 1024, 2048]:
        strata_env = {"STRATA_RESIDENT_HEADROOM_GIB": "4"}
        ssd_file = str(Path(args.ssd_dir) / f"audit_sweep_256k_{ram_mb}m.kv")
        cli = build_base_args(
            args, tier="ssd", max_context=262144, kv_cache_mb=str(ram_mb), expert_cache="auto",
            spec=3, use_mtp=True, prefill="auto", pcie_frac=None, yarn_1m=False, ssd_path=ssd_file, prompt_cache=0,
        )
        print(f"\n[sweep_256k] Starting RAM Cache = {ram_mb} MiB ...", flush=True)
        runner = StrataServeRunner(args.exe, cli, strata_env, san)
        try:
            run_id = f"sweep_256k_{sample.sample_key}_ramcache_{ram_mb}m_seed40"
            res = runner.run_request(sample, tok, temperature=0.6, top_p=0.95, top_k=20, seed=40, ckpt=0)
            rec = make_run_record(
                run_id, "sweep_256k", f"ramcache_{ram_mb}m", hw, sample, runner, res,
                extra={"ram_cache_mib": ram_mb, "full_kv_262k_gib": 2.03},
            )
            save_run_artifact(out_dir, run_id, rec, runner.startup_lines, res["raw_request_lines"], san)
            d = res["done"] or {}
            lat = res["latency"]
            dc = res["kv_ssd_stats"].get("decode", {})
            print(
                f"  RAM Cache={ram_mb} MiB: prefill={d.get('prefill_tok_s')} decode={d.get('decode_tok_s')} tok/s "
                f"ram_hit={dc.get('ram_cache_hit_pct')}% nvme_r/w={res['nvme_io_total']['total_read_gb']}/{res['nvme_io_total']['total_write_gb']}GB "
                f"itl_p50/p95/p99={lat['itl_ms'].get('p50')}/{lat['itl_ms'].get('p95')}/{lat['itl_ms'].get('p99')}ms "
                f"score={res['grading']['official_score']}",
                flush=True,
            )
        finally:
            runner.close()


def run_scale_1m(args: argparse.Namespace, tok: Tokenizer, hw: dict[str, Any], san: Sanitizer, out_dir: Path, seeds: list[int]) -> None:
    print("\n================ SUITE: scale_1m (~1M MRCR 995K tok: 1x prefill + --prompt-cache 5 seeds + multi-turn) ================", flush=True)
    sample = load_mrcr_sample(tok, "2needle/2needle_1.parquet", row_index=108, context_band="1m", max_new=680)
    pin_pos = len(sample.prompt_token_ids) - 1
    strata_env = {"STRATA_RESIDENT_HEADROOM_GIB": "4"}
    ssd_file = str(Path(args.ssd_dir) / "audit_scale_1m_mrcr.kv")
    cli = build_base_args(
        args, tier="ssd", max_context=1048576, kv_cache_mb="auto", expert_cache="auto",
        spec=3, use_mtp=True, prefill="512", pcie_frac=None, yarn_1m=True, ssd_path=ssd_file, prompt_cache=2,
    )
    runner = StrataServeRunner(args.exe, cli, strata_env, san, ready_timeout_s=360)
    try:
        turn1_text = ""
        for idx, seed in enumerate(seeds):
            run_id = f"scale_1m_{sample.sample_key}_mtp_on_seed{seed}"
            print(f"  Running {run_id} ({len(sample.prompt_token_ids)} tok, pin={pin_pos if idx == 0 else 0}) ...", flush=True)
            res = runner.run_request(
                sample, tok, temperature=0.6, top_p=0.95, top_k=20, seed=seed,
                ckpt=1, pin_tokens=(pin_pos if idx == 0 else 0), request_timeout_s=14400,
            )
            if idx == 0:
                turn1_text = res["output_text"]
            rec = make_run_record(run_id, "scale_1m", "1m_ssd_auto_mtp_on", hw, sample, runner, res)
            save_run_artifact(out_dir, run_id, rec, runner.startup_lines, res["raw_request_lines"], san)
            d = res["done"] or {}
            lat = res["latency"]
            print(
                f"    done: resume={res['resume_tokens']} gen={d.get('generated_tokens')} "
                f"prefill={d.get('prefill_tok_s')} decode={d.get('decode_tok_s')} tok/s "
                f"itl_p50/p95/p99={lat['itl_ms'].get('p50')}/{lat['itl_ms'].get('p95')}/{lat['itl_ms'].get('p99')}ms "
                f"nvme_r/w={res['nvme_io_total']['total_read_gb']}/{res['nvme_io_total']['total_write_gb']}GB "
                f"score={res['grading']['official_score']} passed={res['grading']['passed']} wall={res['wall_s']}s",
                flush=True,
            )
        if turn1_text:
            run_multiturn_chain("scale_1m", "1m_ssd_auto_mtp_on", sample, turn1_text, runner, tok, hw, san, out_dir, seed=seeds[0])
    finally:
        runner.close()


def main() -> None:
    repo_root = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description="Auditable public-dataset benchmark runner for ONEMU")
    ap.add_argument(
        "--suite",
        choices=["lossless_256k", "practical_256k", "spec0_baselines", "sweep_256k", "scale_1m", "overnight_remaining", "all"],
        required=True,
    )
    ap.add_argument("--out-dir", default=str(repo_root / "bench" / "mflashkv_audit"))
    ap.add_argument("--exe", default=os.environ.get("STRATA_EXE", ""))
    ap.add_argument("--pack", default=os.environ.get("STRATA_PACK", ""))
    ap.add_argument("--native", default=os.environ.get("STRATA_NATIVE", ""))
    ap.add_argument("--ple", default=os.environ.get("STRATA_PLE", ""))
    ap.add_argument("--profile", default=os.environ.get("STRATA_PROFILE", ""))
    ap.add_argument("--mtp", default=os.environ.get("STRATA_MTP", ""))
    ap.add_argument("--tokenizer", default=os.environ.get("STRATA_TOKENIZER", ""))
    ap.add_argument("--ssd-dir", default=os.environ.get("STRATA_SSD_DIR", ""))
    ap.add_argument("--kv", default="k8v4")
    ap.add_argument("--kv-resident", type=int, default=4096)
    ap.add_argument("--vram-reserve-mib", type=int, default=1536)
    ap.add_argument("--seeds", default="40,41,42,43,44")
    args = ap.parse_args()

    for req in ["exe", "pack", "native", "ple", "profile", "tokenizer"]:
        if not getattr(args, req):
            raise SystemExit(f"Missing required argument --{req}")
    if not args.ssd_dir:
        args.ssd_dir = str(Path(os.environ.get("TEMP", "/tmp")) / "mflashkv_audit_ssd")
    Path(args.ssd_dir).mkdir(parents=True, exist_ok=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    known_paths = {
        "<STRATA_EXE>": args.exe,
        "<PACK_DIR>": args.pack,
        "<TRUNK_GGUF>": args.native,
        "<PLE_GGUF>": args.ple,
        "<EXPERT_PROFILE>": args.profile,
        "<MTP_DIR>": args.mtp,
        "<TOKENIZER_JSON>": args.tokenizer,
        "<KV_SSD_DIR>": args.ssd_dir,
        "<REPO_ROOT>": str(repo_root),
    }
    san = Sanitizer(known_paths)
    tok = Tokenizer.from_file(args.tokenizer)
    hw = collect_hardware_metadata(repo_root)
    seeds = [int(x) for x in args.seeds.split(",") if x.strip()]

    if args.suite in ("lossless_256k", "all"):
        run_lossless_256k(args, tok, hw, san, out_dir)
    if args.suite in ("practical_256k", "overnight_remaining", "all"):
        run_practical_256k(args, tok, hw, san, out_dir, seeds)
    if args.suite in ("spec0_baselines", "overnight_remaining", "all"):
        run_spec0_baselines(args, tok, hw, san, out_dir, seeds)
    if args.suite in ("sweep_256k", "overnight_remaining", "all"):
        run_sweep_256k(args, tok, hw, san, out_dir)
    if args.suite in ("scale_1m", "overnight_remaining", "all"):
        run_scale_1m(args, tok, hw, san, out_dir, seeds)

    ensure_no_strata_running()
    print("\n[bench_public_audit] All requested suites finished cleanly!", flush=True)


if __name__ == "__main__":
    main()
