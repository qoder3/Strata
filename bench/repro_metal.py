#!/usr/bin/env python3
"""Strata-Metal reproducible benchmark suite (zero external dependencies).

Measures streaming TTFT, true decode tok/s (first-to-last token), cold prefill tok/s,
warm prefix-cache reuse TTFT, 3-Needle NIAH recall, and macOS memory/swap footprint
across short (0K) and long contexts (e.g. 32K, 128K) against any OpenAI-compatible server.

Examples:
    python3 bench/repro_metal.py --url http://127.0.0.1:10101 --contexts 0,32768,131072 --compare-t1
    python3 bench/repro_metal.py --url http://127.0.0.1:10101 --contexts 0,32768 --json-out bench/results.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def sysctl(key: str, default: str = "") -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", key], text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return default


def host_info() -> dict[str, Any]:
    mem_bytes = int(sysctl("hw.memsize", "0") or 0)
    try:
        macos_ver = subprocess.check_output(["sw_vers", "-productVersion"], text=True).strip()
    except Exception:
        macos_ver = platform.platform()
    return {
        "chip": sysctl("machdep.cpu.brand_string", platform.machine()),
        "ram_gib": round(mem_bytes / (1024 ** 3), 1) if mem_bytes else 0.0,
        "macos": macos_ver,
        "arch": platform.machine(),
    }


def _parse_top_mem_gb(token: str) -> float:
    m = re.match(r"^([0-9.]+)([KMGTP]?)[+-]?$", token.strip(), re.I)
    if not m:
        return 0.0
    val = float(m.group(1))
    unit = m.group(2).upper()
    scale = {"B": 1 / (1024 ** 3), "": 1 / (1024 ** 3), "K": 1 / (1024 ** 2), "M": 1 / 1024, "G": 1.0, "T": 1024.0}
    return val * scale.get(unit, 0.0)


def memory_snapshot() -> dict[str, Any]:
    swap_raw = sysctl("vm.swapusage", "")
    swap_used_mb = 0.0
    m = re.search(r"used\s*=\s*([0-9.]+)M", swap_raw)
    if m:
        swap_used_mb = float(m.group(1))
    # Find largest resident strata / llama process RSS and its macOS phys_footprint (Activity Monitor MEM)
    proc_rss_gb = 0.0
    top_pid = 0
    try:
        out = subprocess.check_output(["ps", "-axo", "pid=,rss=,comm="], text=True)
        for line in out.splitlines():
            parts = line.strip().split(None, 2)
            if len(parts) == 3 and any(k in parts[2].lower() for k in ("strata", "llama", "splash")):
                rss_gb = int(parts[1]) / (1024 ** 2)
                if rss_gb > proc_rss_gb:
                    proc_rss_gb = rss_gb
                    top_pid = int(parts[0])
    except Exception:
        pass
    proc_footprint_gb = 0.0
    if top_pid > 0 and sys.platform == "darwin":
        try:
            tout = subprocess.check_output(["top", "-l", "1", "-pid", str(top_pid), "-stats", "pid,mem"], text=True, stderr=subprocess.DEVNULL)
            for line in tout.splitlines():
                parts = line.strip().split()
                if len(parts) >= 2 and parts[0] == str(top_pid):
                    proc_footprint_gb = _parse_top_mem_gb(parts[1])
                    break
        except Exception:
            pass
    return {
        "proc_footprint_gb": round(proc_footprint_gb, 2),
        "proc_rss_gb": round(proc_rss_gb, 2),
        "swap_used_mb": round(swap_used_mb, 1),
    }


def http_json(url: str, timeout: float = 10.0) -> dict[str, Any]:
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def stream_chat(
    base_url: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 256,
    think: bool = True,
    extra: dict[str, Any] | None = None,
    timeout: float = 1800.0,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "seed": 42,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": think},
    }
    if extra:
        body.update(extra)

    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t_start = time.perf_counter()
    t_first: float | None = None
    t_end = t_start
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    usage: dict[str, Any] = {}
    stream_chunks = 0

    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                t_end = time.perf_counter()
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            choices = chunk.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                c = delta.get("content")
                rc = delta.get("reasoning_content")
                if c or rc:
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    t_end = now
                    stream_chunks += 1
                    if c:
                        content_parts.append(c)
                    if rc:
                        reasoning_parts.append(rc)

    if t_end == t_start:
        t_end = time.perf_counter()
    ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
    decode_s = max(t_end - t_first, 1e-6) if t_first is not None else 1e-6
    wall_s = max(t_end - t_start, 1e-6)

    prompt_tokens = int(usage.get("prompt_tokens", 0))
    cached_tokens = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", stream_chunks))
    reasoning_tokens = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0))

    # True steady-state decode tok/s: tokens generated after first token divided by (t_end - t_first)
    decode_tok_s = (max(completion_tokens - 1, 1) / decode_s) if completion_tokens > 1 else (completion_tokens / wall_s)
    new_prompt_tokens = max(prompt_tokens - cached_tokens, 0)
    prefill_tok_s = (new_prompt_tokens / ttft_s) if (new_prompt_tokens > 0 and ttft_s > 0) else 0.0

    return {
        "prompt_tokens": prompt_tokens,
        "cached_tokens": cached_tokens,
        "new_prompt_tokens": new_prompt_tokens,
        "completion_tokens": completion_tokens,
        "reasoning_tokens": reasoning_tokens,
        "ttft_s": round(ttft_s, 3),
        "decode_s": round(decode_s, 3),
        "wall_s": round(wall_s, 3),
        "prefill_tok_s": round(prefill_tok_s, 1),
        "decode_tok_s": round(decode_tok_s, 1),
        "content": "".join(content_parts),
        "reasoning": "".join(reasoning_parts),
    }


SHORT_SUITE = [
    {
        "name": "think_code_lru",
        "think": True,
        "max_tokens": 1280,
        "prompt": (
            "Write a clean, minimal Python `LRUCache` class using `collections.OrderedDict` "
            "with `get(key) -> int` (-1 if missing) and `put(key, value) -> None` in O(1). "
            "Be concise: code only, no prose."
        ),
        "check": lambda c: "OrderedDict" in c and "move_to_end" in c and "popitem" in c,
    },
    {
        "name": "think_math_mod",
        "think": True,
        "max_tokens": 1280,
        "prompt": "Compute (17^25) mod 100. Be concise and reply with ONLY `FINAL: <integer>`.",
        "check": lambda c: "57" in c.split("FINAL:")[-1] if "FINAL:" in c else "57" in c[-32:],
    },
    {
        "name": "direct_code_edit",
        "think": False,
        "max_tokens": 384,
        "prompt": (
            "Write a concise Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` "
            "that sorts and merges overlapping closed intervals, plus 4 unit assertions. Output Python code only."
        ),
        "check": lambda c: "def merge_intervals" in c and "assert" in c,
    },
]


def build_synthetic_corpus(target_tokens: int, seed_tag: str) -> tuple[str, dict[str, str]]:
    """Build a realistic, non-repeating technical codebase + telemetry log corpus of ~target_tokens.

    Each block has a unique module ID, deterministic hash-derived numbers, and structured code/log prose
    (~219 Qwen4 tokens/block) so suffix drafting cannot trivially predict arbitrary filler.
    """
    approx_toks_per_block = 219
    n_blocks = max(12, int(target_tokens / approx_toks_per_block))

    # Deterministic unique needles per context size so consecutive runs never alias cached prompts
    h = hashlib.sha256(f"strata-metal-niah-{seed_tag}-{target_tokens}".encode()).hexdigest()
    needles = {
        "ALPHA": f"QUARTZ-{int(h[0:4], 16) % 9000 + 1000}",
        "BETA": f"BASALT-{int(h[4:8], 16) % 9000 + 1000}",
        "GAMMA": f"TITAN-{int(h[8:12], 16) % 9000 + 1000}",
    }
    p1 = max(2, int(n_blocks * 0.12))
    p2 = max(p1 + 2, int(n_blocks * 0.50))
    p3 = max(p2 + 2, int(n_blocks * 0.86))

    subsystems = ("scheduler", "nvme_ring", "kv_pager", "router_lfu", "gdn_scan", "qsa_index", "net_codec", "wal_compact")
    blocks: list[str] = []
    for i in range(n_blocks):
        sub = subsystems[i % len(subsystems)]
        bh = hashlib.md5(f"{seed_tag}:{i}".encode()).hexdigest()
        lat_p50 = (int(bh[0:3], 16) % 450) / 10.0 + 1.2
        lat_p99 = lat_p50 + (int(bh[3:6], 16) % 900) / 10.0
        pages = int(bh[6:10], 16) % 4096 + 64
        crc = bh[10:18]
        blocks.append(
            f"### Module {i:04d} :: {sub}_v{i % 7}\n"
            f"```python\n"
            f"def step_{sub}_{i:04d}(ring_id: int = {i}, pages: int = {pages}) -> dict:\n"
            f"    # Epoch {bh[18:24]}: verify checksum 0x{crc} across {pages} aligned 4KiB frames\n"
            f"    budget = (ring_id * 37 + pages) % 1024\n"
            f"    return {{'module': '{sub}_{i:04d}', 'p50_ms': {lat_p50:.1f}, 'p99_ms': {lat_p99:.1f}, 'budget': budget}}\n"
            f"```\n"
            f"Telemetry note {i:04d}: cluster shard-{i % 16:02d} committed {pages} pages with p50={lat_p50:.1f}ms, "
            f"p99={lat_p99:.1f}ms, crc=0x{crc}, and zero uncorrectable ECC faults during background compaction.\n"
        )
        if i == p1:
            blocks.append(
                f"\n[CRITICAL ARCHIVE RECORD ALPHA @ module {i:04d}] "
                f"Primary vault authorization token for Sector-1 is `{needles['ALPHA']}`.\n"
            )
        elif i == p2:
            blocks.append(
                f"\n[CRITICAL ARCHIVE RECORD BETA @ module {i:04d}] "
                f"Secondary calibration passphrase for Array-7 is `{needles['BETA']}`.\n"
            )
        elif i == p3:
            blocks.append(
                f"\n[CRITICAL ARCHIVE RECORD GAMMA @ module {i:04d}] "
                f"Emergency override key for Node-9 is `{needles['GAMMA']}`.\n"
            )

    return "\n".join(blocks), needles


def run_short_suite(base_url: str, model: str, label: str, extra: dict[str, Any] | None = None) -> dict[str, Any]:
    print(f"\n=== 0K DECODE SUITE: {label} ===", flush=True)
    rows = []
    for task in SHORT_SUITE:
        res = stream_chat(
            base_url, model,
            [{"role": "user", "content": task["prompt"]}],
            max_tokens=task["max_tokens"],
            think=task["think"],
            extra=extra,
        )
        ok = bool(task["check"](res["content"]))
        rows.append({"name": task["name"], "pass": ok, **res})
        print(
            f"  [{'PASS' if ok else 'FAIL'}] {task['name']:18s} "
            f"decode={res['decode_tok_s']:5.1f} tok/s  ttft={res['ttft_s']:5.2f}s  "
            f"comp={res['completion_tokens']:3d} (think={res['reasoning_tokens']:3d})",
            flush=True,
        )
    mean_dec = round(sum(r["decode_tok_s"] for r in rows) / len(rows), 1)
    think_rows = [r for r in rows if r["name"].startswith("think_")]
    direct_rows = [r for r in rows if r["name"].startswith("direct_")]
    think_dec = round(sum(r["decode_tok_s"] for r in think_rows) / len(think_rows), 1)
    direct_dec = round(sum(r["decode_tok_s"] for r in direct_rows) / len(direct_rows), 1)
    passed = sum(int(r["pass"]) for r in rows)
    mem = memory_snapshot()
    print(
        f"  SUMMARY {label}: {passed}/{len(rows)} pass | think={think_dec} tok/s | "
        f"direct={direct_dec} tok/s | mean={mean_dec} tok/s | "
        f"Footprint={mem['proc_footprint_gb']} GB (RSS={mem['proc_rss_gb']} GB) | swap={mem['swap_used_mb']} MB",
        flush=True,
    )
    return {
        "label": label,
        "pass": passed,
        "total": len(rows),
        "think_tok_s": think_dec,
        "direct_tok_s": direct_dec,
        "mean_tok_s": mean_dec,
        "mem": mem,
        "cases": [{k: v for k, v in r.items() if k not in ("content", "reasoning")} for r in rows],
    }


def run_long_context_niah(
    base_url: str,
    model: str,
    target_tokens: int,
    seed_tag: str,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    k_label = f"{target_tokens // 1024}K"
    print(f"\n=== LONG-CONTEXT 3-NEEDLE NIAH: ~{k_label} ({target_tokens:,} target tokens) ===", flush=True)
    corpus, needles = build_synthetic_corpus(target_tokens, seed_tag)

    # Turn 1: Cold prefill + 3-needle extraction + short summary (forces sustained decode at full context)
    m1 = [
        {"role": "system", "content": "You are a precise technical archive assistant. Answer directly and accurately."},
        {
            "role": "user",
            "content": (
                corpus
                + "\n\nExtract all three CRITICAL ARCHIVE RECORD tokens (ALPHA / Sector-1, BETA / Array-7, GAMMA / Node-9) "
                "as a bullet list, then write a concise 3-sentence technical summary of what the modules log."
            ),
        },
    ]
    r1 = stream_chat(base_url, model, m1, max_tokens=160, think=False, extra=extra)
    found = {k: (v in r1["content"]) for k, v in needles.items()}
    niah_score = sum(int(ok) for ok in found.values())
    mem1 = memory_snapshot()
    print(
        f"  [Turn 1 Cold] prompt={r1['prompt_tokens']:,} (cached={r1['cached_tokens']:,}) | "
        f"prefill={r1['prefill_tok_s']:5.1f} tok/s (ttft={r1['ttft_s']:5.1f}s) | "
        f"decode={r1['decode_tok_s']:5.1f} tok/s ({r1['completion_tokens']} tok) | "
        f"NIAH={niah_score}/3 {found} | Footprint={mem1['proc_footprint_gb']} GB (RSS={mem1['proc_rss_gb']} GB) swap={mem1['swap_used_mb']} MB",
        flush=True,
    )

    # Turn 2: Warm prefix-cache reuse on the exact same conversation
    m2 = m1 + [
        {"role": "assistant", "content": r1["content"]},
        {
            "role": "user",
            "content": (
                "Repeat ONLY the BETA (Array-7) and GAMMA (Node-9) tokens and explain in 2 sentences "
                "why 4KiB page alignment matters for NVMe telemetry."
            ),
        },
    ]
    r2 = stream_chat(base_url, model, m2, max_tokens=110, think=False, extra=extra)
    warm_ok = (needles["BETA"] in r2["content"]) and (needles["GAMMA"] in r2["content"])
    mem2 = memory_snapshot()
    print(
        f"  [Turn 2 Warm] prompt={r2['prompt_tokens']:,} (cached={r2['cached_tokens']:,}) | "
        f"warm_ttft={r2['ttft_s']:5.2f}s | decode={r2['decode_tok_s']:5.1f} tok/s ({r2['completion_tokens']} tok) | "
        f"recall={'PASS' if warm_ok else 'FAIL'} | Footprint={mem2['proc_footprint_gb']} GB (RSS={mem2['proc_rss_gb']} GB) swap={mem2['swap_used_mb']} MB",
        flush=True,
    )

    return {
        "target_tokens": target_tokens,
        "label": k_label,
        "prompt_tokens": r1["prompt_tokens"],
        "cold_prefill_tok_s": r1["prefill_tok_s"],
        "cold_ttft_s": r1["ttft_s"],
        "cold_decode_tok_s": r1["decode_tok_s"],
        "niah_passed": niah_score,
        "niah_total": 3,
        "warm_cached_tokens": r2["cached_tokens"],
        "warm_ttft_s": r2["ttft_s"],
        "warm_decode_tok_s": r2["decode_tok_s"],
        "warm_recall_ok": warm_ok,
        "mem": mem2,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Strata-Metal reproducible benchmark suite")
    ap.add_argument("--url", default="http://127.0.0.1:10101", help="OpenAI-compatible server base URL")
    ap.add_argument("--model", default="", help="Override model ID (default: auto from /health or /v1/models)")
    ap.add_argument("--contexts", default="0,32768,131072", help="Comma-separated context targets (0 = short 0K suite)")
    ap.add_argument("--compare-t1", action="store_true", help="Also benchmark per-request loop_passes=1 on 0K suite")
    ap.add_argument("--seed-tag", default=str(int(time.time())), help="Unique tag so cold long-context runs skip stale cache")
    ap.add_argument("--json-out", default="", help="Optional path to save full JSON benchmark results")
    args = ap.parse_args()

    hinfo = host_info()
    health: dict[str, Any] = {}
    try:
        health = http_json(f"{args.url.rstrip('/')}/health")
    except Exception:
        pass
    model = args.model or health.get("model") or ""
    if not model:
        models = http_json(f"{args.url.rstrip('/')}/v1/models")
        model = models["data"][0]["id"]

    print(
        f"Strata-Metal Benchmark | Host: {hinfo['chip']}, {hinfo['ram_gib']} GiB RAM, macOS {hinfo['macos']}\n"
        f"Server: {args.url} | Model: {model} | max_context={health.get('max_context', '?')}",
        flush=True,
    )

    contexts = [int(x.strip()) for x in args.contexts.split(",") if x.strip()]
    out: dict[str, Any] = {"host": hinfo, "model": model, "health": health, "short": [], "long": []}

    # Brief 1-request warmup so Metal pipelines / expert arena are hot before timing 0K TTFT
    stream_chat(args.url, model, [{"role": "user", "content": "Reply OK."}], max_tokens=8, think=False)

    if 0 in contexts:
        out["short"].append(run_short_suite(args.url, model, "Default (server config)"))
        if args.compare_t1:
            out["short"].append(run_short_suite(args.url, model, "Stock T=1 (loop_passes=1)", extra={"loop_passes": 1}))

    for ctx in contexts:
        if ctx > 0:
            out["long"].append(run_long_context_niah(args.url, model, ctx, args.seed_tag))

    print("\n=== MARKDOWN SUMMARY TABLE ===", flush=True)
    if out["short"]:
        print("| 0K Mode | Pass | Think Decode (`tok/s`) | Direct Decode (`tok/s`) | Mean (`tok/s`) | Footprint / RSS (`GB`) |")
        print("|:---|:---:|---:|---:|---:|---:|")
        for s in out["short"]:
            print(
                f"| {s['label']} | {s['pass']}/{s['total']} | {s['think_tok_s']:.1f} | "
                f"{s['direct_tok_s']:.1f} | {s['mean_tok_s']:.1f} | "
                f"{s['mem']['proc_footprint_gb']:.1f} / {s['mem']['proc_rss_gb']:.2f} |"
            )
    if out["long"]:
        print("\n| Context | Actual Tokens | Cold Prefill (`tok/s`) | Decode (`tok/s`) | Warm Reuse (`cached` / `TTFT`) | 3-Needle NIAH | Footprint / RSS (`GB`) |")
        print("|:---|---:|---:|---:|:---|:---:|---:|")
        for r in out["long"]:
            print(
                f"| {r['label']} | {r['prompt_tokens']:,} | {r['cold_prefill_tok_s']:.1f} ({r['cold_ttft_s']:.1f}s) | "
                f"{r['cold_decode_tok_s']:.1f} / {r['warm_decode_tok_s']:.1f} | "
                f"{r['warm_cached_tokens']:,} tok in {r['warm_ttft_s']:.2f}s | "
                f"{r['niah_passed']}/{r['niah_total']} ({'OK' if r['warm_recall_ok'] else 'WARN'}) | "
                f"{r['mem']['proc_footprint_gb']:.1f} / {r['mem']['proc_rss_gb']:.2f} |"
            )

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nSaved JSON report -> {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
