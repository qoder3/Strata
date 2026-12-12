#!/usr/bin/env python3
"""Score KV retrieval on an idle, dedicated, local Strata T3 server.

Leave model lifecycle to the caller. With --engine-log, read only newly appended
MFlashKV summaries from a local file, with STRATA_METAL_KV_SSD_STATS=1.
"""
import argparse
import json
import re
import time
from pathlib import Path

from bench_loop_molt import get_json, trial


SUMMARY = re.compile(
    r"MFlashKV: hits=(\d+) misses=(\d+) .*?evicts=(\d+) flushes=(\d+), "
    r"SSD read=([0-9.]+) MiB write=([0-9.]+) MiB, resolve=([0-9.]+) ms")
NAMES = ("hits", "misses", "evicts", "flushes", "read_mib", "write_mib", "resolve_ms")


def registry(n):
    rows = [f"R{i:04d}={10000+(i*8191+1567)%85001}" for i in range(n)]
    for i, value in ((163, 64851), (n//2, 81274), (n-113, 52749)):
        rows[i] = f"R{i:04d}={value}"
    prefix = "Выписка реестра.\n" + "\n".join(rows)
    yield "warmup", "Сколько будет 7 + 8? Верни только число.", "15"
    for name, i in (("early", 163), ("repeat", 163), ("middle", n//2), ("late", n-113)):
        ask = prefix + f"\nКакое значение записано для R{i:04d}? Верни только число."
        yield name, ask, rows[i].split("=")[1]


def counters(path, offset):
    with path.open("rb") as f:
        f.seek(offset)
        buf = b""
        for _ in range(30):
            buf += f.read()
            found = SUMMARY.findall(buf.decode("utf-8", errors="replace"))
            if found:
                return {k: (float(v) if "." in v else int(v)) for k, v in zip(NAMES, found[-1])}
            time.sleep(0.1)
    raise RuntimeError("No new MFlashKV stats. Check --engine-log and STRATA_METAL_KV_SSD_STATS.")


def run(args):
    state = get_json(args.port, "/metrics")
    if state["live"]["state"] != "idle" or state["live"]["queued"]:
        raise RuntimeError("Expected an idle server")
    engine = state["engine"]
    if int(engine["loop_passes"]) != 3 or engine["drafting"] != "dflash2" or engine["cvec"] != "project:1-39":
        raise RuntimeError("Expected T3 with DFlash2 and cvec project:1-39")
    model = get_json(args.port, "/health")["model"]
    previous = None
    passed = True
    with args.out.open("x", encoding="utf-8") as f:
        for case in registry(args.rows):
            offset = args.engine_log.stat().st_size if args.engine_log else None
            result = trial(args.port, model, case, 3, args.label)
            if args.engine_log:
                total = counters(args.engine_log, offset)
                result["kv_total"] = total
                if previous is not None:
                    result["kv_delta"] = {k: round(v - previous[k], 3) for k, v in total.items()}
                previous = total
            print(json.dumps(result, ensure_ascii=False), file=f, flush=True)
            print(case[0], result["passed"], result["prompt"], result["cached"], result["seconds"], flush=True)
            passed &= result["passed"]
    return passed


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--rows", type=int, default=2048)
    parser.add_argument("--label", required=True)
    parser.add_argument("--engine-log", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if not 512 <= options.rows <= 43600:
        parser.error("--rows must be between 512 and 43600 for the 512K T3 preset")
    raise SystemExit(0 if run(options) else 1)
