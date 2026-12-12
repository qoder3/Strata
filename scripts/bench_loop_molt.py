#!/usr/bin/env python3
"""Run deterministic, scored Looped checks on one dedicated local Strata server.
No generated code is executed and no reasoning traces are recorded.
"""
import argparse
import http.client
import json
import re
import time
from pathlib import Path


def cases():
    yield "ru", "Вера вышла раньше Оли, но позже Анны. Лена вышла после Оли. Кто вышел вторым? Верни только имя.", "Вера"
    yield "math", "Из суммы 2400 вычли 15%, затем прибавили 10% от остатка. Верни только итоговое целое число.", "2244"
    yield "python", "Что напечатает Python? Ответ только числом.\na = [1,2,3,4,5]\na[1:4] = a[3:0:-1]\nprint(sum(i*x for i,x in enumerate(a)))", "36"
    yield "count", "Сколько целых чисел от 1 до 100 включительно делятся на 3 или на 5, но не на оба? Только число.", "41"
    yield "code", "Return only the numeric result of this Python expression:\nsum((x ^ 3) for x in range(9) if x % 2 == 0)", "27"
    yield "data", "По данным A=23, B=12, C=7 вычисли (A-B)*C + B. Выведи только число.", "89"


def lookup():
    table = [f"R{i:03d}={10000 + (i*8191+1567)%85001}" for i in range(520)]
    table[131] = "R131=56943"
    return ("lookup", "Выписка реестра.\n" + "\n".join(table) +
            "\nКакое значение записано для R131? Верни только число.", "56943")


def get_json(port, path):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    try:
        conn.request("GET", path)
        reply = conn.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"{path} returned HTTP {reply.status}")
        return json.load(reply)
    finally:
        conn.close()


def trial(port, model, trial_case, depth, label):
    name, prompt, expected = trial_case
    payload = dict(model=model, messages=[dict(role="user", content=prompt)], stream=True,
                   stream_options=dict(include_usage=True), seed=42, temperature=0, max_tokens=192,
                   reasoning_budget_tokens=112, chat_template_kwargs=dict(enable_thinking=True),
                   loop_passes=depth, experimental_speed_projection=True)
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=2400)
    t0 = time.monotonic()
    first = answer_at = None
    result = ""
    usage, beats, finish = {}, 0, None
    try:
        client.request("POST", "/v1/chat/completions", json.dumps(payload), {"Content-Type": "application/json"})
        reply = client.getresponse()
        if reply.status != 200:
            raise RuntimeError(f"HTTP {reply.status}: {reply.read(512)!r}")
        for raw in reply:
            if not raw.startswith(b"data: "):
                continue
            if raw.strip() == b"data: [DONE]":
                break
            item = json.loads(raw[6:])
            if "error" in item:
                raise RuntimeError(item["error"])
            beats += int("prompt_progress" in item)
            usage = item.get("usage") or usage
            for choice in item.get("choices", []):
                finish = choice.get("finish_reason") or finish
                delta = choice.get("delta") or {}
                if first is None and (delta.get("reasoning_content") or delta.get("content")):
                    first = time.monotonic()-t0
                if delta.get("content"):
                    answer_at = answer_at or time.monotonic()-t0
                    result += delta["content"]
        seconds = time.monotonic()-t0
    finally:
        client.close()
    if not usage or not finish:
        raise RuntimeError("incomplete stream")
    record = get_json(port, "/metrics")["requests"][0]
    if not record.get("projection") or record["time"] < time.time()-seconds-3:
        raise RuntimeError("expected a dedicated cvec server and fresh metrics")
    clean = re.sub(r'[\s`*.$]', '', result).casefold()
    return dict(label=label, depth=depth, case=name, expected=expected, answer=result.strip()[:150],
                passed=clean == expected.casefold() and finish == "stop", finish=finish,
                seconds=round(seconds,3), first_s=round(first or 0,3), answer_s=round(answer_at or 0,3),
                tokens=usage["completion_tokens"], thought=usage.get("completion_tokens_details",{}).get("reasoning_tokens"),
                prompt=usage["prompt_tokens"], cached=usage["prompt_tokens_details"]["cached_tokens"], progress=beats,
                **{k:record.get(k) for k in ("projection","drafts_accepted","drafts_offered","decode_tok_s",
                                             "engine_generated","prompt_ms","decode_ms")})


def run(port, label, out, long_case, depths):
    health = get_json(port, "/health")
    model = health["model"]
    if get_json(port, "/metrics")["live"]["state"] != "idle":
        raise RuntimeError("busy server")
    def save(case, depth):
        row = trial(port, model, case, depth, label)
        with open(out, "a", encoding="utf8") as f:
            f.write(json.dumps(row,ensure_ascii=False)+"\n")
        print(label, depth, row["case"], row["passed"], row["seconds"], row["cached"],
              row["decode_tok_s"], row["thought"], flush=True)
    save(("warmup","Сколько будет 7 + 8? Верни только число.", "15"), 1)
    for i, case in enumerate(cases()):
        for depth in (depths if i%2 == 0 else depths[::-1]):
            save(case, depth)
    if long_case:
        for depth in depths:
            case = lookup()
            save(case, depth)
            save(("lookup_repeat", *case[1:]), depth)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--depths", nargs="+", type=int, default=[2,3])
    args = ap.parse_args()
    run(args.port, args.label, args.out, args.long, args.depths)
