# Qwen4-35B-A3B (`GSQ-RCO-IQ3_XXS` / `IQ3_S`) on Strata Metal — 256K–1M `FWHT K4V4` + MFlashKV + DFlash 2 + Looped v4 Phase-Adaptive

One-command reproducible preset for running **Qwen4-35B-A3B `GSQ-RCO-IQ3_XXS`** (or `IQ3_S`) on **Apple Silicon (24 GB+ Unified Memory, macOS 26+ Metal 4)** up to its full **native `1,048,576` (`1M`) context** (zero YaRN needed), with **stock model behavior by default** and an optional **non-destructive runtime control vector (`--uncensored`, 316 KB, weights untouched)**, in three modes:

- **`t1` (Lossless 40-layer):** `10.4 GB` wired expert arena at 256K (`9.5 GB` at **512K**, `9.0 GB` at **1M**), `99.0%` hit rate, **`93.0 tok/s`** on `<think>` math+code (`10/10` pass), **`44.6 tok/s`** decode at 40K inside a 1M context window.
- **`t2` (Looped v4 `T=2` Phase-Adaptive):** `56` logical layers inside `<think>`, switches to `T=1 + DFlash 2` after `</think>`.
- **`t3` (Looped v4 `T=3` Phase-Adaptive + `Tail-2K` prefill, recommended daily driver):** `72` logical layers inside `<think>`, switches to `T=1 + DFlash 2` after `</think>` (`7.5 GB` wired arena at **512K** with `0` swap) — **`-43%` wall time**, **`+72%` decode speed (`48.4 -> 83.4 tok/s`)**, and **`2.77×` faster deep prefill (`167.5 -> 464.1 tok/s` at 65K)**.

All three modes share:
- **Optional Runtime Control Vector (`--uncensored`, `qwen4-35b-a3b-cvec-nht.gguf`, 316 KB):** Gram-Schmidt orthogonalized NHT refusal-removal control vector applied on Metal (`cvec.metal`, `--cvec-mode project --control-vector-layer-range 1 39`). Disabled by default (stock model behavior); base `GSQ-RCO` weights always remain 100% untouched.
- **Metal `FWHT-256 + per-32 K4V4` KV cache** (`STRATA_METAL_KV_K4=1`) + **FP16 QSA indexer** (`STRATA_METAL_IDX_FP16=1`, halves indexer RAM to `0.67 GB` at 1M `T=1`, `mean_KL = 0.000006`, `100%` top-1, `3/3` NIAH).
- **Cross-Loop QSA Sharing (`STRATA_METAL_LOOP_SHARE_QSA=1`, `STRATA_METAL_LOOP_SHARE_QIDS=1`, on by default for `t2`/`t3`):** on `Looped v4 v2.2`, loop passes `1..2` share pass-0's QSA K/V and resolved indexer block IDs (cosine similarity `0.992–0.9998` for K/V and `0.9981–1.0000` for pooled indexer), cutting `T=3` QSA layers from **`18 → 10`** while keeping all 54 GDN states, fresh `Q`, mixers, and 72 MoE layers intact (**`119/119` exact match, `prefix_mean_KL = 0.000303 < 0.0005`** on strict `draft=none`, full-`T=3` gate). At the same `~630 MiB` MFlashKV hot budget, hot RAM expands from **`64K → 112K` tokens (`+75%`)**, cutting `131K` MFlashKV SSD reads by **`-96.8%` (`31.3×` less)**, speeding up MFlashKV resolve **`6.88×`**, shrinking SSD `spill/` **`-39.6%` (`2.5×` faster)**, and lifting cold `131K` prefill **`+10.2%` (`401 → 443 tok/s`)**.
- **MFlashKV 100%-lossless tiered NVMe SSD QSA KV cache** (`STRATA_METAL_KV_SSD=1`, auto-on above `262144`): keeps a fixed hot RAM pool (`360 MiB` = `64K` cells on `T=1`, `630 MiB` = `112K` cells on shared-QSA `T=3`) backed by an unlinked, 4 KiB-aligned OS-cached sparse NVMe file with 6 parallel I/O threads and gap-coalesced reads (`mean_KL = 0.000000`, `46/46` bit-exact parity under 372K forced evictions, `99.97%` hit rate at 65K, full multi-checkpoint SSD spill & cancelled-prefill preservation).
- **Tail-Looped `T=1` Prefill (`STRATA_METAL_LOOP_PREFILL_TAIL=2048`):** runs background prompt prefill at `T=1` (cloning pass-0 KV/GDN/QSA state to pass `1..T-1`), keeps the final `2048` prompt tokens and all `<think>` decode at full `T=3` (`mean_KL = 0.00129`, `97.9%` top-1, `3/3` NIAH, **`2.77×` faster deep prefill**).
- **DFlash 2 speculative decoding** (`--spec 8`) with a **zero-CJK EN+Code+RU 85k draft vocab** (`build_draft_vocab.py`, `-44 MiB`, `2.97 ms`, 100% lossless).
- **REAP-calibrated lossless routing profile** (`expert-profile-en-code-ru.bin`, calibrated on 25,328 EN/Code/Math/RU tokens) + opt-in CJK-tail router masks (`mask_reap_10.strm`, `mask_reap_165.strm`).
- **Isolated persistent SSD conversation spill cache** (`12 GiB` @ 512K, `16 GiB` @ 1M; Metal `session_identity` + per-request `loop_key` automatically isolate `T=1`/`T=2`/`T=3`, `LoopCD`, `K4V4`, and `IDX_FP16` snapshots, with clean Phase-Adaptive checkpoint pruning on park/restore).
- **Per-request Dynamic Depth & `LoopCD-Hidden` on Metal (`v2.2` zero-LoRA pure-recurrence adapter):** when loaded at `--loop-passes 3`, any OpenAI/Anthropic request can override `loop_passes` (`1` = bit-exact stock bypass, `2`, or `3`) and optional `loop_cd_omega` / `loop_cd_thinking` (`<think>`-only contrastive decoding) without restarting the server.
- **Opt-in FP16 GDN Checkpoint Packing (`STRATA_METAL_GDN_CKPT_F16=1`, default `0`):** compresses the recurrent GDN state `S` inside parked snapshots and SSD spill files to IEEE FP16 while keeping conv1d history in exact FP32 (`113.1 → 59.1 MiB` per `T=3` checkpoint, `-47.8%` GDN RAM/SSD, `2×` faster SSD spill/restore, auto-fallback to FP32 if `|S| > 65504`, full bidirectional FP32 ↔ FP16 spill compatibility; opt-in because `mean_KL = 0.003–0.012` vs `0.0005` strict lossless gate, though `3/3` NIAH and `80/80` greedy match).
- **Elastic CPU Vision sidecar** (`strata-vision`, 0 idle RAM when unused, safe M-RoPE at 512K–1M).

---

## Measured Performance (Apple M4 Pro 24 GB)

| Mode & Context | Quality / Parity Gate | Speed (`tok/s`) | Hot KV / `cx_alloc` | Arena (`mlock 100%`) |
|:---|:---|:---|:---|---:|
| **`t1` 256K** (full RAM) | `10/10`, `KL=0.000`, NIAH `3/3` | `93.0` think / `75–104` code-edit | `1.51 GiB` KV | `10.4 GB` |
| **`t1` 1M (`1,048,576`)** + MFlashKV `32K` | **40K 3-Needle NIAH `3/3`**, `99.88%` hit | **`455.8` prefill / `44.6` decode** @ 40K | `180 MiB` hot / `3.90 GiB` | **`9.5 GB`** |
| **`t3` 256K** Phase-Adaptive (`ADAPTIVE=1`) | `9/10` (= full `T=3`), multi-turn PASS | `83.4` think / `66–84` code-json | `2.72 GiB` KV (or `324 MiB` w/ SSD) | `7.5 GB` (`9.5 GB` w/ SSD) |
| **`t3` 512K (`524,288`)** + MFlashKV `64K` + `Tail-2K` | **12.3K NIAH+Math `3/3 + 2/2`, `KL=0.00129`, `97.9%` top-1** | **`464.1` prefill @ 65K (2.77×!) / `48.2–64.5` decode** | `648 MiB` hot / `4.3 GiB` | **`7.5 GB` (0 swap)** |
| **`t3` 1M (`1,048,576`)** + MFlashKV `32K` | `planned 14.6 / 18.8 GB` cap | **`61.5` decode** | `324 MiB` hot / `4.64 GiB` | **`8.0 GB`** |

---

## Quick Start on a Fresh Apple Silicon Mac (One Command)

`setup.sh` automatically downloads the turnkey bundle from HuggingFace (`alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF`, `strata-engine/Qwen4-35B-A3B-Strata`, and `sliderforthewin/Looped-Qwen4-35B-A3B`), builds `strata` + `strata-vision`, repacks experts to `STRX`, generates the zero-CJK draft vocab, and renders ready-to-run `t1`, `t2`, and `t3` configs at **512K native context** (stock behavior by default; add `--uncensored` to attach `cvec-nht.gguf`):

```bash
git clone -b feat/looped-v4-t3-metal https://github.com/qoder3/Strata.git strata-looped
cd strata-looped

# 1. One-command full setup (512K MFlashKV + DFlash 2 + Vision + Looped v4 v2.2; stock behavior)
./presets/qwen4-gsq-iq3xxs-metal/setup.sh

# 2. Start Looped v4 T=3 Phase-Adaptive (recommended) or T=1 lossless
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t3
# or:
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1

# 3. Inspect health, swap usage, and logs
./presets/qwen4-gsq-iq3xxs-metal/run.sh status
./presets/qwen4-gsq-iq3xxs-metal/run.sh logs --mode t3
```

### Common Variations

```bash
# Full 1M (1,048,576) native context with MFlashKV:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --max-context 1048576

# Opt-in runtime uncensoring (316 KB cvec-nht.gguf, weights untouched) + LoopCD 0.15 + FP16 GDN checkpoints:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --uncensored --loop-cd-omega 0.15 --gdn-ckpt-f16

# Phase 2 Looped v4 turbo profile (1C): builds ACE table + SHARE_GDN=1 (30 slots), RLD, ACE-LoopPassOnly, dyn-T2:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --uncensored --loop-cd-omega 0.15 --gdn-ckpt-f16 --loop-turbo

# Higher-bit GSQ-RCO-IQ3_S quant (recommended on 32+ GB Macs):
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --quant iq3_s

# Reuse already-downloaded local files without re-downloading:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh \
  --data-dir ./models/qwen4-gsq-iq3xxs \
  --existing-gguf    /path/to/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
  --existing-dflash2 /path/to/dflash2-q4_0-sel4.pack \
  --existing-mmproj  /path/to/mmproj-F16.gguf \
  --existing-cvec    /path/to/qwen4-35b-a3b-cvec-nht.gguf

# Preview every planned command without downloading or writing files:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --dry-run
```

---

## Auto-Downloaded Weight & Artifact Sources

| File | Approx Size | Source | Notes |
|:---|---:|:---|:---|
| `Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 14.5 GiB | [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) | Untouched `ISTA-DASLab` GSQ-RCO weights (`--quant iq3_s` for 15.5 GiB `IQ3_S`) |
| `Qwen4-35B-A3B-PLE-Q4.gguf` | 10.7 GiB | [strata-engine/Qwen4-35B-A3B-Strata](https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata) | Per-layer embedding / n-gram table |
| `loop_adapter_mlx.safetensors` | 47 MB | [sliderforthewin/Looped-Qwen4-35B-A3B](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B) | Open-Channel Looped v4 adapter (pinned SHA-256) |
| `dflash2-q4_0-sel4.pack` | 212 MB | [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) | DFlash 2 drafter (`+50–100%` decode speed, pinned SHA-256; `--no-dflash2` to skip) |
| `mmproj-F16.gguf` | 858 MB | [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) | Elastic CPU Vision projector (`--no-vision` to skip) |
| `qwen4-35b-a3b-cvec-nht.gguf` | 316 KB | [alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF](https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF) | Runtime uncensoring control vector (`--cvec-mode project`, pinned SHA-256; `--no-cvec` to disable) |

> **Copy tip:** If copying an existing model directory from another Mac, resolve symlinks (e.g. `cp -L` or `rsync -L`) for `Qwen4-35B-A3B-PLE-Q4.gguf`.

### Opt-in REAP Router Masks

To enable the calibrated CJK-tail router mask (`mask_reap_10.strm` or `mask_reap_165.strm`), pass `--reap-mask 10` or `--reap-mask 165` to `setup.sh` or `render_config.py`:

```bash
.venv/bin/python presets/qwen4-gsq-iq3xxs-metal/render_config.py \
  --repo-root . --data-dir ./models/qwen4-gsq-iq3xxs \
  --mode t3 --max-context 524288 --reap-mask 165 \
  --out ./models/qwen4-gsq-iq3xxs/configs/config-t3.json
```

### Bundled Artifacts

| File | Purpose |
|:---|:---|
| `expert-profile-en-code-ru.bin` | 100%-lossless REAP-calibrated expert routing profile (`40 KB`) |
| `mask_reap_10.strm` | Opt-in 10% CJK-tail mask (`0.16%` REAP energy, `10 KB`) |
| `mask_reap_165.strm` | Opt-in 16.5% CJK-tail mask (`0.52%` REAP energy, `10 KB`) |
| `build_draft_vocab.py` | Deterministic zero-CJK EN+Code+RU DFlash 2 draft vocab builder |
| `render_config.py` | Portable RAM-aware config generator (`t1`, `t2`, `t3`, 256K–1M) |
| `setup.sh` / `run.sh` | One-command turnkey setup and server lifecycle scripts |

## Experimental sparse cross-pass attention on Metal

The optional `--molt-r` flag of `render_config.py` enables an inference experiment
inspired by [MoLT-R](https://github.com/hustvl/MoLT). Use the v4 adapter with
core layers 12–27, no layer LoRAs, and two or three passes. The default is off.
This is a sparse variant for existing Strata weights. It does not implement MoLT-KV or U-MoLT.

At layers 15, 19, 23 and 27 each later pass can attend to keys and values from
the other three layers of the previous pass at the same token position.
Each extra score gets a log(1/8) bias. The usual softmax normalization and gate
are retained. The two scratch banks hold only the current window or prompt chunk.
With 1,024 prompt rows and a KV width of 512 they occupy 32 MiB in total.
Only the extra core passes use split-K attention in the flash prompt preset.
The original GDN state, shared temporal KV cache, DFlash2 and cvec remain in use.
A T1 request bypasses all cross-pass reads. No extra weights or training are required to run the experiment.

From the repository root, with the weights prepared by setup.sh and an updated Metal build:

```bash
DATA="$PWD/models/qwen4-gsq-iq3xxs"
.venv/bin/python presets/qwen4-gsq-iq3xxs-metal/render_config.py \
  --repo-root "$PWD" --data-dir "$DATA" --mode t3 --molt-r \
  --loop-cd-omega 0.15 --uncensored --gdn-ckpt-f16 --stream-progress-events \
  --out "$DATA/configs/config-t3-molt.json"
```

Override `--binary` and `--loop-adapter` if the files live elsewhere. Start the
resulting config on an idle machine using `run.sh` with `--config`. Confirm
`experimental sparse MoLT-R active` in the engine log. The generated profile
uses a separate spill directory and log. Keep a separate spill directory for
each build or mode when preserving old checkpoints, since the engine removes
incompatible sessions in its own directory during startup.

To compare a dedicated T3 server with and without the experiment, run once per
profile, changing the label and using an empty output file for a fresh study:

```bash
.venv/bin/python scripts/bench_loop_molt.py --port 10101 --label baseline --long --out results.jsonl
```

The benchmark alternates T2 and T3 on six short tasks. The optional lookup uses
the same longer prompt twice. Compare time to completion and correctness together.
Each run appends JSON lines. No generated code is run. Run `scripts/verify_metal.sh`
to check kernel parity with a CPU reference and exercise the server tests.

### Clients waiting for a long prefill

Set `"stream_progress_events": true` in the server config, or use
`--stream-progress-events` when rendering it. With streaming enabled, chat
completions emit prompt progress at most once every 15 seconds when progress
is available. Explicit `return_progress: false` retains the timing of the first
data chunk. Explicit `true` requests every progress update. Messages emit
native ping events and Responses already sends response.in_progress.
A fixed total deadline still needs enough time on the client or proxy.
For a 524,288-token window, allow room for the response and compact history
before sending the request. The server never silently discards user messages.

### Experimental MFlashKV and QSA prefill

Two independent settings in the server config's `env` section are available
with a rebuilt Metal engine. Both default to the existing paths.

* `STRATA_METAL_KV_POLICY=clock` (default) or `reuse` with `STRATA_METAL_KV_SSD=1`.
  Reuse gives blocks referenced in separate slices up to three CLOCK chances
  in the existing reference byte. It keeps the same hot pool, sink protection,
  backing format and logical history. The backing file is temporary. Session
  persistence still requires the normal conversation spill settings.
* `STRATA_METAL_QSA_PREFILL_TOPK2=1` uses the parallel decode selector during
  prompt processing. It keeps all scores, the selection budget and tie order.
  Set to `0` to use the original prompt selector.
* `STRATA_METAL_KV_SSD_STATS=1` prints cumulative counters in the engine log.
  Compare differences between requests. Misses count fetched blocks per batch.
  Read bytes include coalescing gaps and may be served by the OS page cache.

Use a separate profile, spill directory and engine log for experiments.
The host regression and GPU parity test need no model weights. The optional
long test runs FP16 QSA scoring on synthetic keys and queries, checks both
selectors, then replays the same IDs through one K4/V4 cache layer at 128K,
256K and 512K. It uses 112K hot cells, 1,024 prompt rows and 256 rows in
eight-row windows. It checks all selected K, V and scale bytes. Times in
the JSON lines are per 64-row GPU dispatch (median) or cumulative resolve
time for the indicated phase. These are component measurements.

```bash
cmake --build "$BUILD_DIR" --target mflash_kv_test qsa_kv_bench
"$BUILD_DIR/mflash_kv_test"
"$BUILD_DIR/qsa_kv_bench" --long
"$BUILD_DIR/qsa_kv_bench" --reverse
```

For end-to-end checks, start an isolated T3 server for each variant with
DFlash2, cvec, SSD stats and a fresh engine log. With a reduced hot pool
(`STRATA_METAL_KV_HOT_K=18`) the default 2,048 records exercise evictions.
Keep the pool identical between runs. The working preset uses 112K. Use
more rows for that pool, reserving space for the answer. Each JSONL output
path must be new. This command sends four scored queries after warm-up
and leaves the server configuration unchanged.

```bash
.venv/bin/python scripts/bench_loop_kv.py --port 10109 --label clock \
  --rows 2048 --engine-log "$ENGINE_LOG" --out clock.jsonl
```

## Optional Metal experiments

Keep the same weights, context, Loop settings and hot pool for each comparison.
Start one profile at a time. Give each one a separate conversation spill directory
and log. All features below are off by default. Put the environment switches in
the server config's `env` object and restart that instance.

* `STRATA_METAL_DF2_STATS=1` logs per-request counts by Loop depth, source and
  verification width. `STRATA_METAL_DF2_COST=1` adapts ordinary DFlash 2 windows
  up to width 8 after timing at least 32 rounds in that context range and depth.
  The engine skips resizing while the built-in draft table is calibrating.
  For a short A/B test, set `"draft_costs": false` at the config root on both
  servers and confirm that the adaptive run logs a nonzero `changed` count.
  Compare time per correct answer and acceptance at a fixed token budget.
* `STRATA_METAL_KV_PACKED=1` removes padding from the private MFlashKV file when
  OS caching is enabled (`4096 → 2304 B`, `-43.7%` backing file & `-24..28%`
  I/O bytes). Persistent snapshot layouts and quantization stay the same.
  `STRATA_METAL_KV_READ_GAP` accepts 0 to 8 or `auto` (default 4). Try 6 with packing.
  `STRATA_METAL_KV_PIPE=1` (opt-in, `0`/`1`/`auto`/`16..1024`, default `256` when `1`)
  enables full-capacity async `qsa_score_mm + qsa_topk2` overlap with CPU+NVMe
  `resolve_qids` during cold long-context prefill (100% bit-exact, zero extra misses).
  Run `qsa_kv_bench --packed` or `qsa_kv_bench --pipe` for a one-layer benchmark
  (`-30%..-38%` wall time at 256K–512K combined with `KV_PACKED=1` + `gap=6`).
  `STRATA_METAL_KV_ADVISE=1` separately enables a macOS read hint for selected
  upcoming blocks. Keep it off when comparing layouts.
* **Phase 2 Looped v4 turbo profile (`--loop-turbo` / Profile `1C`, opt-in):**
  passes `STRATA_METAL_LOOP_SHARE_GDN=1` (`54 → 30` GDN slots, `-72 MiB` RAM,
  FP16 checkpoint `59.1 → 32.8 MiB`, isolated in `spill-gdn30/`),
  `STRATA_METAL_LOOP_RLD_MODE=1` + `STRATA_METAL_LOOP_RLD=0.25` (cosine-gated
  LoopCD & midpoint damping), `STRATA_METAL_LOOP_ACE_TAU=0.075` (`min_pass=1`,
  `min_k=4`) using an offline 40 KB structural importance table built by
  `scripts/build_ace_table.py --gguf trunk40.gguf --out ace_importance_v1.bin`,
  and on `t3` `STRATA_METAL_LOOP_DYN_T2=-0.16` (`PROBE=8`, oscillation-triggered
  `T=3 → T=2` demotion). Measured on M4 Pro 24 GB (`7.5 GB` wired arena):
  `50.95 → 59.12 tok/s` (`+16.0%`) on `T=3` math, `-14%..-19%` ms/round on code
  and general prompts, clean Math `KL = 0.0059` (`98%` top-1), and `3/3` NIAH.
  `STRATA_METAL_LOOP_DIAG=1` enables zero-overhead Looped v4 X-Ray telemetry.
* Qwen4 accepts `"strata_prefix": {"auto": true}` per request. Set
  `"document_prefix": true` at the config root to opt in for a server.
  Use two user messages (document, question) or a single message containing
  the document followed by `\n\nQuestion: ` or `\n\nВопрос: ` and the question.
  The shared prefix must cover at least 8192 tokens and leave at most 2048 tokens.
  Chats with assistant messages, tools or images skip auto selection.
  `"strata_prefix": null` disables it for a request. Only matching tokens are reused.
  The extra split can affect prefill and generation. Compare answers and both
  first-token and first-visible-text times with `terminal/tools/research_run.py`
  using `--prefix off` and `--prefix auto` on fresh instances.
