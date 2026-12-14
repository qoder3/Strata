# Strata-Metal

**High-throughput Apple Silicon Metal 4 inference engine for Qwen4 Hybrid MoE models — up to `93–104 tok/s` (`T=1`), `80–88 tok/s` (`Looped v4 T=3`), and native `512K–1M` context in ~12–13.5 GB total macOS memory footprint (~7.1–7.8 GB `ps` RSS) on a 24 GB Mac.**

Built as a heavily specialized Apple Silicon (Metal 4) fork of **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (MIT License; upstream README preserved in [README.upstream.md](README.upstream.md), full credits in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).

> **Scope & Requirements**
> - **Hardware / OS:** Apple Silicon (`arm64`), **macOS 26+ (Metal 4 / `MetalPerformancePrimitives`)**, 16–128 GB Unified Memory (flagship benchmarks on **M4 Pro 16-core, 24 GB RAM**).
> - **Architecture focus:** Purpose-built for the **Qwen4 Hybrid MoE (`qwen4exp`)** family (`GDN + QSA + 4-stream Hyper-Connections + PLE + MoE`), sacrificing generality for maximum Apple Silicon throughput. Not a general-purpose `llama.cpp` replacement for Llama/Gemma/DeepSeek.
> - **Flagship target:** **`Qwen4-35B-A3B`** (`GSQ-RCO-IQ3_XXS / IQ3_S`, `UD-IQ4_XS`, `UD-Q2..Q6_K_XL`, `Q8_0`, `NVFP4`, `.strata`).
> - **Experimental targets:** **`Qwen3.8-Flash-Next (180B)`** (`-DSTRATA_GEOMETRY=flash_next`), **`HY4-Flash`** (`-DSTRATA_BUILD_HY4_FLASH_METAL=ON`), and custom `qwen4exp` geometries via `-DSTRATA_GEOMETRY_FILE`.

---

## Verified Benchmarks (Apple M4 Pro 16-core, 24 GB RAM)

Reproduced with [`bench/repro_metal.py`](bench/repro_metal.py) (zero external dependencies, SSE first-to-last token decode speed, `temperature=0`, full JSON in [`bench/results/m4-pro-24gb.json`](bench/results/m4-pro-24gb.json)):

```bash
python3 bench/repro_metal.py --url http://127.0.0.1:10101 --contexts 0,32768,131072 --compare-t1
```

### Short Context (`0K`, `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS`, DFlash 2 `--spec 8`)

| Mode | Pass | `think_code_lru` | `think_math_mod` | `direct_code_edit` | Mean (`tok/s`) | RSS (`GB`) |
|:---|:---:|---:|---:|---:|---:|---:|
| **`Looped v4 v2.2 T=3`** Phase-Adaptive + `LoopCD 0.15` (`7.5 GB` arena, `512K` MFlashKV) | **3/3** | `77.2` | **`88.0`** | `75.6` | **`80.3`** | `7.12` |
| **Stock `T=1`** (per-req `loop_passes=1`, same `7.5 GB` arena, zero restart) | **3/3** | `75.9` | `83.0` | `77.1` | **`78.7`** | `7.35` |
| **Dedicated `t1` (`10.4 GB` arena, `256K` full RAM)** | **10/10** | — | **`93.0`** think | **`75–104`** code-edit | — | `~13.5` |

### Long Context Scaling, 3-Needle NIAH & Prefix Cache Reuse (`512K MFlashKV`, `72L Looped T=3`)

| Context | Actual Tokens | Cold Prefill (`tok/s`) | Decode (`Turn 1 / Turn 2`) | Warm Prefix Reuse (`cached` / `TTFT`) | 3-Needle NIAH | Footprint / RSS (`GB`) |
|:---|---:|---:|---:|:---|:---:|---:|
| **`~48K`** | `48,417` | **`387.4`** (`125.0 s`) | **`43.9 / 44.4 tok/s`** | `48,412` tok in **`2.54 s`** | **3/3 + Turn 2 PASS** | `~13.3` / `7.44` |
| **`~131K`** *(Cross-Loop QSA `10L`, `HOT_K=112`)* | `131,148` | **`442.5`** (`296.1 s`, `+10.2%`) | **`61.7 / 43.9 tok/s`** | `131,144` tok in **`2.35 s`** (`spill 4.79 s`) | **3/3 + Turn 2 PASS** | `~12.8` / `7.6` |
| **`~194K`** *(baseline `18L`, `HOT_K=64`)* | `193,620` | **`314.6`** (`615.5 s`) | **`29.0 / 36.0 tok/s`** | `193,615` tok in **`4.35 s`** | **3/3 + Turn 2 PASS** | `~13.5` / `7.59` |
| **`~349K`** *(live agentic IDE, Cross-Loop QSA `10L`)* | `349,046` | **`163–191`** *(delta)* | **`35.0–38.1 tok/s`** *(peaks `42–52`)* | `347,300` tok in **`10.7 s`** | real coding session | `~13.1` / `8.1` |
| **`1M` (`1,048,576`)** *(`t1` MFlashKV)* | `40K` test in `1M` window | **`455.8`** | **`44.6 tok/s`** | `99.88%` hot KV hit | **3/3 PASS** | `9.5 GB` arena |

> **Transparent macOS memory accounting:** macOS Activity Monitor / `task_vm_info.phys_footprint` (`top -stats mem`) reports **`~12.0–13.5 GB`** total physical footprint for the `512K` `T=3` configuration (`7.5 GB` `mlock` expert arena + `~4.0–4.3 GiB` Metal/KV buffers + `DFlash 2` + `~0.63 GiB` hot `MFlashKV`), while `ps -o rss` reports **`~7.1–8.1 GB`** (uncompressed resident pages only). Both remain virtually flat from `0K` to `349K+` (`bench/repro_metal.py` now reports both `Footprint` and `RSS`).

---

## Quick Start (One Command on Apple Silicon, macOS 26+)

### 1. Recommended Preset: `Qwen4-35B-A3B GSQ-RCO-IQ3_XXS` (`512K–1M` + `Looped v4 v2.2` + `DFlash 2` + `Vision`)

Builds `strata` + `strata-vision`, downloads untouched `GSQ-RCO-IQ3_XXS` weights, `PLE-Q4`, `Looped v4 v2.2`, `DFlash 2`, and `mmproj-F16` from HuggingFace, repacks experts to single-read `STRX`, generates the zero-CJK `85k` draft vocab, and renders RAM-tuned `t1` / `t2` / `t3` configs (stock model behavior by default):

```bash
git clone https://github.com/qoder3/Strata.git strata-metal
cd strata-metal

# 1. One-command build, download & setup (512K MFlashKV, stock behavior by default)
./presets/qwen4-gsq-iq3xxs-metal/setup.sh

# 2. Start OpenAI/Anthropic-compatible API server on http://127.0.0.1:10101/v1
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t3
# or lossless 40-layer T=1 (~93-104 tok/s):
./presets/qwen4-gsq-iq3xxs-metal/run.sh start --mode t1

# 3. Inspect health, memory pressure, and logs
./presets/qwen4-gsq-iq3xxs-metal/run.sh status
./presets/qwen4-gsq-iq3xxs-metal/run.sh logs --mode t3
```

**Popular opt-in flags for `setup.sh`:**

```bash
# Full native 1M (1,048,576) context via MFlashKV:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --max-context 1048576

# Power-user tuning: LoopCD-Hidden 0.15 (<think>-only) + FP16 GDN checkpoints (-47.8% ckpt RAM/SSD, 2x faster spill):
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --loop-cd-omega 0.15 --gdn-ckpt-f16

# Phase 2 Looped v4 turbo profile (1C): builds ACE table + SHARE_GDN=1 (30 slots), RLD, ACE-LoopPassOnly, dyn-T2:
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --loop-cd-omega 0.15 --gdn-ckpt-f16 --loop-turbo

# Optional non-destructive runtime control vector (316 KB cvec-nht.gguf, weights untouched):
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --uncensored

# Higher-bit GSQ-RCO-IQ3_S quant (great on 32+ GB Macs):
./presets/qwen4-gsq-iq3xxs-metal/setup.sh --quant iq3_s
```

See **[presets/qwen4-gsq-iq3xxs-metal/README.md](presets/qwen4-gsq-iq3xxs-metal/README.md)** for the full flag reference (including `--existing-*` and `--dry-run`).

### 2. Alternative Preset: 4-Bit `UD-IQ4_XS` (`presets/qwen4-looped-metal`)

```bash
./presets/qwen4-looped-metal/setup.sh          # add --uncensored for opt-in cvec-nht
./presets/qwen4-looped-metal/run.sh start
```

See **[presets/qwen4-looped-metal/README.md](presets/qwen4-looped-metal/README.md)** for details.

### 3. Prebuilt macOS `arm64` Release Package

To package a self-contained `arm64 macOS 26+` binary release (`strata` + `strata-vision` + presets + benchmark + SHA-256):

```bash
./scripts/package_release.sh v0.1.0
```

Users unpacking a prebuilt tarball can skip compilation by passing `--skip-build --skip-vision-build` to `setup.sh` with `BUILD_DIR=./bin`.

---

## Key Metal 4 Engineering Highlights

1. **Native `512K–1M` Context on 24 GB Mac (`FWHT K4V4` + `FP16 Indexer` + `MFlashKV`)**
   - `FWHT-256 + per-32 K4V4` KV cache (`STRATA_METAL_KV_K4=1`) + `FP16` QSA pooled indexer (`STRATA_METAL_IDX_FP16=1`, `-50%` indexer RAM, `mean_KL = 0.000006`).
   - **Cross-Loop QSA Sharing (`STRATA_METAL_LOOP_SHARE_QSA=1`, `STRATA_METAL_LOOP_SHARE_QIDS=1`):** loop passes `1..2` share pass-0's QSA K/V and resolved indexer block IDs (`18 → 10` QSA layers; `119/119` exact token match, `prefix_mean_KL = 0.000303 < 0.0005` on strict `draft=none`, full-`T=3` gate), cutting `131K` MFlashKV SSD reads by **`-96.8%` (`31.3×`)**, speeding up resolve **`6.88×`**, shrinking SSD `spill/` **`-39.6%` (`2.5×` faster)**, and expanding the hot RAM pool from `64K → 112K` in the same `630 MiB` budget.
   - **MFlashKV (`STRATA_METAL_KV_SSD=1`):** 100%-lossless 4-cell QSA-aligned NVMe SSD KV cache with fixed hot RAM pool (`630 MiB` = `112K` cells or `1.26 GiB` = `224K` cells on shared-QSA `T=3`), 6 parallel I/O threads, full-capacity async prefill pipelining (`STRATA_METAL_KV_PIPE=1`), packed disk blocks (`STRATA_METAL_KV_PACKED=1`) + gap-6 coalescing, sequential post-restore hot-pool warming (`STRATA_METAL_KV_WARM_RESTORE=1`), single-pass 6-thread parallel `.session` snapshot staging (`268 ms` @257K packed), **Zero-Copy Multi-Backing Swap Pool (`STRATA_METAL_KV_SWAP_SLOTS=3`)** (`~50–150 ms` switches across `300K–512K` chats, `0 GB` KV rewrite, `>=8K` eviction guard, atomic `put()` & SSD-writer RAM settling), and **Long-Context Split QSA Selection + 1-Read `qsa_score_t`** (100% bit-exact, adapted for FP16 indexer & M4 Pro `T=1..8`: `-14%..-25%` prompt QSA top-k across `64K–512K`, `1.3×–1.9×` faster decode `qsa_score_t` at `262K–523K`, and adaptive split top-k above `384K–640K`).
2. **Full Looped v4 (`v2.2`) Stack + Dynamic Runtime Controls on Metal**
   - Open-Channel Pure-Recurrence v4 (`core=[12,28)`, 72 logical layers at `T=3`, `hooks=0`) with FP32 `matmul2d` mixers (`34×` faster).
   - **Per-request `loop_passes=1|2|3`** (bit-exact `T=1` stock bypass without restarting) + **`LoopCD-Hidden`** (`--loop-cd-omega`, `--loop-cd-thinking`, per-request overrides, `-13.5%` to `-33.5%` `<think>` tokens) + **`loop_key` KV/checkpoint cache isolation**.
   - **Phase-Adaptive Depth (`STRATA_METAL_LOOP_ADAPTIVE=1`):** `T=3` inside `<think>` → `T=1 + DFlash 2` after `</think>` with clean checkpoint rewind/pruning on multi-turn park/restore.
   - **Tail-Looped `T=1` Prefill (`STRATA_METAL_LOOP_PREFILL_TAIL=2048`):** background prompt prefill at `T=1` (cloning pass-0 state across passes) + full `T=3` on the final `2048` tokens (`2.77×` faster deep prefill).
3. **`DFlash 2` Speculative Decoding + `STRX` SSD Expert Streaming + FP16 Routed MoE**
   - Native Metal `DFlash 2` (`--spec 8`, block-input taps, zero-CJK `85k` draft vocab) + `GSQ-RCO` (`IQ3_XXS`, `IQ3_S`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`) Metal kernels.
   - **FP16 Routed MoE (`STRATA_METAL_MOE_F16=1`, on by default):** `moe_gu16`/`moe_down16` with `kArena` streaming, `QUANT_CTAB=1` constant-memory LUTs, M4-tuned tiles, and exact `2^-6`/`*64` SwiGLU dynamic-range guard (`0` non-finite logits on 2176-tok NIAH), cutting `T=8` routed MoE kernel time by **`-42.4%`** (`45.03 → 25.93 ms`) and lifting `T=3` code throughput by **`+10.9%` e2e** (`STRATA_METAL_MOE_F16=0` to revert to FP32).
   - **Phase 4 / 4c / 4e Decode Roofline, Metal 4 MMA & Zero-TG-Barrier `xt1`/`xt2` Dense MMA:** native `BF16` `gemv16` router narrowing (`STRATA_METAL_ROUTER_BF16`, `100.000%` top-10 routing parity, `2×` less router traffic), M4 Pro `N=2..4` SROA tiling (up to `232.5 GB/s` = `85%` of `273 GB/s` peak DRAM on `lm_head Q6_K` `L4R2` and `174–202 GB/s` on `Q5_K`/`IQ4_XS`/`Q6_K`), hybrid **HC + Zero-TG-Barrier Dense `simdgroup_matrix` MMA** (`STRATA_METAL_HC_MMA=2` FP32 `gr_down`/`gr_up` MMA for `ntok≥5/6` + `STRATA_METAL_DENSE_MMA=1` **Phase 4e `gemv_mma16_xt1`/`xt2`** reading an L1/L2-resident `64 KB` pre-transposed `xt[n_in][8]` scratch buffer with 0 extra model RAM, 256-superblock vectorized `uchar4→half4` decode, double-buffered register-prefetched DRAM/MMA pipelining, and zero `threadgroup_barrier`s inside K — accelerating `N=5..8` dense `Q4_K`/`Q5_K`/`IQ4_XS`/`Q6_K`/`Q8_0` across every shape by **`1.20×–1.78×`** over prior MMA and **`1.31×–2.12×`** over `gemv16`, lifting `Q5_K` to `142–144 GB/s` and `lm_head Q6_K` to `142–161 GB/s`), **fused shared-expert `shexp_gu_swiglu_q8_f16`** (`STRATA_METAL_DENSE_OPT=1`, eliminates 80 dispatches & 40 barriers per pass), **`MOE_OPT` (`MOE_H16_ONLY`, `MOE_NE8`, branchless `half4` XOR `put_signed4h`)** + **`XPREP_MASK`** selective activation planes, **Zero-Cut** pinned-resident layers + **`MFlashKV` hot-identity zero-cut** (`STRATA_METAL_KV_HOT_NOCUT=1`), flat encoder (`STRATA_METAL_FLAT=1`), SHA-256 `MTLBinaryArchive` disk pipeline cache (`STRATA_METAL_CACHE=1`), zero-miss Split-MoE `Cut-2` sync bypass (`STRATA_METAL_CUT_SKIP=1`), low-confidence `SuffixDrafter` takeover (`STRATA_SUFFIX_OVERRIDE_CONF`) + `--lookup-chain 7`, mid-`<think>` `T=3→T=2` demotion (`STRATA_METAL_LOOP_THINK_T2_AT`) + progressive `LoopCD` ramp (`STRATA_METAL_LOOP_CD_RAMP_{AT,MAX}`), and compact per-request Metal delta telemetry (`STRATA_METAL_REQ_STATS=1`). *(Initial HC/Dense MMA, fused shared-expert SwiGLU, `MOE_OPT`/`XPREP_MASK`, `FLAT`, `Zero-Cut`, `KV_HOT_NOCUT`, and `MTLBinaryArchive` cache ported and adapted with M4 Pro crossover tuning from [RiccardoTOTI/strata-metal](https://github.com/RiccardoTOTI/strata-metal).)*
   - Single-read `STRX` expert layout (`4.38 GB/s`), bit-exact Split-MoE overlap (dual unidirectional `MTLSharedEvent`s), Core-Weighted LFU + `mlock` arena, REAP routing profiles, standalone `MADV_FREE` prefill buffers.
4. **Opt-in Phase 2 Looped v4 Turbo Stack (`--loop-turbo` / Profile `1C`) & FP16 GDN Checkpoints**
   - **Cross-Loop GDN Sharing (`STRATA_METAL_LOOP_SHARE_GDN=1|2`):** shares cross-loop GDN state slots (`54 → 30` slots at `mode=1`, **`-72 MiB` RAM**, **`-44.5%` FP16 checkpoint size** `59.1 → 32.8 MiB`, clean Math `KL = 0.0022`, NIAH `3/3`).
   - **ACE-LoopPassOnly (`STRATA_METAL_ACE_TABLE`, `STRATA_METAL_LOOP_ACE_TAU=0.075`):** offline structural-norm-weighted expert pruning on loop passes `1..T-1` (`scripts/build_ace_table.py`, `40 KB` table, Math `KL = 0.0070`).
   - **RLD Cosine-Gated LoopCD / Damping (`STRATA_METAL_LOOP_RLD_MODE=1`, `STRATA_METAL_LOOP_RLD=0.25`)** & **Oscillation-Triggered Dynamic `T=3→T=2` (`STRATA_METAL_LOOP_DYN_T2=-0.16`, `PROBE=8`):** damps oscillating loop updates and demotes oscillating `<think>` windows to `T=2` with periodic `T=3` re-probing. Combined Profile `1C` lifts wired `7.5 GB` `T=3` math decode **`+16.0%`** (`50.95 → 59.12 tok/s`) and cuts per-round latency by **`14–19%`** on code/general prompts (clean Math `KL = 0.0059`, `98%` top-1), plus zero-overhead `STRATA_METAL_LOOP_DIAG=1` X-Ray telemetry.
   - **Opt-in FP16 GDN Checkpoint Compression (`STRATA_METAL_GDN_CKPT_F16=1`, default `0`):** compresses GDN recurrent matrices `S` inside parked snapshots and SSD spill files to IEEE FP16 while keeping conv1d history in exact FP32 (`113.1 → 59.1 MiB` at 54 slots, **`62.8 → 32.8 MiB`** with `SHARE_GDN=1`, `2.1×` faster SSD spill, auto-fallback to FP32 if `|S| > 65504`, bidirectional `FP32 ↔ FP16` spill compatibility).
5. **Elastic CPU Vision + Opt-in Runtime Control Vectors (`cvec`) + macOS Menu Bar App (`StrataBar`)**
   - Elastic `strata-vision` sidecar (`0` idle RAM, M-RoPE pinned safe at `512K–1M`) and non-destructive Metal `cvec` projection (`cvec.metal`, `--cvec-mode project`).
   - Lightweight native Swift/AppKit menu bar controller ([`macos_menubar/`](macos_menubar/README.md), `StrataBar.app`) with zero-subprocess steady-state monitoring (`proc_pid_rusage` + reused `URLSession`), live Start/Stop/Restart, config switching, Web UI shortcut, log viewer, and Launch at Login.

---

## Experimental Targets

The same Metal 4 CMake tree (`engine/metal`) also compiles experimental binaries for other geometries/models:

```bash
# Qwen3.8-Flash-Next (180B-A7B, experimental)
cmake -S engine/metal -B build-flash-next -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_METAL_ENGINE=ON -DSTRATA_GEOMETRY=flash_next \
  -DSTRATA_OWN_CPU_QUANT=ON -DMETAL_CPP_DIR=./metal-cpp-dl/metal-cpp
cmake --build build-flash-next --target strata -j

# HY4-Flash (experimental)
cmake -S engine/metal -B build-hy4 -DCMAKE_BUILD_TYPE=Release \
  -DSTRATA_BUILD_HY4_FLASH_METAL=ON -DMETAL_CPP_DIR=./metal-cpp-dl/metal-cpp
cmake --build build-hy4 --target strata_hy4_flash_metal -j
```

Custom `qwen4exp` model shapes can also be compiled via `-DSTRATA_GEOMETRY_FILE=/path/to/shape.hpp`.

---

## Verification

Run the built-in Metal build, C++ parity, Python HTTP/loop-control, and preset checks:

```bash
./scripts/verify_metal.sh
```

---

## License & Credits

Licensed under the **MIT License** — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
Built on **[Niko1221/Strata](https://github.com/Niko1221/Strata)** (`v0.2.28`, [README.upstream.md](README.upstream.md)).
