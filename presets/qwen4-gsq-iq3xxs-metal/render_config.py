#!/usr/bin/env python3
"""Generate portable Strata Metal configs for Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (T=1, Looped T=2, Looped T=3 Phase-Adaptive)."""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path


def detect_ram_gib() -> float:
    try:
        out = subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()
        return int(out) / (1024 ** 3)
    except Exception:
        return 24.0


def default_arena_gb(ram_gib: float, mode: str, max_context: int, kv_ssd: bool) -> str:
    # GSQ-RCO-IQ3_XXS total experts file is ~11.0 GB; FWHT K4V4 + FP16 indexer + MFlashKV keeps KV constant in RAM.
    if ram_gib >= 44:
        return "11.5"  # 100% resident on 48+ GB Macs
    if ram_gib >= 30:
        if max_context >= 1048576:
            return {"t1": "11.5", "t2": "11.0", "t3": "10.5"}[mode]
        return "11.5" if mode == "t1" else "11.0"
    if ram_gib >= 22:
        if kv_ssd:
            if max_context >= 1048576:
                return {"t1": "9.0", "t2": "8.0", "t3": "7.5"}[mode]
            if max_context >= 524288:
                return {"t1": "9.5", "t2": "8.5", "t3": "7.5"}[mode]
            return {"t1": "10.0", "t2": "9.0", "t3": "8.0"}[mode]
        return {"t1": "10.4", "t2": "9.0", "t3": "7.5"}[mode]
    return {"t1": "5.5", "t2": "4.8", "t3": "4.2"}[mode]


def default_prompt_chunk(ram_gib: float, mode: str, max_context: int) -> str:
    if ram_gib >= 44:
        return "2048" if max_context >= 1048576 else "4096"
    if max_context >= 1048576:
        return "512"
    if max_context >= 524288 or (ram_gib < 30 and mode == "t3"):
        return "1024"
    return "2048"


def default_spill_mib(ram_gib: float, max_context: int) -> int:
    if max_context >= 1048576:
        return 32768
    if max_context >= 524288:
        return 24576
    return 12288 if ram_gib >= 44 else 6144


def default_conv_cache_mib(ram_gib: float) -> int:
    return 2048 if ram_gib >= 44 else 1024


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Render portable Strata Metal config.json for Qwen4-35B-A3B GSQ-RCO-IQ3_XXS"
    )
    ap.add_argument("--repo-root", required=True, help="Path to Strata checkout")
    ap.add_argument("--data-dir", required=True, help="Directory holding trunk40.gguf, pack/, PLE, spill/, etc.")
    ap.add_argument("--out", required=True, help="Output config.json path")
    ap.add_argument("--mode", default="t1", choices=["t1", "t2", "t3"], help="t1 (40L), t2 (56L looped), t3 (72L looped)")
    ap.add_argument("--quant", default="iq3_xxs", choices=["iq3_xxs", "iq3_s"], help="GSQ-RCO quant label for model_name")
    ap.add_argument("--binary", default="", help="Override path to strata binary (default: <repo>/build-q4-metal/strata)")
    ap.add_argument("--vision-binary", default="", help="Override path to strata-vision binary")
    ap.add_argument("--trunk", default="", help="Override path to trunk40.gguf")
    ap.add_argument("--ple", default="", help="Override path to Qwen4-35B-A3B-PLE-Q4.gguf")
    ap.add_argument("--loop-adapter", default="", help="Override path to loop_adapter_mlx.safetensors")
    ap.add_argument("--dflash2", default="", help="Override path to dflash2-q4_0-sel4.pack")
    ap.add_argument("--draft-vocab", default="", help="Override path to zero-CJK draft vocab .bin")
    ap.add_argument("--profile", default="", help="Override path to REAP expert routing profile .bin")
    ap.add_argument("--cvec", default="", help="Optional control vector .gguf path (implies --uncensored)")
    ap.add_argument("--mmproj", default="", help="Override path to mmproj-F16.gguf (default: auto if present)")
    ap.add_argument(
        "--reap-mask",
        default="none",
        help="Optional REAP router mask: none (lossless, default) | 10 | 165 | /path/to/mask.strm",
    )
    ap.add_argument("--molt-r", action="store_true", help="Experimental sparse cross-pass QSA (T2/T3 v4 only)")
    ap.add_argument("--stream-progress-events", action="store_true", help="Emit API progress events on long streamed prompts")
    ap.add_argument("--no-adaptive", action="store_true", help="Disable Stage 4B Phase-Adaptive Depth on t2/t3")
    ap.add_argument("--no-share-qsa", action="store_true", help="Disable Cross-Loop QSA Sharing (18 -> 10 QSA layers) on t2/t3")
    ap.add_argument("--no-dflash2", action="store_true", help="Disable DFlash 2 speculative decoding")
    ap.add_argument("--uncensored", action="store_true", help="Enable optional runtime control vector (cvec-nht.gguf, weights untouched)")
    ap.add_argument("--no-cvec", action="store_true", help="Explicitly disable control vector (default)")
    ap.add_argument("--loop-cd-omega", type=float, default=0.0, help="Optional LoopCD-Hidden weight inside <think> for t2/t3 (e.g. 0.15)")
    ap.add_argument("--loop-turbo", action="store_true", help="Opt-in Phase 2 Looped v4 turbo profile (1C) on t2/t3: SHARE_GDN=1, RLD, ACE-LoopPassOnly, and dyn-T2 on t3")
    ap.add_argument("--ace-table", default="", help="Optional ACE importance table .bin (auto-detected under <data-dir>/ace_importance_v1.bin when --loop-turbo is set)")
    ap.add_argument("--gdn-ckpt-f16", action="store_true", help="Opt-in FP16 GDN checkpoint packing (-47.8% checkpoint RAM/SSD)")
    ap.add_argument("--no-vision", action="store_true", help="Disable elastic CPU Vision sidecar")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=10101)
    ap.add_argument("--max-context", type=int, default=524288, help="Native context up to 1048576 (1M) with MFlashKV (default: 524288)")
    ap.add_argument("--kv-ssd", action="store_true", help="Enable MFlashKV lossless tiered NVMe SSD QSA KV cache (auto-on >262K)")
    ap.add_argument("--no-kv-ssd", action="store_true", help="Force full-RAM KV cache even above 262K")
    ap.add_argument("--kv-hot-k", type=int, default=0, help="MFlashKV hot RAM pool in thousands of cells (0=auto: 112K on 512K shared-QSA t2/t3, 64K otherwise)")
    ap.add_argument("--prefill-tail", type=int, default=2048, help="Tail-Looped prefill: T=1 background + full T on last N tokens (0=full T on t2/t3)")
    ap.add_argument("--no-idx-fp16", action="store_true", help="Keep QSA pooled indexer keys in FP32 instead of FP16")
    ap.add_argument("--arena-gb", default="", help="Expert arena size in GB (default: auto by RAM, mode, and context)")
    ap.add_argument("--prompt-chunk", default="", help="Prefill chunk tokens (default: auto by RAM, mode, and context)")
    args = ap.parse_args()

    repo = Path(args.repo_root).resolve()
    data = Path(args.data_dir).resolve()
    preset_dir = Path(__file__).resolve().parent

    binary = Path(args.binary).resolve() if args.binary else repo / "build-q4-metal" / "strata"
    vision_bin = Path(args.vision_binary).resolve() if args.vision_binary else repo / "build-vision" / "bin" / "strata-vision"
    trunk = Path(args.trunk).resolve() if args.trunk else data / "trunk40.gguf"
    pack = data / "pack"
    ple = Path(args.ple).resolve() if args.ple else data / "Qwen4-35B-A3B-PLE-Q4.gguf"
    loop_adapter = Path(args.loop_adapter).resolve() if args.loop_adapter else data / "loop_adapter_mlx.safetensors"
    dflash2 = Path(args.dflash2).resolve() if args.dflash2 else data / "dflash2-q4_0-sel4.pack"
    draft_vocab = (
        Path(args.draft_vocab).resolve()
        if args.draft_vocab
        else data / "vocabs" / "draft_vocab_en_code_ru_85k.bin"
    )
    profile = Path(args.profile).resolve() if args.profile else data / "expert-profile-en-code-ru.bin"
    cvec = Path(args.cvec).resolve() if args.cvec else data / "qwen4-35b-a3b-cvec-nht.gguf"
    mmproj = Path(args.mmproj).resolve() if args.mmproj else data / "mmproj-F16.gguf"
    ace_table = Path(args.ace_table).resolve() if args.ace_table else data / "ace_importance_v1.bin"
    if args.molt_r and args.mode == "t1":
        ap.error("--molt-r requires --mode t2 or t3")
    use_loop_turbo = args.loop_turbo and args.mode != "t1"
    spill_name = "spill"
    if args.molt_r:
        spill_name += "-molt-r"
    if use_loop_turbo:
        spill_name += "-gdn30"
    spill_dir = data / spill_name
    log_name = {"t1": "gsq-iq3xxs-t1.log", "t2": "gsq-iq3xxs-looped-t2.log", "t3": "gsq-iq3xxs-looped-t3.log"}[args.mode]
    if args.molt_r:
        log_name = log_name.replace(".log", "-molt-r.log")
    log_path = data / "logs" / log_name

    # Resolve optional REAP mask
    mask_path: Path | None = None
    if args.reap_mask and args.reap_mask.lower() != "none":
        if args.reap_mask in ("10", "165"):
            cand_data = data / "reap" / f"mask_reap_{args.reap_mask}.strm"
            cand_preset = preset_dir / f"mask_reap_{args.reap_mask}.strm"
            mask_path = cand_data if cand_data.is_file() else cand_preset
        else:
            mask_path = Path(args.reap_mask).resolve()

    ram_gib = detect_ram_gib()
    use_kv_ssd = (args.kv_ssd or args.max_context > 262144) and (not args.no_kv_ssd)
    use_idx_fp16 = not args.no_idx_fp16
    arena_gb = args.arena_gb or default_arena_gb(ram_gib, args.mode, args.max_context, use_kv_ssd)
    prompt_chunk = args.prompt_chunk or default_prompt_chunk(ram_gib, args.mode, args.max_context)
    conv_mib = default_conv_cache_mib(ram_gib)
    spill_mib = default_spill_mib(ram_gib, args.max_context)

    use_dflash2 = (not args.no_dflash2) and (dflash2.is_file() or bool(args.dflash2))
    use_draft_vocab = use_dflash2 and (draft_vocab.is_file() or bool(args.draft_vocab))
    use_cvec = (not args.no_cvec) and (args.uncensored or bool(args.cvec)) and (cvec.is_file() or bool(args.cvec) or args.uncensored)
    use_vision = (not args.no_vision) and (mmproj.is_file() or bool(args.mmproj)) and (
        vision_bin.is_file() or bool(args.vision_binary)
    )
    loop_passes = {"t1": 1, "t2": 2, "t3": 3}[args.mode]

    engine_args: list[str] = [
        "--pack", str(pack),
        "--native", str(trunk),
        "--native-dense-gguf", str(trunk),
        "--ple-gguf", str(ple),
    ]
    if profile.is_file() or args.profile:
        engine_args += ["--expert-profile", str(profile)]
    engine_args += [
        "--expert-cache", "64",
        "--mmap-experts",
        "--prefill", "auto",
    ]
    user_args: list[str] = []
    if use_dflash2:
        engine_args += [
            "--draft", "dflash2",
            "--draft-model", str(dflash2),
            "--draft-tap", "block-input",
            "--draft-fallback", "none",
        ]
        if use_draft_vocab:
            engine_args += ["--mtp-draft-vocab", str(draft_vocab)]
        engine_args += ["--spec", "8", "--draft-conf", "0.35"]
        user_args += ["--spec", "8", "--draft-conf", "0.35", "--draft-tap", "block-input"]
        if use_draft_vocab:
            user_args += ["--mtp-draft-vocab", str(draft_vocab)]

    engine_args += [
        "--max-context", str(args.max_context),
        "--prompt-cache-root", "1024",
        "--prompt-cache-spread",
        "--conversation-cache-mib", str(conv_mib),
        "--conversation-cache-slots", "2",
        "--conversation-cache-min-tokens", "512",
        "--conversation-cache-min-free-mib", "384",
        "--conversation-spill-dir", str(spill_dir),
        "--conversation-spill-mib", str(spill_mib),
        "--conversation-spill-persist",
    ]
    if loop_passes > 1:
        engine_args += [
            "--loop-adapter", str(loop_adapter),
            "--loop-passes", str(loop_passes),
            "--loop-coda", "universal",
        ]
        if args.loop_cd_omega != 0.0:
            engine_args += ["--loop-cd-omega", f"{args.loop_cd_omega:g}", "--loop-cd-thinking"]
    if use_cvec:
        engine_args += [
            "--control-vector-scaled", f"{cvec}:1.0",
            "--cvec-mode", "project",
            "--control-vector-layer-range", "1", "39",
        ]
    if use_vision:
        engine_args += ["--vision"]

    env: dict[str, str] = {
        "STRATA_METAL_STREAM": "1",
        "STRATA_HC_Q8": "0",
        "STRATA_PREFILL_CPU_SHARE": "0",
        "STRATA_METAL_KV_V4": "0",
        "STRATA_METAL_KV_K4": "1",
        "STRATA_METAL_IDX_FP16": "1" if use_idx_fp16 else "0",
        "STRATA_METAL_ARENA_GB": str(arena_gb),
        "STRATA_METAL_WIRE_ARENA": "1",
        "STRATA_METAL_PREFETCH": "0",
        "STRATA_METAL_SPLIT_MOE": "1",
        "STRATA_METAL_CUT_SKIP": "1",
        "STRATA_METAL_ROUTER_BF16": "1",
        "STRATA_METAL_HC_MMA": "2",
        "STRATA_METAL_DENSE_MMA": "1",
        "STRATA_METAL_F16": "1",
        "STRATA_METAL_SEG_FILL": "cut",
        "STRATA_METAL_PROMPT_STANDALONE": "1",
        "STRATA_METAL_PROMPT_CHUNK": str(prompt_chunk),
        "STRATA_METAL_GDN_SCANF": "1",
        "STRATA_CACHE_MESSAGE_BOUNDARY": "1",
    }
    use_share_qsa = (loop_passes > 1) and (not args.no_share_qsa)
    kv_hot_k = args.kv_hot_k if args.kv_hot_k > 0 else (112 if (use_share_qsa and args.max_context <= 524288) else 64)
    if use_kv_ssd:
        env["STRATA_METAL_KV_SSD"] = "1"
        env["STRATA_METAL_KV_HOT_K"] = str(max(8, kv_hot_k))
        env["STRATA_METAL_KV_SSD_CACHE"] = "1"
        env["STRATA_METAL_KV_PACKED"] = "1"
        env["STRATA_METAL_KV_READ_GAP"] = "6"
        env["STRATA_METAL_KV_SWAP_SLOTS"] = "3"
        env["STRATA_METAL_KV_PIPE"] = "1"
        env["STRATA_METAL_KV_HOT_NOCUT"] = "1"
    if profile.is_file() or args.profile:
        env["STRATA_METAL_EXPERT_PROFILE"] = str(profile)
    if loop_passes > 1 and not args.no_adaptive:
        env["STRATA_METAL_LOOP_ADAPTIVE"] = "1"
    if use_share_qsa:
        env["STRATA_METAL_LOOP_SHARE_QSA"] = "1"
        env["STRATA_METAL_LOOP_SHARE_QIDS"] = "1"
    if loop_passes > 1 and args.prefill_tail > 0:
        env["STRATA_METAL_LOOP_PREFILL_TAIL"] = str(args.prefill_tail)
    if args.gdn_ckpt_f16:
        env["STRATA_METAL_GDN_CKPT_F16"] = "1"
    if use_loop_turbo:
        env["STRATA_METAL_LOOP_SHARE_GDN"] = "1"
        env["STRATA_METAL_LOOP_RLD_MODE"] = "1"
        env["STRATA_METAL_LOOP_RLD"] = "0.25"
        if ace_table.is_file() or bool(args.ace_table):
            env["STRATA_METAL_ACE_TABLE"] = str(ace_table)
        env["STRATA_METAL_LOOP_ACE_TAU"] = "0.075"
        env["STRATA_METAL_LOOP_ACE_MIN_PASS"] = "1"
        env["STRATA_METAL_LOOP_ACE_MIN_K"] = "4"
        if loop_passes >= 3:
            env["STRATA_METAL_LOOP_DYN_T2"] = "-0.16"
            env["STRATA_METAL_LOOP_DYN_T2_PROBE"] = "8"
    if mask_path is not None:
        env["STRATA_METAL_EXPERT_MASK"] = str(mask_path)

    quant_label = {"iq3_xxs": "IQ3_XXS", "iq3_s": "IQ3_S"}[args.quant]
    model_name = {
        "t1": f"Qwen4-35B-A3B-GSQ-RCO-{quant_label}",
        "t2": f"Qwen4-35B-A3B-GSQ-RCO-{quant_label}-Looped-T2",
        "t3": f"Qwen4-35B-A3B-GSQ-RCO-{quant_label}-Looped-T3",
    }[args.mode]

    if args.molt_r:
        env["STRATA_METAL_MOLT_R"] = "1"
        model_name += "-Sparse-MoLT-R"
    cfg: dict = {
        "exe": str(binary),
        "args": engine_args,
        "cwd": str(repo),
        "tokenizer": str(pack / "tokenizer"),
        "model_name": model_name,
        "backend": "metal",
        "drafting": "dflash2" if use_dflash2 else "off",
        "lib_dirs": [],
        "sampling": {"experimental_speed_projection": True},
        "env": env,
        "log": str(log_path),
        "host": args.host,
        "port": args.port,
    }
    if args.stream_progress_events:
        cfg["stream_progress_events"] = True
    if use_dflash2:
        cfg["dflash2"] = {"pack": str(dflash2), "tap": "block-input"}
        cfg["user_args"] = user_args
    if use_vision:
        cfg["vision"] = {
            "exe": str(vision_bin),
            "mmproj": str(mmproj),
            "model": str(trunk),
            "gpu": False,
            "threads": 8,
            "max_tokens": 512,
            "elastic": True,
            "elastic_idle_s": 120,
        }

    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")

    print(
        f"Wrote {out_path} (mode={args.mode}, quant={quant_label}, ctx={args.max_context}, RAM={ram_gib:.0f} GiB -> arena={arena_gb} GB, "
        f"kv=FWHT-K4V4{'+idx16' if use_idx_fp16 else ''}{f'+mflashkv({kv_hot_k}K)' if use_kv_ssd else ''}, "
        f"dflash2={'on' if use_dflash2 else 'off'}, cvec={'on' if use_cvec else 'off'}, "
        f"adaptive={'on' if (loop_passes > 1 and not args.no_adaptive) else 'off'}, "
        f"share_qsa={'on' if use_share_qsa else 'off'}, "
        f"loop_turbo={'on' if use_loop_turbo else 'off'}, "
        f"tail={args.prefill_tail if loop_passes > 1 else 0}, "
        f"mask={mask_path.name if mask_path else 'none'}, vision={'on' if use_vision else 'off'})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
