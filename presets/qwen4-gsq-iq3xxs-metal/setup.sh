#!/usr/bin/env bash
# Portable setup script for Qwen4-35B-A3B GSQ-RCO-IQ3_XXS on Strata Metal (Apple Silicon, macOS 26+).
# Builds Strata Metal (q4_lite) + optional elastic CPU strata-vision, repacks experts to STRX,
# builds zero-CJK DFlash 2 draft vocab, installs REAP-calibrated routing profile, and renders
# portable configs for T=1, Looped T=2 Phase-Adaptive, and Looped T=3 Phase-Adaptive.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

METAL_CPP_URL="https://developer.apple.com/metal/cpp/files/metal-cpp_26.zip"
METAL_CPP_SHA256="4df3c078b9aadcb516212e9cb03004cbc5ce9a3e9c068fa3144d021db585a3a4"

HF_BUNDLE_BASE="https://huggingface.co/alesha-pro/Qwen4-35B-A3B-GSQ-RCO-Uncensored-GGUF/resolve/main"
GGUF_IQ3_XXS_URL="${HF_BUNDLE_BASE}/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
GGUF_IQ3_S_URL="${HF_BUNDLE_BASE}/Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
DFLASH2_URL="${HF_BUNDLE_BASE}/dflash2-q4_0-sel4.pack"
DFLASH2_SHA256="5998c27230a728413d0011a3f9522ea9f856b1ccd8d7f078c4a3335b62ff008b"
MMPROJ_URL="${HF_BUNDLE_BASE}/mmproj-F16.gguf"
CVEC_URL="${HF_BUNDLE_BASE}/qwen4-35b-a3b-cvec-nht.gguf"
CVEC_SHA256="71a74c303acf736f3b8c04938e124d55dc50465afdefa0a04d90c9c752121c55"

PLE_Q4_URL="https://huggingface.co/strata-engine/Qwen4-35B-A3B-Strata/resolve/main/Qwen4-35B-A3B-PLE-Q4.gguf"
LOOP_ADAPTER_URL="https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B/resolve/main/mlx/default_t3/loop_adapter_mlx.safetensors"
LOOP_ADAPTER_SHA256="48a982575a45f3da3a5afb3845418cf8ba154d68e696b377ee6262486d498d66"

DATA_DIR="$REPO_ROOT/models/qwen4-gsq-iq3xxs"
QUANT="iq3_xxs"
PORT="10101"
ARENA_GB=""
PROMPT_CHUNK=""
MAX_CONTEXT="524288"
KV_SSD=0
NO_KV_SSD=0
KV_HOT_K="0"
PREFILL_TAIL="2048"
NO_IDX_FP16=0
NO_ADAPTIVE=0
NO_SHARE_QSA=0
UNCENSORED=0
NO_DFLASH2=0
NO_VISION=0
LOOP_CD_OMEGA="0.0"
LOOP_TURBO=0
GDN_CKPT_F16=0
REAP_MASK="none"
SKIP_BUILD=0
SKIP_VISION_BUILD=0
SKIP_DOWNLOAD=0
SKIP_STRX=0
VERIFY_STRX=1
DRY_RUN=0

EXISTING_GGUF=""
EXISTING_PLE=""
EXISTING_LOOP=""
EXISTING_DFLASH2=""
EXISTING_MMPROJ=""
EXISTING_CVEC=""

usage() {
  cat <<EOF
Usage: $0 [options]

One-command Apple Silicon (Metal 4) installer for Qwen4-35B-A3B GSQ-RCO (IQ3_XXS / IQ3_S)
with 512K–1M MFlashKV + FWHT-256 K4V4 + FP16 indexer, DFlash 2 zero-CJK 85k drafter,
elastic CPU Vision, REAP-calibrated lossless routing profile, Looped v4 Phase-Adaptive
Depth + Tail-2K prefill, and optional runtime uncensoring (--uncensored, weights untouched).

Options:
  --data-dir <DIR>         Model & artifact directory (default: <repo>/models/qwen4-gsq-iq3xxs)
  --quant <iq3_xxs|iq3_s>  GSQ-RCO quantization to download (default: iq3_xxs, ~14.5 GiB; iq3_s ~15.5 GiB)
  --port <PORT>            HTTP API port (default: 10101)
  --arena-gb <GB>          Override expert arena GB (default: auto by RAM, mode, and context)
  --prompt-chunk <N>       Prefill chunk size (default: auto by RAM, mode, and context)
  --max-context <N>        Native context length up to 1048576 / 1M (default: 524288)
  --kv-ssd                 Force-enable MFlashKV tiered NVMe SSD KV cache (auto-on >262144)
  --no-kv-ssd              Force full-RAM KV cache even above 262144
  --kv-hot-k <K>           MFlashKV hot RAM pool in thousands of cells (default: auto 112K on 512K shared-QSA t2/t3, 64K otherwise)
  --prefill-tail <N>       Tail-Looped T=1 background prefill + full T on last N tokens (default: 2048; 0=off)
  --loop-cd-omega <W>      Optional LoopCD-Hidden weight inside <think> for t2/t3 (e.g. 0.15; default: 0.0)
  --loop-turbo             Opt-in Phase 2 Looped v4 turbo profile (1C) on t2/t3 (builds ACE table, SHARE_GDN=1, RLD, ACE, dyn-T2)
  --gdn-ckpt-f16           Opt-in FP16 GDN checkpoint compression (-47.8% checkpoint RAM/SSD, 2x faster spill)
  --no-idx-fp16            Keep QSA pooled indexer keys in FP32 instead of FP16
  --no-adaptive            Disable Phase-Adaptive Depth (T=3/T=2 inside <think> -> T=1 after </think>)
  --no-share-qsa           Disable Cross-Loop QSA Sharing (18 -> 10 QSA layers on t2/t3)
  --uncensored             Enable optional runtime control vector (cvec-nht.gguf, 316 KB, weights untouched)
  --no-cvec                Disable control vector (default; kept as explicit alias)
  --no-dflash2             Disable DFlash 2 speculative decoding (skips downloading dflash2 pack)
  --no-vision              Disable elastic CPU Vision sidecar (skips strata-vision build & mmproj download)
  --reap-mask <MODE>       REAP router mask: none (default, lossless) | 10 | 165 | <path>
  --existing-gguf <FILE>   Reuse local GSQ-RCO shard 1 GGUF (symlinked; skips HF download)
  --existing-ple <FILE>    Reuse local Qwen4-35B-A3B-PLE-Q4.gguf (symlinked; downloaded if omitted)
  --existing-loop <FILE>   Reuse local loop_adapter_mlx.safetensors (symlinked; downloaded if omitted)
  --existing-dflash2 <F>   Reuse local dflash2-q4_0-sel4.pack (symlinked; downloaded if omitted)
  --existing-mmproj <FILE> Reuse local mmproj-F16.gguf (symlinked; downloaded if omitted)
  --existing-cvec <FILE>   Reuse local qwen4-35b-a3b-cvec-nht.gguf (implies --uncensored)
  --skip-build             Reuse existing build-q4-metal/strata
  --skip-vision-build      Skip building build-vision/bin/strata-vision
  --skip-download          Never download missing weights/artifacts from HuggingFace
  --skip-strx              Skip building trunk40.gguf.experts (not recommended)
  --no-verify              Skip SHA-256 verification after building trunk40.gguf.experts
  --dry-run                Print planned commands without modifying files or downloading
  -h, --help               Show this help
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --data-dir)         DATA_DIR="$2"; shift 2 ;;
    --quant)            QUANT="$2"; shift 2 ;;
    --port)             PORT="$2"; shift 2 ;;
    --arena-gb)         ARENA_GB="$2"; shift 2 ;;
    --prompt-chunk)     PROMPT_CHUNK="$2"; shift 2 ;;
    --max-context)      MAX_CONTEXT="$2"; shift 2 ;;
    --kv-ssd)           KV_SSD=1; shift ;;
    --no-kv-ssd)        NO_KV_SSD=1; shift ;;
    --kv-hot-k)         KV_HOT_K="$2"; shift 2 ;;
    --prefill-tail)     PREFILL_TAIL="$2"; shift 2 ;;
    --loop-cd-omega)    LOOP_CD_OMEGA="$2"; shift 2 ;;
    --loop-turbo)       LOOP_TURBO=1; shift ;;
    --gdn-ckpt-f16)     GDN_CKPT_F16=1; shift ;;
    --no-idx-fp16)      NO_IDX_FP16=1; shift ;;
    --no-adaptive)      NO_ADAPTIVE=1; shift ;;
    --no-share-qsa)     NO_SHARE_QSA=1; shift ;;
    --uncensored)       UNCENSORED=1; shift ;;
    --no-cvec)          UNCENSORED=0; shift ;;
    --no-dflash2)       NO_DFLASH2=1; shift ;;
    --no-vision)        NO_VISION=1; shift ;;
    --reap-mask)        REAP_MASK="$2"; shift 2 ;;
    --existing-gguf)    EXISTING_GGUF="$2"; shift 2 ;;
    --existing-ple)     EXISTING_PLE="$2"; shift 2 ;;
    --existing-loop)    EXISTING_LOOP="$2"; shift 2 ;;
    --existing-dflash2) EXISTING_DFLASH2="$2"; shift 2 ;;
    --existing-mmproj)  EXISTING_MMPROJ="$2"; shift 2 ;;
    --existing-cvec)    EXISTING_CVEC="$2"; UNCENSORED=1; shift 2 ;;
    --skip-build)       SKIP_BUILD=1; shift ;;
    --skip-vision-build) SKIP_VISION_BUILD=1; shift ;;
    --skip-download)    SKIP_DOWNLOAD=1; shift ;;
    --skip-strx)        SKIP_STRX=1; shift ;;
    --no-verify)        VERIFY_STRX=0; shift ;;
    --dry-run)          DRY_RUN=1; shift ;;
    -h|--help)          usage; exit 0 ;;
    *)                  echo "Unknown option: $1" >&2; usage; exit 1 ;;
  esac
done

case "$QUANT" in
  iq3_xxs)
    SHARD1_NAME="Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    SHARD1_URL="$GGUF_IQ3_XXS_URL"
    ;;
  iq3_s)
    SHARD1_NAME="Qwen4-35B-A3B-GSQ-RCO-IQ3_S-00001-of-00002.gguf"
    SHARD1_URL="$GGUF_IQ3_S_URL"
    ;;
  *)
    echo "Unknown --quant: $QUANT (expected iq3_xxs or iq3_s)" >&2
    exit 1
    ;;
esac

log()  { printf '\033[1;36m[strata-gsq-setup]\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33m[strata-gsq-setup]\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31m[strata-gsq-setup]\033[0m ERROR: %s\n' "$*" >&2; exit 1; }

run_cmd() {
  if [[ "$DRY_RUN" -eq 1 ]]; then
    printf '  [dry-run] %q' "$1"; shift
    for a in "$@"; do printf ' %q' "$a"; done
    printf '\n'
  else
    "$@"
  fi
}

[[ "$(uname -s)" == "Darwin" ]] || die "This preset targets Apple Silicon macOS (Metal 4)."
[[ "$(uname -m)" == "arm64" ]]  || die "Apple Silicon (arm64) is required."

MACOS_VER="$(sw_vers -productVersion)"
MACOS_MAJOR="${MACOS_VER%%.*}"
RAM_GIB="$(( $(sysctl -n hw.memsize) / 1073741824 ))"
NCPUS="$(sysctl -n hw.ncpu)"
log "Host: macOS ${MACOS_VER} (arm64), ${RAM_GIB} GiB unified memory, ${NCPUS} CPU cores"
[[ "$MACOS_MAJOR" -ge 26 ]] || warn "macOS ${MACOS_VER} detected; Metal 4 requires macOS 26+."
command -v clang++ >/dev/null 2>&1 || die "Xcode Command Line Tools missing. Run: xcode-select --install"

PYTHON_BIN="$(command -v python3 || true)"
for cand in python3.13 python3.12 python3.11 python3.10; do
  if command -v "$cand" >/dev/null 2>&1; then PYTHON_BIN="$(command -v "$cand")"; break; fi
done
[[ -n "$PYTHON_BIN" ]] || die "Python >= 3.10 required."
"$PYTHON_BIN" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "Python >= 3.10 required."

# 1. Python virtualenv & CMake
VENV_DIR="$REPO_ROOT/.venv"
VENV_PY="$VENV_DIR/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  log "Creating virtualenv at $VENV_DIR"
  run_cmd "$PYTHON_BIN" -m venv "$VENV_DIR"
fi
pip_install() {
  if "$VENV_PY" -m pip --version >/dev/null 2>&1; then
    "$VENV_PY" -m pip install -q "$@"
  elif command -v uv >/dev/null 2>&1; then
    uv pip install -q --python "$VENV_PY" "$@"
  else
    "$VENV_PY" -m ensurepip --upgrade >/dev/null 2>&1 || die "Neither pip nor uv available for $VENV_PY"
    "$VENV_PY" -m pip install -q "$@"
  fi
}
if [[ "$DRY_RUN" -eq 1 ]]; then
  echo "  [dry-run] $VENV_PY -m pip install -q -r $REPO_ROOT/terminal/requirements.txt"
elif ! "$VENV_PY" -c "import numpy, jinja2, regex, yaml, tqdm, requests, psutil, zstandard" >/dev/null 2>&1; then
  pip_install -r "$REPO_ROOT/terminal/requirements.txt"
fi

CMAKE_BIN="$(command -v cmake || true)"
if [[ -z "$CMAKE_BIN" ]]; then
  if [[ -x "$VENV_DIR/bin/cmake" ]]; then
    CMAKE_BIN="$VENV_DIR/bin/cmake"
  else
    log "Installing cmake/ninja into $VENV_DIR"
    if [[ "$DRY_RUN" -eq 1 ]]; then
      echo "  [dry-run] pip_install -r $REPO_ROOT/terminal/requirements-build.txt"
    else
      pip_install -r "$REPO_ROOT/terminal/requirements-build.txt"
    fi
    CMAKE_BIN="$VENV_DIR/bin/cmake"
  fi
fi

# 2. Apple metal-cpp headers
METAL_CPP_ROOT="$REPO_ROOT/metal-cpp-dl"
METAL_CPP_DIR="$METAL_CPP_ROOT/metal-cpp"
if [[ "$SKIP_BUILD" -eq 0 && ! -f "$METAL_CPP_DIR/Metal/Metal.hpp" ]]; then
  log "Downloading Apple metal-cpp headers (pinned SHA-256)"
  run_cmd mkdir -p "$METAL_CPP_ROOT"
  ZIP_PATH="$METAL_CPP_ROOT/metal-cpp_26.zip"
  run_cmd curl -fL --retry 3 -o "$ZIP_PATH" "$METAL_CPP_URL"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    GOT_SHA="$(shasum -a 256 "$ZIP_PATH" | awk '{print $1}')"
    [[ "$GOT_SHA" == "$METAL_CPP_SHA256" ]] || die "metal-cpp SHA-256 mismatch: $GOT_SHA"
    unzip -q -o "$ZIP_PATH" -d "$METAL_CPP_ROOT"
    rm -f "$ZIP_PATH"
  fi
fi

# 3. Build Strata Metal (q4_lite) + optional elastic CPU strata-vision
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-q4-metal}"
BINARY="$BUILD_DIR/strata"
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  log "Building Strata Metal (q4_lite) -> $BINARY"
  run_cmd "$CMAKE_BIN" -S "$REPO_ROOT/engine/metal" -B "$BUILD_DIR" \
    -DCMAKE_BUILD_TYPE=Release \
    -DSTRATA_METAL_ENGINE=ON \
    -DSTRATA_GEOMETRY=q4_lite \
    -DSTRATA_OWN_CPU_QUANT=ON \
    -DSTRATA_BUILD_TESTS=OFF \
    -DMETAL_CPP_DIR="$METAL_CPP_DIR"
  run_cmd "$CMAKE_BIN" --build "$BUILD_DIR" --target strata -j"$NCPUS"
else
  [[ "$DRY_RUN" -eq 1 || -x "$BINARY" ]] || die "--skip-build given, but $BINARY does not exist."
fi

VISION_BUILD_DIR="${VISION_BUILD_DIR:-$REPO_ROOT/build-vision}"
VISION_BIN="${VISION_BIN:-$VISION_BUILD_DIR/bin/strata-vision}"
if [[ "$NO_VISION" -eq 0 && "$SKIP_VISION_BUILD" -eq 0 && -f "$REPO_ROOT/terminal/tools/vision/CMakeLists.txt" ]]; then
  log "Building elastic CPU Vision sidecar -> $VISION_BIN"
  run_cmd "$CMAKE_BIN" -S "$REPO_ROOT/terminal/tools/vision" -B "$VISION_BUILD_DIR" -DCMAKE_BUILD_TYPE=Release
  run_cmd "$CMAKE_BIN" --build "$VISION_BUILD_DIR" -j"$NCPUS"
fi

# 4. Prepare data directory & link/download model weights
run_cmd mkdir -p "$DATA_DIR/logs" "$DATA_DIR/spill" "$DATA_DIR/configs" "$DATA_DIR/vocabs" "$DATA_DIR/reap"
[[ "$LOOP_TURBO" -eq 1 ]] && run_cmd mkdir -p "$DATA_DIR/spill-gdn30"

SHARD1="$DATA_DIR/$SHARD1_NAME"
PLE_FILE="$DATA_DIR/Qwen4-35B-A3B-PLE-Q4.gguf"
LOOP_FILE="$DATA_DIR/loop_adapter_mlx.safetensors"
DFLASH2_FILE="$DATA_DIR/dflash2-q4_0-sel4.pack"
MMPROJ_FILE="$DATA_DIR/mmproj-F16.gguf"
CVEC_FILE="$DATA_DIR/qwen4-35b-a3b-cvec-nht.gguf"
TRUNK_FILE="$DATA_DIR/trunk40.gguf"
STRX_FILE="$DATA_DIR/trunk40.gguf.experts"
PACK_DIR="$DATA_DIR/pack"
PROFILE_FILE="$DATA_DIR/expert-profile-en-code-ru.bin"
DRAFT_VOCAB="$DATA_DIR/vocabs/draft_vocab_en_code_ru_85k.bin"
ACE_TABLE="$DATA_DIR/ace_importance_v1.bin"

link_optional() {
  local src="$1" dest="$2" label="$3"
  if [[ -n "$src" ]]; then
    [[ "$DRY_RUN" -eq 1 || -f "$src" ]] || die "$label not found at: $src"
    local abs_src
    abs_src="$(cd "$(dirname "$src")" && pwd)/$(basename "$src")"
    [[ "$abs_src" == "$dest" ]] || { log "Linking $label -> $dest"; run_cmd ln -sf "$abs_src" "$dest"; }
  fi
}

link_or_download() {
  local src="$1" dest="$2" url="$3" label="$4" sha="${5:-}"
  link_optional "$src" "$dest" "$label"
  [[ -n "$src" ]] && return 0
  if [[ -f "$dest" && -s "$dest" ]]; then log "Found existing $label: $dest"; return 0; fi
  [[ "$SKIP_DOWNLOAD" -eq 0 ]] || die "--skip-download set, but missing $label ($dest)"
  log "Downloading $label -> $dest"
  run_cmd curl -fL -C - --retry 5 --retry-delay 3 -o "$dest.part" "$url"
  run_cmd mv "$dest.part" "$dest"
  if [[ -n "$sha" && "$DRY_RUN" -eq 0 ]]; then
    local got
    got="$(shasum -a 256 "$dest" | awk '{print $1}')"
    [[ "$got" == "$sha" ]] || die "$label SHA-256 mismatch: $got"
  fi
}

link_or_download "$EXISTING_GGUF" "$SHARD1" "$SHARD1_URL" "GSQ-RCO ($QUANT) shard 1 GGUF (~15 GB)"
link_or_download "$EXISTING_PLE"  "$PLE_FILE"  "$PLE_Q4_URL"      "Qwen4-35B-A3B PLE-Q4 table (~11.5 GB)"
link_or_download "$EXISTING_LOOP" "$LOOP_FILE" "$LOOP_ADAPTER_URL" "Looped v4 adapter (47 MB)" "$LOOP_ADAPTER_SHA256"
if [[ "$NO_DFLASH2" -eq 0 ]]; then
  link_or_download "$EXISTING_DFLASH2" "$DFLASH2_FILE" "$DFLASH2_URL" "DFlash 2 drafter pack (212 MB)" "$DFLASH2_SHA256"
fi
if [[ "$NO_VISION" -eq 0 ]]; then
  link_or_download "$EXISTING_MMPROJ" "$MMPROJ_FILE" "$MMPROJ_URL" "Vision projector mmproj-F16.gguf (858 MB)"
fi
if [[ "$UNCENSORED" -eq 1 ]]; then
  link_or_download "$EXISTING_CVEC" "$CVEC_FILE" "$CVEC_URL" "Runtime uncensoring cvec-nht.gguf (316 KB)" "$CVEC_SHA256"
fi

# 5. Build trunk40.gguf, pack/, STRX experts, and zero-CJK draft vocab
if [[ ! -f "$TRUNK_FILE" ]]; then
  [[ "$DRY_RUN" -eq 1 || -f "$SHARD1" ]] || die "Missing GSQ-RCO shard 1 at $SHARD1 (or pass --existing-gguf <FILE>)."
  log "Building 40-layer trunk view -> $TRUNK_FILE"
  run_cmd "$VENV_PY" "$REPO_ROOT/terminal/tools/qwen4_split_gguf.py" --gguf "$SHARD1" --out "$TRUNK_FILE"
else
  log "Found existing trunk view: $TRUNK_FILE"
fi

if [[ ! -f "$PACK_DIR/native_experts.txt" || ! -f "$PACK_DIR/tokenizer/vocab.json" ]]; then
  log "Building Strata pack -> $PACK_DIR"
  run_cmd "$VENV_PY" "$REPO_ROOT/terminal/tools/iq_pack.py" --gguf "$TRUNK_FILE" --out "$PACK_DIR" --compat-bf16
else
  log "Found existing pack: $PACK_DIR"
fi

if [[ "$SKIP_STRX" -eq 0 && ! -f "$STRX_FILE" ]]; then
  log "Building STRX single-read expert file -> $STRX_FILE (~11 GB, one-time)"
  STRX_ARGS=(--gguf "$TRUNK_FILE" --out "$STRX_FILE")
  [[ "$VERIFY_STRX" -eq 1 ]] && STRX_ARGS+=(--verify)
  run_cmd "$VENV_PY" "$REPO_ROOT/engine/metal/tools/stream_experts.py" "${STRX_ARGS[@]}"
fi

if [[ "$NO_DFLASH2" -eq 0 && ! -f "$DRAFT_VOCAB" && ( "$DRY_RUN" -eq 1 || -f "$PACK_DIR/tokenizer/vocab.json" ) ]]; then
  log "Building zero-CJK EN+Code+RU DFlash 2 draft vocab -> $DRAFT_VOCAB"
  run_cmd "$VENV_PY" "$SCRIPT_DIR/build_draft_vocab.py" \
    --tokenizer-dir "$PACK_DIR/tokenizer" --out "$DRAFT_VOCAB"
fi

# 6. Install bundled REAP-calibrated lossless profile & optional masks
log "Installing REAP-calibrated lossless profile & opt-in masks"
run_cmd cp "$SCRIPT_DIR/expert-profile-en-code-ru.bin" "$PROFILE_FILE"
run_cmd cp "$SCRIPT_DIR/mask_reap_10.strm"  "$DATA_DIR/reap/mask_reap_10.strm"
run_cmd cp "$SCRIPT_DIR/mask_reap_165.strm" "$DATA_DIR/reap/mask_reap_165.strm"

if [[ "$LOOP_TURBO" -eq 1 && ! -f "$ACE_TABLE" && ( "$DRY_RUN" -eq 1 || -f "$TRUNK_FILE" ) ]]; then
  log "Building offline ACE per-expert importance table -> $ACE_TABLE"
  run_cmd "$VENV_PY" "$REPO_ROOT/scripts/build_ace_table.py" \
    --gguf "$TRUNK_FILE" --profile "$PROFILE_FILE" --out "$ACE_TABLE"
fi

# 7. Render portable configs for T=1, Looped T=2, and Looped T=3 Phase-Adaptive
for mode in t1 t2 t3; do
  OUT_CFG="$DATA_DIR/configs/config-${mode}.json"
  R_ARGS=(
    "$SCRIPT_DIR/render_config.py"
    --repo-root "$REPO_ROOT"
    --data-dir "$DATA_DIR"
    --out "$OUT_CFG"
    --mode "$mode"
    --quant "$QUANT"
    --binary "$BINARY"
    --vision-binary "$VISION_BIN"
    --port "$PORT"
    --max-context "$MAX_CONTEXT"
    --kv-hot-k "$KV_HOT_K"
    --prefill-tail "$PREFILL_TAIL"
    --reap-mask "$REAP_MASK"
  )
  [[ "$KV_SSD" -eq 1 ]]       && R_ARGS+=(--kv-ssd)
  [[ "$NO_KV_SSD" -eq 1 ]]    && R_ARGS+=(--no-kv-ssd)
  [[ "$NO_IDX_FP16" -eq 1 ]]  && R_ARGS+=(--no-idx-fp16)
  [[ "$NO_ADAPTIVE" -eq 1 ]]  && R_ARGS+=(--no-adaptive)
  [[ "$NO_SHARE_QSA" -eq 1 ]] && R_ARGS+=(--no-share-qsa)
  [[ "$UNCENSORED" -eq 1 ]]   && R_ARGS+=(--uncensored)
  [[ "$GDN_CKPT_F16" -eq 1 ]] && R_ARGS+=(--gdn-ckpt-f16)
  [[ "$LOOP_TURBO" -eq 1 && "$mode" != "t1" ]] && R_ARGS+=(--loop-turbo --ace-table "$ACE_TABLE")
  [[ "$LOOP_CD_OMEGA" != "0.0" && "$LOOP_CD_OMEGA" != "0" ]] && R_ARGS+=(--loop-cd-omega "$LOOP_CD_OMEGA")
  [[ "$NO_DFLASH2" -eq 1 ]]   && R_ARGS+=(--no-dflash2)
  [[ "$NO_VISION" -eq 1 ]]    && R_ARGS+=(--no-vision)
  [[ -n "$ARENA_GB" ]]        && R_ARGS+=(--arena-gb "$ARENA_GB")
  [[ -n "$PROMPT_CHUNK" ]]    && R_ARGS+=(--prompt-chunk "$PROMPT_CHUNK")
  if [[ "$DRY_RUN" -eq 1 ]]; then
    run_cmd "$PYTHON_BIN" "${R_ARGS[@]}"
  else
    "$VENV_PY" "${R_ARGS[@]}"
  fi
done

log "Setup complete! (quant=$QUANT, ctx=$MAX_CONTEXT, uncensored_cvec=$([[ "$UNCENSORED" -eq 1 ]] && echo ON || echo OFF), loop_cd_omega=$LOOP_CD_OMEGA, loop_turbo=$LOOP_TURBO, gdn_ckpt_f16=$GDN_CKPT_F16)"
cat <<EOF

Next steps:
  Start T=1 lossless (~93-104 tok/s, 40L):
    $SCRIPT_DIR/run.sh start --mode t1 --data-dir "$DATA_DIR"

  Start Looped v4 T=3 Phase-Adaptive (72L <think> -> T=1 answer, Tail-2K prefill, 512K-1M MFlashKV):
    $SCRIPT_DIR/run.sh start --mode t3 --data-dir "$DATA_DIR"

  Status / logs / stop:
    $SCRIPT_DIR/run.sh status --data-dir "$DATA_DIR"
    $SCRIPT_DIR/run.sh logs   --mode t3 --data-dir "$DATA_DIR"
    $SCRIPT_DIR/run.sh stop
EOF
