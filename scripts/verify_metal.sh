#!/usr/bin/env bash
# Build & verify Strata Metal (q4_lite) + host/GPU unit tests + Python control tests + preset dry-runs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-q4-metal}"
VENV_PY="${VENV_PY:-$REPO_ROOT/.venv/bin/python}"
NCPUS="$(sysctl -n hw.ncpu 2>/dev/null || echo 8)"

log() { printf '\033[1;36m[verify-metal]\033[0m %s\n' "$*"; }

log "1/5 Building strata + Metal verification targets in $BUILD_DIR"
cmake --build "$BUILD_DIR" --target strata moe_tile_grid_test mflash_kv_test df2_cost_test qsa_kv_bench runtime_hello cvec_parity molt_parity phase4_parity -j"$NCPUS"

log "2/5 Running C++ Metal unit & parity tests"
"$BUILD_DIR/moe_tile_grid_test"
"$BUILD_DIR/runtime_hello"
"$BUILD_DIR/cvec_parity"
"$BUILD_DIR/molt_parity"
"$BUILD_DIR/phase4_parity"
"$BUILD_DIR/qsa_kv_bench"
ctest --test-dir "$BUILD_DIR" --output-on-failure

log "3/5 Running Python HTTP & loop-control unit tests"
PYTHONPATH="$REPO_ROOT/terminal" "$VENV_PY" -m unittest serve.test_loop_controls serve.test_loop_progress serve.test_server.SharedPrefix serve.test_prefix_runs serve.test_parser_think_end_quotes -v
"$VENV_PY" "$REPO_ROOT/terminal/tools/test_research_run.py" -v

log "4/5 Checking preset shell syntax & --dry-run paths"
bash -n "$REPO_ROOT/presets/qwen4-gsq-iq3xxs-metal/setup.sh"
bash -n "$REPO_ROOT/presets/qwen4-gsq-iq3xxs-metal/run.sh"
bash -n "$REPO_ROOT/presets/qwen4-looped-metal/setup.sh"
bash -n "$REPO_ROOT/presets/qwen4-looped-metal/run.sh"
"$REPO_ROOT/presets/qwen4-gsq-iq3xxs-metal/setup.sh" --dry-run --skip-build --skip-vision-build >/dev/null
"$REPO_ROOT/presets/qwen4-gsq-iq3xxs-metal/setup.sh" --dry-run --skip-build --skip-vision-build --uncensored --loop-cd-omega 0.15 --gdn-ckpt-f16 >/dev/null
"$REPO_ROOT/presets/qwen4-gsq-iq3xxs-metal/setup.sh" --dry-run --skip-build --skip-vision-build --uncensored --loop-cd-omega 0.15 --gdn-ckpt-f16 --loop-turbo >/dev/null
"$REPO_ROOT/presets/qwen4-looped-metal/setup.sh" --dry-run --skip-build >/dev/null

log "5/5 Checking Metal/preset hygiene (no hardcoded local home paths)"
if git -C "$REPO_ROOT" grep -n "/Users/" -- engine/metal/ presets/ scripts/ README.md THIRD_PARTY_NOTICES.md ':!scripts/verify_metal.sh' 2>/dev/null; then
  echo "ERROR: found hardcoded /Users/ path in Metal/preset files!" >&2
  exit 1
fi

log "ALL VERIFICATION CHECKS PASSED!"
