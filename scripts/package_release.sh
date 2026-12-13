#!/usr/bin/env bash
# Package a prebuilt Strata-Metal release tarball for Apple Silicon (arm64 macOS 26+ Metal 4).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
VERSION="${1:-v0.2.0}"
BUILD_DIR="${BUILD_DIR:-$REPO_ROOT/build-q4-metal}"
VISION_BIN="${VISION_BIN:-$REPO_ROOT/build-vision/bin/strata-vision}"
OUT_DIR="${OUT_DIR:-$REPO_ROOT/dist}"

PKG_NAME="strata-metal-${VERSION}-macos-arm64-metal4"
STAGE_DIR="$(mktemp -d "${TMPDIR:-/tmp}/${PKG_NAME}.XXXXXX")"
trap 'rm -rf "$STAGE_DIR"' EXIT

[[ -x "$BUILD_DIR/strata" ]] || { echo "ERROR: missing $BUILD_DIR/strata (build it first)" >&2; exit 1; }

mkdir -p "$STAGE_DIR/$PKG_NAME/bin" "$STAGE_DIR/$PKG_NAME/bench" "$STAGE_DIR/$PKG_NAME/scripts"
cp -p "$BUILD_DIR/strata" "$STAGE_DIR/$PKG_NAME/bin/strata"
if [[ -x "$VISION_BIN" ]]; then
  cp -p "$VISION_BIN" "$STAGE_DIR/$PKG_NAME/bin/strata-vision"
fi
cp -p "$REPO_ROOT/LICENSE" "$REPO_ROOT/THIRD_PARTY_NOTICES.md" "$REPO_ROOT/README.md" "$STAGE_DIR/$PKG_NAME/"
cp -R "$REPO_ROOT/presets" "$STAGE_DIR/$PKG_NAME/presets"
cp -p "$REPO_ROOT/bench/repro_metal.py" "$STAGE_DIR/$PKG_NAME/bench/"
if [[ -d "$REPO_ROOT/bench/results" ]]; then
  cp -R "$REPO_ROOT/bench/results" "$STAGE_DIR/$PKG_NAME/bench/results"
fi
cp -p "$REPO_ROOT/scripts/verify_metal.sh" "$STAGE_DIR/$PKG_NAME/scripts/"
if [[ -f "$REPO_ROOT/scripts/build_ace_table.py" ]]; then
  cp -p "$REPO_ROOT/scripts/build_ace_table.py" "$STAGE_DIR/$PKG_NAME/scripts/"
fi
if [[ -d "$REPO_ROOT/macos_menubar" ]]; then
  mkdir -p "$STAGE_DIR/$PKG_NAME/macos_menubar"
  for f in StrataBar.swift build.sh README.md; do
    [[ -f "$REPO_ROOT/macos_menubar/$f" ]] && cp -p "$REPO_ROOT/macos_menubar/$f" "$STAGE_DIR/$PKG_NAME/macos_menubar/"
  done
fi

# Ensure no stray Python caches or local junk sneak into the release archive
find "$STAGE_DIR/$PKG_NAME" -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true
find "$STAGE_DIR/$PKG_NAME" -name ".DS_Store" -delete 2>/dev/null || true

mkdir -p "$OUT_DIR"
TAR_PATH="$OUT_DIR/${PKG_NAME}.tar.gz"
SHA_PATH="$OUT_DIR/${PKG_NAME}.sha256"

tar -C "$STAGE_DIR" -czf "$TAR_PATH" "$PKG_NAME"
(cd "$OUT_DIR" && shasum -a 256 "$(basename "$TAR_PATH")" > "$(basename "$SHA_PATH")")

ls -lh "$TAR_PATH" "$SHA_PATH"
cat "$SHA_PATH"
