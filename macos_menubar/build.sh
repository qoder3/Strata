#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
APP_DIR="$SCRIPT_DIR/StrataBar.app"
CONTENTS_DIR="$APP_DIR/Contents"
MACOS_DIR="$CONTENTS_DIR/MacOS"
RESOURCES_DIR="$CONTENTS_DIR/Resources"
INSTALL_APPS=0
LAUNCH=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --install) INSTALL_APPS=1; shift ;;
    --launch)  LAUNCH=1; shift ;;
    -h|--help)
      echo "Usage: $0 [--install] [--launch]"
      echo "  --install  Also copy StrataBar.app to /Applications/StrataBar.app"
      echo "  --launch   Open StrataBar.app right after building"
      exit 0
      ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done

rm -rf "$APP_DIR"
mkdir -p "$MACOS_DIR" "$RESOURCES_DIR"

swiftc -O -swift-version 5 -framework Cocoa \
  "$SCRIPT_DIR/StrataBar.swift" \
  -o "$MACOS_DIR/StrataBar"

cat <<EOF > "$CONTENTS_DIR/Info.plist"
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleExecutable</key>
  <string>StrataBar</string>
  <key>CFBundleIdentifier</key>
  <string>com.strata.menubar</string>
  <key>CFBundleName</key>
  <string>StrataBar</string>
  <key>CFBundlePackageType</key>
  <string>APPL</string>
  <key>CFBundleShortVersionString</key>
  <string>1.0.0</string>
  <key>CFBundleVersion</key>
  <string>1</string>
  <key>LSMinimumSystemVersion</key>
  <string>13.0</string>
  <key>LSUIElement</key>
  <true/>
  <key>StrataRepoRoot</key>
  <string>${REPO_ROOT}</string>
</dict>
</plist>
EOF

codesign --force --deep --sign - "$APP_DIR" >/dev/null 2>&1 || true
echo "Built: $APP_DIR"

TARGET_APP="$APP_DIR"
if [[ "$INSTALL_APPS" == "1" ]]; then
  rm -rf "/Applications/StrataBar.app"
  cp -R "$APP_DIR" "/Applications/StrataBar.app"
  codesign --force --deep --sign - "/Applications/StrataBar.app" >/dev/null 2>&1 || true
  TARGET_APP="/Applications/StrataBar.app"
  echo "Installed: $TARGET_APP"
fi

if [[ "$LAUNCH" == "1" ]]; then
  pkill -x StrataBar >/dev/null 2>&1 || true
  sleep 0.2
  open "$TARGET_APP"
  echo "Launched: $TARGET_APP"
fi
