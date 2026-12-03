#!/usr/bin/env bash
# Download Silero VAD ONNX (MIT licence); pin SHA-256 in models/README.md on first run.
set -euo pipefail
cd "$(dirname "$0")/.."
URL="https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx"
OUT="models/silero_vad.onnx"
README="models/README.md"
mkdir -p models
curl -fsSL "$URL" -o "$OUT.tmp"
SHA=$(sha256sum "$OUT.tmp" | cut -d' ' -f1)
echo "silero_vad.onnx sha256: $SHA"
PINNED=$(grep -oP '^SHA256: \K[0-9a-f]{64}' "$README" 2>/dev/null || true)
if [ -z "$PINNED" ]; then
  printf '\nSHA256: %s\n' "$SHA" >> "$README"
  echo "pinned hash in $README"
elif [ "$PINNED" != "$SHA" ]; then
  rm -f "$OUT.tmp"
  echo "SHA-256 mismatch: expected $PINNED got $SHA" >&2
  exit 1
fi
mv "$OUT.tmp" "$OUT"
