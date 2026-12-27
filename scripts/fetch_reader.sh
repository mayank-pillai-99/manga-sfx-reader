#!/usr/bin/env bash
# Fetch the released manga-ocr weights (Apache-2.0, 444 MB) that reader/train.py starts from, at a pinned revision.
set -euo pipefail
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/reader/manga-ocr-base"
URL=https://huggingface.co/kha-white/manga-ocr-base/resolve/aa6573bd10b0d446cbf622e29c3e084914df9741
mkdir -p "$DEST" && cd "$DEST"
for file in config.json vocab.txt pytorch_model.bin; do
  [ -f "$file" ] && continue
  curl -fsSL -C - --speed-limit 10000 --speed-time 20 --retry 10 --retry-all-errors -o "$file.part" "$URL/$file"
  mv "$file.part" "$file"
done
shasum -a 256 -c <<'SUMS'
8c0e395de8fa699daaac21aee33a4ba9bd1309cfbff03147813d2a025f39f349  config.json
344fbb6b8bf18c57839e924e2c9365434697e0227fac00b88bb4899b78aa594d  vocab.txt
c63e0bb5b3ff798c5991de18a8e0956c7ee6d1563aca6729029815eda6f5c2eb  pytorch_model.bin
SUMS
