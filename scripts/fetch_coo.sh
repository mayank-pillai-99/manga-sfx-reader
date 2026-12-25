#!/usr/bin/env bash
# Fetch the COO annotations (CC BY 4.0) at a pinned commit. No Manga109 images are downloaded.
set -euo pipefail
COMMIT=d8028f015b8ce99a4dd798427342f97087529357
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/coo"
if [ -d "$DEST/annotations" ]; then echo "already present: $DEST"; exit 0; fi
TMP="$(mktemp -d)"
curl -fsSL "https://codeload.github.com/ku21fan/COO-Comic-Onomatopoeia/tar.gz/$COMMIT" \
  | tar -xz -C "$TMP" --strip-components=1 \
      "COO-Comic-Onomatopoeia-$COMMIT/COO-data/annotations" \
      "COO-Comic-Onomatopoeia-$COMMIT/COO-data/books_train.txt" \
      "COO-Comic-Onomatopoeia-$COMMIT/COO-data/books_val.txt" \
      "COO-Comic-Onomatopoeia-$COMMIT/COO-data/books_test.txt"
mkdir -p "$DEST"
mv "$TMP"/COO-data/* "$DEST"/
echo "COO annotations at $DEST"
