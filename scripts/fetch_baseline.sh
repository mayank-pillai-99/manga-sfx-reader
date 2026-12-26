#!/usr/bin/env bash
# Fetch the COO authors' code and released checkpoints (about 3.2 GB) into data/baseline.
# MTSv3 code is CC BY-NC 4.0, so it is downloaded, never copied into this repo.
set -euo pipefail
COMMIT=d8028f015b8ce99a4dd798427342f97087529357
DEST="$(cd "$(dirname "$0")/.." && pwd)/data/baseline"
mkdir -p "$DEST/weights"
if [ ! -d "$DEST/coo" ]; then
  git clone -q --filter=blob:limit=2m https://github.com/ku21fan/COO-Comic-Onomatopoeia.git "$DEST/coo"
  git -C "$DEST/coo" checkout -q "$COMMIT"
fi
get() {
  [ -f "$DEST/weights/$1" ] && return
  # resume, and retry if the transfer stalls
  curl -fsSL -C - --speed-limit 10000 --speed-time 20 --retry 10 --retry-all-errors -o "$DEST/weights/$1.part" "https://www.dropbox.com/$2?dl=1"
  mv "$DEST/weights/$1.part" "$DEST/weights/$1"
}
get MTSv3.pth s/u0rnep52nshfukx/MTSv3.pth &
get TRBA_2D.pth s/bifm6a2rktl6s60/TRBA_Rot%2BSAR%2BHardROIhalf%2B2D.pth &
get M4C-COO_default.ckpt s/9gzglorqt0muu5h/M4C-COO_default.ckpt &
get model_300.bin s/c0nzo2lgcm2epo1/model_300.bin &
wait
cd "$DEST/weights" && shasum -a 256 MTSv3.pth TRBA_2D.pth M4C-COO_default.ckpt model_300.bin
