#!/usr/bin/env bash
# Everything Phase 2 needs, in order. About 40 minutes on an M3 Pro.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=data/baseline/.venv/bin/python
$PY baseline/run.py read --regions truth
$PY baseline/run.py read --regions truth --label-rotation
$PY baseline/run.py detect
$PY baseline/run.py read --regions detected
$PY baseline/run.py link --regions truth --texts truth
$PY baseline/run.py link --regions truth --texts read
$PY baseline/run.py link --regions detected --texts read
