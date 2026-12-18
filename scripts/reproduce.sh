#!/usr/bin/env bash
# Rerun all experiments from saved checkpoints and rewrite results/*.json (except gates.json),
# docs/tables.md and figures/. Usage: scripts/reproduce.sh [device]   (default: cpu)
# JOBS (default 4): variants in parallel CPU processes; the results do not change (docs/bench.md).
set -euo pipefail
cd "$(dirname "$0")/.."
export VQX_ARTIFACTS="${VQX_ARTIFACTS:-$HOME/projects/vq-vae-artifacts}"
DEV="${1:-cpu}"
JOBS="${JOBS:-4}"
START=$(date +%s)
SEEDS=$(uv run python -c "import json; print(' '.join(sorted(json.load(open('results/gates.json'))['seeds'])))")
for s in $SEEDS; do
  for ds in pneumonia planted; do
    uv run python scripts/run_experiments.py --dataset "$ds" --seed "$s" --device "$DEV" --jobs "$JOBS"
  done
done
uv run python scripts/make_verdicts.py
uv run python scripts/make_tables.py
for s in $SEEDS; do uv run python scripts/make_figures.py --seed "$s" --device "$DEV"; done
echo "reproduce.sh: seeds [$SEEDS], device $DEV, $(( $(date +%s) - START )) s"
