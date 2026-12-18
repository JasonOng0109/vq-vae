#!/usr/bin/env bash
# Rerun all experiments and the supplementary analysis from saved checkpoints and rewrite results/*.json
# (except gates.json), docs/tables.md, figures/ and docs/report.md. Usage: scripts/reproduce.sh [device]   (default: cpu)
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
# Supplementary analysis (not pre-registered): one process per variant (in parallel on CPU), joined by merge_supplement.py.
TMP=$(mktemp -d)
for s in $SEEDS; do
  for ds in pneumonia planted; do
    pids=()
    for v in V1-requant V2-bypass V3-post AE; do
      uv run python scripts/run_supplement.py --dataset "$ds" --seed "$s" --device "$DEV" --threads 2 --variants "$v" --out "$TMP/$v.json" &
      pids+=($!)
      if [ "$DEV" != cpu ]; then wait "$!"; fi  # one MPS job at a time
    done
    for p in "${pids[@]}"; do wait "$p"; done
    uv run python scripts/merge_supplement.py "results/supp_${ds}_seed$s.json" "$TMP"/*.json
    rm "$TMP"/*.json
  done
done
uv run python scripts/make_verdicts.py
uv run python scripts/make_tables.py
for s in $SEEDS; do uv run python scripts/make_figures.py --seed "$s" --device "$DEV"; done
uv run python scripts/make_report.py
echo "reproduce.sh: seeds [$SEEDS], device $DEV, $(( $(date +%s) - START )) s"
