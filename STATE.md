# STATE
start_time: 2026-12-19 01:08 +08 (T). Hard stop for experiments: 07:08 +08 (T+6h00).
phase: 1 + 2 (in parallel)
done: bootstrap; Phase 0 (machine checks, docs/prereg.md merged at 3bc37eb, uv project merged at c84e465)
in_progress (subagents started 01:20):
- scout `docs/sources` -> docs/sources.md (40 min box)
- builder `feat/models` -> data, f, VQ-VAE, AE, planted models, results/gates.json (90 min box, owns MPS)
- builder `video/scaffold` -> video/script.md, scene scaffold, voice probe (75 min box, CPU only)
next:
1. When a branch reports: check the report against the files, run `uv run pytest -q` on the branch, then `git merge --no-ff` into overnight and push.
2. After feat/models is merged and gates are read from results/gates.json: start builder `exp/hypotheses` (H1-H5, scripts/run_*.py, results/*.json, figures/, scripts/make_tables.py). If a gate fails, stop the experiments that depend on it.
3. Then Phase 4 skeptic (branch to audit: overnight), Phase 5 scout report + builder video, Phase 6 wrap-up.

## Machine (Phase 0 checks)
- RAM 16 GB (hw.memsize 17179869184). Disk free 100 GB.
- System python 3.14.3; project pins 3.12 through uv.
- uv 0.9.24, ffmpeg, latex (/Library/TeX/texbin), gh (logged in) are all present.
- $VQX_ARTIFACTS = ~/projects/vq-vae-artifacts, 0 B used at start.
