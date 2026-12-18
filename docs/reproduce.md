# Reproduction and D2 (delete) check

Branch `chore/halve`. Output below is copied from the commands. Comparison rule: max absolute difference over all numeric leaves of each JSON file; the keys `git`, `seconds`, `seconds_total` and `device` are ignored; any other non-numeric or structural difference is counted. The comparison script was a scratch file outside the repo (it is not in `scripts/`, so that the D2 count stays honest); its rule is the one in this paragraph.

## 1. Full `scripts/reproduce.sh` on the unmodified tree

Tree: detached worktree at origin/overnight 90f13af. Command: `bash scripts/reproduce.sh cpu` (JOBS=4). Start 04:50:13 local time. Other CPU jobs of this task ran at the same time with `nice -n 10` (load average 8 to 30).

The committed script does not run `run_supplement.py` or `make_report.py`. Thus `results/supp_*.json`, `results/gates.json` and `docs/report.md` were not rewritten by this run; their comparison below is trivially 0. `make_figures.py` does make the supplementary figures from the committed `results/supp_*.json`.

Log:
```
AE 251.3 s
wrote /Users/jason/projects/vq-vae-worktrees/reproduce-run/results/exp_pneumonia_seed0.json 251.5 s
V1-requant 744.9 s
V2-bypass 723.4 s
V3-post 730.9 s
AE 731.1 s
wrote /Users/jason/projects/vq-vae-worktrees/reproduce-run/results/exp_planted_seed0.json 770.7 s
AE 507.1 s
wrote /Users/jason/projects/vq-vae-worktrees/reproduce-run/results/exp_pneumonia_seed1.json 507.5 s
V1-requant 652.9 s
V2-bypass 644.1 s
V3-post 644.7 s
AE 644.7 s
wrote /Users/jason/projects/vq-vae-worktrees/reproduce-run/results/exp_planted_seed1.json 672.5 s
AE 427.5 s
wrote /Users/jason/projects/vq-vae-worktrees/reproduce-run/results/exp_pneumonia_seed2.json 427.8 s
V1-requant 388.6 s
V2-bypass 378.2 s
V3-post 379.6 s
AE 376.9 s
wrote /Users/jason/projects/vq-vae-worktrees/reproduce-run/results/exp_planted_seed2.json 400.4 s
wrote results/verdicts.json 252 rows; headline {'H1': 'INCONCLUSIVE', 'H3': 'INCONCLUSIVE', 'H5': 'INCONCLUSIVE'} predictions held (H3 verdicts for d_centroid: {'NOT SUPPORTED': 12, 'SUPPORTED': 0, 'INCONCLUSIVE': 12}; INCONCLUSIVE rows do not count) wrong
wrote docs/tables.md
wrote 45 figures
wrote 45 figures
wrote 45 figures
reproduce.sh: seeds [0 1 2], device cpu, 3305 s
EXIT 0
```

Comparison, run results/ against the committed results/ (git show 90f13af):
```
data.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
exp_planted_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
exp_planted_seed1.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
exp_planted_seed2.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
exp_pneumonia_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
exp_pneumonia_seed1.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
exp_pneumonia_seed2.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
gates.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_planted_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_planted_seed1.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_planted_seed2.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_pneumonia_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_pneumonia_seed1.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_pneumonia_seed2.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
verdicts.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
overall max |a - b| = 0
```

Files that changed in the run worktree (`git status --short`, `git diff --stat -- figures`):
```
 M docs/tables.md
 M figures/manifest.json
 M results/data.json
 M results/exp_planted_seed0.json
 M results/exp_planted_seed1.json
 M results/exp_planted_seed2.json
 M results/exp_pneumonia_seed0.json
 M results/exp_pneumonia_seed1.json
 M results/exp_pneumonia_seed2.json
 M results/verdicts.json
 1 file changed, 45 insertions(+), 45 deletions(-)
```
The 45 figure PNG files are byte-identical. `figures/manifest.json` and `docs/tables.md` differ only in git hashes and run seconds. In the JSON files only `git` and `seconds` fields changed.

## 2. D2: lines removed from `src/` and `scripts/`

```
$ git diff --shortstat origin/overnight -- src scripts   # origin/overnight = 80651d6
 5 files changed, 30 insertions(+), 107 deletions(-)
$ git ls-tree -r --name-only origin/overnight src scripts | while read f; do git show origin/overnight:$f; done | wc -l   # baseline
    2503
$ git ls-files src scripts | xargs wc -l | tail -1   # final
    2426 total
```
Fraction removed: (2503 - 2426) / 2503 = 0.031

The `scripts/reproduce.sh` change (+18 -2 lines: supplement and report steps, a separate commit) is in this count; without it the net cut is 93 lines (3.7%). The target of one half was not reached. Changes:

- `scripts/patch_wilcoxon_p.py` removed (one-off; it patched the p values at 04:48). Its 3 tests removed; the remaining merge test moved to `tests/test_merge_supplement.py`. The `--rerun-out` flag of `run_supplement.py` removed (only that script used it).
- `run_supplement.py` loads data and models through `run_experiments.inputs` (same calls, same RNG order).
- `check_gates.py` uses `nudge.batched` (batch 256) and not its own copy.
- `run_experiments.py`: one unused import removed.

What blocked more:

- No function in `src/` or `scripts/` is unused (each name has a caller; ruff F checks pass). The code is dense; comments and docstrings were not cut.
- `scripts/bench_eval.py` (126 lines) is the check command of task D1 in the guide and makes `docs/bench.md`.
- `nudge.find_steps` (old search) is used by `make_figures.py`, `run_supplement.py`, `video/export_frames.py` and is the reference of `tests/test_fast_search.py`.
- The train code (`src/vqx/train.py`, `scripts/train_*.py`) is read by the G4 static check; a change can only be checked by a new training run.
- `merge_supplement.py` and `run_supplement.py --variants` are now used by `reproduce.sh`.

## 3. Invariant on the cut code

A second full `reproduce.sh` run on the cut code did not fit before 06:15. The cut code was run on these units, in this worktree, outputs to the scratchpad (CPU):

- `run_experiments.py --dataset pneumonia --seed 0` (started with 2 torch threads through a runpy wrapper; CPU results do not depend on the thread count, tests/test_fast_search.py), and `--dataset planted --seed 0 --jobs 4 --threads 1`. Both also rewrite `results/data.json`.
- `run_supplement.py --dataset pneumonia --seed 0 --threads 2`; `run_supplement.py --dataset planted --seed 0 --threads 2 --variants V` for each variant, joined by `merge_supplement.py` (the same steps as the new `reproduce.sh` lines).
- `check_gates.py --seeds 0 1 2`, `make_verdicts.py`, `make_tables.py`, `make_report.py` on the committed results.

```
exp_pneumonia_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
exp_planted_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
data.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_pneumonia_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
supp_planted_seed0.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
verdicts.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
overall max |a - b| = 0
gates_committed.json: max |a - b| = 0 at None; non-numeric/structural mismatches: 0
overall max |a - b| = 0
```

`make_tables.py` and `make_report.py` on the cut code gave `docs/tables.md` and `docs/report.md` byte-identical to the committed files (`git diff --stat` empty). `make_figures.py` was not run on the cut code; its code did not change.

Tests on the final tree:
```
$ uv run pytest -q
121 passed, 3 xfailed in 26.91s
```
