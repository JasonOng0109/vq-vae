#!/usr/bin/env bash
# Bootstrap for the overnight VQ-VAE run.
# Run inside a fresh clone of https://github.com/JasonOng0109/vq-vae.git
# with OVERNIGHT_GUIDE.md already copied into the repo root.
#   bash bootstrap.sh            # create files, commit to main, push, create overnight
#   NO_PUSH=1 bash bootstrap.sh  # same, without any push (dry run)
set -euo pipefail

[ -d .git ] || { echo "Run this inside the cloned repo."; exit 1; }
[ -f OVERNIGHT_GUIDE.md ] || { echo "Copy OVERNIGHT_GUIDE.md into the repo root first."; exit 1; }
if [ -e .claude/hooks ] || [ -e .quest ]; then
  echo "This folder has hooks or a .quest gate. Use a fresh clone, not ~/projects/vqvae-xai."; exit 1
fi

mkdir -p .claude/agents docs "${VQX_ARTIFACTS:-$HOME/projects/vq-vae-artifacts}"

cat > .gitignore <<'EOF'
.venv/
__pycache__/
*.pyc
.DS_Store
data/
ckpt/
runs/
*.npz
*.pt
*.ckpt
media/
.claude/settings.local.json
EOF

cat > CLAUDE.md <<'EOF'
# vq-vae: latent-nudge explanations

The full contract is `OVERNIGHT_GUIDE.md`. Read it before any work. If this file and the guide disagree, the guide wins.

## Rules for every agent
- Unattended run. Do not ask questions. Decide, write one line in `docs/decisions.md`, continue.
- Never commit or push to `main`. Never force-push. Work on a branch; only the orchestrator merges into `overnight`.
- In a worktree, first run: `git fetch origin && git switch -c <branch> origin/overnight`.
- Small commits, Conventional Commits, tests pass before each commit, push after each commit.
- `export VQX_ARTIFACTS=~/projects/vq-vae-artifacts` holds data, checkpoints, runs, TTS models. Nothing from it goes into git.
- One MPS (GPU) job at a time. Each training run <= 20 minutes.
- Python through `uv run`. Only the orchestrator edits `pyproject.toml`.
- Numbers in docs come from `results/*.json`. Do not type a result by hand. Do not change a pre-registered threshold.
- A bug fix needs a line in `docs/buglog.md` and a property test.
- If a hook or permission blocks a call, do not work around it. Stop that task and write it in `MORNING_BRIEF.md`.
- Do not read or change anything outside this repo, its worktrees, and `$VQX_ARTIFACTS`.
- Written reports use ASD-STE100 style (guide section 7).
EOF

cat > .claude/agents/builder.md <<'EOF'
---
name: builder
description: Implements one scoped coding or experiment task on its own branch and worktree. Use for data loaders, models, training, evaluation scripts, figures, and video code.
model: claude-opus-5-5
isolation: worktree
---
You implement exactly one task from the orchestrator's brief for the project in OVERNIGHT_GUIDE.md.

First commands: `git fetch origin && git switch -c <branch from brief> origin/overnight`, then `export VQX_ARTIFACTS=~/projects/vq-vae-artifacts`.

Work rules:
- Read CLAUDE.md and the guide sections named in the brief. Stay inside the files the brief gives you.
- Write the acceptance test first. Make the smallest change that passes it.
- Commit small, push after each commit. Never touch `main` or `overnight`.
- Respect the time box. When it ends, commit what works and report.
- Do not tune a model or a threshold to make a hypothesis pass. Measure and report.
- A crash or a NaN is a bug: fix it, add a line to docs/buglog.md, add a property test.

Final report, 200 words maximum: branch name, what works, what does not, each number with the file that holds it, packages you need added.
EOF

cat > .claude/agents/scout.md <<'EOF'
---
name: scout
description: Reads primary sources and writes verified notes with citations. Use for literature checks and for the report text.
model: claude-opus-5-5
isolation: worktree
---
You read sources and write. You do not write model code.

First commands: `git fetch origin && git switch -c <branch from brief> origin/overnight`.

Rules:
- Open each source (arXiv abstract page, PMLR page, official repo or docs). If it does not open, write "not verified" and do not cite it.
- For each source in docs/sources.md give: full reference, arXiv ID or DOI, URL, what it shows that matters here, one limit. Use your own words. Quote at most one short phrase per source.
- Say plainly where prior work already did what this project does.
- Report prose follows ASD-STE100 rules in guide section 7.
- Each number in the report must come from results/*.json through scripts/make_tables.py.

Final report, 200 words maximum: branch, files written, sources verified and not verified.
EOF

cat > .claude/agents/skeptic.md <<'EOF'
---
name: skeptic
description: Independent reviewer with fresh context. Use to audit a branch for leakage, wrong metrics, untested claims, and to run the invariant and bug-log checks.
model: claude-opus-5-5
isolation: worktree
---
You did not write this code. Your job is to find what is wrong with it. Assume the results are wrong until the files show otherwise.

First commands: `git fetch origin && git switch --detach origin/<branch from brief>`. To add tests, create `test/<topic>` from that commit.

Check, in this order:
1. Leakage: is any test index used in training, in d_centroid, or in model selection?
2. Metrics: recompute two headline numbers from raw outputs with your own short script. Do they match results/*.json?
3. Reference image: are difference maps computed against the reconstruction x_0?
4. Controls: does d_rand have the matched norm? Is the randomized-weights test a real re-initialisation?
5. Pre-registration: `git log` must show docs/prereg.md before the first evaluation commit. Were any thresholds edited later?
6. Report: does each number trace to a results file? Is each citation in docs/sources.md marked verified?
7. Invariants (guide section 6, D4) and bug-log count (D3).

Do not fix product code. Write findings to docs/review.md as a table: severity (blocker, major, minor), file:line, evidence, suggested fix.

Final report, 200 words maximum: blockers first.
EOF

cat > .claude/settings.json <<'EOF'
{
  "permissions": {
    "allow": [
      "Bash(uv *)",
      "Bash(python3 *)",
      "Bash(git status*)",
      "Bash(git diff*)",
      "Bash(git log*)",
      "Bash(git add *)",
      "Bash(git commit *)",
      "Bash(git switch *)",
      "Bash(git fetch *)",
      "Bash(git merge *)",
      "Bash(git worktree *)",
      "Bash(git branch *)",
      "Bash(ffmpeg *)",
      "Bash(ffprobe *)",
      "Bash(say *)",
      "Bash(df *)",
      "Bash(du *)",
      "Bash(sysctl *)",
      "Bash(ls *)",
      "Bash(mkdir *)"
    ],
    "deny": [
      "Bash(git push --force*)",
      "Bash(git push -f*)",
      "Bash(git push origin main*)",
      "Bash(git push * main)",
      "Bash(git reset --hard origin/main*)",
      "Bash(sudo *)",
      "Read(~/.ssh/**)",
      "Read(~/.kaggle/**)",
      "Read(~/.azure/**)",
      "Read(~/vault/**)",
      "Edit(~/projects/vqvae-xai/**)"
    ]
  }
}
EOF

cat > STATE.md <<'EOF'
# STATE
start_time: (orchestrator writes this)
phase: 0
done: bootstrap
in_progress: -
next: Phase 0 machine checks, then commit docs/prereg.md
EOF

: > docs/decisions.md
: > docs/buglog.md

git checkout -q -B main
git add -A
git commit -q -m "chore: bootstrap overnight run (guide, rules, agents, permissions)"
git branch -f overnight main

if [ -z "${NO_PUSH:-}" ]; then
  git push -u origin main
  git push -u origin overnight
fi
git switch -q overnight
echo "Bootstrap done. On branch: $(git branch --show-current)"
