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
