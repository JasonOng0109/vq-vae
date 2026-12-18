# STATE
start_time: 2026-12-19 01:08 +08 (T). Hard stop for experiments: 07:08 +08 (T+6h00).
updated: 01:36
phase: 2 (seeds 1-2 training) + 3 (experiment code, CPU) in parallel

## Done (all merged into overnight and pushed)
- Phase 0: machine checks, docs/prereg.md (3bc37eb), uv project.
- Phase 1: docs/sources.md (f34dfb8). Kermany 2018 abstract only.
- Phase 2, seed 0: data, models, results/gates.json (1b571cf). G1 pass. G2 FAILS for real-data vqvae (agreement 0.886, AUC gap 0.035). G2 passes for ae and planted models. G3, G4 pass.
- Video scaffold: video/ (script, scenes 1-4, build.py, Kokoro TTS on CPU). Optional uv group `video`.

## Incident
`isolation: worktree` does not work. 5 subagent commits landed on overnight without a merge (kept; tests pass). Every brief must now give an explicit `git worktree add` under ~/projects/vq-vae-worktrees/. The shared checkout stays on overnight, orchestrator merges only. Orchestrator state commits: worktree `orch` (branch chore/state).

## In progress
- builder-models, branch feat/models, worktree feat-models: trains seeds 1 and 2 on MPS, then updates results/gates.json. Final report pending.
- builder-exp, branch exp/hypotheses, worktree exp-hypotheses: H1-H5 code on CPU. Needs the message "MPS is free" before any MPS run.

## Next
1. When builder-models reports: check results/gates.json, test, merge feat/models, then SendMessage builder-exp "MPS is free" with the gate values of seeds 1-2.
2. Failed-gate rule is in docs/decisions.md (01:33): per-seed gates; headline H1/H3/H5 INCONCLUSIVE unless 2 of 3 seeds pass G2.
3. When builder-exp reports: check numbers against results/*.json, test, merge exp/hypotheses.
4. Phase 4: skeptic audits overnight (D4 invariants, D3 buglog count, recompute 2 numbers). Brief must include the worktree rule.
5. Phase 5: scout writes docs/report.md from docs/tables.md; builder-video fills scenes 5-8 (needs gate + INCONCLUSIVE lines in script). D1 speed task after Phase 3 if time.
6. Phase 6 at or before 07:08: MORNING_BRIEF.md, worktree prune, PR overnight -> main with gh.
