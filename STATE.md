# STATE
start_time: 2026-12-19 01:08 +08 (T). Hard stop for experiments: 07:08 +08 (T+6h00).
updated: 02:41
phase: 4 (review) + D1 speed task in parallel

## Done (all merged into overnight and pushed)
- Phase 0: prereg (3bc37eb), uv project.
- Phase 1: docs/sources.md.
- Phase 2: models, 3 seeds, results/gates.json (db89fb8). G2 FAILS for real-data vqvae in all 3 seeds. Other gates pass.
- Phase 3: H1-H5 (8a451ad). results/exp_*.json, results/verdicts.json, docs/tables.md, figures/. Real data: AE only. Planted: V1, V2, V3, AE. Headline (V3-post + d_grad, real) INCONCLUSIVE. H2 NOT SUPPORTED for all. H3 SUPPORTED for d_grad, d_centroid fails as predicted. All ran on CPU.
- Video: video/ scaffold + gate scene + fill.py (bddca0c). Kokoro TTS works on CPU.

## Incident
`isolation: worktree` does not work. Every brief gives an explicit `git worktree add` under ~/projects/vq-vae-worktrees/. Shared checkout stays on overnight, merges only. Orchestrator state commits: worktree `orch` (branch chore/state).

## In progress (started 02:41)
- skeptic-audit, branch test/audit, worktree test-audit: docs/review.md, docs/invariants.md, tests/test_invariants.py (40 min box).
- builder-speed, branch chore/100x, worktree chore-100x: D1, scripts/bench_eval.py, docs/bench.md (75 min box).

## Next
1. Skeptic report: check docs/review.md. For each blocker or major in product code: builder fix on fix/<topic> with buglog line + property test, rerun affected results, rerun make_verdicts/make_tables/make_figures. Then merge test/audit.
2. Phase 5 (after fixes): scout writes docs/report.md (branch docs/report) from docs/tables.md + docs/sources.md + docs/review.md; builder-video (branch video/final) exports frames, runs video/fill.py, renders video/01-latent-nudges-explained.mp4 with Kokoro voice.
3. Merge chore/100x only if bench check passes (results equal within 1e-5).
4. Phase 6 at or before 07:08: D2 (chore/halve) if time, skeptic D3 count, MORNING_BRIEF.md, git worktree prune, `gh pr create` overnight -> main.
