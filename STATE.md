# STATE
start_time: 2026-12-19 01:08 +08 (T). Hard stop for experiments: 07:08 +08 (T+6h00).
updated: 03:45
phase: 5 (report + video) while fix/audit finishes the supplement

## Done (all merged into overnight and pushed)
- Phases 0-3 (see git log). G2 FAILS for real-data vqvae, 3 of 3 seeds. Headline INCONCLUSIVE. H2 NOT SUPPORTED everywhere.
- Phase 4: docs/review.md, docs/invariants.md, tests/test_invariants.py. No blocker, 3 majors (reading of results). Decisions at 02:5x in docs/decisions.md.
- D1: chore/100x merged (6f70934). Real factor 2.02x on CPU, max result difference 0 (docs/bench.md). reproduce.sh was only partly run (2 of 6 jobs, equal).

## In progress
- builder-fix, branch fix/audit, worktree fix-audit: Wilcoxon float64 fix, results/supp_*.json (not pre-registered), supplementary tables + figures. Box extended to 04:25. Must merge origin/overnight before its final report.
- scout-report, branch docs/report, worktree docs-report: docs/report.template.md, scripts/make_report.py, docs/report.md (70 min from 03:45). Waits for my message "fix/audit is merged" for the supplementary section and p values.
- builder-video, branch video/final, worktree video-scaffold: final mp4 with Kokoro voice (hard stop 05:10). Waits for the same message for the snap-back scene (fallback at 04:40).

## Next
1. builder-fix reports -> check that only p values changed in results/exp_*.json, pytest, merge fix/audit, then SendMessage scout-report and builder-video: "fix/audit is merged".
2. Merge docs/report and video/final after checks (read report.md; view video frames).
3. Phase 6 (start by 06:00 at the latest; experiments must stop at 07:08): D2 chore/halve only if time; MORNING_BRIEF.md (guide section 9); `git worktree prune`; list worktrees; disk use (du -sh ~/projects/vq-vae-artifacts); `gh pr create --base main --head overnight`.
