# Overnight run: latent-nudge explanations with a VQ-VAE

Repo: https://github.com/JasonOng0109/vq-vae.git
Orchestrator: Fable 5.2. Workers: Opus 5.5 subagents (`.claude/agents/`).
Machine: one M2 Pro MacBook, about 100 GB free disk, no other compute.

This file is the contract for the run. `CLAUDE.md` holds the short rules. If the two disagree, this file wins.

---

## 0. Decisions already made (do not reopen tonight)

| Topic | Decision | Reason |
|---|---|---|
| Dataset | PneumoniaMNIST from MedMNIST+, 64x64, grayscale, binary | Small download, binary label matches the idea, chest X-ray has direct prior art (Latent Shift). |
| Stretch dataset | DermaMNIST 64x64, only if all gates pass before T+4h | Colour, 7 classes, harder. |
| Brain images | Not tonight | No small 2D brain set in MedMNIST; BraTS is 3D and tens of GB. |
| What is explained | A frozen classifier `f` | Without `f`, the method describes the data, not a prediction. |
| Nudge direction | Gradient of `f` through the decoder (Latent Shift), compared with the class-centroid direction and a random direction | The centroid direction is Jason's idea. It is tested, not assumed. |
| Claim level | "Empirical test", not "proof" | One night on a 64x64 benchmark cannot prove clinical use. |
| Where code runs | Fresh clone at `~/projects/vq-vae` | `~/projects/vqvae-xai` has a quest-gate hook that blocks edits to `src/`. Do not touch that folder. |
| Merge policy | Feature branches merge into `overnight`. Nothing merges into `main`. | Jason reviews one pull request in the morning. |
| Disk budget | 10 GB total, in `~/projects/vq-vae-artifacts` | Keeps data and checkpoints out of git and shared by all worktrees. |

## 1. The method, stated exactly

Parts:

- `f`: a small CNN classifier. Input image, output P(pneumonia). Trained once, then frozen.
- `E`, `Q`, `D`: VQ-VAE encoder, quantizer (codebook), decoder. Trained on images only. Labels are not used.
- Baseline `AE`: the same encoder and decoder with no quantizer.

For one test image `x`:

1. `z = E(x)`. The latent is a grid of vectors (for example 16x16xC). It is not a 2-D point. A 2-D plot of clusters is a projection (PCA or UMAP) for display only.
2. Pick a direction `d` in latent space:
   - `d_grad = d f(D(z)) / d z` (Latent Shift).
   - `d_centroid = mean(z | positive) - mean(z | negative)`, the line that joins the two class centres. This is the direction to move along. It is not perpendicular to that line.
   - `d_rand`: random direction with the same norm (control).
3. `z_lambda = z + lambda * d` for a range of `lambda`, negative and positive.
4. `x_lambda = D(z_lambda)`. Record `f(x_lambda)`.
5. Explanation = the sequence of `x_lambda` and the difference map `|x_lambda - x_0|`, where `x_0 = D(z)`. Use the reconstruction `x_0` as reference, not the original `x`. Otherwise the map shows reconstruction error.

The VQ problem. A codebook makes the latent discrete. A small nudge that is quantized again snaps back to the same code, so the image does not change. A large nudge jumps to a different code. Test these variants:

- `V1-requant`: nudge `z_e`, quantize, decode. Expected result: staircase or no change.
- `V2-bypass`: nudge `z_e`, decode with no quantizer.
- `V3-post`: nudge `z_q` after the quantizer, decode with no second quantization.
- `V4-swap` (stretch): replace the k codes with the largest effect on `f`. This is the token-level explanation that only a VQ model can give.
- `AE`: the same nudge on the baseline autoencoder.

Prior art that the report must cite after it reads the sources:

- Cohen et al. 2021, "Gifsplanation via Latent Shift", MIDL 2021, arXiv:2102.09475. Code: github.com/mlmed/gifsplanation. Also in `torchxrayvision`.
- Cohen et al. 2025, "Explaining 3D Computed Tomography Classifiers with Counterfactuals", arXiv:2502.07156 (VQ-GAN latent, Latent Shift in 3D).
- Adebayo et al. 2018, "Sanity Checks for Saliency Maps".
- van den Oord et al. 2017, "Neural Discrete Representation Learning" (VQ-VAE).
- Yang et al. 2023, MedMNIST v2, Scientific Data; and the source paper of PneumoniaMNIST named on medmnist.com.

So the basic idea is not new. The open questions for tonight are: does quantization help or hurt the nudge, and does the centroid direction explain the classifier at all.

## 2. Pre-registration (commit before any evaluation code runs)

Write `docs/prereg.md` from this section and commit it first. The git history must show that the criteria came before the results. Do not change a threshold after a result is known. If a threshold was a bad choice, say so in the report and keep it.

Gates (if a gate fails, stop the experiments that depend on it and report):

- G1 classifier: test AUC >= 0.90 on PneumoniaMNIST.
- G2 fidelity: `f(x)` and `f(D(E(x)))` agree on >= 90% of test images, and AUC on reconstructions is within 0.03 of AUC on originals.
- G3 codebook: perplexity > 25% of codebook size (no collapse).
- G4 leakage: the test split is never used to train `f`, the VQ-VAE, the AE, or to compute `d_centroid`.

Hypotheses:

| ID | Statement | Metric | Pass |
|---|---|---|---|
| H1 effect | `d_grad` changes `f` more than `d_rand` at the same pixel change | Flip rate of correctly classified test images at matched L2(`x_lambda - x_0`); paired Wilcoxon on delta-p | Flip >= 50% for `d_grad`, <= 10% for `d_rand`, p < 0.01 |
| H2 localisation | On data with a planted feature, the difference map finds the feature | Fraction of `|x_lambda - x_0|` mass inside the planted mask; compare with vanilla gradient and Integrated Gradients | Mass >= 0.5 (mask is about 1% of the image) and better than `d_rand` |
| H3 sanity | The explanation depends on the classifier | Spearman correlation between maps from trained `f` and from `f` with random weights | Median < 0.3 |
| H4 quantizer | Report V1, V2, V3, AE on H1 to H3 and on monotonicity of `f(x_lambda)` in `lambda` | Table | No pass mark. Describe. |
| H5 plausibility | Nudged images stay near the data | `L2(D(E(x_lambda)) - x_lambda)` against the same value for real test images | Within 2x of real images at the flip point |

Predicted before the run: `d_centroid` fails H3, because it does not use `f`. `V1-requant` gives piecewise-constant paths. Record if these predictions are wrong.

Planted-feature data for H2: take only "normal" images. For half of them, add a 6x6 patch of +0.5 intensity at a fixed position and label them positive. The patch is then the only class signal, and its mask is the ground truth. Train a separate `f_syn` and a separate VQ-VAE on this data.

Statistics: 3 seeds if time allows, 1 seed otherwise (say which). Bootstrap 95% intervals over test images. Report all variants, not the best one.

Verdict per hypothesis: SUPPORTED, NOT SUPPORTED, or INCONCLUSIVE. A negative result is a valid result. Do not tune until it passes.

Limits to state in the report: 64x64 images; paediatric chest X-rays from one source; no lesion masks on the real data, so localisation on real images is qualitative only; no clinician looked at the outputs; not for clinical use.

## 3. Phases and time boxes

T = start time. Write the real start time into `STATE.md`. At T+6h00 stop all experiments and go to Phase 6, whatever the state.

| Phase | Box | Work | Runs in parallel with |
|---|---|---|---|
| 0 Setup | 20 min | Check machine (`sysctl hw.memsize`, `df -h ~`, `python3 -V`, `which uv ffmpeg latex gh`). `uv` project, deps, `pytest` skeleton, CI-free. Commit `docs/prereg.md`. | - |
| 1 Sources | 40 min | `scout` reads the papers in section 1 and writes `docs/sources.md`. | Phase 2 |
| 2 Models | 90 min | Data loader, `f`, VQ-VAE, AE. Each training run <= 20 min on MPS. Check G1 to G4. | Phase 1, video scaffold |
| 3 Experiments | 100 min | H1 to H5 on real data and planted data. Results to `results/*.json`. Figures to `figures/`. | Video scaffold |
| 4 Review | 30 min | `skeptic` (fresh context) audits code, leakage, and every number. | - |
| 5 Report + video | 80 min | `docs/report.md` in STE. Video from real figures. | Report and video in parallel |
| 6 Wrap-up | 30 min | Delusional pass (section 6) if time. `MORNING_BRIEF.md`. Push. Open PR `overnight` -> `main` if `gh` works. | - |

GPU rule: one training or evaluation job on MPS at a time. The orchestrator runs GPU subagents one after the other. Literature, tests, report, and video work can run beside one GPU job. At most 3 subagents at once.

Training defaults (change only with a line in `docs/decisions.md`): batch 128, Adam, `PYTORCH_ENABLE_MPS_FALLBACK=1`, codebook 256 x 64-d, latent grid 16x16, EMA codebook updates, fixed seeds, checkpoints in `$VQX_ARTIFACTS/ckpt`.

## 4. Orchestrator rules (Fable 5.2)

1. You plan, delegate, check, and merge. You do not write model code yourself. Keep your context small.
2. One subagent, one task, one branch. Give each a brief with: goal, files it owns, acceptance test, time box, branch name, and "report in <= 200 words: what works, what does not, numbers with file paths".
3. Do not ask Jason questions. He is asleep. Take the most reasonable option, write one line in `docs/decisions.md`, continue.
4. Stop and write to `MORNING_BRIEF.md` instead of acting when: a step needs a password or payment, a hook blocks a tool call, a download is larger than 2 GB, or disk use passes 10 GB.
5. Update `STATE.md` after each phase: done, in progress, next command. A new session must be able to continue from `STATE.md` alone (usage limits can stop a session).
6. Check each subagent report against the files. A claim with no file is not a result.
7. Merge a branch into `overnight` only when `uv run pytest -q` passes on it.

## 5. Git rules (all agents)

- `main`: bootstrap commit only. Never commit or push to `main`. Never force-push.
- `overnight`: integration branch. Only the orchestrator merges into it (`git merge --no-ff`).
- Work branches: `feat/<topic>`, `exp/<hypothesis>`, `docs/<topic>`, `video/<topic>`, `chore/<topic>`.
- Worktrees: `builder`, `scout`, and `skeptic` run with `isolation: worktree`. A new worktree starts from `main`, so the first commands are always:
  `git fetch origin && git switch -c <branch> origin/overnight`
  (`skeptic` uses `git switch --detach origin/<branch>`; git does not allow one branch in two worktrees.)
- Commits: one logical change each, Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `exp:`, `chore:`), aim for < 150 changed lines, tests pass before each commit. Push after each commit.
- Never commit: data, checkpoints, `.venv`, files > 25 MB, secrets. Final video is committed only if < 25 MB; otherwise give its path in the brief.
- Shared, outside git: `export VQX_ARTIFACTS=~/projects/vq-vae-artifacts` (data, ckpt, runs, tts models). All worktrees read and write there.
- Dependencies: only the orchestrator edits `pyproject.toml`. A subagent that needs a package asks in its report.
- End of run: `git worktree prune`, list remaining worktrees in the brief.

## 6. The four "delusional" prompts, adapted

Source: Lauren Tan (@poteto), X, 28 Nov 2026. Index page: https://poteto.fyi/en/prompts/prompts-should-feel-a-little-delusional/
Her four asks, in short: a 100x speed-up; remove half the code with nothing broken; a property test for every bug ever fixed; find every implicit invariant and prove it or break it.

They are engineering prompts. Each needs a hard invariant and an objective check that the agent does not control. Use them on the code. Never use them on a scientific result: "make the flip rate 100x better" is an instruction to cheat.

Use these texts as subagent briefs. Each runs on its own branch and merges only if its check passes.

**D1 speed (run after Phase 3, branch `chore/100x`)**
> Make the full evaluation suite (H1 to H5 from saved checkpoints) 100x faster than the first working version. Measure the baseline first and commit the number. Cache latents, batch the lambda sweep, remove repeated decodes. Invariant: every value in `results/*.json` stays equal within 1e-5. Check: `scripts/bench_eval.py` prints old time, new time, and the max result difference. Report the real factor. If you reach 8x, say 8x.

**D2 delete (run in Phase 6, branch `chore/halve`)**
> Delete half of the lines in `src/` and `scripts/` and break nothing. Invariant: `uv run pytest -q` passes and `scripts/reproduce.sh` gives the same `results/*.json` within 1e-5. Check: `git diff --shortstat overnight` and both commands. If half is not possible, stop at the largest safe cut and list what blocked more.

**D3 bugs to properties (all night, all agents)**
> Each bug you fix gets one line in `docs/buglog.md` and one `hypothesis` property test that fails on the old code. No fix is merged without its test. In Phase 6, `skeptic` checks that the number of buglog lines equals the number of property tests.

**D4 invariants (Phase 4, `skeptic`)**
> Find every implicit invariant in this code. For each one, write a test that proves it on random inputs or a counterexample that breaks it. Minimum list: lambda = 0 returns `x_0` exactly; quantizer output is always a codebook row; code indices are in range; `Q` is idempotent; `d_rand` has the same norm as `d_grad`; nudges with opposite sign give opposite first-order change in `f`; no test index appears in any training set; results are identical for a fixed seed; images stay in [0, 1]; difference maps are computed against `x_0`, not `x`; the planted mask position matches the patch position; `f` weights do not change during any explanation call. Write `docs/invariants.md` with one row per invariant: PROVEN (test name) or BROKEN (counterexample).

## 7. Report (`docs/report.md`), ASD-STE100 style

Title: "Latent nudges in a VQ-VAE as explanations for a chest X-ray classifier: an empirical test".

Sections: Summary (verdict table first). Background. Method. Data. Pre-registered criteria (copy from `docs/prereg.md`). Results. Sanity checks. Limits. What to do next. References.

Writing rules:

- Sentences: 20 words maximum for instructions, 25 for descriptions. One idea in each sentence.
- Active voice. Present tense for facts, past tense for what was done.
- One word, one meaning. Use the same term each time: "nudge", "direction", "difference map", "flip".
- Paragraphs: 6 sentences maximum.
- Technical names (VQ-VAE, codebook, AUC) are permitted. Define each one at first use.
- No words that sell: "novel", "powerful", "clearly", "proves".

Evidence rules:

- Each number in the report comes from `results/*.json` through `scripts/make_tables.py`. No number is typed by hand.
- Each figure has the script name and commit hash in its caption.
- Each citation was opened and read tonight. Give arXiv ID or DOI. If a source did not open, do not cite it.
- State all failed gates and NOT SUPPORTED verdicts in the Summary, not only in Limits.

## 8. Video

- File: `video/01-latent-nudges-explained.mp4`, 1920x1080, 3 to 4 minutes. (Jason can renumber it to fit the VQ-VAE series.)
- Style: 3Blue1Brown. Dark background, one idea on screen at a time, animated latent plane, source named on each scene.
- Engine: Manim Community. If `latex` is not installed, use `Text` objects. Do not install MacTeX (several GB). Fallback: matplotlib frames + ffmpeg.
- Content, in order: the question; what `E`, `Q`, `D`, `f` do; a 2-D toy picture of two clusters and the nudge direction (say on screen that the real latent is a grid, and that the picture is a projection); why a codebook makes small nudges snap back; the real frames `x_lambda` from tonight with the `f` score as a moving bar; the planted-feature test; the sanity check; the verdict table, with failures shown.
- Only real outputs from `figures/` and `results/`. Toy numbers must have the label "illustration".
- Narration script: `video/script.md`, STE, written first. Timing follows the narration.
- Subtitles: burned in. White text on a grey box at 50% opacity, one line at a time, bottom centre.
- Voice, in this order, 30 minutes maximum for the full attempt:
  1. Kokoro-82M (open weights, local). Check the install steps in its README first. Store the model in `$VQX_ARTIFACTS/tts`.
  2. macOS `say -v Daniel -o line.aiff "<text>"`, then ffmpeg to mix.
  3. No voice. Subtitles only, timed at 2.5 words per second.
  Do not use ElevenLabs. Say in the brief which option was used.
- Check before the final render: low-quality render, extract one frame per scene, look for overlap and text off screen.

## 9. `MORNING_BRIEF.md` (repo root, on `overnight`)

Maximum one screen:

1. Verdict table: G1 to G4, H1 to H5, one line each, with the number.
2. One sentence: is the idea worth more work, and on which variant.
3. What failed or was skipped, and why.
4. Decisions for Jason (from `docs/decisions.md`, only the ones that matter).
5. Paths: report, video, best 3 figures. Voice option used.
6. Delusional pass: real speed factor, lines removed, buglog count, invariants proven and broken.
7. Five explain-back questions for Jason about the method, with no answers.
8. Branch list, PR link, leftover worktrees, disk used.

---

## Kickoff prompt (paste into Claude Code after `bootstrap.sh`)

```
Read OVERNIGHT_GUIDE.md and CLAUDE.md completely before you act.

You are the orchestrator for an unattended overnight run. I am asleep and
cannot answer. Follow the guide exactly: its decisions, pre-registration,
phases, time boxes, git rules and stop conditions.

Start now:
1. Write the start time to STATE.md. Run the Phase 0 machine checks.
2. Commit docs/prereg.md on branch docs/prereg, merge into overnight, push.
3. Start Phase 1 (scout) and Phase 2 (builder) as subagents.

Delegate all implementation to the builder, scout and skeptic subagents
(Opus 5.5, git worktrees). Keep your own context for planning and checks.
Report what is true. A failed gate or a NOT SUPPORTED verdict is a good
result if it is measured correctly. Do not tune thresholds, do not invent
numbers, do not cite a source you did not open.

At T+6h00 stop experiments and go to Phase 6. Finish with MORNING_BRIEF.md
pushed on overnight.
```
