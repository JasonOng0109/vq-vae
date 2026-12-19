# Narration script: latent nudges explained

Rules for this file:

- One bullet is one subtitle line: one idea, 20 words maximum, ASD-STE100 style.
- A scene starts with `## Scene N: <name>`. `<name>` is the scene function in `video/scenes.py`.
- `Source:` names the source shown on screen. `Visual:` tells the scene code what to show.
- A result is never typed here. It is a placeholder `{{ID.key}}`, filled from `results/*.json` by `video/fill.py`.
- Every line must read correctly for every verdict: SUPPORTED, NOT SUPPORTED, or INCONCLUSIVE.
- Timing: 2.5 words per second if there is no voice.

## Scene 1: question

Source: Cohen et al. 2021, arXiv:2102.09475
Visual: one chest X-ray, an arrow to a classifier box, a score bar. Then the question as text.

- A classifier gives a chest X-ray a score for pneumonia.
- Which parts of the image change that score?
- Idea: change the image a little, realistically, and watch the score.
- We test it. A test is not a proof.

## Scene 2: parts

Source: van den Oord et al. 2017, arXiv:1711.00937
Visual: boxes E, Q, D, f from left to right. Show one box at a time.

- E, the encoder, makes a latent: a 16 by 16 grid of vectors.
- Q, the quantizer, puts each vector on its nearest codebook row.
- The 256 codebook rows come from images only.
- D, the decoder, makes an image again.
- f, the classifier, gives the probability of pneumonia.
- We train f first, then freeze it.

## Scene 3: toy

Source: Cohen et al. 2021, arXiv:2102.09475
Visual: label "illustration". Two clusters in a plane, one start point, three arrows: gradient, centroid, random.

- Illustration only: a flat view of the latent grid.
- Each dot is one image: blue normal, orange pneumonia.
- We move one latent along a direction.
- Gradient: follow the classifier score back through the decoder.
- Centroid: join the centres of the two clusters.
- It does not use the classifier.
- Random, with the same length: the control.
- At each step we decode and score.

## Scene 4: snap

Source: van den Oord et al. 2017, arXiv:1711.00937; Cohen et al. 2025, arXiv:2502.07156; this run
Visual: label "illustration". Codebook points in a plane with cells. A nudged vector moves and snaps back. Then the pre-registered result and the note that a finer grid is needed (fine-grid values, labelled "not pre-registered", only if `results/supp_planted_seed*.json` has the V1 fine grid). Then the four variants, with the label "measured on planted data only".

- A small nudge, quantized again, snaps back to the same code.
- A large nudge jumps to a new code. The image changes in steps.
- Our pre-registered 21-step test recorded this prediction as wrong.
- Not pre-registered, {{S.seeds}}, 201 steps: {{S.v1_identical}} of consecutive decodes are identical.
- Median first change: step {{S.v1_first_change}} of 200.
- So variant one snaps back. 21 steps were too coarse.
- We test four variants.
- One: nudge, then quantize again.
- Two: nudge, then decode, no quantizer.
- Three: nudge after the quantizer.
- Four: a plain autoencoder, no codebook.

## Scene 5: gates

Source: this run, results/gates.json and docs/prereg.md
Visual: the question of the fidelity gate, then one agreement row per model and data set, with the pass mark. Failed rows in red, same size.

- Before any nudge, four gates must pass.
- Fidelity gate: does the reconstruction get the same decision?
- Pass mark: agreement on {{G2.threshold}} of test images.
- Plain autoencoder: {{G2.ae_agreement}}.
- VQ-VAE: {{G2.vqvae_agreement}}.
- Its reconstructions changed the decision too often.
- So the quantizer test on real X-rays did not run.
- We changed no threshold.
- The real X-ray autoencoder and the planted data continue.

## Scene 6: frames

Source: this run, video/export_frames.py (method: Cohen et al. 2021, arXiv:2102.09475)
Visual: label "AE, real chest X-ray". Real frames x_lambda on the left, difference map on the right, f score as a moving bar. Never a VQ-VAE nudge on a real X-ray.

- Plain autoencoder, real chest X-rays.
- The map: each frame minus the reconstruction.
- Gradient direction: {{H1.ae_flip_grad}} of correct images flip.
- But the random control also flips {{H1.ae_flip_rand}}.
- The control may flip at most {{H1.rand_max}}.
- Effect verdict: {{H1.ae_verdict}}.
- Plausibility verdict: {{H5.ae_verdict}}.

## Scene 7: planted

Source: this run, docs/prereg.md section 4, video/export_frames.py
Visual: label "VQ-VAE, planted data". A normal image, then the same kind of image with a 6x6 bright patch and its mask. Then the difference map over the mask.

- On real X-rays the true signal is unknown, so we plant one.
- Half the normal images get a small bright square.
- These maps: VQ-VAE variant three, planted data.
- Pass mark: half of the map mass inside the square.
- Gradient direction: {{H2.mass_grad}} inside.
- Vanilla gradient: {{H2.vg_mass}}. Integrated gradients: {{H2.ig_mass}}.
- Localisation verdict: {{H2.verdict_all}}.

## Scene 8: sanity

Source: Adebayo et al. 2018, arXiv:1810.03292; this run
Visual: two difference maps side by side: trained f and f with random weights. The correlation values below.

- An explanation must depend on the classifier.
- So we repeat it with a random classifier.
- Pass mark: a median rank correlation below 0.3.
- Autoencoder, real X-rays: median {{H3.ae_median_grad}}.
- VQ-VAE, planted data: median {{H3.vq_median_grad}}.
- Centroid and random directions do not use the classifier.
- So their value near 1 is true by construction, not a finding.

## Scene 9: verdict

Source: this run, docs/prereg.md, results/gates.json and results/verdicts.json
Visual: the verdict table, G1 to G4 and H1 to H5. Columns: real X-rays (headline), AE on real data, VQ-VAE on planted data. Failures in the same size as the others. Then the end card.

- The table shows every result, failures included.
- Headline verdicts on real X-rays: {{H.headlines}}.
- Each pass mark was fixed before the run.
- A negative result is a valid result.
- Not for clinical use. 64 by 64 images, one data source, no clinician review.

## Placeholders

Each placeholder is filled by `video/fill.py` from `results/gates.json`, `results/verdicts.json` and `results/exp_<data>_seed<k>.json`.
A value over 3 seeds is written "a to b" (or one value if all seeds agree). A verdict over 3 seeds is one verdict if all seeds agree, else "MIXED: ...".

Spoken:

- `{{S.seeds}}`: the planted seeds with a V1 fine grid, as "seed 0" or "seeds 0 and 1".
- `{{S.v1_identical}}`: fraction of identical consecutive `V1-requant` decodes, 201 steps from 0 to L2 0.4, planted, `d_grad`. NOT pre-registered (`results/supp_planted_seed<k>.json`).
- `{{S.v1_first_change}}`: median first step (of 200) where the `V1-requant` decode changes, same grid. NOT pre-registered.
- `{{G2.threshold}}`: G2 agreement pass mark, percent (`thresholds.G2_agreement`).
- `{{G2.ae_agreement}}`: G2 agreement, AE, real X-rays, percent.
- `{{G2.vqvae_agreement}}`: G2 agreement, VQ-VAE, real X-rays, percent.
- `{{H1.ae_flip_grad}}`: H1 flip rate, AE, real X-rays, `d_grad`, percent.
- `{{H1.ae_flip_rand}}`: H1 flip rate, AE, real X-rays, `d_rand`, percent.
- `{{H1.rand_max}}`: H1 pass mark for `d_rand`, percent (`results/verdicts.json` thresholds).
- `{{H1.ae_verdict}}`: H1 verdict, AE, real X-rays, `d_grad`, per seed if the seeds differ.
- `{{H5.ae_verdict}}`: H5 verdict, AE, real X-rays, `d_grad`.
- `{{H2.mass_grad}}`: H2 mass fraction, `V3-post`, planted, `d_grad`.
- `{{H2.vg_mass}}`, `{{H2.ig_mass}}`: mass fraction of vanilla gradient and Integrated Gradients, planted.
- `{{H2.verdict_all}}`: H2 verdict over all variants and seeds, `d_grad`.
- `{{H3.ae_median_grad}}`: H3 median Spearman, AE, real X-rays, `d_grad`.
- `{{H3.vq_median_grad}}`: H3 median Spearman, `V3-post`, planted, `d_grad`.
- `{{H.headlines}}`: headline verdicts of H1, H3, H5 (`V3-post`, `d_grad`, real X-rays): "all three X" if equal, else "H1 X, H3 Y, H5 Z".

On screen only (scene 5 gates, scene 9 verdict table; key lists in `video/narration.py`):

- `{{G1.auc}}`: test AUC of `f`, real X-rays.
- `{{G2.<m>_agreement}}`, `{{G2.<m>_result}}` for `<m>` in `vqvae`, `ae`, `vqvae_syn`, `ae_syn`.
- `{{<row>.real}}`, `{{<row>.ae_real}}`, `{{<row>.vq_planted}}` for `<row>` in G1, G2, G3, G4, H1, H2, H3, H4, H5.
