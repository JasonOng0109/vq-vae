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

- A classifier looks at a chest X-ray and gives a score for pneumonia.
- Which parts of the image change that score?
- Idea: change the image a little, keep it realistic, watch the score.
- We test that idea. A test is not a proof.

## Scene 2: parts

Source: van den Oord et al. 2017, arXiv:1711.00937
Visual: boxes E, Q, D, f from left to right. Show one box at a time.

- The encoder, E, makes a latent: a 16 by 16 grid of vectors.
- The quantizer, Q, replaces each vector with its nearest codebook row.
- The codebook has 256 rows, learned from images only.
- The decoder, D, changes it back into an image.
- The classifier, f, gives the probability of pneumonia.
- We train f first and then freeze it.

## Scene 3: toy

Source: Cohen et al. 2021, arXiv:2102.09475
Visual: label "illustration". Two clusters in a plane, one start point, three arrows: gradient, centroid, random.

- Illustration only: this plane is a projection of the real grid.
- Each dot is one image: blue normal, orange pneumonia.
- We move one latent along a direction.
- The gradient direction follows the classifier score back through the decoder.
- The centroid direction joins the centres of the two clusters.
- It does not use the classifier.
- The random direction, with the same length, is the control.
- At each step, we decode and record the score.

## Scene 4: snap

Source: van den Oord et al. 2017, arXiv:1711.00937
Visual: label "illustration". Codebook points in a plane with cells. A nudged vector moves and snaps back. Then the four variants, with the label "measured on planted data only".

- A small nudge, quantized again, snaps back to the same code.
- A large nudge jumps to a new code: the image changes in steps.
- Thus we test four variants.
- One: nudge, then quantize again.
- Two: nudge, then decode with no quantizer.
- Three: nudge after the quantizer.
- Four: a plain autoencoder with no codebook.

## Scene 5: gates

Source: this study, results/gates.json and docs/prereg.md
Visual: the question of the fidelity gate, then one agreement row per model and data set, with the pass mark. Failed rows in red, same size.

- Before any nudge, four gates must pass.
- Fidelity gate: same classifier decision on the reconstruction and the original?
- The pass mark is agreement on {{G2.threshold}} of the test images.
- For the plain autoencoder, the agreement is {{G2.ae_agreement}}.
- For the VQ-VAE, the agreement is {{G2.vqvae_agreement}}.
- VQ-VAE reconstructions changed the classifier decision too often.
- Thus the real X-ray test of the quantizer did not run.
- This is a result, not an excuse. We changed no threshold.
- The autoencoder on real X-rays, and the planted data, continue.

## Scene 6: frames

Source: this study, figures/ and results/ (method: Cohen et al. 2021, arXiv:2102.09475)
Visual: label "AE, real chest X-ray". Real frames x_lambda on the left, difference map on the right, f score as a moving bar. Never a VQ-VAE nudge on a real X-ray.

- These frames come from the plain autoencoder on real chest X-rays.
- The map compares each frame with the reconstruction, not the original.
- With the gradient direction, {{H1.ae_flip_grad}} of the correct images flip.
- With the random direction, {{H1.ae_flip_rand}} flip, at the same pixel change.
- The effect verdict for the autoencoder is {{H1.ae_verdict}}.
- The plausibility verdict for the autoencoder is {{H5.ae_verdict}}.

## Scene 7: planted

Source: this study, docs/prereg.md section 4
Visual: label "VQ-VAE, planted data". A normal image, then the same image with a 6x6 bright patch and its mask. Then the difference map over the mask.

- On real X-rays, the true signal is unknown. So we plant one.
- We add a small bright square to half of the normal images.
- These maps come from VQ-VAE variant three.
- Pass mark: half of the map mass inside the square.
- For the gradient direction, the mass inside is {{H2.mass_grad}}.
- For the random direction, it is {{H2.mass_rand}}.
- The verdict for localisation is {{H2.verdict}}.
- Variant one gives {{H4.v1_distinct}} different images on a 21-step path.

## Scene 8: sanity

Source: Adebayo et al. 2018, arXiv:1810.03292
Visual: two difference maps side by side: trained f and f with random weights. The correlation values below.

- An explanation must depend on the classifier.
- So we repeat it with random classifier weights.
- Pass mark: a median rank correlation below 0.3.
- Autoencoder on real X-rays: the median is {{H3.ae_median_grad}}.
- VQ-VAE on planted data: the median is {{H3.vq_median_grad}}.
- The prediction "centroid fails this check" {{H3.centroid_prediction}}.

## Scene 9: verdict

Source: this study, docs/prereg.md, results/gates.json and results/verdicts.json
Visual: the verdict table, G1 to G4 and H1 to H5. Columns: real X-rays (headline), AE on real data, VQ-VAE on planted data. Failures in the same size as the others.

- The table gives every gate and hypothesis, with the failures.
- Headline verdicts on real X-rays: {{H.headlines}}.
- We fixed each pass mark before the run.
- A negative result is a valid result.
- No clinician checked these outputs. Not for clinical use.

## Placeholders

Each placeholder is filled by `video/fill.py` from `results/gates.json`, `results/verdicts.json` and `results/exp_<data>_seed<k>.json`.
A value over 3 seeds is written "a to b" (or one value if all seeds agree). A verdict over 3 seeds is one verdict if all seeds agree, else "MIXED: ...".

Spoken:

- `{{G2.threshold}}`: G2 agreement pass mark, percent (`thresholds.G2_agreement`).
- `{{G2.ae_agreement}}`: G2 agreement, AE, real X-rays, percent.
- `{{G2.vqvae_agreement}}`: G2 agreement, VQ-VAE, real X-rays, percent.
- `{{H1.ae_flip_grad}}`: H1 flip rate, AE, real X-rays, `d_grad`, percent.
- `{{H1.ae_flip_rand}}`: H1 flip rate, AE, real X-rays, `d_rand`, percent.
- `{{H1.ae_verdict}}`: H1 verdict, AE, real X-rays, `d_grad`.
- `{{H5.ae_verdict}}`: H5 verdict, AE, real X-rays, `d_grad`.
- `{{H2.mass_grad}}`: H2 mass fraction, `V3-post`, planted, `d_grad`.
- `{{H2.mass_rand}}`: H2 mass fraction, `V3-post`, planted, `d_rand`.
- `{{H2.verdict}}`: H2 verdict, `V3-post`, planted, `d_grad`.
- `{{H4.v1_distinct}}`: median number of different images on a 21-step `V1-requant` path, planted, `d_grad`.
- `{{H3.ae_median_grad}}`: H3 median Spearman, AE, real X-rays, `d_grad`.
- `{{H3.vq_median_grad}}`: H3 median Spearman, `V3-post`, planted, `d_grad`.
- `{{H3.centroid_prediction}}`: result of the prediction "`d_centroid` fails H3", as a verb phrase.
- `{{H.headlines}}`: headline verdicts of H1, H3, H5 (`V3-post`, `d_grad`, real X-rays): "all three X" if equal, else "H1 X, H3 Y, H5 Z".

On screen only (scene 5 gates, scene 9 verdict table; key lists in `video/narration.py`):

- `{{G1.auc}}`: test AUC of `f`, real X-rays.
- `{{G2.<m>_agreement}}`, `{{G2.<m>_result}}` for `<m>` in `vqvae`, `ae`, `vqvae_syn`, `ae_syn`.
- `{{<row>.real}}`, `{{<row>.ae_real}}`, `{{<row>.vq_planted}}` for `<row>` in G1, G2, G3, G4, H1, H2, H3, H4, H5.
