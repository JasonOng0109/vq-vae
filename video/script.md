# Narration script: latent nudges explained

Rules for this file:

- One bullet is one subtitle line: one idea, 20 words maximum, ASD-STE100 style.
- A scene starts with `## Scene N: <name>`. `<name>` is the scene function in `video/scenes.py`.
- `Source:` names the source shown on screen. `Visual:` tells the scene code what to show.
- A result is never typed here. It is a placeholder `{{ID.key}}`, filled from `results/*.json` by `video/build.py`.
- Every line must read correctly for every verdict: SUPPORTED, NOT SUPPORTED, or INCONCLUSIVE.
- Timing: 2.5 words per second if there is no voice.

## Scene 1: question

Source: Cohen et al. 2021, arXiv:2102.09475
Visual: one chest X-ray, an arrow to a classifier box, a score bar. Then the question as text.

- A classifier looks at a chest X-ray and gives a score for pneumonia.
- Which parts of the image change that score?
- One idea: change the image a little, keep it realistic, and watch the score.
- Here we test that idea. A test is not a proof.

## Scene 2: parts

Source: van den Oord et al. 2017, arXiv:1711.00937
Visual: boxes E, Q, D, f from left to right. Show one box at a time.

- The encoder, E, changes an image into a latent: a grid of 16 by 16 vectors.
- The quantizer, Q, replaces each vector with the nearest row of a codebook.
- The codebook has 256 rows. It is learned from images only.
- The decoder, D, changes it back into an image.
- The classifier, f, gives the probability of pneumonia.
- We train f first and then freeze it.

## Scene 3: toy

Source: Cohen et al. 2021, arXiv:2102.09475
Visual: label "illustration". Two clusters in a plane, one start point, three arrows: gradient, centroid, random.

- Illustration only: the real latent is a grid, and this plane is a projection.
- Each dot is one image: blue for normal, orange for pneumonia.
- We move the latent of one image along a direction.
- The gradient direction follows the classifier score back through the decoder.
- The centroid direction joins the centres of the two clusters. It does not use the classifier.
- The random direction has the same length. It is the control.
- At each step, we decode and record the score.

## Scene 4: snap

Source: van den Oord et al. 2017, arXiv:1711.00937
Visual: label "illustration". Codebook points in a plane with cells. A nudged vector moves and snaps back.

- The codebook makes the latent discrete.
- A small nudge, quantized again, snaps back to the same code. The image does not change.
- A large nudge jumps to a different code, so the image changes in steps.
- Thus we test four variants.
- One: nudge, then quantize again.
- Two: nudge, then decode with no quantizer.
- Three: nudge after the quantizer.
- Four: a plain autoencoder with no codebook.

## Scene 5: frames

Source: this study, figures/ and results/ (method: Cohen et al. 2021, arXiv:2102.09475)
Visual: real frames x_lambda on the left, difference map on the right, f score as a moving bar.

- Left: real nudged images. Right: the difference map. The bar: the score.
- The map compares each frame with the reconstruction, not the original.
- We compare all directions at the same pixel change.
- With the gradient direction, {{H1.flip_grad}} of the correct images flip.
- With the random direction, {{H1.flip_rand}} flip.
- The paired Wilcoxon test gives p equal to {{H1.p_value}}.
- The verdict for the effect hypothesis is {{H1.verdict}}.
- At the flip point, nudged images are {{H5.ratio}} times as far from the data as real images.
- The verdict for plausibility is {{H5.verdict}}.

## Scene 6: planted

Source: this study, docs/prereg.md section 4
Visual: a normal image, then the same image with a 6x6 bright patch and its mask. Then the difference map over the mask.

- On real X-rays, we do not know where the true signal is. So we plant one.
- We add a small bright square, 1 percent of the image, to half of the normal images.
- It is the only difference between the classes.
- The pass mark is half of the map mass inside the square.
- For the gradient direction, the mass inside is {{H2.mass_grad}}.
- For the random direction, it is {{H2.mass_rand}}.
- The verdict for localisation is {{H2.verdict}}.

## Scene 7: sanity

Source: Adebayo et al. 2018, arXiv:1810.03292
Visual: two difference maps side by side: trained f and f with random weights. The correlation value below.

- An explanation must depend on the classifier.
- So we give the same test to a classifier with random weights.
- If the maps stay the same, they do not explain the classifier.
- The pass mark is a median rank correlation below 0.3.
- For the gradient direction, the median is {{H3.median_grad}}.
- The verdict for the sanity check is {{H3.verdict}}.
- We predicted that the centroid direction fails this check.
- For the centroid direction, the median is {{H3.median_centroid}}.

## Scene 8: verdict

Source: this study, docs/prereg.md and results/*.json
Visual: the verdict table, gates G1 to G4 and hypotheses H1 to H5. NOT SUPPORTED and failed gates in the same size as the others.

- This table gives every gate and every hypothesis, with the failures.
- We wrote each pass mark before the run and did not change it.
- A negative result is a valid result.
- The quantizer comparison has no pass mark. See the report.
- Limits: 64 by 64 pixels, child X-rays from one source.
- No clinician looked at these outputs. This method is not for clinical use.

## Placeholders

Each placeholder is filled from `results/*.json` by `video/build.py`. The key names are proposals; the results task maps them to the real JSON fields.

- `{{H1.flip_grad}}`: flip rate, `d_grad`, `V3-post`, percent.
- `{{H1.flip_rand}}`: flip rate, `d_rand`, `V3-post`, percent.
- `{{H1.p_value}}`: paired Wilcoxon p-value, `d_grad` against `d_rand`.
- `{{H1.verdict}}`: headline verdict for H1.
- `{{H2.mass_grad}}`: mean mass fraction inside the planted mask, `d_grad`.
- `{{H2.mass_rand}}`: mean mass fraction inside the planted mask, `d_rand`.
- `{{H2.verdict}}`: headline verdict for H2.
- `{{H3.median_grad}}`: median Spearman correlation, `d_grad`, trained against random `f`.
- `{{H3.median_centroid}}`: median Spearman correlation, `d_centroid`.
- `{{H3.verdict}}`: headline verdict for H3.
- `{{H5.ratio}}`: H5 ratio at the flip point.
- `{{H5.verdict}}`: headline verdict for H5.
