# Pre-registration

Committed before any evaluation code exists. Source: `OVERNIGHT_GUIDE.md` section 2.
The thresholds below do not change after a result is known.
If a threshold was a bad choice, the report says so and keeps it.

## 1. Gates

If a gate fails, the experiments that depend on it stop, and the report states the failure.

| ID | Gate | Pass |
|---|---|---|
| G1 classifier | Test AUC of `f` on PneumoniaMNIST | >= 0.90 |
| G2 fidelity | `f(x)` and `f(D(E(x)))` agree on test images; AUC on reconstructions | Agreement >= 90% and AUC within 0.03 of AUC on originals |
| G3 codebook | Codebook perplexity | > 25% of codebook size |
| G4 leakage | The test split is never used to train `f`, the VQ-VAE, the AE, or to compute `d_centroid` | No test index in any of these |

## 2. Hypotheses

| ID | Statement | Metric | Pass |
|---|---|---|---|
| H1 effect | `d_grad` changes `f` more than `d_rand` at the same pixel change | Flip rate of correctly classified test images at matched L2(`x_lambda - x_0`); paired Wilcoxon on delta-p | Flip >= 50% for `d_grad`, <= 10% for `d_rand`, p < 0.01 |
| H2 localisation | On data with a planted feature, the difference map finds the feature | Fraction of `|x_lambda - x_0|` mass inside the planted mask; compare with vanilla gradient and Integrated Gradients | Mass >= 0.5 (mask is about 1% of the image) and better than `d_rand` |
| H3 sanity | The explanation depends on the classifier | Spearman correlation between maps from trained `f` and from `f` with random weights | Median < 0.3 |
| H4 quantizer | Report V1, V2, V3, AE on H1 to H3 and on monotonicity of `f(x_lambda)` in `lambda` | Table | No pass mark. Describe. |
| H5 plausibility | Nudged images stay near the data | `L2(D(E(x_lambda)) - x_lambda)` against the same value for real test images | Within 2x of real images at the flip point |

## 3. Predictions made before the run

- `d_centroid` fails H3, because it does not use `f`.
- `V1-requant` gives piecewise-constant paths.

The report records if these predictions are wrong.

## 4. Planted-feature data for H2

Take only "normal" images. For half of them, add a 6x6 patch of +0.5 intensity at a fixed position and label them positive.
The patch is then the only class signal, and its mask is the ground truth.
Train a separate `f_syn` and a separate VQ-VAE on this data.

## 5. Statistics

- 3 seeds if time allows, 1 seed otherwise. The report says which.
- Bootstrap 95% intervals over test images.
- The report gives all variants, not the best one.
- Verdict for each hypothesis: SUPPORTED, NOT SUPPORTED, or INCONCLUSIVE. A negative result is a valid result. No tuning until a result passes.

## 6. Limits that the report must state

64x64 images. Paediatric chest X-rays from one source. No lesion masks on the real data, so localisation on real images is qualitative only. No clinician looked at the outputs. Not for clinical use.

## 7. Operational definitions (orchestrator, written before any model or evaluation code)

Section 2 of the guide does not fix these details. They are fixed here, before a result exists. They do not change a threshold.

- **Splits.** The official MedMNIST train, val and test splits are used. Training uses train. Model selection uses val. `d_centroid` uses train. All gates and hypotheses are measured on test.
- **Decision.** `f` predicts positive when `f(x) >= 0.5`.
- **G2.** Agreement is the fraction of test images with the same decision for `x` and `D(E(x))`. G2 is measured for the VQ-VAE and for the AE.
- **G3.** Perplexity is `exp(entropy)` of the code-use distribution over all latent positions of the test split.
- **Images for H1, H3, H5.** Test images for which the decision of `f` on `x_0` equals the label.
- **Target side.** A nudge goes toward the opposite decision: `f` goes down for a positive decision, and up for a negative decision. `d_rand` has no meaningful sign, so the two signs are tested. A flip with one or the other sign counts as a flip for `d_rand`.
- **`d_rand`.** A Gaussian random tensor with the shape of `z`, scaled to the L2 norm of `d_grad` for the same image.
- **Matched L2.** For each image and each direction, `lambda` is found by bisection so that `L2(x_lambda - x_0)` reaches each level of the grid 0.4, 0.8, ..., 6.4 (16 levels; 6.4 is an RMS pixel change of 0.10). Thus all directions are compared at the same pixel change. `V1-requant` cannot reach an arbitrary level. It uses the `lambda` values of `V2-bypass`, and the report gives its real L2.
- **Flip.** An image flips when the decision of `f` on `x_lambda` is different from the decision on `x_0` at one or more L2 levels <= 6.4. The flip point is the first level with a flip.
- **Delta-p for the Wilcoxon test.** The change of `f` toward the target side at L2 = 6.4, paired by image, `d_grad` against `d_rand`, two-sided.
- **H2 details.** Images: test images of the planted data with a correct decision of `f_syn`. The map is taken at the flip point, or at L2 = 6.4 if there is no flip. The value is the mean mass fraction. "Better than `d_rand`" means that the bootstrap 95% interval of the paired difference is above 0. Vanilla gradient and Integrated Gradients (black baseline, 32 steps) use the absolute attribution of `f_syn` on `x`.
- **H3 details.** The second model has the architecture of `f` and new random weights (a real re-initialisation). For each image, the two difference maps are taken at L2 = 3.2. The value is the median Spearman correlation over images.
- **H4 monotonicity.** `lambda` goes over 21 equal steps between the two `lambda` values that give L2 = 6.4 on each side. The values are the mean absolute Spearman correlation of `f(x_lambda)` with `lambda`, and the fraction of images with a fully monotone path.
- **H5 details.** The value is the ratio of the median `L2(D(E(x_lambda)) - x_lambda)` at the flip point (flipped images only) to the median `L2(D(E(x)) - x)` over real test images. Pass: ratio <= 2.
- **Primary variant.** Each of H1, H2, H3 and H5 gets a verdict for each variant and each direction. The headline verdict uses `V3-post` with `d_grad`, because the decoder is trained on quantized latents. This choice was made before the run.
- **INCONCLUSIVE.** The verdict is INCONCLUSIVE when the bootstrap 95% interval of the metric contains its threshold, or when a necessary gate fails.
