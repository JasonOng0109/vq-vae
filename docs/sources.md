# Sources

Written by the scout agent on 2026-12-19 (Phase 1). Each source below was opened tonight.
The text uses ASD-STE100 style (guide section 7).

Numbers in this file are facts from the sources. They are not results of this project.
The report must not use them as results. Project numbers come only from `results/*.json`.

Status values:

- `verified`: the agent opened the page and read the parts that this file uses.
- `verified (abstract only)`: the agent opened the record, but the full text did not open. Cite only what the abstract or record says.
- `not verified`: the source did not open. Do not cite it.

## 1. Source list

### S1. Gifsplanation via Latent Shift (Cohen et al., 2021)

- Reference: J. P. Cohen, R. Brooks, S. En, E. Zucker, A. Pareek, M. P. Lungren, A. Chaudhari. "Gifsplanation via Latent Shift: A Simple Autoencoder Approach to Counterfactual Generation for Chest X-rays." Medical Imaging with Deep Learning (MIDL) 2021, PMLR. Full paper.
- ID: arXiv:2102.09475
- URLs opened: https://arxiv.org/abs/2102.09475, https://arxiv.org/pdf/2102.09475 (full text, 27 pages)
- Code opened: https://github.com/mlmed/gifsplanation (commit `5a8f7f4`, file `attribution.py` and `imagenet/dalle.ipynb`). The README sends users to https://github.com/ieee8023/latentshift (commit `7677be7`, file `latentshift/cf/latent_shift.py`, `latentshift/autoencoders.py`).
- TorchXRayVision opened: https://github.com/mlmed/torchxrayvision, file `torchxrayvision/autoencoders.py` (commit `6e9c706`). It holds the `ResNetAE(weights="101-elastic")` model of the paper, native resolution 224.
- Status: `verified`
- What matters here: The paper defines the method that this project calls `d_grad`. A frozen classifier `f` and a separately trained autoencoder are combined. The latent of one image moves along the gradient of `f(D(z))`, and the decoder makes the image sequence. The paper uses chest X-rays, compares with input gradient and Integrated Gradients, and runs the Adebayo cascading randomization check on its maps. Its aim is to keep the image "on the data manifold" (Section 1).
- Limit: The autoencoder is continuous (no codebook). The lambda range rule has three different values in the text, the appendix and the code (see Section 2.1). The evaluation uses IoU with expert boxes, and the authors say that IoU may not measure explanation quality.

### S2. Explaining 3D CT Classifiers with Counterfactuals (Cohen et al., 2025)

- Reference: J. P. Cohen, L. Blankemeier, A. Chaudhari. "Explaining 3D Computed Tomography Classifiers with Counterfactuals." arXiv preprint, v2, 2 April 2025. Licence CC BY 4.0.
- ID: arXiv:2502.07156
- URLs opened: https://arxiv.org/abs/2502.07156, https://arxiv.org/pdf/2502.07156 (full text, v2)
- Code opened: https://github.com/ieee8023/ct-counterfactuals (commit `b3075a0`, file `ct_counterfactuals/ae.py`). Licence of the repo: CC BY-NC 4.0.
- Status: `verified`
- What matters here: The paper applies Latent Shift to the latent of a VQ-GAN, which is a VQ-VAE with a perceptual and adversarial loss (Section 3). The VQ-GAN works on 2D CT slices; a 3D classifier sees the stacked slices. This is the closest prior work to a nudge in a codebook model.
- Limit: The paper text does not say where the nudge acts relative to the quantizer. The answer comes from the code only (Section 2.2). The paper is a preprint. It has no sanity check, no random-direction control and no clinical validation (Section 8).

### S3. Sanity Checks for Saliency Maps (Adebayo et al., 2018)

- Reference: J. Adebayo, J. Gilmer, M. Muelly, I. Goodfellow, M. Hardt, B. Kim. "Sanity Checks for Saliency Maps." Advances in Neural Information Processing Systems 31 (NeurIPS 2018).
- ID: arXiv:1810.03292 (v3, 6 Nov 2020)
- URLs opened: https://arxiv.org/abs/1810.03292, https://arxiv.org/pdf/1810.03292
- Status: `verified`
- What matters here: The paper gives the model parameter randomization test that H3 uses. An explanation that does not change when the weights are random cannot explain the model. The paper shows that some maps look like the output of an edge detector.
- Limit: The paper gives no numeric pass mark. The threshold "median Spearman < 0.3" in `docs/prereg.md` is a choice of this project, not a value from S3. Its experiments use ImageNet, MNIST and Fashion MNIST models, not a latent-space method.

### S4. Neural Discrete Representation Learning (van den Oord et al., 2017)

- Reference: A. van den Oord, O. Vinyals, K. Kavukcuoglu. "Neural Discrete Representation Learning." Advances in Neural Information Processing Systems 30 (NIPS 2017).
- ID: arXiv:1711.00937
- URLs opened: https://arxiv.org/abs/1711.00937, https://arxiv.org/pdf/1711.00937
- Status: `verified`
- What matters here: The paper defines the VQ-VAE. The quantizer replaces each encoder vector `z_e` with the nearest codebook vector (Eq. 1 and 2). Training copies the decoder gradient from `z_q` to `z_e` (straight-through, Section 3.2). The loss has a codebook term and a commitment term with beta = 0.25 (Eq. 3). Appendix A.1 gives the EMA codebook update that this project uses (gamma = 0.99).
- Limit: The quantizer has no true gradient. A gradient of `f` "through" the quantizer is the straight-through estimate, not the true derivative. Thus `d_grad` for `V1-requant` is an approximation. The paper does not study explanations.

### S5a. MedMNIST v2 (Yang et al., 2023)

- Reference: J. Yang, R. Shi, D. Wei, Z. Liu, L. Zhao, B. Ke, H. Pfister, B. Ni. "MedMNIST v2 - A large-scale lightweight benchmark for 2D and 3D biomedical image classification." Scientific Data 10, 41 (2023).
- ID: DOI 10.1038/s41597-022-01721-8; arXiv:2110.14795
- URLs opened: https://arxiv.org/abs/2110.14795, https://arxiv.org/pdf/2110.14795, https://medmnist.com/ (and its data file `assets/v2/data.js`)
- Status: `verified` (arXiv full text; the Nature page itself was not opened, the arXiv record gives the journal reference)
- What matters here: The paper defines PneumoniaMNIST, its splits and its pre-processing (section "PneumoniaMNIST" and Table 1). See Section 2.4.
- Limit: The images are center-cropped and down-sampled. Small findings can disappear at low resolution. The paper does not give the class counts per split.

### S5b. MedMNIST+ (64x64 version)

- Reference: MedMNIST team. "How we generated the MedMNIST+." Document `on_medmnist_plus.md` in https://github.com/MedMNIST/MedMNIST (commit `805b742`, 2025-01-11). Data on Zenodo, DOI 10.5281/zenodo.10519652. Release `medmnist` v3.0.0.
- URLs opened: https://github.com/MedMNIST/MedMNIST (README.md, on_medmnist_plus.md, medmnist/info.py), https://medmnist.com/
- Status: `verified` for the GitHub documents. The Zenodo API returned HTTP 403, so the Zenodo record was not read.
- What matters here: MedMNIST+ keeps the same splits and sample indices as MedMNIST. For PneumoniaMNIST at 64x64, the source image is center-cropped to its short edge, then resized to 64x64. The file is `pneumoniamnist_64.npz`.
- Limit: MedMNIST+ has no separate peer-reviewed description. The GitHub document is the primary source.

### S5c. Source of PneumoniaMNIST (Kermany et al., 2018)

- medmnist.com names this source for PneumoniaMNIST (file `assets/v2/data.js`): D. S. Kermany, M. Goldbaum, et al., "Identifying medical diagnoses and treatable diseases by image-based deep learning," Cell 172(5), 1122-1131.e9, 2018. The brief line is thus correct.
- ID: DOI 10.1016/j.cell.2018.02.010; PMID 29474911
- URLs opened: PubMed record 29474911 (through the PubMed connector), https://data.mendeley.com/datasets/rscbjbr9sj/3 (data record, DOI 10.17632/rscbjbr9sj.3). The Cell full text returned HTTP 403. Europe PMC has no full text.
- Status: `verified (abstract only)`
- What matters here: The abstract says the system was applied to "pediatric pneumonia" on chest X-ray images. The PubMed MeSH terms include "Child". The Mendeley record gives licence CC BY 4.0, states research use only, and says that the train and test sets hold independent patients.
- Limit: The full text did not open. The exact age range and the class counts in the source data are `not verified`. Do not cite them from this paper.

### S6. Integrated Gradients (Sundararajan et al., 2017)

- Reference: M. Sundararajan, A. Taly, Q. Yan. "Axiomatic Attribution for Deep Networks." Proceedings of the 34th International Conference on Machine Learning (ICML 2017), PMLR 70.
- ID: arXiv:1703.01365
- URLs opened: https://arxiv.org/abs/1703.01365, https://arxiv.org/pdf/1703.01365
- Status: `verified`
- What matters here: Integrated Gradients is a comparison method for H2. The attribution is the path integral of the gradient from a baseline to the input (Section 3). For images, the black image is the usual baseline. The Riemann sum (Eq. 3, Section 5) approximates it. The paper says that 20 to 300 steps are usually enough to be within 5% of the integral, and asks users to check completeness.
- Limit: The result depends on the baseline. The prereg uses 32 steps. The implementation should check completeness (sum of attributions against `f(x) - f(x_baseline)`) and report the error.

## 2. Answers to the specific questions

### 2.1 Latent Shift: update rule, lambda range, autoencoder, difference map

Update rule (S1, Section 1, Eq. 1 and 2):

- `z_lambda = z + lambda * d f(D(z)) / d z`, then `x'_lambda = D(z_lambda)`.
- The gradient is taken of the classifier output on the reconstruction `D(z)`, not on the input `x`. In the code, the output is the sigmoid probability of the target class (`attribution.py`, lines 33-38; `latent_shift.py`, `attribute`).
- Sign: positive `lambda` increases the prediction. To remove a finding, the code uses negative `lambda` only. S2 (Section 2) says the same thing in other words: the gradient, scaled by lambda, is subtracted from the latent.
- `d_grad` in this project equals the S1 direction. The only difference is that the guide also uses positive `lambda` for a negative decision.

Lambda range (three different statements):

- Paper text (S1, Section 4.2): lambdas are chosen so that the prediction decreases by 30% and increases by 5%.
- Paper appendix (S1, Appendix C): pseudocode steps `lambda` by -10 and stops when the prediction stops decreasing, when it is 0.5 below the start, or at -1000. The pseudocode is incomplete (a variable is not defined).
- Code (gifsplanation `attribution.py`, lines 57-98): steps of -1 near 0, then -10. Stops when the prediction stops decreasing, falls by 0.15, or at -1000. The positive side is commented out, so the range is `[lbound, 0]` with 10 steps.
- Library (latentshift `latent_shift.py`): stops when the prediction stops decreasing, falls below 0.05, falls by `search_pred_diff` (default 0.8), when the pixel change passes 5% of the image sum, or at 3000 steps.
- This project does not copy these rules. It matches the pixel change (L2 grid) between directions, as `docs/prereg.md` section 7 defines. The report must say that this differs from S1.

Autoencoder (S1, Section 4.1 and Appendix D):

- A ResNet convolutional autoencoder with an "elastic" (squared plus absolute) loss. The paper reports a ResNet101 with a bottleneck of 4608 values, trained on NIH, PadChest, RSNA and MIMIC. It is continuous: no codebook, no KL term.
- The TorchXRayVision docstring lists PadChest, NIH, CheXpert and MIMIC for the same weights. This differs from the paper text (RSNA against CheXpert).
- S1 found that bottleneck size controls explanation quality. A large bottleneck gave spotty changes; a small one lost small features (Figure 2, Section 4.1).

2D difference map (S1, Section 3.2 and Appendix B):

- `latentshift-max`: for each pixel, the maximum over the lambda sequence of `|x'_lambda - x'_0|`. The reference is the reconstruction `x'_0 = D(z)`, not the input. This matches the guide rule "use `x_0`, not `x`".
- Appendix B lists other forms: mean, min-max, and the mean of frame-to-frame changes.
- The gifsplanation code (line 137) computes the difference against the first (most negative) lambda frame only, and takes the maximum over channels. This differs from the text. The latentshift library `max` option matches the text. Its default is `int` (mean of frame-to-frame changes).
- This project takes the map at one lambda (the flip point, or a fixed L2 level). That is closest to the single-frame form in the gifsplanation code.

### 2.2 Cohen 2025: where the nudge acts in the VQ-GAN

Answer: after quantization, with no second quantization. This matches `V3-post`.

Evidence:

- The paper text (S2, Sections 2 and 3) says only that the gradient goes to "the latent space" of the VQ-GAN. It does not name `z_e` or `z_q`.
- The official code decides it. In `ct_counterfactuals/ae.py` (commit `b3075a0`), `VQGAN.encode` returns `self.model.encode(x)[0]`. In the taming-transformers `VQModel` (the agent read the copy in the latentshift repository, `taming_transformers/taming/models/vqgan.py`, lines 55-64), `encode` runs encoder, `quant_conv` and the quantizer, and element `[0]` is `quant`, the quantized latent. `VQGAN.decode` calls `self.model.decode(z)`, which runs `post_quant_conv` and the decoder only. It does not call the quantizer.
- Thus `z = z_q`, the gradient goes from `f` through the decoder to `z_q`, and `z_q + lambda * d` goes to the decoder without a snap to the codebook. This is `V3-post`, not `V1-requant` and not `V2-bypass`.
- The latentshift library uses the same wrapper for its VQ-GAN models (`latentshift/autoencoders.py`, `VQGAN.encode` and `decode`; the vendored `taming/models/vqgan.py`, lines 55-64).
- The gifsplanation repository also has an ImageNet notebook (`imagenet/dalle.ipynb`) with the DALL-E discrete VAE. There, `encode` takes the arg-max code and makes a one-hot tensor. The nudge acts on the one-hot tensor, and `decode` does not quantize again. This is a third form: a nudge in code-probability space, not in embedding space. It is a notebook, not a paper.

### 2.3 Adebayo: the model randomization test and the metrics

Test (S3, Section 3):

- Compare the map from the trained model with the map from the same architecture with random weights. If the maps are similar, the method does not depend on the model.
- Cascading randomization (Section 3.1): re-initialize layers one after the other, from the top (output) layer to the bottom.
- Independent randomization (Section 3.2): re-initialize one layer at a time, keep the others.
- Re-initialization uses a truncated normal distribution; the result was the same with a uniform distribution (Appendix B). For the MNIST CNN the standard deviation was 0.01.
- A second test, data randomization (Section 4), trains the model on permuted labels. This project does not run it.

Metrics (S3, Section 2.2 and Appendix B):

- Spearman rank correlation of the absolute maps.
- Spearman rank correlation of the signed maps ("diverging").
- SSIM (window 5) and Pearson correlation of HOG features (16x16 pixels per cell), on ImageNet maps only.
- Calibration (Appendix B): a map against a random mask gives similarity near zero on all four metrics. This gives a reference for "no similarity".

Use in this project:

- H3 uses a full re-initialization of `f` and the Spearman correlation of maps. Difference maps are absolute, so the absolute-value Spearman is the matching metric.
- S1 already ran the cascading test on `latentshift-max` maps (S1, Section 4.5, Figure 5, Appendix H). It used Spearman correlation on 40 NIH images and took absolute values of all maps. In S1, the Latent Shift map lost correlation fastest of the four methods.

### 2.4 PneumoniaMNIST facts

| Item | Value | Source and place |
|---|---|---|
| Task | Binary: pneumonia against normal | S5a, section "PneumoniaMNIST" |
| Label values | `0` = normal, `1` = pneumonia | S5b, `medmnist/info.py`, key `pneumoniamnist`, field `label` |
| Total images | 5,856 | S5a, Table 1; medmnist.com `data.js` |
| Split (train / val / test) | 4,708 / 524 / 624 | S5a, Table 1; `info.py` field `n_samples` |
| How the splits were made | Source training set split 9:1 into train and val. Source validation set used as test. | S5a, section "PneumoniaMNIST" |
| Patients | Paediatric. Exact age range `not verified`. | S5a ("pediatric chest X-Ray images"); S5c abstract and MeSH "Child" |
| Patient independence | Source train and test hold independent patients. MedMNIST does not say that its 9:1 train/val split keeps patients apart. | S5c Mendeley record; S5a |
| Pre-processing | Center-crop to the short edge, resize. Source sizes (384-2,916) x (127-2,713). | S5a; S5b `on_medmnist_plus.md` |
| 64x64 file | `pneumoniamnist_64.npz`, same splits and indices as the 28x28 version | S5b `info.py` field `url_64`; `on_medmnist_plus.md` |
| Licence | CC BY 4.0 | medmnist.com `data.js`; `info.py` field `license`; Mendeley record |
| Use | Not for clinical use (medmnist.com). Research use only (Mendeley record). | S5a/S5b; S5c |
| Class balance | Not given in any opened source. | The data loader must count it and write it to `results/*.json`. This file types no count. |

The MedMNIST v2 benchmark table (S5a, Table 2) gives test AUC values for PneumoniaMNIST at 28x28 and 224x224. Gate G1 (AUC >= 0.90) is below those values. The report can say this, but it must cite S5a for those numbers and not mix them with project results.

## 3. What is already done

Prior work already did these parts of this project:

- The nudge `d_grad` on a continuous autoencoder, for a frozen chest X-ray classifier, with an image sequence and a difference map against the reconstruction `x_0`. This is S1 (Eq. 1-2, Section 3.2). The `AE` baseline with `d_grad` is a small-scale copy of S1.
- A comparison with input gradient and Integrated Gradients. S1 did it with IoU against expert boxes (Section 3.3, Table 1).
- The model randomization sanity check on Latent Shift maps with Spearman correlation. S1 did it (Section 4.5, Appendix H). H3 repeats it with a full re-initialization.
- Latent Shift on a codebook model. S2 did it with a VQ-GAN on CT slices. Its code nudges `z_q` and decodes without a second quantization, which is `V3-post`. The latentshift library does the same for its VQ-GAN models.
- A nudge of one-hot codes in a discrete VAE (DALL-E), in a notebook in the S1 repository.

The opened sources do not do these parts. They stay open for this project:

- A comparison of nudge variants relative to the quantizer (`V1-requant`, `V2-bypass`, `V3-post`) with the same classifier and the `AE` baseline. S2 uses one variant and does not say why. No opened source measures what quantization does to the nudge (H4).
- The class-centroid direction `d_centroid` as a nudge. No opened source tests it. The prereg predicts that it fails H3, because it does not use `f`.
- A random latent direction at a matched pixel change as a control (H1). S1 and S2 do not use one.
- A planted feature with a known mask as ground truth for localisation (H2). S1 uses expert boxes and says that IoU may not measure explanation quality.
- A re-encoding test of plausibility (H5).
- A code-swap explanation (`V4-swap`), which only a codebook model can give.

This file did not search the wider literature. Other work can exist on these open points. The report must say "the opened sources do not test X", not "no prior work tests X".

## 4. Notes for the method and the report

- `V3-post` is the prereg primary variant. It is also the variant of S2. The report can say that the headline variant matches prior work.
- `V1-requant` uses the straight-through gradient (S4, Section 3.2). The report must say that this `d_grad` is an approximation.
- S1 searches lambda for a change in prediction. This project matches pixel change. The report must name this difference.
- Licences of the code: GitHub reports "Other" for the latentshift repository (the agent did not read its `LICENSE` file). The ct-counterfactuals `LICENSE` file is CC BY-NC 4.0. This project reads these repositories and does not copy code from them.
