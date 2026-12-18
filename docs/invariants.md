# Invariants (guide section 6, D4)

Tests: `tests/test_invariants.py`. CPU, about 10 s. A BROKEN row has a test marked `xfail(strict=True)`.

| # | Invariant | Status | Test or counterexample |
|---|---|---|---|
| 1 | lambda = 0 returns x_0 exactly | PROVEN | `test_lambda_zero_returns_x0_exactly` (all 4 variants) |
| 2 | Quantizer output is always a codebook row | PROVEN | `test_quantizer_output_is_codebook_row_and_index_in_range` |
| 3 | Code indices are in range | PROVEN | `test_quantizer_output_is_codebook_row_and_index_in_range` |
| 4 | Q is idempotent | BROKEN in general; PROVEN on the 6 trained codebooks | `test_quantizer_idempotent_on_adversarial_codebooks` (xfail): near-duplicate rows with large norm, float32 expanded distance. `test_quantizer_idempotent_on_trained_codebooks` passes. |
| 5 | d_rand has the same norm as d_grad | PROVEN; weak case BROKEN | `test_d_rand_has_norm_of_d_grad`. When f saturates, d_grad = 0 and d_rand = 0, which is not a random direction: `test_d_rand_is_nonzero_when_f_saturates` (xfail). Real seed 1: 1 image. |
| 6 | Opposite nudges give opposite first-order change in f | PROVEN on 8 fixed cases; BROKEN at a kink | `test_opposite_nudges_give_opposite_first_order_change`. Counterexample: V3-post, seed 2, random weights, eps 1e-7: +1.72e-12 against -1.32e-12 (ReLU or max-pool kink). V1 is excluded: it is a staircase. |
| 7 | No test index in any training set | PROVEN | `test_no_test_image_in_train_or_val` (image hashes), `test_training_code_reads_only_train_and_val` |
| 8 | Results are identical for a fixed seed | PROVEN | `test_results_identical_for_fixed_seed` (full `run_variant`, twice). Also decisions.md 02:40: a full rerun of real seed 0 gave the same JSON. |
| 9 | Images stay in [0, 1] | PROVEN | `test_rendered_images_stay_in_unit_interval` (latent steps up to 1e4) |
| 10 | Difference maps use x_0, not x | PROVEN | `test_difference_maps_use_x0_and_models_stay_frozen` (records each reference in `run_variant`, H2 and H3) |
| 11 | Planted mask position matches the patch position | PROVEN | `test_planted_patch_is_inside_mask`, `test_planted_positives_differ_from_source_only_inside_mask` (real val and test data) |
| 12 | f weights do not change during an explanation call | PROVEN | `test_difference_maps_use_x0_and_models_stay_frozen` (f, f_rand and the autoencoder, with BatchNorm buffers), `test_attribution_does_not_change_f` |

Extra invariants found in the code:

| # | Invariant | Status | Test or counterexample |
|---|---|---|---|
| 13 | The H3 direction for d_rand (and d_centroid, up to sign) does not depend on f | PROVEN (design property) | `test_h3_d_rand_direction_does_not_depend_on_f`. Thus H3 for d_rand is 1 by construction. |
| 14 | A reported p value is > 0 | BROKEN | `test_wilcoxon_p_is_not_rounded_to_zero` (xfail): float32 input to `wilcoxon` underflows. |
| 15 | H4 "monotone" accepts flat steps and rejects a path that turns back | PROVEN | `test_monotone_rejects_u_shaped_path_and_accepts_flat_steps` |

Count: 12 minimum invariants. 9 PROVEN without condition. 3 PROVEN with a BROKEN edge case (rows 4, 5, 6).
D3: buglog lines 1, bug property tests 1. Two `fix(video)` commits have no buglog line (see `docs/review.md`).
