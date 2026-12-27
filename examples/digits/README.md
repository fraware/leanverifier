# Does a counterexample stay inside the measurement range?

For the 64-feature classifier trained to distinguish 3 from 8 in fold 0, row 123 is an 8. At radius 2 the unconstrained minimum score is −212237673. Restrict each coordinate to [0,16] and the minimum becomes 25686498365. Every label-changing input in that box must leave the measurement range in at least one coordinate. Magnitudes reflect integer scaling of the model. Only their signs matter.

## Replay

From the checkout run the following with Python 3.11+. The first command needs only the standard library. The remaining checks need uv, elan, the pinned Lean toolchain and mathlib.

```bash
python -I -S scripts/digits_replay.py
uv sync --frozen --all-extras
lake build
uv run python -m pytest tests/integration/test_digits.py -v
uv run leanverifier verify --exact --model examples/digits/64-flip-model.json --request examples/digits/64-flip-request.json --output ./digits-evidence
```

The last command expects exit 9 for a proved label change. Run `uv run leanverifier inspect ./digits-evidence --rerun` separately. Use a fresh output directory. To regenerate all records outside the checkout, add `--write /tmp/new-digits` to the first command with an unused path.

## Study design

The source is E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://doi.org/10.24432/C50P49), UCI, 1998, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV is the uncompressed [scikit-learn 1.8.0 copy](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/datasets/data/digits.csv.gz) of the original test partition. We resplit these 1,797 records for cross-validation. These results are neither official test scores nor estimates of generalization to unseen writers.

For each digit separately assign successive occurrences to folds 0 through 4 cyclically. For every unordered digit pair and held-out fold, train nearest-centroid classifiers on the other four folds. Use the original 64 counts and, separately, 16 sums of disjoint 2×2 blocks. In each representation expand the difference of squared distances into an affine score. Clear denominators by a positive factor. Predict the higher digit on a strictly positive score. All 450 fits and decisions use integer arithmetic.

Each record is evaluated against nine alternative labels. Counts pool 16,173 paired decisions per representation per radius. The same records and training data recur. Treat these as descriptive paired comparisons. Each pooled coordinate moves by up to four times the original radius. The bounded variant intersects the pooled interval with [0,64] or each original interval with [0,16]. For pooled features this is a feature-space restriction, not the exact image of clipping individual pixels before pooling.

| Features | Radius per original coordinate | Correct | Stable | Correct and stable | Stable within range | Correct and stable within range |
|---:|---:|---:|---:|---:|---:|---:|
| 16 | 1 | 15498 | 13574 | 13426 | 13723 | 13555 |
| 16 | 2 | 15498 | 8364 | 8338 | 8903 | 8864 |
| 16 | 3 | 15498 | 2866 | 2860 | 3586 | 3576 |
| 64 | 1 | 15864 | 15301 | 15213 | 15488 | 15373 |
| 64 | 2 | 15864 | 13358 | 13336 | 14048 | 14013 |
| 64 | 3 | 15864 | 9303 | 9299 | 10838 | 10828 |

At radius 2 the range restriction removes 690 of 2,815 apparent failures for the original features. This says nothing about whether any remaining perturbed vector resembles actual handwriting. Radii are exploratory.

## What enters Lean

The script checks every reference and both unconstrained endpoints against direct squared distances. It evaluates clipped endpoints by the same distance rule. The per-pair fold counts are in pair_folds.json. The integration test retrains and compares the fixture bytes. It runs the exact CLI on the first stable and first unstable held-out rows in file order for 3 versus 8, fold 0, radius 2, separately at each dimension. Selection is illustrative and conditioned on the outcome.

The fifth CLI check uses the normalized unit box for row 123. A separate [Lean regression](../../tests/integration/test_range_box.py) starts from the original weights and pixels. It computes the clipped lower score of 25,686,498,365 and proves label preservation for every rational point within radius 2 and [0,16] in every coordinate. Run `uv run pytest tests/integration/test_range_box.py` after `lake build`. The [normalization theorem](../../LeanVerifier/Theorem/RangeBox.lean) covers arbitrary dimensions and fixed coordinates. Data provenance, training, JSON translation and aggregate counts remain outside the proof. The CLI retains its original closed-box semantics.

## Replay all radius-two reversals

The 64-feature study has 690 decisions on 516 distinct images where an unrestricted
label change exists and the range-restricted label is constant. Of these decisions,
677 agree with the dataset label and 13 preserve an incorrect prediction. Each
image participates in nine pairwise tasks. These counts describe the fixed split.

After `lake build`, run
`uv run python -m pytest tests/integration/test_digit_certificates.py`.
For inspectable sources, run
`uv run python -m scripts.digit_certificates --out /tmp/digit-proofs` with a fresh
directory and check any file with `lake env lean /tmp/digit-proofs/Batch000.lean`.
The suffix is the starting offset in fold, class pair and CSV row order.
Each declaration name encodes fold, lower digit, upper digit and zero-based row.

[The Lean checker](../../scripts/DigitCertificate.lean) doubles the clipped midpoint
score and radius to avoid division. It proves that its integer comparisons imply
both verdicts over rational inputs using the exact endpoint and normalization
theorems. Each generated theorem checks length, input range, unrestricted
non-robustness and restricted robustness. The integration test audits each theorem's
axioms. The [generator](../../scripts/digit_certificates.py) independently recomputes
the pair-fold totals and the test pins the ordered population digest. Training,
dataset identity, selection completeness and label accuracy remain Python checks.

## Full population and training proof

Run `uv run python -m pytest tests/integration/test_digit_study.py` after
`lake build`. To inspect the standalone theorem, choose an unused output path.

```bash
uv run python -m scripts.digit_study /tmp/Study.lean
lake env lean -j2 /tmp/Study.lean
```

[DigitStudy.lean](../../scripts/DigitStudy.lean) defines the experiment over
within-class lists in CSV order. Lean uses occurrence modulo five to select the
test fold and the complementary training rows. It checks all 50 class counts
and coordinate sums. For each of 225 fits it checks the exported integer
weights and bias up to a strictly positive divisor. For every rational query,
the affine classifier selects the higher digit exactly when its squared
distance to that centroid is smaller. Ties go to the lower digit.

`Population.population` checks the ordered schedule against all five folds
and every pair of distinct digits in ascending order. Each job evaluates
every held-out row of its two classes. Its six proposed counts are checked
by kernel reduction before Lean sums them. In order they are the number of
decisions, correct predictions, full-box stable predictions, correct and
full-box stable predictions, clipped stable predictions, and correct and
clipped stable predictions. The proof covers the original 64 features at
radius two. It includes the earlier 690 cases through the complete schedule.

The [generator](../../scripts/digit_study.py) reads the pinned CSV, groups
rows by label and emits literals. That transcription, the source labels,
and the comparison to the two published 64-feature JSON exports remain
outside Lean. The study does not establish writer independence or robustness
to real-world transformations. The separate 690-case replay above retains
its original selection boundary.
