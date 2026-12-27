# Reproduce two Iris classifiers

Data credit goes to R. A. Fisher, [Iris, UCI Machine Learning Repository](https://doi.org/10.24432/C56C76), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The CSV is the [scikit-learn 1.8.0 copy](https://github.com/scikit-learn/scikit-learn/blob/1.8.0/sklearn/datasets/data/iris.csv), including that project's corrections and integer labels. The file is unmodified. The data license is separate from the software license.

From the repository root, run `python scripts/iris_replay.py` with Python 3.11+. It checks the source digest, retrains both models and compares all six JSON files byte for byte. To rebuild separately, add `--write /tmp/iris-new` using a fresh path.

## Design

Use petal length and width in centimetres, read as exact rationals. For each adjacent species pair (0 setosa, 1 versicolor, 2 virginica), hold out zero-based rows divisible by five. Compute the two centroids a and b on the remaining 40 observations per class. Predict the higher index exactly when the squared distance to a exceeds the squared distance to b. Expanding this difference gives weights 2(b−a) and bias ‖a‖²−‖b‖². Ties go to the lower class.

Allow both measurements to change independently by at most 1/10 cm. This illustrative radius is not a calibrated measurement error. Compare the affine endpoints with all four corners using direct squared distances. Each request selects the first held-out row in its pair. The two tasks reuse the versicolor observations. Keep their denominators separate.

| Pair | Correct | Stable | Correct and stable |
|---|---:|---:|---:|
| 0 vs 1 | 20/20 | 20/20 | 20/20 |
| 1 vs 2 | 19/20 | 19/20 | 19/20 |

At row 70 the second classifier predicts virginica for a versicolor observation. Its score is 153/10000. Moving (4.8, 1.8) to (4.7, 1.7) changes the score to −3677/10000 and reverses the label. Accuracy and stability are distinct even though the counts coincide here.

## Check in Lean

Run `uv sync --frozen --all-extras`, `lake build` and `uv run python -m pytest tests/integration/test_iris.py`. The test constructs 40 concrete goals from the rational fixtures and checks each score and local robustness proposition (or its negation) plus the axiom inventory. The Python training, data provenance, fixture translation and empirical counts remain outside Lean. Reproducing this split provides no population guarantee.

For a separate CLI evidence bundle run `uv run leanverifier verify --model examples/iris/1-2-model.json --request examples/iris/1-2-request.json --output /tmp/iris-example`. This checks the selected row only, using the existing strict certificate path.
