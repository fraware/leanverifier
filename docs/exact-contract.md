# Exact verification and independent review

Research preview. For rational affine binary classifiers, a nonnegative rational radius and a closed coordinate box, define the positive class by score > 0. Put s = score at the reference input and d = radius times the sum of absolute weights. The exact decision is stable iff s − d > 0 or s + d ≤ 0. The corner proof is in [ExactBox.lean](../LeanVerifier/Theorem/ExactBox.lean).

## Contract

Model and request files retain their v1 schemas. Omit the flag for the original strict result v1. Its exit 2 is inconclusive. Use a fresh output directory for each run.

| Command | Meaning of success |
|---|---|
| generate --exact | Exit 0 writes Lean source only. No verdict. |
| verify --exact | Exit 0 verified proves local stability. Exit 9 refuted proves its negation. |
| inspect | Exit 0 checks bundle consistency, including exact source regeneration and the deterministic corner. |
| inspect --rerun | Exit 0 means the repeated verification agreed with the original decision, including for a refutation. |

Both exact conclusions require successful compilation and the qualified axiom audit of eps_nonneg and certified. The [v2 result](../schemas/result.v2.schema.json) identifies robust_iff_endpoints. Only a refutation has a counterexample, expressed as rational input coordinates. Python moves against each weight for a positive center and with each weight otherwise, treating zero weights as nonnegative. It checks the label changes. Lean proves non-invariance through the equivalence and separately proves box membership and label change for the literal witness. Inspection recomputes the JSON witness in Python and compares the entire regenerated Lean source. The axiom report preserves the declaration-level output. Inspection trusts the local implementation and checks consistency only. Checksums do not authenticate the producer. Replay uses canonical JSON to regenerate code and never runs supplied bundle source.

Codes 3 to 8 indicate input, build, audit, digest, internal or timeout failures. No mathematical conclusion follows. Large dimensions or fractions might exceed resource limits. Exact rational semantics do not cover floating-point deployment, data fidelity, training or correctness against ground truth.

## Two review cases

Use weights [1, −1], bias zero and radius 1/2. For x = (1, 0), the minimizing corner (1/2, 1/2) scores zero and changes the label. For x = (−1, 0), the maximum is zero and the whole box remains false. Both default checks return exit 2. Run the following in a fresh checkout with the pinned Lean toolchain and uv.

```bash
uv sync --frozen --all-extras
lake build
uv run python scripts/audit_axioms.py
uv run python -m pytest tests/integration/test_exact.py tests/integration/test_iris.py -v
```

For manual auditing of an exact generated file, pass --exact alongside --generated to scripts/audit_axioms.py.

## Independent review assignments

1. Derive a specification from the score and closed-ball definitions before reading the proof. Compare it with the elaborated theorem. Examine zero radius, constant scores, both equality cases, arbitrary dimension and the relation of attainable corners to the universal quantifier.
2. Independently trace model digest, request digest, rational literals, theorem polarity, permitted dependencies and the bundle replay. Check a refutation with a changed witness and regenerated checksums. Confirm that a failed build or audit yields no verdict.

Record the exact Git SHA, toolchain, conflicts, commands, findings and explicit scope of approval using the [formal review template](program/review/templates/formal-packet.md). Report LV-C007 and LV-C009 separately. Include the input translation boundary in the [generator packet](program/review/templates/generator-packet.md). CI and self-review do not count as external sign-off.

## Larger exact modules

Above eight features, exact generation uses length-indexed Fin.cons vectors and unfolds the sums before normalizing rational expressions. These generated modules use a finite four-million-heartbeat elaboration budget and a recursion-depth limit of 4096. Time and input size limits still apply. The schema ceiling is not a compilation guarantee. Reproduce earlier bundles with the original generator revision because inspection compares source bytes. The legacy strict generator is unchanged.

## Range restrictions in Lean

For a reference x in [l,u] and ε ≥ 0, intersect each coordinate with [xᵢ−ε,xᵢ+ε].
Write m for the vector of interval midpoints and h for the half-widths.
[RangeBox.lean](../LeanVerifier/Theorem/RangeBox.lean) proves that m + h ⊙ t
for t in the closed unit cube covers exactly the intersection. Fixed coordinates
use tᵢ = 0 in the reverse map. Multiple unit points then represent the same input.

The normalized classifier has weights w ⊙ h and bias score(m).
Its score on t equals the original score on the represented input.
The theorem `range_robust_iff` equates label preservation relative to x with
unit-box robustness relative to zero. Both references belong to the represented
box, even when clipping shifts the midpoint. Applying `robust_iff_endpoints`
retains the strict lower and non-strict upper tests. This is a library theorem.
The CLI request format still specifies a full closed ball.
