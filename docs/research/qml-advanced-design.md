# Advanced QML layer — design comparison

This report records the primary-source comparison made before adding PSD
repair, QNG utilities and the variational-classifier Python surface.

## PSD repair

PennyLane's `threshold_matrix` symmetrises nothing but clamps negative
eigenvalues to zero and reconstructs `V diag(max(lambda, 0)) V^T`; the docs
state this is the closest PSD matrix in any unitarily invariant norm [1].
Its `closest_psd_matrix` also offers an SDP variant that fixes the diagonal to
one, with CVXOPT as the default solver [2].

QuantumForge implements two explicit modes:

- `PsdMethod::Clip` — symmetrise, then clip negative eigenvalues, matching the
  documented `threshold_matrix` behaviour [1].
- `PsdMethod::Shift` — symmetrise, then add `-min(lambda) + 1e-12` to the
  diagonal. This preserves eigenvectors but changes the diagonal.

The function returns the smallest eigenvalue so a caller can report whether
repair was necessary. It does not silently force the diagonal back to one.

## Quantum natural gradient

PennyLane defines the QFIM from the fidelity between nearby pure states and
states that `quantum_fisher` equals the metric tensor multiplied by four [3].
`QNGOptimizer` uses a block-diagonal approximation to the Fubini–Study metric
and applies the pseudoinverse to the gradient [4].

QuantumForge implements the full pure-state QFIM with finite differences:

`F_ij = 4 Re(<d_i psi|d_j psi> - <d_i psi|psi><psi|d_j psi>)`

and `(F + alpha I)^-1 grad` via the crate's partial-pivoting solver. This is
smaller in scope than PennyLane's block-diagonal hardware-efficient variant [4],
but the convention matches [3]. A single-`Ry` parameter has `F = 1`, which the
tests assert.

## Variational classifier

The classifier itself already existed in `ParameterizedCircuit` as
`train_binary_classifier_adam`, with binary cross-entropy and parameter-shift
gradients. The gap was that Python could not reach it. The new
`train_binary_classifier` method on `ParameterizedCircuit` mirrors the Rust API
with a learning rate, epochs, batch size and seed.

## Provenance

`ExperimentReport` carries crate version, caller-supplied git SHA, seed, shots,
configuration, alpha, record count and elapsed microseconds, and serialises to
JSON. The benchmark script creates one report per experiment and embeds it in
the artifact, so the JSON states the conditions instead of leaving them in the
prose.

## Sources

[1] https://docs.pennylane.ai/en/stable/_modules/pennylane/kernels/postprocessing.html — PennyLane kernel postprocessing source
[2] https://docs.pennylane.ai/en/stable/code/api/pennylane.kernels.closest_psd_matrix.html — PennyLane closest_psd_matrix
[3] https://docs.pennylane.ai/en/stable/code/api/pennylane.gradients.quantum_fisher.html — PennyLane quantum_fisher
[4] https://docs.pennylane.ai/en/stable/code/api/pennylane.QNGOptimizer.html — PennyLane QNGOptimizer
