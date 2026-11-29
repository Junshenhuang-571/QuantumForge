# Quantum kernel learning

Module: [`quantumforge::qml`](https://docs.rs/quantumforge/latest/quantumforge/qml/)
· Tests: `tests/qml.rs` · Design comparison: [`docs/research/qml-kernel-design.md`](../research/qml-kernel-design.md)

This is a research layer, not a claim of quantum advantage. Every circuit is
classically simulated here, and the value is transparent conventions,
reproducible seeds and an end-to-end workflow you can inspect.

## What it computes

For a feature map `phi`, the kernel is the fidelity

```
K(x, y) = |<phi(x)|phi(y)>|^2
```

with two estimation modes:

- `KernelMode::Exact` computes the amplitude inner product directly. No noise.
- `KernelMode::Sampled { shots, seed }` applies the inverse feature map for `y`
  after encoding `x`, then estimates the all-zero probability from seeded
  shots. Identical rows return exactly `1.0`, following the `off_diagonal`
  duplicate convention in Qiskit Machine Learning.

## Feature maps

- `FeatureMap::Angle` — one `Rx` rotation per feature on `|0...0>`.
  For one feature, `K(x, y) = cos^2((x-y)/2)`, which the tests verify against
  the closed form.
- `FeatureMap::Zz` — Hadamards, per-feature `Rz`, a nearest-neighbour CNOT
  chain, then per-feature `Rz`. This is the ZZ feature map used in the standard
  Qiskit kernel tutorial.

## Complete experiment

```rust
use quantumforge::qml::{
    kernel_target_alignment, FeatureMap, KernelMode, KernelRidgeModel, QuantumKernel,
};

let rows = vec![vec![-1.0], vec![1.0], vec![0.5]];
let labels = [-1i8, 1, 1];
let kernel = QuantumKernel {
    feature_map: FeatureMap::Angle,
    mode: KernelMode::Exact,
};
let matrix = kernel.matrix(&rows, &rows).unwrap();
let alignment = kernel_target_alignment(&matrix, &labels).unwrap();
let model = KernelRidgeModel::fit(&matrix, &labels, 1e-6).unwrap();
let predictions = model.predict_classes(&matrix).unwrap();
```

`kernel_target_alignment` is the normalized Frobenius inner product between
`K` and `y y^T`, bounded by `[-1, 1]`. `KernelRidgeModel` solves
`(K + lambda I) alpha = y` and predicts `+1/-1` labels. The solver uses
Gaussian elimination with partial pivoting and rejects a singular matrix
rather than returning a fabricated answer.

## Python

```python
import quantumforge as qf

rows = [[-1.0], [1.0], [0.5]]
labels = [-1, 1, 1]
K = qf.quantum_kernel_matrix(rows, "angle", 0, 0)
alignment = qf.kernel_target_alignment(K, labels)
model = qf.kernel_ridge_fit(K, labels, 1e-6)
print(model.predict_classes(K), alignment)
```

`shots=0` selects exact estimation; a positive count selects seeded sampling.
`quantum_kernel_value`, `kernel_target_alignment`, `kernel_ridge_fit` and
`KernelRidgeModel` are exported from the Python package.

## Reporting contract

Report the feature map, number of qubits, shots, seed, regularization and the
classical head with every result. A quantum kernel is not automatically better
than a classical kernel, and this slice deliberately omits trainable kernels,
non-PSD repair, SVM hinge loss and dataset download/plotting.
