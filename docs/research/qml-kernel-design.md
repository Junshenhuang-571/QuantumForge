# Quantum kernel QML layer — design comparison

## Scope

This report records the primary-source comparison made before implementing
`src/qml.rs`. It is not a claim that QuantumForge is equivalent to PennyLane or
Qiskit Machine Learning. Sources were read from the projects' GitHub pages and
the QuASK paper on arXiv; the [Sources](#sources) block is generated from the
citation ledger used during retrieval.

## What the established implementations do

PennyLane's `qml.kernels` module creates embedding kernels from an ansatz
template, provides convenience methods for kernel matrices intended for
scikit-learn, applies post-processing when a sampled kernel matrix is not
positive semidefinite, and defines kernel quality measures including
polarization and kernel-target alignment.[1]

Qiskit Machine Learning's quantum kernel tutorial encodes each data point with
a ZZ-style feature map, estimates the fidelity by applying the inverse feature
map and reading the all-zero probability, builds train and test kernel matrices,
and passes them to a classical SVM as a precomputed kernel.[2] This is the
circuit-level definition `K(x, y) = |<phi(x)|phi(y)>|^2`.

The QuASK paper makes the reproducibility case for a dedicated research
framework: researchers otherwise integrate simulators, ML libraries, analysis
and plotting by hand, and long integration scripts both introduce bugs and make
experiments hard for others to reproduce. It puts particular emphasis on
quantum kernel techniques and provides dataset acquisition, preprocessing,
kernel implementation and analysis in one workflow.[3]

## Design decisions for QuantumForge

These are observations translated into this crate's contract, not claims of
novelty:

1. **Kernel matrix first.** A small research layer needs `K = |<phi(x)|phi(y)>|^2`
   and a matrix builder, following the precomputed-matrix workflow in the
   Qiskit tutorial and PennyLane's kernel helpers.[1][2]
2. **Feature maps are first-class.** The first slice implements `Angle` (one
   `Rx` per feature) and `Zz` (Hadamards, `Rz`, CNOT chain, `Rz`). Both take a
   feature row and return a `Circuit`, so a researcher can inspect or modify
   the encoding.
3. **Exact and sampled paths.** The exact path computes the amplitude inner
   product. The sampled path applies the inverse of the second feature map and
   estimates the all-zero probability from seeded shots. It records shots and
   seed in the kernel configuration.
4. **Duplicate convention.** Identical rows return exactly `1.0` even in
   sampled mode. This mirrors the `evaluate_duplicates = off_diagonal`
   behaviour in Qiskit ML: evaluating a diagonal by shots adds noise without
   information (search-result evidence from the Qiskit ML release notes).
5. **Kernel quality in the crate.** `kernel_target_alignment` is the normalized
   Frobenius inner product of `K` with `y y^T`, bounded by `[-1, 1]`.
   PennyLane's kernel module explicitly includes kernel-target alignment as a
   dataset-relative quality measure.[1]
6. **A complete experiment needs a classical head.** `KernelRidgeModel` fits
   `(K + lambda I) alpha = y` and predicts `+/-1` labels. Without this, a
   quantum kernel is only a matrix; with it, a researcher can run an end-to-end
   classification experiment and report seed, shots and regularization.

## Explicit non-goals

- No trainable quantum kernel, no SVM with hinge loss, and no automatic
  correction of non-PSD sampled matrices in this slice. PennyLane documents
  such post-processing; it is deliberately left for a later ticket.[1]
- No dataset download or plotting. QuASK bundles those because its goal is a
  complete experiment pipeline; this crate supplies the simulation layer.[3]
- No claim of quantum advantage. The kernel can be classically simulated here
  by design; the value is reproducibility and transparent conventions.

## Sources

[1] https://github.com/PennyLaneAI/pennylane/pull/1102 — PennyLane qml.kernels PR
[2] https://github.com/qiskit-community/qiskit-machine-learning/blob/main/docs/tutorials/03_quantum_kernel.ipynb — Qiskit ML quantum kernel tutorial
[3] https://arxiv.org/html/2206.15284v2 — QuASK framework paper
