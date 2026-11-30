# Good first issues

Live issues: [#4](https://github.com/Junshenhuang-571/QuantumForge/issues/4), [#5](https://github.com/Junshenhuang-571/QuantumForge/issues/5), [#6](https://github.com/Junshenhuang-571/QuantumForge/issues/6), [#7](https://github.com/Junshenhuang-571/QuantumForge/issues/7), [#8](https://github.com/Junshenhuang-571/QuantumForge/issues/8), [#9](https://github.com/Junshenhuang-571/QuantumForge/issues/9). The bodies below are the original drafts.

These are drafted issue bodies, ready to open on GitHub. Each is scoped to a
single deliverable and includes the evidence required to close it.

## 1. Restore the diagonal after sampled PSD repair

`stabilize_kernel_matrix(..., PsdMethod::Clip)` can change the diagonal away
from one. Add `fix_diagonal: bool` that rescales the repaired matrix so
`K[i][i] = 1`, following PennyLane's `closest_psd_matrix` option, and disclose
when rescaling happened. Close with: tests for a non-PSD matrix and a
CHANGELOG entry.

## 2. Quantum natural gradient optimizer

Add `train_binary_classifier_qng` using `quantum_fisher_matrix` and
`quantum_natural_gradient` inside the existing Adam loop. Close with: a
parameter-shift comparison on a two-parameter circuit, the QFIM convention
documented, and no claim of faster convergence unless measured.

## 3. QML tutorial notebook

Write a deterministic Python notebook that builds a kernel matrix, repairs it,
fits ridge and reports accuracy against an RBF baseline. Use the same dataset
as `tools/benchmark_qml.py`. Close with: a notebook, a README link and a note
that it is not an advantage demo.

## 4. QC-Devs integral adapter

Implement the Python adapter in
[`docs/qcdevs-integration-proposal.md`](qcdevs-integration-proposal.md).
Close with: H2 and two-site Hubbard round-trip tests and a cited design note.

## 5. Reservoir NARMA benchmark

Add a NARMA-10 task to `tools/benchmark_qml.py` with the same seed/shot
reporting as the sine task. Close with: JSON artifact updated and the measured
comparison to a lag-feature ridge baseline, win or lose.

## 6. Experimental namespace cleanup

Move `hardware::{ibm,ionq,rigetti}` behind an `experimental` feature or module
path. Close with: docs stating they are scaffolds, a compile check without the
feature, and no silence about the change in the CHANGELOG.
