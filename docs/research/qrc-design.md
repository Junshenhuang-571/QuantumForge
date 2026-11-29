# Quantum reservoir computing layer — design comparison

## Scope

This report records the GitHub/primary-source comparison made before
implementing `src/qrc.rs`. It is not a claim of quantum advantage or
equivalence to the cited projects.

## What the established implementations do

QuantumReservoirPy defines a reservoir as a class with explicit injection,
washout, feature-extraction and readout interfaces, so a time-series workflow
can swap each stage independently.[1]

IQM's `Q_Reservoir` demonstrates the core QRC contract directly: a fixed
quantum circuit produces features and a trained classical linear layer solves
the task with ordinary least squares; its experiments cover NARMA and short-term
memory benchmarks.[2] `qreservoir` packages the same idea as a lightweight
extreme-learning library over qulacs, separating reservoir simulation from the
trainable head.[4] QuaRK couples a hardware-realistic reservoir featurizer to a
kernel readout and uses Qiskit with two A100 GPUs for its published
experiments.[5]

The 2026 QRC review gives the standard readout equation
`W_out = Y_tr Z_tr^T (Z_tr Z_tr^T + beta I)^-1` and states what must be
reported: library versions, backend/transpilation or simulator method,
precision, shots, reservoir configuration, observables, washout and readout
solver.[3] That reporting list is the main reason this layer records its
configuration explicitly.

## Design decisions for QuantumForge

- **Fixed dynamics, trained head only.** `QuantumReservoir` has no trainable
  quantum parameters. Each step applies Hadamards, input `Rx` rotations, seeded
  fixed `Rz` rotations and a nearest-neighbour CZ chain to a retained state.
  Only `RidgeReadout` is fitted.[2][4]
- **Injection, washout, features, readout.** `step` injects one time step;
  `run` discards the configured washout; `features_from_state` extracts local
  `⟨Z_i⟩` values and optional all-pair `⟨Z_i Z_j⟩` products; `RidgeReadout`
  solves `(Z^T Z + alpha I) w = Z^T y`.[1][3]
- **Seeded and inspectable.** Local rotations come from a splitmix64 stream
  derived from the seed. The config records qubits, seed, washout, layers and
  quadratic augmentation, and is returned by `config()`.
- **Bounded size.** The initial slice allows 1–16 qubits so an exact
  state-vector reservoir stays local. Larger reservoirs need an MPS or
  stabilizer backend, which is a separate ticket.

## Explicit non-goals

- No hardware execution, transpilation, calibration ingestion or noise model
  fitting. The review treats these as reportable execution settings, not
  optional details.[3]
- No kernel readout, trained quantum parameters, chaotic-system benchmarks or
  cross-validation for `alpha`. QuaRK's kernel readout and the published
  NARMA/volatility pipelines are separate research systems.[2][5]
- No claim that this reservoir beats an echo-state network. The supplied tests
  check determinism, dimensionality, residual memory and readout recovery on a
  synthetic target — not an accuracy comparison.

## Sources

[1] https://github.com/OpenQuantumComputing/quantumreservoirpy — QuantumReservoirPy
[2] https://github.com/iqm-finland/Q_Reservoir — IQM Q_Reservoir
[3] https://arxiv.org/html/2607.18552 — Quantum reservoir computing review
[4] https://github.com/owenagnel/qreservoir — qreservoir
[5] https://github.com/abdo-aary/quark — QuaRK code
