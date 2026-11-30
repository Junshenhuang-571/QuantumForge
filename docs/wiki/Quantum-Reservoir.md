# Quantum reservoir computing

Module: [`quantumforge::qrc`](https://docs.rs/quantumforge/latest/quantumforge/qrc/)
· Tests: `tests/qrc.rs` · Design comparison: [`docs/research/qrc-design.md`](../research/qrc-design.md)

A quantum reservoir is a fixed quantum dynamical system that turns a time
series into nonlinear features. Only the final classical readout is trained,
so an experiment is cheap to reproduce: the quantum part has no learned
parameters and is fully determined by a seed.

## Dynamics

Each time step applies this fixed circuit to a retained state:

1. `H` on every qubit.
2. `Rx(input_i)` on qubit `i` — one injected feature per qubit.
3. For each configured layer: seeded fixed `Rz` rotations, then nearest-neighbour
   CZ couplings.

The seed drives a splitmix64 stream, so `ReservoirConfig` plus the input series
fully determines the result. `step` injects one time step and returns features;
`run` injects a series and discards the first `washout` steps.

## Features and readout

Default features are local `⟨Z_i⟩` values. With `quadratic_features = true`,
all pairwise `⟨Z_i Z_j⟩` correlations are appended. Both are computed from the
state amplitudes and bounded by `[-1, 1]`.

`RidgeReadout` fits `(Z^T Z + alpha I) w = Z^T y` and predicts one scalar per
feature row. The linear solver uses partial pivoting and rejects a singular
system instead of returning a fabricated answer.

```rust
use quantumforge::qrc::{QuantumReservoir, ReservoirConfig, RidgeReadout};

let config = ReservoirConfig { qubits: 3, seed: 7, washout: 2, layers: 2, ..Default::default() };
let series = vec![vec![0.1, 0.2, -0.1], vec![0.3, -0.2, 0.4], vec![0.5, 0.1, 0.0]];
let mut reservoir = QuantumReservoir::new(config).unwrap();
let features = reservoir.run(&series).unwrap();
let targets = features.iter().map(|row| 1.5 * row[0] - 2.0 * row[1]).collect::<Vec<_>>();
let readout = RidgeReadout::fit(&features, &targets, 1e-6).unwrap();
let prediction = readout.predict(&features).unwrap();
```

## Python

```python
import quantumforge as qf

series = [[0.1 * t, -0.05 * t] for t in range(8)]
reservoir = qf.QuantumReservoir(qubits=2, seed=7, washout=2, layers=2)
features = reservoir.run(series)
targets = [2.0 * row[0] - row[1] for row in features]
readout = qf.RidgeReadout.fit(features, targets, 1e-6)
print(readout.predict(features))
```

## MPS-backed reservoirs

`MpsReservoir` uses the same dynamics and feature definitions but stores the
state as a matrix product state. It matches the dense reservoir on small
registers and supports up to 24 qubits with a caller-chosen bond dimension.
It does not materialise the `2^n` state vector; see
[`docs/research/mps-reservoir-design.md`](../research/mps-reservoir-design.md)
for the primary-source comparison and the entanglement caveat.

```rust
use quantumforge::qrc::{MpsReservoir, MpsReservoirConfig};

let config = MpsReservoirConfig { qubits: 8, max_bond: 8, seed: 7, ..Default::default() };
let mut reservoir = MpsReservoir::new(config).unwrap();
let rows = vec![vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]];
let features = reservoir.run(&rows).unwrap();
```

Python exposes `MpsReservoir` with the same `step`/`run` interface.

## Reporting contract and limits

Report the qubit count, seed, washout, layer count, observables and readout
alpha with every experiment. The first slice supports 1–16 qubits on a local
state vector, has no hardware or noise-model integration, and does not claim
to beat a classical echo-state network. Kernel readouts, trained quantum
parameters and NARMA/STM benchmarks are documented non-goals.
