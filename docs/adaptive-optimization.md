# Adaptive circuit optimization

QuantumForge's adaptive optimizer searches the combinations of its four
deterministic rewrite passes: rotation fusion, inverse cancellation, identity
removal, and commute-assisted cancellation. It chooses a result using an
explicit logical cost model, with an optional gate-error constraint.

```rust
use quantumforge::optimizer::{
    AdaptiveErrorModel, AdaptiveOptimizeConfig, adaptive_optimize_circuit,
};
use quantumforge::{Circuit, Gate};

let mut circuit = Circuit::new();
circuit.h(0).h(0).cnot(0, 1);
let config = AdaptiveOptimizeConfig {
    error_model: Some(AdaptiveErrorModel {
        one_qubit_error_rate: 0.001,
        two_qubit_error_rate: 0.01,
    }),
    minimum_success_probability: 0.95,
    ..AdaptiveOptimizeConfig::default()
};
let (optimized, report) = adaptive_optimize_circuit(&circuit, &config)?;
assert!(report.selected_cost <= report.original_cost);
# Ok::<(), quantumforge::optimizer::AdaptiveOptimizeError>(())
```

## What the result means

The same search is available in the batch CLI:

```sh
quantumforge optimize 2 adaptive \
  --gate-error 0.001 0.01 --min-success 0.95 \
  --report adaptive.json 'Circuit[H[0], H[0], CNOT[0,1]]' > optimized.json
```

The `adaptive_search` report field records the candidate count, selected
structural cost, modeled probabilities when enabled, and the gate-error
assumptions. `--compare` is for comparing the fixed `all` and `conservative`
modes and cannot be combined with `adaptive`.

All candidate circuits are checked against the input with exhaustive
computational-basis simulation, allowing one global phase and using the
configured amplitude tolerance. The current equivalence checker supports up to
10 qubits and supports ordinary gates, chiral-phase operations, and square
unitary isometries (including quantum-controlled gates represented as
isometries). Measurements, classical feed-forward, channels, rectangular
state-preparation isometries, and other unsupported operations return an
error; they are not optimized partially.

The logical cost uses `CircuitCostModel`. Its weights let an application value
two-qubit gates, T gates, depth, or qubit footprint differently. These are
relative structural costs, not runtime or hardware fidelity predictions. The
optimizer checks 16 rewrite combinations and returns the lowest-cost candidate
that satisfies the optional threshold. Ties are deterministic.

When `AdaptiveErrorModel` is enabled, the reported success probability is the
independent no-fault proxy `(1-p1)^n1 (1-p2)^n2`. It counts one- and two-qubit
gates, then applies the configured error rates. It is not state fidelity, does
not model coherent or correlated errors, leakage, crosstalk, readout error,
routing, or device calibration, and must not be presented as a hardware
performance guarantee. The error floor is a candidate filter; exact unitary
equivalence remains a separate check.

## Target-aware CLI mode

The same verified search can score candidates after target lowering:

```sh
quantumforge optimize 3 adaptive \
  --target-profile device.json \
  --gate-duration 0.02 0.2 --duration-weight 1 --duration-model dependency \
  --gate-error 0.001 0.01 --min-success 0.95 \
  --input circuit.qasm --report target-run.json --format qasm > native.qasm
```

`device.json` uses the `TargetProfile` schema accepted by `quantumforge compile
--target`. The report includes the target, flat one-/two-qubit assumptions, the
chosen duration model, native before/after resource profiles, estimated
durations and no-fault probabilities, candidate count, and lowered program with
mapping. JSON stdout is a `LoweredProgram` artifact; QASM stdout is the lowered
native circuit, and the report retains mapping metadata. Without `--gate-error`,
the CLI uses zero gate error. With it, the estimate assumes identical independent
error within each arity class. Duration defaults to a serial gate sum;
`--duration-model dependency` instead schedules operations that touch disjoint
qubits concurrently and reports the qubit-dependency critical path, so a wide
circuit scores closer to its wall-clock span than to its gate count. The
critical-path model is a schedule-free approximation: it ignores pulse
conflicts, connectivity beyond shared qubits, and any device-specific
constraints. Either model excludes readout, leakage, correlated error, and
calibration uncertainty. Treat these values as objective inputs and estimates,
not hardware guarantees.

This compiler search is distinct from `chemistry::adapt_vqe`, which grows a
variational ansatz from a chemistry operator pool. Target-aware search is
limited to the operations supported by the typed-IR lowering path. Per-qubit
and per-edge calibration ingestion, schedule-aware duration, hardware
execution, and noisy objective measurements remain later compiler work.
