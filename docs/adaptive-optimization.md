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

All candidate circuits are checked against the input with exhaustive
computational-basis simulation, allowing one global phase and using the
configured amplitude tolerance. The current equivalence checker supports up to
10 qubits and only one-qubit gates, CNOT, CZ, and SWAP. Measurements, classical
feed-forward, channels, isometry nodes, and other unsupported operations return
an error; they are not optimized partially.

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

This compiler search is distinct from `chemistry::adapt_vqe`, which grows a
variational ansatz from a chemistry operator pool. A future hardware execution
engine can build on this API by adding calibrated target profiles, topology
routing and native-gate costs, noisy density-matrix or trajectory evaluation,
and measured objective uncertainty. Those capabilities are not implied by this
first adaptive search.
