# `simulate_auto` — specification

This spec defines one entry point that chooses a simulation method for a
circuit, reports what it chose and why, and refuses work it cannot do honestly.
It is deliberately not a claim that QuantumForge has such a router today.

The design was written after comparing primary-source implementations in
Qiskit Aer, Cirq, PennyLane, QuTiP, CUDA-Q, TKET, Braket, Prism-Q and Maestro.
The comparison is in [`docs/research/automatic-simulator-selection.md`](research/automatic-simulator-selection.md).
The central finding is that no mainstream SDK performs full automatic routing
across structure, memory, accuracy, requested result and provenance; Aer routes
only over exact methods with a fixed preference order, and Prism-Q is the
clearest example of structure-driven routing with exactness metadata.

## Non-goals

- No promise of efficient exact simulation for arbitrary circuits: no such
  classical method is known.
- No silent method substitution when a requested accuracy cannot be met.
- No hardware submission. Provider modules remain scaffolds.
- No implicit dependence on an arbitrary initial state for structure-based
  shortcuts; Prism-Q documents that this produces wrong answers, not errors.

## Interface

```rust
pub enum RequestedResult { State, Samples { shots: usize }, Expectation { observables: Vec<PauliString> } }

pub struct SimulationQuery<'a> {
    pub circuit: &'a Circuit,
    pub memory_budget_bytes: u128,
    pub seed: u64,
    pub requested: RequestedResult,
    pub accuracy: Accuracy,          // Exact | Approximate { tolerance: f64 }
    pub backend_override: Option<BackendKind>,
}

pub struct RunMetadata {
    pub backend: BackendKind,        // resolved after Auto
    pub exactness: Exactness,        // Exact | Approximate { fidelity_lower_bound }
    pub placement: Placement,        // Host | Device
    pub shots: Option<usize>,
    pub memory_required_bytes: u128,
    pub bond_peak: Option<usize>,
    pub bond_cap: Option<usize>,
    pub discarded_weight: Option<f64>,
    pub blocks: Vec<BackendKind>,
    pub reason: String,              // why this route was chosen
    pub fallbacks: Vec<String>,
    pub would_fail: Vec<String>,     // predictable failures detected before run
}
```

An explicit `backend_override` is mandatory in the API for every router; all
surveyed routers keep one (Aer's `method`, Prism-Q's `BackendKind::...`,
Maestro's `fixed_backend`).

## Classification inputs

Only cheap, inspectable signals are used:

1. Gate-set and channel support for each candidate backend.
2. Clifford compatibility of the circuit and noise model.
3. Width, depth, connected components and independent blocks.
4. Requested result type and shot count relative to `2**n`.
5. Noise-model shape: none, quantum errors, or readout-only.
6. Detected host memory and the caller's `memory_budget_bytes`.

These mirror the narrow signals actually used by Aer and Prism-Q. No runtime
performance prediction is assumed; the crossovers are static defaults with
explicit overrides, as in Prism-Q.

## Decision order

1. **Validate the request.** Reject unsupported operations with the backend
   name and gate, as Prism-Q does; do not silently drop channels or noise.
2. **Requested-result routes first.** If a terminal has a dedicated exact
   route (for example a compiled Clifford sampler), try it before generic
   simulation.
3. **Decompose independent blocks** when width is large and one block is much
   smaller than `n`, as Prism-Q does. Combine results with documented
   provenance; do not assume independence without a structural check.
4. **Clifford circuit and noise** → stabilizer tableau; exact.
5. **No entangling gates** → product-state evaluation; exact.
6. **Dense payload fits the budget** → state vector; exact.
7. **Above the dense cap** → sparse-friendly circuits to a sparse route;
    1-D circuits with modest entanglement to MPS/TEBD with an explicit bond
    cap. Both are approximate unless discarded weight is zero; report
    `Exactness::Approximate` with the first-order bound from discarded weight,
    explicitly labelled as a bound, not a certificate.
8. **Noisy expectation request with tolerance** → trajectory sampling with a
    seed and confidence interval; approximate, shots recorded.
9. **Otherwise** → `UnsupportedRequest` with the failing signal and the
    candidate backends tried. Never fall back to an inaccurate method.

`Accuracy::Exact` means the router must error before allocating if only an
approximate route is available (Prism-Q's `require_exact()` pattern).

## Required provenance

Every result carries `RunMetadata` with the fields listed above. In
particular, method, seed, requested result, exactness, memory figures and the
reason for the route are always present. MPS routes report peak and capped
bond plus discarded weight. Trajectory routes report shots and a confidence
interval. A fallback records the earlier route and why it was rejected.

## Verification contract

- Small circuits are cross-checked against the exact state-vector backend,
  with the circuits, machine details and tolerances published.
- Clifford cases are cross-checked against the stabilizer backend.
- An MPS result with discarded weight at or below `1e-24` may be labelled
  exact; otherwise it carries the bound. This follows Prism-Q's convention
  while keeping the "not a certificate" warning.
- The router must be tested on unsupported requests: it errors rather than
  silently substituting a method.

## Current gaps in QuantumForge

- `estimate_dense_memory` already supplies lower-bound payload sizes and a
  budget check; it does not choose a method or account for workspaces.
- MPS, TEBD, DMRG and MPS-based QAOA exist with bond caps, but not every gate,
  measurement and noise channel is wired through one scalable interface.
- Stabilizer and state-vector backends have separate entry points.
- MPS measurement sampling, truncation-weight accounting and a unified
  trajectory interface are not implemented.
- No provenance object exists today.

## Build order (tracer bullets)

1. `SimulationQuery` / `RunMetadata` types and validation only; tests for
   rejections and explicit overrides. No routing yet.
2. Exact routes: state vector and stabilizer, with provenance; cross-check on
   small Clifford and non-Clifford circuits.
3. Memory-budget enforcement across dense conversions and workspaces; fail
   closed on budget.
4. MPS route with truncation accounting and exactness metadata; cross-check
   low-entanglement circuits against the exact backend.
5. Trajectory route with seed and confidence interval; last, because it needs
   a unified noise interface.
6. Only then expose `simulate_auto` in the REPL, Python bindings and CLI.

Each step is a separate ticket; steps 2–4 block step 5, and step 6 blocks on
all of them.
