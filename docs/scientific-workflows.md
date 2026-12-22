# Scientific workflows: weather, finance, and biology

QuantumForge is a research toolkit today. The three fields below have
interesting quantum formulations, but none is evidence that a general quantum
compiler improves production forecasts, investment returns, or drug discovery.
Each workflow needs a classical baseline, small reproducible instances, and a
clear accounting of data loading, circuit cost, sampling, and noise.

## Weather and climate

Quantum methods are being explored for two different workloads: variational
circuits as small surrogate models, and quantum or hybrid solvers for pieces of
the governing equations. They are distinct experiments and should not be
reported as full weather forecasts. A published shallow-circuit study solves a
toy barotropic-vorticity problem and notes that more realistic equations and
larger scales remain challenges ([Weather QML study, *Physical Review A*](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.110.052423)).

**Runnable starting point:** [`examples/python/quantum_reservoir_tutorial.py`](../examples/python/quantum_reservoir_tutorial.py)
for fixed quantum features on time series, or the Rust QML examples listed in
[`docs/README.md`](README.md). Treat those as controlled ML experiments. Use a
chronological train/validation/test split, compare with persistence and a
small classical model, and report the same lead times and metrics for every
model. The circuit compiler currently accepts QASM 2.0 and can validate,
optimize, schedule, and lower circuits to neutral CX/CZ profiles; it does not
ingest gridded weather data or compile a complete PDE solver.

## Finance

Portfolio selection and other discrete decisions can be expressed as QUBO or
Ising objectives and explored with QAOA. The compiler now accepts `rzz(theta)`
and expands it exactly to CX–RZ–CX, a useful primitive for Pauli-ZZ cost
evolution. Existing QAOA examples use MaxCut, which is a compiler and simulator
test problem rather than a portfolio product. A portfolio workflow still needs
domain-specific return/risk estimation, budget and cardinality constraints,
transaction costs, and robust out-of-sample evaluation.

For each instance, record constraint violations, objective value, best-of-shot
and mean-of-shot results, total shots, compiled two-qubit count, depth, and
runtime. Compare with a strong classical optimizer on the same encoding. The
QAOA literature describes open questions about when the method can beat the
best classical alternatives ([QAOA review](https://www.sciencedirect.com/science/article/abs/pii/S0370157324001078));
do not advertise quantum advantage from a small toy instance.

## Biology and molecular science

The best grounded entry point is molecular electronic structure: map a small
active-space Hamiltonian to qubits, run a variational energy calculation, and
compare against an exact diagonalization or trusted classical chemistry
reference. Quantum chemistry may eventually help with strongly correlated
states in catalytic or reaction-energy calculations, but workflows that
combine classical screening with quantum active-space calculations are still
being developed ([use cases in drug discovery](https://www.sciencedirect.com/science/article/pii/S1359644625000364/pdf)).

QuantumForge's chemistry module is currently a bounded H/He STO-3G slice, not
protein simulation, docking, binding-affinity prediction, or a validated drug
discovery pipeline. Use [`examples/vqe_exact.rs`](../examples/vqe_exact.rs),
[`examples/state_preparation.rs`](../examples/state_preparation.rs), and the
[chemistry guide](wiki/Quantum-Chemistry.md) to study the supported pieces.
For any proposed biology result, report the basis, active space, mapping,
ansatz, optimizer, convergence tolerance, exact/classical reference, and total
quantum resources.

## Shared compiler workflow

For circuits in any of these areas:

1. Preserve a source circuit and state the mathematical convention of every
   custom evolution gate. For `rzz`, the convention is
   `exp(-i theta Z⊗Z/2)`.
2. Compile and optimize the QASM source, then lower it against a target profile
   with explicit coupling and native-gate constraints.
3. Compare the source and lowered circuits on small instances before scaling.
   Track logical and physical widths, routed SWAPs, direction fixes, native
   two-qubit gates, and logical depth.
4. Add noise and finite-shot experiments only with an explicit model and seed.
   Report raw and mitigated estimates separately; mitigation adds sampling cost
   and is not a correction guarantee. See the [noise and statistical mechanics
   guide](wiki/Noise-and-Statistical-Mechanics.md).
5. Save source, target profile, compiler version, seed, configuration, and
   classical baseline with the result.

The current compiler does not import provider calibration, predict device
execution time, submit jobs, or prove that a circuit will run successfully on a
QPU. The next useful step is a provider-neutral calibration profile and a
multi-candidate report that shows resource and uncertainty tradeoffs without
pretending a structural estimate is measured hardware performance.

