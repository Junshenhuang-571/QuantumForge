# QuantumForge documentation map

Start here. Everything is either rendered from the source (rustdoc, on
[docs.rs](https://docs.rs/quantumforge)) or written up as a guide below.

## Start reading

| I want to... | Go to |
|---|---|
| install and run my first circuit | [Getting started](getting-started.md) · [README](../../README.md) |
| compile OpenQASM 2.0 and lower for a target profile | [Quantum compiler](quantum-compiler.md) |
| understand multi-qubit gates and their decompositions | [Multi-qubit gates and compiler lowering](gates-and-decompositions.md) |
| understand the optimizer's current scope and next steps | [Optimizer assessment and roadmap](optimizer-roadmap.md) |
| run a verified optimizer comparison and inspect its self-contained report | [Reproducible optimizer experiment](optimizer-experiment-workflow.md) |
| adaptively search verified circuit rewrites under cost and error assumptions | [Adaptive circuit optimization](adaptive-optimization.md) |
| choose a simulation approach for larger circuits | [Scaling strategy and product roadmap](scaling-and-product-strategy.md) |
| compare QuantumForge with established quantum platforms | [Product positioning and market comparison](product-positioning.md) |
| evaluate credible research workflows in weather, finance, and biology | [Scientific workflows](scientific-workflows.md) |
| browse the API with examples | <https://docs.rs/quantumforge> (every public item is documented) |
| learn a subsystem in depth | the guides listed below |
| run QAOA on hundreds of qubits | [MPS-based QAOA](wiki/MPS-QAOA.md) |
| use the Python bindings | [python/README.md](../python/README.md) |
| see what is and is not tested | [Test coverage](coverage.md) |
| read the automatic-simulator design contract | [`simulate_auto` spec](simulate-auto-spec.md) |
| inspect the published Qiskit comparison artifact | [Optimizer benchmark](artifacts/optimizer-benchmark.json) and [workflow](optimizer-experiment-workflow.md) |
| build a small H/He electronic-structure Hamiltonian | [Quantum chemistry](wiki/Quantum-Chemistry.md) and the [build spec](quantum-chemistry-spec.md) |
| understand the QFT/QPE conventions and verification | [QFT and phase estimation](wiki/QFT-and-QPE.md) |
| use the chiral phase shift gate | [Chiral Phase Shift](wiki/ChiralPhaseShift.md) and the [runnable example](../examples/chiral_phase.rs) |
| load a classical vector into a register | [State-preparation isometry](wiki/State-Preparation.md) and the [runnable example](../examples/state_preparation.rs) |
| run a reproducible quantum-kernel experiment | [Quantum kernel learning](wiki/Quantum-Kernels.md) and the [design comparison](research/qml-kernel-design.md) |
| turn a time series into fixed quantum features | [Quantum reservoir computing](wiki/Quantum-Reservoir.md) and the [design comparison](research/qrc-design.md) |
| reproduce a QML comparison against classical baselines | [QML benchmark](qml-benchmark.md) and the [advanced design note](research/qml-advanced-design.md) |
| review candidate trainable quantum-AI designs | [Trainable quantum-AI frameworks](research/trainable-quantum-ai-frameworks.md) |
| inspect the PFIC quantum-AI benchmark and negative speed result | [PFIC benchmark](quantum-ai-benchmark.md) |
| inspect the STTBM tensor-train benchmark and negative speed result | [STTBM benchmark](sttbm-benchmark.md) |
| inspect the MFEL measurement-feedback benchmark and negative speed result | [MFEL benchmark](mfel-benchmark.md) |
| compare GPU and faster CPU paths for the three frameworks | [Quantum-AI frameworks on GPU](quantum-ai-gpu.md) |
| read the primary-source research behind PDE and chemistry feasibility | [Research notes](research/) |
| cut a release | [Release checklist](releasing.md) |

## Guides

- [Quantum compiler](quantum-compiler.md) — typed IR, target profiles, lowering, placement, routing, scheduling, schemas, and limits
- [Multi-qubit gates and compiler lowering](gates-and-decompositions.md) — coherent controls, Toffoli, CCZ, Fredkin, SWAP, isometries, RZZ, optimizer rewrites, and verification boundaries
- [Adaptive circuit optimization](adaptive-optimization.md) — verified rewrite search, logical cost models, independent gate-error assumptions, and current limits
- [Scientific workflows](scientific-workflows.md) — reproducible starting points and current limits for weather, finance, and biology
- [Algorithms](wiki/Algorithms.md) — algorithm modules and how they fit together
- [Architecture](wiki/Architecture.md) — module layout and data flow
- [QEC codes](wiki/QEC-Codes.md) — stabilizer codes, encoders, decoders
- [GPU acceleration](wiki/GPU-Acceleration.md) — `cuda` vs `gpu`
- [MPS-based QAOA](wiki/MPS-QAOA.md) — matrix-product-state simulation for MaxCut
- [QAOA parameter transfer](wiki/QAOA-Parameter-Transfer.md) — TQA init, transferred angles, targeted-single-layer optimization
- [SubsCoRe](wiki/SubsCoRe.md) — adaptive observation cost control for VQE (arXiv:2502.01704); the confident region and the paper's inverted shot search
- [Noise and statistical mechanics](wiki/Noise-and-Statistical-Mechanics.md) — T1/T2 thermal gate-noise model, thermalising channels, entropy production, readout mitigation, QEC thresholds, and Landauer accounting
- [Gradient strategies](wiki/Gradient-Strategies.md) — parameter shift / adjoint / backprop / finite difference, automatic selection, and how they are cross-validated
- [Quantum chemistry](wiki/Quantum-Chemistry.md) — STO-3G integrals on H/He, Jordan–Wigner mapping, ADAPT-VQE, and the explicit limits of the slice
- [QFT and phase estimation](wiki/QFT-and-QPE.md) — qubit ordering, the verified DFT convention, controlled-gate decompositions, and QPE peak tables
- [Quantum kernel learning](wiki/Quantum-Kernels.md) — angle/ZZ feature maps, exact and seeded sampled fidelity, kernel-target alignment, ridge head
- [Quantum reservoir computing](wiki/Quantum-Reservoir.md) — fixed seeded dynamics, washout, local/pair features and ridge readout
- [DMPK and monitored circuits](wiki/DMPK-and-Monitored-Circuits.md) — the Fokker-Planck equation for monitored circuits (arXiv:2312.09216), Lyapunov spectra, and the derived leading-gap solver
- [Chiral Phase Shift](wiki/ChiralPhaseShift.md) — `CPS(theta, c, t)` conventions, the anti-control semantics, the native decomposition, and the one-gate Deutsch oracle
- [State-preparation isometry](wiki/State-Preparation.md) — the `Prepare` node, its multiplexed Ry/Rz lowering, the measured CNOT cost, and the global-phase caveat
- [MPS reservoir design](research/mps-reservoir-design.md) — wider registers without expanding the full state vector
- [QML benchmark](qml-benchmark.md) — measured exact/sampled kernel and reservoir results against classical baselines
- [Trainable quantum-AI frameworks](research/trainable-quantum-ai-frameworks.md) — four candidate designs, their training rules, and the benchmark contract; PFIC, MFEL, and STTBM are implemented, SSAM is a design
- [PFIC benchmark](quantum-ai-benchmark.md) — measured held-out accuracy, parameter count, and wall time against classical baselines; the classical parity baseline wins on speed
- [STTBM benchmark](sttbm-benchmark.md) — measured held-out log-likelihood, parameter count, and wall time against classical density baselines; the classical bigram baseline wins on speed and likelihood
- [MFEL benchmark](mfel-benchmark.md) — measured held-out RMSE, parameter count, and wall time against a classical echo-state network; the classical ESN wins on speed and RMSE
- [Three-month roadmap](roadmap.md) — the scoped focus for funding and contributor onboarding
- [Good first issues](good-first-issues.md) — six ready-to-open tasks for outside contributors
- [QC-Devs integration proposal](qcdevs-integration-proposal.md) — the named ecosystem integration we want
- [Installation](../INSTALL.md) — wheel, crate and source-distribution setup
- [Experimental scope](experimental-scope.md) — provider scaffolds and the unverified GPU feature
- [Runnable tutorials](tutorials.md) — three deterministic Python scripts with fixed output
- [Research notes](research/) — cited primary-source surveys on quantum linear algebra, variational PDE solvers, nonlinear/hardware feasibility, automatic simulator selection, and optimizer benchmark design
- [Contributing](wiki/Contributing.md) · [CONTRIBUTING.md](../../CONTRIBUTING.md)

## API by subsystem

Rustdoc anchors (substitute the version you depend on):

| Subsystem | Module |
|---|---|
| Circuits, states, gates, simulation | [`quantumforge`](https://docs.rs/quantumforge/latest/quantumforge/) (crate root) |
| Exact-rational algebra (scalars, Pauli sums, simplification) | [`analytic`](https://docs.rs/quantumforge/latest/quantumforge/analytic/) |
| Quantum chemistry (STO-3G integrals, mapping, ADAPT-VQE) | [`chemistry`](https://docs.rs/quantumforge/latest/quantumforge/chemistry/) |
| Core linear algebra (spaces, operators, kets) | [`quantum`](https://docs.rs/quantumforge/latest/quantumforge/quantum/) |
| Circuit algorithms (QAOA, HHL, Shor, Grover) | [`algorithms`](https://docs.rs/quantumforge/latest/quantumforge/algorithms/), [`algorithms_templates`](https://docs.rs/quantumforge/latest/quantumforge/algorithms_templates/) |
| Cost-aware circuit optimization | [`optimizer`](https://docs.rs/quantumforge/latest/quantumforge/optimizer/) |
| Typed compiler and target-aware lowering | [`compiler`](https://docs.rs/quantumforge/latest/quantumforge/compiler/), [`quantum_ir`](https://docs.rs/quantumforge/latest/quantumforge/quantum_ir/), [`target`](https://docs.rs/quantumforge/latest/quantumforge/target/) |
| Tensor networks (MPS, TEBD, DMRG) | [`tensor_network`](https://docs.rs/quantumforge/latest/quantumforge/tensor_network/) |
| MPS-based QAOA | [`mps_qaoa`](https://docs.rs/quantumforge/latest/quantumforge/mps_qaoa/) |
| QAOA parameter transfer + targeted-layer | [`qaoa_transfer`](https://docs.rs/quantumforge/latest/quantumforge/qaoa_transfer/) |
| Shot-aware VQE (SubsCoRe) | [`subscore`](https://docs.rs/quantumforge/latest/quantumforge/subscore/) |
| Variational gradients | [`gradients`](https://docs.rs/quantumforge/latest/quantumforge/gradients/) |
| Quantum error correction | [`qec`](https://docs.rs/quantumforge/latest/quantumforge/qec/) |
| Readout error mitigation | [`readout`](https://docs.rs/quantumforge/latest/quantumforge/readout/) |
| Finite-temperature states | [`thermal`](https://docs.rs/quantumforge/latest/quantumforge/thermal/) |
| Noise-driven optimization | [`noisy_optimizer`](https://docs.rs/quantumforge/latest/quantumforge/noisy_optimizer/) |
| Dissipative state preparation | [`dissipative`](https://docs.rs/quantumforge/latest/quantumforge/dissipative/) |
| Collisional thermalization | [`collisional`](https://docs.rs/quantumforge/latest/quantumforge/collisional/) |
| Variational thermalization | [`vqt`](https://docs.rs/quantumforge/latest/quantumforge/vqt/) |
| Stabilizer formalism | [`stabilizer`](https://docs.rs/quantumforge/latest/quantumforge/stabilizer/) |
| Adiabatic quantum computing | [`aqc`](https://docs.rs/quantumforge/latest/quantumforge/aqc/) |
| Measurement-based QC | [`mbqc`](https://docs.rs/quantumforge/latest/quantumforge/mbqc/) |
| Quantum Turing machines | [`qtm`](https://docs.rs/quantumforge/latest/quantumforge/qtm/) |
| OpenQASM 2.0 | [`qasm`](https://docs.rs/quantumforge/latest/quantumforge/qasm/), [`qasm_export`](https://docs.rs/quantumforge/latest/quantumforge/qasm_export/) |
| Circuit expression parser | [`parser`](https://docs.rs/quantumforge/latest/quantumforge/parser/) |
| Numeric IR | [`numeric_ir`](https://docs.rs/quantumforge/latest/quantumforge/numeric_ir/) |
| Interactive REPL | [`repl`](https://docs.rs/quantumforge/latest/quantumforge/repl/) |
| Serialization | [`serialize`](https://docs.rs/quantumforge/latest/quantumforge/serialize/) |
| Hardware providers (scaffolds) | [`hardware`](https://docs.rs/quantumforge/latest/quantumforge/hardware/) |
| LLVM JIT backend | [`llvm_backend`](https://docs.rs/quantumforge/latest/quantumforge/llvm_backend/) |
| CUDA backend | [`cuda`](https://docs.rs/quantumforge/latest/quantumforge/cuda/) |
| Python bindings | [`python`](https://docs.rs/quantumforge/latest/quantumforge/python/) |

## Examples

Every example is runnable (`cargo run --example <name>`); the ones marked
*(release)* are too slow in a debug build.

- `hello_world` — minimal Bell state
- `qec_roundtrip` — surface-code verification + a full repetition-code
  encode → inject → syndrome → recover cycle
- `qasm_roundtrip` — OpenQASM 2.0 import → export → re-import
- `vqe_exact` — VQE against the exact ground-state energy
- `mps_qaoa` *(release)* — QAOA on a matrix product state with a χ sweep
- `qaoa_transfer` *(release)* — parameter transfer + targeted-layer optimization
- `qaoa_transfer_families` *(release)* — the same across 3r / er / ba / weighted families
- `subscore` *(release)* — fixed-shot NFT vs SubsCoRe-Bound vs SubsCoRe-Center under one shot budget
- `subscore_entropy` *(release)* — the entropy-production stopping rule on the canonical campaign
- `noise_thermo_probe` — entropy production of the built-in channels, collisional thermalisation, and the `ThermalDamping` Gibbs fixed point
- `thermal_gate_noise` — apply a T1/T2 and temperature-derived noise model to a circuit before density-matrix simulation
- `scheduled_thermal_noise` — apply schedule-aware gate and idle noise using explicit operation timings
- `qec_threshold` *(release)* — Pauli/readout noise, the exact minimum-weight decoder, and a threshold crossing on the repetition family
- `thermal_states` *(release)* — exact Gibbs states, free energy, and Gibbs sampling
- `langevin_double_well` — annealed Langevin versus plain gradient descent on a barrier-limited objective
- `dissipative_prep` — jump-operator preparation of a target pure state
- `dissipative_entangled` — dissipative preparation of GHZ/W entangled targets, with the entropy trajectory
- `dissipative_qec` *(release)* — autonomous QEC: pumping a register into a code space with one jump per stabilizer
- `vqt` *(release)* — variational quantum thermalization against the exact Gibbs state
- `langevin_vqe` *(release)* — annealed Langevin versus plain gradient descent on a frustrated VQE
- `readout_vqe` *(release)* — readout-error injection and confusion-matrix mitigation
- `cost_aware_optimization` — rewrite against a weighted cost model
- `qtm_probe` — quantum Turing machine exploration
- `gpu_bench` — GPU benchmark entry point
- `exact_identities` — exact verification of polynomial identities, and the hard
  gate on non-polynomial input
- `bench_community` — QFT / GHZ / Grover / Bernstein-Vazirani / Deutsch-Jozsa at
  4 and 8 qubits, with the corpus each circuit comes from
- `bench_dmrg` — DMRG on the TFIM chain at 6, 8, 10, 12 sites
- `bench_mqt` — QASM circuits under `tests/mqt_circuits/`, parsed and re-simulated
- `gpu_matmul` — cuBLAS matmul via cudarc. Prints a "requires the 'gpu'
  feature" notice when run without it; use
  `cargo run --example gpu_matmul --features gpu`

## Conventions used throughout

- Qubit/site `i` is bit `i` of a basis index: **site 0 is the least
  significant**, matching `StateVector`.
- Expectation values and probabilities are `f64` unless the item is in
  `analytic`, which is exact-rational.
- Angles are in radians.
- Measurement outcomes are classical-register bit vectors, least-significant
  bit first.
