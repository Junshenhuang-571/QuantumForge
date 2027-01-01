//! QuantumForge: exact-rational quantum simulation in Rust.
//!
//! QuantumForge is a Rust quantum-computing toolkit: an **exact-rational
//! analytic core**, a **CPU simulator** (state vectors, density matrices,
//! seeded shots), an **interactive REPL**, **QEC encoders/decoders**,
//! variational algorithms, and optional **CUDA / LLVM** acceleration. It is a
//! classical simulator and research toolkit, not a quantum-hardware runtime.
//!
//! # Quick start: one Bell pair
//!
//! Build circuits with the builder API, run them exactly, and inspect the
//! probability distribution:
//!
//! ```
//! use quantumforge::{Circuit, Gate, StateVector};
//!
//! let mut bell = Circuit::new();
//! bell.push(Gate::H, 0);
//! bell.cnot(0, 1);
//!
//! let state = bell.run(StateVector::zero(2).unwrap()).unwrap();
//! let probs = state.probabilities();
//! assert!((probs[0] - 0.5).abs() < 1e-12);
//! assert!((probs[3] - 0.5).abs() < 1e-12);
//! println!("{}", bell.draw());
//! ```
//!
//! # Two ways to build a circuit
//!
//! Every circuit can be written as a Wolfram-style expression with
//! [`parse_circuit`], or assembled operation by operation:
//!
//! ```
//! use quantumforge::{Circuit, Gate, parse_circuit};
//!
//! let from_text = parse_circuit("Circuit[H[0], CNOT[0,1], Measure[0,0], Measure[1,1]]").unwrap();
//!
//! let mut from_builder = Circuit::new();
//! from_builder.push(Gate::H, 0);
//! from_builder.cnot(0, 1);
//! from_builder.measure(0, 0);
//! from_builder.measure(1, 1);
//!
//! assert_eq!(from_text.operations().len(), from_builder.operations().len());
//! ```
//!
//! # Sampling with seeds
//!
//! [`Circuit::run_shots`] executes seeded trajectories and returns classical
//! outcome counts, with Wilson confidence intervals available per outcome:
//!
//! ```
//! use quantumforge::{parse_circuit, StateVector};
//!
//! let circuit = parse_circuit("Circuit[H[0], CNOT[0,1], Measure[0,0], Measure[1,1]]").unwrap();
//! let state = StateVector::zero(2).unwrap();
//! let result = circuit.run_shots(&state, 1024, 42).unwrap();
//!
//! assert_eq!(result.shots, 1024);
//! // The Bell pair collapses to 00 or 11 only.
//! let total = result.counts.values().sum::<usize>();
//! assert_eq!(total, 1024);
//! assert!(result.counts.keys().all(|bits| bits[0] == bits[1]));
//!
//! let (p, (lo, hi)) = result.probability_with_ci(&vec![0, 0]);
//! println!("P(00) = {p:.3}  95% CI [{lo:.3}, {hi:.3}]");
//! ```
//!
//! # Quantum error correction
//!
//! Encoder/decoder helpers for the surface, repetition, Shor, and Steane
//! codes. [`qec::verify_code`] checks stabilizer commutation, logical-operator
//! commutation, and anticommutation of the logical pair:
//!
//! ```
//! use quantumforge::qec::{surface_code_rotated, verify_code};
//!
//! // Rotated d=3: 9 data qubits, 1 logical qubit (boundary-inclusive).
//! let code = surface_code_rotated(3);
//! assert_eq!(code.n_physical, 9);
//! assert_eq!(code.n_logical, 1);
//! assert!(verify_code(&code));
//! println!("{} stabilizer generators, recovery table for {} syndromes",
//!          code.stabilizers.len(), code.recovery.len());
//! ```
//!
//! Note: [`qec::surface_code_planar`] uses face stabilizers only (no boundary
//! stabilizers), so a `d x d` planar code encodes `2d - 1` logical qubits
//! rather than one; prefer `surface_code_rotated` for single-logical-qubit
//! workloads.
//!
//! # Symbolic algebra on exact rationals
//!
//! [`analytic::ScalarExpr`] differentiates, integrates, solves, and factors without
//! floating-point error:
//!
//! ```
//! use quantumforge::analytic::{ExactComplex, Rational, ScalarExpr};
//!
//! let x = ScalarExpr::symbol("x");
//! let f = ScalarExpr::pow(x.clone(), 3).unwrap(); // x^3
//! let df = f.differentiate("x").unwrap();
//! let area = f.integrate("x").unwrap(); // ∫x^3 dx = x^4/4
//! println!("d/dx x^3 = {df};  ∫x^3 dx = {area}");
//!
//! let four = ExactComplex::real(Rational::new(4, 1).unwrap());
//! let quadratic = ScalarExpr::subtract(ScalarExpr::pow(x, 2).unwrap(), ScalarExpr::exact(four)).unwrap();
//! let roots = quadratic.solve("x");
//! assert_eq!(roots.len(), 2);
//! for r in &roots { println!("exact root: {r}"); } // exact symbolic form
//! ```
//!
//! # Hamiltonians as Pauli sums
//!
//! [`analytic::PauliSum`] stores exact-rational coefficients over Pauli words and can
//! be converted to a sparse operator:
//!
//! ```
//! use quantumforge::analytic::{ExactComplex, Pauli, PauliSum, PauliWord};
//!
//! // H = X⊗I + I⊗Z
//! let mut h = PauliSum::zero(2);
//! h.add_term(ExactComplex::ONE, PauliWord::new(vec![Pauli::X, Pauli::I])).unwrap();
//! h.add_term(ExactComplex::ONE, PauliWord::new(vec![Pauli::I, Pauli::Z])).unwrap();
//! assert_eq!(h.terms().len(), 2);
//!
//! let op = h.to_sparse_operator().unwrap();
//! println!("H acts on a {}-dimensional space", op.output_space().dimension());
//! ```
//!
//! # QASM 2.0 import / export
//!
//! Circuits round-trip through OpenQASM 2.0:
//!
//! ```
//! use quantumforge::qasm::parse_qasm;
//! use quantumforge::qasm_export::export_qasm;
//!
//! let source = r#"OPENQASM 2.0;
//! include "qelib1.inc";
//! qreg q[2];
//! creg c[2];
//! h q[0];
//! cx q[0],q[1];
//! measure q -> c;"#;
//! let circuit = parse_qasm(source).unwrap();
//! let text = export_qasm(&circuit);
//! assert!(text.contains("cx q[0], q[1]"));
//! ```
//!
//! # Cost-aware circuit optimization
//!
//! The optimizer rewrites a circuit against a weighted cost model and returns
//! the original circuit unless the rewrite strictly lowers the estimate:
//!
//! ```
//! use quantumforge::{Circuit, Gate};
//! use quantumforge::optimizer::{optimize_for_cost_model, CircuitCostModel, OptimizeConfig};
//!
//! let mut circuit = Circuit::new();
//! circuit.push(Gate::H, 0);
//! circuit.push(Gate::H, 0); // cancelable pair
//! circuit.cnot(0, 1);
//!
//! let model = CircuitCostModel { cnot_gate: 10.0, depth: 2.0, ..Default::default() };
//! let (optimized, decision) = optimize_for_cost_model(&circuit, &OptimizeConfig::all(), &model)?;
//! assert!(optimized.operations().len() <= circuit.operations().len());
//! # Ok::<(), quantumforge::optimizer::CircuitCostModelError>(())
//! ```
//!
//! # Shot-aware VQE: SubsCoRe
//!
//! [`subscore`] implements *subspace in confident region* (arXiv:2502.01704),
//! which spends the measurement budget where it matters: VQE is optimized one
//! parameter axis at a time, and the number of shots at each observed point is
//! chosen so the whole updated axis stays inside the GP surrogate's confident
//! region. The threshold loosens while the energy drops quickly and tightens
//! near convergence.
//!
//! ```
//! use quantumforge::subscore::{GaussianProcess, axis_points, vqe_kernel};
//!
//! let counts = vec![1]; // one gate per parameter
//! let best = [0.0];
//! // Three equidistant observations determine this 1D subspace exactly.
//! let points = axis_points(&best, 0, &counts);
//! assert_eq!(points.len(), 3);
//!
//! let mut gp = GaussianProcess::new(2.0, 1.0, counts);
//! for (point, value) in points.iter().zip([1.0, -0.5, 1.0]) {
//!     gp.push(point.clone(), value, 1e-4);
//! }
//! // The surrogate recovers the dip at the middle observation.
//! assert!(gp.posterior_mean(&points[1]) < -0.2);
//! assert!((vqe_kernel(&best, &best, 2.0, 1.0, &[1]) - 1.0).abs() < 1e-12);
//! ```
//!
//! The shot budget is a thermostat: an observation averaged over `N` shots has
//! variance `eta^2 / N`, so the temperature in energy units is
//! `T = eta / sqrt(N)`, and spending fewer shots is literally running hotter.
//! [`subscore::UpdateRule::FreeEnergy`] uses it as the Gibbs acquisition
//! `argmin (<E> - T*S)`; [`subscore::UpdateRule::Thompson`] draws from the
//! posterior instead, which is a different and much hotter quantity.
//!
//! The same pipeline is available interactively as `vqe-subscore`.
//!
//! # Quantum noise and statistical mechanics
//!
//! The gate-noise channels are open-system dynamics, not just black boxes.
//! [`NoiseChannel::ThermalDamping`] is a finite-temperature amplitude-damping
//! channel whose fixed point is the Gibbs state with
//! `p1/p0 = exp(-beta*Delta)`, so a noise channel plus a bath is a thermostat;
//! [`DensityMatrix::von_neumann_entropy`] measures the entropy, and the
//! ordinary amplitude-damping channel is its `T = 0` limit. The shot budget is
//! a thermostat on the estimator (`T = eta/sqrt(N)`), and SubsCoRe can stop on
//! an information-gain (entropy-production) criterion. Readout error is a
//! classical channel: [`readout::ConfusionMatrix`] mitigates it by the inverse
//! matrix or by iterative Bayesian unfolding. For codes, [`qec::noise`]
//! simulates Pauli/readout noise and estimates a threshold by finite-size
//! scaling, and [`qtm::QuantumTuringMachine::landauer_heat_per_step`] prices an
//! irreversible classical step at `k_B T` times its entropy production.
//!
//! # Gradient strategies
//!
//! [`gradients`] offers the four differentiation rules a production variational
//! stack needs, plus [`gradients::GradientStrategy::Auto`], which picks the
//! cheapest one that applies to the circuit: parameter shift when the
//! expectation is sampled, adjoint otherwise, and nothing at all for a circuit
//! with a noise channel.
//!
//! ```
//! use quantumforge::gradients::{GradientOptions, GradientStrategy};
//! use quantumforge::{ParameterizedCircuit, RotationAxis, SingleQubitObservable};
//!
//! let mut circuit = ParameterizedCircuit::new(1);
//! circuit.rotation(RotationAxis::Y, 0, 0);
//!
//! // <Z> = cos(theta) after Ry(theta)|0>, so the exact derivative is -sin.
//! let estimate = circuit
//!     .gradient(
//!         &GradientOptions::default(),
//!         &[0.7],
//!         1,
//!         SingleQubitObservable::Z,
//!         0,
//!     )
//!     .unwrap();
//! assert_eq!(estimate.strategy, GradientStrategy::Adjoint);
//! assert!((estimate.gradient[0] + 0.7f64.sin()).abs() < 1e-12);
//!
//! let profile = circuit.circuit_profile();
//! assert_eq!(
//!     GradientStrategy::select(&profile),
//!     Some(GradientStrategy::Adjoint)
//! );
//! ```
//!
//! The REPL exposes the same choice as `gradient Z 0 method=backprop`.
//!
//! # Tensor networks and QAOA at scale
//!
//! Matrix product states with TEBD and DMRG live in [`tensor_network`], and
//! [`mps_qaoa`] runs QAOA on an MPS with a bounded bond dimension — the route to
//! MaxCut instances well beyond exact state vectors.
//!
//! [`qaoa_transfer`] implements parameter transfer (arXiv:2601.15760): optimize
//! the angles on a small donor graph, transfer them to a larger acceptor, then
//! jointly optimize only the trailing layers:
//!
//! ```
//! use quantumforge::mps_qaoa::MaxCutProblem;
//! use quantumforge::qaoa_transfer::{TransferOptions, run_parameter_transfer};
//!
//! let donor = MaxCutProblem::random_3_regular(8, 42);
//! let acceptor = MaxCutProblem::random_3_regular(10, 43);
//! let options = TransferOptions {
//!     depth: 2,
//!     donor_iterations: 20,
//!     ..TransferOptions::default()
//! };
//! let outcome = run_parameter_transfer(&donor, &acceptor, &options).unwrap();
//! println!("r_n = {:.4}  r_s = {:.4}", outcome.transferred_ratio, outcome.approximation_ratio);
//! # assert!(outcome.approximation_ratio > 0.0);
//! ```
//!
//! The same pipeline is available interactively as `qaoa-transfer` in the REPL.
//!
//! # Python bindings
//!
//! With the `python` cargo feature, the crate builds as an abi3 wheel
//! (`maturin build --features python`). The `quantumforge` Python package
//! exposes `Circuit`, `StateVector`, `Gate`, the surface-code builders, and
//! more; see `python/smoke_test.py` in the repository for a worked script.
//!
//! # The `qf` REPL
//!
//! The repository also ships an interactive REPL binary:
//!
//! ```text
//! $ cargo run --bin qf
//! qf> qubits 2
//! qf> add H[0]
//! qf> add CNOT[0,1]
//! qf> run
//! qf> probs
//!   |00>  0.500000
//!   |11>  0.500000
//! qf> quit
//! ```
//!
//! # Optional features
//!
//! | Feature   | Effect                                              |
//! |-----------|-----------------------------------------------------|
//! | `rayon`   | Parallel shot execution (on by default)             |
//! | `cuda`    | Legacy CUDA FFI path (requires a CUDA toolkit)      |
//! | `gpu`     | Dynamic-loading GPU path via `cudarc`               |
//! | `llvm`    | Scalar JIT compilation of numeric expressions       |
//! | `python`  | PyO3 bindings; builds an abi3 wheel with maturin    |
//! | `ibm` / `ionq` / `rigetti` | Hardware-provider scaffolds (offline)    |
//!
//! # Verified QFT and phase estimation
//!
//! [`algorithms::qft_circuit`] implements the forward DFT (up to a global
//! phase) for `N = 2^n`, and [`algorithms::qpe_circuit`] estimates the
//! eigenphase of a supplied unitary. Both are checked against independent
//! references in `tests/qft_qpe.rs`.
//!
//! ```
//! use quantumforge::algorithms::qpe_circuit;
//! use quantumforge::{Circuit, Gate, StateVector};
//!
//! let mut unitary = Circuit::new();
//! unitary.push(Gate::Rz(std::f64::consts::FRAC_PI_2), 0);
//! let qpe = qpe_circuit(unitary, 3);
//!
//! let mut circuit = Circuit::new();
//! circuit.push(Gate::X, 3); // target eigenstate |1>
//! for operation in qpe.operations() {
//!     circuit.operations_mut().push(operation.clone());
//! }
//! let state = circuit.run(StateVector::zero(4).unwrap()).unwrap();
//! let probabilities: Vec<f64> = state
//!     .amplitudes()
//!     .iter()
//!     .map(|amplitude| amplitude.norm_sqr())
//!     .collect();
//! let mass: f64 = (0..16)
//!     .filter(|index| index & 0b111 == 0b001)
//!     .map(|index| probabilities[index])
//!     .sum();
//! assert!(mass > 0.99, "eigenphase of Rz(pi/2) should peak at 001");
//! ```
//!
//! # Quantum chemistry (bounded scope)
//!
//! [`chemistry`] builds STO-3G integrals on hydrogen and helium, maps the
//! electronic Hamiltonian to qubits with Jordan-Wigner, and solves it with
//! ADAPT-VQE. It does not implement effective core potentials, relativistic
//! corrections or active-space selection, so it cannot produce a
//! first-principles iron atom. The full scope and build contract are in
//! `docs/quantum-chemistry-spec.md` in the repository.
//!
//! ```
//! use quantumforge::chemistry::{sto3g_integrals, Atom, Element};
//! use quantumforge::chemistry::mapping::{molecular_hamiltonian, FermionMapping};
//!
//! let atoms = [Atom { element: Element::He, position: [0.0, 0.0, 0.0] }];
//! let integrals = sto3g_integrals(&atoms).unwrap();
//! let hamiltonian = molecular_hamiltonian(&integrals, FermionMapping::JordanWigner).unwrap();
//! assert_eq!(hamiltonian.qubits(), 2);
//! ```
//!
//! # Quantum kernel learning
//!
//! [`qml`] implements the fidelity kernel `|⟨φ(x)|φ(y)⟩|²` with exact and
//! seeded sampled estimation, plus kernel-target alignment and kernel ridge
//! regression. It is a substrate for reproducible QML experiments, not a
//! claim of quantum advantage: every circuit here is classically simulated.
//!
//! ```
//! use quantumforge::qml::{kernel_target_alignment, FeatureMap, KernelMode, KernelRidgeModel, QuantumKernel};
//!
//! let rows = vec![vec![-1.0], vec![1.0]];
//! let labels = [-1i8, 1];
//! let kernel = QuantumKernel { feature_map: FeatureMap::Angle, mode: KernelMode::Exact };
//! let matrix = kernel.matrix(&rows, &rows).unwrap();
//! let alignment = kernel_target_alignment(&matrix, &labels).unwrap();
//! let model = KernelRidgeModel::fit(&matrix, &labels, 1e-6).unwrap();
//! assert!((-1.0..=1.0).contains(&alignment));
//! assert_eq!(model.predict_classes(&matrix).unwrap(), vec![-1, 1]);
//! ```
//!
//! # Quantum reservoir computing
//!
//! [`qrc`] implements a fixed, seeded quantum reservoir with a classical ridge
//! readout. It is a time-series feature extractor, not a claim of quantum
//! advantage: the quantum parameters are fixed and only the readout is fitted.
//!
//! ```
//! use quantumforge::qrc::{QuantumReservoir, ReservoirConfig, RidgeReadout};
//!
//! let config = ReservoirConfig { qubits: 2, seed: 7, washout: 1, layers: 2, ..Default::default() };
//! let series = vec![vec![0.1, 0.2], vec![0.3, -0.1], vec![0.5, 0.4]];
//! let features = QuantumReservoir::new(config).unwrap().run(&series).unwrap();
//! let targets = features.iter().map(|row| row[0]).collect::<Vec<_>>();
//! let readout = RidgeReadout::fit(&features, &targets, 1e-6).unwrap();
//! assert_eq!(readout.predict(&features).unwrap().len(), 2);
//! ```
//!
//! # Scope and limitations
//!
//! - State-vector memory is exponential in qubit count; density matrices
//!   grow faster and suit small systems.
//! - Pre-1.0: APIs may change between minor versions. See `API_STABILITY.md`
//!   in the repository for the compatibility contract.
//! - The CUDA path targets selected workloads; not every module has an
//!   accelerated backend.
//!
//! # Contributing
//!
//! Contributions are welcome! See [CONTRIBUTING.md](https://github.com/Junshenhuang-571/QuantumForge/blob/main/CONTRIBUTING.md)
//! for development setup, code style, and PR process. Good first issues include
//! adding doc comments, test coverage, and examples.
//!

#![deny(missing_docs)]

pub mod analytic;
pub mod aqc;
/// Quantum-chemistry integrals (currently STO-3G on hydrogen and helium).
pub mod chemistry;
pub mod collisional;
#[cfg(feature = "cuda")]
pub mod cuda;
pub mod dissipative;
pub mod experiment;
/// Field-theoretic gate constructions and their exact native decompositions.
pub mod field_gates;
/// Unsupported experimental interfaces that are not part of the supported simulator surface.
pub mod experimental {
    /// Marker stating the support status of everything in this namespace.
    pub const STATUS: &str = "unsupported experimental interfaces";
    #[cfg(feature = "ibm")]
    /// IBM Quantum provider scaffold, available only with the `ibm` feature.
    pub use crate::hardware::ibm;
    #[cfg(feature = "ionq")]
    /// IonQ provider scaffold, available only with the `ionq` feature.
    pub use crate::hardware::ionq;
    #[cfg(feature = "rigetti")]
    /// Rigetti provider scaffold, available only with the `rigetti` feature.
    pub use crate::hardware::rigetti;
}
#[cfg(feature = "llvm")]
pub mod llvm_backend;
pub mod mbqc;
pub mod monitored_circuits;
pub mod mps_qaoa;
pub mod noise_model;
pub mod noisy_optimizer;
pub mod numeric_ir;
pub mod parser;
pub use parser::parse_circuit;
pub mod algorithms;
pub mod algorithms_templates;
/// Typed OpenQASM-to-IR compilation pipeline.
pub mod compiler;
/// GPU-accelerated circuit optimizer pass (requires the `gpu` feature).
#[cfg(feature = "gpu")]
pub mod gpu_optimizer;
pub mod gradients;
pub mod hardware;
/// State-preparation isometries and their Ry/Rz/CNOT decomposition.
pub mod isometry;
/// Small dense complex linear algebra used by the synthesis passes.
pub mod linalg;
pub mod optimizer;
/// Parity-Fourier Interference Classifier experiment.
pub mod pfic;
#[cfg(feature = "pyo3")]
pub mod python;
pub mod qaoa_transfer;
pub mod qasm;
pub mod qasm_export;
pub mod qec;
/// Quantum kernel methods for machine-learning research.
pub mod qml;
/// Fixed quantum reservoirs with a classical ridge readout.
pub mod qrc;
pub mod qtm;
pub mod quantum;
/// Typed, validated circuit representation for compiler workflows.
pub mod quantum_ir;
pub mod readout;
pub mod repl;
/// Verified circuit resynthesis passes (ZYZ blocks, phase polynomials).
pub mod resynthesis;
pub mod serialize;
pub mod simulation_plan;
pub mod stabilizer;
pub mod subscore;
/// Device-neutral topology validation and two-qubit-basis lowering.
pub mod target;
pub mod tensor_network;
pub mod thermal;
pub mod vqt;

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;

/// A complex number with f64 real and imaginary parts.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Complex64 {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex64 {
    /// The additive identity `0 + 0i`.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// The multiplicative identity `1 + 0i`.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    /// The imaginary unit `i`.
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    /// Creates a complex number from real and imaginary parts.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    /// Returns the squared modulus `re^2 + im^2`.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    /// Returns the modulus (absolute value).
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }
    /// Returns the complex conjugate.
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

impl std::ops::Add for Complex64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}
impl std::ops::Sub for Complex64 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}
impl std::ops::Neg for Complex64 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}
impl std::ops::Mul for Complex64 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}
impl std::ops::Mul<f64> for Complex64 {
    type Output = Self;
    fn mul(self, rhs: f64) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}
impl std::ops::Div<f64> for Complex64 {
    type Output = Self;
    fn div(self, rhs: f64) -> Self {
        Self::new(self.re / rhs, self.im / rhs)
    }
}

#[derive(Clone, Debug, PartialEq)]
/// Errors that can occur during quantum operations.
pub enum QuantumError {
    /// The state contains no qubits.
    ZeroQubits,
    /// A dense state representation would exceed the supplied memory budget.
    MemoryBudgetExceeded {
        /// Minimum complex-number payload bytes required by the representation.
        required_bytes: u128,
        /// Caller supplied memory budget in bytes.
        budget_bytes: u128,
    },
    /// The requested dense representation size cannot be represented safely.
    SimulationSizeOverflow,
    /// The allocator could not reserve the requested dense state storage.
    MemoryAllocationFailed,
    /// The state-vector length is not a power of two; carries the offending length.
    StateSizeNotPowerOfTwo(usize),
    /// A qubit index is outside the valid range.
    QubitOutOfRange {
        /// The requested qubit index.
        qubit: usize,
        /// The number of qubits in the state.
        qubits: usize,
    },
    /// A two-qubit operation received an out-of-range or repeated qubit.
    InvalidQubitPair {
        /// The first qubit index.
        first: usize,
        /// The second qubit index.
        second: usize,
    },
    /// A probability outside `[0, 1]`; carries the value.
    InvalidProbability(f64),
    /// Training data is empty or contains non-finite values.
    InvalidTrainingData,
    /// A partial-trace subsystem selection is out of range or duplicated.
    InvalidSubsystemSelection,
    /// The operation requires a density-matrix state.
    OperationRequiresDensityMatrix,
    /// A density matrix is not Hermitian within the supplied tolerance.
    NonHermitianDensityMatrix,
    /// The operation requires shot execution.
    OperationRequiresShotExecution,
    /// The shot count is zero.
    InvalidShotCount,
    /// A classical bit index exceeds the supported maximum; carries the index.
    ClassicalBitOutOfRange(usize),
    /// The supplied parameter count does not match the circuit.
    InvalidParameterCount {
        /// The expected number of parameters.
        expected: usize,
        /// The number of parameters supplied.
        actual: usize,
    },
    /// The supplied input count does not match the circuit.
    InvalidInputCount {
        /// The expected number of encoded inputs.
        expected: usize,
        /// The number of inputs supplied.
        actual: usize,
    },
    /// A circuit parameter is not finite.
    NonFiniteParameter,
    /// The optimizer learning rate or batch size is invalid.
    InvalidOptimizerConfiguration,
    /// A finite-difference step was not positive and finite; carries the value.
    InvalidFiniteDifferenceStep(f64),
    /// An unsupported operation; carries a description.
    UnsupportedOperation(String),
    /// The operation exceeded its time budget.
    Timeout,
    #[cfg(feature = "cuda")]
    /// A CUDA operation failed; carries the driver, compiler, or backend message.
    CudaError(String),
}

impl fmt::Display for QuantumError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroQubits => write!(f, "a state vector must contain at least one qubit"),
            Self::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "dense state needs at least {required_bytes} bytes, exceeding the {budget_bytes}-byte memory budget"
            ),
            Self::SimulationSizeOverflow => {
                write!(
                    f,
                    "dense simulation size exceeds the supported addressable range"
                )
            }
            Self::MemoryAllocationFailed => {
                write!(f, "could not reserve memory for the dense quantum state")
            }
            Self::StateSizeNotPowerOfTwo(n) => {
                write!(f, "state vector length {n} is not a power of two")
            }
            Self::QubitOutOfRange { qubit, qubits } => {
                write!(f, "qubit index {qubit} is out of range for {qubits} qubits")
            }
            Self::InvalidQubitPair { first, second } => write!(
                f,
                "two-qubit operation requires distinct qubits, got {first} and {second}"
            ),
            Self::InvalidProbability(p) => {
                write!(f, "measurement probability must be in [0, 1], got {p}")
            }
            Self::InvalidTrainingData => write!(f, "training data must be non-empty and finite"),
            Self::InvalidSubsystemSelection => write!(
                f,
                "partial-trace subsystem selection must contain unique in-range qubit indices"
            ),
            Self::OperationRequiresDensityMatrix => write!(
                f,
                "this circuit operation requires density-matrix simulation"
            ),
            Self::NonHermitianDensityMatrix => {
                write!(f, "density matrix is not Hermitian within tolerance")
            }
            Self::OperationRequiresShotExecution => write!(
                f,
                "measurement and classically conditioned circuit operations require shot execution"
            ),
            Self::InvalidShotCount => write!(f, "shot count must be greater than zero"),
            Self::ClassicalBitOutOfRange(bit) => {
                write!(
                    f,
                    "classical bit index {bit} exceeds the supported maximum of 4095"
                )
            }
            Self::InvalidParameterCount { expected, actual } => {
                write!(f, "expected {expected} circuit parameters, got {actual}")
            }
            Self::InvalidInputCount { expected, actual } => {
                write!(f, "expected {expected} encoded inputs, got {actual}")
            }
            Self::NonFiniteParameter => write!(f, "circuit parameters must be finite"),
            Self::InvalidOptimizerConfiguration => write!(
                f,
                "optimizer learning rate and batch size must be positive and finite"
            ),
            Self::InvalidFiniteDifferenceStep(step) => write!(
                f,
                "finite-difference step must be positive and finite, got {step}"
            ),
            Self::UnsupportedOperation(msg) => write!(f, "unsupported operation: {msg}"),
            Self::Timeout => write!(f, "operation timed out"),
            #[cfg(feature = "cuda")]
            Self::CudaError(msg) => write!(f, "CUDA error: {msg}"),
        }
    }
}
impl Error for QuantumError {}

#[cfg(feature = "cuda")]
impl From<crate::cuda::CudaError> for QuantumError {
    fn from(e: crate::cuda::CudaError) -> Self {
        QuantumError::CudaError(e.to_string())
    }
}

#[derive(Clone, Debug, PartialEq)]
/// A quantum state vector over 2^n amplitudes.
pub struct StateVector {
    /// Complex amplitudes indexed by computational-basis state, least-significant
    /// qubit first.
    pub amplitudes: Vec<Complex64>,
    /// Number of qubits; `amplitudes.len() == 2^qubits`.
    pub qubits: usize,
}

#[derive(Clone, Debug)]
/// State vector whose amplitudes are exact `analytic::QuadComplex` values.
pub struct ExactStateVector {
    /// Exact amplitudes stored as rational coefficients of `1` and `sqrt(2)`.
    pub amplitudes: Vec<crate::analytic::QuadComplex>,
    /// Number of qubits.
    pub qubits: usize,
}

impl ExactStateVector {
    /// Returns the exact all-zero state on `qubits` qubits.
    pub fn zero(qubits: usize) -> Result<Self, QuantumError> {
        if qubits == 0 {
            return Err(QuantumError::ZeroQubits);
        }
        let mut amplitudes = vec![crate::analytic::QuadComplex::ZERO; 1usize << qubits];
        amplitudes[0] = crate::analytic::QuadComplex::ONE;
        Ok(Self { amplitudes, qubits })
    }

    /// Returns the exact amplitudes.
    pub fn amplitudes(&self) -> &[crate::analytic::QuadComplex] {
        &self.amplitudes
    }
    /// Returns the number of qubits.
    pub fn qubits(&self) -> usize {
        self.qubits
    }

    /// Applies a Hadamard gate to `qubit`.
    pub fn apply_h(&mut self, qubit: usize) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let step = 1usize << qubit;
        let half = crate::analytic::Rational::new(1, 2).unwrap();
        let n = self.amplitudes.len();
        let mut i = 0;
        while i < n {
            for j in i..(i + step) {
                let k = j + step;
                let a0 = self.amplitudes[j];
                let a1 = self.amplitudes[k];
                // new0 = (a0 + a1) / √2 = (b0+b1) + (a0+a1)/2 * √2
                // new1 = (a0 - a1) / √2 = (b0-b1) + (a0-a1)/2 * √2
                let sum_a_re =
                    a0.a.re
                        .checked_add(a1.a.re)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                let sum_a_im =
                    a0.a.im
                        .checked_add(a1.a.im)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                let sum_b_re =
                    a0.b.re
                        .checked_add(a1.b.re)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                let sum_b_im =
                    a0.b.im
                        .checked_add(a1.b.im)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                let diff_a_re =
                    a0.a.re
                        .checked_sub(a1.a.re)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                let diff_a_im =
                    a0.a.im
                        .checked_sub(a1.a.im)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                let diff_b_re =
                    a0.b.re
                        .checked_sub(a1.b.re)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                let diff_b_im =
                    a0.b.im
                        .checked_sub(a1.b.im)
                        .unwrap_or(crate::analytic::Rational::ZERO);
                self.amplitudes[j] = crate::analytic::QuadComplex {
                    a: crate::analytic::ExactComplex {
                        re: sum_b_re,
                        im: sum_b_im,
                    },
                    b: crate::analytic::ExactComplex {
                        re: sum_a_re
                            .checked_mul(half)
                            .unwrap_or(crate::analytic::Rational::ZERO),
                        im: sum_a_im
                            .checked_mul(half)
                            .unwrap_or(crate::analytic::Rational::ZERO),
                    },
                };
                self.amplitudes[k] = crate::analytic::QuadComplex {
                    a: crate::analytic::ExactComplex {
                        re: diff_b_re,
                        im: diff_b_im,
                    },
                    b: crate::analytic::ExactComplex {
                        re: diff_a_re
                            .checked_mul(half)
                            .unwrap_or(crate::analytic::Rational::ZERO),
                        im: diff_a_im
                            .checked_mul(half)
                            .unwrap_or(crate::analytic::Rational::ZERO),
                    },
                };
            }
            i += 2 * step;
        }
        Ok(())
    }
    /// Applies an S gate to `qubit`.
    pub fn apply_s(&mut self, qubit: usize) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        for (i, amp_slot) in self.amplitudes.iter_mut().enumerate() {
            if (i >> qubit) & 1 == 1 {
                *amp_slot = crate::analytic::QuadComplex {
                    a: amp_slot.a.mul_i(),
                    b: amp_slot.b.mul_i(),
                };
            }
        }
        Ok(())
    }

    /// Applies a T gate to `qubit`.
    pub fn apply_t(&mut self, qubit: usize) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        for (i, amp_slot) in self.amplitudes.iter_mut().enumerate() {
            if (i >> qubit) & 1 == 1 {
                *amp_slot = amp_slot.mul_t_factor();
            }
        }
        Ok(())
    }
    /// Applies an X gate to `qubit`.
    pub fn apply_x(&mut self, qubit: usize) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let step = 1usize << qubit;
        let n = self.amplitudes.len();
        let mut i = 0;
        while i < n {
            for j in i..(i + step) {
                self.amplitudes.swap(j, j + step);
            }
            i += 2 * step;
        }
        Ok(())
    }

    /// Applies a Z gate to `qubit`.
    pub fn apply_z(&mut self, qubit: usize) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let step = 1usize << qubit;
        let neg_one = crate::analytic::ExactComplex {
            re: crate::analytic::Rational::MINUS_ONE,
            im: crate::analytic::Rational::ZERO,
        };
        for (i, amp_slot) in self.amplitudes.iter_mut().enumerate() {
            if (i >> qubit) & 1 == 1 {
                amp_slot.a = amp_slot.a.checked_mul(neg_one).unwrap_or(amp_slot.a);
                amp_slot.b = amp_slot.b.checked_mul(neg_one).unwrap_or(amp_slot.b);
            }
        }
        let _ = step;
        Ok(())
    }

    /// Applies a CNOT gate with the given control and target.
    pub fn apply_cnot(&mut self, control: usize, target: usize) -> Result<(), QuantumError> {
        if control >= self.qubits || target >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: control.max(target),
                qubits: self.qubits,
            });
        }
        let n = 1usize << self.qubits;
        let affected: Vec<usize> = (0..n).filter(|&i| (i >> control) & 1 == 1).collect();
        for i in affected {
            let j = i ^ (1 << target);
            if j > i {
                self.amplitudes.swap(i, j);
            }
        }
        Ok(())
    }

    /// Applies a controlled-Z gate to `q0` and `q1`.
    pub fn apply_cz(&mut self, q0: usize, q1: usize) -> Result<(), QuantumError> {
        if q0 >= self.qubits || q1 >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: q0.max(q1),
                qubits: self.qubits,
            });
        }
        let neg_one = crate::analytic::ExactComplex {
            re: crate::analytic::Rational::MINUS_ONE,
            im: crate::analytic::Rational::ZERO,
        };
        for (i, amp_slot) in self.amplitudes.iter_mut().enumerate() {
            if (i >> q0) & 1 == 1 && (i >> q1) & 1 == 1 {
                amp_slot.a = amp_slot.a.checked_mul(neg_one).unwrap_or(amp_slot.a);
                amp_slot.b = amp_slot.b.checked_mul(neg_one).unwrap_or(amp_slot.b);
            }
        }
        Ok(())
    }

    /// Returns the squared norm, evaluated numerically and rounded to a rational.
    pub fn norm_sqr(&self) -> crate::analytic::Rational {
        // Compute numerically via Complex64 conversion since QuadComplex
        // involves √2 cross terms that aren't purely rational.
        let sum: f64 = self
            .amplitudes
            .iter()
            .map(|a| {
                let c = a.to_complex64();
                c.re * c.re + c.im * c.im
            })
            .sum();
        crate::analytic::Rational::new((sum * 1e12) as i128, 1_000_000_000_000)
            .unwrap_or(crate::analytic::Rational::ZERO)
    }
}

impl StateVector {
    /// Returns the all-zero state on `qubits` qubits.
    pub fn zero(qubits: usize) -> Result<Self, QuantumError> {
        Self::zero_with_memory_budget(qubits, u128::MAX)
    }

    /// Returns the all-zero state only when its amplitude payload fits a
    /// caller-supplied memory budget.
    ///
    /// The budget covers the complex amplitude array, not simulator workspaces
    /// or other process memory. Use [`crate::simulation_plan::estimate_dense_memory`]
    /// to see the corresponding density-matrix estimate as well.
    pub fn zero_with_memory_budget(
        qubits: usize,
        memory_budget_bytes: u128,
    ) -> Result<Self, QuantumError> {
        if qubits == 0 {
            return Err(QuantumError::ZeroQubits);
        }
        let dimension = 1usize
            .checked_shl(u32::try_from(qubits).map_err(|_| QuantumError::SimulationSizeOverflow)?)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        let required_bytes = (dimension as u128)
            .checked_mul(std::mem::size_of::<Complex64>() as u128)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        if required_bytes > memory_budget_bytes {
            return Err(QuantumError::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes: memory_budget_bytes,
            });
        }
        let mut amplitudes = Vec::new();
        amplitudes
            .try_reserve_exact(dimension)
            .map_err(|_| QuantumError::MemoryAllocationFailed)?;
        amplitudes.resize(dimension, Complex64::ZERO);
        amplitudes[0] = Complex64::ONE;
        Ok(Self { amplitudes, qubits })
    }

    /// Builds a state vector from amplitudes; the length must be a power of two of at least 2.
    pub fn from_amplitudes(amplitudes: Vec<Complex64>) -> Result<Self, QuantumError> {
        if amplitudes.len() < 2 {
            return Err(QuantumError::ZeroQubits);
        }
        if !amplitudes.len().is_power_of_two() {
            return Err(QuantumError::StateSizeNotPowerOfTwo(amplitudes.len()));
        }
        let qubits = amplitudes.len().ilog2() as usize;
        Ok(Self { amplitudes, qubits })
    }

    /// Returns the number of qubits.
    pub fn qubits(&self) -> usize {
        self.qubits
    }
    /// Converts the state into a `quantum::Ket` in a matching Hilbert space.
    pub fn to_ket(&self) -> Result<crate::quantum::Ket, crate::quantum::LinearError> {
        crate::quantum::Ket::new(
            crate::quantum::HilbertSpace::qubits(self.qubits)?,
            self.amplitudes.clone(),
        )
    }
    /// Returns the amplitudes.
    pub fn amplitudes(&self) -> &[Complex64] {
        &self.amplitudes
    }
    /// Returns mutable access to the amplitudes.
    pub fn amplitudes_mut(&mut self) -> &mut [Complex64] {
        &mut self.amplitudes
    }
    /// Returns the sum of the squared amplitude moduli.
    pub fn norm_sqr(&self) -> f64 {
        self.amplitudes.iter().map(|a| a.norm_sqr()).sum()
    }

    /// Divides every amplitude by the state norm; errors if the norm is zero or non-finite.
    pub fn normalize(&mut self) -> Result<(), QuantumError> {
        let norm = self.norm_sqr().sqrt();
        if norm == 0.0 || !norm.is_finite() {
            return Err(QuantumError::InvalidProbability(norm));
        }
        for amplitude in &mut self.amplitudes {
            *amplitude = *amplitude / norm;
        }
        Ok(())
    }

    /// Apply a one-qubit gate. Qubit 0 is the least-significant basis bit.
    pub fn apply(&mut self, gate: Gate, qubit: usize) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let (m00, m01, m10, m11) = gate.matrix();
        let mask = 1usize << qubit;
        let n = self.amplitudes.len();
        // Process in parallel if rayon is available
        #[cfg(feature = "rayon")]
        {
            use rayon::prelude::*;
            // Read old values first
            let old: Vec<Complex64> = self.amplitudes.clone();
            let new: Vec<Complex64> = (0..n)
                .into_par_iter()
                .map(|idx| {
                    if idx & mask == 0 {
                        m00 * old[idx] + m01 * old[idx | mask]
                    } else {
                        m10 * old[idx & !mask] + m11 * old[idx]
                    }
                })
                .collect();
            self.amplitudes = new;
        }
        #[cfg(not(feature = "rayon"))]
        {
            for base in 0..n {
                if base & mask == 0 {
                    let i0 = base;
                    let i1 = base | mask;
                    let a0 = self.amplitudes[i0];
                    let a1 = self.amplitudes[i1];
                    self.amplitudes[i0] = m00 * a0 + m01 * a1;
                    self.amplitudes[i1] = m10 * a0 + m11 * a1;
                }
            }
        }
        Ok(())
    }

    /// Applies a CNOT gate.
    pub fn apply_cnot(&mut self, control: usize, target: usize) -> Result<(), QuantumError> {
        self.check_pair(control, target)?;
        let control_mask = 1usize << control;
        let target_mask = 1usize << target;
        let free_qubits: Vec<usize> = (0..self.qubits)
            .filter(|&q| q != control && q != target)
            .collect();
        let n_free = free_qubits.len();
        for free_val in 0..(1usize << n_free) {
            let mut base = control_mask; // control=1, target=0
            for (i, &q) in free_qubits.iter().enumerate() {
                if free_val & (1 << i) != 0 {
                    base |= 1 << q;
                }
            }
            self.amplitudes.swap(base, base | target_mask);
        }
        Ok(())
    }

    /// Applies a controlled-Z gate.
    pub fn apply_cz(&mut self, first: usize, second: usize) -> Result<(), QuantumError> {
        self.check_pair(first, second)?;
        let first_mask = 1usize << first;
        let second_mask = 1usize << second;
        let free_qubits: Vec<usize> = (0..self.qubits)
            .filter(|&q| q != first && q != second)
            .collect();
        let n_free = free_qubits.len();
        for free_val in 0..(1usize << n_free) {
            let mut idx = first_mask | second_mask;
            for (i, &q) in free_qubits.iter().enumerate() {
                if free_val & (1 << i) != 0 {
                    idx |= 1 << q;
                }
            }
            self.amplitudes[idx] = self.amplitudes[idx] * -1.0;
        }
        Ok(())
    }

    /// Applies a SWAP gate.
    pub fn apply_swap(&mut self, first: usize, second: usize) -> Result<(), QuantumError> {
        self.check_pair(first, second)?;
        let first_mask = 1usize << first;
        let second_mask = 1usize << second;
        let free_qubits: Vec<usize> = (0..self.qubits)
            .filter(|&q| q != first && q != second)
            .collect();
        let n_free = free_qubits.len();
        for free_val in 0..(1usize << n_free) {
            let mut idx = second_mask; // first=0, second=1
            for (i, &q) in free_qubits.iter().enumerate() {
                if free_val & (1 << i) != 0 {
                    idx |= 1 << q;
                }
            }
            self.amplitudes.swap(idx, idx ^ first_mask ^ second_mask);
        }
        Ok(())
    }

    fn check_pair(&self, first: usize, second: usize) -> Result<(), QuantumError> {
        if first >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: first,
                qubits: self.qubits,
            });
        }
        if second >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: second,
                qubits: self.qubits,
            });
        }
        if first == second {
            return Err(QuantumError::InvalidQubitPair { first, second });
        }
        Ok(())
    }

    /// Returns the squared modulus of each amplitude.
    pub fn probabilities(&self) -> Vec<f64> {
        self.amplitudes.iter().map(|a| a.norm_sqr()).collect()
    }

    /// Returns the expectation of Z on `qubit`.
    pub fn expectation_z(&self, qubit: usize) -> Result<f64, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let mask = 1usize << qubit;
        Ok(self
            .amplitudes
            .iter()
            .enumerate()
            .map(|(index, amp)| {
                let sign = if index & mask == 0 { 1.0 } else { -1.0 };
                sign * amp.norm_sqr()
            })
            .sum())
    }

    /// Rényi entanglement entropy of order α for a bipartition: first `n_a` qubits
    /// form subsystem A. S_α = (1/(1-α)) log(Σ λ^α) where λ are eigenvalues
    /// of the reduced density matrix ρ_A. α=1 reduces to von Neumann entropy.
    /// α=2 is the collision entropy (related to purity).
    pub fn renyi_entropy(&self, n_a: usize, alpha: f64) -> Result<f64, QuantumError> {
        if n_a == 0 || n_a >= self.qubits {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.qubits - 1,
                actual: n_a,
            });
        }
        if (alpha - 1.0).abs() < 1e-12 {
            return self.entanglement_entropy(n_a);
        }
        let n_b = self.qubits - n_a;
        let dim_a = 1usize << n_a;
        let dim_b = 1usize << n_b;
        // Build reduced density matrix ρ_A
        let mut rho = vec![0.0f64; dim_a * dim_a];
        for i in 0..dim_a {
            for j in 0..dim_a {
                let mut val = 0.0f64;
                for b in 0..dim_b {
                    let idx_i = i * dim_b + b;
                    let idx_j = j * dim_b + b;
                    let amp_i = self.amplitudes[idx_i];
                    let amp_j = self.amplitudes[idx_j];
                    val += amp_i.re * amp_j.re + amp_i.im * amp_j.im;
                }
                rho[i * dim_a + j] = val;
            }
        }
        let mat = Mat::from_fn(dim_a, dim_a, |i, j| rho[i * dim_a + j]);
        use faer::diag::Diag;
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
        use faer::{Mat, Par};
        let par = Par::Seq;
        let params = Default::default();
        let mut s = Diag::<f64>::zeros(dim_a);
        let scratch = self_adjoint_evd_scratch::<f64>(dim_a, ComputeEigenvectors::No, par, params);
        let mut mem = MemBuffer::new(scratch);
        let stack = MemStack::new(&mut mem);
        let _ = self_adjoint_evd(mat.as_ref(), s.as_mut(), None, par, stack, params);
        // S_α = (1/(1-α)) log(Σ λ^α)
        let mut sum_lambda_alpha = 0.0f64;
        for i in 0..dim_a {
            let lam = s[i].max(0.0);
            if lam > 1e-15 {
                sum_lambda_alpha += lam.powf(alpha);
            }
        }
        if sum_lambda_alpha <= 0.0 {
            return Ok(0.0);
        }
        let s_renyi = sum_lambda_alpha.ln() / (1.0 - alpha);
        Ok(s_renyi)
    }
    /// Von Neumann entanglement entropy for a bipartition: first `n_a` qubits
    /// form subsystem A, the rest form subsystem B.
    /// S = -Tr(ρ_A log ρ_A) where ρ_A = Tr_B(|ψ⟩⟨ψ|).
    pub fn entanglement_entropy(&self, n_a: usize) -> Result<f64, QuantumError> {
        if n_a == 0 || n_a >= self.qubits {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.qubits - 1,
                actual: n_a,
            });
        }
        let n_b = self.qubits - n_a;
        let dim_a = 1usize << n_a;
        let dim_b = 1usize << n_b;
        // Build reduced density matrix ρ_A (dim_a × dim_a)
        let mut rho = vec![0.0f64; dim_a * dim_a];
        for i in 0..dim_a {
            for j in 0..dim_a {
                let mut val = 0.0f64;
                for b in 0..dim_b {
                    let idx_i = i * dim_b + b;
                    let idx_j = j * dim_b + b;
                    // ρ_A[i,j] = Σ_b ψ[i,b] * conj(ψ[j,b])
                    let amp_i = self.amplitudes[idx_i];
                    let amp_j = self.amplitudes[idx_j];
                    val += amp_i.re * amp_j.re + amp_i.im * amp_j.im;
                }
                rho[i * dim_a + j] = val;
            }
        }
        let mat = Mat::from_fn(dim_a, dim_a, |i, j| rho[i * dim_a + j]);
        use faer::diag::Diag;
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
        use faer::{Mat, Par};
        let par = Par::Seq;
        let params = Default::default();
        let mut s = Diag::<f64>::zeros(dim_a);
        let scratch = self_adjoint_evd_scratch::<f64>(dim_a, ComputeEigenvectors::No, par, params);
        let mut mem = MemBuffer::new(scratch);
        let stack = MemStack::new(&mut mem);
        let _ = self_adjoint_evd(mat.as_ref(), s.as_mut(), None, par, stack, params);
        // S = -Σ λ log λ
        let mut s_val = 0.0f64;
        for i in 0..dim_a {
            let lam = s[i].max(0.0);
            if lam > 1e-15 {
                s_val -= lam * lam.ln();
            }
        }
        Ok(s_val)
    }
    /// Returns the expectation of X on `qubit`.
    pub fn expectation_x(&self, qubit: usize) -> Result<f64, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let mask = 1usize << qubit;
        Ok((0..self.amplitudes.len())
            .filter(|i| i & mask == 0)
            .map(|i| (self.amplitudes[i].conj() * self.amplitudes[i | mask]).re * 2.0)
            .sum())
    }

    /// Returns the expectation of Y on `qubit`.
    pub fn expectation_y(&self, qubit: usize) -> Result<f64, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let mask = 1usize << qubit;
        Ok((0..self.amplitudes.len())
            .filter(|i| i & mask == 0)
            .map(|i| (self.amplitudes[i].conj() * self.amplitudes[i | mask]).im * 2.0)
            .sum())
    }

    /// Returns the expectation of `observable` on `qubit`.
    pub fn expectation(
        &self,
        observable: SingleQubitObservable,
        qubit: usize,
    ) -> Result<f64, QuantumError> {
        match observable {
            SingleQubitObservable::X => self.expectation_x(qubit),
            SingleQubitObservable::Y => self.expectation_y(qubit),
            SingleQubitObservable::Z => self.expectation_z(qubit),
        }
    }

    /// Measure one qubit and collapse the state. Returns the sampled bit.
    pub fn measure(&mut self, qubit: usize, rng: &mut SmallRng) -> Result<u8, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let mask = 1usize << qubit;
        let p_one: f64 = self
            .amplitudes
            .iter()
            .enumerate()
            .filter(|(index, _)| index & mask != 0)
            .map(|(_, amp)| amp.norm_sqr())
            .sum();
        let p_one = p_one.clamp(0.0, 1.0);
        let outcome = u8::from(rng.next_f64() < p_one);
        let probability = if outcome == 1 { p_one } else { 1.0 - p_one };
        if probability <= f64::EPSILON {
            return Err(QuantumError::InvalidProbability(probability));
        }
        let scale = probability.sqrt();
        for (index, amp) in self.amplitudes.iter_mut().enumerate() {
            if u8::from(index & mask != 0) != outcome {
                *amp = Complex64::ZERO;
            } else {
                *amp = *amp / scale;
            }
        }
        Ok(outcome)
    }

    /// Sample one Kraus trajectory for a local noise channel and normalize the
    /// selected pure-state branch. Repeated trajectories reproduce the channel
    /// when observables are averaged over shots.
    pub fn apply_channel_trajectory(
        &mut self,
        channel: NoiseChannel,
        qubit: usize,
        rng: &mut SmallRng,
    ) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        match channel {
            NoiseChannel::Depolarizing { probability } => {
                validate_probability(probability)?;
                let sample = rng.next_f64();
                if sample >= 1.0 - probability && probability > 0.0 {
                    let branch =
                        ((sample - (1.0 - probability)) * (3.0 / probability)).floor() as u8;
                    let gate = match branch.min(2) {
                        0 => Gate::X,
                        1 => Gate::Y,
                        _ => Gate::Z,
                    };
                    self.apply(gate, qubit)?;
                }
            }
            NoiseChannel::AmplitudeDamping { gamma } | NoiseChannel::PhaseDamping { gamma } => {
                validate_probability(gamma)?;
                let norm = self.norm_sqr();
                if !norm.is_finite() || norm <= f64::EPSILON {
                    return Err(QuantumError::InvalidProbability(norm));
                }
                let mask = 1usize << qubit;
                let probability_one: f64 = self
                    .amplitudes
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| index & mask != 0)
                    .map(|(_, amplitude)| amplitude.norm_sqr())
                    .sum();
                let jump_probability = (gamma * probability_one / norm).clamp(0.0, 1.0);
                let jump = rng.next_f64() < jump_probability;
                let branch_norm = if jump {
                    gamma * probability_one
                } else {
                    norm - gamma * probability_one
                };
                if !branch_norm.is_finite() || branch_norm <= f64::EPSILON {
                    return Err(QuantumError::InvalidProbability(branch_norm));
                }
                let inverse_norm = branch_norm.sqrt().recip();
                if jump {
                    let scale = gamma.sqrt() * inverse_norm;
                    for base in 0..self.amplitudes.len() {
                        if base & mask == 0 {
                            let excited = base | mask;
                            let value = self.amplitudes[excited] * scale;
                            match channel {
                                NoiseChannel::AmplitudeDamping { .. } => {
                                    self.amplitudes[base] = value;
                                    self.amplitudes[excited] = Complex64::ZERO;
                                }
                                NoiseChannel::PhaseDamping { .. } => {
                                    self.amplitudes[base] = Complex64::ZERO;
                                    self.amplitudes[excited] = value;
                                }
                                NoiseChannel::Depolarizing { .. } => unreachable!(),
                                NoiseChannel::ThermalDamping { .. } => unreachable!(),
                            }
                        }
                    }
                } else {
                    let excited_scale = (1.0 - gamma).sqrt() * inverse_norm;
                    for (index, amplitude) in self.amplitudes.iter_mut().enumerate() {
                        *amplitude = *amplitude
                            * if index & mask == 0 {
                                inverse_norm
                            } else {
                                excited_scale
                            };
                    }
                }
            }
            NoiseChannel::ThermalDamping { .. } => {
                let (gamma_up, gamma_down) =
                    channel.thermal_rates()?.expect("matched thermal channel");
                let norm = self.norm_sqr();
                if !norm.is_finite() || norm <= f64::EPSILON {
                    return Err(QuantumError::InvalidProbability(norm));
                }
                let mask = 1usize << qubit;
                let probability_one: f64 = self
                    .amplitudes
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| index & mask != 0)
                    .map(|(_, amplitude)| amplitude.norm_sqr())
                    .sum();
                let p1 = (probability_one / norm).clamp(0.0, 1.0);
                let p0 = 1.0 - p1;
                let down = p1 * gamma_down;
                let up = p0 * gamma_up;
                let stay = p0 * (1.0 - gamma_up) + p1 * (1.0 - gamma_down);
                let sample = rng.next_f64();
                let (branch_norm, branch) = if sample < down {
                    (down, 1u8)
                } else if sample < down + up {
                    (up, 2u8)
                } else {
                    (stay, 0u8)
                };
                if !branch_norm.is_finite() || branch_norm <= f64::EPSILON {
                    return Err(QuantumError::InvalidProbability(branch_norm));
                }
                let inverse_norm = branch_norm.sqrt().recip();
                match branch {
                    1 => {
                        let scale = gamma_down.sqrt() * inverse_norm;
                        for base in 0..self.amplitudes.len() {
                            if base & mask == 0 {
                                let value = self.amplitudes[base | mask] * scale;
                                self.amplitudes[base] = value;
                                self.amplitudes[base | mask] = Complex64::ZERO;
                            }
                        }
                    }
                    2 => {
                        let scale = gamma_up.sqrt() * inverse_norm;
                        for base in 0..self.amplitudes.len() {
                            if base & mask == 0 {
                                let value = self.amplitudes[base] * scale;
                                self.amplitudes[base | mask] = value;
                                self.amplitudes[base] = Complex64::ZERO;
                            }
                        }
                    }
                    _ => {
                        let ground_scale = (1.0 - gamma_up).sqrt() * inverse_norm;
                        let excited_scale = (1.0 - gamma_down).sqrt() * inverse_norm;
                        for (index, amplitude) in self.amplitudes.iter_mut().enumerate() {
                            *amplitude = *amplitude
                                * if index & mask == 0 {
                                    ground_scale
                                } else {
                                    excited_scale
                                };
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

fn expand_subsystems(
    kept: usize,
    environment: usize,
    keep_qubits: &[usize],
    traced_qubits: &[usize],
) -> usize {
    let mut full = 0usize;
    for (position, &qubit) in keep_qubits.iter().enumerate() {
        if kept & (1usize << position) != 0 {
            full |= 1usize << qubit;
        }
    }
    for (position, &qubit) in traced_qubits.iter().enumerate() {
        if environment & (1usize << position) != 0 {
            full |= 1usize << qubit;
        }
    }
    full
}

fn check_qubit_pair(first: usize, second: usize, qubits: usize) -> Result<(), QuantumError> {
    if first >= qubits {
        return Err(QuantumError::QubitOutOfRange {
            qubit: first,
            qubits,
        });
    }
    if second >= qubits {
        return Err(QuantumError::QubitOutOfRange {
            qubit: second,
            qubits,
        });
    }
    if first == second {
        return Err(QuantumError::InvalidQubitPair { first, second });
    }
    Ok(())
}

/// Dense mixed-state representation, stored as a row-major density matrix.
#[derive(Clone, Debug, PartialEq)]
pub struct DensityMatrix {
    entries: Vec<Complex64>,
    dimension: usize,
    qubits: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
/// A local single-qubit noise channel.
pub enum NoiseChannel {
    /// Depolarizing channel: with probability `probability` the qubit is
    /// replaced by the completely mixed state.
    Depolarizing {
        /// Probability that the qubit is depolarized.
        probability: f64,
    },
    /// Amplitude-damping channel.
    AmplitudeDamping {
        /// Damping rate in `[0, 1]`.
        gamma: f64,
    },
    /// Phase-damping channel.
    PhaseDamping {
        /// Damping rate in `[0, 1]`.
        gamma: f64,
    },
    /// Finite-temperature (thermalizing) amplitude-damping channel.
    ///
    /// `gamma_down` is the relaxation rate `|1> -> |0>`; `beta_delta` is
    /// `beta * Delta`, where `Delta = E_1 - E_0` is the energy gap from `|0>` to
    /// `|1>` (so the qubit Hamiltonian is `H = -(Delta/2) Z` in the computational
    /// basis). The excitation rate is
    /// `gamma_up = gamma_down * exp(-beta_delta)`, so the fixed point is the
    /// Gibbs state with `p1/p0 = exp(-beta_delta)`. Sending
    /// `beta_delta -> infinity` recovers [`NoiseChannel::AmplitudeDamping`].
    ThermalDamping {
        /// Relaxation rate in `[0, 1]`.
        gamma_down: f64,
        /// `beta * Delta`; must be non-negative.
        beta_delta: f64,
    },
}

impl NoiseChannel {
    /// Returns the channel parameters as a vector: one element for the
    /// three-parameter channels, two for [`NoiseChannel::ThermalDamping`].
    pub fn params(&self) -> Vec<f64> {
        match self {
            Self::Depolarizing { probability } => vec![*probability],
            Self::AmplitudeDamping { gamma } | Self::PhaseDamping { gamma } => vec![*gamma],
            Self::ThermalDamping {
                gamma_down,
                beta_delta,
            } => vec![*gamma_down, *beta_delta],
        }
    }

    /// `(gamma_up, gamma_down)` for a [`NoiseChannel::ThermalDamping`], or `None`
    /// for the other channels. Validates the parameters.
    pub(crate) fn thermal_rates(&self) -> Result<Option<(f64, f64)>, QuantumError> {
        match self {
            Self::ThermalDamping {
                gamma_down,
                beta_delta,
            } => {
                validate_probability(*gamma_down)?;
                if !beta_delta.is_finite() || *beta_delta < 0.0 {
                    return Err(QuantumError::InvalidProbability(*beta_delta));
                }
                let gamma_up = gamma_down * (-beta_delta).exp();
                Ok(Some((gamma_up, *gamma_down)))
            }
            _ => Ok(None),
        }
    }
}

impl DensityMatrix {
    #[cfg(feature = "cuda")]
    pub(crate) fn from_backend_entries(entries: Vec<Complex64>, qubits: usize) -> Self {
        let dimension = 1usize << qubits;
        debug_assert_eq!(entries.len(), dimension * dimension);
        Self {
            entries,
            dimension,
            qubits,
        }
    }

    /// Builds the pure-state density matrix `rho = |psi><psi|`.
    pub fn from_state(state: &StateVector) -> Self {
        let dimension = state.amplitudes.len();
        let mut entries = vec![Complex64::ZERO; dimension * dimension];
        for row in 0..dimension {
            for col in 0..dimension {
                entries[row * dimension + col] =
                    state.amplitudes[row] * state.amplitudes[col].conj();
            }
        }
        Self {
            entries,
            dimension,
            qubits: state.qubits,
        }
    }

    /// Returns the maximally mixed state `I / 2^n`.
    pub fn maximally_mixed(qubits: usize) -> Result<Self, QuantumError> {
        Self::maximally_mixed_with_memory_budget(qubits, u128::MAX)
    }

    /// Returns the maximally mixed state only when its dense entry payload fits
    /// a caller-supplied memory budget.
    ///
    /// The budget covers the density-matrix entries, not temporary workspaces
    /// or other process memory.
    pub fn maximally_mixed_with_memory_budget(
        qubits: usize,
        memory_budget_bytes: u128,
    ) -> Result<Self, QuantumError> {
        if qubits == 0 {
            return Err(QuantumError::ZeroQubits);
        }
        let dimension = 1usize
            .checked_shl(u32::try_from(qubits).map_err(|_| QuantumError::SimulationSizeOverflow)?)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        let entry_count = dimension
            .checked_mul(dimension)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        let required_bytes = (entry_count as u128)
            .checked_mul(std::mem::size_of::<Complex64>() as u128)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        if required_bytes > memory_budget_bytes {
            return Err(QuantumError::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes: memory_budget_bytes,
            });
        }
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(entry_count)
            .map_err(|_| QuantumError::MemoryAllocationFailed)?;
        entries.resize(entry_count, Complex64::ZERO);
        for i in 0..dimension {
            entries[i * dimension + i] = Complex64::new(1.0 / dimension as f64, 0.0);
        }
        Ok(Self {
            entries,
            dimension,
            qubits,
        })
    }

    /// Create a density matrix from raw entries and qubit count.
    /// Useful for constructing custom density matrices (e.g., padded with ancillas).
    pub fn from_entries(entries: Vec<Complex64>, qubits: usize) -> Self {
        let dimension = 1usize << qubits;
        debug_assert_eq!(entries.len(), dimension * dimension);
        Self {
            entries,
            dimension,
            qubits,
        }
    }

    /// Returns the number of qubits.
    pub fn qubits(&self) -> usize {
        self.qubits
    }

    /// Matrix dimension (2^n for n qubits).
    pub fn dimension(&self) -> usize {
        self.dimension
    }

    /// Returns the row-major density-matrix entries.
    pub fn entries(&self) -> &[Complex64] {
        &self.entries
    }
    /// Returns the trace of the density matrix.
    pub fn trace(&self) -> Complex64 {
        (0..self.dimension)
            .map(|i| self.entries[i * self.dimension + i])
            .fold(Complex64::ZERO, |a, b| a + b)
    }
    /// Returns the purity `Tr(rho^2)`.
    pub fn purity(&self) -> f64 {
        // For Hermitian rho, Tr(rho^2) = sum_ij |rho_ij|^2.
        self.entries.iter().map(|x| x.norm_sqr()).sum()
    }

    /// Von Neumann entropy `S = -Tr(rho ln rho)` in natural units.
    ///
    /// The eigenvalues are computed with a Hermitian eigensolver; eigenvalues at
    /// or below zero contribute nothing (`0 ln 0 = 0`). Returns
    /// [`QuantumError::NonHermitianDensityMatrix`] when `rho` departs from
    /// Hermiticity by more than `tolerance`.
    pub fn von_neumann_entropy(&self) -> Result<f64, QuantumError> {
        const TOLERANCE: f64 = 1e-9;
        let n = self.dimension;
        for row in 0..n {
            for col in 0..n {
                let difference = self.entries[row * n + col] - self.entries[col * n + row].conj();
                if difference.norm_sqr().sqrt() > TOLERANCE {
                    return Err(QuantumError::NonHermitianDensityMatrix);
                }
            }
        }
        use faer::c64;
        use faer::diag::Diag;
        use faer::dyn_stack::{MemBuffer, MemStack};
        use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
        use faer::{Mat, Par};
        let matrix = Mat::from_fn(n, n, |i, j| {
            let entry = self.entries[i * n + j];
            c64::new(entry.re, entry.im)
        });
        let par = Par::Seq;
        let params = Default::default();
        let mut eigenvalues = Diag::<c64>::zeros(n);
        let scratch = self_adjoint_evd_scratch::<c64>(n, ComputeEigenvectors::No, par, params);
        let mut memory = MemBuffer::new(scratch);
        let stack = MemStack::new(&mut memory);
        let _ = self_adjoint_evd(
            matrix.as_ref(),
            eigenvalues.as_mut(),
            None,
            par,
            stack,
            params,
        );
        let mut entropy = 0.0;
        for index in 0..n {
            let lambda = eigenvalues[index].re.max(0.0);
            if lambda > 1e-15 {
                entropy -= lambda * lambda.ln();
            }
        }
        Ok(entropy)
    }

    /// Apply a unitary operator to both sides of the density matrix:
    /// `rho <- U rho U†`.
    pub fn apply_unitary(
        &mut self,
        unitary: &crate::quantum::Operator,
        tolerance: f64,
    ) -> Result<(), crate::quantum::LinearError> {
        use crate::quantum::LinearError;
        if !tolerance.is_finite() || tolerance < 0.0 {
            return Err(LinearError::InvalidTolerance);
        }
        let input = unitary.input_space().dimension();
        let output = unitary.output_space().dimension();
        if input != output {
            return Err(LinearError::NotEndomorphism);
        }
        if input != self.dimension {
            return Err(LinearError::DimensionMismatch {
                expected: self.dimension,
                actual: input,
            });
        }
        if !unitary.is_unitary(tolerance) {
            return Err(LinearError::NotUnitary);
        }
        let n = self.dimension;
        // Step 1: temp = U * rho  (cache-friendly: iterate inner in outer loop)
        let mut temp = vec![Complex64::ZERO; n * n];
        for row in 0..n {
            for inner in 0..n {
                let u = unitary.entries()[row * n + inner];
                for col in 0..n {
                    temp[row * n + col] = temp[row * n + col] + u * self.entries[inner * n + col];
                }
            }
        }
        // Step 2: evolved = temp * U^dagger = temp * conj(U^T)  (cache-friendly)
        let mut evolved = vec![Complex64::ZERO; n * n];
        for row in 0..n {
            for inner in 0..n {
                let t = temp[row * n + inner];
                for col in 0..n {
                    evolved[row * n + col] =
                        evolved[row * n + col] + t * unitary.entries()[col * n + inner].conj();
                }
            }
        }
        self.entries = evolved;
        Ok(())
    }

    /// Evolve under a time-independent Hermitian Hamiltonian using
    /// `rho(t) = exp(-iHt) rho(0) exp(iHt)`.
    pub fn evolve_with_hamiltonian(
        &mut self,
        hamiltonian: &crate::quantum::Operator,
        time: f64,
        tolerance: f64,
        max_sweeps: usize,
    ) -> Result<(), crate::quantum::LinearError> {
        let evolution = hamiltonian.evolution_operator(time, tolerance, max_sweeps)?;
        self.apply_unitary(&evolution, tolerance)
    }

    /// Returns the expectation of Z on `qubit`.
    pub fn expectation_z(&self, qubit: usize) -> Result<f64, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let mask = 1usize << qubit;
        Ok((0..self.dimension)
            .map(|i| {
                let sign = if i & mask == 0 { 1.0 } else { -1.0 };
                sign * self.entries[i * self.dimension + i].re
            })
            .sum())
    }

    /// Returns the expectation of `observable` on `qubit`.
    pub fn expectation(
        &self,
        observable: SingleQubitObservable,
        qubit: usize,
    ) -> Result<f64, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        match observable {
            SingleQubitObservable::Z => self.expectation_z(qubit),
            SingleQubitObservable::X | SingleQubitObservable::Y => {
                let mask = 1usize << qubit;
                let mut value = 0.0;
                for row in 0..self.dimension {
                    if row & mask == 0 {
                        let paired = row | mask;
                        let coherence = self.entries[row * self.dimension + paired];
                        value += match observable {
                            SingleQubitObservable::X => 2.0 * coherence.re,
                            SingleQubitObservable::Y => -2.0 * coherence.im,
                            SingleQubitObservable::Z => unreachable!(),
                        };
                    }
                }
                Ok(value)
            }
        }
    }

    /// Returns the probability of measuring `1` on `qubit`.
    pub fn probability_one(&self, qubit: usize) -> Result<f64, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let mask = 1usize << qubit;
        Ok((0..self.dimension)
            .filter(|i| i & mask != 0)
            .map(|i| self.entries[i * self.dimension + i].re)
            .sum::<f64>()
            .clamp(0.0, 1.0))
    }

    /// Sample and projectively measure a qubit, returning the observed bit.
    pub fn measure(&mut self, qubit: usize, rng: &mut SmallRng) -> Result<u8, QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let p_one = self.probability_one(qubit)?;
        let outcome = u8::from(rng.next_f64() < p_one);
        let probability = if outcome == 1 { p_one } else { 1.0 - p_one };
        if probability <= f64::EPSILON {
            return Err(QuantumError::InvalidProbability(probability));
        }
        let mask = 1usize << qubit;
        for row in 0..self.dimension {
            for col in 0..self.dimension {
                if u8::from(row & mask != 0) != outcome || u8::from(col & mask != 0) != outcome {
                    self.entries[row * self.dimension + col] = Complex64::ZERO;
                } else {
                    self.entries[row * self.dimension + col] =
                        self.entries[row * self.dimension + col] / probability;
                }
            }
        }
        Ok(outcome)
    }

    /// Trace out every qubit not listed in `keep_qubits`. Output qubit ordering
    /// follows the order of indices supplied by the caller.
    pub fn partial_trace(&self, keep_qubits: &[usize]) -> Result<Self, QuantumError> {
        let mut seen = vec![false; self.qubits];
        for &qubit in keep_qubits {
            if qubit >= self.qubits || seen[qubit] {
                return Err(QuantumError::InvalidSubsystemSelection);
            }
            seen[qubit] = true;
        }
        let traced: Vec<usize> = (0..self.qubits).filter(|q| !seen[*q]).collect();
        let kept_dimension = 1usize << keep_qubits.len();
        let traced_dimension = 1usize << traced.len();
        let mut entries = vec![Complex64::ZERO; kept_dimension * kept_dimension];
        for row in 0..kept_dimension {
            for col in 0..kept_dimension {
                let mut value = Complex64::ZERO;
                for environment in 0..traced_dimension {
                    let full_row = expand_subsystems(row, environment, keep_qubits, &traced);
                    let full_col = expand_subsystems(col, environment, keep_qubits, &traced);
                    value = value + self.entries[full_row * self.dimension + full_col];
                }
                entries[row * kept_dimension + col] = value;
            }
        }
        Ok(Self {
            entries,
            dimension: kept_dimension,
            qubits: keep_qubits.len(),
        })
    }

    /// Applies a CNOT gate to both sides of the density matrix.
    pub fn apply_cnot(&mut self, control: usize, target: usize) -> Result<(), QuantumError> {
        check_qubit_pair(control, target, self.qubits)?;
        let control_mask = 1usize << control;
        let target_mask = 1usize << target;
        self.apply_basis_permutation(|index| {
            if index & control_mask != 0 {
                index ^ target_mask
            } else {
                index
            }
        });
        Ok(())
    }

    /// Applies a controlled-Z gate.
    pub fn apply_cz(&mut self, first: usize, second: usize) -> Result<(), QuantumError> {
        check_qubit_pair(first, second, self.qubits)?;
        let a = 1usize << first;
        let b = 1usize << second;
        for row in 0..self.dimension {
            for col in 0..self.dimension {
                if row & a != 0 && row & b != 0 {
                    self.entries[row * self.dimension + col] =
                        self.entries[row * self.dimension + col] * -1.0;
                }
                if col & a != 0 && col & b != 0 {
                    self.entries[row * self.dimension + col] =
                        self.entries[row * self.dimension + col] * -1.0;
                }
            }
        }
        Ok(())
    }

    /// Applies a SWAP gate.
    pub fn apply_swap(&mut self, first: usize, second: usize) -> Result<(), QuantumError> {
        check_qubit_pair(first, second, self.qubits)?;
        let a = 1usize << first;
        let b = 1usize << second;
        self.apply_basis_permutation(|index| {
            if (index & a == 0) != (index & b == 0) {
                index ^ a ^ b
            } else {
                index
            }
        });
        Ok(())
    }

    fn apply_basis_permutation(&mut self, permute: impl Fn(usize) -> usize) {
        let original = self.entries.clone();
        for row in 0..self.dimension {
            for col in 0..self.dimension {
                self.entries[row * self.dimension + col] =
                    original[permute(row) * self.dimension + permute(col)];
            }
        }
    }

    /// Apply rho <- U rho U† for a single-qubit unitary.
    pub fn apply(&mut self, gate: Gate, qubit: usize) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        let (m00, m01, m10, m11) = gate.matrix();
        self.apply_local_matrix(m00, m01, m10, m11, qubit);
        Ok(())
    }

    /// Applies a noise channel to `qubit`.
    pub fn apply_channel(
        &mut self,
        channel: NoiseChannel,
        qubit: usize,
    ) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        match channel {
            NoiseChannel::Depolarizing { probability } => {
                self.depolarize(qubit, probability)?;
            }
            NoiseChannel::AmplitudeDamping { gamma } => {
                validate_probability(gamma)?;
                let k0 = (
                    Complex64::ONE,
                    Complex64::ZERO,
                    Complex64::ZERO,
                    Complex64::new((1.0 - gamma).sqrt(), 0.0),
                );
                let k1 = (
                    Complex64::ZERO,
                    Complex64::new(gamma.sqrt(), 0.0),
                    Complex64::ZERO,
                    Complex64::ZERO,
                );
                self.apply_kraus(&[k0, k1], qubit);
            }
            NoiseChannel::PhaseDamping { gamma } => {
                validate_probability(gamma)?;
                let k0 = (
                    Complex64::ONE,
                    Complex64::ZERO,
                    Complex64::ZERO,
                    Complex64::new((1.0 - gamma).sqrt(), 0.0),
                );
                let k1 = (
                    Complex64::ZERO,
                    Complex64::ZERO,
                    Complex64::ZERO,
                    Complex64::new(gamma.sqrt(), 0.0),
                );
                self.apply_kraus(&[k0, k1], qubit);
            }
            NoiseChannel::ThermalDamping { .. } => {
                let (gamma_up, gamma_down) =
                    channel.thermal_rates()?.expect("matched thermal channel");
                let k0 = (
                    Complex64::new((1.0 - gamma_up).sqrt(), 0.0),
                    Complex64::ZERO,
                    Complex64::ZERO,
                    Complex64::new((1.0 - gamma_down).sqrt(), 0.0),
                );
                let k1 = (
                    Complex64::ZERO,
                    Complex64::new(gamma_down.sqrt(), 0.0),
                    Complex64::ZERO,
                    Complex64::ZERO,
                );
                let k2 = (
                    Complex64::ZERO,
                    Complex64::ZERO,
                    Complex64::new(gamma_up.sqrt(), 0.0),
                    Complex64::ZERO,
                );
                self.apply_kraus(&[k0, k1, k2], qubit);
            }
        }
        Ok(())
    }

    fn apply_kraus(
        &mut self,
        operators: &[(Complex64, Complex64, Complex64, Complex64)],
        qubit: usize,
    ) {
        let mut sum = vec![Complex64::ZERO; self.entries.len()];
        for &(a, b, c, d) in operators {
            let branch = self.local_transform(a, b, c, d, qubit);
            for (total, value) in sum.iter_mut().zip(branch) {
                *total = *total + value;
            }
        }
        self.entries = sum;
    }

    fn apply_local_matrix(
        &mut self,
        m00: Complex64,
        m01: Complex64,
        m10: Complex64,
        m11: Complex64,
        qubit: usize,
    ) {
        self.entries = self.local_transform(m00, m01, m10, m11, qubit);
    }

    fn local_transform(
        &self,
        m00: Complex64,
        m01: Complex64,
        m10: Complex64,
        m11: Complex64,
        qubit: usize,
    ) -> Vec<Complex64> {
        let mask = 1usize << qubit;
        let mut left = vec![Complex64::ZERO; self.entries.len()];
        for row in 0..self.dimension {
            let row0 = row & !mask;
            let row1 = row0 | mask;
            for col in 0..self.dimension {
                let a = self.entries[row0 * self.dimension + col];
                let b = self.entries[row1 * self.dimension + col];
                let out = if row & mask == 0 {
                    m00 * a + m01 * b
                } else {
                    m10 * a + m11 * b
                };
                left[row * self.dimension + col] = out;
            }
        }
        let mut out = vec![Complex64::ZERO; self.entries.len()];
        for row in 0..self.dimension {
            for col in 0..self.dimension {
                let col0 = col & !mask;
                let col1 = col0 | mask;
                let a = left[row * self.dimension + col0];
                let b = left[row * self.dimension + col1];
                out[row * self.dimension + col] = if col & mask == 0 {
                    a * m00.conj() + b * m01.conj()
                } else {
                    a * m10.conj() + b * m11.conj()
                };
            }
        }
        out
    }

    /// Apply the single-qubit depolarizing channel:
    /// (1-p) rho + p/3 (X rho X + Y rho Y + Z rho Z).
    pub fn depolarize(&mut self, qubit: usize, probability: f64) -> Result<(), QuantumError> {
        if qubit >= self.qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit,
                qubits: self.qubits,
            });
        }
        validate_probability(probability)?;
        let original = self.clone();
        let mut mixed = Self {
            entries: vec![Complex64::ZERO; self.entries.len()],
            dimension: self.dimension,
            qubits: self.qubits,
        };
        for gate in [Gate::X, Gate::Y, Gate::Z] {
            let mut branch = original.clone();
            branch.apply(gate, qubit)?;
            for (sum, value) in mixed.entries.iter_mut().zip(branch.entries) {
                *sum = *sum + value * (probability / 3.0);
            }
        }
        for (sum, value) in mixed.entries.iter_mut().zip(original.entries) {
            *sum = *sum + value * (1.0 - probability);
        }
        self.entries = mixed.entries;
        Ok(())
    }
}

fn validate_probability(probability: f64) -> Result<(), QuantumError> {
    if !probability.is_finite() || !(0.0..=1.0).contains(&probability) {
        Err(QuantumError::InvalidProbability(probability))
    } else {
        Ok(())
    }
}

/// Quantum gates supported by the simulator.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub enum Gate {
    /// Identity gate.
    I,
    /// Pauli-X gate.
    X,
    /// Pauli-Y gate.
    Y,
    /// Pauli-Z gate.
    Z,
    /// Hadamard gate.
    H,
    /// S (phase) gate.
    S,
    /// Adjoint of the S gate.
    Sdg,
    /// T gate.
    T,
    /// Adjoint of the T gate.
    Tdg,
    /// Rotation about the X axis by `theta` radians.
    Rx(f64),
    /// Rotation about the Y axis by `theta` radians.
    Ry(f64),
    /// Rotation about the Z axis by `theta` radians.
    Rz(f64),
}
impl Gate {
    /// Returns the 2x2 matrix as `(m00, m01, m10, m11)` in row-major order.
    pub fn matrix(self) -> (Complex64, Complex64, Complex64, Complex64) {
        let z = Complex64::ZERO;
        let o = Complex64::ONE;
        let i = Complex64::I;
        let s = std::f64::consts::FRAC_1_SQRT_2;
        match self {
            Self::I => (o, z, z, o),
            Self::X => (z, o, o, z),
            Self::Y => (z, Complex64::new(0.0, -1.0), i, z),
            Self::Z => (o, z, z, Complex64::new(-1.0, 0.0)),
            Self::H => (
                Complex64::new(s, 0.0),
                Complex64::new(s, 0.0),
                Complex64::new(s, 0.0),
                Complex64::new(-s, 0.0),
            ),
            Self::S => (o, z, z, i),                           // diag(1, i)
            Self::Sdg => (o, z, z, Complex64::new(0.0, -1.0)), // diag(1, -i)
            Self::T => (
                o,
                z,
                z,
                Complex64::new(
                    std::f64::consts::FRAC_1_SQRT_2,
                    std::f64::consts::FRAC_1_SQRT_2,
                ),
            ), // diag(1, e^{iπ/4})
            Self::Tdg => (
                o,
                z,
                z,
                Complex64::new(
                    std::f64::consts::FRAC_1_SQRT_2,
                    -std::f64::consts::FRAC_1_SQRT_2,
                ),
            ), // diag(1, e^{-iπ/4})
            Self::Rx(theta) => {
                let c = (theta * 0.5).cos();
                let si = (theta * 0.5).sin();
                (
                    Complex64::new(c, 0.0),
                    Complex64::new(0.0, -si),
                    Complex64::new(0.0, -si),
                    Complex64::new(c, 0.0),
                )
            }
            Self::Ry(theta) => {
                let c = (theta * 0.5).cos();
                let si = (theta * 0.5).sin();
                (
                    Complex64::new(c, 0.0),
                    Complex64::new(-si, 0.0),
                    Complex64::new(si, 0.0),
                    Complex64::new(c, 0.0),
                )
            }
            Self::Rz(theta) => {
                let half = theta * 0.5;
                (
                    Complex64::new(half.cos(), -half.sin()),
                    z,
                    z,
                    Complex64::new(half.cos(), half.sin()),
                )
            }
        }
    }

    /// Returns the rotation angle for `Rx`/`Ry`/`Rz`, otherwise an empty vector.
    pub fn params(&self) -> Vec<f64> {
        match self {
            Self::Rx(theta) | Self::Ry(theta) | Self::Rz(theta) => vec![*theta],
            _ => vec![],
        }
    }
}

impl fmt::Display for Gate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::I => write!(f, "I"),
            Self::X => write!(f, "X"),
            Self::Y => write!(f, "Y"),
            Self::Z => write!(f, "Z"),
            Self::H => write!(f, "H"),
            Self::S => write!(f, "S"),
            Self::Sdg => write!(f, "Sdg"),
            Self::T => write!(f, "T"),
            Self::Tdg => write!(f, "Tdg"),
            Self::Rx(t) => write!(f, "Rx({t})"),
            Self::Ry(t) => write!(f, "Ry({t})"),
            Self::Rz(t) => write!(f, "Rz({t})"),
        }
    }
}

pub(crate) fn rotation_gate(axis: RotationAxis, theta: f64) -> Gate {
    match axis {
        RotationAxis::X => Gate::Rx(theta),
        RotationAxis::Y => Gate::Ry(theta),
        RotationAxis::Z => Gate::Rz(theta),
    }
}

pub(crate) fn adjoint_gate(gate: Gate) -> Gate {
    match gate {
        Gate::Rx(theta) => Gate::Rx(-theta),
        Gate::Ry(theta) => Gate::Ry(-theta),
        Gate::Rz(theta) => Gate::Rz(-theta),
        Gate::S => Gate::Sdg,
        Gate::Sdg => Gate::S,
        Gate::T => Gate::Tdg,
        Gate::Tdg => Gate::T,
        self_adjoint => self_adjoint,
    }
}

// `Copy` and `Eq` are both dropped: a `ChiralPhase` carries an `f64`, and an
// angle is the one payload on which a silent bit-copy or a float equality is
// worse than a clone. `PartialEq` stays, since callers compare operations to
// check a rewrite, and `f64` equality is well defined for the angles used here.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
/// One operation in a `Circuit`.
pub enum CircuitOp {
    /// A one-qubit gate applied to `target`.
    SingleQubit {
        /// The gate to apply.
        gate: Gate,
        /// The target qubit.
        target: usize,
    },
    /// A CNOT gate.
    Cnot {
        /// The control qubit.
        control: usize,
        /// The target qubit.
        target: usize,
    },
    /// A controlled-Z gate.
    Cz {
        /// The first qubit.
        first: usize,
        /// The second qubit.
        second: usize,
    },
    /// A SWAP gate.
    Swap {
        /// The first qubit.
        first: usize,
        /// The second qubit.
        second: usize,
    },
    /// A Chiral Phase Shift: `Rz(-theta)` on the target, applied only when the
    /// control is `|0>`.
    ///
    /// Defined in `chiral_phase_matrix`, with the reasoning for why the obvious
    /// reading of "a phase depending on the control-target phase difference" is
    /// separable and so cannot be what was meant.
    ChiralPhase {
        /// The rotation angle, in radians.
        theta: f64,
        /// The control qubit, whose `|0>` branch carries the rotation.
        control: usize,
        /// The target qubit, which the rotation acts on.
        target: usize,
    },
    /// A state-preparation isometry `V: C^{2^n} -> C^{2^m}`.
    ///
    /// The compiler treats this as a single node; `isometry::isometry_decomposition`
    /// lowers the state-preparation case (`n = 0`) to `Ry`/`Rz`/`CNOT`. The
    /// qubits it acts on are `qubits`, low bit first: the first `n` carry the
    /// input register and the remaining `m - n` are ancilla that must start in
    /// `|0>`. See `crate::isometry`.
    Isometry {
        /// The validated isometry matrix.
        iso: crate::isometry::Isometry,
        /// The qubits the isometry acts on, local bit `t` mapped to `qubits[t]`.
        qubits: Vec<usize>,
    },
    /// A noise channel applied to `target`.
    Channel {
        /// The noise channel to apply.
        channel: NoiseChannel,
        /// The target qubit.
        target: usize,
    },
    /// A projective measurement whose outcome is written to a classical bit.
    Measure {
        /// The measured qubit.
        target: usize,
        /// The classical bit that receives the outcome.
        classical_bit: usize,
    },
    /// A one-qubit gate applied only when a classical bit has the requested value.
    ConditionalSingleQubit {
        /// The classical bit to test.
        classical_bit: usize,
        /// The value the classical bit must hold; masked to one bit.
        value: u8,
        /// The gate to apply when the condition holds.
        gate: Gate,
        /// The target qubit.
        target: usize,
    },
}

/// The 4x4 matrix of a Chiral Phase Shift, as 16 row-major entries.
///
/// The gate is a `Rz(-theta)` on the target, gated on the control being `|0>`:
///
/// ```text
///   CPS(θ) |0,0> = e^{+iθ} |0,0>      CPS(θ) |0,1> = e^{-iθ} |0,1>
///   CPS(θ) |1,0> =        |1,0>      CPS(θ) |1,1> =        |1,1>
/// ```
///
/// Reading the table by the state vector's index rather than by the ket: this
/// crate numbers qubits from the **low** bit, so index `k = control + 2*target`
/// and the four phases are `e^{+iθ}` on `k = 0`, `1` on `k = 1`, `e^{-iθ}` on
/// `k = 2`, and `1` on `k = 3`. A first draft of this doc listed the phases as
/// `(e^{+iθ}, e^{-iθ}, 1, 1)`, which reads correctly as a ket table and is the
/// *transposed* gate when read as an index — rotation on the control rather than
/// on the target. The numerical comparison against the decomposition caught it,
/// because a transposition is a different unitary and not a relabelling.
///
/// **Why this definition and not the obvious one.** "A phase depending on the
/// relative phase difference between control and target" reads most directly as
/// `e^{iθ(a-b)}` on basis states `|a,b>`, which is `diag(1, e^{-iθ}, e^{iθ}, 1)`.
/// That gate is separable — expanding in the diagonal two-qubit basis
/// `{I, Z_c, Z_t, Z_c Z_t}` it is exactly `-(θ/2) Z_c + (θ/2) Z_t`, so it is
/// `Rz` on the control times `Rz` on the target with no entangling power and no
/// conditional structure at all. Any two-qubit diagonal gate whose phases are
/// antisymmetric between `|01>` and `|10>` and equal on `|00>` and `|11>` is
/// separable for the same reason, so "conditional" *and* "chiral" forces the
/// `|00>` and `|11>` phases to differ — which is what this gate does: the
/// rotation lands on the `control == |0>` branch, so `|00>` and `|01>` move and
/// `|10>` and `|11>` do not.
///
/// A first draft of this function used `e^{±iθ/2}` on that same pair of states,
/// which is exactly the separable gate: its `Z_c Z_t` coefficient is zero, so it
/// is a relabelled `Rz` with no conditional structure and no entangling power.
/// The native decomposition then disagreed with the matrix by `sin(θ)` on every
/// entry, which is how it was caught — two different gates claiming to be one.
/// The test that compares them is the test that found it, so it stays.
///
/// **Why it is chiral.** Swapping control and target conjugates the gate to
/// `exp(iθ Z_c (I + Z_t))`, which is a different unitary for any `θ ≠ 0`. The
/// standard controlled gates are all symmetric under that exchange — `CZ` is
/// `diag(1,1,1,-1)` and maps to itself — so this breaks the symmetry they have.
///
/// The global phase is not pinned, and the form here is the one that makes the
/// native decomposition below as short as it can be.
pub fn chiral_phase_matrix(theta: f64) -> [Complex64; 16] {
    let plus = Complex64::new(theta.cos(), theta.sin());
    let minus = Complex64::new(theta.cos(), -theta.sin());
    let one = Complex64::ONE;
    let zero = Complex64::ZERO;
    [
        plus, zero, zero, zero, // k = 0: control 0, target 0 -> e^{+iθ}
        zero, one, zero, zero, // k = 1: control 1, target 0 -> 1
        zero, zero, minus, zero, // k = 2: control 0, target 1 -> e^{-iθ}
        zero, zero, zero, one, // k = 3: control 1, target 1 -> 1
    ]
}

/// The native decomposition of a Chiral Phase Shift: two `Rz` and two `CNOT`.
///
/// The gate factors as `exp(iθ Z_t / 2) · exp(iθ Z_c Z_t / 2)`, the two factors
/// commute, and the second is exactly what a `CNOT`-sandwiched `Rz` produces.
/// Written as a list of [`CircuitOp`] in application order:
///
/// ```text
///   CNOT(c → t);  Rz(-θ) on t;  CNOT(c → t);  Rz(-θ) on t
///
/// The sign is `-θ`, because this crate's `Rz(α)` is `exp(-iαZ/2)` — the usual
/// convention, with `Rz(0)` the identity — so `Rz(-θ)` is the `exp(+iθZ/2)` the
/// gate is built from. A mid-edit note in this crate claimed the opposite and
/// flipped the sign to `+θ`, which inverts the gate; the numerical comparison
/// against `chiral_phase_matrix` is what caught it, and it is why that test
/// exists.
/// ```
///
/// Four native gates is the minimum for an entangling diagonal two-qubit
/// unitary, since the `Z_c Z_t` coefficient cannot be absorbed into local
/// rotations.
pub fn chiral_phase_decomposition(theta: f64, control: usize, target: usize) -> Vec<CircuitOp> {
    vec![
        CircuitOp::Cnot { control, target },
        CircuitOp::SingleQubit {
            gate: Gate::Rz(-theta),
            target,
        },
        CircuitOp::Cnot { control, target },
        CircuitOp::SingleQubit {
            gate: Gate::Rz(-theta),
            target,
        },
    ]
}

fn validate_distinct_qubits(qubits: &[usize], gate_name: &str) -> Result<(), QuantumError> {
    let distinct: std::collections::HashSet<_> = qubits.iter().copied().collect();
    if distinct.len() != qubits.len() {
        return Err(QuantumError::UnsupportedOperation(format!(
            "{gate_name} requires distinct qubits"
        )));
    }
    Ok(())
}

/// Returns an exact 15-operation decomposition of Toffoli using H, T, Tdg,
/// and CNOT gates, in circuit execution order.
pub fn toffoli_decomposition(
    control_a: usize,
    control_b: usize,
    target: usize,
) -> Result<Vec<CircuitOp>, QuantumError> {
    validate_distinct_qubits(&[control_a, control_b, target], "Toffoli")?;
    use CircuitOp::{Cnot, SingleQubit};
    Ok(vec![
        SingleQubit {
            gate: Gate::H,
            target,
        },
        Cnot {
            control: control_b,
            target,
        },
        SingleQubit {
            gate: Gate::Tdg,
            target,
        },
        Cnot {
            control: control_a,
            target,
        },
        SingleQubit {
            gate: Gate::T,
            target,
        },
        Cnot {
            control: control_b,
            target,
        },
        SingleQubit {
            gate: Gate::Tdg,
            target,
        },
        Cnot {
            control: control_a,
            target,
        },
        SingleQubit {
            gate: Gate::T,
            target: control_b,
        },
        SingleQubit {
            gate: Gate::T,
            target,
        },
        SingleQubit {
            gate: Gate::H,
            target,
        },
        Cnot {
            control: control_a,
            target: control_b,
        },
        SingleQubit {
            gate: Gate::T,
            target: control_a,
        },
        SingleQubit {
            gate: Gate::Tdg,
            target: control_b,
        },
        Cnot {
            control: control_a,
            target: control_b,
        },
    ])
}

/// Returns an exact CCZ decomposition: H, the 15-operation Toffoli
/// decomposition, then H on the target, in circuit execution order.
pub fn ccz_decomposition(
    control_a: usize,
    control_b: usize,
    target: usize,
) -> Result<Vec<CircuitOp>, QuantumError> {
    let mut operations = Vec::with_capacity(17);
    operations.push(CircuitOp::SingleQubit {
        gate: Gate::H,
        target,
    });
    operations.extend(toffoli_decomposition(control_a, control_b, target)?);
    operations.push(CircuitOp::SingleQubit {
        gate: Gate::H,
        target,
    });
    Ok(operations)
}

/// Returns an exact Fredkin decomposition using three CNOTs and the Toffoli
/// decomposition, in circuit execution order.
pub fn fredkin_decomposition(
    control: usize,
    first: usize,
    second: usize,
) -> Result<Vec<CircuitOp>, QuantumError> {
    validate_distinct_qubits(&[control, first, second], "Fredkin")?;
    let mut operations = Vec::with_capacity(17);
    operations.push(CircuitOp::Cnot {
        control: first,
        target: second,
    });
    operations.extend(toffoli_decomposition(control, second, first)?);
    operations.push(CircuitOp::Cnot {
        control: first,
        target: second,
    });
    Ok(operations)
}

/// Applies one native gate of a [`chiral_phase_decomposition`] to a state vector.
///
/// The decomposition emits only `CNOT` and `Rz`, so the match is total over what
/// it can produce and returns an error for anything else rather than silently
/// dropping it — an unrecognised op in a decomposition would otherwise look like
/// a working simulation of a gate that was never applied.
fn apply_native_to_state(op: &CircuitOp, state: &mut StateVector) -> Result<(), QuantumError> {
    match *op {
        CircuitOp::Cnot { control, target } => state.apply_cnot(control, target)?,
        CircuitOp::SingleQubit { gate, target } => state.apply(gate, target)?,
        _ => {
            return Err(QuantumError::UnsupportedOperation(
                "chiral phase decomposition emitted a non-native gate".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Applies one native gate of a [`chiral_phase_decomposition`] to a density
/// matrix. The counterpart of [`apply_native_to_state`].
fn apply_native_to_density(op: &CircuitOp, state: &mut DensityMatrix) -> Result<(), QuantumError> {
    match *op {
        CircuitOp::Cnot { control, target } => state.apply_cnot(control, target)?,
        CircuitOp::SingleQubit { gate, target } => state.apply(gate, target)?,
        CircuitOp::Cz { first, second } => state.apply_cz(first, second)?,
        _ => {
            return Err(QuantumError::UnsupportedOperation(
                "chiral phase decomposition emitted a non-native gate".to_owned(),
            ));
        }
    }
    Ok(())
}

/// Measurement counts indexed by classical-register bit values, least-significant
/// classical bit first. Unwritten classical bits are zero.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// Result of running a circuit with shots.
pub struct ShotResult {
    /// Number of shots executed.
    pub shots: usize,
    /// Measured classical bit strings mapped to occurrence counts, least-significant
    /// bit first.
    pub counts: BTreeMap<Vec<u8>, usize>,
}

impl ShotResult {
    /// Wilson score confidence interval for the probability of a specific outcome.
    pub fn wilson_ci_for(&self, outcome: &[u8], confidence: f64) -> (f64, f64) {
        let successes = self.counts.get(outcome).copied().unwrap_or(0);
        wilson_ci(successes, self.shots, confidence)
    }

    /// Estimated probability of a specific outcome with 95% Wilson CI.
    pub fn probability_with_ci(&self, outcome: &[u8]) -> (f64, (f64, f64)) {
        let successes = self.counts.get(outcome).copied().unwrap_or(0);
        let p = successes as f64 / self.shots as f64;
        (p, wilson_ci(successes, self.shots, 0.95))
    }

    /// Mitigate readout error on the measured counts.
    ///
    /// Builds the computational-basis distribution from the counts, applies the
    /// inverse of each qubit's confusion matrix (see
    /// [`crate::readout::mitigate_distribution`]), and returns the mitigated
    /// distribution. `matrices[q]` is the readout error on qubit `q`.
    ///
    /// # Errors
    ///
    /// Returns [`crate::readout::ReadoutError::Singular`] when a confusion
    /// matrix cannot be inverted.
    pub fn mitigate_readout(
        &self,
        matrices: &[crate::readout::ConfusionMatrix],
    ) -> Result<Vec<f64>, crate::readout::ReadoutError> {
        let qubits = matrices.len();
        let mut distribution =
            crate::readout::distribution_from_counts(&self.counts, qubits, self.shots);
        crate::readout::mitigate_distribution(&mut distribution, matrices)?;
        Ok(distribution)
    }
}

/// Wilson score confidence interval for a binomial proportion.
/// Returns (lower, upper) bounds at the given confidence level (e.g. 0.95).
pub fn wilson_ci(successes: usize, shots: usize, confidence: f64) -> (f64, f64) {
    if shots == 0 {
        return (0.0, 1.0);
    }
    let n = shots as f64;
    let p = successes as f64 / n;
    let z = if confidence >= 0.99 {
        2.576
    } else if confidence >= 0.95 {
        1.96
    } else if confidence >= 0.90 {
        1.645
    } else {
        1.96
    };
    let z2 = z * z;
    let denom = 1.0 + z2 / n;
    let center = (p + z2 / (2.0 * n)) / denom;
    let half = (z / denom) * (p * (1.0 - p) / n + z2 / (4.0 * n * n)).sqrt();
    ((center - half).max(0.0), (center + half).min(1.0))
}

/// A quantum circuit composed of gate operations.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Circuit {
    /// The operations in execution order.
    pub operations: Vec<CircuitOp>,
}
impl Circuit {
    /// Returns an empty circuit.
    pub fn new() -> Self {
        Self::default()
    }
    /// Appends a one-qubit gate on `target`.
    pub fn push(&mut self, gate: Gate, target: usize) {
        self.operations
            .push(CircuitOp::SingleQubit { gate, target });
    }
    /// Appends a CNOT gate.
    pub fn cnot(&mut self, control: usize, target: usize) {
        self.operations.push(CircuitOp::Cnot { control, target });
    }
    /// Appends a controlled-Z gate.
    pub fn cz(&mut self, first: usize, second: usize) {
        self.operations.push(CircuitOp::Cz { first, second });
    }
    /// Appends a SWAP gate.
    pub fn swap(&mut self, first: usize, second: usize) {
        self.operations.push(CircuitOp::Swap { first, second });
    }
    /// Appends a Toffoli (CCX) gate using its exact H/T/CNOT decomposition.
    pub fn toffoli(
        &mut self,
        control_a: usize,
        control_b: usize,
        target: usize,
    ) -> Result<(), QuantumError> {
        self.operations
            .extend(toffoli_decomposition(control_a, control_b, target)?);
        Ok(())
    }
    /// Appends a controlled-controlled-Z gate using an exact H/T/CNOT
    /// decomposition.
    pub fn ccz(
        &mut self,
        control_a: usize,
        control_b: usize,
        target: usize,
    ) -> Result<(), QuantumError> {
        self.operations
            .extend(ccz_decomposition(control_a, control_b, target)?);
        Ok(())
    }
    /// Appends a Fredkin (controlled-SWAP) gate using an exact H/T/CNOT
    /// decomposition.
    pub fn fredkin(
        &mut self,
        control: usize,
        first: usize,
        second: usize,
    ) -> Result<(), QuantumError> {
        self.operations
            .extend(fredkin_decomposition(control, first, second)?);
        Ok(())
    }
    /// Appends a Chiral Phase Shift of angle `theta`.
    ///
    /// The rotation lands on `target` and is gated on `control` being `|0>`, so
    /// exchanging the two qubits gives a different gate — that asymmetry is the
    /// whole point. See [`chiral_phase_matrix`] for the definition and
    /// [`chiral_phase_decomposition`] for its native form.
    pub fn chiral_phase(&mut self, theta: f64, control: usize, target: usize) {
        self.operations.push(CircuitOp::ChiralPhase {
            theta,
            control,
            target,
        });
    }
    /// Appends a state-preparation isometry mapping `|0...0>` on `qubits` to
    /// `psi` (up to a global phase).
    ///
    /// `psi` must be normalized and its length a power of two equal to
    /// `2^qubits.len()`. Carried as one node; see [`crate::isometry`] for the
    /// decomposition into `Ry`/`Rz`/`CNOT`.
    pub fn prepare_state(&mut self, psi: &[Complex64], qubits: &[usize]) {
        let iso = crate::isometry::Isometry::from_state(psi)
            .expect("prepare_state: psi must be a normalized power-of-two vector");
        self.operations.push(CircuitOp::Isometry {
            iso,
            qubits: qubits.to_vec(),
        });
    }
    /// Appends a validated isometry acting on `qubits`.
    pub fn isometry(&mut self, iso: crate::isometry::Isometry, qubits: &[usize]) {
        self.operations.push(CircuitOp::Isometry {
            iso,
            qubits: qubits.to_vec(),
        });
    }
    /// Appends the coherent quantum-controlled form of a one-qubit gate.
    ///
    /// The gate is applied to `target` exactly when `control` is in `|1>`:
    /// `|0><0| ⊗ I + |1><1| ⊗ gate`. This is a quantum control, distinct from
    /// [`Circuit::if_classical_bit`], which uses a prior measurement result.
    /// The operation is kept as one two-qubit isometry node and can be lowered
    /// with [`crate::isometry::isometry_decomposition`].
    ///
    /// Returns an error if `control` and `target` are the same qubit.
    pub fn controlled(
        &mut self,
        gate: Gate,
        control: usize,
        target: usize,
    ) -> Result<(), QuantumError> {
        self.controlled_on(&[control], gate, target)
    }
    /// Appends a one-qubit gate controlled by every qubit in `controls` being
    /// `|1>`. The target is left unchanged for every other control pattern.
    ///
    /// A one-control X or Z becomes a native CNOT or CZ; two-control X and Z
    /// use Toffoli and CCZ decompositions. Other cases are kept as one isometry
    /// node and can be lowered by the existing exact synthesis.
    /// The isometry representation grows exponentially with the number of
    /// controls, so allocation and dimension overflow are reported as errors.
    /// Control order determines local isometry bit order and does not change
    /// the operation's meaning.
    pub fn controlled_on(
        &mut self,
        controls: &[usize],
        gate: Gate,
        target: usize,
    ) -> Result<(), QuantumError> {
        if controls.is_empty() {
            self.push(gate, target);
            return Ok(());
        }
        let mut qubits = std::collections::HashSet::with_capacity(controls.len() + 1);
        for &control in controls {
            if control == target || !qubits.insert(control) {
                return Err(QuantumError::UnsupportedOperation(
                    "multi-controlled gate needs distinct control and target qubits".to_owned(),
                ));
            }
        }
        if gate == Gate::I {
            return Ok(());
        }
        if controls.len() == 1 {
            match gate {
                Gate::X => {
                    self.cnot(controls[0], target);
                    return Ok(());
                }
                Gate::Z => {
                    self.cz(controls[0], target);
                    return Ok(());
                }
                _ => {}
            }
        }
        if controls.len() == 2 {
            match gate {
                Gate::X => return self.toffoli(controls[0], controls[1], target),
                Gate::Z => return self.ccz(controls[0], controls[1], target),
                _ => {}
            }
        }

        let control_count = controls.len();
        let width = control_count
            .checked_add(1)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        let dimension = 1usize
            .checked_shl(u32::try_from(width).map_err(|_| QuantumError::SimulationSizeOverflow)?)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        let entry_count = dimension
            .checked_mul(dimension)
            .ok_or(QuantumError::SimulationSizeOverflow)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(entry_count)
            .map_err(|_| QuantumError::MemoryAllocationFailed)?;
        entries.resize(entry_count, Complex64::ZERO);

        let control_dimension = dimension / 2;
        let active_control = control_dimension - 1;
        let (m00, m01, m10, m11) = gate.matrix();
        for control_pattern in 0..control_dimension {
            for target_out in 0..2 {
                for target_in in 0..2 {
                    let value = if control_pattern != active_control {
                        if target_out == target_in {
                            Complex64::ONE
                        } else {
                            Complex64::ZERO
                        }
                    } else {
                        match (target_out, target_in) {
                            (0, 0) => m00,
                            (0, 1) => m01,
                            (1, 0) => m10,
                            (1, 1) => m11,
                            _ => unreachable!(),
                        }
                    };
                    let row = control_pattern + (target_out << control_count);
                    let col = control_pattern + (target_in << control_count);
                    entries[row * dimension + col] = value;
                }
            }
        }
        let iso = crate::isometry::Isometry::new(entries, dimension, dimension)
            .map_err(|error| QuantumError::UnsupportedOperation(error.to_string()))?;
        let ordered_qubits: Vec<usize> = controls.iter().copied().chain([target]).collect();
        self.isometry(iso, &ordered_qubits);
        Ok(())
    }
    /// Appends a noise channel on `target`.
    pub fn channel(&mut self, target: usize, channel: NoiseChannel) {
        self.operations.push(CircuitOp::Channel { channel, target });
    }
    /// Measure `target` and write its sampled result into a classical bit.
    pub fn measure(&mut self, target: usize, classical_bit: usize) {
        self.operations.push(CircuitOp::Measure {
            target,
            classical_bit,
        });
    }
    /// True when the circuit contains at least one measurement.
    ///
    /// This matters because [`Circuit::run_shots`] reports whatever classical
    /// bits the circuit actually writes: a circuit with no `Measure` operations
    /// yields a single empty bitstring carrying every shot, which is almost
    /// never what the caller meant. Callers that sample outcomes should check
    /// this and add `measure(i, i)` when it is false.
    pub fn has_measurements(&self) -> bool {
        self.operations
            .iter()
            .any(|op| matches!(op, CircuitOp::Measure { .. }))
    }
    /// Apply a one-qubit gate only when a classical bit has the requested value.
    pub fn if_classical_bit(&mut self, classical_bit: usize, value: u8, gate: Gate, target: usize) {
        self.operations.push(CircuitOp::ConditionalSingleQubit {
            classical_bit,
            value: value & 1,
            gate,
            target,
        });
    }
    /// Returns the operations in execution order.
    pub fn operations(&self) -> &[CircuitOp] {
        &self.operations
    }
    /// Returns mutable access to the operations.
    pub fn operations_mut(&mut self) -> &mut Vec<CircuitOp> {
        &mut self.operations
    }

    /// Render the circuit as an ASCII diagram.
    pub fn draw(&self) -> String {
        if self.operations.is_empty() {
            return String::from("(empty circuit)");
        }
        // Determine number of qubits
        let mut n = 0;
        for op in &self.operations {
            let max_q = match op {
                CircuitOp::SingleQubit { target, .. } => *target,
                CircuitOp::Cnot { control, target } => (*control).max(*target),
                CircuitOp::Cz { first, second } => (*first).max(*second),
                CircuitOp::Swap { first, second } => (*first).max(*second),
                CircuitOp::ChiralPhase {
                    control, target, ..
                } => (*control).max(*target),
                CircuitOp::Isometry { qubits, .. } => qubits.iter().copied().max().unwrap_or(0),
                CircuitOp::Channel { target, .. } => *target,
                CircuitOp::Measure { target, .. } => *target,
                CircuitOp::ConditionalSingleQubit { target, .. } => *target,
            };
            n = n.max(max_q + 1);
        }
        if n == 0 {
            n = 1;
        }

        // Build timeline
        let mut lines: Vec<String> = (0..n).map(|i| format!("q{i}: ")).collect();
        for op in &self.operations {
            match op {
                CircuitOp::SingleQubit { gate, target } => {
                    let label = format!("{gate:?}");
                    let short = if label.len() > 4 { &label[..4] } else { &label };
                    for (i, line) in lines.iter_mut().enumerate() {
                        if i == *target {
                            line.push_str(&format!("[{short}]--"));
                        } else {
                            line.push_str("-------");
                        }
                    }
                }
                CircuitOp::Cnot { control, target } => {
                    for (i, line) in lines.iter_mut().enumerate() {
                        if i == *control {
                            line.push_str("--@----");
                        } else if i == *target {
                            line.push_str("--X----");
                        } else {
                            line.push_str("-------");
                        }
                    }
                }
                CircuitOp::Cz { first, second } => {
                    for (i, line) in lines.iter_mut().enumerate() {
                        if i == *first || i == *second {
                            line.push_str("--Z----");
                        } else {
                            line.push_str("-------");
                        }
                    }
                }
                CircuitOp::Swap { first, second } => {
                    for (i, line) in lines.iter_mut().enumerate() {
                        if i == *first || i == *second {
                            line.push_str("--x----");
                        } else {
                            line.push_str("-------");
                        }
                    }
                }
                _ => {
                    for line in lines.iter_mut() {
                        line.push_str("-------");
                    }
                }
            }
        }
        lines.join("\n")
    }

    /// Render the circuit as an SVG diagram.
    pub fn to_svg(&self) -> String {
        if self.operations.is_empty() {
            return String::from(
                "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100\" height=\"50\"><text x=\"10\" y=\"25\">empty circuit</text></svg>",
            );
        }
        let mut n = 0;
        for op in &self.operations {
            let max_q = match op {
                CircuitOp::SingleQubit { target, .. } => *target,
                CircuitOp::Cnot { control, target } => (*control).max(*target),
                CircuitOp::Cz { first, second } => (*first).max(*second),
                CircuitOp::Swap { first, second } => (*first).max(*second),
                CircuitOp::ChiralPhase {
                    control, target, ..
                } => (*control).max(*target),
                CircuitOp::Isometry { qubits, .. } => qubits.iter().copied().max().unwrap_or(0),
                CircuitOp::Channel { target, .. } => *target,
                CircuitOp::Measure { target, .. } => *target,
                CircuitOp::ConditionalSingleQubit { target, .. } => *target,
            };
            n = n.max(max_q + 1);
        }
        if n == 0 {
            n = 1;
        }

        let gate_width = 40.0;
        let qubit_spacing = 40.0;
        let margin = 30.0;
        let width = margin * 2.0 + self.operations.len() as f64 * gate_width + 20.0;
        let height = margin * 2.0 + (n as f64 - 1.0) * qubit_spacing + 20.0;

        let mut svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{width}\" height=\"{height}\" viewBox=\"0 0 {width} {height}\">\n"
        );

        // Draw qubit lines
        for i in 0..n {
            let y = margin + i as f64 * qubit_spacing;
            svg.push_str(&format!(
                "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"black\" stroke-width=\"1\"/>\n",
                margin, y, width - margin, y
            ));
            svg.push_str(&format!(
                "  <text x=\"5\" y=\"{y}\" font-size=\"12\" dominant-baseline=\"middle\">q{i}</text>\n"
            ));
        }

        // Draw gates
        for (col, op) in self.operations.iter().enumerate() {
            let x = margin + col as f64 * gate_width + gate_width / 2.0;
            match op {
                CircuitOp::SingleQubit { gate, target } => {
                    let y = margin + *target as f64 * qubit_spacing;
                    let label = format!("{gate:?}");
                    let short = if label.len() > 3 { &label[..3] } else { &label };
                    svg.push_str(&format!(
                        "  <rect x=\"{}\" y=\"{}\" width=\"24\" height=\"24\" fill=\"lightblue\" stroke=\"black\" rx=\"3\"/>\n",
                        x - 12.0, y - 12.0
                    ));
                    svg.push_str(&format!(
                        "  <text x=\"{x}\" y=\"{y}\" font-size=\"10\" text-anchor=\"middle\" dominant-baseline=\"middle\">{short}</text>\n"
                    ));
                }
                CircuitOp::Cnot { control, target } => {
                    let yc = margin + *control as f64 * qubit_spacing;
                    let yt = margin + *target as f64 * qubit_spacing;
                    // Control dot
                    svg.push_str(&format!(
                        "  <circle cx=\"{x}\" cy=\"{yc}\" r=\"4\" fill=\"black\"/>\n"
                    ));
                    // Target X
                    svg.push_str(&format!(
                        "  <circle cx=\"{x}\" cy=\"{yt}\" r=\"10\" fill=\"none\" stroke=\"black\"/>\n"
                    ));
                    svg.push_str(&format!(
                        "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"black\"/>\n",
                        x - 7.0,
                        yt,
                        x + 7.0,
                        yt
                    ));
                    svg.push_str(&format!(
                        "  <line x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\" stroke=\"black\"/>\n",
                        x,
                        yt - 7.0,
                        x,
                        yt + 7.0
                    ));
                    // Vertical line
                    let (y_top, y_bot) = if yc < yt { (yc, yt) } else { (yt, yc) };
                    svg.push_str(&format!(
                        "  <line x1=\"{x}\" y1=\"{y_top}\" x2=\"{x}\" y2=\"{y_bot}\" stroke=\"black\"/>\n"
                    ));
                }
                _ => {}
            }
        }

        svg.push_str("</svg>\n");
        svg
    }
    /// Returns one plus the highest referenced qubit index, or 0 for an empty circuit.
    pub fn num_qubits(&self) -> usize {
        let mut max_qubit = 0;
        for op in &self.operations {
            match op {
                CircuitOp::SingleQubit { target, .. } => max_qubit = max_qubit.max(*target),
                CircuitOp::Cnot { control, target } => {
                    max_qubit = max_qubit.max(*control).max(*target);
                }
                CircuitOp::Cz { first, second } => {
                    max_qubit = max_qubit.max(*first).max(*second);
                }
                CircuitOp::ChiralPhase {
                    control, target, ..
                } => {
                    max_qubit = max_qubit.max(*control).max(*target);
                }
                CircuitOp::Swap { first, second } => {
                    max_qubit = max_qubit.max(*first).max(*second);
                }
                CircuitOp::Isometry { qubits, .. } => {
                    for &q in qubits {
                        max_qubit = max_qubit.max(q);
                    }
                }
                CircuitOp::Channel { target, .. } => max_qubit = max_qubit.max(*target),
                CircuitOp::Measure { target, .. } => max_qubit = max_qubit.max(*target),
                CircuitOp::ConditionalSingleQubit { target, .. } => {
                    max_qubit = max_qubit.max(*target);
                }
            }
        }
        max_qubit + 1
    }
    /// Runs the circuit on a state vector and returns the final state.
    pub fn run(&self, mut state: StateVector) -> Result<StateVector, QuantumError> {
        for op in &self.operations {
            match *op {
                CircuitOp::SingleQubit { gate, target } => state.apply(gate, target)?,
                CircuitOp::Cnot { control, target } => state.apply_cnot(control, target)?,
                CircuitOp::Cz { first, second } => state.apply_cz(first, second)?,
                CircuitOp::Swap { first, second } => state.apply_swap(first, second)?,
                CircuitOp::Channel { .. } => {
                    return Err(QuantumError::OperationRequiresDensityMatrix);
                }
                CircuitOp::Measure { .. } | CircuitOp::ConditionalSingleQubit { .. } => {
                    return Err(QuantumError::OperationRequiresShotExecution);
                }
                // The isometry is simulated by its exact matrix action, not a
                // decomposition: the lowering lives in
                // `isometry::isometry_decomposition`, but the interpreter applies
                // V directly, so a state-prep result does not depend on the
                // multiplexor being correct.
                CircuitOp::Isometry {
                    ref iso,
                    ref qubits,
                } => crate::isometry::apply_isometry_to_state(&mut state, iso, qubits)?,
                // The gate is simulated through its own native decomposition, so
                // the simulated result is the hardware form by construction
                // rather than a second opinion on the same maths.
                CircuitOp::ChiralPhase {
                    theta,
                    control,
                    target,
                } => {
                    for native in chiral_phase_decomposition(theta, control, target) {
                        apply_native_to_state(&native, &mut state)?;
                    }
                }
            }
        }
        Ok(state)
    }
    /// Runs the circuit on a density matrix and returns the final state.
    pub fn run_density(&self, mut state: DensityMatrix) -> Result<DensityMatrix, QuantumError> {
        for op in &self.operations {
            match *op {
                CircuitOp::SingleQubit { gate, target } => state.apply(gate, target)?,
                CircuitOp::Cnot { control, target } => state.apply_cnot(control, target)?,
                CircuitOp::Cz { first, second } => state.apply_cz(first, second)?,
                CircuitOp::Swap { first, second } => state.apply_swap(first, second)?,
                CircuitOp::Channel { channel, target } => state.apply_channel(channel, target)?,
                CircuitOp::Measure { .. } | CircuitOp::ConditionalSingleQubit { .. } => {
                    return Err(QuantumError::OperationRequiresShotExecution);
                }
                CircuitOp::ChiralPhase {
                    theta,
                    control,
                    target,
                } => {
                    for native in chiral_phase_decomposition(theta, control, target) {
                        apply_native_to_density(&native, &mut state)?;
                    }
                }
                CircuitOp::Isometry {
                    ref iso,
                    ref qubits,
                } => crate::isometry::apply_isometry_to_density(&mut state, iso, qubits)?,
            }
        }
        Ok(state)
    }

    /// Execute seeded projective shots for unitary circuits. Use
    /// `run_shots_with_noise` when the circuit contains noise channels.
    pub fn run_shots(
        &self,
        initial_state: &StateVector,
        shots: usize,
        seed: u64,
    ) -> Result<ShotResult, QuantumError> {
        self.run_shots_impl(initial_state, shots, seed, false)
    }

    /// Execute seeded pure-state trajectories for circuits containing local
    /// noise channels, projective measurements, and classical feed-forward.
    pub fn run_shots_with_noise(
        &self,
        initial_state: &StateVector,
        shots: usize,
        seed: u64,
    ) -> Result<ShotResult, QuantumError> {
        self.run_shots_impl(initial_state, shots, seed, true)
    }

    fn run_shots_impl(
        &self,
        initial_state: &StateVector,
        shots: usize,
        seed: u64,
        allow_noise: bool,
    ) -> Result<ShotResult, QuantumError> {
        if shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        for operation in &self.operations {
            let classical_bit = match operation {
                CircuitOp::Measure { classical_bit, .. }
                | CircuitOp::ConditionalSingleQubit { classical_bit, .. } => Some(*classical_bit),
                _ => None,
            };
            if let Some(bit) = classical_bit.filter(|bit| *bit >= 4096) {
                return Err(QuantumError::ClassicalBitOutOfRange(bit));
            }
        }
        let classical_width = self
            .operations
            .iter()
            .filter_map(|operation| match operation {
                CircuitOp::Measure { classical_bit, .. }
                | CircuitOp::ConditionalSingleQubit { classical_bit, .. } => {
                    Some(classical_bit + 1)
                }
                _ => None,
            })
            .max()
            .unwrap_or(0);
        let mut rng = SmallRng::seeded(seed);
        let mut counts = BTreeMap::new();
        for _ in 0..shots {
            let mut state = initial_state.clone();
            if allow_noise {
                state.normalize()?;
            }
            let mut classical = vec![0; classical_width];
            for operation in &self.operations {
                match *operation {
                    CircuitOp::SingleQubit { gate, target } => state.apply(gate, target)?,
                    CircuitOp::Cnot { control, target } => state.apply_cnot(control, target)?,
                    CircuitOp::Cz { first, second } => state.apply_cz(first, second)?,
                    CircuitOp::Swap { first, second } => state.apply_swap(first, second)?,
                    // Shot execution runs the same decomposition the other paths
                    // use, so a chiral phase behaves identically whichever entry
                    // point called it.
                    CircuitOp::ChiralPhase {
                        theta,
                        control,
                        target,
                    } => {
                        for native in chiral_phase_decomposition(theta, control, target) {
                            apply_native_to_state(&native, &mut state)?;
                        }
                    }
                    CircuitOp::Channel { channel, target } => {
                        if allow_noise {
                            state.apply_channel_trajectory(channel, target, &mut rng)?;
                        } else {
                            return Err(QuantumError::OperationRequiresDensityMatrix);
                        }
                    }
                    CircuitOp::Measure {
                        target,
                        classical_bit,
                    } => {
                        classical[classical_bit] = state.measure(target, &mut rng)?;
                    }
                    CircuitOp::ConditionalSingleQubit {
                        classical_bit,
                        value,
                        gate,
                        target,
                    } => {
                        if classical[classical_bit] == value {
                            state.apply(gate, target)?;
                        }
                    }
                    CircuitOp::Isometry {
                        ref iso,
                        ref qubits,
                    } => crate::isometry::apply_isometry_to_state(&mut state, iso, qubits)?,
                }
            }
            *counts.entry(classical).or_insert(0) += 1;
        }
        Ok(ShotResult { shots, counts })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// Axis of a parameterized rotation.
pub enum RotationAxis {
    /// Rotation about the X axis.
    X,
    /// Rotation about the Y axis.
    Y,
    /// Rotation about the Z axis.
    Z,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
/// A Pauli observable measured on one qubit.
pub enum SingleQubitObservable {
    /// Pauli X.
    X,
    /// Pauli Y.
    Y,
    /// Pauli Z.
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq)]
/// One operation in a `ParameterizedCircuit`.
pub enum ParameterizedOp {
    /// A one-qubit gate with a fixed matrix.
    Fixed {
        /// The gate to apply.
        gate: Gate,
        /// The target qubit.
        target: usize,
    },
    /// A rotation whose angle is a trainable parameter.
    Rotation {
        /// The rotation axis.
        axis: RotationAxis,
        /// The target qubit.
        target: usize,
        /// Index of the angle in the parameter vector.
        parameter: usize,
    },
    /// A rotation whose angle is an encoded input.
    EncodingRotation {
        /// The rotation axis.
        axis: RotationAxis,
        /// The target qubit.
        target: usize,
        /// Index of the angle in the input vector.
        input: usize,
    },
    /// A CNOT gate.
    Cnot {
        /// The control qubit.
        control: usize,
        /// The target qubit.
        target: usize,
    },
    /// A controlled-Z gate.
    Cz {
        /// The first qubit.
        first: usize,
        /// The second qubit.
        second: usize,
    },
    /// A SWAP gate.
    Swap {
        /// The first qubit.
        first: usize,
        /// The second qubit.
        second: usize,
    },
    /// A noise channel applied to `target`.
    Channel {
        /// The noise channel to apply.
        channel: NoiseChannel,
        /// The target qubit.
        target: usize,
    },
}

/// Ideal state-vector circuit with runtime-bound rotation parameters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParameterizedCircuit {
    pub(crate) operations: Vec<ParameterizedOp>,
    pub(crate) parameter_count: usize,
    pub(crate) input_count: usize,
}

/// Optimizer settings shared by parameterized-circuit training routines.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct QmlTrainingConfig {
    /// Adam learning rate.
    pub learning_rate: f64,
    /// Number of training epochs.
    pub epochs: usize,
    /// Mini-batch size.
    pub batch_size: usize,
    /// Seed controlling shuffling and sampling.
    pub seed: u64,
}

/// Sampling budget and random seed for one finite-shot observable estimate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShotConfig {
    /// Number of shots per expectation estimate.
    pub shots: usize,
    /// Sampling seed.
    pub seed: u64,
}

/// Sampling and optimizer settings for finite-shot QML training.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShotTrainingConfig {
    /// Shots used for each expectation estimate.
    pub shots_per_expectation: usize,
    /// Optimizer settings for training.
    pub training: QmlTrainingConfig,
}

impl ParameterizedCircuit {
    /// Creates a circuit with `parameter_count` trainable parameters and no inputs.
    pub fn new(parameter_count: usize) -> Self {
        Self {
            operations: Vec::new(),
            parameter_count,
            input_count: 0,
        }
    }
    /// Creates a circuit with the given parameter and input counts.
    pub fn with_inputs(parameter_count: usize, input_count: usize) -> Self {
        Self {
            operations: Vec::new(),
            parameter_count,
            input_count,
        }
    }
    /// Appends a fixed one-qubit gate on `target`.
    pub fn push(&mut self, gate: Gate, target: usize) {
        self.operations
            .push(ParameterizedOp::Fixed { gate, target });
    }
    /// Appends a rotation whose angle is the parameter at `parameter`.
    pub fn rotation(&mut self, axis: RotationAxis, target: usize, parameter: usize) {
        self.operations.push(ParameterizedOp::Rotation {
            axis,
            target,
            parameter,
        });
    }
    /// Appends a rotation whose angle is the input at `input`.
    pub fn encode_rotation(&mut self, axis: RotationAxis, target: usize, input: usize) {
        self.operations.push(ParameterizedOp::EncodingRotation {
            axis,
            target,
            input,
        });
    }
    /// Appends a CNOT gate.
    pub fn cnot(&mut self, control: usize, target: usize) {
        self.operations
            .push(ParameterizedOp::Cnot { control, target });
    }
    /// Appends a controlled-Z gate.
    pub fn cz(&mut self, first: usize, second: usize) {
        self.operations.push(ParameterizedOp::Cz { first, second });
    }
    /// Appends a SWAP gate.
    pub fn swap(&mut self, first: usize, second: usize) {
        self.operations
            .push(ParameterizedOp::Swap { first, second });
    }
    /// Appends a noise channel on `target`.
    pub fn channel(&mut self, target: usize, channel: NoiseChannel) {
        self.operations
            .push(ParameterizedOp::Channel { channel, target });
    }
    /// Returns the number of trainable parameters.
    pub fn parameter_count(&self) -> usize {
        self.parameter_count
    }
    /// Returns the number of encoded inputs.
    pub fn input_count(&self) -> usize {
        self.input_count
    }
    /// Returns the operations.
    pub fn operations(&self) -> &[ParameterizedOp] {
        &self.operations
    }

    /// Runs on the all-zero state with `parameters` and returns the final state vector.
    pub fn run(&self, parameters: &[f64], qubits: usize) -> Result<StateVector, QuantumError> {
        self.run_with_inputs(&[], parameters, qubits)
    }

    /// Runs with encoded `inputs` and `parameters` and returns the final state vector.
    pub fn run_with_inputs(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
    ) -> Result<StateVector, QuantumError> {
        self.validate_inputs(inputs)?;
        self.run_with_shift(inputs, parameters, qubits, None)
    }

    /// Execute with exact density-matrix noise semantics. The resulting state
    /// can represent mixed states created by any inserted channel operation.
    pub fn run_density_with_inputs(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
    ) -> Result<DensityMatrix, QuantumError> {
        self.run_density_with_shift(inputs, parameters, qubits, None)
    }

    /// Returns the expectation of Z on `observable_qubit`.
    pub fn expectation_z(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable_qubit: usize,
    ) -> Result<f64, QuantumError> {
        self.expectation(
            parameters,
            qubits,
            SingleQubitObservable::Z,
            observable_qubit,
        )
    }

    /// Returns the expectation of `observable` on `observable_qubit`.
    pub fn expectation(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<f64, QuantumError> {
        self.run(parameters, qubits)?
            .expectation(observable, observable_qubit)
    }

    /// Returns the expectation with encoded inputs.
    pub fn expectation_with_inputs(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<f64, QuantumError> {
        self.run_with_inputs(inputs, parameters, qubits)?
            .expectation(observable, observable_qubit)
    }

    /// Returns the exact density-matrix expectation with encoded inputs.
    pub fn expectation_density_with_inputs(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<f64, QuantumError> {
        self.run_density_with_inputs(inputs, parameters, qubits)?
            .expectation(observable, observable_qubit)
    }

    /// Estimates the density-matrix expectation from `sampling` shots.
    pub fn expectation_density_with_inputs_shots(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<f64, QuantumError> {
        let exact = self.expectation_density_with_inputs(
            inputs,
            parameters,
            qubits,
            observable,
            observable_qubit,
        )?;
        sample_expectation(exact, sampling)
    }

    /// Density-matrix shot expectation with Wilson confidence interval.
    pub fn expectation_density_with_inputs_shots_with_ci(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<(f64, (f64, f64)), QuantumError> {
        let exact = self.expectation_density_with_inputs(
            inputs,
            parameters,
            qubits,
            observable,
            observable_qubit,
        )?;
        let est = sample_expectation(exact, sampling)?;
        // Wilson CI on the binomial sampling
        let p = ((1.0 + exact) * 0.5).clamp(0.0, 1.0);
        let successes = (p * sampling.shots as f64).round() as usize;
        let ci = wilson_ci(successes, sampling.shots, 0.95);
        let ci_exp = (2.0 * ci.0 - 1.0, 2.0 * ci.1 - 1.0);
        Ok((est, ci_exp))
    }

    /// Exact parameter-shift gradient evaluated through density-matrix noise
    /// channels. Every trainable rotation occurrence is shifted separately.
    pub fn parameter_shift_gradient_density_with_inputs(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        self.validate_inputs(inputs)?;
        self.validate_parameters(parameters)?;
        if observable_qubit >= qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: observable_qubit,
                qubits,
            });
        }
        let shift = std::f64::consts::FRAC_PI_2;
        let mut gradient = vec![0.0; self.parameter_count];
        for (operation, op) in self.operations.iter().enumerate() {
            if let ParameterizedOp::Rotation { parameter, .. } = op {
                let plus = self
                    .run_density_with_shift(inputs, parameters, qubits, Some((operation, shift)))?
                    .expectation(observable, observable_qubit)?;
                let minus = self
                    .run_density_with_shift(inputs, parameters, qubits, Some((operation, -shift)))?
                    .expectation(observable, observable_qubit)?;
                gradient[*parameter] += 0.5 * (plus - minus);
            }
        }
        Ok(gradient)
    }

    /// Finite-shot parameter-shift gradient through density-matrix noise channels.
    pub fn parameter_shift_gradient_density_with_inputs_shots(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        self.validate_inputs(inputs)?;
        self.validate_parameters(parameters)?;
        if observable_qubit >= qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: observable_qubit,
                qubits,
            });
        }
        let shift = std::f64::consts::FRAC_PI_2;
        let mut gradient = vec![0.0; self.parameter_count];
        for (operation, op) in self.operations.iter().enumerate() {
            if let ParameterizedOp::Rotation { parameter, .. } = op {
                let seed = sampling
                    .seed
                    .wrapping_add((operation as u64).wrapping_mul(2));
                let plus = self
                    .run_density_with_shift(inputs, parameters, qubits, Some((operation, shift)))?
                    .expectation(observable, observable_qubit)?;
                let minus = self
                    .run_density_with_shift(inputs, parameters, qubits, Some((operation, -shift)))?
                    .expectation(observable, observable_qubit)?;
                let plus = sample_expectation(
                    plus,
                    ShotConfig {
                        shots: sampling.shots,
                        seed,
                    },
                )?;
                let minus = sample_expectation(
                    minus,
                    ShotConfig {
                        shots: sampling.shots,
                        seed: seed.wrapping_add(1),
                    },
                )?;
                gradient[*parameter] += 0.5 * (plus - minus);
            }
        }
        Ok(gradient)
    }

    /// Estimate an expectation by projective shots. X and Y observables are
    /// rotated into the computational basis before measurement.
    pub fn expectation_shots(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<f64, QuantumError> {
        self.expectation_with_inputs_shots(
            &[],
            parameters,
            qubits,
            observable,
            observable_qubit,
            sampling,
        )
    }

    /// Finite-shot expectation with Wilson confidence interval.
    pub fn expectation_shots_with_ci(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<(f64, (f64, f64)), QuantumError> {
        self.expectation_with_inputs_shots_with_ci(
            &[],
            parameters,
            qubits,
            observable,
            observable_qubit,
            sampling,
        )
    }

    /// Estimates the state-vector expectation from `sampling` shots.
    pub fn expectation_with_inputs_shots(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<f64, QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        let state = self.run_with_inputs(inputs, parameters, qubits)?;
        estimate_observable_shots(
            state,
            observable,
            observable_qubit,
            sampling.shots,
            sampling.seed,
        )
        .map(|(est, _ci)| est)
    }

    /// Finite-shot expectation with Wilson confidence interval on the result.
    pub fn expectation_with_inputs_shots_with_ci(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<(f64, (f64, f64)), QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        let state = self.run_with_inputs(inputs, parameters, qubits)?;
        estimate_observable_shots(
            state,
            observable,
            observable_qubit,
            sampling.shots,
            sampling.seed,
        )
    }

    /// Finite-shot parameter-shift gradient. Each occurrence is shifted
    /// separately, preserving the shared-parameter semantics of the exact API.
    pub fn parameter_shift_gradient_shots(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        self.parameter_shift_gradient_with_inputs_shots(
            &[],
            parameters,
            qubits,
            observable,
            observable_qubit,
            sampling,
        )
    }

    /// Finite-shot parameter-shift gradient for an ideal state-vector circuit.
    pub fn parameter_shift_gradient_with_inputs_shots(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        self.validate_inputs(inputs)?;
        self.validate_parameters(parameters)?;
        if observable_qubit >= qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: observable_qubit,
                qubits,
            });
        }
        let shift = std::f64::consts::FRAC_PI_2;
        let mut gradient = vec![0.0; self.parameter_count];
        for (operation, op) in self.operations.iter().enumerate() {
            if let ParameterizedOp::Rotation { parameter, .. } = op {
                let plus_state =
                    self.run_with_shift(inputs, parameters, qubits, Some((operation, shift)))?;
                let minus_state =
                    self.run_with_shift(inputs, parameters, qubits, Some((operation, -shift)))?;
                let occurrence_seed = sampling
                    .seed
                    .wrapping_add((operation as u64).wrapping_mul(2));
                let plus = estimate_observable_shots(
                    plus_state,
                    observable,
                    observable_qubit,
                    sampling.shots,
                    occurrence_seed,
                )?
                .0;
                let minus = estimate_observable_shots(
                    minus_state,
                    observable,
                    observable_qubit,
                    sampling.shots,
                    occurrence_seed.wrapping_add(1),
                )?
                .0;
                gradient[*parameter] += 0.5 * (plus - minus);
            }
        }
        Ok(gradient)
    }

    /// Parameter-shift derivatives. Each gate occurrence is shifted
    /// independently, so parameters shared by multiple gates get the sum of
    /// their occurrence-wise derivatives.
    pub fn parameter_shift_gradient(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable_qubit: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        self.parameter_shift_gradient_for(
            parameters,
            qubits,
            SingleQubitObservable::Z,
            observable_qubit,
        )
    }

    /// Parameter-shift gradient with an explicit observable.
    pub fn parameter_shift_gradient_for(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        self.parameter_shift_gradient_with_inputs(
            &[],
            parameters,
            qubits,
            observable,
            observable_qubit,
        )
    }

    /// Exact parameter-shift gradient with encoded inputs.
    pub fn parameter_shift_gradient_with_inputs(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        self.validate_inputs(inputs)?;
        self.validate_parameters(parameters)?;
        if observable_qubit >= qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: observable_qubit,
                qubits,
            });
        }
        let shift = std::f64::consts::FRAC_PI_2;
        let mut gradient = vec![0.0; self.parameter_count];
        for (operation, op) in self.operations.iter().enumerate() {
            if let ParameterizedOp::Rotation { parameter, .. } = op {
                let plus = self
                    .run_with_shift(inputs, parameters, qubits, Some((operation, shift)))?
                    .expectation(observable, observable_qubit)?;
                let minus = self
                    .run_with_shift(inputs, parameters, qubits, Some((operation, -shift)))?
                    .expectation(observable, observable_qubit)?;
                gradient[*parameter] += 0.5 * (plus - minus);
            }
        }
        Ok(gradient)
    }

    /// Compute exact gradients of an ideal state-vector expectation with one
    /// forward state sweep and one reverse costate sweep. Each trainable gate
    /// occurrence contributes to its parameter, including shared parameters.
    /// Circuits containing channels must use a density-matrix gradient method.
    pub fn adjoint_gradient(
        &self,
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        self.adjoint_gradient_with_inputs(&[], parameters, qubits, observable, observable_qubit)
    }

    /// Exact gradient from one forward sweep and one reverse costate sweep, with
    /// encoded inputs.
    pub fn adjoint_gradient_with_inputs(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        self.validate_inputs(inputs)?;
        self.validate_parameters(parameters)?;
        if observable_qubit >= qubits {
            return Err(QuantumError::QubitOutOfRange {
                qubit: observable_qubit,
                qubits,
            });
        }

        let mut states = Vec::with_capacity(self.operations.len() + 1);
        states.push(StateVector::zero(qubits)?);
        for (index, operation) in self.operations.iter().enumerate() {
            let mut next = states[index].clone();
            match *operation {
                ParameterizedOp::Fixed { gate, target } => next.apply(gate, target)?,
                ParameterizedOp::Rotation {
                    axis,
                    target,
                    parameter,
                } => {
                    if parameter >= self.parameter_count {
                        return Err(QuantumError::InvalidParameterCount {
                            expected: self.parameter_count,
                            actual: parameter + 1,
                        });
                    }
                    next.apply(rotation_gate(axis, parameters[parameter]), target)?;
                }
                ParameterizedOp::EncodingRotation {
                    axis,
                    target,
                    input,
                } => {
                    if input >= self.input_count {
                        return Err(QuantumError::InvalidInputCount {
                            expected: self.input_count,
                            actual: input + 1,
                        });
                    }
                    next.apply(rotation_gate(axis, inputs[input]), target)?;
                }
                ParameterizedOp::Cnot { control, target } => next.apply_cnot(control, target)?,
                ParameterizedOp::Cz { first, second } => next.apply_cz(first, second)?,
                ParameterizedOp::Swap { first, second } => next.apply_swap(first, second)?,
                ParameterizedOp::Channel { .. } => {
                    return Err(QuantumError::OperationRequiresDensityMatrix);
                }
            }
            states.push(next);
        }

        let pauli = match observable {
            SingleQubitObservable::X => Gate::X,
            SingleQubitObservable::Y => Gate::Y,
            SingleQubitObservable::Z => Gate::Z,
        };
        let mut costate = states
            .last()
            .expect("the initial state is always present")
            .clone();
        costate.apply(pauli, observable_qubit)?;
        let mut gradient = vec![0.0; self.parameter_count];

        for (index, operation) in self.operations.iter().enumerate().rev() {
            let before = &states[index];
            let after = &states[index + 1];
            match *operation {
                ParameterizedOp::Rotation {
                    axis,
                    target,
                    parameter,
                } => {
                    let generator = match axis {
                        RotationAxis::X => Gate::X,
                        RotationAxis::Y => Gate::Y,
                        RotationAxis::Z => Gate::Z,
                    };
                    let mut derivative = after.clone();
                    derivative.apply(generator, target)?;
                    let minus_i_half = Complex64::new(0.0, -0.5);
                    let overlap_re = costate
                        .amplitudes
                        .iter()
                        .zip(&derivative.amplitudes)
                        .map(|(left, right)| (left.conj() * (*right * minus_i_half)).re)
                        .sum::<f64>();
                    if parameter >= self.parameter_count {
                        return Err(QuantumError::InvalidParameterCount {
                            expected: self.parameter_count,
                            actual: parameter + 1,
                        });
                    }
                    gradient[parameter] += 2.0 * overlap_re;
                }
                ParameterizedOp::Channel { .. } => {
                    return Err(QuantumError::OperationRequiresDensityMatrix);
                }
                _ => {}
            }

            match *operation {
                ParameterizedOp::Fixed { gate, target } => {
                    costate.apply(adjoint_gate(gate), target)?;
                }
                ParameterizedOp::Rotation {
                    axis,
                    target,
                    parameter,
                } => {
                    costate.apply(rotation_gate(axis, -parameters[parameter]), target)?;
                }
                ParameterizedOp::EncodingRotation {
                    axis,
                    target,
                    input,
                } => {
                    costate.apply(rotation_gate(axis, -inputs[input]), target)?;
                }
                ParameterizedOp::Cnot { control, target } => {
                    costate.apply_cnot(control, target)?;
                }
                ParameterizedOp::Cz { first, second } => {
                    costate.apply_cz(first, second)?;
                }
                ParameterizedOp::Swap { first, second } => {
                    costate.apply_swap(first, second)?;
                }
                ParameterizedOp::Channel { .. } => unreachable!("channels returned above"),
            }
            debug_assert_eq!(before.qubits(), costate.qubits());
        }
        Ok(gradient)
    }

    /// Mean squared error and parameter-shift gradient over `data`.
    pub fn mse_loss_and_gradient(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count || !y.is_finite() || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (inputs, target) in data {
            let prediction = self.expectation_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            let residual = prediction - *target;
            loss += residual * residual;
            let sample_gradient = self.parameter_shift_gradient_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += 2.0 * residual * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// MSE and exact parameter-shift gradient for circuits containing noise
    /// channels. Each sample is propagated as a density matrix.
    pub fn mse_loss_and_gradient_density(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count || !y.is_finite() || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (inputs, target) in data {
            let prediction = self.expectation_density_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            let residual = prediction - *target;
            loss += residual * residual;
            let sample_gradient = self.parameter_shift_gradient_density_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += 2.0 * residual * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// Finite-shot mean squared error and gradient through density-matrix noise.
    pub fn mse_loss_and_gradient_density_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count || !y.is_finite() || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (sample, (inputs, target)) in data.iter().enumerate() {
            let seed = sampling
                .seed
                .wrapping_add((sample as u64).wrapping_mul(0x9e37_79b9));
            let prediction = self.expectation_density_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed,
                },
            )?;
            let residual = prediction - *target;
            loss += residual * residual;
            let sample_gradient = self.parameter_shift_gradient_density_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed: seed.wrapping_add(1),
                },
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += 2.0 * residual * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// MSE and parameter-shift gradient estimated with projective shots.
    /// `shots_per_expectation` is used independently for the prediction and
    /// for each positive and negative parameter shift.
    pub fn mse_loss_and_gradient_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count || !y.is_finite() || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (sample, (inputs, target)) in data.iter().enumerate() {
            let sample_seed = sampling
                .seed
                .wrapping_add((sample as u64).wrapping_mul(0x9e37_79b9));
            let prediction = self.expectation_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed: sample_seed,
                },
            )?;
            let residual = prediction - *target;
            loss += residual * residual;
            let sample_gradient = self.parameter_shift_gradient_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed: sample_seed.wrapping_add(1),
                },
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += 2.0 * residual * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// Adam training using finite-shot MSE estimates and parameter-shift
    /// gradients. A deterministic seed controls both shuffling and sampling.
    pub fn train_adam_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: ShotTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if !config.training.learning_rate.is_finite()
            || config.training.learning_rate <= 0.0
            || config.training.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        // Validate data and shot budget even when there are no epochs.
        self.mse_loss_and_gradient_shots(
            data,
            parameters,
            qubits,
            observable,
            observable_qubit,
            ShotConfig {
                shots: config.shots_per_expectation,
                seed: config.training.seed,
            },
        )?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(config.training.seed);
        for epoch in 0..config.training.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for (batch_index, indices) in order.chunks(config.training.batch_size).enumerate() {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let sample_seed = config
                    .training
                    .seed
                    .wrapping_add((epoch as u64).wrapping_mul(0x517c_c1b7))
                    .wrapping_add(batch_index as u64);
                let (_, gradient) = self.mse_loss_and_gradient_shots(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                    ShotConfig {
                        shots: config.shots_per_expectation,
                        seed: sample_seed,
                    },
                )?;
                optimizer.update(&mut weights, &gradient, config.training.learning_rate)?;
            }
        }
        Ok(weights)
    }

    /// Treat a measured Z expectation as a logit (class-one logit is `-z`)
    /// and return the class-one probability through a numerically stable
    /// sigmoid.
    pub fn binary_class_probability(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<f64, QuantumError> {
        let logit = -self.expectation_with_inputs(
            inputs,
            parameters,
            qubits,
            observable,
            observable_qubit,
        )?;
        Ok(sigmoid(logit))
    }

    /// Returns whether the class-one probability is at least 0.5.
    pub fn binary_classify(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<bool, QuantumError> {
        Ok(self.binary_class_probability(
            inputs,
            parameters,
            qubits,
            observable,
            observable_qubit,
        )? >= 0.5)
    }

    /// Mean binary cross-entropy and its parameter-shift gradient. Labels must
    /// be exactly 0.0 or 1.0. The measured observable expectation is the logit.
    pub fn binary_cross_entropy_and_gradient(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count
                    || !matches!(*y, 0.0 | 1.0)
                    || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (inputs, label) in data {
            let logit = self.expectation_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            // For class-one logit -z, BCE is softplus(z) for label 1 and
            // softplus(-z) for label 0.
            loss += if *label == 1.0 {
                softplus(logit)
            } else {
                softplus(-logit)
            };
            let logit_gradient = sigmoid(logit) + *label - 1.0;
            let sample_gradient = self.parameter_shift_gradient_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += logit_gradient * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// Binary cross-entropy and exact parameter-shift gradient for noisy
    /// density-matrix circuits. Labels must be exactly 0.0 or 1.0.
    pub fn binary_cross_entropy_and_gradient_density(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count
                    || !matches!(*y, 0.0 | 1.0)
                    || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (inputs, label) in data {
            let logit = self.expectation_density_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            loss += if *label == 1.0 {
                softplus(logit)
            } else {
                softplus(-logit)
            };
            let logit_gradient = sigmoid(logit) + *label - 1.0;
            let sample_gradient = self.parameter_shift_gradient_density_with_inputs(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += logit_gradient * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// Finite-shot binary cross-entropy and gradient through density-matrix noise.
    pub fn binary_cross_entropy_and_gradient_density_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count
                    || !matches!(*y, 0.0 | 1.0)
                    || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (sample, (inputs, label)) in data.iter().enumerate() {
            let seed = sampling
                .seed
                .wrapping_add((sample as u64).wrapping_mul(0x9e37_79b9));
            let logit = self.expectation_density_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed,
                },
            )?;
            loss += if *label == 1.0 {
                softplus(logit)
            } else {
                softplus(-logit)
            };
            let logit_gradient = sigmoid(logit) + *label - 1.0;
            let sample_gradient = self.parameter_shift_gradient_density_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed: seed.wrapping_add(1),
                },
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += logit_gradient * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// Finite-shot binary cross-entropy and parameter-shift gradient. Labels
    /// must be exactly 0.0 or 1.0; the measured observable is used as the logit.
    pub fn binary_cross_entropy_and_gradient_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        sampling: ShotConfig,
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        if sampling.shots == 0 {
            return Err(QuantumError::InvalidShotCount);
        }
        self.validate_parameters(parameters)?;
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count
                    || !matches!(*y, 0.0 | 1.0)
                    || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; self.parameter_count];
        for (sample, (inputs, label)) in data.iter().enumerate() {
            let sample_seed = sampling
                .seed
                .wrapping_add((sample as u64).wrapping_mul(0x9e37_79b9));
            let logit = self.expectation_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed: sample_seed,
                },
            )?;
            loss += if *label == 1.0 {
                softplus(logit)
            } else {
                softplus(-logit)
            };
            let logit_gradient = sigmoid(logit) + *label - 1.0;
            let sample_gradient = self.parameter_shift_gradient_with_inputs_shots(
                inputs,
                parameters,
                qubits,
                observable,
                observable_qubit,
                ShotConfig {
                    shots: sampling.shots,
                    seed: sample_seed.wrapping_add(1),
                },
            )?;
            for (total, derivative) in gradient.iter_mut().zip(sample_gradient) {
                *total += logit_gradient * derivative;
            }
        }
        let count = data.len() as f64;
        for value in &mut gradient {
            *value /= count;
        }
        Ok((loss / count, gradient))
    }

    /// Adam training of a binary classifier on exact expectations.
    pub fn train_binary_classifier_adam(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: QmlTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || config.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        // Validate once even when epochs is zero.
        self.binary_cross_entropy_and_gradient(
            data,
            parameters,
            qubits,
            observable,
            observable_qubit,
        )?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(config.seed);
        for _ in 0..config.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for indices in order.chunks(config.batch_size) {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let (_, gradient) = self.binary_cross_entropy_and_gradient(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                )?;
                optimizer.update(&mut weights, &gradient, config.learning_rate)?;
            }
        }
        Ok(weights)
    }

    /// Finite-shot binary classifier training with deterministic Adam
    /// minibatches and seeded measurement sampling.
    /// Adam minibatch training for a binary classifier whose circuit includes
    /// exact density-matrix noise channels.
    pub fn train_binary_classifier_adam_density(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: QmlTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || config.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        self.binary_cross_entropy_and_gradient_density(
            data,
            parameters,
            qubits,
            observable,
            observable_qubit,
        )?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(config.seed);
        for _ in 0..config.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for indices in order.chunks(config.batch_size) {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let (_, gradient) = self.binary_cross_entropy_and_gradient_density(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                )?;
                optimizer.update(&mut weights, &gradient, config.learning_rate)?;
            }
        }
        Ok(weights)
    }

    /// Finite-shot Adam training of a noisy density-matrix binary classifier.
    pub fn train_binary_classifier_adam_density_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: ShotTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        let training = config.training;
        if !training.learning_rate.is_finite()
            || training.learning_rate <= 0.0
            || training.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        self.binary_cross_entropy_and_gradient_density_shots(
            data,
            parameters,
            qubits,
            observable,
            observable_qubit,
            ShotConfig {
                shots: config.shots_per_expectation,
                seed: training.seed,
            },
        )?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(training.seed);
        for epoch in 0..training.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for (batch_index, indices) in order.chunks(training.batch_size).enumerate() {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let seed = training
                    .seed
                    .wrapping_add((epoch as u64).wrapping_mul(0x517c_c1b7))
                    .wrapping_add(batch_index as u64);
                let (_, gradient) = self.binary_cross_entropy_and_gradient_density_shots(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                    ShotConfig {
                        shots: config.shots_per_expectation,
                        seed,
                    },
                )?;
                optimizer.update(&mut weights, &gradient, training.learning_rate)?;
            }
        }
        Ok(weights)
    }

    /// Finite-shot Adam training of a state-vector binary classifier.
    pub fn train_binary_classifier_adam_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: ShotTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if !config.training.learning_rate.is_finite()
            || config.training.learning_rate <= 0.0
            || config.training.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        self.binary_cross_entropy_and_gradient_shots(
            data,
            parameters,
            qubits,
            observable,
            observable_qubit,
            ShotConfig {
                shots: config.shots_per_expectation,
                seed: config.training.seed,
            },
        )?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(config.training.seed);
        for epoch in 0..config.training.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for (batch_index, indices) in order.chunks(config.training.batch_size).enumerate() {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let seed = config
                    .training
                    .seed
                    .wrapping_add((epoch as u64).wrapping_mul(0x517c_c1b7))
                    .wrapping_add(batch_index as u64);
                let (_, gradient) = self.binary_cross_entropy_and_gradient_shots(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                    ShotConfig {
                        shots: config.shots_per_expectation,
                        seed,
                    },
                )?;
                optimizer.update(&mut weights, &gradient, config.training.learning_rate)?;
            }
        }
        Ok(weights)
    }

    /// Adam training of a regressor on exact expectations.
    pub fn train_regression_adam(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: QmlTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || config.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        if data.is_empty()
            || data.iter().any(|(x, y)| {
                x.len() != self.input_count || !y.is_finite() || x.iter().any(|v| !v.is_finite())
            })
        {
            return Err(QuantumError::InvalidTrainingData);
        }
        self.validate_parameters(parameters)?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(config.seed);
        for _ in 0..config.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for indices in order.chunks(config.batch_size) {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let (_, gradient) = self.mse_loss_and_gradient(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                )?;
                optimizer.update(&mut weights, &gradient, config.learning_rate)?;
            }
        }
        Ok(weights)
    }

    /// Adam training for regression objectives whose circuit includes exact
    /// density-matrix noise channels.
    pub fn train_regression_adam_density(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: QmlTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        if !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || config.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        self.mse_loss_and_gradient_density(data, parameters, qubits, observable, observable_qubit)?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(config.seed);
        for _ in 0..config.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for indices in order.chunks(config.batch_size) {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let (_, gradient) = self.mse_loss_and_gradient_density(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                )?;
                optimizer.update(&mut weights, &gradient, config.learning_rate)?;
            }
        }
        Ok(weights)
    }

    /// Finite-shot Adam training of a noisy density-matrix regressor.
    pub fn train_regression_adam_density_shots(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: ShotTrainingConfig,
    ) -> Result<Vec<f64>, QuantumError> {
        let training = config.training;
        if !training.learning_rate.is_finite()
            || training.learning_rate <= 0.0
            || training.batch_size == 0
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        self.mse_loss_and_gradient_density_shots(
            data,
            parameters,
            qubits,
            observable,
            observable_qubit,
            ShotConfig {
                shots: config.shots_per_expectation,
                seed: training.seed,
            },
        )?;
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(self.parameter_count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(training.seed);
        for epoch in 0..training.epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for (batch_index, indices) in order.chunks(training.batch_size).enumerate() {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&i| data[i].clone()).collect();
                let seed = training
                    .seed
                    .wrapping_add((epoch as u64).wrapping_mul(0x517c_c1b7))
                    .wrapping_add(batch_index as u64);
                let (_, gradient) = self.mse_loss_and_gradient_density_shots(
                    &batch,
                    &weights,
                    qubits,
                    observable,
                    observable_qubit,
                    ShotConfig {
                        shots: config.shots_per_expectation,
                        seed,
                    },
                )?;
                optimizer.update(&mut weights, &gradient, training.learning_rate)?;
            }
        }
        Ok(weights)
    }

    fn validate_parameters(&self, parameters: &[f64]) -> Result<(), QuantumError> {
        if parameters.len() != self.parameter_count {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.parameter_count,
                actual: parameters.len(),
            });
        }
        if parameters.iter().any(|x| !x.is_finite()) {
            return Err(QuantumError::NonFiniteParameter);
        }
        Ok(())
    }

    fn validate_inputs(&self, inputs: &[f64]) -> Result<(), QuantumError> {
        if inputs.len() != self.input_count {
            return Err(QuantumError::InvalidInputCount {
                expected: self.input_count,
                actual: inputs.len(),
            });
        }
        if inputs.iter().any(|x| !x.is_finite()) {
            return Err(QuantumError::NonFiniteParameter);
        }
        Ok(())
    }

    fn run_with_shift(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        shift: Option<(usize, f64)>,
    ) -> Result<StateVector, QuantumError> {
        self.validate_inputs(inputs)?;
        self.validate_parameters(parameters)?;
        let mut state = StateVector::zero(qubits)?;
        for (index, operation) in self.operations.iter().enumerate() {
            match *operation {
                ParameterizedOp::Fixed { gate, target } => state.apply(gate, target)?,
                ParameterizedOp::Rotation {
                    axis,
                    target,
                    parameter,
                } => {
                    if parameter >= self.parameter_count {
                        return Err(QuantumError::InvalidParameterCount {
                            expected: self.parameter_count,
                            actual: parameter + 1,
                        });
                    }
                    let delta = shift
                        .filter(|(op, _)| *op == index)
                        .map_or(0.0, |(_, delta)| delta);
                    let theta = parameters[parameter] + delta;
                    let gate = match axis {
                        RotationAxis::X => Gate::Rx(theta),
                        RotationAxis::Y => Gate::Ry(theta),
                        RotationAxis::Z => Gate::Rz(theta),
                    };
                    state.apply(gate, target)?;
                }
                ParameterizedOp::EncodingRotation {
                    axis,
                    target,
                    input,
                } => {
                    if input >= self.input_count {
                        return Err(QuantumError::InvalidInputCount {
                            expected: self.input_count,
                            actual: input + 1,
                        });
                    }
                    let theta = inputs[input];
                    let gate = match axis {
                        RotationAxis::X => Gate::Rx(theta),
                        RotationAxis::Y => Gate::Ry(theta),
                        RotationAxis::Z => Gate::Rz(theta),
                    };
                    state.apply(gate, target)?;
                }
                ParameterizedOp::Cnot { control, target } => state.apply_cnot(control, target)?,
                ParameterizedOp::Cz { first, second } => state.apply_cz(first, second)?,
                ParameterizedOp::Swap { first, second } => state.apply_swap(first, second)?,
                ParameterizedOp::Channel { .. } => {
                    return Err(QuantumError::OperationRequiresDensityMatrix);
                }
            }
        }
        Ok(state)
    }

    fn run_density_with_shift(
        &self,
        inputs: &[f64],
        parameters: &[f64],
        qubits: usize,
        shift: Option<(usize, f64)>,
    ) -> Result<DensityMatrix, QuantumError> {
        self.validate_inputs(inputs)?;
        self.validate_parameters(parameters)?;
        let mut state = DensityMatrix::from_state(&StateVector::zero(qubits)?);
        for (index, operation) in self.operations.iter().enumerate() {
            match *operation {
                ParameterizedOp::Fixed { gate, target } => state.apply(gate, target)?,
                ParameterizedOp::Rotation {
                    axis,
                    target,
                    parameter,
                } => {
                    if parameter >= self.parameter_count {
                        return Err(QuantumError::InvalidParameterCount {
                            expected: self.parameter_count,
                            actual: parameter + 1,
                        });
                    }
                    let delta = shift
                        .filter(|(op, _)| *op == index)
                        .map_or(0.0, |(_, delta)| delta);
                    let gate = match axis {
                        RotationAxis::X => Gate::Rx(parameters[parameter] + delta),
                        RotationAxis::Y => Gate::Ry(parameters[parameter] + delta),
                        RotationAxis::Z => Gate::Rz(parameters[parameter] + delta),
                    };
                    state.apply(gate, target)?;
                }
                ParameterizedOp::EncodingRotation {
                    axis,
                    target,
                    input,
                } => {
                    if input >= self.input_count {
                        return Err(QuantumError::InvalidInputCount {
                            expected: self.input_count,
                            actual: input + 1,
                        });
                    }
                    let gate = match axis {
                        RotationAxis::X => Gate::Rx(inputs[input]),
                        RotationAxis::Y => Gate::Ry(inputs[input]),
                        RotationAxis::Z => Gate::Rz(inputs[input]),
                    };
                    state.apply(gate, target)?;
                }
                ParameterizedOp::Cnot { control, target } => state.apply_cnot(control, target)?,
                ParameterizedOp::Cz { first, second } => state.apply_cz(first, second)?,
                ParameterizedOp::Swap { first, second } => state.apply_swap(first, second)?,
                ParameterizedOp::Channel { channel, target } => {
                    state.apply_channel(channel, target)?;
                }
            }
        }
        Ok(state)
    }
}

fn estimate_observable_shots(
    mut state: StateVector,
    observable: SingleQubitObservable,
    qubit: usize,
    shots: usize,
    seed: u64,
) -> Result<(f64, (f64, f64)), QuantumError> {
    if shots == 0 {
        return Err(QuantumError::InvalidShotCount);
    }
    match observable {
        SingleQubitObservable::X => state.apply(Gate::H, qubit)?,
        SingleQubitObservable::Y => {
            state.apply(Gate::Rz(-std::f64::consts::FRAC_PI_2), qubit)?;
            state.apply(Gate::H, qubit)?;
        }
        SingleQubitObservable::Z => {}
    }
    let mut rng = SmallRng::seeded(seed);
    let mut successes = 0usize;
    for _ in 0..shots {
        let mut sample = state.clone();
        if sample.measure(qubit, &mut rng)? == 0 {
            successes += 1;
        }
    }
    let p_positive = successes as f64 / shots as f64;
    let expectation = 2.0 * p_positive - 1.0;
    let ci = wilson_ci(successes, shots, 0.95);
    // Convert Wilson CI on probability to CI on expectation: E = 2p - 1
    let ci_exp = (2.0 * ci.0 - 1.0, 2.0 * ci.1 - 1.0);
    Ok((expectation, ci_exp))
}

fn sample_expectation(expectation: f64, sampling: ShotConfig) -> Result<f64, QuantumError> {
    if sampling.shots == 0 {
        return Err(QuantumError::InvalidShotCount);
    }
    let probability_positive = ((1.0 + expectation) * 0.5).clamp(0.0, 1.0);
    let mut rng = SmallRng::seeded(sampling.seed);
    let positive = (0..sampling.shots)
        .filter(|_| rng.next_f64() < probability_positive)
        .count();
    Ok((2 * positive) as f64 / sampling.shots as f64 - 1.0)
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exponential = value.exp();
        exponential / (1.0 + exponential)
    }
}

fn softplus(value: f64) -> f64 {
    if value > 0.0 {
        value + (-value).exp().ln_1p()
    } else {
        value.exp().ln_1p()
    }
}

/// xorshift64 PRNG for shot sampling and reproducible stochastic operations.
///
/// # Limitations
/// - Seed 0 is forcibly replaced with `0x9e37_79b9_7f4a_7c15` (the golden-ratio
///   constant) to avoid the all-zero fixed point of xorshift.
/// - `next_f64` shifts right by 11 bits and divides by 2^53, so it cannot
///   produce subnormal values and has a period of at most 2^64 - 1.
/// - The period and statistical quality are well below PCG/Xoshiro. This is
///   acceptable for shot sampling and seeded mini-batch shuffling, but the
///   generator must NOT be used for cryptographic keys or as the theoretical
///   basis for Monte Carlo error bounds.
#[derive(Clone, Debug)]
pub struct SmallRng(u64);
impl SmallRng {
    /// Creates a generator from `seed`.
    ///
    /// The seed is run through a splitmix64 finalizer first. Raw xorshift64
    /// does not mix small seeds: `seeded(1)`, `seeded(2)`, ... produce first
    /// draws that are nearly proportional to the seed, so "independent" runs
    /// with consecutive seeds were silently correlated. The finalizer makes
    /// nearby seeds decorrelate; it also maps a zero seed to a nonzero state
    /// (zero is a fixed point of xorshift).
    pub fn seeded(seed: u64) -> Self {
        let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        Self(if z == 0 { 0x9E37_79B9_7F4A_7C15 } else { z })
    }
    /// Advances the generator and returns the next `u64`.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    /// Returns a uniform float in `[0, 1)`.
    pub fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

/// Variational Quantum Neural Network with configurable depth and width.
///
/// Architecture: Ry(input) on all qubits -> CNOT ring -> Ry(weights) on all qubits
/// Repeated for `layers` times. Final readout: `<Z>` on qubit 0.
#[derive(Clone, Debug, Default)]
pub struct VariationalQnn {
    /// Number of qubits.
    pub num_qubits: usize,
    /// Number of repeated ansatz layers.
    pub layers: usize,
}

impl VariationalQnn {
    /// Creates a QNN with the given width and depth.
    pub fn new(num_qubits: usize, layers: usize) -> Self {
        Self { num_qubits, layers }
    }

    /// Returns the Z expectation on qubit 0 for one input and the given weights.
    pub fn evaluate(&self, input: f64, weights: &[f64]) -> Result<f64, QuantumError> {
        if weights.len() != self.num_qubits * self.layers {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.num_qubits * self.layers,
                actual: weights.len(),
            });
        }
        let circuit =
            crate::algorithms_templates::QnnBuilder::new(self.num_qubits, self.layers).build();
        circuit.expectation_with_inputs(
            &[input],
            weights,
            self.num_qubits,
            SingleQubitObservable::Z,
            0,
        )
    }

    /// Exact parameter-shift derivative for each weight.
    pub fn gradient(&self, input: f64, weights: &[f64]) -> Result<Vec<f64>, QuantumError> {
        if weights.len() != self.num_qubits * self.layers {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.num_qubits * self.layers,
                actual: weights.len(),
            });
        }
        let circuit =
            crate::algorithms_templates::QnnBuilder::new(self.num_qubits, self.layers).build();
        circuit.parameter_shift_gradient_with_inputs(
            &[input],
            weights,
            self.num_qubits,
            SingleQubitObservable::Z,
            0,
        )
    }

    /// Mean squared error and gradients with respect to all weights.
    pub fn loss_and_gradient(
        &self,
        data: &[(f64, f64)],
        weights: &[f64],
    ) -> Result<(f64, Vec<f64>), QuantumError> {
        if data.is_empty() || data.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
            return Err(QuantumError::InvalidTrainingData);
        }
        if weights.len() != self.num_qubits * self.layers {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.num_qubits * self.layers,
                actual: weights.len(),
            });
        }
        let mut loss = 0.0;
        let mut gradient = vec![0.0; weights.len()];
        for &(input, target) in data {
            let prediction = self.evaluate(input, weights)?;
            let residual = prediction - target;
            loss += residual * residual;
            let grads = self.gradient(input, weights)?;
            for (g, &grad) in gradient.iter_mut().zip(grads.iter()) {
                *g += 2.0 * residual * grad;
            }
        }
        let n = data.len() as f64;
        for g in &mut gradient {
            *g /= n;
        }
        Ok((loss / n, gradient))
    }

    /// Gradient descent with full-batch gradients.
    pub fn train(
        &self,
        data: &[(f64, f64)],
        mut weights: Vec<f64>,
        learning_rate: f64,
        steps: usize,
    ) -> Result<Vec<f64>, QuantumError> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 {
            return Err(QuantumError::InvalidTrainingData);
        }
        for _ in 0..steps {
            let (_, gradient) = self.loss_and_gradient(data, &weights)?;
            for (w, g) in weights.iter_mut().zip(gradient.iter()) {
                *w -= learning_rate * g;
            }
        }
        Ok(weights)
    }

    /// Adam optimization with deterministic shuffling and mini-batch gradients.
    pub fn train_adam(
        &self,
        data: &[(f64, f64)],
        mut weights: Vec<f64>,
        learning_rate: f64,
        epochs: usize,
        batch_size: usize,
        seed: u64,
    ) -> Result<Vec<f64>, QuantumError> {
        if !learning_rate.is_finite() || learning_rate <= 0.0 || batch_size == 0 {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        if data.is_empty() || data.iter().any(|(x, y)| !x.is_finite() || !y.is_finite()) {
            return Err(QuantumError::InvalidTrainingData);
        }
        if weights.len() != self.num_qubits * self.layers {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.num_qubits * self.layers,
                actual: weights.len(),
            });
        }
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(seed);
        let mut optimizer = Adam::new(weights.len());
        for _ in 0..epochs {
            for i in (1..order.len()).rev() {
                let j = (rng.next_u64() as usize) % (i + 1);
                order.swap(i, j);
            }
            for batch in order.chunks(batch_size) {
                let samples: Vec<(f64, f64)> = batch.iter().map(|&i| data[i]).collect();
                let (_, gradient) = self.loss_and_gradient(&samples, &weights)?;
                optimizer.update(&mut weights, &gradient, learning_rate)?;
            }
        }
        Ok(weights)
    }
}

/// Adam optimizer for dense parameter slices. State is retained between calls.
#[derive(Clone, Debug)]
pub struct Adam {
    first_moment: Vec<f64>,
    second_moment: Vec<f64>,
    step: u64,
    beta1: f64,
    beta2: f64,
    epsilon: f64,
}
impl Adam {
    /// Creates optimizer state for `parameter_count` parameters.
    pub fn new(parameter_count: usize) -> Self {
        Self {
            first_moment: vec![0.0; parameter_count],
            second_moment: vec![0.0; parameter_count],
            step: 0,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-8,
        }
    }
    /// Applies one Adam step to `parameters` using `gradients`.
    pub fn update(
        &mut self,
        parameters: &mut [f64],
        gradients: &[f64],
        learning_rate: f64,
    ) -> Result<(), QuantumError> {
        if parameters.len() != self.first_moment.len() || gradients.len() != parameters.len() {
            return Err(QuantumError::InvalidParameterCount {
                expected: self.first_moment.len(),
                actual: gradients.len(),
            });
        }
        if !learning_rate.is_finite()
            || learning_rate <= 0.0
            || parameters.iter().chain(gradients).any(|x| !x.is_finite())
        {
            return Err(QuantumError::InvalidOptimizerConfiguration);
        }
        self.step = self.step.saturating_add(1);
        let correction1 = 1.0 - self.beta1.powf(self.step as f64);
        let correction2 = 1.0 - self.beta2.powf(self.step as f64);
        let rate = learning_rate * correction2.max(0.0).sqrt() / correction1;
        for i in 0..parameters.len() {
            self.first_moment[i] =
                self.beta1 * self.first_moment[i] + (1.0 - self.beta1) * gradients[i];
            self.second_moment[i] = self.beta2 * self.second_moment[i]
                + (1.0 - self.beta2) * gradients[i] * gradients[i];
            parameters[i] -=
                rate * self.first_moment[i] / (self.second_moment[i].sqrt() + self.epsilon);
        }
        Ok(())
    }
}
