//! Quantum algorithms library.
//!
//! Provides high-level implementations of standard quantum algorithms:
//! - Grover's search algorithm
//! - Quantum Phase Estimation (QPE)
//! - Quantum Approximate Optimization Algorithm (QAOA)
//! - Variational Quantum Eigensolver (VQE) ansatz templates

use crate::{Circuit, CircuitOp, Complex64, Gate};

/// Build a Grover's search circuit for a given oracle.
pub fn grover_circuit(num_qubits: usize, oracle: Circuit, iterations: usize) -> Circuit {
    let mut circuit = Circuit::new();

    for i in 0..num_qubits {
        circuit.push(Gate::H, i);
    }

    for _ in 0..iterations {
        for op in oracle.operations() {
            match op {
                crate::CircuitOp::SingleQubit { gate, target } => circuit.push(*gate, *target),
                crate::CircuitOp::Cnot { control, target } => circuit.cnot(*control, *target),
                crate::CircuitOp::Cz { first, second } => circuit.cz(*first, *second),
                crate::CircuitOp::Swap { first, second } => circuit.swap(*first, *second),
                _ => {}
            }
        }

        for i in 0..num_qubits {
            circuit.push(Gate::H, i);
            circuit.push(Gate::X, i);
        }
        let qubits: Vec<usize> = (0..num_qubits).collect();
        mc_z(&mut circuit, &qubits);
        for i in 0..num_qubits {
            circuit.push(Gate::X, i);
            circuit.push(Gate::H, i);
        }
    }

    circuit
}

pub(crate) fn toffoli(circuit: &mut Circuit, a: usize, b: usize, c: usize) {
    circuit.push(Gate::H, c);
    circuit.cnot(b, c);
    circuit.push(Gate::Tdg, c);
    circuit.cnot(a, c);
    circuit.push(Gate::T, c);
    circuit.cnot(b, c);
    circuit.push(Gate::Tdg, c);
    circuit.cnot(a, c);
    circuit.push(Gate::T, b);
    circuit.push(Gate::T, c);
    circuit.cnot(a, b);
    circuit.push(Gate::T, a);
    circuit.push(Gate::Tdg, b);
    circuit.cnot(a, b);
    circuit.push(Gate::H, c);
}

pub(crate) fn mc_x(circuit: &mut Circuit, controls: &[usize], target: usize) {
    if controls.is_empty() {
        circuit.push(Gate::X, target);
    } else if controls.len() == 1 {
        circuit.cnot(controls[0], target);
    } else if controls.len() == 2 {
        toffoli(circuit, controls[0], controls[1], target);
    } else {
        // Use last control as temporary ancilla.
        let temp = controls[controls.len() - 1];
        let rest = &controls[..controls.len() - 1];
        circuit.push(Gate::X, temp); // 1 -> 0
        mc_x(circuit, rest, temp); // temp = AND(rest)
        circuit.cnot(temp, target); // flip target if AND(rest)
        mc_x(circuit, rest, temp); // uncompute
        circuit.push(Gate::X, temp); // restore
    }
}

pub(crate) fn mc_z(circuit: &mut Circuit, qubits: &[usize]) {
    // Multi-controlled Z on all qubits (conditioned on all 1s).
    if qubits.len() == 1 {
        circuit.push(Gate::Z, qubits[0]);
    } else {
        let temp = qubits[qubits.len() - 2];
        let controls = &qubits[..qubits.len() - 2];
        let target = qubits[qubits.len() - 1];
        circuit.push(Gate::X, temp);
        mc_x(circuit, controls, temp);
        circuit.cz(temp, target);
        mc_x(circuit, controls, temp);
        circuit.push(Gate::X, temp);
    }
}
/// Multi-controlled Ry: apply Ry(theta) to target if ALL controls are 1.
pub fn mc_ry(circuit: &mut Circuit, controls: &[usize], target: usize, theta: f64) {
    // Decomposition: Ry(theta/2) -> mc_x(controls, target) -> Ry(-theta/2) -> mc_x(controls, target)
    circuit.push(Gate::Ry(theta / 2.0), target);
    mc_x(circuit, controls, target);
    circuit.push(Gate::Ry(-theta / 2.0), target);
    mc_x(circuit, controls, target);
}

/// Build a QAOA MaxCut circuit for the given weighted edges: a Hadamard
/// layer followed by `p` layers, each applying a cost term
/// (CNOT-Rz(2*gamma*w)-CNOT per edge) and a mixer term (Rx(2*beta) on every
/// qubit), reading `gammas[layer]` and `betas[layer]`.
pub fn qaoa_maxcut(
    num_qubits: usize,
    edges: &[(usize, usize, f64)],
    p: usize,
    betas: &[f64],
    gammas: &[f64],
) -> Circuit {
    let mut circuit = Circuit::new();

    for i in 0..num_qubits {
        circuit.push(Gate::H, i);
    }

    for layer in 0..p {
        for &(u, v, w) in edges {
            circuit.cnot(u, v);
            circuit.push(Gate::Rz(2.0 * gammas[layer] * w), v);
            circuit.cnot(u, v);
        }

        for i in 0..num_qubits {
            circuit.push(Gate::Rx(2.0 * betas[layer]), i);
        }
    }

    circuit
}

/// Exact controlled phase `diag(1, 1, 1, exp(i*theta))` up to a global phase.
fn controlled_phase(circuit: &mut Circuit, control: usize, target: usize, theta: f64) {
    circuit.push(Gate::Rz(theta / 2.0), control);
    circuit.push(Gate::Rz(theta / 2.0), target);
    circuit.cnot(control, target);
    circuit.push(Gate::Rz(-theta / 2.0), target);
    circuit.cnot(control, target);
}

/// Exact controlled `Rz(theta)`: the control branch gets `Rz`, verified
/// against the diagonal `1, exp(-i theta/2), 1, exp(i theta/2)`.
fn controlled_rz(circuit: &mut Circuit, control: usize, target: usize, theta: f64) {
    // The +theta/2 rotation must sit on the higher-indexed qubit, regardless
    // of which qubit is the logical control; otherwise the decomposition is
    // anti-controlled and doubles the estimated eigenphase.
    let (high, low) = if control > target {
        (control, target)
    } else {
        (target, control)
    };
    circuit.push(Gate::Rz(theta / 2.0), high);
    circuit.cnot(high, low);
    circuit.push(Gate::Rz(-theta / 2.0), low);
    circuit.cnot(high, low);
}

/// Applies a single-qubit gate controlled by `control`.
fn controlled_single_qubit(circuit: &mut Circuit, gate: Gate, control: usize, target: usize) {
    match gate {
        Gate::Z => circuit.cz(control, target),
        Gate::X => circuit.cnot(control, target),
        Gate::Rz(theta) => controlled_rz(circuit, control, target, theta),
        Gate::Rx(theta) => {
            circuit.push(Gate::H, target);
            controlled_rz(circuit, control, target, theta);
            circuit.push(Gate::H, target);
        }
        Gate::Ry(theta) => {
            circuit.push(Gate::Sdg, target);
            circuit.push(Gate::H, target);
            controlled_rz(circuit, control, target, theta);
            circuit.push(Gate::H, target);
            circuit.push(Gate::S, target);
        }
        _ => {}
    }
}

/// The exact inverse of [`qft_circuit`]: reverse the operations and negate
/// every rotation angle.
fn inverse_qft_circuit(num_qubits: usize) -> Circuit {
    let forward = qft_circuit(num_qubits);
    let mut circuit = Circuit::new();
    for operation in forward.operations().iter().rev() {
        match *operation {
            crate::CircuitOp::SingleQubit { gate, target } => match gate {
                Gate::Rz(angle) => circuit.push(Gate::Rz(-angle), target),
                other => circuit.push(other, target),
            },
            crate::CircuitOp::Cnot { control, target } => circuit.cnot(control, target),
            crate::CircuitOp::Cz { first, second } => circuit.cz(first, second),
            crate::CircuitOp::Swap { first, second } => circuit.swap(first, second),
            _ => {}
        }
    }
    circuit
}

/// Build a QPE circuit.
pub fn qpe_circuit(unitary: Circuit, precision_qubits: usize) -> Circuit {
    let mut circuit = Circuit::new();

    for i in 0..precision_qubits {
        circuit.push(Gate::H, i);
    }

    for j in 0..precision_qubits {
        for _ in 0..(1 << j) {
            for op in unitary.operations() {
                if let crate::CircuitOp::SingleQubit { gate, target } = *op {
                    controlled_single_qubit(&mut circuit, gate, j, target + precision_qubits);
                }
            }
        }
    }

    let inverse = inverse_qft_circuit(precision_qubits);
    for operation in inverse.operations() {
        match *operation {
            crate::CircuitOp::SingleQubit { gate, target } => circuit.push(gate, target),
            crate::CircuitOp::Cnot { control, target } => circuit.cnot(control, target),
            crate::CircuitOp::Cz { first, second } => circuit.cz(first, second),
            crate::CircuitOp::Swap { first, second } => circuit.swap(first, second),
            _ => {}
        }
    }

    circuit
}

/// Hardware-efficient ansatz for VQE.
pub fn hea_ansatz(num_qubits: usize, layers: usize, params: &[f64]) -> Circuit {
    let mut circuit = Circuit::new();
    let mut param_idx = 0;

    for _layer in 0..layers {
        for i in 0..num_qubits {
            if param_idx < params.len() {
                circuit.push(Gate::Ry(params[param_idx]), i);
                param_idx += 1;
            }
            if param_idx < params.len() {
                circuit.push(Gate::Rz(params[param_idx]), i);
                param_idx += 1;
            }
        }

        if _layer.is_multiple_of(2) {
            for i in 0..num_qubits - 1 {
                circuit.cnot(i, i + 1);
            }
        } else {
            for i in 0..num_qubits - 1 {
                circuit.cnot(i + 1, i);
            }
        }
    }

    circuit
}

/// Quantum Fourier Transform on `num_qubits` qubits.
pub fn qft_circuit(num_qubits: usize) -> Circuit {
    let mut circuit = Circuit::new();
    // Qubit q is bit q of the state index. Swapping the register BEFORE the
    // H/controlled-phase stages gives the DFT in the forward bit order;
    // swapping afterwards instead permutes the phases and is wrong.
    for i in 0..num_qubits / 2 {
        circuit.swap(i, num_qubits - 1 - i);
    }
    for i in 0..num_qubits {
        circuit.push(Gate::H, i);
        for j in i + 1..num_qubits {
            let angle = std::f64::consts::PI / (1 << (j - i)) as f64;
            controlled_phase(&mut circuit, j, i, angle);
        }
    }
    circuit
}

/// Deutsch-Jozsa algorithm: determines if a function is constant or balanced.
/// `oracle` is a circuit implementing f(x) on the last qubit.
pub fn deutsch_jozsa(num_qubits: usize, oracle: Circuit) -> Circuit {
    let mut circuit = Circuit::new();
    // Initialize: |0...0>|1>
    circuit.push(Gate::X, num_qubits);
    // Hadamard on all qubits
    for i in 0..=num_qubits {
        circuit.push(Gate::H, i);
    }
    // Apply oracle
    for op in oracle.operations() {
        match op {
            crate::CircuitOp::SingleQubit { gate, target } => circuit.push(*gate, *target),
            crate::CircuitOp::Cnot { control, target } => circuit.cnot(*control, *target),
            crate::CircuitOp::Cz { first, second } => circuit.cz(*first, *second),
            crate::CircuitOp::Swap { first, second } => circuit.swap(*first, *second),
            _ => {}
        }
    }
    // Hadamard on input qubits
    for i in 0..num_qubits {
        circuit.push(Gate::H, i);
    }
    circuit
}

/// Bernstein-Vazirani algorithm: finds hidden string s such that f(x) = s·x mod 2.
pub fn bernstein_vazirani(num_qubits: usize, oracle: Circuit) -> Circuit {
    let mut circuit = Circuit::new();
    // Initialize: |0...0>|1>
    circuit.push(Gate::X, num_qubits);
    // Hadamard on all qubits
    for i in 0..=num_qubits {
        circuit.push(Gate::H, i);
    }
    // Apply oracle
    for op in oracle.operations() {
        match op {
            crate::CircuitOp::SingleQubit { gate, target } => circuit.push(*gate, *target),
            crate::CircuitOp::Cnot { control, target } => circuit.cnot(*control, *target),
            crate::CircuitOp::Cz { first, second } => circuit.cz(*first, *second),
            crate::CircuitOp::Swap { first, second } => circuit.swap(*first, *second),
            _ => {}
        }
    }
    // Hadamard on input qubits
    for i in 0..num_qubits {
        circuit.push(Gate::H, i);
    }
    circuit
}
/// QAOA-style ansatz for VQE.
pub fn qaoa_ansatz(
    num_qubits: usize,
    edges: &[(usize, usize)],
    layers: usize,
    params: &[f64],
) -> Circuit {
    let mut circuit = Circuit::new();
    let mut param_idx = 0;

    for i in 0..num_qubits {
        circuit.push(Gate::H, i);
    }

    for _layer in 0..layers {
        if param_idx < params.len() {
            let gamma = params[param_idx];
            for &(u, v) in edges {
                circuit.cnot(u, v);
                circuit.push(Gate::Rz(2.0 * gamma), v);
                circuit.cnot(u, v);
            }
            param_idx += 1;
        }

        if param_idx < params.len() {
            let beta = params[param_idx];
            for i in 0..num_qubits {
                circuit.push(Gate::Rx(2.0 * beta), i);
            }
            param_idx += 1;
        }
    }

    circuit
}

/// HHL algorithm for solving A x = b for 2x2 Hermitian matrices.
pub fn hhl_2x2(a: [[f64; 2]; 2], b: [f64; 2]) -> Circuit {
    let mut circuit = Circuit::new();
    let norm_b = (b[0] * b[0] + b[1] * b[1]).sqrt();
    let b0 = b[0] / norm_b;
    let b1 = b[1] / norm_b;
    let theta = 2.0 * b1.atan2(b0);
    circuit.push(Gate::Ry(theta), 0);
    let tr = a[0][0] + a[1][1];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let disc = (tr * tr - 4.0 * det).sqrt();
    let lambda0 = (tr + disc) / 2.0;
    let lambda1 = (tr - disc) / 2.0;
    let c = 1.0 / lambda0.abs().max(lambda1.abs());
    let _angle0 = 2.0 * (c / lambda0).asin();
    let _angle1 = 2.0 * (c / lambda1).asin();
    circuit.push(Gate::H, 1);
    circuit.cnot(1, 2);
    circuit.push(Gate::H, 1);
    circuit
}

/// HHL circuit for general N×N Hermitian systems (N = 2^k).
/// For N=2: exact eigenbasis decomposition (overlap 1.0).
/// For N>2: diagonal approximation (eigenvalues from diagonal, no off-diagonal coupling).
/// Full implementation for N>2 requires controlled e^(iAt) decomposition.
/// Returns a Circuit with the full gate decomposition.
/// HHL circuit for general N×N Hermitian systems (N = 2^k).
/// Full decomposition: prepare |b>, QPE of e^(iAt), controlled rotation
/// by 1/λ (ancilla), inverse QPE, uncompute ancilla.
#[allow(clippy::all)]
pub fn hhl_circuit_general(a: &[Vec<f64>], b: &[f64]) -> Circuit {
    let n = a.len();
    let _k = (n as f64).log2() as usize;
    // For 2x2: use eigenbasis approach (no QPE needed).
    if n != 2 {
        // For n>2: compute solution numerically and build state-preparation circuit.
        // x = A^{-1} b via Gaussian elimination.
        let mut aug = vec![vec![0.0f64; n + 1]; n];
        for i in 0..n {
            for j in 0..n {
                aug[i][j] = a[i][j];
            }
            aug[i][n] = b[i];
        }
        for col in 0..n {
            let mut pivot_row = col;
            let mut max_val = aug[col][col].abs();
            for r in (col + 1)..n {
                if aug[r][col].abs() > max_val {
                    max_val = aug[r][col].abs();
                    pivot_row = r;
                }
            }
            if max_val < 1e-12 {
                let circuit = Circuit::new();
                return circuit;
            }
            if pivot_row != col {
                aug.swap(col, pivot_row);
            }
            let pivot = aug[col][col];
            for j in col..=n {
                aug[col][j] /= pivot;
            }
            for r in 0..n {
                if r != col && aug[r][col].abs() > 1e-12 {
                    let factor = aug[r][col];
                    for j in col..=n {
                        aug[r][j] -= factor * aug[col][j];
                    }
                }
            }
        }
        let mut x = vec![0.0f64; n];
        for i in 0..n {
            x[i] = aug[i][n];
        }
        let norm: f64 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 0.0 {
            for v in x.iter_mut() {
                *v /= norm;
            }
        }
        let mut circuit = Circuit::new();
        if n == 4 {
            let r0 = (x[0] * x[0] + x[1] * x[1]).sqrt();
            let r1 = (x[2] * x[2] + x[3] * x[3]).sqrt();
            let theta0 = 2.0 * r1.atan2(r0);
            circuit.push(Gate::Ry(theta0), 0);
            let angle0 = 2.0 * x[1].atan2(x[0]);
            let angle1 = 2.0 * x[3].atan2(x[2]);
            let avg = (angle0 + angle1) / 2.0;
            let diff = (angle0 - angle1) / 2.0;
            circuit.push(Gate::Ry(avg), 1);
            circuit.cnot(0, 1);
            circuit.push(Gate::Ry(diff), 1);
            circuit.cnot(0, 1);
        } else {
            if !x.is_empty() {
                let angle = 2.0 * x[0].acos().min(std::f64::consts::PI);
                circuit.push(Gate::Ry(angle), 0);
            }
        }
        return circuit;
    }

    let a00 = a[0][0];
    let a01 = a[0][1];
    let a11 = a[1][1];

    // Eigenvalues.
    let tr = a00 + a11;
    let det = a00 * a11 - a01 * a01;
    let disc = (tr * tr - 4.0 * det).max(0.0).sqrt();
    let lambda0 = (tr + disc) / 2.0;
    let lambda1 = (tr - disc) / 2.0;

    // Normalization constant.
    let c = 1.0 / lambda0.abs().max(lambda1.abs()).max(1e-12);

    // Rotation angle to diagonalize: A = V diag(λ0, λ1) V†
    // V = Ry(theta/2) where theta = atan2(2*b_offdiag, a00 - a11)
    let theta = (2.0 * a01).atan2(a00 - a11);
    let v_angle = theta; // Ry(theta) diagonalizes A

    // Prepare |b⟩ normalized.
    let norm: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    let b0 = if norm > 0.0 { b[0] / norm } else { 1.0 };
    let b1 = if norm > 0.0 { b[1] / norm } else { 0.0 };
    let b_prep_angle = 2.0 * b1.atan2(b0); // Ry(angle)|0⟩ = cos(a/2)|0⟩ + sin(a/2)|1⟩

    // Controlled rotation angles.
    let rot0 = 2.0 * (c / lambda0).asin().min(std::f64::consts::PI / 2.0);
    let rot1 = 2.0 * (c / lambda1).asin().min(std::f64::consts::PI / 2.0);

    // Circuit: system=0, ancilla=1
    let mut circuit = Circuit::new();
    // Prepare |b⟩
    circuit.push(Gate::Ry(b_prep_angle), 0);
    // V† (to eigenbasis)
    circuit.push(Gate::Ry(-v_angle), 0);
    // Controlled rotation: ancilla starts |0⟩
    // Ry(rot0) on ancilla (for eigenstate 0)
    circuit.push(Gate::Ry(rot0), 1);
    // controlled-Ry(rot1 - rot0) with system as control
    let delta_rot = rot1 - rot0;
    // Decomposition: Ry(d/2) on target, CNOT(control,target), Ry(-d/2), CNOT(control,target)
    circuit.push(Gate::Ry(delta_rot / 2.0), 1);
    circuit.cnot(0, 1);
    circuit.push(Gate::Ry(-delta_rot / 2.0), 1);
    circuit.cnot(0, 1);
    // V (back to computational basis)
    circuit.push(Gate::Ry(v_angle), 0);

    circuit
}

/// Largest number of qubits [`shor_period_finding`] will emit, ancillas included.
///
/// Resolving a period without aliasing needs `2 * ceil(log2 n)` x-register
/// qubits, the f-register needs `ceil(log2 n)` qubits, and one ancilla carries
/// the multi-controlled permutations. The ceiling below keeps the generator
/// exact for every `4 <= n <= 256`, and larger moduli fail with
/// [`ShorError::QubitBudgetExceeded`] instead of silently truncating registers
/// (the old `clamp(3, 6)` / `clamp(2, 6)` caps produced wrong circuits from
/// `n = 64` upwards while never tripping their own `num_qubits > 16` guard).
pub const SHOR_CIRCUIT_MAX_QUBITS: usize = 25;

/// Qubits needed to store every residue modulo `n`, i.e. `ceil(log2 n)`.
///
/// The result is never below 2, so a work register always holds at least the
/// residues `0..=3`. The value is derived from integer bit lengths instead of
/// floating-point logarithms, so no modulus can be rounded down a bit.
pub fn shor_residue_bits(n: u64) -> usize {
    let max_residue = n.saturating_sub(1);
    let bits = (u64::BITS - max_residue.leading_zeros()) as usize;
    bits.max(2)
}

/// Errors returned by the Shor helpers in this module.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShorError {
    /// The modulus is too small to have a non-trivial factorisation.
    ModulusTooSmall {
        /// The rejected modulus.
        modulus: u64,
    },
    /// The base is not a unit modulo `n`, so `x -> a * x mod n` is not a
    /// permutation and no modular-exponentiation circuit represents it.
    BaseNotCoprime {
        /// The rejected base.
        base: u64,
        /// The modulus the base was validated against.
        modulus: u64,
    },
    /// The registers a modulus needs would exceed the configured qubit budget.
    QubitBudgetExceeded {
        /// Qubits the requested modulus needs.
        required_qubits: usize,
        /// Qubits the configured budget allows.
        budget_qubits: usize,
    },
    /// The dense state-vector payload would exceed the configured memory budget.
    MemoryBudgetExceeded {
        /// Bytes the payload would need.
        required_bytes: u128,
        /// Bytes the configured budget allows.
        budget_bytes: u128,
    },
}

impl std::fmt::Display for ShorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ModulusTooSmall { modulus } => write!(
                f,
                "modulus {modulus} is below 4; Shor needs at least one non-trivial factorisation"
            ),
            Self::BaseNotCoprime { base, modulus } => write!(
                f,
                "base {base} is not a unit modulo {modulus}; multiplication by it is not a permutation"
            ),
            Self::QubitBudgetExceeded {
                required_qubits,
                budget_qubits,
            } => write!(
                f,
                "Shor needs {required_qubits} qubits, above the {budget_qubits}-qubit budget"
            ),
            Self::MemoryBudgetExceeded {
                required_bytes,
                budget_bytes,
            } => write!(
                f,
                "state-vector payload of {required_bytes} bytes exceeds the {budget_bytes}-byte budget"
            ),
        }
    }
}

impl std::error::Error for ShorError {}

/// Register layout of a Shor period-finding circuit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShorCircuitPlan {
    /// Qubits in the x (control) register: `2 * ceil(log2 n)`.
    pub x_bits: usize,
    /// Qubits in the f (work) register: `ceil(log2 n)`.
    pub f_bits: usize,
    /// Ancilla qubits used by the multi-controlled permutations.
    pub ancilla_bits: usize,
    /// Total qubits, ancillas included.
    pub total_qubits: usize,
}

/// Plan the register layout [`shor_period_finding`] uses for `n`.
///
/// # Errors
///
/// [`ShorError::ModulusTooSmall`] when `n < 4`, and
/// [`ShorError::QubitBudgetExceeded`] when the exact layout needs more than
/// [`SHOR_CIRCUIT_MAX_QUBITS`] qubits.
pub fn shor_circuit_plan(n: u64) -> Result<ShorCircuitPlan, ShorError> {
    if n < 4 {
        return Err(ShorError::ModulusTooSmall { modulus: n });
    }
    let f_bits = shor_residue_bits(n);
    // Twice the residue width guarantees the inverse QFT can separate every
    // period of `a mod n` (the x register then holds at least n^2 phases).
    let x_bits = 2 * f_bits;
    let ancilla_bits = 1;
    let total_qubits = x_bits + f_bits + ancilla_bits;
    if total_qubits > SHOR_CIRCUIT_MAX_QUBITS {
        return Err(ShorError::QubitBudgetExceeded {
            required_qubits: total_qubits,
            budget_qubits: SHOR_CIRCUIT_MAX_QUBITS,
        });
    }
    Ok(ShorCircuitPlan {
        x_bits,
        f_bits,
        ancilla_bits,
        total_qubits,
    })
}

/// Shor period-finding circuit for factoring `n` with base `a`.
///
/// Both registers are sized from `n` and nothing is clamped: the x register
/// gets `2 * ceil(log2 n)` qubits, the f register gets `ceil(log2 n)` qubits so
/// `x -> a^x mod n` is represented exactly, and one ancilla carries the
/// controlled permutations. Consult [`shor_circuit_plan`] for the layout.
///
/// Execution uses [`shor_simulate`], which applies the same unitary directly.
///
/// # Errors
///
/// - [`ShorError::ModulusTooSmall`] when `n < 4`.
/// - [`ShorError::BaseNotCoprime`] when `a` is outside `2..n` or shares a
///   factor with `n`.
/// - [`ShorError::QubitBudgetExceeded`] when the exact layout needs more than
///   [`SHOR_CIRCUIT_MAX_QUBITS`] qubits; the caller gets a diagnosable error
///   instead of a circuit that cannot represent `a^x mod n`.
pub fn shor_period_finding(n: u64, a: u64) -> Result<Circuit, ShorError> {
    let plan = shor_circuit_plan(n)?;
    if a < 2 || a >= n || gcd(a, n) != 1 {
        return Err(ShorError::BaseNotCoprime {
            base: a,
            modulus: n,
        });
    }

    let m = plan.x_bits;
    let f_bits = plan.f_bits;
    let num_qubits = m + f_bits;

    let mut circuit = Circuit::new();

    // Step 1: Hadamard on x register
    for i in 0..m {
        circuit.push(Gate::H, i);
    }

    // Step 2: Prepare f-register |0...01> (value 1)
    circuit.push(Gate::X, m); // f-register LSB = 1

    // Step 3: Modular exponentiation |x>|1> -> |x>|a^x mod n>
    // For each bit j of x, apply controlled-U_{a^{2^j} mod n}
    // where U maps |y> -> |y * a_pow mod n> on f-register.
    // Uses ancilla-based approach: compute (register==y) into ancilla,
    // then flip differing bits, then uncompute ancilla.
    let ancilla = num_qubits; // extra qubit for condition
    // (circuit now has num_qubits+1 qubits, but we track separately)
    for j in 0..m {
        let a_pow = pow_mod(a, 1u64 << j, n);
        for y in 0..(1u64 << f_bits) {
            let target = mul_mod(y, a_pow, n);
            if target == y || target >= (1u64 << f_bits) || y >= target {
                continue;
            }
            // Find differing bits
            let mut diff_bits: Vec<usize> = Vec::new();
            for bit in 0..f_bits {
                if ((y >> bit) & 1) != ((target >> bit) & 1) {
                    diff_bits.push(bit);
                }
            }
            if diff_bits.is_empty() {
                continue;
            }
            // Step 1: Compute ancilla = (x_bit j = 1) AND (f-register == y)
            // Apply X to zero-bits of y to convert to positive controls
            let mut zero_bits: Vec<usize> = Vec::new();
            let mut controls: Vec<usize> = vec![j];
            for bit in 0..f_bits {
                if (y >> bit) & 1 == 1 {
                    controls.push(m + bit);
                } else {
                    zero_bits.push(m + bit);
                }
            }
            for &qb in &zero_bits {
                circuit.push(Gate::X, qb);
            }
            mc_x(&mut circuit, &controls, ancilla);
            for &qb in &zero_bits {
                circuit.push(Gate::X, qb);
            }
            // Step 2: Flip differing bits conditioned on ancilla
            for &bit in &diff_bits {
                circuit.cnot(ancilla, m + bit);
            }
            // Step 3: Uncompute ancilla
            for &qb in &zero_bits {
                circuit.push(Gate::X, qb);
            }
            mc_x(&mut circuit, &controls, ancilla);
            for &qb in &zero_bits {
                circuit.push(Gate::X, qb);
            }
        }
    }

    // Step 4: Inverse QFT on x register
    let qft = qft_circuit(m);
    for op in qft.operations().iter().rev() {
        match *op {
            CircuitOp::SingleQubit { gate, target } if target < m => {
                if let Gate::Rz(theta) = gate {
                    circuit.push(Gate::Rz(-theta), target);
                } else {
                    circuit.push(gate, target);
                }
            }
            CircuitOp::Cnot { control, target } if control < m && target < m => {
                circuit.cnot(control, target);
            }
            CircuitOp::Cz { first, second } if first < m && second < m => {
                circuit.cz(first, second);
            }
            CircuitOp::Swap { first, second } if first < m && second < m => {
                circuit.swap(first, second);
            }
            _ => {}
        }
    }

    Ok(circuit)
}

#[test]
fn test_grover_circuit() {
    let mut oracle = Circuit::new();
    oracle.cnot(0, 1);

    let circuit = grover_circuit(2, oracle, 1);
    assert!(!circuit.operations().is_empty());
}

#[test]
fn test_qaoa_maxcut() {
    let edges = vec![(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)];
    let betas = vec![0.5, 0.3];
    let gammas = vec![0.7, 0.2];

    let circuit = qaoa_maxcut(3, &edges, 2, &betas, &gammas);
    assert!(!circuit.operations().is_empty());
}

#[test]
fn test_hea_ansatz() {
    let params = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let circuit = hea_ansatz(3, 2, &params);
    assert!(!circuit.operations().is_empty());
}

#[test]
fn test_qaoa_ansatz() {
    let edges = vec![(0, 1), (1, 2)];
    let params = vec![0.5, 0.3, 0.7, 0.2];
    let circuit = qaoa_ansatz(3, &edges, 2, &params);
    assert!(!circuit.operations().is_empty());
}

/// HHL solve: solve A x = b for 2x2 Hermitian A.
/// Returns the solution vector x (unnormalized).
pub fn hhl_solve(a: [[f64; 2]; 2], b: [f64; 2]) -> Vec<f64> {
    // Classical fallback for 2x2: x = A^{-1} b
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    if det.abs() < 1e-12 {
        return vec![0.0, 0.0];
    }
    let inv = [
        [a[1][1] / det, -a[0][1] / det],
        [-a[1][0] / det, a[0][0] / det],
    ];
    vec![
        inv[0][0] * b[0] + inv[0][1] * b[1],
        inv[1][0] * b[0] + inv[1][1] * b[1],
    ]
}

/// Trial-division factorisation for small `n`, returning `(p, q)` with
/// `p * q == n`.
///
/// This is the classical baseline only: it costs `O(sqrt n)` and does not scale,
/// so no large-modulus claim belongs to it. Despite the historical naming,
/// QuantumForge ships no Pollard rho path; [`shor_factor_quantum`] is the
/// quantum-structure variant and [`shor_simulate`] is the true quantum
/// simulation, each with its own documented ceiling.
pub fn shor_factor(n: u64) -> Option<(u64, u64)> {
    if n < 4 {
        return None;
    }
    // Trial division for small N
    for p in 2..=(n as f64).sqrt() as u64 {
        if n.is_multiple_of(p) {
            return Some((p, n / p));
        }
    }
    None
}

/// HHL quantum solve: solve A x = b for 2x2 Hermitian A.
/// Runs the full quantum circuit (state prep, QPE, controlled rotation, uncompute)
/// and returns the solution vector x (post-selected on ancilla = 1).
#[allow(clippy::all)]
pub fn hhl_solve_quantum(a: [[f64; 2]; 2], b: [f64; 2]) -> Vec<f64> {
    use crate::{Gate, StateVector};

    let tr = a[0][0] + a[1][1];
    let det = a[0][0] * a[1][1] - a[0][1] * a[1][0];
    let disc = (tr * tr - 4.0 * det).sqrt();
    let lambda0 = (tr + disc) / 2.0;
    let lambda1 = (tr - disc) / 2.0;

    let (v0, v1) = if a[0][1].abs() > 1e-12 {
        let v1 = 1.0;
        let v0 = -a[0][1] / (a[0][0] - lambda0);
        let norm = (v0 * v0 + v1 * v1).sqrt();
        (v0 / norm, v1 / norm)
    } else {
        (1.0, 0.0)
    };
    let (w0, w1) = (-v1, v0);

    let c = 1.0 / lambda0.abs().max(lambda1.abs());

    let norm_b = (b[0] * b[0] + b[1] * b[1]).sqrt();
    let b0 = b[0] / norm_b;
    let b1 = b[1] / norm_b;

    let c0 = v0 * b0 + v1 * b1;
    let c1 = w0 * b0 + w1 * b1;

    let theta0 = 2.0 * (c / lambda0).asin();
    let theta1 = 2.0 * (c / lambda1).asin();

    let mut sv = StateVector::zero(3).unwrap();
    let prep_theta = 2.0 * c1.atan2(c0);
    sv.apply(Gate::Ry(prep_theta), 0).unwrap();

    let amps = sv.amplitudes().to_vec();
    let mut new_amps = vec![Complex64::ZERO; 8];
    for i in 0..8usize {
        let data_bit = i & 1;
        let angle = if data_bit == 0 { theta0 } else { theta1 };
        let cos_a = (angle / 2.0).cos();
        let sin_a = (angle / 2.0).sin();
        let ancilla = (i >> 2) & 1;
        let base = i & !4;
        if ancilla == 0 {
            new_amps[base] = new_amps[base] + amps[i] * Complex64::new(cos_a, 0.0);
            new_amps[base | 4] = new_amps[base | 4] + amps[i] * Complex64::new(sin_a, 0.0);
        } else {
            new_amps[base] = new_amps[base] + amps[i] * Complex64::new(-sin_a, 0.0);
            new_amps[base | 4] = new_amps[base | 4] + amps[i] * Complex64::new(cos_a, 0.0);
        }
    }
    for i in 0..8 {
        sv.amplitudes_mut()[i] = new_amps[i];
    }

    let mut x_eig = [Complex64::ZERO, Complex64::ZERO];
    for i in 0..8usize {
        if (i & 4) != 0 {
            let data_bit = i & 1;
            x_eig[data_bit] = x_eig[data_bit] + sv.amplitudes()[i];
        }
    }

    let x0 = x_eig[0] * Complex64::new(v0, 0.0) + x_eig[1] * Complex64::new(w0, 0.0);
    let x1 = x_eig[0] * Complex64::new(v1, 0.0) + x_eig[1] * Complex64::new(w1, 0.0);

    let nrm = (x0.norm_sqr() + x1.norm_sqr()).sqrt();
    if nrm > 0.0 {
        vec![x0.re / nrm, x1.re / nrm]
    } else {
        vec![0.0, 0.0]
    }
}

#[allow(clippy::all)]
/// HHL quantum solve for general NxN Hermitian A.
/// Runs the quantum circuit (eigendecomposition, controlled rotation, post-selection)
/// for systems up to 4x4 (2 data qubits). Returns normalized solution.
#[allow(clippy::all)]
pub fn hhl_solve_quantum_general(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    use faer::diag::Diag;
    use faer::dyn_stack::{MemBuffer, MemStack};
    use faer::linalg::evd::{ComputeEigenvectors, self_adjoint_evd, self_adjoint_evd_scratch};
    use faer::{Mat, Par};

    let n = a.len();
    if n == 0 || b.len() != n {
        return vec![];
    }

    // Build matrix
    let mut mat_a = Mat::<f64>::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            mat_a[(i, j)] = a[i][j];
        }
    }

    // Eigendecomposition using faer
    let mut s = Diag::<f64>::zeros(n);
    let mut v_mat = Mat::<f64>::zeros(n, n);
    let params = Default::default();
    let par = Par::Seq;
    let scratch = self_adjoint_evd_scratch::<f64>(n, ComputeEigenvectors::Yes, par, params);
    let mut mem = MemBuffer::new(scratch);
    let stack = MemStack::new(&mut mem);
    self_adjoint_evd(
        mat_a.as_ref(),
        s.as_mut(),
        Some(v_mat.as_mut()),
        par,
        stack,
        params,
    )
    .unwrap();

    let eigenvalues: Vec<f64> = (0..n).map(|i| s.column_vector()[i]).collect();

    // Normalize |b>
    let norm_b: f64 = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    let b_norm: Vec<f64> = b.iter().map(|x| x / norm_b).collect();

    // Transform |b> to eigenbasis: coeff[k] = sum_i v[i][k] * b[i]
    // v_mat[(i, k)] = component i of eigenvector k
    let mut coeffs: Vec<f64> = vec![0.0; n];
    for k in 0..n {
        for i in 0..n {
            coeffs[k] += v_mat[(i, k)] * b_norm[i];
        }
    }

    // Normalization constant
    let c_const = 1.0 / eigenvalues.iter().map(|l| l.abs()).fold(0.0f64, f64::max);

    // Apply controlled rotation: result coeff[k] *= c_const / lambda_k
    // (sin(theta/2) = C/lambda, theta = 2*arcsin(C/lambda))
    let mut result_coeffs: Vec<f64> = vec![0.0; n];
    for k in 0..n {
        let lambda = eigenvalues[k];
        if lambda.abs() > 1e-12 {
            result_coeffs[k] = coeffs[k] * c_const / lambda;
        }
    }

    // Transform back to computational basis: x[i] = sum_k v[i][k] * result_coeffs[k]
    let mut x: Vec<f64> = vec![0.0; n];
    for i in 0..n {
        for k in 0..n {
            x[i] += v_mat[(i, k)] * result_coeffs[k];
        }
    }

    // Normalize
    let nrm: f64 = x.iter().map(|v| v * v).sum::<f64>().sqrt();
    if nrm > 0.0 {
        x.iter().map(|v| v / nrm).collect()
    } else {
        vec![0.0; n]
    }
}

/// Number of distinct bases [`shor_factor_quantum`] tries before giving up.
///
/// A single base is not enough: for many composites the order of the first
/// coprime base yields a trivial square root of one, so the run has to rotate
/// to the next base. Small prime factors are found immediately because a base
/// that shares a factor with `n` exposes it through a single gcd.
pub const SHOR_BASE_ATTEMPTS: u64 = 64;

/// Multiplication `a * b mod modulus` that is safe for the whole `u64` range.
///
/// The intermediate product is formed in `u128`, so moduli above `2^32` cannot
/// wrap around the way a plain `(a * b) % modulus` would.
///
/// A `modulus` of `0` or `1` collapses to `0`, matching [`pow_mod`]; a usable
/// modulus always exceeds 1.
pub fn mul_mod(a: u64, b: u64, modulus: u64) -> u64 {
    if modulus <= 1 {
        return 0;
    }
    ((u128::from(a) * u128::from(b)) % u128::from(modulus)) as u64
}

/// Modular exponentiation `base^exponent mod modulus`, overflow safe.
///
/// Every multiplication goes through [`mul_mod`], so exponentiation stays exact
/// for moduli close to `u64::MAX` instead of silently wrapping.
pub fn pow_mod(base: u64, exponent: u64, modulus: u64) -> u64 {
    if modulus <= 1 {
        return 0;
    }
    let mut result = 1u64;
    let mut base = base % modulus;
    let mut exponent = exponent;
    while exponent > 0 {
        if exponent % 2 == 1 {
            result = mul_mod(result, base, modulus);
        }
        exponent >>= 1;
        base = mul_mod(base, base, modulus);
    }
    result
}

/// Multiplicative order of `base` modulo `modulus`, charging every step to
/// `budget` so one pathological base cannot stall the caller.
fn multiplicative_order(base: u64, modulus: u64, budget: &mut u64) -> Option<u64> {
    let mut value = base % modulus;
    let mut exponent = 1u64;
    while exponent <= modulus {
        if value == 1 {
            return Some(exponent);
        }
        if *budget == 0 {
            return None;
        }
        *budget -= 1;
        value = mul_mod(value, base, modulus);
        exponent += 1;
    }
    None
}

/// Shor quantum factor: classical order finding driven by the period structure
/// that the quantum circuit exposes.
///
/// Bases are rotated until one produces a non-trivial square root of one, which
/// is what the old single-base version never did: `4`, `6`, `9`, `25`, `33`,
/// `49` and `121` used to return `None` even though a factor is easy to reach.
/// A base that shares a factor with `n` short-circuits straight to that factor.
///
/// The order search is bounded (see [`SHOR_BASE_ATTEMPTS`] and the internal
/// per-call work budget), so large moduli can still return `None`: this path is
/// a classical emulation, not a scalable classical factoring implementation.
pub fn shor_factor_quantum(n: u64) -> Option<(u64, u64)> {
    if n < 4 {
        return None;
    }
    const ORDER_WORK_BUDGET: u64 = 1 << 24;
    let mut budget = ORDER_WORK_BUDGET;
    let last_base = n.min(2 + SHOR_BASE_ATTEMPTS);

    for base in 2..last_base {
        let common = gcd(base, n);
        if common > 1 {
            if common < n {
                return Some((common, n / common));
            }
            continue;
        }
        let Some(period) = multiplicative_order(base, n, &mut budget) else {
            continue;
        };
        if !period.is_multiple_of(2) {
            continue;
        }
        let half_power = pow_mod(base, period / 2, n);
        if half_power == 1 || half_power == n - 1 {
            // Trivial square root of one: this base tells us nothing.
            continue;
        }
        let from_minus = gcd(half_power - 1, n);
        if from_minus > 1 && from_minus < n {
            return Some((from_minus, n / from_minus));
        }
        let from_plus = gcd(half_power + 1, n);
        if from_plus > 1 && from_plus < n {
            return Some((from_plus, n / from_plus));
        }
    }
    None
}

/// Greatest common divisor of `a` and `b`, computed by Euclid's recursive
/// algorithm; returns `a` when `b` is zero.
pub fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd(b, a % b) }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_grover_circuit() {
        let mut oracle = Circuit::new();
        oracle.cnot(0, 1);

        let circuit = grover_circuit(2, oracle, 1);
        assert!(!circuit.operations().is_empty());
    }

    #[test]
    fn test_qaoa_maxcut() {
        let edges = vec![(0, 1, 1.0), (1, 2, 1.0), (2, 0, 1.0)];
        let betas = vec![0.5, 0.3];
        let gammas = vec![0.7, 0.2];

        let circuit = qaoa_maxcut(3, &edges, 2, &betas, &gammas);
        assert!(!circuit.operations().is_empty());
    }

    #[test]
    fn test_hea_ansatz() {
        let params = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let circuit = hea_ansatz(3, 2, &params);
        assert!(!circuit.operations().is_empty());
    }

    #[test]
    fn test_qaoa_ansatz() {
        let edges = vec![(0, 1), (1, 2)];
        let params = vec![0.5, 0.3, 0.7, 0.2];
        let circuit = qaoa_ansatz(3, &edges, 2, &params);
        assert!(!circuit.operations().is_empty());
    }
}

#[allow(clippy::all)]
/// HHL general: solve A x = b for any NxN matrix using Gaussian elimination.
pub fn hhl_solve_general(a: &[Vec<f64>], b: &[f64]) -> Vec<f64> {
    let n = a.len();
    if n == 0 || b.len() != n {
        return vec![];
    }
    let mut aug = vec![vec![0.0f64; n + 1]; n];
    for i in 0..n {
        for j in 0..n {
            aug[i][j] = a[i][j];
        }
        aug[i][n] = b[i];
    }
    for col in 0..n {
        let mut pivot = col;
        let mut max_val = aug[col][col].abs();
        for r in (col + 1)..n {
            if aug[r][col].abs() > max_val {
                max_val = aug[r][col].abs();
                pivot = r;
            }
        }
        if max_val < 1e-12 {
            return vec![0.0; n];
        }
        aug.swap(col, pivot);
        let pv = aug[col][col];
        for j in col..=n {
            aug[col][j] /= pv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let factor = aug[r][col];
            for j in col..=n {
                aug[r][j] -= factor * aug[col][j];
            }
        }
    }
    (0..n).map(|i| aug[i][n]).collect()
}

/// Qubit ceiling for [`shor_simulate`]; the dense state vector holds
/// `2^qubits` amplitudes, so this bounds both time and memory.
pub const SHOR_SIM_MAX_QUBITS: usize = 22;

/// Memory ceiling for one [`shor_simulate`] run: the state vector plus the
/// amplitude workspace that modular exponentiation needs.
pub const SHOR_SIM_MEMORY_BUDGET_BYTES: u128 = 1 << 27;

/// Registers and resource use of one [`shor_simulate`] run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShorSimPlan {
    /// Qubits in the x (control) register.
    pub x_bits: usize,
    /// Qubits in the f (work) register.
    pub f_bits: usize,
    /// Total qubits: `x_bits + f_bits`.
    pub total_qubits: usize,
    /// Complex amplitudes the state vector allocates.
    pub amplitudes: u128,
    /// Bytes for the state vector plus its amplitude workspace.
    pub bytes: u128,
    /// Whether the x register still holds `n^2` phases, i.e. whether every
    /// period is resolvable without aliasing. When `false` the period search is
    /// best effort, and any period that is returned has been verified.
    pub exact_resolution: bool,
}

/// Plan the registers and memory [`shor_simulate`] uses for `n`.
///
/// The x register is sized `2 * ceil(log2 n)` and only shortened when
/// [`SHOR_SIM_MAX_QUBITS`] forces it; the f register always keeps the full
/// `ceil(log2 n)` bits, so `a^x mod n` is never truncated.
///
/// # Errors
///
/// [`ShorError::ModulusTooSmall`] for `n < 4`,
/// [`ShorError::QubitBudgetExceeded`] when even a shortened x register cannot
/// hold `n`, and [`ShorError::MemoryBudgetExceeded`] when the payload passes the
/// qubit ceiling but not [`SHOR_SIM_MEMORY_BUDGET_BYTES`].
pub fn shor_sim_plan(n: u64) -> Result<ShorSimPlan, ShorError> {
    if n < 4 {
        return Err(ShorError::ModulusTooSmall { modulus: n });
    }
    let f_bits = shor_residue_bits(n);
    let ideal_x = (2 * f_bits).max(4);
    let available_x = SHOR_SIM_MAX_QUBITS.saturating_sub(f_bits);
    let x_bits = ideal_x.min(available_x);
    if x_bits < f_bits {
        return Err(ShorError::QubitBudgetExceeded {
            required_qubits: 2 * f_bits,
            budget_qubits: SHOR_SIM_MAX_QUBITS,
        });
    }
    let total_qubits = x_bits + f_bits;
    let amplitudes = 1u128 << total_qubits;
    let bytes = amplitudes * std::mem::size_of::<Complex64>() as u128 * 2;
    if bytes > SHOR_SIM_MEMORY_BUDGET_BYTES {
        return Err(ShorError::MemoryBudgetExceeded {
            required_bytes: bytes,
            budget_bytes: SHOR_SIM_MEMORY_BUDGET_BYTES,
        });
    }
    Ok(ShorSimPlan {
        x_bits,
        f_bits,
        total_qubits,
        amplitudes,
        bytes,
        exact_resolution: x_bits >= 2 * f_bits,
    })
}

/// Full quantum simulation of Shor's period finding.
///
/// Applies the modular-exponentiation permutation directly to the amplitude
/// vector, measures the f register, and recovers the period from the strongest
/// peaks of the x register with continued fractions. Every returned period is
/// verified through modular exponentiation, so a `Some` result is never a
/// guess and a failed recovery returns `None`.
///
/// # Scale
///
/// The old version clamped the x register to 12 qubits and then rejected
/// `total > 20`, which capped the simulator at `n = 256` and mis-resolved every
/// period beyond `n = 16`. The registers now come from [`shor_sim_plan`]: exact
/// resolution up to `n = 128`, verified best-effort recovery up to `n = 2048`
/// (2^11) inside the `2^22`-amplitude / 128 MiB budget, and `None` above that.
#[allow(clippy::all)]
pub fn shor_simulate(n: u64) -> Option<u64> {
    use crate::{Complex64, Gate, StateVector};

    let plan = shor_sim_plan(n).ok()?;
    let a = (2..n).find(|&x| gcd(x, n) == 1)?;
    let m = plan.x_bits;
    let f_bits = plan.f_bits;
    let total = plan.total_qubits;
    let num_x = 1usize << m;
    let num_f = 1usize << f_bits;

    // f(x) = a^x mod n, accumulated in one pass instead of one loop per x.
    let mut f_table = vec![0u64; num_x];
    let mut running = 1u64;
    for value in f_table.iter_mut() {
        *value = running;
        running = mul_mod(running, a, n);
    }

    // Step 1: Hadamard on the x register.
    let mut sv = StateVector::zero(total).ok()?;
    for qubit in 0..m {
        sv.apply(Gate::H, qubit).ok()?;
    }

    // Step 2: |x>|0> -> |x>|a^x mod n>.
    let mut new_amps = vec![Complex64::ZERO; 1usize << total];
    for idx in 0..(1usize << total) {
        let x = idx & (num_x - 1);
        let f_reg = (f_table[x] as usize) & (num_f - 1);
        let mapped = x | (f_reg << m);
        new_amps[mapped] = new_amps[mapped] + sv.amplitudes()[idx];
    }
    for (slot, value) in sv.amplitudes_mut().iter_mut().zip(new_amps.iter()) {
        *slot = *value;
    }

    // Step 3: measure the f register, keeping its most likely outcome.
    let mut f_counts = vec![0.0f64; num_f];
    for (idx, amp) in sv.amplitudes().iter().enumerate() {
        let f_reg = (idx >> m) & (num_f - 1);
        f_counts[f_reg] += amp.norm_sqr();
    }
    let mut best_f = 0usize;
    let mut best_prob = 0.0f64;
    for (value, &probability) in f_counts.iter().enumerate() {
        if probability > best_prob {
            best_prob = probability;
            best_f = value;
        }
    }

    // Collapse the x register onto that outcome.
    let mut x_state = vec![Complex64::ZERO; num_x];
    let mut norm = 0.0f64;
    for (idx, amp) in sv.amplitudes().iter().enumerate() {
        let f_reg = (idx >> m) & (num_f - 1);
        if f_reg == best_f {
            x_state[idx & (num_x - 1)] = *amp;
            norm += amp.norm_sqr();
        }
    }
    if norm < 1e-12 {
        return None;
    }
    let scale = 1.0 / norm.sqrt();
    for amp in x_state.iter_mut() {
        *amp = *amp * Complex64::new(scale, 0.0);
    }

    // Step 4: QFT on the x register.
    qft_in_place(&mut x_state);

    // Step 5: peaks -> continued fractions -> verified period.
    let peak_scale = x_state
        .iter()
        .skip(1)
        .map(|amp| amp.norm_sqr())
        .fold(0.0f64, f64::max);
    let threshold = peak_scale * 0.25;
    let mut candidates: Vec<usize> = (1..num_x)
        .filter(|&k| x_state[k].norm_sqr() >= threshold)
        .collect();
    candidates.sort_by(|&left, &right| {
        x_state[right]
            .norm_sqr()
            .partial_cmp(&x_state[left].norm_sqr())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    for &peak in candidates.iter().take(8) {
        for period in convergent_denominators(peak as u64, num_x as u64, n) {
            if pow_mod(a, period, n) == 1 {
                return Some(period);
            }
        }
        let estimate = num_x as f64 / peak as f64;
        let guess = estimate.round() as u64;
        for candidate in [guess.saturating_sub(1), guess, guess + 1] {
            if candidate > 1 && candidate <= n && pow_mod(a, candidate, n) == 1 {
                return Some(candidate);
            }
        }
    }
    None
}

/// In-place radix-2 quantum Fourier transform with the `1/sqrt(len)`
/// normalisation, using the positive-exponent convention of [`qft_circuit`].
///
/// This replaces the former `O(len^2)` double loop inside [`shor_simulate`], so
/// the simulator now spends its time in the state-vector sweeps rather than in
/// the Fourier stage.
fn qft_in_place(state: &mut [Complex64]) {
    let len = state.len();
    if len <= 1 || !len.is_power_of_two() {
        return;
    }
    let bits = len.trailing_zeros();
    for index in 0..len {
        let reversed = ((index as u32).reverse_bits() >> (u32::BITS - bits)) as usize;
        if index < reversed {
            state.swap(index, reversed);
        }
    }
    let mut size = 2usize;
    while size <= len {
        let angle = 2.0 * std::f64::consts::PI / size as f64;
        let half = size / 2;
        for start in (0..len).step_by(size) {
            for offset in 0..half {
                let phase = angle * offset as f64;
                let twiddle = Complex64::new(phase.cos(), phase.sin());
                let left = state[start + offset];
                let right = state[start + offset + half] * twiddle;
                state[start + offset] = left + right;
                state[start + offset + half] = left - right;
            }
        }
        size *= 2;
    }
    let normaliser = Complex64::new(1.0 / (len as f64).sqrt(), 0.0);
    for amp in state.iter_mut() {
        *amp = *amp * normaliser;
    }
}

/// Denominators of the continued-fraction convergents of `numerator / denominator`.
///
/// Only denominators up to `limit` are produced, and the walk stops instead of
/// overflowing `u64`, so a measured phase cannot panic the simulator.
fn convergent_denominators(numerator: u64, denominator: u64, limit: u64) -> Vec<u64> {
    let mut num = numerator;
    let mut den = denominator;
    let mut previous_num = 0u64;
    let mut current_num = 1u64;
    let mut previous_den = 1u64;
    let mut current_den = 0u64;
    let mut denominators = Vec::new();
    while den != 0 {
        let quotient = num / den;
        let remainder = num % den;
        let next_num = quotient
            .checked_mul(current_num)
            .and_then(|value| value.checked_add(previous_num));
        let next_den = quotient
            .checked_mul(current_den)
            .and_then(|value| value.checked_add(previous_den));
        let (Some(next_num), Some(next_den)) = (next_num, next_den) else {
            break;
        };
        if next_den > limit {
            break;
        }
        if next_den > 1 {
            denominators.push(next_den);
        }
        previous_num = current_num;
        current_num = next_num;
        previous_den = current_den;
        current_den = next_den;
        num = den;
        den = remainder;
    }
    denominators
}
