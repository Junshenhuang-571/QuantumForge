//! Verified circuit resynthesis passes.
//!
//! These passes go beyond the local peephole rewrites in
//! [`crate::optimizer`]. Each one computes a compact description of a maximal
//! subcircuit, then replaces the subcircuit only when the rebuilt form has a
//! lower cost. Cost compares two-qubit gate count first, then total gate count:
//!
//! 1. **Single-qubit block synthesis.** A run of single-qubit gates on one
//!    qubit is multiplied into one 2x2 unitary and re-expressed with its
//!    ZYZ Euler angles, at most three `Rz`/`Ry` rotations.
//! 2. **Phase-polynomial folding.** A run of CNOTs and `Rz` rotations is
//!    compiled into a parity polynomial over GF(2). Terms on equal parities
//!    are summed, zero terms are dropped, and the remaining terms are rebuilt
//!    onto a parity network, followed by the CNOT network that restores the
//!    run's final linear map. A pure CNOT run therefore also acts as a CNOT
//!    network reduction.
//!
//! Every rewrite preserves the unitary up to a global phase. Measurements,
//! noise channels, classical conditions, and opaque operations are barriers.
//!
//! [`resynthesize_circuit`] runs the passes to a bounded fixed point.
//! [`resynthesize_ir`] is the typed-IR wrapper used by the compiler pipeline.

use crate::quantum_ir::{IrValidationError, QuantumIr};
use crate::{Circuit, CircuitOp, Complex64, Gate};
use std::collections::BTreeMap;

/// Tolerance for treating a rotation angle as zero.
const ANGLE_EPS: f64 = 1e-10;
/// Maximum number of fixed-point rounds run by [`resynthesize_circuit`] and
/// the typed optimizer loop.
pub(crate) const MAX_ROUNDS: usize = 8;

fn single(gate: Gate, target: usize) -> CircuitOp {
    CircuitOp::SingleQubit { gate, target }
}

fn cnot(control: usize, target: usize) -> CircuitOp {
    CircuitOp::Cnot { control, target }
}

fn identity_rows(k: usize) -> Vec<u128> {
    (0..k).map(|index| 1u128 << index).collect()
}

/// Counts of rewrites performed by the resynthesis passes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ResynthesisStats {
    /// Operation count before resynthesis.
    pub operations_before: usize,
    /// Operation count after resynthesis.
    pub operations_after: usize,
    /// Single-qubit blocks replaced by their ZYZ synthesis.
    pub single_qubit_blocks: usize,
    /// CNOT/Rz windows replaced by a lower-cost phase-polynomial circuit.
    pub phase_polynomials: usize,
}

impl ResynthesisStats {
    /// Total number of window rewrites performed across all passes.
    pub fn total_rewrites(&self) -> usize {
        self.single_qubit_blocks + self.phase_polynomials
    }
}

// ---------------------------------------------------------------------------
// Single-qubit block synthesis
// ---------------------------------------------------------------------------

type Mat2 = (Complex64, Complex64, Complex64, Complex64);

fn c_add(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re + b.re, a.im + b.im)
}

fn c_sub(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re - b.re, a.im - b.im)
}

fn c_mul(a: Complex64, b: Complex64) -> Complex64 {
    Complex64::new(a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re)
}

/// Multiply `z` by `c + i s`.
fn c_rot_mul(z: Complex64, c: f64, s: f64) -> Complex64 {
    Complex64::new(z.re * c - z.im * s, z.re * s + z.im * c)
}

fn mat2_is_finite(matrix: &Mat2) -> bool {
    [matrix.0, matrix.1, matrix.2, matrix.3]
        .iter()
        .all(|entry| entry.re.is_finite() && entry.im.is_finite())
}

fn mat2_mul(a: Mat2, b: Mat2) -> Mat2 {
    (
        c_add(c_mul(a.0, b.0), c_mul(a.1, b.2)),
        c_add(c_mul(a.0, b.1), c_mul(a.1, b.3)),
        c_add(c_mul(a.2, b.0), c_mul(a.3, b.2)),
        c_add(c_mul(a.2, b.1), c_mul(a.3, b.3)),
    )
}

fn normalize_angle(angle: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut a = angle % two_pi;
    if a < -std::f64::consts::PI {
        a += two_pi;
    } else if a > std::f64::consts::PI {
        a -= two_pi;
    }
    a
}

/// Extract ZYZ angles with `U = e^{iφ} Rz(α) Ry(β) Rz(γ)` and `β ∈ [0, π]`.
fn zyz_angles(u: Mat2) -> (f64, f64, f64) {
    // Normalize the determinant to one by multiplying by a unit phase.
    let det = c_sub(c_mul(u.0, u.3), c_mul(u.1, u.2));
    let det_abs = det.re.hypot(det.im);
    let det_arg = det.im.atan2(det.re);
    let scale = if det_abs > 0.0 {
        1.0 / det_abs.sqrt()
    } else {
        1.0
    };
    let (cs, sn) = (
        (-det_arg / 2.0).cos() * scale,
        (-det_arg / 2.0).sin() * scale,
    );
    let v00 = c_rot_mul(u.0, cs, sn);
    let v10 = c_rot_mul(u.2, cs, sn);

    let abs00 = v00.re.hypot(v00.im);
    let abs10 = v10.re.hypot(v10.im);
    if abs10 < 1e-14 {
        // β = 0: the matrix is diagonal.
        let phi00 = v00.im.atan2(v00.re);
        (0.0, 0.0, -2.0 * phi00)
    } else if abs00 < 1e-14 {
        // β = π: the diagonal vanishes.
        let phi10 = v10.im.atan2(v10.re);
        (phi10, std::f64::consts::PI, -phi10)
    } else {
        let phi00 = v00.im.atan2(v00.re);
        let phi10 = v10.im.atan2(v10.re);
        (phi10 - phi00, 2.0 * abs10.atan2(abs00), -phi00 - phi10)
    }
}

fn zyz_operations(alpha: f64, beta: f64, gamma: f64, target: usize) -> Vec<CircuitOp> {
    let mut operations = Vec::with_capacity(3);
    let gamma = normalize_angle(gamma);
    let beta = normalize_angle(beta);
    let alpha = normalize_angle(alpha);
    if gamma.abs() > ANGLE_EPS {
        operations.push(single(Gate::Rz(gamma), target));
    }
    if beta.abs() > ANGLE_EPS {
        operations.push(single(Gate::Ry(beta), target));
    }
    if alpha.abs() > ANGLE_EPS {
        operations.push(single(Gate::Rz(alpha), target));
    }
    operations
}

/// Replace each run of two or more adjacent single-qubit gates on the same
/// qubit with its ZYZ Euler synthesis when that uses fewer operations.
///
/// The block is multiplied in execution order, so the returned rotations apply
/// `Rz(γ)` first and `Rz(α)` last. The rewrite is exact up to a global phase.
pub fn fuse_single_qubit_blocks(operations: &[CircuitOp]) -> (Vec<CircuitOp>, usize) {
    let mut out = Vec::with_capacity(operations.len());
    let mut rewrites = 0;
    let mut index = 0;
    while index < operations.len() {
        let Some(target) = single_qubit_target(&operations[index]) else {
            out.push(operations[index].clone());
            index += 1;
            continue;
        };
        let mut end = index + 1;
        while end < operations.len() && single_qubit_target(&operations[end]) == Some(target) {
            end += 1;
        }
        let run_len = end - index;
        if run_len < 2 {
            out.push(operations[index].clone());
            index = end;
            continue;
        }
        let mut product: Mat2 = (
            Complex64::ONE,
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::ONE,
        );
        for operation in &operations[index..end] {
            if let CircuitOp::SingleQubit { gate, .. } = operation {
                let (m00, m01, m10, m11) = gate.matrix();
                product = mat2_mul((m00, m01, m10, m11), product);
            }
        }
        if mat2_is_finite(&product) {
            let (alpha, beta, gamma) = zyz_angles(product);
            let replacement = zyz_operations(alpha, beta, gamma, target);
            if replacement.len() < run_len {
                out.extend(replacement);
                rewrites += 1;
                index = end;
                continue;
            }
        }
        out.extend(operations[index..end].iter().cloned());
        index = end;
    }
    (out, rewrites)
}

fn single_qubit_target(operation: &CircuitOp) -> Option<usize> {
    match operation {
        CircuitOp::SingleQubit { target, .. } => Some(*target),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// GF(2) helpers for phase-polynomial resynthesis
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RowOp {
    AddRow { from: usize, to: usize },
    SwapRows { first: usize, second: usize },
}

/// Return the inverse of an invertible `k x k` binary matrix stored as row
/// masks, or `None` when the matrix is singular.
fn invert_gf2(rows: &[u128]) -> Option<Vec<u128>> {
    let k = rows.len();
    let mut a = rows.to_vec();
    let mut inverse = identity_rows(k);
    for column in 0..k {
        let pivot = (column..k).find(|&row| (a[row] >> column) & 1 == 1)?;
        a.swap(column, pivot);
        inverse.swap(column, pivot);
        for row in 0..k {
            if row != column && ((a[row] >> column) & 1) == 1 {
                a[row] ^= a[column];
                inverse[row] ^= inverse[column];
            }
        }
    }
    Some(inverse)
}

/// Multiply two binary matrices stored as row masks: `result = left * right`.
/// `left` is `k x k` and `right` is `k x k` over the same index range.
fn multiply_gf2(left: &[u128], right: &[u128]) -> Vec<u128> {
    let mut result = vec![0u128; left.len()];
    for (row, mask) in left.iter().enumerate() {
        let mut value = 0u128;
        for (index, &right_row) in right.iter().enumerate() {
            if (mask >> index) & 1 == 1 {
                value ^= right_row;
            }
        }
        result[row] = value;
    }
    result
}

/// Synthesize the CNOT network whose forward action on identity row forms is
/// `rows`, using Gaussian elimination and explicit row swaps.
fn synthesize_cnot_matrix(rows: &[u128], qubits: &[usize]) -> Option<Vec<CircuitOp>> {
    let k = rows.len();
    if rows == identity_rows(k) {
        return Some(Vec::new());
    }
    let mut work = rows.to_vec();
    let mut reduction: Vec<RowOp> = Vec::new();
    for column in 0..k {
        let pivot = (column..k).find(|&row| (work[row] >> column) & 1 == 1)?;
        if pivot != column {
            work.swap(column, pivot);
            reduction.push(RowOp::SwapRows {
                first: column,
                second: pivot,
            });
        }
        for row in 0..k {
            if row != column && ((work[row] >> column) & 1) == 1 {
                work[row] ^= work[column];
                reduction.push(RowOp::AddRow {
                    from: column,
                    to: row,
                });
            }
        }
    }
    let mut operations = Vec::new();
    for operation in reduction.iter().rev() {
        match *operation {
            RowOp::AddRow { from, to } => {
                operations.push(cnot(qubits[from], qubits[to]));
            }
            RowOp::SwapRows { first, second } => {
                operations.push(cnot(qubits[first], qubits[second]));
                operations.push(cnot(qubits[second], qubits[first]));
                operations.push(cnot(qubits[first], qubits[second]));
            }
        }
    }
    Some(operations)
}

/// Solve `XOR_{w in S} forms[w] = target` for the wire subset `S`, returned as
/// a bitmask over wire indices. Returns `None` when `target` is not in the span.
fn solve_xor_basis(forms: &[u128], target: u128) -> Option<u128> {
    let mut basis_vectors = [0u128; 128];
    let mut basis_combinations = [0u128; 128];
    for (wire, &form) in forms.iter().enumerate() {
        let mut vector = form;
        let mut combination = 1u128 << wire;
        for bit in (0..128).rev() {
            if (vector >> bit) & 1 == 0 {
                continue;
            }
            if basis_vectors[bit] == 0 {
                basis_vectors[bit] = vector;
                basis_combinations[bit] = combination;
                break;
            }
            vector ^= basis_vectors[bit];
            combination ^= basis_combinations[bit];
        }
    }
    let mut vector = target;
    let mut combination = 0u128;
    for bit in (0..128).rev() {
        if (vector >> bit) & 1 == 0 {
            continue;
        }
        if basis_vectors[bit] == 0 {
            return None;
        }
        vector ^= basis_vectors[bit];
        combination ^= basis_combinations[bit];
    }
    Some(combination)
}

/// Collect the qubits touched by a CNOT/Rz window, in first-seen order.
fn touched_qubits(operations: &[CircuitOp]) -> Vec<usize> {
    let mut qubits = Vec::new();
    for operation in operations {
        match operation {
            CircuitOp::Cnot { control, target } => {
                for qubit in [*control, *target] {
                    if !qubits.contains(&qubit) {
                        qubits.push(qubit);
                    }
                }
            }
            CircuitOp::SingleQubit { target, .. } => {
                if !qubits.contains(target) {
                    qubits.push(*target);
                }
            }
            _ => {}
        }
    }
    qubits
}

// ---------------------------------------------------------------------------
// Phase-polynomial resynthesis
// ---------------------------------------------------------------------------

/// Window cost: two-qubit gate count first, then total operation count.
fn window_cost(operations: &[CircuitOp]) -> (usize, usize) {
    let two_qubit = operations
        .iter()
        .filter(|operation| matches!(operation, CircuitOp::Cnot { .. }))
        .count();
    (two_qubit, operations.len())
}

fn is_phase_window_operation(operation: &CircuitOp) -> bool {
    matches!(
        operation,
        CircuitOp::Cnot { .. }
            | CircuitOp::SingleQubit {
                gate: Gate::Rz(_),
                ..
            }
    )
}

/// Replace each run of consecutive `CNOT` and `Rz` operations with a
/// phase-polynomial circuit when that lowers cost.
///
/// Each `Rz(θ)` contributes a phase term `(parity, θ)` where `parity` is the
/// GF(2) linear form carried by its wire at that point in the run. Terms on
/// equal parities are summed, terms with a zero summed angle are dropped, and
/// the surviving terms are rebuilt with a parity network followed by the CNOT
/// network that restores the run's final linear map. The rewrite is exact up
/// to a global phase. It is kept only when the CNOT count falls, or when the
/// CNOT count is unchanged and the total operation count falls.
pub fn optimize_phase_polynomials(operations: &[CircuitOp]) -> (Vec<CircuitOp>, usize) {
    let mut out = Vec::with_capacity(operations.len());
    let mut rewrites = 0;
    let mut index = 0;
    while index < operations.len() {
        if !is_phase_window_operation(&operations[index]) {
            out.push(operations[index].clone());
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < operations.len() && is_phase_window_operation(&operations[end]) {
            end += 1;
        }
        let window = &operations[index..end];
        if window.len() < 2 {
            out.push(operations[index].clone());
            index = end;
            continue;
        }
        let qubits = touched_qubits(window);
        if qubits.len() > 128 {
            out.extend(window.iter().cloned());
            index = end;
            continue;
        }
        let k = qubits.len();
        let local = |qubit: usize| qubits.iter().position(|&q| q == qubit).unwrap();
        let mut forms = identity_rows(k);
        let mut angles: BTreeMap<u128, f64> = BTreeMap::new();
        for operation in window {
            match operation {
                CircuitOp::Cnot { control, target } => {
                    let (c, t) = (local(*control), local(*target));
                    forms[t] ^= forms[c];
                }
                CircuitOp::SingleQubit {
                    gate: Gate::Rz(theta),
                    target,
                } => {
                    *angles.entry(forms[local(*target)]).or_insert(0.0) += *theta;
                }
                _ => {}
            }
        }
        let terms: Vec<(u128, f64)> = angles
            .into_iter()
            .filter(|(_, theta)| theta.is_finite() && normalize_angle(*theta).abs() > ANGLE_EPS)
            .collect();

        let target_forms = forms;
        let mut current_forms = identity_rows(k);
        let mut synthesized: Vec<CircuitOp> = Vec::new();
        let mut valid = true;
        for (parity, theta) in &terms {
            let Some(combination) = solve_xor_basis(&current_forms, *parity) else {
                valid = false;
                break;
            };
            let pivot = combination.trailing_zeros() as usize;
            for wire in 0..k {
                if wire != pivot && (combination >> wire) & 1 == 1 {
                    synthesized.push(cnot(qubits[wire], qubits[pivot]));
                    current_forms[pivot] ^= current_forms[wire];
                }
            }
            synthesized.push(single(Gate::Rz(*theta), qubits[pivot]));
        }
        if valid {
            // Restore the run's final linear map: F * current = target.
            let restore = invert_gf2(&current_forms).and_then(|inverse| {
                let linear_map = multiply_gf2(&target_forms, &inverse);
                synthesize_cnot_matrix(&linear_map, &qubits)
            });
            match restore {
                Some(operations) => synthesized.extend(operations),
                None => valid = false,
            }
        }
        if valid && window_cost(&synthesized) < window_cost(window) {
            out.extend(synthesized);
            rewrites += 1;
        } else {
            out.extend(window.iter().cloned());
        }
        index = end;
    }
    (out, rewrites)
}

// ---------------------------------------------------------------------------
// Fixed-point driver and typed-IR wrapper
// ---------------------------------------------------------------------------

/// Run all resynthesis passes to a bounded fixed point and return the rewritten
/// circuit with rewrite statistics.
///
/// The input is never mutated. Operations outside the supported windows
/// (measurements, channels, classical conditions, multi-qubit gates, and the
/// other single-qubit gates) are preserved in order.
pub fn resynthesize_circuit(circuit: &Circuit) -> (Circuit, ResynthesisStats) {
    let mut operations = circuit.operations().to_vec();
    let mut stats = ResynthesisStats {
        operations_before: operations.len(),
        ..ResynthesisStats::default()
    };
    for _ in 0..MAX_ROUNDS {
        let before = operations.clone();

        let (next, count) = fuse_single_qubit_blocks(&operations);
        operations = next;
        stats.single_qubit_blocks += count;

        let (next, count) = optimize_phase_polynomials(&operations);
        operations = next;
        stats.phase_polynomials += count;

        if operations == before {
            break;
        }
    }
    stats.operations_after = operations.len();
    let mut result = Circuit::new();
    result.operations = operations;
    (result, stats)
}

/// Typed-IR wrapper around [`resynthesize_circuit`].
///
/// Register widths, classical bits, measurements, channels, and conditions are
/// preserved; the output is revalidated with [`QuantumIr::from_circuit`].
pub fn resynthesize_ir(ir: &QuantumIr) -> Result<(QuantumIr, ResynthesisStats), IrValidationError> {
    let circuit = ir.to_circuit();
    let (optimized, stats) = resynthesize_circuit(&circuit);
    let optimized_ir =
        QuantumIr::from_circuit(&optimized, ir.num_qubits(), ir.num_classical_bits())?;
    Ok((optimized_ir, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_cost_checks_cnot_count_before_total_operations() {
        let fewer_cnots = vec![
            cnot(0, 1),
            single(Gate::Rz(0.1), 0),
            single(Gate::Rz(0.2), 0),
            single(Gate::Rz(0.3), 0),
            single(Gate::Rz(0.4), 0),
            single(Gate::Rz(0.5), 0),
        ];
        let more_cnots = vec![cnot(0, 1), cnot(1, 0), cnot(0, 1), single(Gate::Rz(0.3), 0)];
        assert!(fewer_cnots.len() > more_cnots.len());
        assert!(window_cost(&fewer_cnots) < window_cost(&more_cnots));
    }

    #[test]
    fn zyz_decomposition_matches_each_gate_class() {
        let angles = [
            0.0,
            0.3,
            -1.1,
            std::f64::consts::FRAC_PI_2,
            std::f64::consts::PI,
        ];
        for &angle in &angles {
            let cases = [
                single(Gate::Ry(angle), 0),
                single(Gate::Rz(angle), 0),
                single(Gate::Rx(angle), 0),
            ];
            for operation in cases {
                let CircuitOp::SingleQubit { gate, .. } = operation else {
                    unreachable!()
                };
                let (m00, m01, m10, m11) = gate.matrix();
                let matrix = (m00, m01, m10, m11);
                let (alpha, beta, gamma) = zyz_angles(matrix);
                let rz_a = {
                    let (a, b, c, d) = Gate::Rz(alpha).matrix();
                    (a, b, c, d)
                };
                let ry_b = {
                    let (a, b, c, d) = Gate::Ry(beta).matrix();
                    (a, b, c, d)
                };
                let rz_g = {
                    let (a, b, c, d) = Gate::Rz(gamma).matrix();
                    (a, b, c, d)
                };
                let rebuilt = mat2_mul(rz_a, mat2_mul(ry_b, rz_g));
                // Compare up to a phase: |<U, V>| = 1.
                let overlap = c_add(
                    c_add(c_mul(m00, rebuilt.0.conj()), c_mul(m01, rebuilt.1.conj())),
                    c_add(c_mul(m10, rebuilt.2.conj()), c_mul(m11, rebuilt.3.conj())),
                );
                // The Frobenius inner product of two equal 2x2 unitaries has
                // magnitude 2.
                assert!(
                    (overlap.re.hypot(overlap.im) - 2.0).abs() < 1e-10,
                    "ZYZ mismatch for {gate:?}: overlap {overlap:?}"
                );
            }
        }
    }
}
