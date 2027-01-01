//! Pauli-rotation gates with exact native decompositions.
//!
//! The gates in this module are defined by their unitary formulas, and every
//! decomposition here is checked against that formula in the crate's tests.
//! The formulas cover generic Pauli rotations and the three common fermionic
//! pair generators:
//!
//! | Gate | Unitary | Origin |
//! | --- | --- | --- |
//! | [`pauli_rotation_decomposition`] | `exp(-i θ P / 2)` | generic many-body term |
//! | [`bogoliubov_decomposition`] | `exp(-i θ/2 (X_a Y_b - Y_a X_b))` | fermionic squeezing / Bogoliubov quasiparticles |
//! | [`hopping_decomposition`] | `exp(-i θ/2 (X_a X_b + Y_a Y_b))` | number-conserving fermion hopping |
//! | [`pairing_decomposition`] | `exp(-i θ/2 (X_a X_b - Y_a Y_b))` | pair creation and annihilation |
//!
//! Every decomposition uses only `CNOT`, `Rz`, `Ry`, `H`, `S`, and `Sdg`
//! operations, so the results lower through the existing RZ/H and CX/CZ target
//! paths. The decomposition pins the unitary up to one global phase; that phase
//! is not observable and the tests compare against the formula after removing
//! it.
//!
//! [`Circuit`] builder methods with the same names append the decomposition to
//! a circuit. The OpenQASM frontend accepts `bogoliubov`, `hopping`, and
//! `pairing` as QuantumForge extensions.

use crate::{Circuit, CircuitOp, Gate, QuantumError};

/// A single-qubit Pauli axis inside a tensor-product generator.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PauliAxis {
    /// Pauli X.
    X,
    /// Pauli Y.
    Y,
    /// Pauli Z.
    Z,
}

fn single(gate: Gate, target: usize) -> CircuitOp {
    CircuitOp::SingleQubit { gate, target }
}

fn validate_rotation(
    theta: f64,
    factors: &[(PauliAxis, usize)],
    gate_name: &str,
) -> Result<(), QuantumError> {
    if !theta.is_finite() {
        return Err(QuantumError::UnsupportedOperation(format!(
            "{gate_name} requires a finite angle"
        )));
    }
    if factors.is_empty() {
        return Err(QuantumError::UnsupportedOperation(format!(
            "{gate_name} requires at least one Pauli factor"
        )));
    }
    for (index, &(_, qubit)) in factors.iter().enumerate() {
        if factors[..index]
            .iter()
            .any(|&(_, earlier)| earlier == qubit)
        {
            return Err(QuantumError::UnsupportedOperation(format!(
                "{gate_name} requires distinct qubits; qubit {qubit} appears twice"
            )));
        }
    }
    Ok(())
}

/// Return the exact decomposition of a Pauli rotation
/// `exp(-i θ P / 2)` where `P` is the tensor product of the listed Pauli
/// factors, in circuit execution order.
///
/// Each factor acts on a distinct qubit. The gate is conjugated into the Z
/// basis with `H` (for `X`) or `Sdg` then `H` (for `Y`), the parity of the Z
/// factors is computed with a CNOT ladder, `Rz(θ)` is applied to the last
/// qubit of the ladder, and the ladder and basis change are undone.
///
/// Returns an error for a non-finite angle, an empty factor list, or a repeated
/// qubit.
pub fn pauli_rotation_decomposition(
    theta: f64,
    factors: &[(PauliAxis, usize)],
) -> Result<Vec<CircuitOp>, QuantumError> {
    validate_rotation(theta, factors, "Pauli rotation")?;
    Ok(pauli_rotation_operations(theta, factors))
}

/// Build `exp(-i θ P / 2)` from factors that are already validated.
fn pauli_rotation_operations(theta: f64, factors: &[(PauliAxis, usize)]) -> Vec<CircuitOp> {
    let mut operations = Vec::with_capacity(6 * factors.len());

    // Basis change that maps each Pauli factor to Z.
    for &(axis, qubit) in factors {
        match axis {
            PauliAxis::Z => {}
            PauliAxis::X => operations.push(single(Gate::H, qubit)),
            PauliAxis::Y => {
                operations.push(single(Gate::Sdg, qubit));
                operations.push(single(Gate::H, qubit));
            }
        }
    }

    // Compute the Z parity on the last factor's qubit.
    for pair in factors.windows(2) {
        operations.push(CircuitOp::Cnot {
            control: pair[0].1,
            target: pair[1].1,
        });
    }
    let last = factors[factors.len() - 1].1;
    operations.push(single(Gate::Rz(theta), last));
    for pair in factors.windows(2).rev() {
        operations.push(CircuitOp::Cnot {
            control: pair[0].1,
            target: pair[1].1,
        });
    }

    // Undo the basis change in reverse order with the inverse gates.
    for &(axis, qubit) in factors.iter().rev() {
        match axis {
            PauliAxis::Z => {}
            PauliAxis::X => operations.push(single(Gate::H, qubit)),
            PauliAxis::Y => {
                operations.push(single(Gate::H, qubit));
                operations.push(single(Gate::S, qubit));
            }
        }
    }
    operations
}

/// Combine two commuting Pauli rotations that share the same two qubits.
fn pair_decomposition(
    theta: f64,
    first_factors: [(PauliAxis, usize); 2],
    second_factors: [(PauliAxis, usize); 2],
    second_angle: f64,
    gate_name: &str,
) -> Result<Vec<CircuitOp>, QuantumError> {
    validate_rotation(theta, &first_factors, gate_name)?;
    let mut operations = pauli_rotation_operations(theta, &first_factors);
    operations.extend(pauli_rotation_operations(second_angle, &second_factors));
    Ok(operations)
}

/// Exact decomposition of the two-mode Bogoliubov (squeezing) gate
/// `exp(-i θ/2 (X_a Y_b - Y_a X_b))`.
///
/// The two generators `X_a Y_b` and `Y_a X_b` commute, so the exponential
/// splits into two commuting Pauli rotations of angles `θ` and `-θ`.
pub fn bogoliubov_decomposition(
    theta: f64,
    first: usize,
    second: usize,
) -> Result<Vec<CircuitOp>, QuantumError> {
    pair_decomposition(
        theta,
        [(PauliAxis::X, first), (PauliAxis::Y, second)],
        [(PauliAxis::Y, first), (PauliAxis::X, second)],
        -theta,
        "Bogoliubov",
    )
}

/// Exact decomposition of the number-conserving fermionic hopping gate
/// `exp(-i θ/2 (X_a X_b + Y_a Y_b))`.
///
/// `X_a X_b` and `Y_a Y_b` commute, so the exponential splits into two
/// commuting Pauli rotations of equal angle `θ`.
pub fn hopping_decomposition(
    theta: f64,
    first: usize,
    second: usize,
) -> Result<Vec<CircuitOp>, QuantumError> {
    pair_decomposition(
        theta,
        [(PauliAxis::X, first), (PauliAxis::X, second)],
        [(PauliAxis::Y, first), (PauliAxis::Y, second)],
        theta,
        "Hopping",
    )
}

/// Exact decomposition of the fermionic pairing gate
/// `exp(-i θ/2 (X_a X_b - Y_a Y_b))`.
///
/// `X_a X_b` and `Y_a Y_b` commute, so the exponential splits into two
/// commuting Pauli rotations of angles `θ` and `-θ`.
pub fn pairing_decomposition(
    theta: f64,
    first: usize,
    second: usize,
) -> Result<Vec<CircuitOp>, QuantumError> {
    pair_decomposition(
        theta,
        [(PauliAxis::X, first), (PauliAxis::X, second)],
        [(PauliAxis::Y, first), (PauliAxis::Y, second)],
        -theta,
        "Pairing",
    )
}

fn append_decomposition(
    circuit: &mut Circuit,
    result: Result<Vec<CircuitOp>, QuantumError>,
) -> Result<(), QuantumError> {
    circuit.operations.extend(result?);
    Ok(())
}

impl Circuit {
    /// Append the decomposition of `exp(-i θ P / 2)` for the listed Pauli
    /// factors. See [`pauli_rotation_decomposition`].
    pub fn pauli_rotation(
        &mut self,
        theta: f64,
        factors: &[(PauliAxis, usize)],
    ) -> Result<(), QuantumError> {
        append_decomposition(self, pauli_rotation_decomposition(theta, factors))
    }

    /// Append the Bogoliubov squeezing gate `exp(-i θ/2 (X_a Y_b - Y_a X_b))`.
    /// See [`bogoliubov_decomposition`].
    pub fn bogoliubov(
        &mut self,
        theta: f64,
        first: usize,
        second: usize,
    ) -> Result<(), QuantumError> {
        append_decomposition(self, bogoliubov_decomposition(theta, first, second))
    }

    /// Append the fermionic hopping gate `exp(-i θ/2 (X_a X_b + Y_a Y_b))`.
    /// See [`hopping_decomposition`].
    pub fn hopping(&mut self, theta: f64, first: usize, second: usize) -> Result<(), QuantumError> {
        append_decomposition(self, hopping_decomposition(theta, first, second))
    }

    /// Append the fermionic pairing gate `exp(-i θ/2 (X_a X_b - Y_a Y_b))`.
    /// See [`pairing_decomposition`].
    pub fn pairing(&mut self, theta: f64, first: usize, second: usize) -> Result<(), QuantumError> {
        append_decomposition(self, pairing_decomposition(theta, first, second))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_repeated_or_missing_operands() {
        assert!(pauli_rotation_decomposition(0.3, &[]).is_err());
        assert!(
            pauli_rotation_decomposition(0.3, &[(PauliAxis::X, 0), (PauliAxis::Z, 0)]).is_err()
        );
        assert!(bogoliubov_decomposition(f64::NAN, 0, 1).is_err());
        assert!(hopping_decomposition(0.3, 1, 1).is_err());
        assert!(pairing_decomposition(0.3, 1, 1).is_err());
    }

    #[test]
    fn decompositions_emit_only_supported_native_operations() {
        let cases = vec![
            bogoliubov_decomposition(0.4, 0, 1).unwrap(),
            hopping_decomposition(0.4, 0, 1).unwrap(),
            pairing_decomposition(0.4, 0, 1).unwrap(),
        ];
        for operations in cases {
            assert!(!operations.is_empty());
            assert!(
                operations
                    .iter()
                    .all(|op| matches!(op, CircuitOp::Cnot { .. } | CircuitOp::SingleQubit { .. }))
            );
        }
    }
}
