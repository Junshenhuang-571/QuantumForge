use quantumforge::optimizer::{EquivalenceCheckError, verify_unitary_equivalent};
use quantumforge::{Circuit, Complex64, Gate};

#[test]
fn verifier_checks_chiral_phase_against_its_gate_decomposition() {
    let theta = 0.37;
    let mut high_level = Circuit::new();
    high_level.chiral_phase(theta, 0, 1);
    let mut decomposed = Circuit::new();
    for operation in quantumforge::chiral_phase_decomposition(theta, 0, 1) {
        decomposed.operations_mut().push(operation);
    }

    let result = verify_unitary_equivalent(&high_level, &decomposed, 2, 1e-10).unwrap();
    assert!(result.equivalent);
    assert_eq!(result.basis_states_checked, 4);
}

#[test]
fn verifier_checks_square_unitary_isometries() {
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    let hadamard = quantumforge::isometry::Isometry::new(
        vec![
            Complex64::new(scale, 0.0),
            Complex64::new(scale, 0.0),
            Complex64::new(scale, 0.0),
            Complex64::new(-scale, 0.0),
        ],
        2,
        2,
    )
    .unwrap();
    let mut high_level = Circuit::new();
    high_level.isometry(hadamard, &[0]);
    let mut native = Circuit::new();
    native.push(Gate::H, 0);

    let result = verify_unitary_equivalent(&native, &high_level, 1, 1e-10).unwrap();
    assert!(result.equivalent);
}

#[test]
fn verifier_checks_quantum_controlled_unitaries_against_decompositions() {
    let mut controlled = Circuit::new();
    controlled.controlled(Gate::S, 0, 1).unwrap();

    // CS = T(control) T(target) CX T†(target) CX.
    let mut decomposition = Circuit::new();
    decomposition.push(Gate::T, 0);
    decomposition.push(Gate::T, 1);
    decomposition.cnot(0, 1);
    decomposition.push(Gate::Tdg, 1);
    decomposition.cnot(0, 1);

    assert!(
        verify_unitary_equivalent(&controlled, &decomposition, 2, 1e-10)
            .unwrap()
            .equivalent
    );
}

#[test]
fn verifier_rejects_rectangular_state_preparation_isometries() {
    let iso = quantumforge::isometry::Isometry::from_state(&[
        Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
        Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
    ])
    .unwrap();
    let mut state_prep = Circuit::new();
    state_prep.isometry(iso, &[0]);

    assert_eq!(
        verify_unitary_equivalent(&state_prep, &state_prep, 1, 1e-10),
        Err(EquivalenceCheckError::UnsupportedOperation)
    );
}
