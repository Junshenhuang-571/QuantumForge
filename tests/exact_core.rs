//! Coverage for the exact (rational/surd) state-vector backend in the crate root.

use quantumforge::analytic::Rational;
use quantumforge::ExactStateVector;

#[test]
fn exact_zero_state_metadata() {
    let state = ExactStateVector::zero(3).expect("3-qubit exact state");
    assert_eq!(state.qubits(), 3);
    assert_eq!(state.amplitudes().len(), 8);
    assert!(ExactStateVector::zero(0).is_err(), "zero qubits must fail");
}

#[test]
fn exact_clifford_gate_sequence() {
    let mut state = ExactStateVector::zero(2).expect("2-qubit exact state");
    state.apply_h(0).expect("h");
    state.apply_s(0).expect("s");
    state.apply_x(0).expect("x");
    state.apply_z(0).expect("z");
    state.apply_h(1).expect("h");
    state.apply_t(1).expect("t");
    state.apply_cnot(0, 1).expect("cnot");
    state.apply_cz(0, 1).expect("cz");

    let norm: Rational = state.norm_sqr();
    assert_eq!(norm.as_f64(), 1.0, "unitary gates preserve normalisation");
}

#[test]
fn exact_gates_reject_out_of_range_qubits() {
    let mut state = ExactStateVector::zero(1).expect("1-qubit exact state");
    assert!(state.apply_h(3).is_err());
    assert!(state.apply_s(3).is_err());
    assert!(state.apply_t(3).is_err());
    assert!(state.apply_x(3).is_err());
    assert!(state.apply_z(3).is_err());
    assert!(state.apply_cnot(0, 3).is_err());
    assert!(state.apply_cz(0, 3).is_err());
}
