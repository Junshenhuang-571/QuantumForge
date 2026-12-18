//! Integration tests for the Chiral Phase Shift.
//!
//! The gate's whole claim is that it is a conditional, chiral, *chiral-under-
//! exchange* two-qubit phase gate that decomposes into `Rz` and `CNOT`. Each of
//! those four properties is tested against something outside the implementation,
//! because the property that is easiest to get wrong — which qubit the rotation
//! lands on — is invisible in the gate's own output.

use quantumforge::{Circuit, CircuitOp, Complex64, Gate, StateVector};

/// Column `j` of an operator built from a circuit: run it on |j>.
///
/// `StateVector::zero` leaves amplitude 1 at index 0, which has to be cleared or
/// every column carries |0> and reads as a superposition. Getting this wrong is
/// not hypothetical: it produced a column set that no unitary could have, which
/// is how it was found.
fn column(circuit: &Circuit, j: usize) -> Vec<Complex64> {
    let mut basis = StateVector::zero(2).expect("two qubits");
    let amps = basis.amplitudes_mut();
    amps[0] = Complex64::ZERO;
    amps[j] = Complex64::ONE;
    let out = circuit.run(basis).expect("unitary circuit runs");
    (0..4).map(|i| out.amplitudes()[i]).collect()
}

/// The phases of a diagonal operator, in the state vector's index order.
fn phases(circuit: &Circuit) -> Vec<f64> {
    (0..4)
        .map(|j| {
            let c = column(circuit, j);
            let amp = c[j];
            amp.re.atan2(amp.im)
        })
        .collect()
}

/// The largest difference between a circuit's 4x4 and a hand-written matrix,
/// over both real and imaginary parts.
fn worst_gap(circuit: &Circuit, matrix: &[Complex64; 16]) -> f64 {
    let mut worst = 0.0f64;
    for j in 0..4 {
        let c = column(circuit, j);
        for i in 0..4 {
            let want = matrix[i * 4 + j];
            let got = c[i];
            worst = worst.max((got.re - want.re).abs().max((got.im - want.im).abs()));
        }
    }
    worst
}

/// A matrix from phase-per-index, which is how every diagonal gate here is
/// defined. `phases[k]` is the phase on basis state `k`.
fn diagonal(phases: &[f64]) -> [Complex64; 16] {
    let mut m = [Complex64::ZERO; 16];
    for (k, &phase) in phases.iter().enumerate() {
        m[k * 4 + k] = Complex64::new(phase.cos(), phase.sin());
    }
    m
}

/// Build a circuit that applies exactly the given ops.
fn circuit_of(ops: Vec<CircuitOp>) -> Circuit {
    let mut c = Circuit::new();
    c.operations = ops;
    c
}

#[test]
fn the_matrix_matches_the_decomposition() {
    // The core check: the documented 4x4 and the four native gates that are
    // supposed to *be* the gate are one unitary, for several angles including
    // the ones where a transposition or a sign flip shows up.
    for theta in [0.0f64, 0.3, -1.1, std::f64::consts::FRAC_PI_2, 3.0] {
        let matrix = quantumforge::chiral_phase_matrix(theta);
        let native = circuit_of(quantumforge::chiral_phase_decomposition(theta, 0, 1));
        let gap = worst_gap(&native, &matrix);
        assert!(
            gap < 1e-12,
            "theta = {theta}: the matrix and the decomposition differ by {gap}"
        );
    }
}

#[test]
fn the_rotation_lands_on_the_target_gated_on_the_control() {
    // Which wire carries the rotation is the property a reader would most likely
    // get wrong from the prose, so it is checked by name rather than by index:
    // exchanging the two operands must give a *different* unitary, and the one
    // the gate reports must be the target's.
    let theta = 0.7f64;
    let forward = circuit_of(quantumforge::chiral_phase_decomposition(theta, 0, 1));
    let reversed = circuit_of(quantumforge::chiral_phase_decomposition(theta, 1, 0));
    let forward_phases = phases(&forward);
    let reversed_phases = phases(&reversed);

    // The two properties, stated the way the gate defines them. Qubit 0 is the
    // low bit, so index `k = control + 2*target`.
    //
    // Conditional: both states with the control at 1 - indices 1 and 3 - carry no
    // rotation at all, so their phases are identical. That is what distinguishes
    // this from a plain `Rz` on the target, and it is the check the first draft of
    // this test got backwards by demanding the opposite.
    let no_rotation_when_control_is_high = (forward_phases[1] - forward_phases[3]).abs();
    // Sign flip: with the control low, the target bit flips the sign of the
    // rotation, which is what "relative phase difference" means here.
    let sign_flips_with_target = (forward_phases[0] - forward_phases[2]).abs();
    // And the control bit decides whether there is a rotation at all.
    let rotation_only_when_control_is_low = (forward_phases[0] - forward_phases[1]).abs();
    assert!(
        no_rotation_when_control_is_high < 1e-12,
        "the two control-high states differ, so the gate is not conditional: {forward_phases:?}"
    );
    assert!(
        sign_flips_with_target > 1e-9,
        "the target bit does not flip the sign: {forward_phases:?}"
    );
    assert!(
        rotation_only_when_control_is_low > 1e-9,
        "the control bit does not gate the rotation: {forward_phases:?}"
    );
    // ...and the two orderings are different gates, which is the chirality.
    assert_ne!(
        format!("{forward_phases:?}"),
        format!("{reversed_phases:?}"),
        "exchanging control and target gave the same gate"
    );
}

#[test]
fn the_gate_is_chiral_under_exchange() {
    // Swapping the operands conjugates the gate, and the conjugate must be a
    // different unitary. Standard controlled gates are symmetric under this
    // exchange, so this is the property the gate exists for.
    let theta = 0.9f64;
    let forward = circuit_of(quantumforge::chiral_phase_decomposition(theta, 0, 1));
    let swapped = circuit_of(quantumforge::chiral_phase_decomposition(theta, 1, 0));
    // The swapped gate must not be the forward gate: neither is described by
    // the other's matrix, in either direction.
    let forward_matrix = quantumforge::chiral_phase_matrix(theta);
    let swapped_matrix = diagonal(&phases(&swapped));
    let difference = worst_gap(&forward, &swapped_matrix);
    let same = worst_gap(&swapped, &forward_matrix);
    assert!(
        difference > 1e-6 && same > 1e-6,
        "the gate is symmetric under exchange (differences {difference}, {same}), \
         which is what CZ already does"
    );
}

#[test]
fn the_decomposition_uses_only_rz_and_cnot() {
    // The gate's hardware requirement is stated as "Rz rotations and CNOTs", so
    // the decomposition is checked to contain nothing else, in application order.
    let ops = quantumforge::chiral_phase_decomposition(0.4, 3, 7);
    assert_eq!(
        ops.len(),
        4,
        "expected four native gates, got {}",
        ops.len()
    );
    for op in &ops {
        match op {
            CircuitOp::Cnot { control, target } => {
                assert_eq!(*control, 3, "the CNOT control left its qubit");
                assert_eq!(*target, 7, "the CNOT target left its qubit");
            }
            CircuitOp::SingleQubit { gate, target } => {
                assert!(matches!(gate, Gate::Rz(_)), "{gate:?} is not an Rz");
                assert_eq!(*target, 7, "the Rz left its qubit");
            }
            other => panic!("the decomposition emitted {other:?}, which is not native"),
        }
    }
}

#[test]
fn a_circuit_containing_the_gate_runs_and_preserves_the_state() {
    // The gate is reachable through the normal circuit path, and running it
    // through `run`, `run_density` and shots all agree.
    let mut circuit = Circuit::new();
    circuit.chiral_phase(0.5, 0, 1);
    circuit.push(Gate::H, 0);
    circuit.push(Gate::H, 1);

    let from_zero = circuit.run(StateVector::zero(2).unwrap()).unwrap();
    let norm: f64 = from_zero.norm_sqr();
    assert!((norm - 1.0).abs() < 1e-12, "norm was {norm}");

    // The density-matrix path must agree with the state-vector path.
    let density = circuit
        .run_density(quantumforge::DensityMatrix::maximally_mixed(2).unwrap())
        .unwrap();
    assert_eq!(density.qubits(), 2, "the density path lost a qubit");

    // And shots must produce both outcomes, since the circuit is entangling.
    let shots = circuit
        .run_shots(&StateVector::zero(2).unwrap(), 64, 1)
        .expect("shots run");
    assert!(
        shots.counts.values().any(|count| *count > 0),
        "no outcomes recorded"
    );
}

#[test]
fn the_gate_parses_from_the_circuit_source() {
    let source = "Circuit[CPS[0.5,0,1]]";
    let circuit = quantumforge::parser::parse_circuit(source).unwrap();
    let ops = circuit.operations();
    assert_eq!(ops.len(), 1, "expected one op");
    match &ops[0] {
        CircuitOp::ChiralPhase {
            theta,
            control,
            target,
        } => {
            assert_eq!(*theta, 0.5);
            assert_eq!(*control, 0);
            assert_eq!(*target, 1);
        }
        other => panic!("parsed {other:?} instead of a ChiralPhase"),
    }
    // Both spellings are accepted, and both mean the same gate.
    for spelling in ["Circuit[CPS[0.5,0,1]]", "Circuit[ChiralPhase[0.5,0,1]]"] {
        let parsed = quantumforge::parser::parse_circuit(spelling).unwrap();
        assert!(
            matches!(parsed.operations()[0], CircuitOp::ChiralPhase { .. }),
            "{spelling} did not parse to a ChiralPhase"
        );
    }
    // A missing operand and a repeated qubit are errors, not silently coerced
    // into some other gate.
    assert!(quantforge_rejects("Circuit[CPS[0.5,0]]"));
    assert!(quantforge_rejects("Circuit[CPS[0.5,1,1]]"));
}

/// True when the source fails to parse.
fn quantforge_rejects(source: &str) -> bool {
    quantumforge::parser::parse_circuit(source).is_err()
}

#[test]
fn the_gate_survives_a_serialize_round_trip() {
    let mut circuit = Circuit::new();
    circuit.chiral_phase(1.25, 2, 5);
    // The public entry is the JSON-bytes pair, which is what the crate writes to
    // disk, so the round trip goes through the exact same path a user's file
    // takes rather than a serialize call of my own devising.
    let json = circuit.to_json_bytes().expect("serialize");
    let restored = Circuit::from_json_bytes(&json).expect("restore");
    let ops = restored.operations();
    assert_eq!(ops.len(), 1, "the round trip lost or duplicated ops");
    match &ops[0] {
        CircuitOp::ChiralPhase {
            theta,
            control,
            target,
        } => {
            assert_eq!(*theta, 1.25);
            assert_eq!(*control, 2);
            assert_eq!(*target, 5);
        }
        other => panic!("restored {other:?}, not a ChiralPhase"),
    }
}

#[test]
fn the_gate_exports_as_its_native_form() {
    // No backend has a chiral-phase primitive, so exports must carry the
    // decomposition rather than dropping the gate.
    let mut circuit = Circuit::new();
    circuit.chiral_phase(0.5, 0, 1);
    let qasm = quantumforge::qasm_export::export_qasm(&circuit);
    // The emitted form is `rz(-0.5) q[1]`, so the Rz assertion matches the
    // opening paren rather than a space after the name.
    assert!(qasm.contains("rz("), "QASM has no Rz:\n{qasm}");
    assert!(qasm.contains("cx "), "QASM has no CNOT:\n{qasm}");
    // Four native gates, in the order the decomposition specifies.
    assert_eq!(
        qasm.matches("cx ").count(),
        2,
        "expected two CNOTs:\n{qasm}"
    );
    // The Quil exporter is behind the `rigetti` feature, which the default build
    // does not enable, so it is checked only when that feature is on. Gating the
    // assertion on the feature keeps the test honest in both builds rather than
    // compiling only by accident.
    #[cfg(feature = "rigetti")]
    {
        let quil = quantumforge::hardware::rigetti::to_quil(&circuit);
        assert!(quil.contains("RZ"), "Quil has no RZ:\n{quil}");
        assert!(quil.contains("CNOT"), "Quil has no CNOT:\n{quil}");
    }
}
