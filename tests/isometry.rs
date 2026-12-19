//! Integration tests for the state-preparation isometry.
//!
//! The gate's claim is that one node describes `|0...0> -> |psi>` and that the
//! compiler can lower it to `Ry`/`Rz`/`CNOT`. Each property is checked against
//! something outside the implementation, because the failure mode this class of
//! code has in this crate is an angle whose sign is wrong: the state stays
//! normalized, every probability comes out right, and only the phases differ.
//! So the checks compare complex amplitudes, not populations.

use quantumforge::isometry::{Isometry, IsometryError};
use quantumforge::{Circuit, CircuitOp, Complex64, DensityMatrix, Gate, StateVector};

/// Overlap magnitude `|<a|b>|`, insensitive to global phase.
fn overlap(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut acc = Complex64::ZERO;
    for (x, y) in a.iter().zip(b) {
        acc = acc + y.conj() * *x;
    }
    acc.abs()
}

/// A deterministic, generic, normalized complex state on `m` qubits.
fn generic_state(m: usize, salt: f64) -> Vec<Complex64> {
    let dim = 1usize << m;
    let mut psi: Vec<Complex64> = (0..dim)
        .map(|k| {
            let r = 0.3 + ((k as f64 + 1.0) * salt).abs().sin().abs();
            let ph = (k as f64) * salt + 0.2;
            Complex64::new(r * ph.cos(), r * ph.sin())
        })
        .collect();
    let norm: f64 = psi.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    for a in psi.iter_mut() {
        *a = *a * (1.0 / norm);
    }
    psi
}

/// The exact matrix action and the gate decomposition must be the same unitary.
///
/// The two paths are independent: the interpreter multiplies by `V`, the
/// decomposition runs a gate sequence. Agreement is therefore a real check, and
/// it is the check that would catch a sign error the probability-only tests
/// would let through.
#[test]
fn the_exact_action_and_the_decomposition_agree() {
    for m in 1..=5 {
        for salt in [0.7_f64, 1.3, 2.9] {
            let psi = generic_state(m, salt);
            let iso = Isometry::from_state(&psi).expect("normalized state");
            let qubits: Vec<usize> = (0..m).collect();

            let mut exact = Circuit::new();
            exact.isometry(iso.clone(), &qubits);
            let exact = exact.run(StateVector::zero(m).unwrap()).unwrap();

            let native =
                quantumforge::isometry::isometry_decomposition(&iso, &qubits).expect("lowers");
            let mut lowered = Circuit::new();
            for op in native {
                lowered.operations_mut().push(op);
            }
            let lowered = lowered.run(StateVector::zero(m).unwrap()).unwrap();

            // The decomposition must reproduce psi itself, not merely the
            // interpreter's own answer.
            let against_target = overlap(lowered.amplitudes(), &psi).powi(2);
            assert!(
                (against_target - 1.0).abs() < 1e-9,
                "m = {m}, salt = {salt}: decomposition vs psi fidelity {against_target}"
            );
            let against_exact = overlap(lowered.amplitudes(), exact.amplitudes()).powi(2);
            assert!(
                (against_exact - 1.0).abs() < 1e-9,
                "m = {m}, salt = {salt}: decomposition vs exact fidelity {against_exact}"
            );
        }
    }
}

/// The decomposition emits only native gates, so every consumer of the IR can
/// already handle it.
#[test]
fn the_decomposition_uses_only_native_gates() {
    let psi = generic_state(3, 1.1);
    let iso = Isometry::from_state(&psi).unwrap();
    let qubits = [0usize, 1, 2];
    let native = quantumforge::isometry::isometry_decomposition(&iso, &qubits).unwrap();
    assert!(!native.is_empty(), "a nontrivial state must need gates");
    for op in &native {
        match op {
            CircuitOp::SingleQubit { gate, target } => {
                assert!(
                    matches!(gate, Gate::Ry(_) | Gate::Rz(_)),
                    "the decomposition emitted {gate:?}, which is not native"
                );
                assert!(*target < 3, "the decomposition touched a foreign qubit");
            }
            CircuitOp::Cnot { control, target } => {
                assert!(*control < 3 && *target < 3);
                assert_ne!(*control, *target, "a CNOT needs two distinct qubits");
            }
            other => panic!("the decomposition emitted {other:?}, which is not native"),
        }
    }
}

/// The qubits named by the isometry need not be contiguous. The synthesis works
/// on the local index, so `Prepare` on wires 1 and 3 of a 4-qubit register
/// places the state on those wires and leaves the others at `|0>`.
#[test]
fn the_gate_works_on_non_contiguous_qubits() {
    let psi = generic_state(2, 0.9);
    let iso = Isometry::from_state(&psi).unwrap();
    let qubits = [1usize, 3];

    let mut lowered = Circuit::new();
    for op in quantumforge::isometry::isometry_decomposition(&iso, &qubits).unwrap() {
        lowered.operations_mut().push(op);
    }
    let got = lowered.run(StateVector::zero(4).unwrap()).unwrap();

    // Independent reference: amplitude at global index g is psi[local] when
    // qubits 0 and 2 are zero, where local = bit1 + 2*bit3. The synthesis fixes
    // relative phases but leaves one global phase free, so align that first and
    // then compare entrywise — a fidelity check alone would pass on a state
    // whose relative phases are wrong.
    let pivot = (0..16)
        .max_by(|a, b| {
            got.amplitudes()[*a]
                .norm_sqr()
                .partial_cmp(&got.amplitudes()[*b].norm_sqr())
                .unwrap()
        })
        .unwrap();
    let want_pivot = if (pivot & 1) == 0 && (pivot & 4) == 0 {
        psi[((pivot >> 1) & 1) + 2 * ((pivot >> 3) & 1)]
    } else {
        panic!("the prepared state put population on an idle wire")
    };
    let phase = want_pivot * got.amplitudes()[pivot].conj() / got.amplitudes()[pivot].norm_sqr();
    for g in 0..16 {
        let want = if (g & 1) == 0 && (g & 4) == 0 {
            psi[((g >> 1) & 1) + 2 * ((g >> 3) & 1)]
        } else {
            Complex64::ZERO
        };
        let diff = (phase * got.amplitudes()[g] - want).abs();
        assert!(diff < 1e-9, "index {g}: |diff| = {diff}");
    }
}

/// The density-matrix path must agree with the state-vector path, the way the
/// other multi-qubit operations do.
#[test]
fn the_density_path_agrees_with_the_state_path() {
    let psi = generic_state(2, 1.7);
    let iso = Isometry::from_state(&psi).unwrap();
    let qubits = [0usize, 1];

    let mut pure = Circuit::new();
    pure.isometry(iso.clone(), &qubits);
    let pure = pure.run(StateVector::zero(2).unwrap()).unwrap();

    let mut mixed = Circuit::new();
    mixed.isometry(iso, &qubits);
    // Start from |00>, not from the prepared state: with n = 0 every named
    // qubit is an output bit, so feeding the isometry a state that already
    // carries the prepared population is the ancilla error, not a second
    // opinion on the same answer.
    let rho = mixed
        .run_density(DensityMatrix::from_state(&StateVector::zero(2).unwrap()))
        .unwrap();

    for k in 0..4 {
        let from_density = rho.entries()[k * 4 + k];
        let from_state = pure.amplitudes()[k].norm_sqr();
        assert!(
            (from_density.re - from_state).abs() < 1e-12,
            "index {k}: density {from_density:?} vs state {from_state}"
        );
    }
}

/// Shots must reach the same support, so whichever entry point a caller uses,
/// the gate behaves identically.
#[test]
fn shots_agree_with_the_exact_action() {
    let psi = vec![
        Complex64::new(0.5, 0.0),
        Complex64::new(0.5, 0.0),
        Complex64::new(0.5, 0.0),
        Complex64::new(0.5, 0.0),
    ];
    let iso = Isometry::from_state(&psi).unwrap();
    let mut circuit = Circuit::new();
    circuit.isometry(iso, &[0, 1]);
    circuit.measure(0, 0);
    circuit.measure(1, 1);
    let counts = circuit
        .run_shots(&StateVector::zero(2).unwrap(), 200, 7)
        .expect("shots run");
    // The prepared state is uniform over all four basis states, so every
    // bitstring must appear.
    assert_eq!(
        counts.counts.len(),
        4,
        "shots missed outcomes: {:?}",
        counts.counts
    );
}

/// The gate is reachable from the circuit DSL, with exact amplitude expressions.
#[test]
fn the_gate_parses_from_the_circuit_source() {
    let source = "Circuit[Prepare[2,0,1,1/Sqrt[2],0,0,I/Sqrt[2]]]";
    let circuit = quantumforge::parser::parse_circuit(source).expect("parses");
    let ops = circuit.operations();
    assert_eq!(ops.len(), 1, "expected one op, got {}", ops.len());
    let CircuitOp::Isometry { iso, qubits } = &ops[0] else {
        panic!("parsed {:?} instead of an Isometry", ops[0]);
    };
    assert_eq!(qubits, &vec![0usize, 1]);
    assert_eq!(iso.output_qubits(), 2);
    assert_eq!(iso.input_qubits(), 0);
    // 1/Sqrt[2] is evaluated exactly before conversion, so the state is
    // normalized to machine precision rather than to 0.99996.
    let norm: f64 = iso.entries().iter().map(|a| a.norm_sqr()).sum();
    assert!((norm - 1.0).abs() < 1e-15, "norm from exact input: {norm}");

    // All three spellings mean the same gate.
    for name in ["Prepare", "StatePrep", "Isometry"] {
        let source = format!("Circuit[{name}[1,0,0,1]]");
        let parsed = quantumforge::parser::parse_circuit(&source).expect("parses");
        assert!(
            matches!(parsed.operations()[0], CircuitOp::Isometry { .. }),
            "{name} did not parse to an Isometry"
        );
    }
}

/// Malformed `Prepare` sources are errors, not silently coerced circuits.
#[test]
fn the_parser_rejects_malformed_prepares() {
    // Unnormalized amplitudes.
    assert!(quantumforge::parser::parse_circuit("Circuit[Prepare[1,0,1,1]]").is_err());
    // Repeated qubit.
    assert!(
        quantumforge::parser::parse_circuit("Circuit[Prepare[2,0,0,0.5,0.5,0.5,0.5]]").is_err()
    );
    // Amplitude count that does not match the declared qubit count.
    assert!(quantumforge::parser::parse_circuit("Circuit[Prepare[2,0,1,1,0]]").is_err());
    // Zero qubits.
    assert!(quantumforge::parser::parse_circuit("Circuit[Prepare[0,1]]").is_err());
}

/// The gate round-trips through JSON as itself, so a saved circuit restores the
/// isometry the caller built rather than the gates it happens to lower to.
#[test]
fn the_gate_survives_a_serialize_round_trip() {
    let psi = generic_state(2, 2.3);
    let iso = Isometry::from_state(&psi).unwrap();
    let mut circuit = Circuit::new();
    circuit.isometry(iso.clone(), &[0, 1]);
    circuit.push(Gate::H, 2);

    let json = circuit.to_json_bytes().expect("serialize");
    let restored = Circuit::from_json_bytes(&json).expect("restore");
    let ops = restored.operations();
    assert_eq!(ops.len(), 2, "the round trip changed the op count");
    let CircuitOp::Isometry {
        iso: restored_iso,
        qubits,
    } = &ops[0]
    else {
        panic!("restored {:?}, not an Isometry", ops[0]);
    };
    assert_eq!(qubits, &vec![0usize, 1]);
    // JSON round-trips f64 to the shortest representation that parses back,
    // which can land one unit in the last place away from the original bit
    // pattern. The matrix must survive to that precision, no looser.
    assert_eq!(restored_iso.output_qubits(), iso.output_qubits());
    assert_eq!(restored_iso.input_qubits(), iso.input_qubits());
    let drift: f64 = restored_iso
        .entries()
        .iter()
        .zip(iso.entries())
        .map(|(a, b)| (*a - *b).abs())
        .fold(0.0_f64, f64::max);
    assert!(
        drift <= f64::EPSILON,
        "the round trip moved the matrix by {drift}"
    );
}

/// A hand-edited file cannot smuggle in a non-isometry: the rebuild re-checks
/// orthonormality.
#[test]
fn deserialization_revalidates_the_matrix() {
    let tampered = r#"{
        "num_qubits": 2,
        "num_classical_bits": 0,
        "operations": [
            {"type": "isometry", "input_qubits": 0, "output_qubits": 2,
             "qubits": [0, 1],
             "entries": [{"re": 1.0, "im": 0.0}, {"re": 1.0, "im": 0.0},
                         {"re": 1.0, "im": 0.0}, {"re": 1.0, "im": 0.0}]}
        ]
    }"#;
    let err = Circuit::from_json(tampered).expect_err("a non-isometry must be rejected");
    assert!(
        err.to_string().contains("isometry condition"),
        "unexpected error text: {err}"
    );
}

/// The lowering pass rejects a multi-input isometry instead of approximating it.
#[test]
fn multi_input_isometries_are_rejected_by_the_lowering() {
    let o = Complex64::ONE;
    let z = Complex64::ZERO;
    // V: C^2 -> C^4 with |0> -> |00> and |1> -> |11>.
    let v = vec![o, z, z, z, z, z, z, o];
    let iso = Isometry::new(v, 4, 2).expect("orthonormal columns");
    let err = quantumforge::isometry::isometry_decomposition(&iso, &[0, 1]).unwrap_err();
    assert!(
        err.to_string().contains("cosine-sine"),
        "unexpected error: {err}"
    );

    // The IR pipeline rejects it too, with a named reason rather than a panic.
    let mut circuit = Circuit::new();
    circuit.isometry(iso, &[0, 1]);
    let ir = quantumforge::quantum_ir::QuantumIr::from_circuit(&circuit, 2, 0);
    let err = ir.expect_err("the IR must reject an unlowerable isometry");
    assert!(
        matches!(
            err,
            quantumforge::quantum_ir::IrValidationError::IsometryNotLowerable { .. }
        ),
        "unexpected IR error: {err:?}"
    );
}

/// An isometry whose ancilla already holds population has nowhere to send it,
/// so it must fail loudly rather than silently project the state away.
#[test]
fn a_occupied_ancilla_is_an_error_not_a_projection() {
    let psi = generic_state(2, 0.5);
    let iso = Isometry::from_state(&psi).unwrap();
    // The isometry names 2 qubits of a 3-qubit register; put population on a
    // qubit it will map onto so the check has something to trip on.
    let mut circuit = Circuit::new();
    circuit.push(Gate::X, 1);
    circuit.isometry(iso, &[0, 1]);
    let err = circuit
        .run(StateVector::zero(3).unwrap())
        .expect_err("the ancilla is occupied");
    assert!(
        err.to_string().contains("ancilla"),
        "unexpected error: {err}"
    );
}

/// Construction rejects the shapes that are not isometries.
#[test]
fn construction_validates_the_shape_and_condition() {
    assert_eq!(
        Isometry::from_state(&[]),
        Err(IsometryError::EmptyState),
        "an empty state is not a state"
    );
    assert_eq!(
        Isometry::from_state(&[Complex64::ONE; 3]),
        Err(IsometryError::NotPowerOfTwo(3)),
        "three amplitudes is not a qubit register"
    );
    assert_eq!(
        Isometry::new(vec![Complex64::ONE; 2], 2, 4),
        Err(IsometryError::TooFewRows { rows: 2, cols: 4 }),
        "more columns than rows is not an isometry"
    );
    assert_eq!(
        Isometry::new(vec![Complex64::ONE; 3], 4, 2),
        Err(IsometryError::WrongLength {
            entries: 3,
            expected: 8
        }),
        "the entry count must match rows * cols"
    );
}
