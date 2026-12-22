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

#[test]
fn coherent_control_x_uses_native_cnot_in_both_wire_orders() {
    for (control, target) in [(0, 1), (1, 0)] {
        let mut controlled = Circuit::new();
        controlled.push(Gate::H, control);
        controlled.controlled(Gate::X, control, target).unwrap();
        assert!(matches!(controlled.operations()[1], CircuitOp::Cnot { .. }));

        let mut cnot = Circuit::new();
        cnot.push(Gate::H, control);
        cnot.cnot(control, target);
        let expected = cnot.run(StateVector::zero(2).unwrap()).unwrap();
        let actual = controlled.run(StateVector::zero(2).unwrap()).unwrap();
        assert_eq!(actual.amplitudes(), expected.amplitudes());
    }
}

#[test]
fn coherent_control_z_uses_native_cz() {
    let mut controlled = Circuit::new();
    controlled.push(Gate::H, 0);
    controlled.push(Gate::H, 1);
    controlled.controlled(Gate::Z, 0, 1).unwrap();
    assert!(matches!(controlled.operations()[2], CircuitOp::Cz { .. }));

    let mut native = Circuit::new();
    native.push(Gate::H, 0);
    native.push(Gate::H, 1);
    native.cz(0, 1);
    let expected = native.run(StateVector::zero(2).unwrap()).unwrap();
    let actual = controlled.run(StateVector::zero(2).unwrap()).unwrap();
    assert_eq!(actual.amplitudes(), expected.amplitudes());
}

#[test]
fn three_and_four_qubit_multi_controls_preserve_every_control_branch() {
    for (num_qubits, controls, target) in [
        (3usize, vec![0usize, 2], 1usize),
        (4usize, vec![0usize, 2, 3], 1usize),
    ] {
        let mut source = Circuit::new();
        source.controlled_on(&controls, Gate::X, target).unwrap();
        if num_qubits == 3 {
            assert_eq!(
                source.operations().len(),
                15,
                "Toffoli should use its native decomposition"
            );
            assert!(
                source
                    .operations()
                    .iter()
                    .all(|op| !matches!(op, CircuitOp::Isometry { .. }))
            );
        } else {
            assert!(matches!(source.operations(), [CircuitOp::Isometry { .. }]));
        }

        let input = generic_state(num_qubits, 0.91);
        let mut start = StateVector::zero(num_qubits).unwrap();
        start.amplitudes_mut().copy_from_slice(&input);
        let expected = source.run(start.clone()).unwrap();

        let ir = quantumforge::quantum_ir::QuantumIr::from_circuit(&source, num_qubits, 0)
            .expect("multi-controlled gate lowers into the typed gate set");
        let actual = ir.to_circuit().run(start).unwrap();
        let fidelity = overlap(actual.amplitudes(), expected.amplitudes()).powi(2);
        assert!(
            (fidelity - 1.0).abs() < 1e-9,
            "{num_qubits}-qubit multi-control lost equivalence: fidelity {fidelity}"
        );
    }
}

#[test]
fn toffoli_ccz_and_fredkin_decompositions_match_every_basis_state() {
    for input in 0..8usize {
        let mut start = StateVector::zero(3).unwrap();
        start.amplitudes_mut()[0] = Complex64::ZERO;
        start.amplitudes_mut()[input] = Complex64::ONE;

        let mut toffoli = Circuit::new();
        toffoli.toffoli(0, 1, 2).unwrap();
        let output = toffoli.run(start.clone()).unwrap();
        let expected_index = if input & 0b011 == 0b011 {
            input ^ 0b100
        } else {
            input
        };
        for (index, amplitude) in output.amplitudes().iter().enumerate() {
            let expected = if index == expected_index {
                Complex64::ONE
            } else {
                Complex64::ZERO
            };
            assert!(
                (*amplitude - expected).abs() < 1e-10,
                "Toffoli input |{input:03b}> output |{index:03b}>: {amplitude:?}"
            );
        }

        let mut ccz = Circuit::new();
        ccz.ccz(0, 1, 2).unwrap();
        let output = ccz.run(start.clone()).unwrap();
        let expected_phase = if input == 0b111 { -1.0 } else { 1.0 };
        assert!(
            (output.amplitudes()[input] - Complex64::new(expected_phase, 0.0)).abs() < 1e-10,
            "CCZ input |{input:03b}>: {:?}",
            output.amplitudes()[input]
        );
        assert!(
            output
                .amplitudes()
                .iter()
                .enumerate()
                .all(|(index, amp)| { index == input || *amp == Complex64::ZERO })
        );

        let mut fredkin = Circuit::new();
        fredkin.fredkin(0, 1, 2).unwrap();
        let output = fredkin.run(start).unwrap();
        let expected_index = if input & 1 == 1 && ((input >> 1) & 1) != ((input >> 2) & 1) {
            input ^ 0b110
        } else {
            input
        };
        for (index, amplitude) in output.amplitudes().iter().enumerate() {
            let expected = if index == expected_index {
                Complex64::ONE
            } else {
                Complex64::ZERO
            };
            assert!(
                (*amplitude - expected).abs() < 1e-10,
                "Fredkin input |{input:03b}> output |{index:03b}>: {amplitude:?}"
            );
        }
    }
}

#[test]
fn multi_control_rejects_duplicate_or_target_controls_without_appending() {
    let mut circuit = Circuit::new();
    assert!(circuit.controlled_on(&[0, 0], Gate::X, 2).is_err());
    assert!(circuit.controlled_on(&[0, 2], Gate::X, 2).is_err());
    assert!(circuit.operations().is_empty());
}

#[test]
fn controlled_h_preserves_coherence_and_only_rotates_the_one_branch() {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.controlled(Gate::H, 0, 1).unwrap();
    let state = circuit.run(StateVector::zero(2).unwrap()).unwrap();
    let want = [
        Complex64::new(s, 0.0),
        Complex64::new(0.5, 0.0),
        Complex64::ZERO,
        Complex64::new(0.5, 0.0),
    ];
    assert!(
        state
            .amplitudes()
            .iter()
            .zip(want)
            .all(|(got, expected)| (*got - expected).abs() < 1e-10),
        "controlled-H produced {:?}",
        state.amplitudes()
    );
}

#[test]
fn coherent_control_rejects_using_one_wire_as_both_operands() {
    let mut circuit = Circuit::new();
    assert!(circuit.controlled(Gate::X, 2, 2).is_err());
    assert!(circuit.operations().is_empty());
}

#[test]
fn every_one_qubit_gate_survives_control_synthesis_and_typed_ir() {
    let gates = [
        Gate::I,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx(0.37),
        Gate::Ry(-0.83),
        Gate::Rz(1.21),
    ];

    for gate in gates {
        let mut source = Circuit::new();
        source.push(Gate::H, 0);
        source.push(Gate::Ry(0.29), 1);
        source.controlled(gate, 0, 1).unwrap();
        let expected = source.run(StateVector::zero(2).unwrap()).unwrap();

        let ir = quantumforge::quantum_ir::QuantumIr::from_circuit(&source, 2, 0)
            .unwrap_or_else(|error| panic!("{gate:?} did not lower to typed IR: {error}"));
        let lowered = ir.to_circuit().run(StateVector::zero(2).unwrap()).unwrap();
        let fidelity = overlap(lowered.amplitudes(), expected.amplitudes()).powi(2);
        assert!(
            (fidelity - 1.0).abs() < 1e-9,
            "controlled {gate:?} changed under typed IR lowering: fidelity {fidelity}"
        );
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

/// A general `n -> m` isometry now lowers, and the lowering must match the
/// exact matrix action on every input basis column up to one global phase.
#[test]
fn multi_input_isometries_lower_to_the_exact_action() {
    let s = std::f64::consts::FRAC_1_SQRT_2;
    // V: C^2 -> C^4. Input is qubit 0, ancilla qubit 1 (must start |0>).
    // Column 0 = (|00> + |11>)/sqrt2, column 1 = (|00> - |11>)/sqrt2.
    let v = vec![
        Complex64::new(s, 0.0),
        Complex64::new(s, 0.0),
        Complex64::ZERO,
        Complex64::ZERO,
        Complex64::ZERO,
        Complex64::ZERO,
        Complex64::new(s, 0.0),
        Complex64::new(-s, 0.0),
    ];
    let iso = Isometry::new(v, 4, 2).expect("orthonormal columns");
    let qubits = [0usize, 1];
    let native = quantumforge::isometry::isometry_decomposition(&iso, &qubits)
        .expect("multi-input now lowers");
    assert!(
        native.iter().any(|op| matches!(op, CircuitOp::Cnot { .. })),
        "a general isometry with entangling columns needs at least one CNOT"
    );

    // Compare each input basis state's image, entrywise, against the exact
    // action. Local index = q0 + 2*q1, so the input |k> is global index k.
    for input in 0..2usize {
        let mut start = StateVector::zero(2).unwrap();
        if input != 0 {
            start.amplitudes_mut()[0] = Complex64::ZERO;
        }
        start.amplitudes_mut()[input] = Complex64::ONE;

        let mut exact = Circuit::new();
        exact.isometry(iso.clone(), &qubits);
        let exact = exact.run(start.clone()).unwrap();

        let mut lowered = Circuit::new();
        for op in native.clone() {
            lowered.operations_mut().push(op);
        }
        let lowered = lowered.run(start).unwrap();

        let pivot = (0..4)
            .max_by(|a, b| {
                exact.amplitudes()[*a]
                    .norm_sqr()
                    .partial_cmp(&exact.amplitudes()[*b].norm_sqr())
                    .unwrap()
            })
            .unwrap();
        let phase = exact.amplitudes()[pivot] * lowered.amplitudes()[pivot].conj()
            / lowered.amplitudes()[pivot].norm_sqr();
        for k in 0..4 {
            let diff = (phase * lowered.amplitudes()[k] - exact.amplitudes()[k]).abs();
            assert!(diff < 1e-9, "input |{input}> index {k}: |diff| = {diff}");
        }
    }

    // The IR pipeline accepts the lowered form: from_circuit now runs
    // isometry_decomposition on it, so it must build without an error.
    let mut circuit = Circuit::new();
    circuit.isometry(iso.clone(), &qubits);
    let ir = quantumforge::quantum_ir::QuantumIr::from_circuit(&circuit, 2, 0);
    assert!(ir.is_ok(), "the IR rejected a lowerable isometry: {ir:?}");
}

/// A unitary is an `n = m` isometry, so it must lower too, and the lowering
/// must reproduce the unitary's own matrix columns exactly up to a phase.
#[test]
fn a_unitary_lowers_to_itself() {
    // A 4x4 unitary: H on the low qubit then CNOT, built by hand.
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.cnot(0, 1);
    let mut columns = Vec::new();
    for input in 0..4usize {
        let mut start = StateVector::zero(2).unwrap();
        if input != 0 {
            start.amplitudes_mut()[0] = Complex64::ZERO;
        }
        start.amplitudes_mut()[input] = Complex64::ONE;
        columns.push(circuit.run(start).unwrap().amplitudes().to_vec());
    }
    let mut entries = Vec::new();
    for row in 0..4 {
        for column in &columns {
            entries.push(column[row]);
        }
    }
    let iso = Isometry::new(entries, 4, 4).expect("unitary columns");
    let qubits = [0usize, 1];
    let native =
        quantumforge::isometry::isometry_decomposition(&iso, &qubits).expect("unitary lowers");

    let mut lowered = Circuit::new();
    for op in native {
        lowered.operations_mut().push(op);
    }
    for input in 0..4usize {
        let mut start = StateVector::zero(2).unwrap();
        if input != 0 {
            start.amplitudes_mut()[0] = Complex64::ZERO;
        }
        start.amplitudes_mut()[input] = Complex64::ONE;
        let want = circuit.run(start.clone()).unwrap();
        let got = lowered.run(start).unwrap();
        let pivot = (0..4)
            .max_by(|a, b| {
                want.amplitudes()[*a]
                    .norm_sqr()
                    .partial_cmp(&want.amplitudes()[*b].norm_sqr())
                    .unwrap()
            })
            .unwrap();
        let phase = want.amplitudes()[pivot] * got.amplitudes()[pivot].conj()
            / got.amplitudes()[pivot].norm_sqr();
        for k in 0..4 {
            let diff = (phase * got.amplitudes()[k] - want.amplitudes()[k]).abs();
            assert!(diff < 1e-9, "input |{input}> index {k}: |diff| = {diff}");
        }
    }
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
