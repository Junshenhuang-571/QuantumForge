use quantumforge::qasm::parse_qasm;
use std::fs;

#[test]
fn parse_mqt_ghz() {
    let qasm = fs::read_to_string("tests/ghz_mqt.qasm").unwrap();
    let circuit = parse_qasm(&qasm).unwrap();
    println!("Gates: {}", circuit.operations.len());
    let sv = quantumforge::StateVector::zero(4).unwrap();
    let sv = circuit.run(sv).unwrap();
    let norm: f64 = sv.amplitudes().iter().map(|a| a.norm_sqr()).sum();
    println!("Norm: {norm}");
    assert!((norm - 1.0).abs() < 1e-10);
}

const HEADER: &str = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\n";

/// `;` terminates a statement in OpenQASM, not a line, so several statements may
/// share a physical line. Only the first used to be parsed and the rest were
/// silently dropped, while the CLI still reported success.
#[test]
fn statements_sharing_a_line_are_all_parsed() {
    let shared = format!("{HEADER}qreg q[2];\nh q[0];cx q[0],q[1];x q[1];\n");
    let circuit = parse_qasm(&shared).expect("parses");
    assert_eq!(
        circuit.operations().len(),
        3,
        "all three gates on the line must be parsed"
    );
}

#[test]
fn shared_line_matches_one_statement_per_line() {
    let shared = format!("{HEADER}qreg q[2];\nh q[0];cx q[0],q[1];x q[1];\n");
    let split = format!("{HEADER}qreg q[2];\nh q[0];\ncx q[0],q[1];\nx q[1];\n");
    let shared_circuit = parse_qasm(&shared).expect("parses");
    let split_circuit = parse_qasm(&split).expect("parses");
    assert_eq!(
        shared_circuit.to_json().expect("serializes"),
        split_circuit.to_json().expect("serializes")
    );

    // And the shared-line circuit must actually compute the intended unitary.
    let initial = quantumforge::StateVector::zero(2).unwrap();
    let state = shared_circuit.run(initial).expect("runs");
    let probabilities: Vec<f64> = state.probabilities();
    assert!(
        (probabilities[1] - 0.5).abs() < 1e-9 && (probabilities[2] - 0.5).abs() < 1e-9,
        "expected |01> and |10> at 50% each, got {probabilities:?}"
    );
}

#[test]
fn trailing_comment_after_a_shared_statement_is_ignored() {
    let qasm = format!("{HEADER}qreg q[2];\nh q[0]; cx q[0],q[1]; // entangle\n");
    let circuit = parse_qasm(&qasm).expect("parses");
    assert_eq!(circuit.operations().len(), 2);
}

/// A `gate` definition opens a brace, so its body must not be treated as a list
/// of top-level statements. The documented form spans several lines.
#[test]
fn multiline_gate_definition_is_left_intact() {
    let qasm = format!("{HEADER}qreg q[1];\ngate mygate a {{\n  x a;\n  h a;\n}}\nmygate q[0];\n");
    let circuit = parse_qasm(&qasm).expect("parses");
    assert_eq!(
        circuit.operations().len(),
        2,
        "the body must expand to X then H"
    );
}

#[test]
fn general_u3_uses_the_qiskit_gate_order() {
    // Qiskit U(theta, phi, lambda) = Rz(phi) Ry(theta) Rz(lambda) as a matrix,
    // so the circuit must apply Rz(lambda) FIRST. For theta=pi/4,
    // phi=-pi/2, lambda=0 the |0> input maps to cos(pi/8)|0> - i sin(pi/8)|1>.
    let circuit = quantumforge::qasm::parse_qasm(
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\nu3(pi/4,-pi/2,0) q[0];",
    )
    .expect("parses u3");
    let state = circuit
        .run(quantumforge::StateVector::zero(1).unwrap())
        .unwrap();
    let amplitudes = state.amplitudes();
    let cos = (std::f64::consts::PI / 8.0).cos();
    let sin = (std::f64::consts::PI / 8.0).sin();
    let magnitude = amplitudes[0].norm_sqr().sqrt();
    let phase =
        quantumforge::Complex64::new(amplitudes[0].re / magnitude, amplitudes[0].im / magnitude);
    let normalized = [amplitudes[0] * phase.conj(), amplitudes[1] * phase.conj()];
    assert!(
        (normalized[0].re - cos).abs() < 1e-12 && normalized[0].im.abs() < 1e-12,
        "|0> amplitude {:?}",
        normalized[0]
    );
    assert!(
        normalized[1].re.abs() < 1e-12 && (normalized[1].im + sin).abs() < 1e-12,
        "|1> amplitude {:?}",
        normalized[1]
    );
}

#[test]
fn general_u2_uses_the_qiskit_gate_order() {
    // U2(phi, lambda) = Rz(phi) Ry(pi/2) Rz(lambda) as a matrix.
    let circuit = quantumforge::qasm::parse_qasm(
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[1];\nu2(pi/2,0) q[0];",
    )
    .expect("parses u2");
    let state = circuit
        .run(quantumforge::StateVector::zero(1).unwrap())
        .unwrap();
    let amplitudes = state.amplitudes();
    let s = std::f64::consts::FRAC_1_SQRT_2;
    let magnitude = amplitudes[0].norm_sqr().sqrt();
    let phase =
        quantumforge::Complex64::new(amplitudes[0].re / magnitude, amplitudes[0].im / magnitude);
    let normalized = [amplitudes[0] * phase.conj(), amplitudes[1] * phase.conj()];
    assert!(
        (normalized[0].re - s).abs() < 1e-12,
        "|0> {:?}",
        normalized[0]
    );
    assert!(
        (normalized[1].im - s).abs() < 1e-12,
        "|1> {:?}",
        normalized[1]
    );
}

#[test]
fn optimizer_fuses_reversed_neighboring_rzz_terms() {
    let source = "OPENQASM 2.0;\nqreg q[2];\nrzz(0.2) q[0],q[1];\nrzz(0.3) q[1],q[0];";
    let original = quantumforge::qasm::parse_qasm_ir(source).expect("valid RZZ source");
    let optimized = quantumforge::compiler::compile_qasm2(source)
        .expect("compiles RZZ source")
        .ir()
        .clone();

    assert_eq!(original.operations().len(), 6);
    assert_eq!(optimized.operations().len(), 3);
    assert!(matches!(
        optimized.operations(),
        [
            quantumforge::quantum_ir::IrOperation::Cnot { control, target },
            quantumforge::quantum_ir::IrOperation::Gate {
                gate: quantumforge::Gate::Rz(angle),
                target: rotation_target,
            },
            quantumforge::quantum_ir::IrOperation::Cnot {
                control: final_control,
                target: final_target,
            },
        ] if control.index() == 0
            && target.index() == 1
            && rotation_target.index() == 1
            && (angle - 0.5).abs() < 1e-12
            && final_control == control
            && final_target == target
    ));
    assert!(
        quantumforge::optimizer::verify_unitary_equivalent(
            &original.to_circuit(),
            &optimized.to_circuit(),
            original.num_qubits(),
            1e-10,
        )
        .expect("equivalence check succeeds")
        .equivalent
    );
}
