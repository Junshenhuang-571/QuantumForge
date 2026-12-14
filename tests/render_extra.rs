//! Rendering-path coverage for `Circuit::to_svg` and qubit accounting.
//!
//! The SVG exporter is only reachable from the Python bindings in production
//! code, so its branches are exercised here directly to keep the renderer from
//! rotting silently.

use quantumforge::Circuit;
use quantumforge::qasm::parse_qasm;

#[test]
fn empty_circuit_renders_placeholder() {
    let circuit = Circuit::default();
    let svg = circuit.to_svg();
    assert!(svg.contains("<svg"));
    assert!(svg.contains("empty circuit"));
}

#[test]
fn gate_cnot_and_measurement_render() {
    let circuit = parse_qasm(
        "OPENQASM 2.0;\n\
         qreg q[3];\n\
         creg c[3];\n\
         h q[0];\n\
         cx q[0], q[2];\n\
         measure q[1] -> c[1];\n",
    )
    .expect("circuit parses");
    let svg = circuit.to_svg();
    assert!(svg.starts_with("<svg"));
    assert!(svg.trim_end().ends_with("</svg>"));
    assert!(svg.contains("q0"));
    assert!(svg.contains("q2"));
    assert!(svg.contains("<circle"));
    assert!(svg.contains("<rect"));
}

#[test]
fn multi_operation_circuit_reports_width() {
    let circuit = parse_qasm(
        "OPENQASM 2.0;\n\
         qreg q[2];\n\
         creg c[2];\n\
         x q[0];\n\
         cz q[0], q[1];\n\
         swap q[0], q[1];\n\
         measure q[0] -> c[0];\n\
         measure q[1] -> c[1];\n",
    )
    .expect("circuit parses");
    assert_eq!(circuit.num_qubits(), 2);
    let svg = circuit.to_svg();
    assert!(svg.contains("width=\""));
    assert!(svg.contains("q1"));
}
