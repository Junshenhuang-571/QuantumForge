//! Quality regression check for the default compiler pipeline on repository
//! QFT and Grover circuits. Run with `cargo test --test compiler_benchmarks --
//! --nocapture` to see the report.

use quantumforge::compiler::{CompileOptions, compile_qasm2, compile_qasm2_with_options};
use quantumforge::{Circuit, CircuitOp};

fn count_cnots(circuit: &Circuit) -> usize {
    circuit
        .operations()
        .iter()
        .filter(|operation| matches!(operation, CircuitOp::Cnot { .. }))
        .count()
}

#[test]
fn default_compiler_pipeline_reports_and_bounds_qft_and_grover_quality() {
    // name, source, maximum optimized operations, maximum optimized CNOTs
    let benchmarks = [
        ("qft_4", include_str!("mqt_circuits/qft_4.qasm"), 37, 18),
        ("qft_8", include_str!("mqt_circuits/qft_8.qasm"), 139, 68),
        (
            "grover_4",
            include_str!("mqt_circuits/grover_4.qasm"),
            146,
            52,
        ),
        (
            "grover_8",
            include_str!("mqt_circuits/grover_8.qasm"),
            4739,
            1792,
        ),
    ];

    println!("{:<10} {:>14} {:>14}", "circuit", "operations", "CNOTs");
    for (name, source, max_operations, max_cnots) in benchmarks {
        let before = compile_qasm2_with_options(source, CompileOptions::unoptimized()).unwrap();
        let after = compile_qasm2(source).unwrap();
        let before_circuit = before.ir().to_circuit();
        let after_circuit = after.ir().to_circuit();
        let before_operations = before_circuit.operations().len();
        let after_operations = after_circuit.operations().len();
        let before_cnots = count_cnots(&before_circuit);
        let after_cnots = count_cnots(&after_circuit);

        println!(
            "{name:<10} {before_operations:5} -> {after_operations:<5} {before_cnots:5} -> {after_cnots:<5}"
        );
        assert!(
            after.optimization().is_some(),
            "{name}: default compile must run optimization"
        );
        assert!(
            after_operations <= before_operations,
            "{name}: operations grew from {before_operations} to {after_operations}"
        );
        assert!(
            after_cnots <= before_cnots,
            "{name}: CNOTs grew from {before_cnots} to {after_cnots}"
        );
        assert!(
            after_operations <= max_operations,
            "{name}: optimized operations {after_operations} exceed limit {max_operations} (before {before_operations})"
        );
        assert!(
            after_cnots <= max_cnots,
            "{name}: optimized CNOTs {after_cnots} exceed limit {max_cnots} (before {before_cnots})"
        );
    }
}
