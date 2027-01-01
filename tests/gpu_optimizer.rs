#![cfg(feature = "gpu")]
//! Local GPU checks for the `gpu_optimizer` module.
//!
//! These tests require the `gpu` feature and an NVIDIA driver. CI does not
//! compile the `gpu` feature, so run this file explicitly:
//! `cargo test --features gpu --test gpu_optimizer`.

use quantumforge::gpu_optimizer::{gpu_commutation_cancellation, optimize_circuit_gpu};
use quantumforge::optimizer::{
    OptimizeConfig, count_two_qubit, optimize_circuit, verify_unitary_equivalent,
};
use quantumforge::{Circuit, CircuitOp, Gate, SmallRng};

fn assert_equivalent(before: &Circuit, after: &Circuit, qubits: usize) {
    let check = verify_unitary_equivalent(before, after, qubits, 1e-9).unwrap();
    assert!(
        check.equivalent,
        "GPU optimization changed the unitary: max error {}",
        check.max_amplitude_error
    );
}

#[test]
fn cancels_commuting_inverse_pairs_and_blocks_at_barriers() {
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.push(Gate::X, 1);
    circuit.push(Gate::H, 0);
    circuit.push(Gate::Rz(0.3), 2);
    circuit.push(Gate::Y, 1);
    circuit.push(Gate::Rz(-0.3), 2);
    let (optimized, cancellations) = gpu_commutation_cancellation(&circuit, 16).unwrap();
    assert_eq!(cancellations, 2);
    assert_eq!(
        optimized.operations(),
        &[
            CircuitOp::SingleQubit {
                gate: Gate::X,
                target: 1
            },
            CircuitOp::SingleQubit {
                gate: Gate::Y,
                target: 1
            },
        ]
    );
    assert_equivalent(&circuit, &optimized, 3);

    let mut barrier = Circuit::new();
    barrier.push(Gate::H, 0);
    barrier.measure(0, 0);
    barrier.push(Gate::H, 0);
    let (kept, cancellations) = gpu_commutation_cancellation(&barrier, 8).unwrap();
    assert_eq!(cancellations, 0);
    assert_eq!(kept.operations().len(), 3);

    let mut cnot_barrier = Circuit::new();
    cnot_barrier.push(Gate::H, 0);
    cnot_barrier.cnot(0, 1);
    cnot_barrier.push(Gate::H, 0);
    let (kept, cancellations) = gpu_commutation_cancellation(&cnot_barrier, 8).unwrap();
    assert_eq!(cancellations, 0, "H on a CNOT control does not commute");
    assert_eq!(kept.operations().len(), 3);
}

#[test]
fn cancels_two_qubit_gates_on_symmetric_operands() {
    let mut circuit = Circuit::new();
    circuit.cz(0, 1);
    circuit.push(Gate::X, 2);
    circuit.cz(1, 0);
    circuit.cnot(0, 1);
    circuit.cnot(0, 1);
    let (optimized, cancellations) = gpu_commutation_cancellation(&circuit, 16).unwrap();
    assert_eq!(cancellations, 2);
    assert_eq!(
        optimized.operations(),
        &[CircuitOp::SingleQubit {
            gate: Gate::X,
            target: 2
        }]
    );
    assert_equivalent(&circuit, &optimized, 3);
}

#[test]
fn gpu_pipeline_keeps_toffoli_unitary_and_never_adds_cnots() {
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.toffoli(0, 1, 2).unwrap();
    circuit.push(Gate::Rz(0.4), 3);
    circuit.push(Gate::H, 0);
    circuit.push(Gate::Rz(2.0 * std::f64::consts::PI - 0.4), 3);
    circuit.cnot(0, 1);
    circuit.cz(2, 3);
    circuit.cnot(0, 1);

    let before = circuit.clone();
    let before_cnots = count_two_qubit(&circuit);
    let result = optimize_circuit_gpu(&mut circuit, &OptimizeConfig::all()).unwrap();
    assert!(
        result.gpu_cancellations > 0,
        "expected the GPU pass to cancel pairs"
    );
    assert!(circuit.operations().len() <= before.operations().len());
    assert!(count_two_qubit(&circuit) <= before_cnots);
    assert_equivalent(&before, &circuit, 4);
}

#[test]
fn optimize_circuit_runs_gpu_pass_automatically_when_feature_is_on() {
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.toffoli(0, 1, 2).unwrap();
    circuit.push(Gate::Rz(0.4), 3);
    circuit.push(Gate::H, 0);
    circuit.push(Gate::Rz(2.0 * std::f64::consts::PI - 0.4), 3);
    circuit.cnot(0, 1);
    circuit.cz(2, 3);
    circuit.cnot(0, 1);

    let mut automatic = circuit.clone();
    let automatic_stats = optimize_circuit(&mut automatic, &OptimizeConfig::all());
    let mut explicit = circuit.clone();
    let explicit_result = optimize_circuit_gpu(&mut explicit, &OptimizeConfig::all()).unwrap();
    assert!(
        explicit_result.gpu_cancellations > 0,
        "expected the GPU pass to cancel pairs"
    );
    assert_eq!(automatic.operations(), explicit.operations());
    assert_eq!(
        automatic_stats.original_ops,
        explicit_result.optimization.original_ops
    );
    assert_eq!(
        automatic_stats.optimized_ops,
        explicit_result.optimization.optimized_ops
    );
    assert_eq!(
        automatic_stats.optimized_two_qubit,
        explicit_result.optimization.optimized_two_qubit
    );
    assert_eq!(
        automatic_stats.optimized_depth,
        explicit_result.optimization.optimized_depth
    );
    assert_eq!(
        automatic_stats.cancellations,
        explicit_result.optimization.cancellations
    );
    assert_eq!(
        automatic_stats.fusions,
        explicit_result.optimization.fusions
    );
    assert_eq!(
        automatic_stats.identities_removed,
        explicit_result.optimization.identities_removed
    );
}

#[test]
fn gpu_pipeline_matches_equivalence_on_seeded_random_circuits() {
    let mut rng = SmallRng::seeded(2027);
    for trial in 0..4 {
        let qubits = 4 + trial;
        let mut circuit = Circuit::new();
        for _ in 0..80 {
            let choice = rng.next_u64() % 8;
            let first = (rng.next_u64() as usize) % qubits;
            let second = (rng.next_u64() as usize) % qubits;
            match choice {
                0 => circuit.push(Gate::H, first),
                1 => circuit.push(
                    Gate::Rz((rng.next_u64() as f64 / u64::MAX as f64) * 6.0),
                    first,
                ),
                2 => circuit.push(Gate::X, first),
                3 if first != second => circuit.cnot(first, second),
                4 if first != second => circuit.cz(first, second),
                5 if first != second => circuit.swap(first, second),
                6 => circuit.push(Gate::T, first),
                _ => circuit.push(Gate::Tdg, first),
            }
        }
        let before = circuit.clone();
        optimize_circuit_gpu(&mut circuit, &OptimizeConfig::all()).unwrap();
        assert!(circuit.operations().len() <= before.operations().len());
        assert_equivalent(&before, &circuit, qubits);
    }
}
