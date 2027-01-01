//! Tests for the verified resynthesis passes and their compiler integration.

use quantumforge::optimizer::{
    OptimizeConfig, count_two_qubit, optimize_circuit, optimize_quantum_ir,
    verify_unitary_equivalent,
};
use quantumforge::qasm::parse_qasm;
use quantumforge::quantum_ir::{IrOperation, QuantumIr, QuantumIrBuilder};
use quantumforge::resynthesis::{
    fuse_single_qubit_blocks, optimize_phase_polynomials, resynthesize_circuit, resynthesize_ir,
};
use quantumforge::{Circuit, CircuitOp, Gate, NoiseChannel};

fn single(gate: Gate, target: usize) -> CircuitOp {
    CircuitOp::SingleQubit { gate, target }
}

fn cnot(control: usize, target: usize) -> CircuitOp {
    CircuitOp::Cnot { control, target }
}

fn rz(theta: f64, target: usize) -> CircuitOp {
    single(Gate::Rz(theta), target)
}

fn circuit_from(operations: Vec<CircuitOp>) -> Circuit {
    let mut circuit = Circuit::new();
    circuit.operations = operations;
    circuit
}

fn equivalent(first: &Circuit, second: &Circuit, qubits: usize) {
    let check = verify_unitary_equivalent(first, second, qubits, 1e-9).unwrap();
    assert!(check.equivalent, "circuits differ: {check:?}");
}

fn count_cnot(operations: &[CircuitOp]) -> usize {
    operations
        .iter()
        .filter(|operation| matches!(operation, CircuitOp::Cnot { .. }))
        .count()
}

#[test]
fn zyz_block_synthesis_replaces_long_single_qubit_runs() {
    let operations = vec![
        single(Gate::H, 0),
        single(Gate::T, 0),
        single(Gate::S, 0),
        single(Gate::Rx(0.4), 0),
        single(Gate::H, 0),
        single(Gate::Y, 0),
    ];
    let original = circuit_from(operations.clone());
    let (rewritten, rewrites) = fuse_single_qubit_blocks(&operations);
    assert_eq!(rewrites, 1);
    assert!(
        rewritten.len() <= 3,
        "expected at most 3 rotations, got {}",
        rewritten.len()
    );
    assert!(rewritten.len() < operations.len());
    equivalent(&original, &circuit_from(rewritten), 1);
}

#[test]
fn zyz_block_synthesis_keeps_short_runs_unchanged_and_removes_identities() {
    // Two rotations are already within the three-rotation budget, so the block
    // is kept as written.
    let operations = vec![single(Gate::H, 0), single(Gate::S, 0)];
    let (rewritten, rewrites) = fuse_single_qubit_blocks(&operations);
    assert_eq!(rewrites, 0);
    assert_eq!(rewritten, operations);

    // H followed by H is the identity up to phase, so ZYZ synthesis removes it.
    let cancelling = vec![single(Gate::H, 0), single(Gate::H, 0)];
    let original = circuit_from(cancelling.clone());
    let (rewritten, rewrites) = fuse_single_qubit_blocks(&cancelling);
    assert_eq!(rewrites, 1);
    assert!(rewritten.is_empty());
    equivalent(&original, &circuit_from(rewritten), 1);
}

#[test]
fn phase_polynomials_fold_equal_parities_and_restore_the_linear_map() {
    let operations = vec![
        cnot(0, 1),
        rz(0.2, 1),
        cnot(0, 1),
        rz(0.5, 1),
        cnot(0, 1),
        rz(0.3, 1),
        cnot(0, 1),
    ];
    let original = circuit_from(operations.clone());
    let (rewritten, rewrites) = optimize_phase_polynomials(&operations);
    assert_eq!(rewrites, 1);
    assert!(rewritten.len() < operations.len());
    assert!(
        rewritten.len() <= 4,
        "expected ≤ 4 operations, got {}",
        rewritten.len()
    );
    equivalent(&original, &circuit_from(rewritten), 2);
}

#[test]
fn phase_polynomials_preserve_a_nontrivial_linear_map() {
    // The same folded parities, but the run ends in a CNOT (final map is not
    // the identity).
    let operations = vec![
        cnot(0, 1),
        rz(0.2, 1),
        cnot(0, 1),
        rz(0.5, 1),
        cnot(0, 1),
        rz(0.3, 1),
    ];
    let original = circuit_from(operations.clone());
    let (rewritten, rewrites) = optimize_phase_polynomials(&operations);
    assert_eq!(rewrites, 1);
    assert!(rewritten.len() < operations.len());
    equivalent(&original, &circuit_from(rewritten), 2);
}

#[test]
fn phase_polynomial_pass_handles_zero_sum_terms_and_three_qubits() {
    let operations = vec![
        cnot(0, 2),
        cnot(2, 1),
        rz(0.6, 1),
        cnot(0, 2),
        rz(-0.6, 1),
        rz(0.25, 2),
    ];
    let original = circuit_from(operations.clone());
    let (rewritten, rewrites) = optimize_phase_polynomials(&operations);
    assert!(rewrites <= 1);
    assert!(rewritten.len() <= operations.len());
    equivalent(&original, &circuit_from(rewritten), 3);
}

#[test]
fn resynthesis_fixed_point_is_idempotent_and_reduces_operations() {
    let operations = vec![
        single(Gate::H, 0),
        single(Gate::T, 0),
        single(Gate::S, 0),
        single(Gate::H, 1),
        single(Gate::Rz(0.4), 0),
        cnot(0, 1),
        cnot(0, 1),
        cnot(0, 1),
        rz(0.2, 1),
        cnot(0, 1),
        cnot(0, 1),
    ];
    let original = circuit_from(operations);
    let (first, stats) = resynthesize_circuit(&original);
    assert!(stats.operations_after < stats.operations_before);
    assert!(stats.total_rewrites() > 0);
    equivalent(&original, &first, 2);

    let (second, second_stats) = resynthesize_circuit(&first);
    assert_eq!(second.operations(), first.operations());
    assert_eq!(second_stats.total_rewrites(), 0);
}

#[test]
fn typed_ir_resynthesis_preserves_widths_and_nonunitary_operations() {
    let mut builder = QuantumIrBuilder::new(3, 2);
    builder
        .cnot(0, 1)
        .cnot(1, 0)
        .cnot(0, 1)
        .cnot(0, 1)
        .cnot(1, 0)
        .cnot(0, 1)
        .gate(Gate::H, 2)
        .gate(Gate::T, 2)
        .gate(Gate::S, 2)
        .measure(2, 1)
        .channel(NoiseChannel::Depolarizing { probability: 0.05 }, 0)
        .conditional_gate(1, 1, Gate::X, 0);
    let ir = builder.build().unwrap();

    let (optimized, stats) = resynthesize_ir(&ir).unwrap();
    assert_eq!(stats.phase_polynomials, 1);
    assert_eq!(optimized.num_qubits(), 3);
    assert_eq!(optimized.num_classical_bits(), 2);
    assert!(optimized.operations().iter().any(|op| matches!(
        op,
        IrOperation::Measure {
            target,
            ..
        } if target.index() == 2
    )));
    assert!(
        optimized
            .operations()
            .iter()
            .any(|op| matches!(op, IrOperation::Channel { .. }))
    );
    assert!(
        optimized
            .operations()
            .iter()
            .any(|op| matches!(op, IrOperation::ConditionalGate { .. }))
    );
}

#[test]
fn compiler_pipeline_runs_resynthesis_passes_end_to_end() {
    let source = "\
OPENQASM 2.0;
qreg q[2];
h q[0];
t q[0];
s q[0];
h q[0];
t q[0];
s q[0];
cx q[0], q[1];
cx q[0], q[1];
cx q[0], q[1];
cx q[0], q[1];
cx q[0], q[1];
cx q[0], q[1];
rz(0.4) q[1];
rz(0.2) q[1];
";
    let unoptimized = quantumforge::compiler::compile_qasm2_with_options(
        source,
        quantumforge::compiler::CompileOptions::unoptimized(),
    )
    .unwrap();
    let optimized = quantumforge::compiler::compile_qasm2(source).unwrap();
    assert!(optimized.ir().operations().len() < unoptimized.ir().operations().len());
    let check = verify_unitary_equivalent(
        &unoptimized.ir().to_circuit(),
        &optimized.ir().to_circuit(),
        2,
        1e-9,
    )
    .unwrap();
    assert!(check.equivalent);
    let stats = optimized.optimization().unwrap();
    assert!(stats.single_qubit_blocks > 0 || stats.phase_polynomials > 0 || stats.fusions > 0);
}

#[test]
fn resynthesis_never_increases_cnot_count_on_qft() {
    let original = quantumforge::algorithms::qft_circuit(8);
    let (rewritten, stats) = resynthesize_circuit(&original);
    assert!(rewritten.operations().len() <= original.operations().len());
    assert!(count_cnot(rewritten.operations()) <= count_cnot(original.operations()));
    assert_eq!(stats.operations_after, rewritten.operations().len());
}

#[test]
fn resynthesis_does_not_add_cnots_to_mqt_benchmarks() {
    for source in [
        include_str!("mqt_circuits/qft_8.qasm"),
        include_str!("mqt_circuits/grover_8.qasm"),
    ] {
        let original = parse_qasm(source).expect("MQT circuit parses");
        let (rewritten, _) = resynthesize_circuit(&original);
        assert!(rewritten.operations().len() <= original.operations().len());
        assert!(count_cnot(rewritten.operations()) <= count_cnot(original.operations()));
    }
}

#[test]
fn full_optimizer_keeps_qft_and_grover_reductions_without_more_cnots() {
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
    for (name, source, max_operations, max_cnots) in benchmarks {
        let original = parse_qasm(source).expect("MQT circuit parses");
        let ir = QuantumIr::from_circuit(&original, original.num_qubits(), 0).unwrap();
        let (optimized_ir, stats) = optimize_quantum_ir(&ir).unwrap();
        let optimized = optimized_ir.to_circuit();
        let before_operations = original.operations().len();
        let after_operations = optimized.operations().len();
        let before_cnots = count_cnot(original.operations());
        let after_cnots = count_cnot(optimized.operations());

        assert!(
            after_cnots <= before_cnots,
            "{name}: CNOTs grew from {before_cnots} to {after_cnots}"
        );
        assert!(
            after_cnots <= max_cnots,
            "{name}: optimized CNOTs {after_cnots} exceed limit {max_cnots} (before {before_cnots})"
        );
        assert!(
            after_operations < before_operations,
            "{name}: operations did not drop from {before_operations}"
        );
        assert!(
            after_operations <= max_operations,
            "{name}: optimized operations {after_operations} exceed limit {max_operations} (before {before_operations})"
        );
        let rewrites = stats.identities_removed
            + stats.cancellations
            + stats.fusions
            + stats.single_qubit_blocks
            + stats.phase_polynomials;
        assert!(
            rewrites > 0,
            "{name}: full optimization reported no rewrites"
        );
    }
}

#[test]
fn legacy_full_optimizer_keeps_resynthesis_reduction_without_more_cnots_on_qft() {
    let original = quantumforge::algorithms::qft_circuit(8);
    let (resynthesized, _) = resynthesize_circuit(&original);
    let mut optimized = original.clone();
    let result = optimize_circuit(&mut optimized, &OptimizeConfig::all());
    assert!(optimized.operations().len() <= resynthesized.operations().len());
    assert!(count_cnot(optimized.operations()) <= count_cnot(original.operations()));
    assert!(result.optimized_two_qubit <= result.original_two_qubit);
    assert_eq!(result.optimized_ops, optimized.operations().len());
    assert!(count_two_qubit(&optimized) <= count_two_qubit(&original));
    let check = verify_unitary_equivalent(&original, &optimized, 8, 1e-9).unwrap();
    assert!(check.equivalent, "optimized QFT differs: {check:?}");
}

// ---------------------------------------------------------------------------
// Randomized and structured equivalence tests over 4-6 qubits
// ---------------------------------------------------------------------------

mod randomized {
    use super::*;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    const WIDTHS: [usize; 3] = [4, 5, 6];
    const SEEDS: u64 = 6;

    fn rng_for(suite: u64, qubits: usize, seed: u64) -> StdRng {
        let state = suite.wrapping_mul(1_000_003)
            ^ (qubits as u64).wrapping_mul(7_919)
            ^ seed.wrapping_mul(104_729);
        StdRng::seed_from_u64(state)
    }

    fn random_angle(rng: &mut StdRng) -> f64 {
        rng.gen_range(-std::f64::consts::PI..=std::f64::consts::PI)
    }

    fn random_single_qubit_gate(rng: &mut StdRng) -> Gate {
        match rng.gen_range(0..12) {
            0 => Gate::I,
            1 => Gate::X,
            2 => Gate::Y,
            3 => Gate::Z,
            4 => Gate::H,
            5 => Gate::S,
            6 => Gate::Sdg,
            7 => Gate::T,
            8 => Gate::Tdg,
            9 => Gate::Rx(random_angle(rng)),
            10 => Gate::Ry(random_angle(rng)),
            _ => Gate::Rz(random_angle(rng)),
        }
    }

    fn random_two_distinct(qubits: usize, rng: &mut StdRng) -> (usize, usize) {
        let first = rng.gen_range(0..qubits);
        let mut second = rng.gen_range(0..qubits - 1);
        if second >= first {
            second += 1;
        }
        (first, second)
    }

    /// Uniformly mixed unitary circuit over single-qubit gates, CNOT, CZ, and
    /// SWAP. It exercises every pass as a barrier and window boundary mix.
    fn random_unitary_circuit(qubits: usize, len: usize, rng: &mut StdRng) -> Vec<CircuitOp> {
        let mut operations = Vec::with_capacity(len);
        for _ in 0..len {
            let operation = match rng.gen_range(0..6) {
                0..=2 => single(random_single_qubit_gate(rng), rng.gen_range(0..qubits)),
                3 | 4 => {
                    let (control, target) = random_two_distinct(qubits, rng);
                    cnot(control, target)
                }
                _ => {
                    let (first, second) = random_two_distinct(qubits, rng);
                    if rng.gen_bool(0.5) {
                        CircuitOp::Cz { first, second }
                    } else {
                        CircuitOp::Swap { first, second }
                    }
                }
            };
            operations.push(operation);
        }
        operations
    }

    /// Runs of single-qubit gates, one run per chosen qubit.
    fn structured_single_qubit_blocks(qubits: usize, rng: &mut StdRng) -> Vec<CircuitOp> {
        let mut operations = Vec::new();
        for qubit in 0..qubits {
            if rng.gen_bool(0.8) {
                let count = rng.gen_range(2..=8);
                for _ in 0..count {
                    operations.push(single(random_single_qubit_gate(rng), qubit));
                }
            }
        }
        operations
    }

    /// A random CNOT network followed by its reverse, which is the identity
    /// because every CNOT is self-inverse.
    fn structured_cnot_identity(qubits: usize, len: usize, rng: &mut StdRng) -> Vec<CircuitOp> {
        let mut operations = Vec::with_capacity(2 * len);
        for _ in 0..len {
            let (control, target) = random_two_distinct(qubits, rng);
            operations.push(cnot(control, target));
        }
        for operation in operations.clone().iter().rev() {
            operations.push(operation.clone());
        }
        operations
    }

    /// CNOT/Rz windows separated by H barriers. Each window repeats the same
    /// parity with angles that fold, so the phase-polynomial pass must shorten
    /// it while the barrier stays in place.
    fn structured_phase_polynomial(
        qubits: usize,
        windows: usize,
        rng: &mut StdRng,
    ) -> Vec<CircuitOp> {
        let mut operations = Vec::new();
        for _ in 0..windows {
            let (control, target) = random_two_distinct(qubits, rng);
            operations.push(cnot(control, target));
            operations.push(rz(random_angle(rng), target));
            operations.push(cnot(control, target));
            operations.push(rz(random_angle(rng), target));
            operations.push(cnot(control, target));
            operations.push(rz(random_angle(rng), target));
            operations.push(cnot(control, target));
            let barrier = rng.gen_range(0..qubits);
            operations.push(single(Gate::H, barrier));
        }
        operations
    }

    /// Random CNOT/Rz circuits without barriers, including repeated parities.
    fn random_phase_polynomial_circuit(
        qubits: usize,
        len: usize,
        rng: &mut StdRng,
    ) -> Vec<CircuitOp> {
        let mut operations = Vec::with_capacity(len + 5);
        for _ in 0..len {
            if rng.gen_bool(0.5) {
                let (control, target) = random_two_distinct(qubits, rng);
                operations.push(cnot(control, target));
            } else {
                operations.push(rz(random_angle(rng), rng.gen_range(0..qubits)));
            }
        }
        let (control, target) = random_two_distinct(qubits, rng);
        operations.push(cnot(control, target));
        operations.push(rz(random_angle(rng), target));
        operations.push(cnot(control, target));
        operations.push(cnot(control, target));
        operations.push(rz(random_angle(rng), target));
        operations
    }

    /// Alternating layers of single-qubit gates and nearest-neighbor CNOTs,
    /// in the style of Hamiltonian simulation and QAOA circuits.
    fn structured_brickwork(qubits: usize, depth: usize, rng: &mut StdRng) -> Vec<CircuitOp> {
        let mut operations = Vec::new();
        for layer in 0..depth {
            for qubit in 0..qubits {
                if rng.gen_bool(0.7) {
                    operations.push(single(random_single_qubit_gate(rng), qubit));
                }
            }
            let mut qubit = layer % 2;
            while qubit + 1 < qubits {
                if rng.gen_bool(0.7) {
                    operations.push(cnot(qubit, qubit + 1));
                }
                qubit += 2;
            }
        }
        operations
    }

    /// Apply one resynthesis pass and check it against the original unitary on
    /// every computational-basis input, with no growth in operation count.
    fn check_pass<F>(
        qubits: usize,
        operations: Vec<CircuitOp>,
        pass: F,
        label: &str,
        context: &str,
    ) -> usize
    where
        F: FnOnce(&[CircuitOp]) -> (Vec<CircuitOp>, usize),
    {
        let original = circuit_from(operations.clone());
        let (rewritten_ops, rewrites) = pass(&operations);
        assert!(
            rewritten_ops.len() <= operations.len(),
            "{label} grew the circuit on {context}"
        );
        assert!(
            count_cnot(&rewritten_ops) <= count_cnot(&operations),
            "{label} increased the CNOT count on {context}"
        );
        let rewritten = circuit_from(rewritten_ops);
        let check = verify_unitary_equivalent(&original, &rewritten, qubits, 1e-9)
            .unwrap_or_else(|error| panic!("{label} check failed on {context}: {error}"));
        assert!(
            check.equivalent,
            "{label} changed the unitary on {context}: max amplitude error {}",
            check.max_amplitude_error
        );
        rewrites
    }

    fn check_full_pipeline(qubits: usize, operations: Vec<CircuitOp>, context: &str) {
        let original = circuit_from(operations);
        let (rewritten, stats) = resynthesize_circuit(&original);
        assert!(
            rewritten.operations().len() <= original.operations().len(),
            "resynthesis grew the circuit on {context}"
        );
        assert!(
            count_cnot(rewritten.operations()) <= count_cnot(original.operations()),
            "resynthesis increased the CNOT count on {context}"
        );
        let check = verify_unitary_equivalent(&original, &rewritten, qubits, 1e-9)
            .unwrap_or_else(|error| panic!("resynthesis check failed on {context}: {error}"));
        assert!(
            check.equivalent,
            "resynthesis changed the unitary on {context}: max amplitude error {} (stats {stats:?})",
            check.max_amplitude_error
        );

        // The typed-IR wrapper must preserve the same unitary.
        let ir = QuantumIr::from_circuit(&original, qubits, 0).unwrap();
        let (optimized_ir, _) = resynthesize_ir(&ir).unwrap();
        let check = verify_unitary_equivalent(&original, &optimized_ir.to_circuit(), qubits, 1e-9)
            .unwrap_or_else(|error| panic!("typed resynthesis check failed on {context}: {error}"));
        assert!(
            check.equivalent,
            "typed resynthesis changed the unitary on {context}: max amplitude error {}",
            check.max_amplitude_error
        );

        // Re-running the full pass must reach the same fixed point.
        let (again, again_stats) = resynthesize_circuit(&rewritten);
        assert_eq!(
            again.operations(),
            rewritten.operations(),
            "resynthesis is not idempotent on {context}"
        );
        assert_eq!(again_stats.total_rewrites(), 0);
    }

    #[test]
    fn randomized_zyz_block_pass_preserves_unitary() {
        let mut total_rewrites = 0;
        for qubits in WIDTHS {
            for seed in 0..SEEDS {
                let mut rng = rng_for(1, qubits, seed);
                let context = format!("zyz-blocks q={qubits} seed={seed}");
                let blocks = structured_single_qubit_blocks(qubits, &mut rng);
                total_rewrites += check_pass(
                    qubits,
                    blocks,
                    fuse_single_qubit_blocks,
                    "fuse_single_qubit_blocks",
                    &context,
                );
                let random = random_unitary_circuit(qubits, rng.gen_range(20..45), &mut rng);
                check_pass(
                    qubits,
                    random,
                    fuse_single_qubit_blocks,
                    "fuse_single_qubit_blocks",
                    &format!("random {context}"),
                );
            }
        }
        assert!(
            total_rewrites > 0,
            "randomized ZYZ cases never exercised a rewrite"
        );
    }

    #[test]
    fn randomized_phase_polynomial_pass_preserves_unitary() {
        let mut total_rewrites = 0;
        for qubits in WIDTHS {
            for seed in 0..SEEDS {
                let mut rng = rng_for(4, qubits, seed);
                let context = format!("phase-polynomials q={qubits} seed={seed}");
                let structured = structured_phase_polynomial(qubits, rng.gen_range(1..5), &mut rng);
                let rewrites = check_pass(
                    qubits,
                    structured,
                    optimize_phase_polynomials,
                    "optimize_phase_polynomials",
                    &context,
                );
                assert!(
                    rewrites >= 1,
                    "phase-polynomial fold missed its structured case on {context}"
                );
                total_rewrites += rewrites;

                let random =
                    random_phase_polynomial_circuit(qubits, rng.gen_range(15..45), &mut rng);
                check_pass(
                    qubits,
                    random,
                    optimize_phase_polynomials,
                    "optimize_phase_polynomials",
                    &format!("random {context}"),
                );
                let mixed = random_unitary_circuit(qubits, rng.gen_range(20..45), &mut rng);
                check_pass(
                    qubits,
                    mixed,
                    optimize_phase_polynomials,
                    "optimize_phase_polynomials",
                    &format!("mixed {context}"),
                );
            }
        }
        assert!(total_rewrites > 0);
    }

    #[test]
    fn randomized_full_resynthesis_and_typed_optimizer_preserve_unitary() {
        for qubits in WIDTHS {
            for seed in 0..SEEDS {
                let mut rng = rng_for(5, qubits, seed);
                let random = random_unitary_circuit(qubits, rng.gen_range(25..55), &mut rng);
                check_full_pipeline(qubits, random, &format!("random q={qubits} seed={seed}"));

                let brickwork = structured_brickwork(qubits, rng.gen_range(3..7), &mut rng);
                check_full_pipeline(
                    qubits,
                    brickwork,
                    &format!("brickwork q={qubits} seed={seed}"),
                );

                // Mixed structured circuit: blocks, CNOT identity, phase
                // windows, and random gates in one circuit.
                let mut mixed = Vec::new();
                mixed.extend(structured_single_qubit_blocks(qubits, &mut rng));
                mixed.extend(structured_cnot_identity(
                    qubits,
                    rng.gen_range(3..9),
                    &mut rng,
                ));
                mixed.extend(structured_phase_polynomial(
                    qubits,
                    rng.gen_range(1..3),
                    &mut rng,
                ));
                mixed.extend(random_unitary_circuit(qubits, 15, &mut rng));
                check_full_pipeline(qubits, mixed, &format!("mixed q={qubits} seed={seed}"));
            }
        }
    }

    #[test]
    fn randomized_typed_optimizer_preserves_unitary() {
        for qubits in WIDTHS {
            for seed in 0..SEEDS {
                let mut rng = rng_for(6, qubits, seed);
                let operations = if seed % 2 == 0 {
                    random_unitary_circuit(qubits, rng.gen_range(20..45), &mut rng)
                } else {
                    structured_brickwork(qubits, rng.gen_range(3..6), &mut rng)
                };
                let original = circuit_from(operations);
                let ir = QuantumIr::from_circuit(&original, qubits, 0).unwrap();
                let (optimized, _stats) = optimize_quantum_ir(&ir).unwrap();
                let check =
                    verify_unitary_equivalent(&original, &optimized.to_circuit(), qubits, 1e-9)
                        .unwrap_or_else(|error| {
                            panic!("typed optimizer check failed q={qubits} seed={seed}: {error}")
                        });
                assert!(
                    check.equivalent,
                    "typed optimizer changed the unitary q={qubits} seed={seed}: max error {}",
                    check.max_amplitude_error
                );
            }
        }
    }
}
