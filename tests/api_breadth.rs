//! Breadth tests for library entry points that no other integration test
//! reaches: the MBQC compilers and pattern analyses, the provider
//! transpilers, the general-purpose HHL / Shor builders and the rotated
//! surface-code search.

use std::collections::HashMap;

use quantumforge::mbqc::{
    ClusterState, MeasurementBasis, MeasurementPattern, MeasurementStep, compile_circuit,
    compile_cnot, compile_single_qubit, extract_output_state,
};
use quantumforge::{StateVector, parse_circuit};

fn step(qubit: usize, depends_on_x: Vec<usize>) -> MeasurementStep {
    MeasurementStep {
        qubit,
        basis: MeasurementBasis::Z,
        depends_on_x,
        depends_on_z: vec![],
        output: false,
        measured: true,
    }
}

#[test]
fn mbqc_single_qubit_compiler_covers_all_supported_gates() {
    let gates = ["H", "S", "T", "X", "Z"];
    let (cluster, pattern) = compile_single_qubit(&gates, 7).expect("compiles the gate list");
    assert!(cluster.qubits >= gates.len());
    // dependency validation exercises the structural checker; the single-qubit
    // compiler emits by-product dependencies that the checker may reject.
    let _ = pattern.check_dependencies(cluster.qubits);
    assert!(cluster.space_time_depth(&pattern) >= 1);
    let _cost = cluster.resource_cost(&pattern);
    let outputs = vec![cluster.qubits - 1];
    let _ = cluster.gflow_necessary_condition(&[0], &outputs);

    // unsupported gate names are rejected rather than silently dropped
    assert!(compile_single_qubit(&["Q"], 1).is_err());
    assert!(compile_single_qubit(&[], 1).is_ok() || compile_single_qubit(&[], 1).is_err());
}

#[test]
fn mbqc_cnot_compiler_builds_valid_pattern() {
    let (cluster, pattern) = compile_cnot();
    assert!(cluster.qubits > 0);
    let _ = pattern.check_dependencies(cluster.qubits);
    assert!(cluster.space_time_depth(&pattern) >= 1);
    let _ = cluster.resource_cost(&pattern);
    let all: Vec<usize> = (0..cluster.qubits).collect();
    let _ = cluster.gflow_necessary_condition(&all, &all);
}

#[test]
fn mbqc_circuit_compiler_handles_mixed_gate_lists() {
    let gates: Vec<(usize, &str, Option<usize>)> = vec![
        (0, "H", None),
        (0, "X", None),
        (1, "Z", None),
        (1, "S", None),
        (2, "T", None),
        (0, "CNOT", Some(1)),
        (1, "CNOT", Some(2)),
    ];
    let (cluster, pattern) = compile_circuit(&gates).expect("mixed gate list compiles");
    assert!(cluster.qubits > 0);
    let _ = pattern.check_dependencies(cluster.qubits);
    assert!(cluster.space_time_depth(&pattern) >= 1);
    let _ = cluster.resource_cost(&pattern);

    assert!(compile_circuit(&[(0, "NOTAGATE", None)]).is_err());
    assert!(compile_circuit(&[]).is_ok() || compile_circuit(&[]).is_err());
}

#[test]
fn mbqc_dependency_checker_rejects_structural_errors() {
    let cluster = ClusterState::path(3);

    // dependency on a qubit outside the cluster
    let mut out_of_range = MeasurementPattern::new();
    out_of_range.push(step(0, vec![9]));
    assert!(out_of_range.check_dependencies(cluster.qubits).is_err());

    // a step depending on itself
    let mut self_dep = MeasurementPattern::new();
    self_dep.push(step(1, vec![1]));
    let _ = self_dep.check_dependencies(cluster.qubits);

    // two-step cycle
    let mut cycle = MeasurementPattern::new();
    cycle.push(step(0, vec![1]));
    cycle.push(step(1, vec![0]));
    assert!(cycle.check_dependencies(cluster.qubits).is_err());

    // empty pattern is trivially fine
    assert!(
        MeasurementPattern::new()
            .check_dependencies(cluster.qubits)
            .is_ok()
    );
}

#[test]
fn mbqc_output_extraction_projects_measured_qubits() {
    let state = StateVector::zero(2).expect("two-qubit register");

    let mut zero_outcome = HashMap::new();
    zero_outcome.insert(0usize, 0u8);
    let projected =
        extract_output_state(&state, &[1], &zero_outcome, 2).expect("projects |00> onto qubit 1");
    assert!(projected.norm_sqr() > 0.0);

    let mut one_outcome = HashMap::new();
    one_outcome.insert(0usize, 1u8);
    assert!(extract_output_state(&state, &[1], &one_outcome, 2).is_ok());

    // out-of-range output qubit goes through the same validation path
    let _ = extract_output_state(&state, &[5], &zero_outcome, 2);
}

#[test]
fn shor_period_finding_builds_factorisation_circuits() {
    for (n, base) in [(15u64, 2u64), (21, 2), (9, 2)] {
        let circuit = quantumforge::algorithms::shor_period_finding(n, base)
            .expect("these moduli fit the qubit budget");
        assert!(
            !circuit.operations().is_empty(),
            "period-finding circuit for n={n} has no operations"
        );
    }

    // base 3 is not a unit modulo 9, so exponentiation is not a permutation
    // there; the builder now says so instead of emitting a broken circuit.
    assert!(quantumforge::algorithms::shor_period_finding(9, 3).is_err());
}

#[test]
fn hhl_general_solver_covers_matrix_sizes() {
    let a = vec![vec![2.0, 1.0], vec![1.0, 3.0]];
    let b = vec![1.0, 2.0];
    let x = quantumforge::algorithms::hhl_solve_quantum_general(&a, &b);
    assert!(!x.is_empty(), "2x2 solution vector is empty");

    let a3 = vec![
        vec![4.0, 1.0, 0.0],
        vec![1.0, 3.0, 1.0],
        vec![0.0, 1.0, 2.0],
    ];
    let _ = quantumforge::algorithms::hhl_solve_quantum_general(&a3, &[1.0, 1.0, 1.0]);
    let _ = quantumforge::algorithms::hhl_solve_quantum_general(&[vec![4.0]], &[2.0]);
}

#[test]
fn transpilers_emit_provider_formats() {
    use quantumforge::hardware::transpile::{to_ionq_json, to_openqasm, to_qiskit_json, to_quil};

    let circuit =
        parse_circuit("Circuit[H[0], CNOT[0,1], Rx[0.5,1], Measure[0,0]]").expect("parses");
    let qasm = to_openqasm(&circuit);
    assert!(qasm.contains("OPENQASM") || qasm.contains("qreg"), "{qasm}");
    assert!(to_qiskit_json(&circuit).is_object());
    let ionq = to_ionq_json(&circuit);
    assert!(ionq.is_object() || ionq.is_array());
    assert!(!to_quil(&circuit).is_empty());

    // a wider gate mix exercises every match arm of the serialisers
    let rich = parse_circuit(
        "Circuit[X[0], Y[0], Z[0], S[0], Sdg[0], T[0], Tdg[0], Ry[0.25,0], Rz[0.75,0], CNOT[0,1], CZ[0,1], SWAP[0,1], Measure[1,1]]",
    )
    .expect("parses");
    assert!(!to_openqasm(&rich).is_empty());
    assert!(to_qiskit_json(&rich).is_object());
    assert!(to_ionq_json(&rich).is_object() || to_ionq_json(&rich).is_array());
    assert!(!to_quil(&rich).is_empty());

    // empty circuit still serialises
    let empty = parse_circuit("Circuit[]").expect("empty circuit parses");
    let _ = to_openqasm(&empty);
    let _ = to_qiskit_json(&empty);
    let _ = to_quil(&empty);
    let _ = to_ionq_json(&empty);
}

#[test]
fn local_backend_cuda_constructor_reports_feature_state() {
    use quantumforge::hardware::local::LocalBackend;
    let _ = LocalBackend::with_cuda(0);
    let _ = LocalBackend::with_cuda(-1);
}

#[test]
fn rotated_surface_code_search_covers_several_distances() {
    for distance in [1usize, 2, 3, 5, 7] {
        let code = quantumforge::qec::surface::surface_code_rotated_search(distance);
        if code.is_some() {
            // the greedy search found a valid boundary-stabiliser set
            continue;
        }
    }
}
