//! Tests for PSD repair, QNG and experiment provenance.

use quantumforge::experiment::ExperimentReport;
use quantumforge::qml::{
    PsdMethod, quantum_fisher_matrix, quantum_natural_gradient, stabilize_kernel_matrix,
};
use quantumforge::{ParameterizedCircuit, RotationAxis};

#[test]
fn psd_repair_removes_negative_eigenvalues() {
    let broken = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    let (clipped, minimum) = stabilize_kernel_matrix(&broken, PsdMethod::Clip).unwrap();
    assert!(minimum < 0.0, "input should be non-PSD: {minimum}");
    assert!((clipped[0][0] - 1.5).abs() < 1e-8, "{clipped:?}");
    assert!((clipped[0][1] - 1.5).abs() < 1e-8, "{clipped:?}");

    let (shifted, minimum) = stabilize_kernel_matrix(&broken, PsdMethod::Shift).unwrap();
    assert!(minimum < 0.0);
    assert!((shifted[0][0] - 2.0).abs() < 1e-8, "{shifted:?}");
    assert!((shifted[0][1] - 2.0).abs() < 1e-8, "{shifted:?}");
}

#[test]
fn psd_repair_symmetrizes_and_rejects_bad_shapes() {
    let asymmetric = vec![vec![1.0, 2.0], vec![4.0, 1.0]];
    let (repaired, _) = stabilize_kernel_matrix(&asymmetric, PsdMethod::Clip).unwrap();
    assert!((repaired[0][1] - 2.0).abs() < 1e-8, "{repaired:?}");
    assert!((repaired[1][0] - 2.0).abs() < 1e-8, "{repaired:?}");
    assert!(stabilize_kernel_matrix(&[vec![1.0, 2.0]], PsdMethod::Clip).is_err());
}

#[test]
fn qfim_of_single_ry_is_one() {
    let mut circuit = ParameterizedCircuit::new(1);
    circuit.rotation(RotationAxis::Y, 0, 0);
    let fisher = quantum_fisher_matrix(&circuit, &[0.4], &[], 1).unwrap();
    assert!((fisher[0][0] - 1.0).abs() < 1e-6, "{fisher:?}");
}

#[test]
fn quantum_natural_gradient_preconditions_each_parameter() {
    let fisher = vec![vec![2.0, 0.0], vec![0.0, 0.5]];
    let natural = quantum_natural_gradient(&fisher, &[1.0, 1.0], 0.0).unwrap();
    assert!((natural[0] - 0.5).abs() < 1e-12, "{natural:?}");
    assert!((natural[1] - 2.0).abs() < 1e-12, "{natural:?}");
    assert!(quantum_natural_gradient(&fisher, &[1.0], 0.0).is_err());
}

#[test]
fn experiment_report_serializes_provenance() {
    let report = ExperimentReport::new("qml-benchmark", "abc123")
        .with_sampling(42, 1024)
        .with_config("feature_map", "angle")
        .with_alpha(1e-6)
        .with_records(20)
        .finish();
    let json = report.to_json().unwrap();
    assert!(json.contains("\"crate_version\""));
    assert!(json.contains("\"git_sha\":\"abc123\""));
    assert!(json.contains("\"seed\":42"));
    assert!(json.contains("\"shots\":1024"));
    assert!(json.contains("\"elapsed_micros\""));
    let decoded: ExperimentReport = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded.config.get("feature_map").unwrap(), "angle");
    assert_eq!(decoded.records, 20);
}
