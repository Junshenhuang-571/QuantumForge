//! Tests for PSD repair, QNG and experiment provenance.

use quantumforge::experiment::ExperimentReport;
use quantumforge::qml::{
    PsdMethod, quantum_fisher_matrix, quantum_natural_gradient, stabilize_kernel_matrix,
    stabilize_kernel_matrix_with_diagonal,
};
use quantumforge::{ParameterizedCircuit, QmlTrainingConfig, RotationAxis, SingleQubitObservable};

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

#[test]
fn psd_repair_can_restore_unit_diagonal() {
    let broken = vec![vec![1.0, 2.0], vec![2.0, 1.0]];
    let (repaired, minimum, rescaled) =
        stabilize_kernel_matrix_with_diagonal(&broken, PsdMethod::Clip, true).unwrap();
    assert!(minimum < 0.0);
    assert!(rescaled);
    assert!((repaired[0][0] - 1.0).abs() < 1e-12, "{repaired:?}");
    assert!((repaired[1][1] - 1.0).abs() < 1e-12, "{repaired:?}");
    assert!((repaired[0][1] - 1.0).abs() < 1e-8, "{repaired:?}");

    let (plain, _, rescaled) =
        stabilize_kernel_matrix_with_diagonal(&broken, PsdMethod::Clip, false).unwrap();
    assert!(!rescaled);
    assert!((plain[0][0] - 1.5).abs() < 1e-8);
}

#[test]
fn qng_training_returns_finite_parameters() {
    let mut circuit = ParameterizedCircuit::with_inputs(2, 1);
    circuit.encode_rotation(RotationAxis::Y, 0, 0);
    circuit.rotation(RotationAxis::Y, 0, 0);
    circuit.rotation(RotationAxis::Y, 1, 1);
    circuit.cnot(0, 1);
    let data = vec![
        (vec![0.1], 0.0),
        (vec![0.4], 0.0),
        (vec![0.7], 1.0),
        (vec![1.0], 1.0),
    ];
    let config = QmlTrainingConfig {
        learning_rate: 0.05,
        epochs: 2,
        batch_size: 2,
        seed: 7,
    };
    let trained = circuit
        .train_binary_classifier_qng(
            &data,
            &[0.2, -0.1],
            2,
            SingleQubitObservable::Z,
            0,
            config,
            1e-6,
        )
        .unwrap();
    assert_eq!(trained.len(), 2);
    assert!(trained.iter().all(|value| value.is_finite()));
}
