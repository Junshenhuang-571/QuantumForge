//! Tests for the quantum kernel QML layer.
//!
//! The exact angle-map kernel is compared to a closed-form expression, the
//! sampled kernel to the exact one, and the classifier to a toy separable
//! dataset. Nothing here claims an accuracy advantage over classical kernels.

use quantumforge::qml::{
    FeatureMap, KernelMode, KernelRidgeModel, QuantumKernel, kernel_target_alignment,
};

fn exact_angle() -> QuantumKernel {
    QuantumKernel {
        feature_map: FeatureMap::Angle,
        mode: KernelMode::Exact,
    }
}

#[test]
fn angle_kernel_matches_the_closed_form_fidelity() {
    let kernel = exact_angle();
    let left = vec![0.3];
    let right = vec![0.9];
    let expected = ((0.3_f64 - 0.9) / 2.0).cos().powi(2);
    let actual = kernel.value(&left, &right).expect("kernel value");
    assert!(
        (actual - expected).abs() < 1e-12,
        "got {actual}, expected {expected}"
    );
    assert_eq!(kernel.value(&left, &left).unwrap(), 1.0);
}

#[test]
fn kernel_matrix_is_symmetric_with_unit_diagonal() {
    let kernel = QuantumKernel {
        feature_map: FeatureMap::Zz,
        mode: KernelMode::Exact,
    };
    let rows = vec![vec![0.1, 0.2], vec![0.4, -0.3], vec![1.1, 0.7]];
    let matrix = kernel.matrix(&rows, &rows).expect("kernel matrix");
    assert_eq!(matrix.len(), 3);
    for (i, row) in matrix.iter().enumerate() {
        assert!((row[i] - 1.0).abs() < 1e-12);
        for (j, value) in row.iter().enumerate() {
            assert!((value - matrix[j][i]).abs() < 1e-12);
            assert!((0.0..=1.0).contains(value));
        }
    }
}

#[test]
fn sampled_kernel_tracks_the_exact_kernel() {
    let exact = exact_angle();
    let sampled = QuantumKernel {
        feature_map: FeatureMap::Angle,
        mode: KernelMode::Sampled {
            shots: 8192,
            seed: 42,
        },
    };
    let left = vec![0.3];
    let right = vec![0.9];
    let target = exact.value(&left, &right).unwrap();
    let estimate = sampled.value(&left, &right).unwrap();
    assert!(
        (estimate - target).abs() < 0.05,
        "sampled {estimate} vs exact {target}"
    );
    // Same seed must reproduce the same estimate.
    assert_eq!(estimate, sampled.value(&left, &right).unwrap());
    assert_eq!(sampled.value(&left, &left).unwrap(), 1.0);
}

#[test]
fn kernel_target_alignment_is_bounded_and_recovers_perfect_alignment() {
    let labels = [-1i8, 1, 1, -1];
    let perfect: Vec<Vec<f64>> = labels
        .iter()
        .map(|&row| {
            labels
                .iter()
                .map(|&column| f64::from(row * column))
                .collect()
        })
        .collect();
    let alignment = kernel_target_alignment(&perfect, &labels).unwrap();
    assert!((alignment - 1.0).abs() < 1e-12, "got {alignment}");

    let rows = vec![vec![0.1], vec![0.4], vec![0.9], vec![1.3]];
    let kernel = exact_angle().matrix(&rows, &rows).unwrap();
    let alignment = kernel_target_alignment(&kernel, &labels).unwrap();
    assert!((-1.0..=1.0).contains(&alignment), "got {alignment}");
}

#[test]
fn kernel_ridge_classifies_a_separable_toy_dataset() {
    let train = vec![vec![-1.0], vec![1.0]];
    let labels = [-1i8, 1];
    let train_kernel = exact_angle().matrix(&train, &train).unwrap();
    let model = KernelRidgeModel::fit(&train_kernel, &labels, 1e-6).unwrap();
    let test_kernel = exact_angle().matrix(&train, &train).unwrap();
    assert_eq!(model.predict_classes(&test_kernel).unwrap(), vec![-1, 1]);
}

#[test]
fn qml_rejects_malformed_inputs() {
    let kernel = exact_angle();
    assert!(kernel.matrix(&[], &[]).is_err());
    assert!(kernel.matrix(&[vec![0.1, 0.2]], &[vec![0.3]]).is_err());
    assert!(kernel.value(&[0.1], &[0.2, 0.3]).is_err());
    assert!(kernel_target_alignment(&[vec![1.0]], &[1, -1]).is_err());
    assert!(KernelRidgeModel::fit(&[vec![1.0]], &[1], -0.1).is_err());
}
