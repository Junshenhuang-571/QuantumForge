#![cfg(feature = "gpu")]
//! Local GPU checks for the `gpu_ai` module.
//!
//! These tests require the `gpu` feature and an NVIDIA driver. CI does not
//! compile the `gpu` feature, so run this file explicitly:
//! `cargo test --features gpu --test gpu_ai`.

use quantumforge::StateVector;
use quantumforge::gpu_ai::{
    GpuMfelStates, GpuSttbmTrainer, pfic_parity_features, sttbm_distribution, sttbm_local_system,
};
use quantumforge::mfel::{MeasurementFeedbackEchoLearner, MfelConfig};
use quantumforge::pfic::{ParityFourierClassifier, parity_fourier_features};
use quantumforge::sttbm::{SttbmConfig, TensorTrainBornMachine};

#[test]
fn pfic_gpu_features_match_cpu_features() {
    let rows = vec![
        vec![0u8, 0, 0, 0, 0, 0],
        vec![1, 1, 1, 1, 0, 0],
        vec![1, 0, 1, 0, 1, 1],
        vec![0, 1, 1, 0, 1, 0],
    ];
    let angles = vec![std::f64::consts::FRAC_PI_4; 6];
    let gpu = pfic_parity_features(&rows, &angles).unwrap();
    assert_eq!(gpu.len(), rows.len());
    for (row, gpu_features) in rows.iter().zip(&gpu) {
        let cpu_features = parity_fourier_features(row).unwrap();
        assert_eq!(gpu_features.len(), cpu_features.len());
        for (gpu_value, cpu_value) in gpu_features.iter().zip(&cpu_features) {
            assert!(
                (gpu_value - cpu_value).abs() < 1e-9,
                "GPU {gpu_value} != CPU {cpu_value}"
            );
        }
    }
}

#[test]
fn pfic_fit_gpu_reaches_full_accuracy_on_parity() {
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for value in 0..64u8 {
        let row = vec![
            value & 1,
            (value >> 1) & 1,
            (value >> 2) & 1,
            (value >> 3) & 1,
            (value >> 4) & 1,
            (value >> 5) & 1,
        ];
        labels.push(if row[..4].iter().sum::<u8>() % 2 == 0 {
            1
        } else {
            -1
        });
        inputs.push(row);
    }
    let masks: Vec<usize> = (0..16).collect();
    let model =
        ParityFourierClassifier::fit_with_masks_gpu(&inputs, &labels, 1e-6, &masks).unwrap();
    let scores = model.decision_functions_gpu(&inputs).unwrap();
    assert_eq!(scores.len(), inputs.len());
    for (score, &label) in scores.iter().zip(&labels) {
        let predicted = if *score >= 0.0 { 1 } else { -1 };
        assert_eq!(predicted, label);
    }
}

#[test]
fn sttbm_gpu_distribution_matches_cpu() {
    let train = vec![
        vec![0u8, 0, 0, 0],
        vec![0, 0, 0, 0],
        vec![1, 1, 1, 1],
        vec![1, 1, 1, 1],
    ];
    let config = SttbmConfig {
        bond_dim: 2,
        sweeps: 4,
        ..SttbmConfig::default()
    };
    let model = TensorTrainBornMachine::fit(&train, &config).unwrap();
    let cpu = model.distribution().unwrap();
    let gpu = model.distribution_gpu().unwrap();
    assert_eq!(cpu.len(), gpu.len());
    for (cpu_value, gpu_value) in cpu.iter().zip(&gpu) {
        assert!((cpu_value - gpu_value).abs() < 1e-9);
    }
    let nll_cpu = model.mean_negative_log_likelihood(&train).unwrap();
    let nll_gpu = model.mean_negative_log_likelihood_gpu(&train).unwrap();
    assert!((nll_cpu - nll_gpu).abs() < 1e-9);
}

#[test]
fn sttbm_fit_gpu_matches_cpu() {
    let train = vec![
        vec![0u8, 0, 0, 0, 0, 0],
        vec![0, 0, 1, 1, 0, 0],
        vec![1, 1, 1, 1, 1, 1],
        vec![1, 1, 0, 0, 1, 1],
        vec![0, 1, 0, 1, 0, 1],
        vec![1, 0, 1, 0, 1, 0],
    ];
    let config = SttbmConfig {
        bond_dim: 2,
        sweeps: 3,
        ..SttbmConfig::default()
    };
    let cpu = TensorTrainBornMachine::fit(&train, &config).unwrap();
    let gpu = TensorTrainBornMachine::fit_gpu(&train, &config).unwrap();
    assert_eq!(cpu.parameter_count(), gpu.parameter_count());
    let cpu_distribution = cpu.distribution().unwrap();
    let gpu_distribution = gpu.distribution_gpu().unwrap();
    assert_eq!(cpu_distribution.len(), gpu_distribution.len());
    for (cpu_value, gpu_value) in cpu_distribution.iter().zip(&gpu_distribution) {
        assert!(
            (cpu_value - gpu_value).abs() < 1e-7,
            "GPU fit distribution {gpu_value} != CPU {cpu_value}"
        );
    }
    let nll_cpu = cpu.mean_negative_log_likelihood(&train).unwrap();
    let nll_gpu = gpu.mean_negative_log_likelihood_gpu(&train).unwrap();
    assert!((nll_cpu - nll_gpu).abs() < 1e-7);
}

#[test]
fn sttbm_local_system_rejects_bad_shapes() {
    let cores = vec![vec![num_complex::Complex64::new(1.0, 0.0); 2]; 3];
    let bonds = vec![1usize, 1, 1, 1];
    assert!(sttbm_local_system(&cores, &bonds, 3, 2, &[0.0; 8]).is_err());
    assert!(sttbm_local_system(&cores, &bonds, 3, 0, &[0.0; 4]).is_err());
    assert!(sttbm_local_system(&cores, &bonds[..3], 3, 0, &[0.0; 8]).is_err());
}

#[test]
fn sttbm_resident_trainer_matches_local_system() {
    let train = vec![
        vec![0u8, 0, 0, 0],
        vec![0, 0, 1, 1],
        vec![1, 1, 1, 1],
        vec![1, 0, 1, 0],
    ];
    let config = SttbmConfig {
        bond_dim: 2,
        sweeps: 2,
        ..SttbmConfig::default()
    };
    let model = TensorTrainBornMachine::fit(&train, &config).unwrap();
    let targets: Vec<f64> = (0..16).map(|index| 0.125 + 0.01 * index as f64).collect();
    let mut trainer = GpuSttbmTrainer::new(
        &model.cores(),
        &model.bonds(),
        model.n_sites(),
        config.bond_dim,
        &targets,
    )
    .unwrap();
    assert_eq!(trainer.states(), 16);
    for site in [0usize, 2] {
        let (normal, rhs) = trainer.local_system(site).unwrap();
        let (cpu_normal, cpu_rhs) = sttbm_local_system(
            &model.cores(),
            &model.bonds(),
            model.n_sites(),
            site,
            &targets,
        )
        .unwrap();
        assert_eq!(normal.len(), cpu_normal.len());
        for (gpu_value, cpu_value) in normal.iter().zip(&cpu_normal) {
            assert!(
                (gpu_value - cpu_value).norm() < 1e-9,
                "resident normal {gpu_value} != two-kernel {cpu_value}"
            );
        }
        for (gpu_value, cpu_value) in rhs.iter().zip(&cpu_rhs) {
            assert!(
                (gpu_value - cpu_value).norm() < 1e-9,
                "resident rhs {gpu_value} != two-kernel {cpu_value}"
            );
        }
    }
}

#[test]
fn mfel_gpu_step_and_training_work() {
    let config = MfelConfig {
        qubits: 3,
        shots: 8,
        layers: 2,
        washout: 10,
        seed: 2027,
        ..MfelConfig::default()
    };
    let states: Vec<StateVector> = (0..config.shots)
        .map(|_| StateVector::zero(config.qubits).unwrap())
        .collect();
    let mut engine = GpuMfelStates::new(config.qubits, config.layers, &states).unwrap();
    assert_eq!(engine.shots(), config.shots);
    let mut learner = MeasurementFeedbackEchoLearner::new(config.clone()).unwrap();
    let features = learner.step_gpu(0.25, &mut engine).unwrap();
    assert_eq!(features.len(), config.qubits + 1);
    assert_eq!(features[0], 1.0);
    assert!(
        features[1..]
            .iter()
            .all(|value| (0.0..=1.0).contains(value))
    );

    let inputs: Vec<f64> = (0..300)
        .map(|step| (2.0 * std::f64::consts::PI * step as f64 / 16.0).sin())
        .collect();
    let targets: Vec<f64> = inputs.iter().map(|value| 0.5 * value + 0.1).collect();
    let mut learner = MeasurementFeedbackEchoLearner::new(config.clone()).unwrap();
    let mut engine = learner.gpu_engine().unwrap();
    learner
        .train_gpu(&inputs[..220], &targets[..220], &mut engine)
        .unwrap();
    let predictions = learner
        .predict_series_gpu(&inputs[220..], &mut engine)
        .unwrap();
    let test_targets = &targets[220..];
    let rmse = (predictions
        .iter()
        .zip(test_targets)
        .map(|(prediction, target)| (prediction - target).powi(2))
        .sum::<f64>()
        / test_targets.len() as f64)
        .sqrt();
    let mean = test_targets.iter().sum::<f64>() / test_targets.len() as f64;
    let baseline = (test_targets
        .iter()
        .map(|target| (target - mean).powi(2))
        .sum::<f64>()
        / test_targets.len() as f64)
        .sqrt();
    assert!(rmse.is_finite());
    assert!(
        rmse < baseline,
        "GPU RMSE {rmse} was not better than mean baseline {baseline}"
    );
}

#[test]
fn gpu_kernels_reject_bad_shapes() {
    assert!(pfic_parity_features(&[], &[]).is_err());
    assert!(pfic_parity_features(&[vec![0, 2]], &[0.0, 0.0]).is_err());
    assert!(sttbm_distribution(&[], &[1], 1).is_err());
    let states = vec![StateVector::zero(2).unwrap()];
    assert!(GpuMfelStates::new(2, 1, &states).is_ok());
    assert!(GpuMfelStates::new(0, 1, &states).is_err());
}
