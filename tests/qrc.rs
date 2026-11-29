//! Tests for the fixed quantum reservoir layer.

use quantumforge::qrc::{QuantumReservoir, ReservoirConfig, RidgeReadout};

fn inputs(qubits: usize, count: usize) -> Vec<Vec<f64>> {
    (0..count)
        .map(|step| {
            (0..qubits)
                .map(|qubit| 0.13 * (step as f64) + 0.31 * (qubit as f64))
                .collect()
        })
        .collect()
}

#[test]
fn reservoir_is_seeded_and_discards_washout() {
    let config = ReservoirConfig {
        qubits: 3,
        seed: 7,
        washout: 2,
        layers: 2,
        quadratic_features: false,
    };
    let series = inputs(3, 6);
    let first = QuantumReservoir::new(config).unwrap().run(&series).unwrap();
    let second = QuantumReservoir::new(config).unwrap().run(&series).unwrap();
    assert_eq!(first, second);
    assert_eq!(first.len(), 4);
    for features in &first {
        assert_eq!(features.len(), 3);
        assert!(features.iter().all(|value| (-1.0..=1.0).contains(value)));
    }
}

#[test]
fn quadratic_features_include_all_pair_correlations() {
    let config = ReservoirConfig {
        qubits: 3,
        seed: 11,
        washout: 0,
        layers: 2,
        quadratic_features: true,
    };
    let mut reservoir = QuantumReservoir::new(config).unwrap();
    assert_eq!(reservoir.feature_count(), 6);
    let features = reservoir.run(&inputs(3, 4)).unwrap();
    assert_eq!(features.len(), 4);
    assert!(features.iter().all(|row| row.len() == 6));
    assert!(
        features
            .iter()
            .flat_map(|row| row.iter())
            .all(|value| (-1.0..=1.0).contains(value))
    );
}

#[test]
fn step_retains_state_between_inputs() {
    let config = ReservoirConfig {
        qubits: 2,
        seed: 3,
        washout: 0,
        layers: 1,
        quadratic_features: false,
    };
    let mut left = QuantumReservoir::new(config).unwrap();
    left.step(&[0.0, 0.0]).unwrap();
    let after_history = left.step(&[0.7, -0.2]).unwrap();

    let mut right = QuantumReservoir::new(config).unwrap();
    let without_history = right.step(&[0.7, -0.2]).unwrap();

    assert_ne!(after_history, without_history);
}

#[test]
fn ridge_readout_recovers_a_linear_function_of_reservoir_features() {
    let config = ReservoirConfig {
        qubits: 3,
        seed: 5,
        washout: 1,
        layers: 2,
        quadratic_features: false,
    };
    let features = QuantumReservoir::new(config)
        .unwrap()
        .run(&inputs(3, 10))
        .unwrap();
    let targets: Vec<f64> = features
        .iter()
        .map(|row| 1.5 * row[0] - 2.0 * row[1] + 0.25 * row[2])
        .collect();
    let readout = RidgeReadout::fit(&features, &targets, 1e-6).unwrap();
    let predicted = readout.predict(&features).unwrap();
    for (actual, expected) in predicted.iter().zip(targets.iter()) {
        assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
    }
    assert_eq!(readout.weights().len(), 3);
}

#[test]
fn qrc_rejects_malformed_inputs() {
    assert!(
        QuantumReservoir::new(ReservoirConfig {
            qubits: 0,
            ..ReservoirConfig::default()
        })
        .is_err()
    );
    assert!(
        QuantumReservoir::new(ReservoirConfig {
            layers: 0,
            ..ReservoirConfig::default()
        })
        .is_err()
    );

    let config = ReservoirConfig {
        qubits: 2,
        ..ReservoirConfig::default()
    };
    let mut reservoir = QuantumReservoir::new(config).unwrap();
    assert!(reservoir.step(&[0.1]).is_err());
    assert!(reservoir.step(&[f64::NAN, 0.1]).is_err());
    assert!(reservoir.run(&[]).is_err());

    let rows = vec![vec![1.0, 0.0], vec![0.0, 1.0]];
    assert!(RidgeReadout::fit(&rows, &[1.0], 0.1).is_err());
    assert!(RidgeReadout::fit(&rows, &[1.0, 0.0], -0.1).is_err());
    let readout = RidgeReadout::fit(&rows, &[1.0, 0.0], 0.1).unwrap();
    assert!(readout.predict(&[vec![1.0]]).is_err());
}
