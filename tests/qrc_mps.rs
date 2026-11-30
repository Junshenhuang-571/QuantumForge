//! Tests for the MPS-backed reservoir.

use quantumforge::qrc::{
    MpsReservoir, MpsReservoirConfig, QuantumReservoir, ReservoirConfig, RidgeReadout,
};

fn series(qubits: usize) -> Vec<Vec<f64>> {
    (0..8)
        .map(|step| {
            (0..qubits)
                .map(|qubit| 0.11 * step as f64 + 0.07 * qubit as f64)
                .collect()
        })
        .collect()
}

#[test]
fn mps_and_dense_reservoirs_agree_on_small_registers() {
    let qubits = 4;
    let dense_config = ReservoirConfig {
        qubits,
        seed: 11,
        washout: 1,
        layers: 2,
        quadratic_features: true,
    };
    let mps_config = MpsReservoirConfig {
        qubits,
        max_bond: 16,
        seed: 11,
        washout: 1,
        layers: 2,
        quadratic_features: true,
    };
    let rows = series(qubits);
    let dense = QuantumReservoir::new(dense_config)
        .unwrap()
        .run(&rows)
        .unwrap();
    let mps = MpsReservoir::new(mps_config).unwrap().run(&rows).unwrap();
    assert_eq!(dense.len(), mps.len());
    for (left, right) in dense.iter().zip(mps.iter()) {
        for (a, b) in left.iter().zip(right.iter()) {
            assert!((a - b).abs() < 1e-6, "dense {a} vs MPS {b}");
        }
    }
}

#[test]
fn mps_reservoir_supports_wide_registers_without_dense_expand() {
    let config = MpsReservoirConfig {
        qubits: 24,
        max_bond: 4,
        seed: 3,
        washout: 0,
        layers: 1,
        quadratic_features: false,
    };
    let mut reservoir = MpsReservoir::new(config).unwrap();
    assert_eq!(reservoir.feature_count(), 24);
    let rows = series(24);
    let features = reservoir.run(&rows).unwrap();
    assert_eq!(features.len(), 8);
    assert!(features.iter().all(|row| row.len() == 24));
    assert!(
        features
            .iter()
            .flat_map(|row| row.iter())
            .all(|value| value.is_finite())
    );
}

#[test]
fn mps_features_can_drive_a_ridge_readout() {
    let config = MpsReservoirConfig {
        qubits: 3,
        max_bond: 8,
        seed: 5,
        washout: 1,
        layers: 2,
        quadratic_features: false,
    };
    let features = MpsReservoir::new(config).unwrap().run(&series(3)).unwrap();
    let targets: Vec<f64> = features
        .iter()
        .map(|row| 1.5 * row[0] - 2.0 * row[1])
        .collect();
    let readout = RidgeReadout::fit(&features, &targets, 1e-6).unwrap();
    let predicted = readout.predict(&features).unwrap();
    for (actual, expected) in predicted.iter().zip(targets.iter()) {
        assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
    }
}

#[test]
fn mps_reservoir_rejects_bad_config_and_inputs() {
    assert!(
        MpsReservoir::new(MpsReservoirConfig {
            qubits: 0,
            ..MpsReservoirConfig::default()
        })
        .is_err()
    );
    assert!(
        MpsReservoir::new(MpsReservoirConfig {
            max_bond: 0,
            ..MpsReservoirConfig::default()
        })
        .is_err()
    );
    let mut reservoir = MpsReservoir::new(MpsReservoirConfig {
        qubits: 2,
        ..MpsReservoirConfig::default()
    })
    .unwrap();
    assert!(reservoir.step(&[0.1]).is_err());
    assert!(reservoir.step(&[f64::NAN, 0.1]).is_err());
    assert!(reservoir.run(&[]).is_err());
}
