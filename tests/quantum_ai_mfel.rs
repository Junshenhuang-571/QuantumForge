use quantumforge::mfel::{MeasurementFeedbackEchoLearner, MfelConfig, MfelError};

fn sine_series(length: usize) -> (Vec<f64>, Vec<f64>) {
    let inputs: Vec<f64> = (0..length)
        .map(|step| (2.0 * std::f64::consts::PI * step as f64 / 16.0).sin())
        .collect();
    let targets: Vec<f64> = inputs.iter().map(|value| 0.5 * value + 0.1).collect();
    (inputs, targets)
}

#[test]
fn step_features_are_bounded_and_have_expected_shape() {
    let config = MfelConfig {
        qubits: 3,
        shots: 4,
        layers: 1,
        ..MfelConfig::default()
    };
    let mut learner = MeasurementFeedbackEchoLearner::new(config).unwrap();
    let features = learner.step(0.25).unwrap();
    assert_eq!(features.len(), 4);
    assert_eq!(learner.feature_count(), 4);
    assert_eq!(*features.first().unwrap(), 1.0);
    assert!(
        features[1..]
            .iter()
            .all(|value| (0.0..=1.0).contains(value))
    );
    assert_eq!(learner.parameter_count(), 3 * 3 + 4);
    assert_eq!(learner.feedback_gains().len(), 9);
    assert_eq!(learner.readout_weights().len(), 4);
}

#[test]
fn online_training_learns_a_simple_series() {
    let (inputs, targets) = sine_series(300);
    let config = MfelConfig {
        qubits: 3,
        shots: 8,
        layers: 2,
        washout: 10,
        ..MfelConfig::default()
    };
    let mut learner = MeasurementFeedbackEchoLearner::new(config).unwrap();
    learner.train(&inputs[..220], &targets[..220]).unwrap();
    let predictions = learner.predict_series(&inputs[220..]).unwrap();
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
        "RMSE {rmse} was not better than mean baseline {baseline}"
    );
}

#[test]
fn rejects_invalid_configs_and_inputs() {
    assert!(matches!(
        MeasurementFeedbackEchoLearner::new(MfelConfig {
            qubits: 0,
            ..MfelConfig::default()
        }),
        Err(MfelError::InvalidConfig(_))
    ));
    assert!(matches!(
        MeasurementFeedbackEchoLearner::new(MfelConfig {
            shots: 0,
            ..MfelConfig::default()
        }),
        Err(MfelError::InvalidConfig(_))
    ));
    assert!(matches!(
        MeasurementFeedbackEchoLearner::new(MfelConfig {
            layers: 0,
            ..MfelConfig::default()
        }),
        Err(MfelError::InvalidConfig(_))
    ));
    assert!(matches!(
        MeasurementFeedbackEchoLearner::new(MfelConfig {
            feedback_decay: 1.0,
            ..MfelConfig::default()
        }),
        Err(MfelError::InvalidConfig(_))
    ));
    let mut learner = MeasurementFeedbackEchoLearner::new(MfelConfig::default()).unwrap();
    assert!(matches!(
        learner.train(&[0.1, 0.2], &[0.1]),
        Err(MfelError::ShapeMismatch(_))
    ));
    assert!(matches!(
        learner.train(&[0.1, f64::NAN], &[0.1, 0.2]),
        Err(MfelError::InvalidDataset(_))
    ));
    assert!(matches!(
        learner.step(f64::INFINITY),
        Err(MfelError::InvalidDataset(_))
    ));
    assert!(matches!(
        learner.predict_series(&[]),
        Err(MfelError::InvalidDataset(_))
    ));
}
