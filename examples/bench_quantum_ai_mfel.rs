use quantumforge::SmallRng;
use quantumforge::mfel::{MeasurementFeedbackEchoLearner, MfelConfig};
use quantumforge::qrc::{QuantumReservoir, ReservoirConfig, RidgeReadout};
use serde_json::json;
use std::time::Instant;

const SEED: u64 = 2027;
const BURN_IN: usize = 100;
const TRAIN_STEPS: usize = 400;
const TEST_STEPS: usize = 100;
const TOTAL_STEPS: usize = TRAIN_STEPS + TEST_STEPS;
const WASHOUT: usize = 20;
const REPEATS: usize = 5;
const INPUT_LIMIT: f64 = 0.2;

const MFEL_QUBITS: usize = 4;
const MFEL_SHOTS: usize = 16;
const MFEL_LAYERS: usize = 2;
const MFEL_INPUT_SCALE: f64 = 5.0;
const MFEL_FEEDBACK_LR: f64 = 0.01;
const MFEL_FEEDBACK_DECAY: f64 = 0.9;

const READOUT_REGULARIZATION: f64 = 1e-3;
const READOUT_FORGETTING: f64 = 1.0;

const ESN_NODES: usize = 16;
const ESN_SPECTRAL_RADIUS: f64 = 0.9;
const ESN_LEAK: f64 = 0.5;
const ESN_INPUT_SCALE: f64 = 5.0;

const QRC_QUBITS: usize = 4;
const QRC_LAYERS: usize = 2;
const QRC_INPUT_SCALE: f64 = 5.0;

fn next_uniform(rng: &mut SmallRng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
}

fn next_normal(rng: &mut SmallRng) -> f64 {
    let first = next_uniform(rng);
    let second = next_uniform(rng);
    (-2.0 * first.ln()).sqrt() * (2.0 * std::f64::consts::PI * second).cos()
}

/// Generate a NARMA-5 series and discard the burn-in.
///
/// `y_t = 0.3 y_{t-1} + 0.05 y_{t-1} sum_{i=1..5} y_{t-i}
///       + 1.5 u_{t-5} u_t + 0.1`, with `u_t` uniform in `[0, INPUT_LIMIT]`.
fn narma_series(total: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = SmallRng::seeded(seed);
    let length = total + BURN_IN;
    let inputs: Vec<f64> = (0..length)
        .map(|_| INPUT_LIMIT * next_uniform(&mut rng))
        .collect();
    let mut targets = vec![0.0f64; length];
    for time in 0..length {
        let previous = if time >= 1 { targets[time - 1] } else { 0.0 };
        let mut sum = 0.0;
        for lag in 1..=5 {
            if time >= lag {
                sum += targets[time - lag];
            }
        }
        let lagged_input = if time >= 5 { inputs[time - 5] } else { 0.0 };
        targets[time] =
            0.3 * previous + 0.05 * previous * sum + 1.5 * lagged_input * inputs[time] + 0.1;
    }
    (inputs[BURN_IN..].to_vec(), targets[BURN_IN..].to_vec())
}

fn rmse(predictions: &[f64], targets: &[f64]) -> f64 {
    (predictions
        .iter()
        .zip(targets)
        .map(|(prediction, target)| (prediction - target).powi(2))
        .sum::<f64>()
        / targets.len() as f64)
        .sqrt()
}

fn rls_update(
    inverse_covariance: &mut [f64],
    weights: &mut [f64],
    features: &[f64],
    target: f64,
    forgetting: f64,
) {
    let dimension = features.len();
    let mut covariance_features = vec![0.0f64; dimension];
    for row in 0..dimension {
        for column in 0..dimension {
            covariance_features[row] +=
                inverse_covariance[row * dimension + column] * features[column];
        }
    }
    let denominator = forgetting
        + features
            .iter()
            .zip(&covariance_features)
            .map(|(feature, value)| feature * value)
            .sum::<f64>();
    let gain: Vec<f64> = covariance_features
        .iter()
        .map(|value| value / denominator)
        .collect();
    let prediction: f64 = features
        .iter()
        .zip(weights.iter())
        .map(|(feature, weight)| feature * weight)
        .sum();
    let error = target - prediction;
    for (weight, &step) in weights.iter_mut().zip(&gain) {
        *weight += step * error;
    }
    for row in 0..dimension {
        for column in 0..dimension {
            inverse_covariance[row * dimension + column] = (inverse_covariance
                [row * dimension + column]
                - gain[row] * covariance_features[column])
                / forgetting;
        }
    }
}

struct EchoStateNetwork {
    nodes: usize,
    leak: f64,
    recurrent: Vec<Vec<f64>>,
    input_weights: Vec<f64>,
    state: Vec<f64>,
    readout: Vec<f64>,
}

impl EchoStateNetwork {
    fn new(seed: u64) -> Self {
        let mut rng = SmallRng::seeded(seed);
        let mut recurrent: Vec<Vec<f64>> = (0..ESN_NODES)
            .map(|_| (0..ESN_NODES).map(|_| next_normal(&mut rng)).collect())
            .collect();
        let mut vector = vec![1.0f64; ESN_NODES];
        let mut radius = 1.0;
        for _ in 0..100 {
            let mut next = vec![0.0f64; ESN_NODES];
            for row in 0..ESN_NODES {
                for column in 0..ESN_NODES {
                    next[row] += recurrent[row][column] * vector[column];
                }
            }
            let norm = next.iter().map(|value| value * value).sum::<f64>().sqrt();
            if norm > 0.0 {
                radius = norm;
                for value in &mut next {
                    *value /= norm;
                }
                vector = next;
            }
        }
        let scale = ESN_SPECTRAL_RADIUS / radius.max(1e-12);
        for row in &mut recurrent {
            for value in row {
                *value *= scale;
            }
        }
        let input_weights = (0..ESN_NODES).map(|_| next_normal(&mut rng)).collect();
        Self {
            nodes: ESN_NODES,
            leak: ESN_LEAK,
            recurrent,
            input_weights,
            state: vec![0.0; ESN_NODES],
            readout: vec![0.0; ESN_NODES + 1],
        }
    }

    fn step_features(&mut self, input: f64) -> Vec<f64> {
        let mut next = vec![0.0f64; self.nodes];
        for (row, value) in next.iter_mut().enumerate() {
            let mut activation = self.input_weights[row] * ESN_INPUT_SCALE * input;
            for column in 0..self.nodes {
                activation += self.recurrent[row][column] * self.state[column];
            }
            *value = (1.0 - self.leak) * self.state[row] + self.leak * activation.tanh();
        }
        self.state = next;
        let mut features = Vec::with_capacity(self.nodes + 1);
        features.push(1.0);
        features.extend(&self.state);
        features
    }

    fn train(&mut self, inputs: &[f64], targets: &[f64]) {
        let dimension = self.nodes + 1;
        let mut inverse_covariance = vec![0.0f64; dimension * dimension];
        let inverse_regularization = 1.0 / READOUT_REGULARIZATION;
        for index in 0..dimension {
            inverse_covariance[index * dimension + index] = inverse_regularization;
        }
        for (time, (&input, &target)) in inputs.iter().zip(targets).enumerate() {
            let features = self.step_features(input);
            if time < WASHOUT {
                continue;
            }
            rls_update(
                &mut inverse_covariance,
                &mut self.readout,
                &features,
                target,
                READOUT_FORGETTING,
            );
        }
    }

    fn predict(&mut self, inputs: &[f64]) -> Vec<f64> {
        inputs
            .iter()
            .map(|&input| {
                let features = self.step_features(input);
                features
                    .iter()
                    .zip(&self.readout)
                    .map(|(feature, weight)| feature * weight)
                    .sum()
            })
            .collect()
    }

    fn parameter_count() -> usize {
        ESN_NODES + 1
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn measure<F>(mut run: F) -> (f64, f64)
where
    F: FnMut() -> f64,
{
    let mut times = Vec::with_capacity(REPEATS);
    let mut score = 0.0;
    for _ in 0..REPEATS {
        let started = Instant::now();
        score = run();
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    (score, median(times))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (inputs, targets) = narma_series(TOTAL_STEPS, SEED);
    let train_inputs = &inputs[..TRAIN_STEPS];
    let train_targets = &targets[..TRAIN_STEPS];
    let test_inputs = &inputs[TRAIN_STEPS..];
    let test_targets = &targets[TRAIN_STEPS..];

    let train_mean = train_targets[WASHOUT..].iter().sum::<f64>() / (TRAIN_STEPS - WASHOUT) as f64;
    let mean_predictions = vec![train_mean; test_targets.len()];
    let mean_rmse = rmse(&mean_predictions, test_targets);

    let mfel_config = MfelConfig {
        qubits: MFEL_QUBITS,
        shots: MFEL_SHOTS,
        layers: MFEL_LAYERS,
        seed: SEED,
        washout: WASHOUT,
        input_scale: MFEL_INPUT_SCALE,
        feedback_learning_rate: MFEL_FEEDBACK_LR,
        feedback_decay: MFEL_FEEDBACK_DECAY,
        readout_regularization: READOUT_REGULARIZATION,
        readout_forgetting: READOUT_FORGETTING,
    };
    let reference_mfel = MeasurementFeedbackEchoLearner::new(mfel_config.clone())?;
    let mfel_parameters = reference_mfel.parameter_count();

    let (mfel_rmse, mfel_ms) = measure(|| {
        let mut learner = MeasurementFeedbackEchoLearner::new(mfel_config.clone()).unwrap();
        learner.train(train_inputs, train_targets).unwrap();
        let predictions = learner.predict_series(test_inputs).unwrap();
        rmse(&predictions, test_targets)
    });

    let (esn_rmse, esn_ms) = measure(|| {
        let mut network = EchoStateNetwork::new(SEED);
        network.train(train_inputs, train_targets);
        let predictions = network.predict(test_inputs);
        rmse(&predictions, test_targets)
    });

    let qrc_config = ReservoirConfig {
        qubits: QRC_QUBITS,
        seed: SEED,
        washout: 0,
        layers: QRC_LAYERS,
        quadratic_features: true,
    };
    let qrc_reference = QuantumReservoir::new(qrc_config)?;
    let qrc_parameters = qrc_reference.feature_count() + 1;
    let (qrc_rmse, qrc_ms) = measure(|| {
        let mut reservoir = QuantumReservoir::new(qrc_config).unwrap();
        let mut all_features = Vec::with_capacity(TOTAL_STEPS);
        for &input in &inputs {
            let vector = vec![QRC_INPUT_SCALE * input; QRC_QUBITS];
            let mut features = reservoir.step(&vector).unwrap();
            features.push(1.0);
            all_features.push(features);
        }
        let train_features = &all_features[WASHOUT..TRAIN_STEPS];
        let test_features = &all_features[TRAIN_STEPS..];
        let readout = RidgeReadout::fit(
            train_features,
            &targets[WASHOUT..TRAIN_STEPS],
            READOUT_REGULARIZATION,
        )
        .unwrap();
        let predictions = readout.predict(test_features).unwrap();
        rmse(&predictions, test_targets)
    });

    let results = vec![
        ("mfel-quantum", mfel_parameters, mfel_rmse, mfel_ms),
        (
            "classical-esn",
            EchoStateNetwork::parameter_count(),
            esn_rmse,
            esn_ms,
        ),
        ("fixed-qrc-ridge", qrc_parameters, qrc_rmse, qrc_ms),
    ];

    println!("model, parameters, held_out_rmse, wall_time_ms");
    for (name, parameters, score, ms) in &results {
        println!("{name}, {parameters}, {score:.4}, {ms:.4}");
    }
    println!("train-mean-baseline, 1, {mean_rmse:.4}, 0.0000");

    let artifact = json!({
        "schema_version": 1,
        "crate_version": env!("CARGO_PKG_VERSION"),
        "caveat": "Synthetic NARMA-5 series. Lower held-out RMSE is better. Wall time includes training and held-out scoring. Simulated quantum trajectories are not quantum-hardware speedups.",
        "dataset": {
            "name": "NARMA-5",
            "description": "y_t = 0.3 y_{t-1} + 0.05 y_{t-1} sum_{i=1..5} y_{t-i} + 1.5 u_{t-5} u_t + 0.1, with u_t uniform in [0, 0.2]. Burn-in 100 steps, then 400 train and 100 test steps.",
            "seed": SEED,
            "burn_in": BURN_IN,
            "train_steps": TRAIN_STEPS,
            "test_steps": TEST_STEPS,
            "input_limit": INPUT_LIMIT,
        },
        "config": {
            "repeats": REPEATS,
            "washout": WASHOUT,
            "mfel_qubits": MFEL_QUBITS,
            "mfel_shots": MFEL_SHOTS,
            "mfel_layers": MFEL_LAYERS,
            "mfel_input_scale": MFEL_INPUT_SCALE,
            "mfel_feedback_learning_rate": MFEL_FEEDBACK_LR,
            "mfel_feedback_decay": MFEL_FEEDBACK_DECAY,
            "readout_regularization": READOUT_REGULARIZATION,
            "readout_forgetting": READOUT_FORGETTING,
            "esn_nodes": ESN_NODES,
            "esn_spectral_radius": ESN_SPECTRAL_RADIUS,
            "esn_leak": ESN_LEAK,
            "esn_input_scale": ESN_INPUT_SCALE,
            "qrc_qubits": QRC_QUBITS,
            "qrc_layers": QRC_LAYERS,
            "qrc_input_scale": QRC_INPUT_SCALE,
            "qrc_quadratic_features": true,
        },
        "reference": {
            "train_mean_baseline_rmse": mean_rmse,
        },
        "results": results.iter().map(|(name, parameters, score, ms)| json!({
            "model": name,
            "parameter_count": parameters,
            "held_out_rmse": score,
            "wall_time_ms": ms,
        })).collect::<Vec<_>>(),
    });
    let text = serde_json::to_string_pretty(&artifact)?;
    if let Some(path) = std::env::args().nth(1) {
        std::fs::write(path, format!("{text}\n"))?;
    }
    println!("{text}");
    Ok(())
}
