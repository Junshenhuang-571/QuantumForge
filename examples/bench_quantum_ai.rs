use quantumforge::SmallRng;
use quantumforge::pfic::ParityFourierClassifier;
use serde_json::json;
use std::time::Instant;

const QUBITS: usize = 6;
const SEED: u64 = 2027;
const TRAIN_ROWS: usize = 48;
const REPEATS: usize = 5;
const REGULARIZATION: f64 = 1e-6;
const RFF_FEATURES: usize = 15;
const PFIC_MASKS: usize = 16;
const RFF_EPOCHS: usize = 1000;
const RFF_LEARNING_RATE: f64 = 0.1;
const MLP_HIDDEN: usize = 8;
const MLP_EPOCHS: usize = 1000;
const MLP_LEARNING_RATE: f64 = 0.5;
const L2: f64 = 1e-4;

fn next_uniform(rng: &mut SmallRng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
}

fn next_normal(rng: &mut SmallRng) -> f64 {
    let first = next_uniform(rng);
    let second = next_uniform(rng);
    (-2.0 * first.ln()).sqrt() * (2.0 * std::f64::consts::PI * second).cos()
}

fn solve_linear(matrix: &[Vec<f64>], rhs: &[f64]) -> Vec<f64> {
    let n = rhs.len();
    let mut augmented: Vec<Vec<f64>> = matrix
        .iter()
        .zip(rhs)
        .map(|(row, &value)| {
            let mut line = row.clone();
            line.push(value);
            line
        })
        .collect();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&a, &b| {
                augmented[a][column]
                    .abs()
                    .partial_cmp(&augmented[b][column].abs())
                    .unwrap()
            })
            .unwrap();
        augmented.swap(column, pivot);
        let pivot_row = augmented[column].clone();
        for row in augmented.iter_mut().skip(column + 1) {
            let factor = row[column] / pivot_row[column];
            for (target, pivot_value) in row[column..=n].iter_mut().zip(&pivot_row[column..=n]) {
                *target -= factor * pivot_value;
            }
        }
    }
    let mut solution = vec![0.0; n];
    for row in (0..n).rev() {
        let mut value = augmented[row][n];
        for column in (row + 1)..n {
            value -= augmented[row][column] * solution[column];
        }
        solution[row] = value / augmented[row][row];
    }
    solution
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn parity_label(row: &[u8]) -> i8 {
    if (row[0] + row[1] + row[2] + row[3]).is_multiple_of(2) {
        1
    } else {
        -1
    }
}

type Dataset = (Vec<Vec<u8>>, Vec<i8>, Vec<Vec<u8>>, Vec<i8>);

fn dataset() -> Dataset {
    let mut rows: Vec<Vec<u8>> = (0..(1u32 << QUBITS))
        .map(|value| (0..QUBITS).map(|bit| ((value >> bit) & 1) as u8).collect())
        .collect();
    let mut labels: Vec<i8> = rows.iter().map(|row| parity_label(row)).collect();
    let mut rng = SmallRng::seeded(SEED);
    for index in (1..rows.len()).rev() {
        let other = (rng.next_u64() as usize) % (index + 1);
        rows.swap(index, other);
        labels.swap(index, other);
    }
    let test_rows = rows.split_off(TRAIN_ROWS);
    let test_labels = labels.split_off(TRAIN_ROWS);
    (rows, labels, test_rows, test_labels)
}

fn accuracy(predictions: &[i8], labels: &[i8]) -> f64 {
    let correct = predictions
        .iter()
        .zip(labels)
        .filter(|(prediction, label)| prediction == label)
        .count();
    correct as f64 / labels.len() as f64
}

fn parity_features(row: &[u8]) -> Vec<f64> {
    (0..PFIC_MASKS)
        .map(|mask| {
            let mut sign = 1.0;
            for (bit, &value) in row.iter().take(4).enumerate() {
                if value == 1 && (mask >> bit) & 1 == 1 {
                    sign = -sign;
                }
            }
            sign
        })
        .collect()
}

fn classical_parity_ridge(train: &[Vec<u8>], labels: &[i8], test: &[Vec<u8>]) -> Vec<i8> {
    let rows: Vec<Vec<f64>> = train.iter().map(|row| parity_features(row)).collect();
    let features = rows[0].len();
    let mut gram = vec![vec![0.0; features]; features];
    let mut rhs = vec![0.0; features];
    for (row, &label) in rows.iter().zip(labels) {
        for i in 0..features {
            rhs[i] += row[i] * f64::from(label);
            for j in 0..features {
                gram[i][j] += row[i] * row[j];
            }
        }
    }
    for (index, row) in gram.iter_mut().enumerate() {
        row[index] += REGULARIZATION;
    }
    let weights = solve_linear(&gram, &rhs);
    test.iter()
        .map(|row| {
            let score: f64 = parity_features(row)
                .iter()
                .zip(&weights)
                .map(|(feature, weight)| feature * weight)
                .sum();
            if score >= 0.0 { 1 } else { -1 }
        })
        .collect()
}

struct RffModel {
    weights: Vec<Vec<f64>>,
    biases: Vec<f64>,
    readout: Vec<f64>,
}

impl RffModel {
    fn new(seed: u64) -> Self {
        let mut rng = SmallRng::seeded(seed);
        let weights = (0..RFF_FEATURES)
            .map(|_| (0..QUBITS).map(|_| next_normal(&mut rng)).collect())
            .collect();
        let biases = (0..RFF_FEATURES)
            .map(|_| 2.0 * std::f64::consts::PI * next_uniform(&mut rng))
            .collect();
        Self {
            weights,
            biases,
            readout: vec![0.0; RFF_FEATURES + 1],
        }
    }

    fn encode(&self, row: &[u8]) -> Vec<f64> {
        let scale = (2.0 / RFF_FEATURES as f64).sqrt();
        let mut features: Vec<f64> = self
            .weights
            .iter()
            .zip(&self.biases)
            .map(|(weights, bias)| {
                let dot: f64 = weights
                    .iter()
                    .zip(row)
                    .map(|(weight, value)| weight * f64::from(*value))
                    .sum();
                scale * (dot + bias).cos()
            })
            .collect();
        features.push(1.0);
        features
    }

    fn fit(&mut self, rows: &[Vec<u8>], labels: &[i8]) {
        let encoded: Vec<Vec<f64>> = rows.iter().map(|row| self.encode(row)).collect();
        let count = rows.len() as f64;
        for _ in 0..RFF_EPOCHS {
            let mut gradient = [0.0; RFF_FEATURES + 1];
            for (features, &label) in encoded.iter().zip(labels) {
                let score: f64 = features
                    .iter()
                    .zip(&self.readout)
                    .map(|(feature, weight)| feature * weight)
                    .sum::<f64>();
                let error = sigmoid(score) - if label > 0 { 1.0 } else { 0.0 };
                for (index, value) in features.iter().enumerate() {
                    gradient[index] += error * value / count;
                }
            }
            for (index, &value) in gradient.iter().enumerate().take(RFF_FEATURES) {
                self.readout[index] -= RFF_LEARNING_RATE * (value + L2 * self.readout[index]);
            }
            self.readout[RFF_FEATURES] -= RFF_LEARNING_RATE * gradient[RFF_FEATURES];
        }
    }

    fn predict(&self, row: &[u8]) -> i8 {
        let features = self.encode(row);
        let score: f64 = features
            .iter()
            .zip(&self.readout)
            .map(|(feature, weight)| feature * weight)
            .sum();
        if score >= 0.0 { 1 } else { -1 }
    }

    fn parameter_count(&self) -> usize {
        RFF_FEATURES + 1
    }
}

struct Mlp {
    hidden_weights: Vec<Vec<f64>>,
    hidden_bias: Vec<f64>,
    output_weights: Vec<f64>,
    output_bias: f64,
}

impl Mlp {
    fn new(seed: u64) -> Self {
        let mut rng = SmallRng::seeded(seed);
        let input_scale = 1.0 / (QUBITS as f64).sqrt();
        let output_scale = 1.0 / (MLP_HIDDEN as f64).sqrt();
        Self {
            hidden_weights: (0..MLP_HIDDEN)
                .map(|_| {
                    (0..QUBITS)
                        .map(|_| next_normal(&mut rng) * input_scale)
                        .collect()
                })
                .collect(),
            hidden_bias: vec![0.0; MLP_HIDDEN],
            output_weights: (0..MLP_HIDDEN)
                .map(|_| next_normal(&mut rng) * output_scale)
                .collect(),
            output_bias: 0.0,
        }
    }

    fn forward(&self, row: &[u8]) -> (Vec<f64>, f64) {
        let hidden: Vec<f64> = (0..MLP_HIDDEN)
            .map(|unit| {
                let value: f64 = self.hidden_bias[unit]
                    + self.hidden_weights[unit]
                        .iter()
                        .zip(row)
                        .map(|(weight, feature)| weight * f64::from(*feature))
                        .sum::<f64>();
                value.tanh()
            })
            .collect();
        let output = self.output_bias
            + hidden
                .iter()
                .zip(&self.output_weights)
                .map(|(value, weight)| value * weight)
                .sum::<f64>();
        (hidden, output)
    }

    fn fit(&mut self, rows: &[Vec<u8>], labels: &[i8]) {
        let count = rows.len() as f64;
        for _ in 0..MLP_EPOCHS {
            let mut hidden_weight_grad = vec![vec![0.0; QUBITS]; MLP_HIDDEN];
            let mut hidden_bias_grad = [0.0; MLP_HIDDEN];
            let mut output_weight_grad = [0.0; MLP_HIDDEN];
            let mut output_bias_grad = 0.0;
            for (row, &label) in rows.iter().zip(labels) {
                let (hidden, output) = self.forward(row);
                let output_error = sigmoid(output) - if label > 0 { 1.0 } else { 0.0 };
                output_bias_grad += output_error / count;
                for unit in 0..MLP_HIDDEN {
                    output_weight_grad[unit] += output_error * hidden[unit] / count;
                    let hidden_error = output_error
                        * self.output_weights[unit]
                        * (1.0 - hidden[unit] * hidden[unit]);
                    hidden_bias_grad[unit] += hidden_error / count;
                    for (feature, &value) in row.iter().enumerate() {
                        hidden_weight_grad[unit][feature] +=
                            hidden_error * f64::from(value) / count;
                    }
                }
            }
            for unit in 0..MLP_HIDDEN {
                self.output_weights[unit] -=
                    MLP_LEARNING_RATE * (output_weight_grad[unit] + L2 * self.output_weights[unit]);
                self.hidden_bias[unit] -= MLP_LEARNING_RATE * hidden_bias_grad[unit];
                for (weight, &grad) in self.hidden_weights[unit]
                    .iter_mut()
                    .zip(&hidden_weight_grad[unit])
                {
                    *weight -= MLP_LEARNING_RATE * (grad + L2 * *weight);
                }
            }
            self.output_bias -= MLP_LEARNING_RATE * output_bias_grad;
        }
    }

    fn predict(&self, row: &[u8]) -> i8 {
        let (_, output) = self.forward(row);
        if sigmoid(output) >= 0.5 { 1 } else { -1 }
    }

    fn parameter_count(&self) -> usize {
        QUBITS * MLP_HIDDEN + MLP_HIDDEN + MLP_HIDDEN + 1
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
    let (train, train_labels, test, test_labels) = dataset();

    let pfic_masks: Vec<usize> = (0..PFIC_MASKS).collect();
    let (pfic_accuracy, pfic_ms) = measure(|| {
        let model = ParityFourierClassifier::fit_with_masks(
            &train,
            &train_labels,
            REGULARIZATION,
            &pfic_masks,
        )
        .unwrap();
        let predictions: Vec<i8> = test.iter().map(|row| model.predict(row).unwrap()).collect();
        accuracy(&predictions, &test_labels)
    });
    let pfic_parameters =
        ParityFourierClassifier::fit_with_masks(&train, &train_labels, REGULARIZATION, &pfic_masks)
            .unwrap()
            .parameter_count();

    let (parity_accuracy, parity_ms) = measure(|| {
        let predictions = classical_parity_ridge(&train, &train_labels, &test);
        accuracy(&predictions, &test_labels)
    });

    let (rff_accuracy, rff_ms) = measure(|| {
        let mut model = RffModel::new(SEED);
        model.fit(&train, &train_labels);
        let predictions: Vec<i8> = test.iter().map(|row| model.predict(row)).collect();
        accuracy(&predictions, &test_labels)
    });
    let rff_parameters = RffModel::new(SEED).parameter_count();

    let (mlp_accuracy, mlp_ms) = measure(|| {
        let mut model = Mlp::new(SEED);
        model.fit(&train, &train_labels);
        let predictions: Vec<i8> = test.iter().map(|row| model.predict(row)).collect();
        accuracy(&predictions, &test_labels)
    });
    let mlp_parameters = Mlp::new(SEED).parameter_count();

    let results = vec![
        (
            "pfic-quantum-ridge",
            pfic_parameters,
            pfic_accuracy,
            pfic_ms,
        ),
        (
            "classical-parity-ridge",
            parity_features(&train[0]).len(),
            parity_accuracy,
            parity_ms,
        ),
        (
            "random-fourier-logistic",
            rff_parameters,
            rff_accuracy,
            rff_ms,
        ),
        ("small-mlp", mlp_parameters, mlp_accuracy, mlp_ms),
    ];

    println!("model, parameters, held_out_accuracy, wall_time_ms");
    for (name, parameters, score, ms) in &results {
        println!("{name}, {parameters}, {score:.4}, {ms:.4}");
    }

    let artifact = json!({
        "schema_version": 1,
        "crate_version": env!("CARGO_PKG_VERSION"),
        "caveat": "Synthetic binary task. Wall time includes training and held-out prediction. Simulated quantum circuits are not quantum-hardware speedups.",
        "dataset": {
            "name": "six-bit linear parity",
            "description": "All 64 six-bit strings, shuffled with a fixed seed. Label is the parity of bits 0, 1, 2, and 3.",
            "seed": SEED,
            "train_rows": train.len(),
            "test_rows": test.len(),
        },
        "config": {
            "qubits_or_features": QUBITS,
            "repeats": REPEATS,
            "pfic_regularization": REGULARIZATION,
            "pfic_phase_angles": "pi/4 on every qubit",
            "pfic_masks": "0..15 (sixteen parity masks)",
            "rff_features": RFF_FEATURES,
            "rff_bandwidth": 1.0,
            "rff_epochs": RFF_EPOCHS,
            "rff_learning_rate": RFF_LEARNING_RATE,
            "mlp_hidden_units": MLP_HIDDEN,
            "mlp_epochs": MLP_EPOCHS,
            "mlp_learning_rate": MLP_LEARNING_RATE,
            "l2": L2,
        },
        "results": results.iter().map(|(name, parameters, score, ms)| json!({
            "model": name,
            "parameter_count": parameters,
            "held_out_accuracy": score,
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
