use quantumforge::SmallRng;
use quantumforge::sttbm::{SttbmConfig, TensorTrainBornMachine};
use serde_json::json;
use std::time::Instant;

const QUBITS: usize = 8;
const SEED: u64 = 2027;
const TRAIN_SAMPLES: usize = 1024;
const TEST_SAMPLES: usize = 1024;
const REPEATS: usize = 5;
const BETA: f64 = 1.0;

const STTBM_BOND: usize = 2;
const STTBM_SWEEPS: usize = 6;
const STTBM_REGULARIZATION: f64 = 1e-6;
const STTBM_SMOOTHING: f64 = 0.05;

const BIGRAM_ALPHA: f64 = 1.0;

const RBM_HIDDEN: usize = 4;
const RBM_EPOCHS: usize = 200;
const RBM_LEARNING_RATE: f64 = 0.1;
const RBM_L2: f64 = 1e-4;

const MLP_HIDDEN: usize = 8;
const MLP_EPOCHS: usize = 1000;
const MLP_LEARNING_RATE: f64 = 0.5;
const MLP_L2: f64 = 1e-4;

const STATES: usize = 1 << QUBITS;

fn next_uniform(rng: &mut SmallRng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
}

fn next_normal(rng: &mut SmallRng) -> f64 {
    let first = next_uniform(rng);
    let second = next_uniform(rng);
    (-2.0 * first.ln()).sqrt() * (2.0 * std::f64::consts::PI * second).cos()
}

fn index_bits(state: usize) -> Vec<u8> {
    (0..QUBITS)
        .map(|site| ((state >> site) & 1) as u8)
        .collect()
}

fn row_index(row: &[u8]) -> usize {
    row.iter().enumerate().fold(0usize, |index, (site, &bit)| {
        index | (usize::from(bit) << site)
    })
}

/// Exact distribution of a periodic 8-bit Ising ring:
/// `p(x) proportional to exp(beta * sum_i s_i s_{i+1})`.
fn exact_distribution() -> Vec<f64> {
    let mut weights = vec![0.0f64; STATES];
    let mut total = 0.0;
    for (state, weight) in weights.iter_mut().enumerate() {
        let mut energy = 0.0;
        for site in 0..QUBITS {
            let next = (site + 1) % QUBITS;
            let spin_a = if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
            let spin_b = if (state >> next) & 1 == 1 { 1.0 } else { -1.0 };
            energy += spin_a * spin_b;
        }
        *weight = (BETA * energy).exp();
        total += *weight;
    }
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

fn sample_dataset(exact: &[f64], count: usize, rng: &mut SmallRng) -> Vec<Vec<u8>> {
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let unit = next_uniform(rng);
        let mut cumulative = 0.0;
        let mut chosen = STATES - 1;
        for (state, probability) in exact.iter().enumerate() {
            cumulative += probability;
            if unit <= cumulative {
                chosen = state;
                break;
            }
        }
        rows.push(index_bits(chosen));
    }
    rows
}

fn empirical_counts(rows: &[Vec<u8>]) -> Vec<f64> {
    let mut counts = vec![0.0f64; STATES];
    for row in rows {
        counts[row_index(row)] += 1.0;
    }
    counts
}

fn nll_from_distribution(distribution: &[f64], rows: &[Vec<u8>]) -> f64 {
    let mut total = 0.0;
    for row in rows {
        let probability = distribution[row_index(row)].max(1e-300);
        total -= probability.ln();
    }
    total / rows.len() as f64
}

fn softmax_logits(logits: &[f64]) -> Vec<f64> {
    let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let weights: Vec<f64> = logits.iter().map(|logit| (logit - max).exp()).collect();
    let total: f64 = weights.iter().sum();
    weights.into_iter().map(|weight| weight / total).collect()
}

fn sigmoid(value: f64) -> f64 {
    if value >= 0.0 {
        1.0 / (1.0 + (-value).exp())
    } else {
        let exp = value.exp();
        exp / (1.0 + exp)
    }
}

fn softplus(value: f64) -> f64 {
    if value > 0.0 {
        value + (-value).exp().ln_1p()
    } else {
        value.exp().ln_1p()
    }
}

// ---------------------------------------------------------------- bigram model

struct Bigram {
    initial: [f64; 2],
    transitions: [[f64; 2]; 2],
}

impl Bigram {
    fn fit(rows: &[Vec<u8>], alpha: f64) -> Self {
        let mut first = [0.0f64; 2];
        let mut transition_counts = [[0.0f64; 2]; 2];
        for row in rows {
            first[usize::from(row[0])] += 1.0;
            for site in 1..QUBITS {
                let previous = usize::from(row[site - 1]);
                let current = usize::from(row[site]);
                transition_counts[previous][current] += 1.0;
            }
        }
        let first_total = first[0] + first[1] + 2.0 * alpha;
        let initial = [
            (first[0] + alpha) / first_total,
            (first[1] + alpha) / first_total,
        ];
        let mut transitions = [[0.0f64; 2]; 2];
        for previous in 0..2 {
            let total =
                transition_counts[previous][0] + transition_counts[previous][1] + 2.0 * alpha;
            for current in 0..2 {
                transitions[previous][current] =
                    (transition_counts[previous][current] + alpha) / total;
            }
        }
        Self {
            initial,
            transitions,
        }
    }

    fn nll(&self, rows: &[Vec<u8>]) -> f64 {
        let mut total = 0.0;
        for row in rows {
            total -= self.initial[usize::from(row[0])].ln();
            for site in 1..QUBITS {
                let previous = usize::from(row[site - 1]);
                let current = usize::from(row[site]);
                total -= self.transitions[previous][current].ln();
            }
        }
        total / rows.len() as f64
    }

    fn parameter_count() -> usize {
        1 + 2 * (QUBITS - 1)
    }
}

// -------------------------------------------------------------------- RBM model

struct Rbm {
    visible_bias: Vec<f64>,
    hidden_bias: Vec<f64>,
    weights: Vec<Vec<f64>>,
}

impl Rbm {
    fn new(rng: &mut SmallRng) -> Self {
        Self {
            visible_bias: vec![0.0; QUBITS],
            hidden_bias: vec![0.0; RBM_HIDDEN],
            weights: (0..RBM_HIDDEN)
                .map(|_| (0..QUBITS).map(|_| next_normal(rng) * 0.1).collect())
                .collect(),
        }
    }

    fn log_unnormalized(&self, row: &[u8]) -> f64 {
        let mut value = 0.0;
        for (site, &bit) in row.iter().enumerate() {
            if bit == 1 {
                value += self.visible_bias[site];
            }
        }
        for hidden in 0..RBM_HIDDEN {
            let mut activation = self.hidden_bias[hidden];
            for (site, &bit) in row.iter().enumerate() {
                if bit == 1 {
                    activation += self.weights[hidden][site];
                }
            }
            value += softplus(activation);
        }
        value
    }

    fn distribution(&self) -> Vec<f64> {
        let logits: Vec<f64> = (0..STATES)
            .map(|state| self.log_unnormalized(&index_bits(state)))
            .collect();
        softmax_logits(&logits)
    }

    fn fit(&mut self, counts: &[f64]) {
        let sample_count = counts.iter().sum::<f64>();
        let target: Vec<f64> = counts.iter().map(|count| count / sample_count).collect();
        let all_rows: Vec<Vec<u8>> = (0..STATES).map(index_bits).collect();
        for _ in 0..RBM_EPOCHS {
            let probabilities = self.distribution();
            let mut visible_grad = [0.0f64; QUBITS];
            let mut hidden_grad = [0.0f64; RBM_HIDDEN];
            let mut weight_grad = vec![vec![0.0f64; QUBITS]; RBM_HIDDEN];
            for state in 0..STATES {
                let difference = target[state] - probabilities[state];
                let row = &all_rows[state];
                for (site, &bit) in row.iter().enumerate() {
                    if bit == 1 {
                        visible_grad[site] += difference;
                    }
                }
                for hidden in 0..RBM_HIDDEN {
                    let mut activation = self.hidden_bias[hidden];
                    for (site, &bit) in row.iter().enumerate() {
                        if bit == 1 {
                            activation += self.weights[hidden][site];
                        }
                    }
                    let hidden_probability = sigmoid(activation);
                    hidden_grad[hidden] += difference * hidden_probability;
                    for (site, &bit) in row.iter().enumerate() {
                        if bit == 1 {
                            weight_grad[hidden][site] += difference * hidden_probability;
                        }
                    }
                }
            }
            for (bias, &gradient) in self.visible_bias.iter_mut().zip(&visible_grad) {
                *bias += RBM_LEARNING_RATE * gradient;
            }
            for hidden in 0..RBM_HIDDEN {
                self.hidden_bias[hidden] += RBM_LEARNING_RATE * hidden_grad[hidden];
                for (weight, &gradient) in self.weights[hidden].iter_mut().zip(&weight_grad[hidden])
                {
                    *weight += RBM_LEARNING_RATE * (gradient - RBM_L2 * *weight);
                }
            }
        }
    }

    fn parameter_count() -> usize {
        QUBITS * RBM_HIDDEN + QUBITS + RBM_HIDDEN
    }
}

// -------------------------------------------------------------- MLP energy model

struct MlpEnergy {
    hidden_weights: Vec<Vec<f64>>,
    hidden_bias: Vec<f64>,
    output_weights: Vec<f64>,
    output_bias: f64,
}

impl MlpEnergy {
    fn new(rng: &mut SmallRng) -> Self {
        let input_scale = 1.0 / (QUBITS as f64).sqrt();
        let output_scale = 1.0 / (MLP_HIDDEN as f64).sqrt();
        Self {
            hidden_weights: (0..MLP_HIDDEN)
                .map(|_| {
                    (0..QUBITS)
                        .map(|_| next_normal(rng) * input_scale)
                        .collect()
                })
                .collect(),
            hidden_bias: vec![0.0; MLP_HIDDEN],
            output_weights: (0..MLP_HIDDEN)
                .map(|_| next_normal(rng) * output_scale)
                .collect(),
            output_bias: 0.0,
        }
    }

    fn hidden(&self, row: &[u8]) -> Vec<f64> {
        (0..MLP_HIDDEN)
            .map(|unit| {
                let value: f64 = self.hidden_bias[unit]
                    + self.hidden_weights[unit]
                        .iter()
                        .zip(row)
                        .map(|(weight, feature)| weight * f64::from(*feature))
                        .sum::<f64>();
                value.tanh()
            })
            .collect()
    }

    fn energy(&self, hidden: &[f64]) -> f64 {
        self.output_bias
            + hidden
                .iter()
                .zip(&self.output_weights)
                .map(|(value, weight)| value * weight)
                .sum::<f64>()
    }

    fn distribution(&self) -> Vec<f64> {
        let logits: Vec<f64> = (0..STATES)
            .map(|state| {
                let row = index_bits(state);
                let hidden = self.hidden(&row);
                self.energy(&hidden)
            })
            .collect();
        softmax_logits(&logits)
    }

    fn fit(&mut self, counts: &[f64]) {
        let sample_count = counts.iter().sum::<f64>();
        let target: Vec<f64> = counts.iter().map(|count| count / sample_count).collect();
        let all_rows: Vec<Vec<u8>> = (0..STATES).map(index_bits).collect();
        for _ in 0..MLP_EPOCHS {
            let probabilities = self.distribution();
            let mut hidden_weight_grad = vec![vec![0.0f64; QUBITS]; MLP_HIDDEN];
            let mut hidden_bias_grad = [0.0f64; MLP_HIDDEN];
            let mut output_weight_grad = [0.0f64; MLP_HIDDEN];
            let mut output_bias_grad = 0.0;
            for state in 0..STATES {
                let difference = probabilities[state] - target[state];
                let row = &all_rows[state];
                let hidden = self.hidden(row);
                output_bias_grad += difference;
                for unit in 0..MLP_HIDDEN {
                    output_weight_grad[unit] += difference * hidden[unit];
                    let delta = difference
                        * self.output_weights[unit]
                        * (1.0 - hidden[unit] * hidden[unit]);
                    hidden_bias_grad[unit] += delta;
                    for (site, &bit) in row.iter().enumerate() {
                        if bit == 1 {
                            hidden_weight_grad[unit][site] += delta;
                        }
                    }
                }
            }
            for unit in 0..MLP_HIDDEN {
                self.output_weights[unit] -= MLP_LEARNING_RATE
                    * (output_weight_grad[unit] + MLP_L2 * self.output_weights[unit]);
                self.hidden_bias[unit] -= MLP_LEARNING_RATE * hidden_bias_grad[unit];
                for (weight, &gradient) in self.hidden_weights[unit]
                    .iter_mut()
                    .zip(&hidden_weight_grad[unit])
                {
                    *weight -= MLP_LEARNING_RATE * (gradient + MLP_L2 * *weight);
                }
            }
            self.output_bias -= MLP_LEARNING_RATE * output_bias_grad;
        }
    }

    fn parameter_count() -> usize {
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
    let exact = exact_distribution();
    let mut rng = SmallRng::seeded(SEED);
    let train = sample_dataset(&exact, TRAIN_SAMPLES, &mut rng);
    let test = sample_dataset(&exact, TEST_SAMPLES, &mut rng);

    // Reference: negative log-likelihood of the generating distribution.
    let exact_nll = nll_from_distribution(&exact, &test);

    let train_counts = empirical_counts(&train);

    let config = SttbmConfig {
        bond_dim: STTBM_BOND,
        sweeps: STTBM_SWEEPS,
        regularization: STTBM_REGULARIZATION,
        smoothing: STTBM_SMOOTHING,
        seed: SEED,
    };
    let reference_model = TensorTrainBornMachine::fit(&train, &config)?;
    let sttbm_parameters = reference_model.parameter_count();

    let (sttbm_nll, sttbm_ms) = measure(|| {
        let model = TensorTrainBornMachine::fit(&train, &config).unwrap();
        model.mean_negative_log_likelihood(&test).unwrap()
    });

    let (bigram_nll, bigram_ms) = measure(|| {
        let model = Bigram::fit(&train, BIGRAM_ALPHA);
        model.nll(&test)
    });

    let rbm_parameters = Rbm::parameter_count();
    let (rbm_nll, rbm_ms) = measure(|| {
        let mut model = Rbm::new(&mut SmallRng::seeded(SEED));
        model.fit(&train_counts);
        let distribution = model.distribution();
        nll_from_distribution(&distribution, &test)
    });

    let mlp_parameters = MlpEnergy::parameter_count();
    let (mlp_nll, mlp_ms) = measure(|| {
        let mut model = MlpEnergy::new(&mut SmallRng::seeded(SEED));
        model.fit(&train_counts);
        let distribution = model.distribution();
        nll_from_distribution(&distribution, &test)
    });

    let results = vec![
        ("sttbm-mps", sttbm_parameters, sttbm_nll, sttbm_ms),
        (
            "classical-bigram",
            Bigram::parameter_count(),
            bigram_nll,
            bigram_ms,
        ),
        ("classical-rbm", rbm_parameters, rbm_nll, rbm_ms),
        ("classical-mlp-energy", mlp_parameters, mlp_nll, mlp_ms),
    ];

    println!("model, parameters, held_out_nll_nats, wall_time_ms");
    for (name, parameters, score, ms) in &results {
        println!("{name}, {parameters}, {score:.4}, {ms:.4}");
    }
    println!("exact-generation-reference, 0, {exact_nll:.4}, 0.0000");

    let artifact = json!({
        "schema_version": 1,
        "crate_version": env!("CARGO_PKG_VERSION"),
        "caveat": "Synthetic binary distribution. Lower held-out NLL is better. Wall time includes training and held-out scoring. The tensor-network model is simulated exactly on the CPU; this is not a quantum-hardware speedup.",
        "dataset": {
            "name": "eight-bit Ising ring",
            "description": "Periodic 8-bit ring with p(x) proportional to exp(beta * sum_i s_i s_{i+1}), where s_i = 2 x_i - 1. Sampled with a fixed seed.",
            "seed": SEED,
            "beta": BETA,
            "train_samples": train.len(),
            "test_samples": test.len(),
        },
        "config": {
            "bits": QUBITS,
            "repeats": REPEATS,
            "sttbm_bond_dim": STTBM_BOND,
            "sttbm_sweeps": STTBM_SWEEPS,
            "sttbm_regularization": STTBM_REGULARIZATION,
            "sttbm_smoothing": STTBM_SMOOTHING,
            "bigram_laplace_alpha": BIGRAM_ALPHA,
            "rbm_hidden_units": RBM_HIDDEN,
            "rbm_epochs": RBM_EPOCHS,
            "rbm_learning_rate": RBM_LEARNING_RATE,
            "mlp_hidden_units": MLP_HIDDEN,
            "mlp_epochs": MLP_EPOCHS,
            "mlp_learning_rate": MLP_LEARNING_RATE,
            "l2": RBM_L2,
        },
        "reference": {
            "exact_generation_nll_nats": exact_nll,
            "uniform_nll_nats": (STATES as f64).ln(),
        },
        "results": results.iter().map(|(name, parameters, score, ms)| json!({
            "model": name,
            "parameter_count": parameters,
            "held_out_nll_nats": score,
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
