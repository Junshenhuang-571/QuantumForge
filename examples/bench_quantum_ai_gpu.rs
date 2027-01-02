//! CPU versus GPU benchmark for the three quantum-AI frameworks.
//!
//! Requires the `gpu` feature:
//! `cargo run --release --features gpu --example bench_quantum_ai_gpu -- docs/artifacts/quantum-ai-gpu-benchmark.json`

use quantumforge::SmallRng;
use quantumforge::mfel::{MeasurementFeedbackEchoLearner, MfelConfig};
use quantumforge::pfic::ParityFourierClassifier;
use quantumforge::sttbm::{SttbmConfig, TensorTrainBornMachine};
use serde_json::json;
use std::time::Instant;

const SEED: u64 = 2027;
const REPEATS: usize = 5;

// PFIC task.
const PFIC_QUBITS: usize = 6;
const PFIC_TRAIN_ROWS: usize = 48;
const PFIC_MASKS: usize = 16;
const PFIC_REGULARIZATION: f64 = 1e-6;

// STTBM task.
const STTBM_BITS: usize = 8;
const STTBM_STATES: usize = 1 << STTBM_BITS;
const STTBM_TRAIN: usize = 1024;
const STTBM_TEST: usize = 1024;
const STTBM_BETA: f64 = 1.0;

// MFEL task.
const BURN_IN: usize = 100;
const TRAIN_STEPS: usize = 400;
const TEST_STEPS: usize = 100;
const TOTAL_STEPS: usize = TRAIN_STEPS + TEST_STEPS;
const WASHOUT: usize = 20;
const INPUT_LIMIT: f64 = 0.2;

fn next_uniform(rng: &mut SmallRng) -> f64 {
    ((rng.next_u64() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap());
    values[values.len() / 2]
}

fn measure(score: impl FnMut() -> f64) -> (f64, f64) {
    let mut score = score;
    let mut times = Vec::with_capacity(REPEATS);
    let mut last = 0.0;
    for _ in 0..REPEATS {
        let started = Instant::now();
        last = score();
        times.push(started.elapsed().as_secs_f64() * 1000.0);
    }
    (last, median(times))
}

fn parity_accuracy(predictions: &[i8], labels: &[i8]) -> f64 {
    predictions
        .iter()
        .zip(labels)
        .filter(|(prediction, label)| prediction == label)
        .count() as f64
        / labels.len() as f64
}

type PficDataset = (Vec<Vec<u8>>, Vec<i8>, Vec<Vec<u8>>, Vec<i8>);

fn pfic_dataset() -> PficDataset {
    let mut rows: Vec<Vec<u8>> = (0..(1u32 << PFIC_QUBITS))
        .map(|value| {
            (0..PFIC_QUBITS)
                .map(|bit| ((value >> bit) & 1) as u8)
                .collect()
        })
        .collect();
    let mut labels: Vec<i8> = rows
        .iter()
        .map(|row| {
            if row[..4].iter().sum::<u8>() % 2 == 0 {
                1
            } else {
                -1
            }
        })
        .collect();
    let mut rng = SmallRng::seeded(SEED);
    for index in (1..rows.len()).rev() {
        let other = (rng.next_u64() as usize) % (index + 1);
        rows.swap(index, other);
        labels.swap(index, other);
    }
    let test_rows = rows.split_off(PFIC_TRAIN_ROWS);
    let test_labels = labels.split_off(PFIC_TRAIN_ROWS);
    (rows, labels, test_rows, test_labels)
}

fn ising_index_bits(state: usize) -> Vec<u8> {
    (0..STTBM_BITS)
        .map(|site| ((state >> site) & 1) as u8)
        .collect()
}

fn ising_distribution() -> Vec<f64> {
    let mut weights = vec![0.0f64; STTBM_STATES];
    let mut total = 0.0;
    for (state, weight) in weights.iter_mut().enumerate() {
        let mut energy = 0.0;
        for site in 0..STTBM_BITS {
            let next = (site + 1) % STTBM_BITS;
            let spin_a = if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
            let spin_b = if (state >> next) & 1 == 1 { 1.0 } else { -1.0 };
            energy += spin_a * spin_b;
        }
        *weight = (STTBM_BETA * energy).exp();
        total += *weight;
    }
    for weight in &mut weights {
        *weight /= total;
    }
    weights
}

fn ising_samples(exact: &[f64], count: usize, rng: &mut SmallRng) -> Vec<Vec<u8>> {
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let unit = next_uniform(rng);
        let mut cumulative = 0.0;
        let mut chosen = STTBM_STATES - 1;
        for (state, probability) in exact.iter().enumerate() {
            cumulative += probability;
            if unit <= cumulative {
                chosen = state;
                break;
            }
        }
        rows.push(ising_index_bits(chosen));
    }
    rows
}

fn narma_series(total: usize) -> (Vec<f64>, Vec<f64>) {
    let mut rng = SmallRng::seeded(SEED);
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

fn scaling_rows() -> Vec<serde_json::Value> {
    let mut rows = Vec::new();

    // PFIC at 10 qubits with 512 training rows and 512 held-out rows.
    let mut pfic_rows: Vec<Vec<u8>> = (0..1024u32)
        .map(|value| (0..10usize).map(|bit| ((value >> bit) & 1) as u8).collect())
        .collect();
    let mut pfic_labels: Vec<i8> = pfic_rows
        .iter()
        .map(|row| {
            if row[..4].iter().sum::<u8>() % 2 == 0 {
                1
            } else {
                -1
            }
        })
        .collect();
    let mut rng = SmallRng::seeded(SEED);
    for index in (1..pfic_rows.len()).rev() {
        let other = (rng.next_u64() as usize) % (index + 1);
        pfic_rows.swap(index, other);
        pfic_labels.swap(index, other);
    }
    let pfic_test_rows = pfic_rows.split_off(512);
    let pfic_test_labels = pfic_labels.split_off(512);
    let masks: Vec<usize> = (0..PFIC_MASKS).collect();
    let (cpu_score, cpu_ms) = measure(|| {
        let model = ParityFourierClassifier::fit_with_masks(
            &pfic_rows,
            &pfic_labels,
            PFIC_REGULARIZATION,
            &masks,
        )
        .unwrap();
        let predictions: Vec<i8> = pfic_test_rows
            .iter()
            .map(|row| model.predict(row).unwrap())
            .collect();
        parity_accuracy(&predictions, &pfic_test_labels)
    });
    let (gpu_score, gpu_ms) = measure(|| {
        let model = ParityFourierClassifier::fit_with_masks_gpu(
            &pfic_rows,
            &pfic_labels,
            PFIC_REGULARIZATION,
            &masks,
        )
        .unwrap();
        let scores = model.decision_functions_gpu(&pfic_test_rows).unwrap();
        let predictions: Vec<i8> = scores
            .iter()
            .map(|score| if *score >= 0.0 { 1 } else { -1 })
            .collect();
        parity_accuracy(&predictions, &pfic_test_labels)
    });
    rows.push(json!({
        "framework": "PFIC",
        "config": "10 qubits, 512 train rows, 512 held-out rows, 16 masks",
        "timed": "fit+scoring",
        "cpu_score": cpu_score,
        "gpu_score": gpu_score,
        "cpu_ms": cpu_ms,
        "gpu_ms": gpu_ms,
    }));

    // STTBM full fit plus scoring against the CPU sweep path.
    for &bits in &[8usize, 12, 14, 16, 18, 20] {
        let states = 1usize << bits;
        let mut weights = vec![0.0f64; states];
        let mut total = 0.0;
        for (state, weight) in weights.iter_mut().enumerate() {
            let mut energy = 0.0f64;
            for site in 0..bits {
                let next = (site + 1) % bits;
                let spin_a = if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
                let spin_b = if (state >> next) & 1 == 1 { 1.0 } else { -1.0 };
                energy += spin_a * spin_b;
            }
            *weight = energy.exp();
            total += *weight;
        }
        for weight in &mut weights {
            *weight /= total;
        }
        let mut rng = SmallRng::seeded(SEED);
        let sample = |count: usize, rng: &mut SmallRng| -> Vec<Vec<u8>> {
            let mut out = Vec::with_capacity(count);
            for _ in 0..count {
                let unit = next_uniform(rng);
                let mut cumulative = 0.0;
                let mut chosen = states - 1;
                for (state, probability) in weights.iter().enumerate() {
                    cumulative += probability;
                    if unit <= cumulative {
                        chosen = state;
                        break;
                    }
                }
                out.push((0..bits).map(|site| ((chosen >> site) & 1) as u8).collect());
            }
            out
        };
        let train = sample(512, &mut rng);
        let test = sample(512, &mut rng);
        let config = SttbmConfig {
            bond_dim: 2,
            sweeps: 2,
            regularization: 1e-6,
            smoothing: 0.05,
            seed: SEED,
        };
        let (cpu_score, cpu_ms) = measure(|| {
            let model = TensorTrainBornMachine::fit(&train, &config).unwrap();
            model.mean_negative_log_likelihood(&test).unwrap()
        });
        let (gpu_score, gpu_ms) = measure(|| {
            let model = TensorTrainBornMachine::fit_gpu(&train, &config).unwrap();
            model.mean_negative_log_likelihood_gpu(&test).unwrap()
        });
        rows.push(json!({
            "framework": "STTBM",
            "config": format!("{bits} sites, bond 2, 2 sweeps, 512 train + 512 held-out samples"),
            "timed": "fit+scoring",
            "cpu_score": cpu_score,
            "gpu_score": gpu_score,
            "cpu_ms": cpu_ms,
            "gpu_ms": gpu_ms,
        }));
    }

    // MFEL at 8 qubits and 64 shots over 200 train and 100 held-out steps.
    let (inputs, targets) = narma_series(300);
    let big_config = MfelConfig {
        qubits: 8,
        shots: 64,
        layers: 2,
        seed: SEED,
        washout: WASHOUT,
        input_scale: 5.0,
        feedback_learning_rate: 0.01,
        feedback_decay: 0.9,
        readout_regularization: 1e-3,
        readout_forgetting: 1.0,
    };
    let big_parameters = MeasurementFeedbackEchoLearner::new(big_config.clone())
        .unwrap()
        .parameter_count();
    let (cpu_score, cpu_ms) = measure(|| {
        let mut learner = MeasurementFeedbackEchoLearner::new(big_config.clone()).unwrap();
        learner.train(&inputs[..200], &targets[..200]).unwrap();
        let predictions = learner.predict_series(&inputs[200..]).unwrap();
        rmse(&predictions, &targets[200..])
    });
    let (gpu_score, gpu_ms) = measure(|| {
        let mut learner = MeasurementFeedbackEchoLearner::new(big_config.clone()).unwrap();
        let mut engine = learner.gpu_engine().unwrap();
        learner
            .train_gpu(&inputs[..200], &targets[..200], &mut engine)
            .unwrap();
        let predictions = learner
            .predict_series_gpu(&inputs[200..], &mut engine)
            .unwrap();
        rmse(&predictions, &targets[200..])
    });
    rows.push(json!({
        "framework": "MFEL",
        "config": format!("8 qubits, 64 shots, 200 train + 100 held-out steps, {big_parameters} parameters"),
        "timed": "train+predict",
        "cpu_score": cpu_score,
        "gpu_score": gpu_score,
        "cpu_ms": cpu_ms,
        "gpu_ms": gpu_ms,
    }));
    rows
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ---------------------------------------------------------------- PFIC
    let (pfic_train, pfic_train_labels, pfic_test, pfic_test_labels) = pfic_dataset();
    let masks: Vec<usize> = (0..PFIC_MASKS).collect();

    let (pfic_cpu_score, pfic_cpu_ms) = measure(|| {
        let model = ParityFourierClassifier::fit_with_masks(
            &pfic_train,
            &pfic_train_labels,
            PFIC_REGULARIZATION,
            &masks,
        )
        .unwrap();
        let predictions: Vec<i8> = pfic_test
            .iter()
            .map(|row| model.predict(row).unwrap())
            .collect();
        parity_accuracy(&predictions, &pfic_test_labels)
    });

    let (pfic_gpu_score, pfic_gpu_ms) = measure(|| {
        let model = ParityFourierClassifier::fit_with_masks_gpu(
            &pfic_train,
            &pfic_train_labels,
            PFIC_REGULARIZATION,
            &masks,
        )
        .unwrap();
        let scores = model.decision_functions_gpu(&pfic_test).unwrap();
        let predictions: Vec<i8> = scores
            .iter()
            .map(|score| if *score >= 0.0 { 1 } else { -1 })
            .collect();
        parity_accuracy(&predictions, &pfic_test_labels)
    });

    // --------------------------------------------------------------- STTBM
    let exact = ising_distribution();
    let mut rng = SmallRng::seeded(SEED);
    let sttbm_train = ising_samples(&exact, STTBM_TRAIN, &mut rng);
    let sttbm_test = ising_samples(&exact, STTBM_TEST, &mut rng);
    let sttbm_config = SttbmConfig {
        bond_dim: 2,
        sweeps: 6,
        regularization: 1e-6,
        smoothing: 0.05,
        seed: SEED,
    };

    let (sttbm_cpu_score, sttbm_cpu_ms) = measure(|| {
        let model = TensorTrainBornMachine::fit(&sttbm_train, &sttbm_config).unwrap();
        model.mean_negative_log_likelihood(&sttbm_test).unwrap()
    });

    let (sttbm_gpu_score, sttbm_gpu_ms) = measure(|| {
        let model = TensorTrainBornMachine::fit_gpu(&sttbm_train, &sttbm_config).unwrap();
        model.mean_negative_log_likelihood_gpu(&sttbm_test).unwrap()
    });

    let sttbm_parameters = TensorTrainBornMachine::fit(&sttbm_train, &sttbm_config)
        .unwrap()
        .parameter_count();

    // ---------------------------------------------------------------- MFEL
    let (inputs, targets) = narma_series(TOTAL_STEPS);
    let train_inputs = &inputs[..TRAIN_STEPS];
    let train_targets = &targets[..TRAIN_STEPS];
    let test_inputs = &inputs[TRAIN_STEPS..];
    let test_targets = &targets[TRAIN_STEPS..];
    let mfel_config = MfelConfig {
        qubits: 4,
        shots: 16,
        layers: 2,
        seed: SEED,
        washout: WASHOUT,
        input_scale: 5.0,
        feedback_learning_rate: 0.01,
        feedback_decay: 0.9,
        readout_regularization: 1e-3,
        readout_forgetting: 1.0,
    };
    let mfel_parameters =
        MeasurementFeedbackEchoLearner::new(mfel_config.clone())?.parameter_count();

    let (mfel_cpu_score, mfel_cpu_ms) = measure(|| {
        let mut learner = MeasurementFeedbackEchoLearner::new(mfel_config.clone()).unwrap();
        learner.train(train_inputs, train_targets).unwrap();
        let predictions = learner.predict_series(test_inputs).unwrap();
        rmse(&predictions, test_targets)
    });

    let (mfel_gpu_score, mfel_gpu_ms) = measure(|| {
        let mut learner = MeasurementFeedbackEchoLearner::new(mfel_config.clone()).unwrap();
        let mut engine = learner.gpu_engine().unwrap();
        learner
            .train_gpu(train_inputs, train_targets, &mut engine)
            .unwrap();
        let predictions = learner
            .predict_series_gpu(test_inputs, &mut engine)
            .unwrap();
        rmse(&predictions, test_targets)
    });

    let mut rows = vec![
        json!({
            "framework": "PFIC",
            "path": "cpu",
            "parameter_count": PFIC_MASKS,
            "held_out_metric": "accuracy",
            "held_out_score": pfic_cpu_score,
            "wall_time_ms": pfic_cpu_ms,
        }),
        json!({
            "framework": "PFIC",
            "path": "gpu",
            "parameter_count": PFIC_MASKS,
            "held_out_metric": "accuracy",
            "held_out_score": pfic_gpu_score,
            "wall_time_ms": pfic_gpu_ms,
        }),
        json!({
            "framework": "STTBM",
            "path": "cpu",
            "parameter_count": sttbm_parameters,
            "held_out_metric": "negative_log_likelihood_nats",
            "held_out_score": sttbm_cpu_score,
            "wall_time_ms": sttbm_cpu_ms,
        }),
        json!({
            "framework": "STTBM",
            "path": "gpu",
            "parameter_count": sttbm_parameters,
            "held_out_metric": "negative_log_likelihood_nats",
            "held_out_score": sttbm_gpu_score,
            "wall_time_ms": sttbm_gpu_ms,
        }),
        json!({
            "framework": "MFEL",
            "path": "cpu",
            "parameter_count": mfel_parameters,
            "held_out_metric": "rmse",
            "held_out_score": mfel_cpu_score,
            "wall_time_ms": mfel_cpu_ms,
        }),
        json!({
            "framework": "MFEL",
            "path": "gpu",
            "parameter_count": mfel_parameters,
            "held_out_metric": "rmse",
            "held_out_score": mfel_gpu_score,
            "wall_time_ms": mfel_gpu_ms,
        }),
    ];
    let order = |row: &serde_json::Value| {
        row["framework"]
            .as_str()
            .map(|value| value.to_owned())
            .unwrap_or_default()
    };
    rows.sort_by_key(order);

    println!("framework, path, parameters, metric, held_out_score, wall_time_ms");
    for row in &rows {
        println!(
            "{}, {}, {}, {}, {:.4}, {:.4}",
            row["framework"].as_str().unwrap(),
            row["path"].as_str().unwrap(),
            row["parameter_count"],
            row["held_out_metric"].as_str().unwrap(),
            row["held_out_score"].as_f64().unwrap(),
            row["wall_time_ms"].as_f64().unwrap(),
        );
    }

    let artifact = json!({
        "schema_version": 1,
        "crate_version": env!("CARGO_PKG_VERSION"),
        "caveat": "CPU and GPU both simulate on classical hardware. GPU results are not quantum-hardware speedups. STTBM fit_gpu keeps cores and targets resident on the GPU, forms the local normal matrix inside the row kernel, and keeps the small solve and SVD on the host. Wall time includes training and held-out scoring, median of 5 runs.",
        "config": {
            "seed": SEED,
            "repeats": REPEATS,
            "pfic": {
                "qubits": PFIC_QUBITS,
                "train_rows": PFIC_TRAIN_ROWS,
                "masks": PFIC_MASKS,
                "regularization": PFIC_REGULARIZATION,
            },
            "sttbm": {
                "bits": STTBM_BITS,
                "train_samples": STTBM_TRAIN,
                "test_samples": STTBM_TEST,
                "beta": STTBM_BETA,
                "bond_dim": 2,
                "sweeps": 6,
            },
            "mfel": {
                "qubits": 4,
                "shots": 16,
                "layers": 2,
                "washout": WASHOUT,
                "train_steps": TRAIN_STEPS,
                "test_steps": TEST_STEPS,
            },
        },
        "results": rows,
    });
    let text = serde_json::to_string_pretty(&artifact)?;
    if let Some(path) = std::env::args().nth(1) {
        std::fs::write(path, format!("{text}\n"))?;
    }
    let scaling = scaling_rows();
    println!("scaling: framework, config, cpu_ms, gpu_ms, cpu_score, gpu_score");
    for row in &scaling {
        println!(
            "{}, {}, {:.4}, {:.4}, {:.4}, {:.4}",
            row["framework"].as_str().unwrap(),
            row["config"].as_str().unwrap(),
            row["cpu_ms"].as_f64().unwrap(),
            row["gpu_ms"].as_f64().unwrap(),
            row["cpu_score"].as_f64().unwrap(),
            row["gpu_score"].as_f64().unwrap(),
        );
    }
    let mut artifact = artifact;
    if let Some(object) = artifact.as_object_mut() {
        object.insert("scaling".to_owned(), json!(scaling));
    }
    let text = serde_json::to_string_pretty(&artifact)?;
    if let Some(path) = std::env::args().nth(1) {
        std::fs::write(path, format!("{text}\n"))?;
    }
    println!("{text}");
    Ok(())
}
