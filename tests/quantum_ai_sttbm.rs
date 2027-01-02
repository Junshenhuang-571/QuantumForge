use quantumforge::sttbm::{SttbmConfig, SttbmError, TensorTrainBornMachine};

fn ising_rows(beta: f64) -> Vec<(Vec<u8>, f64)> {
    let n_sites = 4usize;
    let states = 1usize << n_sites;
    let mut weights = vec![0.0f64; states];
    let mut total = 0.0;
    for (state, weight) in weights.iter_mut().enumerate() {
        let mut energy = 0.0;
        for site in 0..(n_sites - 1) {
            let spin_a = if (state >> site) & 1 == 1 { 1.0 } else { -1.0 };
            let spin_b = if (state >> (site + 1)) & 1 == 1 {
                1.0
            } else {
                -1.0
            };
            energy += spin_a * spin_b;
        }
        *weight = (beta * energy).exp();
        total += *weight;
    }
    weights
        .into_iter()
        .enumerate()
        .map(|(state, weight)| {
            let row = (0..n_sites)
                .map(|site| ((state >> site) & 1) as u8)
                .collect();
            (row, weight / total)
        })
        .collect()
}

fn sample(weights: &[(Vec<u8>, f64)], count: usize, seed: u64) -> Vec<Vec<u8>> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    };
    let mut rows = Vec::with_capacity(count);
    for _ in 0..count {
        let unit = ((next() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0;
        let mut cumulative = 0.0;
        let mut chosen = weights.last().unwrap().0.clone();
        for (row, probability) in weights {
            cumulative += probability;
            if unit <= cumulative {
                chosen = row.clone();
                break;
            }
        }
        rows.push(chosen);
    }
    rows
}

#[test]
fn distribution_is_normalized_and_nll_is_finite() {
    let weights = ising_rows(1.0);
    let train = sample(&weights, 256, 7);
    let test = sample(&weights, 64, 11);
    let config = SttbmConfig {
        bond_dim: 2,
        sweeps: 4,
        ..SttbmConfig::default()
    };
    let model = TensorTrainBornMachine::fit(&train, &config).unwrap();
    assert_eq!(model.n_sites(), 4);
    assert_eq!(model.bond_dim(), 2);
    assert!(model.parameter_count() > 0);
    let distribution = model.distribution().unwrap();
    assert_eq!(distribution.len(), 16);
    let total: f64 = distribution.iter().sum();
    assert!((total - 1.0).abs() < 1e-10);
    assert!(distribution.iter().all(|value| *value >= 0.0));
    let nll = model.mean_negative_log_likelihood(&test).unwrap();
    assert!(nll.is_finite());
    let uniform = (16.0f64).ln();
    assert!(nll < uniform);
}

#[test]
fn model_learns_correlated_support() {
    let train = vec![
        vec![0, 0, 0, 0],
        vec![0, 0, 0, 0],
        vec![1, 1, 1, 1],
        vec![1, 1, 1, 1],
    ];
    let config = SttbmConfig {
        bond_dim: 2,
        sweeps: 12,
        ..SttbmConfig::default()
    };
    let model = TensorTrainBornMachine::fit(&train, &config).unwrap();
    let aligned =
        model.probability(&[0, 0, 0, 0]).unwrap() + model.probability(&[1, 1, 1, 1]).unwrap();
    // Uniform mass would be 0.125; local sweeps concentrate most mass here.
    assert!(aligned > 0.8, "aligned mass was {aligned}");
}

#[test]
fn rejects_invalid_inputs_and_config() {
    let config = SttbmConfig::default();
    assert_eq!(
        TensorTrainBornMachine::fit(&[], &config),
        Err(SttbmError::EmptyDataset)
    );
    assert!(matches!(
        TensorTrainBornMachine::fit(&[vec![0, 0], vec![0, 1, 0]], &config),
        Err(SttbmError::RowWidthMismatch)
    ));
    assert!(matches!(
        TensorTrainBornMachine::fit(&[vec![0, 2]], &config),
        Err(SttbmError::NonBinaryFeature { index: 1, value: 2 })
    ));
    assert!(matches!(
        TensorTrainBornMachine::fit(
            &[vec![0, 1]],
            &SttbmConfig {
                bond_dim: 0,
                ..config.clone()
            }
        ),
        Err(SttbmError::InvalidBondDimension(0))
    ));
    assert!(matches!(
        TensorTrainBornMachine::fit(
            &[vec![0, 1]],
            &SttbmConfig {
                sweeps: 0,
                ..config.clone()
            }
        ),
        Err(SttbmError::InvalidSweeps(0))
    ));
    assert!(matches!(
        TensorTrainBornMachine::fit(
            &[vec![0, 1]],
            &SttbmConfig {
                regularization: -1.0,
                ..config
            }
        ),
        Err(SttbmError::InvalidHyperparameter { .. })
    ));
}
