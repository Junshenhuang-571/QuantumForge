use quantumforge::pfic::{ParityFourierClassifier, PficError, parity_fourier_features};

fn parity(input: &[u8]) -> i8 {
    if input.iter().sum::<u8>() % 2 == 0 {
        1
    } else {
        -1
    }
}

#[test]
fn features_have_constant_entry_and_match_one_qubit_parity() {
    let features = parity_fourier_features(&[0]).unwrap();
    assert_eq!(features.len(), 2);
    assert!((features[0] - 1.0).abs() < 1e-12);
    assert!((features[1] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);

    let flipped = parity_fourier_features(&[1]).unwrap();
    assert!((flipped[0] - 1.0).abs() < 1e-12);
    assert!((flipped[1] + std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);

    let wider = parity_fourier_features(&[1, 0, 1]).unwrap();
    assert_eq!(wider.len(), 8);
    assert!((wider[0] - 1.0).abs() < 1e-12);
    assert!(wider.iter().all(|value| value.abs() <= 1.0 + 1e-12));
}

#[test]
fn classifier_learns_parity_on_a_held_out_split() {
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for value in 0..16u8 {
        let row = vec![
            value & 1,
            (value >> 1) & 1,
            (value >> 2) & 1,
            (value >> 3) & 1,
        ];
        labels.push(parity(&row));
        inputs.push(row);
    }
    let train_rows = [0usize, 1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 13];
    let test_rows = [7usize, 11, 14, 15];
    let train_inputs: Vec<Vec<u8>> = train_rows.iter().map(|&i| inputs[i].clone()).collect();
    let train_labels: Vec<i8> = train_rows.iter().map(|&i| labels[i]).collect();
    let model = ParityFourierClassifier::fit(&train_inputs, &train_labels, 1e-9).unwrap();
    assert_eq!(model.parameter_count(), 16);
    for &index in &test_rows {
        assert_eq!(model.predict(&inputs[index]).unwrap(), labels[index]);
    }
}

#[test]
fn selected_masks_limit_parameter_count_and_keep_parity() {
    let mut inputs = Vec::new();
    let mut labels = Vec::new();
    for value in 0..32u8 {
        let row = vec![
            value & 1,
            (value >> 1) & 1,
            (value >> 2) & 1,
            (value >> 3) & 1,
            (value >> 4) & 1,
        ];
        labels.push(parity(&row[..4]));
        inputs.push(row);
    }
    let masks: Vec<usize> = (0..8).collect();
    let model = ParityFourierClassifier::fit_with_masks(&inputs, &labels, 1e-6, &masks).unwrap();
    assert_eq!(model.parameter_count(), 8);
    assert_eq!(model.parity_masks, masks);
    for (row, &label) in inputs.iter().zip(&labels) {
        assert_eq!(model.predict(row).unwrap(), label);
    }
    assert!(matches!(
        ParityFourierClassifier::fit_with_masks(&inputs, &labels, 1e-6, &[0, 0]),
        Err(PficError::InvalidDataset(_))
    ));
    assert!(matches!(
        ParityFourierClassifier::fit_with_masks(&inputs, &labels, 1e-6, &[32]),
        Err(PficError::InvalidDataset(_))
    ));
}

#[test]
fn classifier_rejects_invalid_inputs_and_labels() {
    assert_eq!(parity_fourier_features(&[]), Err(PficError::EmptyInput));
    assert_eq!(
        parity_fourier_features(&[0, 2]),
        Err(PficError::NonBinaryFeature { index: 1, value: 2 })
    );
    assert!(matches!(
        ParityFourierClassifier::fit(&[vec![0, 1]], &[1], -1.0),
        Err(PficError::InvalidRegularization(_))
    ));
    assert!(matches!(
        ParityFourierClassifier::fit(&[vec![0, 1]], &[0], 1e-6),
        Err(PficError::InvalidDataset(_))
    ));
    assert!(matches!(
        ParityFourierClassifier::fit(&[vec![0], vec![1, 0]], &[1, -1], 1e-6),
        Err(PficError::InvalidDataset(_))
    ));
}
