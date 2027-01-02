//! Parity-Fourier Interference Classifier (PFIC).
//!
//! This is a small, deterministic prototype of the first design in
//! `docs/research/trainable-quantum-ai-frameworks.md`.
//!
//! For a binary input `x`, a fixed `m`-qubit circuit prepares a superposition,
//! writes `x` as diagonal phases, applies a CNOT parity ladder, applies a fixed
//! phase layer, and reads out with Hadamards. The Walsh-Hadamard transform of
//! the measured bit probabilities is a vector of lifted parity features: each
//! entry is a scaled parity term. A regularized linear solve fits one weight
//! per selected parity term. The circuit topology and the phase angles are not
//! trained.
//!
//! The input is binary. This is a synthetic research prototype, not a general
//! continuous-feature model and not a claim of quantum advantage. The cost of
//! exact state-vector simulation grows as `2^m`.

use crate::{Gate, StateVector};
use std::error::Error;
use std::fmt;

/// Errors from the PFIC classifier.
#[derive(Clone, Debug, PartialEq)]
pub enum PficError {
    /// The input row is empty.
    EmptyInput,
    /// An input feature is not `0` or `1`.
    NonBinaryFeature {
        /// Feature position.
        index: usize,
        /// Rejected value.
        value: u8,
    },
    /// The training set, a mask list, or a row shape is invalid.
    InvalidDataset(String),
    /// The regularization strength is negative or not finite.
    InvalidRegularization(f64),
    /// The regularized linear system could not be solved.
    SingularSystem,
    /// The simulator failed.
    Simulation(String),
}

impl fmt::Display for PficError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyInput => write!(f, "PFIC input must contain at least one feature"),
            Self::NonBinaryFeature { index, value } => {
                write!(f, "PFIC feature {index} must be 0 or 1, got {value}")
            }
            Self::InvalidDataset(message) => write!(f, "invalid PFIC dataset: {message}"),
            Self::InvalidRegularization(value) => {
                write!(
                    f,
                    "PFIC regularization must be finite and non-negative, got {value}"
                )
            }
            Self::SingularSystem => write!(f, "PFIC regularized linear system is singular"),
            Self::Simulation(message) => write!(f, "PFIC simulation failed: {message}"),
        }
    }
}

impl Error for PficError {}

/// A fitted Parity-Fourier Interference Classifier.
#[derive(Clone, Debug, PartialEq)]
pub struct ParityFourierClassifier {
    /// One weight per selected parity mask, in the same order as `parity_masks`.
    pub weights: Vec<f64>,
    /// Parity masks used by the readout, each in `0..2^qubits`.
    pub parity_masks: Vec<usize>,
    /// Fixed phase angle for each qubit in the readout phase layer.
    pub phase_angles: Vec<f64>,
    /// Regularization strength used by the linear solve.
    pub regularization: f64,
}

/// Default fixed phase angles: `pi/4` on every qubit.
fn default_phase_angles(qubits: usize) -> Vec<f64> {
    vec![std::f64::consts::FRAC_PI_4; qubits]
}

fn validate_input(input: &[u8]) -> Result<(), PficError> {
    if input.is_empty() {
        return Err(PficError::EmptyInput);
    }
    for (index, &value) in input.iter().enumerate() {
        if value > 1 {
            return Err(PficError::NonBinaryFeature { index, value });
        }
    }
    Ok(())
}

fn validate_training(
    inputs: &[Vec<u8>],
    labels: &[i8],
    regularization: f64,
) -> Result<usize, PficError> {
    if !regularization.is_finite() || regularization < 0.0 {
        return Err(PficError::InvalidRegularization(regularization));
    }
    if inputs.is_empty() || inputs.len() != labels.len() {
        return Err(PficError::InvalidDataset(
            "inputs and labels must be non-empty and have the same length".to_owned(),
        ));
    }
    let width = inputs[0].len();
    if width == 0 {
        return Err(PficError::EmptyInput);
    }
    if inputs.iter().any(|row| row.len() != width) {
        return Err(PficError::InvalidDataset(
            "all input rows must have the same width".to_owned(),
        ));
    }
    if labels.iter().any(|&label| label != 1 && label != -1) {
        return Err(PficError::InvalidDataset(
            "PFIC labels must be +1 or -1".to_owned(),
        ));
    }
    Ok(width)
}

/// Walsh-Hadamard transform in place. Entry `s` becomes
/// `sum_o (-1)^{popcount(s & o)} values[o]`.
fn walsh_hadamard(values: &mut [f64]) {
    let mut len = 1usize;
    while len < values.len() {
        for start in (0..values.len()).step_by(2 * len) {
            for offset in 0..len {
                let first = values[start + offset];
                let second = values[start + offset + len];
                values[start + offset] = first + second;
                values[start + offset + len] = first - second;
            }
        }
        len *= 2;
    }
}

fn features_with_angles(input: &[u8], phase_angles: &[f64]) -> Result<Vec<f64>, PficError> {
    validate_input(input)?;
    if phase_angles.len() != input.len() {
        return Err(PficError::InvalidDataset(
            "phase angle count must match the input width".to_owned(),
        ));
    }
    let qubits = input.len();
    let simulation = || -> Result<Vec<f64>, PficError> {
        let mut state =
            StateVector::zero(qubits).map_err(|error| PficError::Simulation(error.to_string()))?;
        for qubit in 0..qubits {
            state
                .apply(Gate::H, qubit)
                .map_err(|error| PficError::Simulation(error.to_string()))?;
        }
        for (qubit, &bit) in input.iter().enumerate() {
            if bit == 1 {
                state
                    .apply(Gate::Rz(std::f64::consts::PI), qubit)
                    .map_err(|error| PficError::Simulation(error.to_string()))?;
            }
        }
        for qubit in 0..qubits.saturating_sub(1) {
            state
                .apply_cnot(qubit, qubit + 1)
                .map_err(|error| PficError::Simulation(error.to_string()))?;
        }
        for (qubit, &angle) in phase_angles.iter().enumerate() {
            state
                .apply(Gate::Rz(angle), qubit)
                .map_err(|error| PficError::Simulation(error.to_string()))?;
        }
        for qubit in 0..qubits {
            state
                .apply(Gate::H, qubit)
                .map_err(|error| PficError::Simulation(error.to_string()))?;
        }
        Ok(state.probabilities())
    };
    let mut features = simulation()?;
    walsh_hadamard(&mut features);
    Ok(features)
}

/// Compute the lifted parity features of one binary input row.
///
/// The returned vector has `2^len(input)` entries. Entry `s` is the
/// Walsh-Hadamard coefficient of the measured bit distribution for mask `s`.
pub fn parity_fourier_features(input: &[u8]) -> Result<Vec<f64>, PficError> {
    features_with_angles(input, &default_phase_angles(input.len()))
}

impl ParityFourierClassifier {
    /// Fit the classifier on all parity masks with one regularized linear solve.
    ///
    /// `labels` must contain `+1` or `-1`. The fit minimizes squared error on
    /// the lifted parity features plus `regularization * ||w||^2`.
    pub fn fit(inputs: &[Vec<u8>], labels: &[i8], regularization: f64) -> Result<Self, PficError> {
        let width = validate_training(inputs, labels, regularization)?;
        let limit = 1usize.checked_shl(width as u32).ok_or_else(|| {
            PficError::InvalidDataset("input width is too large for the parity lift".to_owned())
        })?;
        let masks: Vec<usize> = (0..limit).collect();
        Self::fit_with_masks(inputs, labels, regularization, &masks)
    }

    /// Fit the classifier on a selected sparse set of parity masks.
    ///
    /// The circuit still produces all `2^m` Walsh-Hadamard coefficients, but
    /// only the entries listed in `parity_masks` receive weights. Masks must be
    /// distinct and below `2^m`. This reduces the parameter count when the
    /// training set is smaller than the full parity lift.
    pub fn fit_with_masks(
        inputs: &[Vec<u8>],
        labels: &[i8],
        regularization: f64,
        parity_masks: &[usize],
    ) -> Result<Self, PficError> {
        let width = validate_training(inputs, labels, regularization)?;
        if parity_masks.is_empty() {
            return Err(PficError::InvalidDataset(
                "at least one parity mask is required".to_owned(),
            ));
        }
        let limit = 1usize.checked_shl(width as u32).ok_or_else(|| {
            PficError::InvalidDataset("input width is too large for the parity lift".to_owned())
        })?;
        for (index, &mask) in parity_masks.iter().enumerate() {
            if mask >= limit {
                return Err(PficError::InvalidDataset(
                    "parity mask is outside the feature range".to_owned(),
                ));
            }
            if parity_masks[..index].contains(&mask) {
                return Err(PficError::InvalidDataset(
                    "parity masks must be distinct".to_owned(),
                ));
            }
        }
        let phase_angles = default_phase_angles(width);
        let rows = inputs
            .iter()
            .map(|input| features_with_angles(input, &phase_angles))
            .collect::<Result<Vec<_>, _>>()?;
        Self::fit_from_rows(&rows, labels, regularization, parity_masks, phase_angles)
    }

    fn fit_from_rows(
        rows: &[Vec<f64>],
        labels: &[i8],
        regularization: f64,
        parity_masks: &[usize],
        phase_angles: Vec<f64>,
    ) -> Result<Self, PficError> {
        let features = parity_masks.len();
        let mut gram = vec![vec![0.0f64; features]; features];
        let mut rhs = vec![0.0f64; features];
        for (row, &label) in rows.iter().zip(labels) {
            for i in 0..features {
                let left = row[parity_masks[i]];
                rhs[i] += left * f64::from(label);
                for j in 0..features {
                    gram[i][j] += left * row[parity_masks[j]];
                }
            }
        }
        for (index, row) in gram.iter_mut().enumerate() {
            row[index] += regularization;
        }
        let weights = crate::qml::solve(&gram, &rhs).map_err(|_| PficError::SingularSystem)?;
        Ok(Self {
            weights,
            parity_masks: parity_masks.to_vec(),
            phase_angles,
            regularization,
        })
    }

    /// Predict the real-valued class score for one input row.
    pub fn decision_function(&self, input: &[u8]) -> Result<f64, PficError> {
        let features = features_with_angles(input, &self.phase_angles)?;
        Ok(self
            .parity_masks
            .iter()
            .zip(&self.weights)
            .map(|(&mask, weight)| features[mask] * weight)
            .sum())
    }

    /// Predict the class label: `+1` for a non-negative score, `-1` otherwise.
    pub fn predict(&self, input: &[u8]) -> Result<i8, PficError> {
        Ok(if self.decision_function(input)? >= 0.0 {
            1
        } else {
            -1
        })
    }

    /// Number of trained weights, one per selected parity term.
    pub fn parameter_count(&self) -> usize {
        self.weights.len()
    }
}

#[cfg(feature = "gpu")]
impl ParityFourierClassifier {
    /// Fit the classifier using GPU-simulated parity features.
    ///
    /// This is the GPU counterpart of [`Self::fit_with_masks`]. The fixed
    /// circuit runs for all training rows in parallel on the GPU, then the
    /// same regularized linear solve runs on the host. Input rows must have
    /// width `1..=11`.
    pub fn fit_with_masks_gpu(
        inputs: &[Vec<u8>],
        labels: &[i8],
        regularization: f64,
        parity_masks: &[usize],
    ) -> Result<Self, PficError> {
        let width = validate_training(inputs, labels, regularization)?;
        let limit = 1usize.checked_shl(width as u32).ok_or_else(|| {
            PficError::InvalidDataset("input width is too large for the parity lift".to_owned())
        })?;
        if parity_masks.is_empty() {
            return Err(PficError::InvalidDataset(
                "at least one parity mask is required".to_owned(),
            ));
        }
        for (index, &mask) in parity_masks.iter().enumerate() {
            if mask >= limit {
                return Err(PficError::InvalidDataset(
                    "parity mask is outside the feature range".to_owned(),
                ));
            }
            if parity_masks[..index].contains(&mask) {
                return Err(PficError::InvalidDataset(
                    "parity masks must be distinct".to_owned(),
                ));
            }
        }
        let phase_angles = default_phase_angles(width);
        let rows = crate::gpu_ai::pfic_parity_features(inputs, &phase_angles)
            .map_err(|error| PficError::Simulation(error.to_string()))?;
        Self::fit_from_rows(&rows, labels, regularization, parity_masks, phase_angles)
    }

    /// Return class scores for a batch of rows using one GPU launch.
    pub fn decision_functions_gpu(&self, inputs: &[Vec<u8>]) -> Result<Vec<f64>, PficError> {
        let rows = crate::gpu_ai::pfic_parity_features(inputs, &self.phase_angles)
            .map_err(|error| PficError::Simulation(error.to_string()))?;
        Ok(rows
            .iter()
            .map(|row| {
                self.parity_masks
                    .iter()
                    .zip(&self.weights)
                    .map(|(&mask, weight)| row[mask] * weight)
                    .sum()
            })
            .collect())
    }
}
