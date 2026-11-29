//! Fixed quantum reservoirs with a trained classical readout.
//!
//! A quantum reservoir maps a time series into nonlinear features using a
//! circuit with **no trainable quantum parameters**. Only the final classical
//! ridge readout is fitted, which makes the experiment cheap to reproduce and
//! easy to compare against a classical echo-state network. The design was
//! compared against `quantumreservoirpy`, `qreservoir`, IQM's `Q_Reservoir`
//! and the QuaRK paper before implementation; see
//! `docs/research/qrc-design.md`.
//!
//! This is a research substrate, not a claim of quantum advantage. Report the
//! qubit count, seed, washout, layer count and readout regularization.

use crate::{Circuit, Gate, StateVector};
use std::error::Error;
use std::fmt;

/// Errors produced by the reservoir layer.
#[derive(Clone, Debug, PartialEq)]
pub enum QrcError {
    /// The reservoir configuration is invalid.
    InvalidConfig(String),
    /// The input dataset is empty or inconsistently shaped.
    InvalidDataset(String),
    /// A matrix, target or feature vector has the wrong length.
    ShapeMismatch(String),
    /// The ridge system is singular.
    SingularReadout,
    /// The simulator rejected a circuit or state.
    Simulation(String),
}

impl fmt::Display for QrcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid reservoir config: {message}"),
            Self::InvalidDataset(message) => write!(f, "invalid dataset: {message}"),
            Self::ShapeMismatch(message) => write!(f, "shape mismatch: {message}"),
            Self::SingularReadout => write!(f, "singular ridge readout"),
            Self::Simulation(message) => write!(f, "simulation failed: {message}"),
        }
    }
}

impl Error for QrcError {}

/// Fixed reservoir configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReservoirConfig {
    /// Number of reservoir qubits; one input value is injected per qubit.
    pub qubits: usize,
    /// Seed for the fixed local rotations.
    pub seed: u64,
    /// Number of initial time steps discarded before readout features are kept.
    pub washout: usize,
    /// Number of fixed entangling layers applied per time step.
    pub layers: usize,
    /// Whether to append all pairwise `Z_i Z_j` products to the features.
    pub quadratic_features: bool,
}

impl Default for ReservoirConfig {
    fn default() -> Self {
        Self {
            qubits: 4,
            seed: 1,
            washout: 2,
            layers: 2,
            quadratic_features: false,
        }
    }
}

fn uniform(state: &mut u64) -> f64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut value = *state;
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^= value >> 31;
    (value as f64) / (u64::MAX as f64)
}

/// A seeded, fixed-dynamics quantum reservoir.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantumReservoir {
    config: ReservoirConfig,
    angles: Vec<f64>,
    state: StateVector,
}

impl QuantumReservoir {
    /// Creates a reservoir in the all-zero state.
    pub fn new(config: ReservoirConfig) -> Result<Self, QrcError> {
        if config.qubits == 0 || config.qubits > 16 {
            return Err(QrcError::InvalidConfig(
                "qubits must be between 1 and 16".to_owned(),
            ));
        }
        if config.layers == 0 {
            return Err(QrcError::InvalidConfig(
                "at least one reservoir layer is required".to_owned(),
            ));
        }
        let mut seed = config.seed;
        let angles = (0..config.qubits * config.layers)
            .map(|_| (uniform(&mut seed) - 0.5) * 2.0 * std::f64::consts::PI)
            .collect();
        let state = StateVector::zero(config.qubits)
            .map_err(|error| QrcError::Simulation(error.to_string()))?;
        Ok(Self {
            config,
            angles,
            state,
        })
    }

    /// Returns the configuration used by this reservoir.
    pub fn config(&self) -> ReservoirConfig {
        self.config
    }

    /// Number of features produced per retained time step.
    pub fn feature_count(&self) -> usize {
        if self.config.quadratic_features {
            self.config.qubits + self.config.qubits * (self.config.qubits - 1) / 2
        } else {
            self.config.qubits
        }
    }

    fn features_from_state(&self) -> Vec<f64> {
        let qubits = self.config.qubits;
        let mut features = vec![0.0f64; qubits];
        let pairs: Vec<(usize, usize)> = if self.config.quadratic_features {
            (0..qubits)
                .flat_map(|first| (first + 1..qubits).map(move |second| (first, second)))
                .collect()
        } else {
            Vec::new()
        };
        let mut correlations = vec![0.0f64; pairs.len()];
        for (index, amplitude) in self.state.amplitudes().iter().enumerate() {
            let probability = amplitude.norm_sqr();
            for (qubit, feature) in features.iter_mut().enumerate() {
                let bit = (index >> qubit) & 1;
                *feature += if bit == 0 { probability } else { -probability };
            }
            for (slot, &(first, second)) in pairs.iter().enumerate() {
                let first_bit = (index >> first) & 1;
                let second_bit = (index >> second) & 1;
                let sign = if first_bit == second_bit { 1.0 } else { -1.0 };
                correlations[slot] += sign * probability;
            }
        }
        features.extend(correlations);
        features
    }

    /// Injects one time step and returns its readout features.
    ///
    /// The reservoir state is retained between calls, so earlier inputs
    /// influence later features. Callers normally discard the first
    /// `config.washout` results via [`QuantumReservoir::run`].
    pub fn step(&mut self, input: &[f64]) -> Result<Vec<f64>, QrcError> {
        if input.len() != self.config.qubits {
            return Err(QrcError::ShapeMismatch(format!(
                "expected {} input values, got {}",
                self.config.qubits,
                input.len()
            )));
        }
        if input.iter().any(|value| !value.is_finite()) {
            return Err(QrcError::InvalidDataset(
                "reservoir inputs must be finite".to_owned(),
            ));
        }
        let mut circuit = Circuit::new();
        for (qubit, &value) in input.iter().enumerate() {
            circuit.push(Gate::H, qubit);
            circuit.push(Gate::Rx(value), qubit);
        }
        for layer in 0..self.config.layers {
            for qubit in 0..self.config.qubits {
                circuit.push(
                    Gate::Rz(self.angles[layer * self.config.qubits + qubit]),
                    qubit,
                );
            }
            for qubit in 0..self.config.qubits.saturating_sub(1) {
                circuit.cz(qubit, qubit + 1);
            }
        }
        let next = circuit
            .run(self.state.clone())
            .map_err(|error| QrcError::Simulation(error.to_string()))?;
        self.state = next;
        Ok(self.features_from_state())
    }

    /// Runs a whole series, discarding the configured washout steps.
    pub fn run(&mut self, inputs: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, QrcError> {
        if inputs.is_empty() {
            return Err(QrcError::InvalidDataset(
                "reservoir inputs must not be empty".to_owned(),
            ));
        }
        let mut retained = Vec::new();
        for (index, input) in inputs.iter().enumerate() {
            let features = self.step(input)?;
            if index >= self.config.washout {
                retained.push(features);
            }
        }
        Ok(retained)
    }
}

/// A trained linear ridge readout over reservoir features.
#[derive(Clone, Debug, PartialEq)]
pub struct RidgeReadout {
    weights: Vec<f64>,
    /// Ridge penalty used during fitting.
    pub alpha: f64,
}

impl RidgeReadout {
    /// Fits `(Z^T Z + alpha I) w = Z^T y`.
    pub fn fit(features: &[Vec<f64>], targets: &[f64], alpha: f64) -> Result<Self, QrcError> {
        let rows = features.len();
        if rows == 0 || targets.len() != rows {
            return Err(QrcError::ShapeMismatch(
                "features and targets must have the same non-zero length".to_owned(),
            ));
        }
        let columns = features[0].len();
        if columns == 0 || features.iter().any(|row| row.len() != columns) {
            return Err(QrcError::InvalidDataset(
                "feature rows must be non-empty and equally wide".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(QrcError::InvalidConfig(
                "alpha must be finite and non-negative".to_owned(),
            ));
        }
        let mut gram = vec![vec![0.0f64; columns]; columns];
        let mut right = vec![0.0f64; columns];
        for (row, target) in features.iter().zip(targets.iter()) {
            for (first, &left) in row.iter().enumerate() {
                right[first] += left * target;
                for (second, &value) in row.iter().enumerate() {
                    gram[first][second] += left * value;
                }
            }
        }
        for (index, diagonal) in gram.iter_mut().enumerate() {
            diagonal[index] += alpha;
        }
        let weights = crate::qml::solve(&gram, &right)
            .map_err(|error| QrcError::Simulation(error.to_string()))?;
        Ok(Self { weights, alpha })
    }

    /// Returns the fitted weights.
    pub fn weights(&self) -> &[f64] {
        &self.weights
    }

    /// Predicts one scalar per feature row.
    pub fn predict(&self, features: &[Vec<f64>]) -> Result<Vec<f64>, QrcError> {
        features
            .iter()
            .map(|row| {
                if row.len() != self.weights.len() {
                    return Err(QrcError::ShapeMismatch(format!(
                        "expected {} features, got {}",
                        self.weights.len(),
                        row.len()
                    )));
                }
                Ok(row
                    .iter()
                    .zip(self.weights.iter())
                    .map(|(value, weight)| value * weight)
                    .sum())
            })
            .collect()
    }
}
