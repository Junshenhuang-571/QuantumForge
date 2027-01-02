//! Measurement-Feedback Echo Learner (MFEL).
//!
//! This is a small, deterministic prototype of the second design in
//! `docs/research/trainable-quantum-ai-frameworks.md`.
//!
//! A fixed register of qubits is driven by an input stream. Each time step
//! applies fixed input rotations and fixed entangling layers, measures every
//! qubit, and uses the measured bits to drive rotations on the same register
//! through trainable feedback gains. The average measured bits over `shots`
//! parallel trajectories form the readout features, and a linear readout maps
//! those features to the target.
//!
//! Training uses one pass over the series. The readout weights use online
//! recursive least squares (RLS). The feedback gains use an eligibility-trace
//! update: a decaying cross-correlation of the previous measured drive and the
//! current measured response, multiplied by the prediction error. No
//! parameter-shift gradient and no backprop through the quantum state are used.
//!
//! Every trajectory is simulated exactly on the CPU, so the state cost is
//! `2^n` amplitudes per trajectory and the total per-step cost grows with
//! `shots * 2^n`. This is a research prototype, not a claim of quantum
//! advantage.

use crate::qml::solve;
use crate::{Gate, SmallRng, StateVector};
use std::error::Error;
use std::fmt;

/// Errors produced by the MFEL learner.
#[derive(Clone, Debug, PartialEq)]
pub enum MfelError {
    /// The configuration is invalid.
    InvalidConfig(String),
    /// The series is empty, too short, or contains a non-finite value.
    InvalidDataset(String),
    /// Two arrays have different lengths.
    ShapeMismatch(String),
    /// The simulator rejected a circuit or state.
    Simulation(String),
    /// The ridge readout system could not be solved.
    SingularReadout,
}

impl fmt::Display for MfelError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(message) => write!(f, "invalid MFEL config: {message}"),
            Self::InvalidDataset(message) => write!(f, "invalid MFEL dataset: {message}"),
            Self::ShapeMismatch(message) => write!(f, "MFEL shape mismatch: {message}"),
            Self::Simulation(message) => write!(f, "MFEL simulation failed: {message}"),
            Self::SingularReadout => write!(f, "MFEL ridge readout system is singular"),
        }
    }
}

impl Error for MfelError {}

/// Configuration for the Measurement-Feedback Echo Learner.
#[derive(Clone, Debug, PartialEq)]
pub struct MfelConfig {
    /// Number of qubits in the feedback register.
    pub qubits: usize,
    /// Number of parallel measurement trajectories averaged per time step.
    pub shots: usize,
    /// Number of fixed entangling layers applied per time step.
    pub layers: usize,
    /// Seed for the fixed gate angles, input weights, and measurement outcomes.
    pub seed: u64,
    /// Initial time steps skipped before readout and feedback updates start.
    pub washout: usize,
    /// Scale applied to the scalar input before it enters the input rotations.
    pub input_scale: f64,
    /// Step size for the eligibility-trace feedback-gain update.
    pub feedback_learning_rate: f64,
    /// Decay factor of the feedback-gain eligibility trace, in `[0, 1)`.
    pub feedback_decay: f64,
    /// Ridge regularization for the online readout.
    pub readout_regularization: f64,
    /// RLS forgetting factor in `(0, 1]`.
    pub readout_forgetting: f64,
}

impl Default for MfelConfig {
    fn default() -> Self {
        Self {
            qubits: 4,
            shots: 16,
            layers: 2,
            seed: 2027,
            washout: 20,
            input_scale: 5.0,
            feedback_learning_rate: 0.01,
            feedback_decay: 0.9,
            readout_regularization: 1e-3,
            readout_forgetting: 1.0,
        }
    }
}

/// Small deterministic pseudo-random generator for fixed setup values.
struct SplitMix64 {
    state: u64,
}

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        value ^ (value >> 31)
    }

    fn next_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / 9_007_199_254_740_992.0
    }

    fn next_signed(&mut self) -> f64 {
        2.0 * self.next_unit() - 1.0
    }
}

fn validate_config(config: &MfelConfig) -> Result<(), MfelError> {
    if config.qubits == 0 || config.qubits > 10 {
        return Err(MfelError::InvalidConfig(
            "qubits must be between 1 and 10".to_owned(),
        ));
    }
    if config.shots == 0 {
        return Err(MfelError::InvalidConfig(
            "shots must be positive".to_owned(),
        ));
    }
    let state_size = 1usize
        .checked_shl(config.qubits as u32)
        .ok_or_else(|| MfelError::InvalidConfig("qubit count overflows state size".to_owned()))?;
    if config
        .shots
        .checked_mul(state_size)
        .is_none_or(|values| values > (1 << 22))
    {
        return Err(MfelError::InvalidConfig(
            "shots times state size is too large".to_owned(),
        ));
    }
    if config.layers == 0 {
        return Err(MfelError::InvalidConfig(
            "layers must be positive".to_owned(),
        ));
    }
    if !config.input_scale.is_finite() {
        return Err(MfelError::InvalidConfig(
            "input_scale must be finite".to_owned(),
        ));
    }
    if !config.feedback_learning_rate.is_finite() || config.feedback_learning_rate < 0.0 {
        return Err(MfelError::InvalidConfig(
            "feedback_learning_rate must be finite and non-negative".to_owned(),
        ));
    }
    if !(0.0..1.0).contains(&config.feedback_decay) {
        return Err(MfelError::InvalidConfig(
            "feedback_decay must be in [0, 1)".to_owned(),
        ));
    }
    if !config.readout_regularization.is_finite() || config.readout_regularization <= 0.0 {
        return Err(MfelError::InvalidConfig(
            "readout_regularization must be finite and positive".to_owned(),
        ));
    }
    if !config.readout_forgetting.is_finite()
        || config.readout_forgetting <= 0.0
        || config.readout_forgetting > 1.0
    {
        return Err(MfelError::InvalidConfig(
            "readout_forgetting must be in (0, 1]".to_owned(),
        ));
    }
    Ok(())
}

/// A Measurement-Feedback Echo Learner with online recursive least squares.
#[derive(Clone, Debug)]
pub struct MeasurementFeedbackEchoLearner {
    config: MfelConfig,
    angles: Vec<f64>,
    input_weights: Vec<f64>,
    /// Feedback gains, indexed `[target * qubits + source]`.
    feedback_gains: Vec<f64>,
    /// Linear readout weights over `[1, mean measured bit 0, ...]`.
    readout_weights: Vec<f64>,
    /// One persistent state vector per measurement shot.
    states: Vec<StateVector>,
    rng: SmallRng,
    /// Eligibility traces for the feedback gains.
    gain_traces: Vec<f64>,
    /// Centered measured drive from the previous time step.
    previous_drive: Vec<f64>,
}

impl MeasurementFeedbackEchoLearner {
    /// Create a learner with seeded fixed gates and zero initial readout.
    pub fn new(config: MfelConfig) -> Result<Self, MfelError> {
        validate_config(&config)?;
        let mut setup_rng = SplitMix64::new(config.seed);
        let angles = (0..config.qubits * config.layers)
            .map(|_| setup_rng.next_signed() * std::f64::consts::PI)
            .collect();
        let input_weights = (0..config.qubits)
            .map(|_| setup_rng.next_signed())
            .collect();
        let feedback_gains = (0..config.qubits * config.qubits)
            .map(|_| setup_rng.next_signed() * 0.05)
            .collect();
        let rng = SmallRng::seeded(config.seed ^ 0x5eed_5eed_5eed_5eed);
        let readout_weights = vec![0.0; config.qubits + 1];
        let mut states = Vec::with_capacity(config.shots);
        for _ in 0..config.shots {
            let state = StateVector::zero(config.qubits)
                .map_err(|error| MfelError::Simulation(error.to_string()))?;
            states.push(state);
        }
        Ok(Self {
            gain_traces: vec![0.0; config.qubits * config.qubits],
            previous_drive: vec![0.0; config.qubits],
            rng,
            config,
            angles,
            input_weights,
            feedback_gains,
            readout_weights,
            states,
        })
    }

    /// Return the configuration used by this learner.
    pub fn config(&self) -> &MfelConfig {
        &self.config
    }

    /// Number of trained parameters: feedback gains plus readout weights.
    pub fn parameter_count(&self) -> usize {
        self.feedback_gains.len() + self.readout_weights.len()
    }

    /// Number of readout features per time step (`qubits + 1` with bias).
    pub fn feature_count(&self) -> usize {
        self.config.qubits + 1
    }

    /// Return the current feedback gains.
    pub fn feedback_gains(&self) -> &[f64] {
        &self.feedback_gains
    }

    /// Return the current readout weights.
    pub fn readout_weights(&self) -> &[f64] {
        &self.readout_weights
    }

    /// Advance every shot trajectory by one time step and return features.
    ///
    /// The returned vector is `[1, mean measured bit 0, ...]`. This method does
    /// not change trainable parameters. Each shot state is updated in place, so
    /// no circuit is built and no state is cloned per shot.
    pub fn step(&mut self, input: f64) -> Result<Vec<f64>, MfelError> {
        if !input.is_finite() {
            return Err(MfelError::InvalidDataset(
                "MFEL input must be finite".to_owned(),
            ));
        }
        let qubits = self.config.qubits;
        let shots = self.config.shots;
        let input_scale = self.config.input_scale;
        let layers = self.config.layers;
        let states = &mut self.states;
        let rng = &mut self.rng;
        let input_weights = &self.input_weights;
        let angles = &self.angles;
        let feedback_gains = &self.feedback_gains;
        let mut means = vec![0.0f64; qubits];
        let mut bits = vec![0u8; qubits];
        for state in states.iter_mut() {
            for (qubit, &weight) in input_weights.iter().enumerate() {
                state
                    .apply(Gate::Ry(weight * input_scale * input), qubit)
                    .map_err(|error| MfelError::Simulation(error.to_string()))?;
            }
            for layer in 0..layers {
                for (qubit, &angle) in angles[layer * qubits..(layer + 1) * qubits]
                    .iter()
                    .enumerate()
                {
                    state
                        .apply(Gate::Rz(angle), qubit)
                        .map_err(|error| MfelError::Simulation(error.to_string()))?;
                }
                if qubits > 1 {
                    for qubit in 0..qubits {
                        state
                            .apply_cnot(qubit, (qubit + 1) % qubits)
                            .map_err(|error| MfelError::Simulation(error.to_string()))?;
                    }
                }
            }
            for (qubit, outcome) in bits.iter_mut().enumerate() {
                *outcome = state
                    .measure(qubit, rng)
                    .map_err(|error| MfelError::Simulation(error.to_string()))?;
            }
            for target in 0..qubits {
                let mut angle = 0.0;
                for (source, &bit) in bits.iter().enumerate() {
                    let drive = if bit == 1 { 1.0 } else { -1.0 };
                    angle += feedback_gains[target * qubits + source] * drive;
                }
                state
                    .apply(Gate::Ry(angle), target)
                    .map_err(|error| MfelError::Simulation(error.to_string()))?;
            }
            for (qubit, &bit) in bits.iter().enumerate() {
                means[qubit] += f64::from(bit);
            }
        }
        for mean in &mut means {
            *mean /= shots as f64;
        }
        let mut features = Vec::with_capacity(qubits + 1);
        features.push(1.0);
        features.extend(means);
        Ok(features)
    }

    fn dot(left: &[f64], right: &[f64]) -> f64 {
        left.iter().zip(right).map(|(a, b)| a * b).sum()
    }

    /// Train readout and feedback gains in one online pass over the series.
    ///
    /// The first `config.washout` steps advance the quantum state but do not
    /// update parameters. Each later step performs one RLS update of the
    /// readout and one eligibility-trace update of the feedback gains.
    pub fn train(&mut self, inputs: &[f64], targets: &[f64]) -> Result<(), MfelError> {
        self.validate_series(inputs, targets)?;
        let mut inverse_covariance = self.initial_inverse_covariance();
        for (time, (&input, &target)) in inputs.iter().zip(targets).enumerate() {
            let features = self.step(input)?;
            let update = time >= self.config.washout;
            self.parameter_update(&features, target, update, &mut inverse_covariance);
        }
        Ok(())
    }

    fn validate_series(&self, inputs: &[f64], targets: &[f64]) -> Result<(), MfelError> {
        if inputs.is_empty() || targets.len() != inputs.len() {
            return Err(MfelError::ShapeMismatch(
                "inputs and targets must be non-empty and have the same length".to_owned(),
            ));
        }
        if inputs.iter().any(|value| !value.is_finite())
            || targets.iter().any(|value| !value.is_finite())
        {
            return Err(MfelError::InvalidDataset(
                "MFEL inputs and targets must be finite".to_owned(),
            ));
        }
        if inputs.len() <= self.config.washout {
            return Err(MfelError::InvalidDataset(
                "series must be longer than the washout".to_owned(),
            ));
        }
        Ok(())
    }

    fn initial_inverse_covariance(&self) -> Vec<f64> {
        let dimension = self.feature_count();
        let mut inverse_covariance = vec![0.0f64; dimension * dimension];
        let inverse_regularization = 1.0 / self.config.readout_regularization;
        for index in 0..dimension {
            inverse_covariance[index * dimension + index] = inverse_regularization;
        }
        inverse_covariance
    }

    fn parameter_update(
        &mut self,
        features: &[f64],
        target: f64,
        update: bool,
        inverse_covariance: &mut [f64],
    ) {
        let dimension = self.feature_count();
        let qubits = self.config.qubits;
        let drive: Vec<f64> = (0..qubits)
            .map(|qubit| 2.0 * features[qubit + 1] - 1.0)
            .collect();
        if !update {
            self.previous_drive = drive;
            return;
        }
        let prediction = Self::dot(&self.readout_weights, features);
        let error = target - prediction;

        // Eligibility-trace update of the feedback gains.
        let decay = self.config.feedback_decay;
        let learning_rate = self.config.feedback_learning_rate;
        for (target_qubit, &target_drive) in drive.iter().enumerate() {
            for source_qubit in 0..qubits {
                let index = target_qubit * qubits + source_qubit;
                let trace = decay * self.gain_traces[index]
                    + self.previous_drive[source_qubit] * target_drive;
                self.gain_traces[index] = trace;
                let updated = self.feedback_gains[index] + learning_rate * error * trace;
                self.feedback_gains[index] =
                    updated.clamp(-std::f64::consts::PI, std::f64::consts::PI);
            }
        }
        self.previous_drive = drive;

        // Recursive least squares update of the linear readout.
        let forgetting = self.config.readout_forgetting;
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
        for (index, &step) in gain.iter().enumerate() {
            self.readout_weights[index] += step * error;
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

    /// Predict a series with the current frozen parameters.
    ///
    /// The quantum states continue from their current values, so call this
    /// right after [`MeasurementFeedbackEchoLearner::train`] to score the next
    /// segment of the same stream.
    pub fn predict_series(&mut self, inputs: &[f64]) -> Result<Vec<f64>, MfelError> {
        if inputs.is_empty() {
            return Err(MfelError::InvalidDataset(
                "MFEL prediction inputs must not be empty".to_owned(),
            ));
        }
        if inputs.iter().any(|value| !value.is_finite()) {
            return Err(MfelError::InvalidDataset(
                "MFEL prediction inputs must be finite".to_owned(),
            ));
        }
        let mut predictions = Vec::with_capacity(inputs.len());
        for &input in inputs {
            let features = self.step(input)?;
            predictions.push(Self::dot(&self.readout_weights, &features));
        }
        Ok(predictions)
    }

    /// Create a GPU shot engine from this learner's current trajectories.
    ///
    /// The engine keeps the shot states on the GPU across time steps. Use it
    /// with [`Self::step_gpu`], [`Self::train_gpu`], and
    /// [`Self::predict_series_gpu`].
    #[cfg(feature = "gpu")]
    pub fn gpu_engine(&self) -> Result<crate::gpu_ai::GpuMfelStates, MfelError> {
        crate::gpu_ai::GpuMfelStates::new(self.config.qubits, self.config.layers, &self.states)
            .map_err(|error| MfelError::Simulation(error.to_string()))
    }

    /// Advance every shot trajectory by one time step on the GPU.
    ///
    /// This is the GPU counterpart of [`Self::step`]. It does not change
    /// trainable parameters and leaves the CPU shot states unchanged.
    #[cfg(feature = "gpu")]
    pub fn step_gpu(
        &mut self,
        input: f64,
        engine: &mut crate::gpu_ai::GpuMfelStates,
    ) -> Result<Vec<f64>, MfelError> {
        if !input.is_finite() {
            return Err(MfelError::InvalidDataset(
                "MFEL input must be finite".to_owned(),
            ));
        }
        engine
            .step(
                input,
                self.config.input_scale,
                &self.angles,
                &self.input_weights,
                &self.feedback_gains,
                &mut self.rng,
            )
            .map_err(|error| MfelError::Simulation(error.to_string()))
    }

    /// Train readout and feedback gains in one pass with GPU shot dynamics.
    ///
    /// This follows the same update rule as [`Self::train`], but each time
    /// step runs on the GPU through `engine`.
    #[cfg(feature = "gpu")]
    pub fn train_gpu(
        &mut self,
        inputs: &[f64],
        targets: &[f64],
        engine: &mut crate::gpu_ai::GpuMfelStates,
    ) -> Result<(), MfelError> {
        self.validate_series(inputs, targets)?;
        let mut inverse_covariance = self.initial_inverse_covariance();
        for (time, (&input, &target)) in inputs.iter().zip(targets).enumerate() {
            let features = self.step_gpu(input, engine)?;
            let update = time >= self.config.washout;
            self.parameter_update(&features, target, update, &mut inverse_covariance);
        }
        Ok(())
    }

    /// Predict a series with the current frozen parameters on the GPU.
    #[cfg(feature = "gpu")]
    pub fn predict_series_gpu(
        &mut self,
        inputs: &[f64],
        engine: &mut crate::gpu_ai::GpuMfelStates,
    ) -> Result<Vec<f64>, MfelError> {
        if inputs.is_empty() {
            return Err(MfelError::InvalidDataset(
                "MFEL prediction inputs must not be empty".to_owned(),
            ));
        }
        if inputs.iter().any(|value| !value.is_finite()) {
            return Err(MfelError::InvalidDataset(
                "MFEL prediction inputs must be finite".to_owned(),
            ));
        }
        let mut predictions = Vec::with_capacity(inputs.len());
        for &input in inputs {
            let features = self.step_gpu(input, engine)?;
            predictions.push(Self::dot(&self.readout_weights, &features));
        }
        Ok(predictions)
    }

    /// Fit a plain ridge readout to fixed features. Used by tests.
    pub fn ridge_weights(
        features: &[Vec<f64>],
        targets: &[f64],
        alpha: f64,
    ) -> Result<Vec<f64>, MfelError> {
        if features.is_empty() || targets.len() != features.len() {
            return Err(MfelError::ShapeMismatch(
                "features and targets must have the same non-zero length".to_owned(),
            ));
        }
        let columns = features[0].len();
        if columns == 0 || features.iter().any(|row| row.len() != columns) {
            return Err(MfelError::InvalidDataset(
                "feature rows must be non-empty and equally wide".to_owned(),
            ));
        }
        if !alpha.is_finite() || alpha < 0.0 {
            return Err(MfelError::InvalidConfig(
                "ridge alpha must be finite and non-negative".to_owned(),
            ));
        }
        let mut gram = vec![vec![0.0f64; columns]; columns];
        let mut right = vec![0.0f64; columns];
        for (row, &target) in features.iter().zip(targets) {
            for (first, &left) in row.iter().enumerate() {
                right[first] += left * target;
                for (second, &value) in row.iter().enumerate() {
                    gram[first][second] += left * value;
                }
            }
        }
        for (index, row) in gram.iter_mut().enumerate() {
            row[index] += alpha;
        }
        solve(&gram, &right).map_err(|_| MfelError::SingularReadout)
    }
}
