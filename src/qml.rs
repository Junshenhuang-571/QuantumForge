//! Quantum kernel methods for machine-learning research.
//!
//! This module implements the fidelity kernel `K(x, y) = |<phi(x)|phi(y)>|^2`
//! with a small set of feature maps, an exact state-vector path and a seeded
//! sampled path. It also provides kernel-target alignment and kernel ridge
//! regression so a researcher can run a complete, reproducible experiment
//! without leaving the crate. The design follows the primary-source
//! comparison in `docs/research/qml-kernel-design.md`.
//!
//! A quantum kernel is not automatically better than a classical one. Report
//! the feature map, qubits, shots, seed and regularization with every result.

use crate::quantum::{HilbertSpace, Operator};
use crate::{
    Adam, Circuit, CircuitOp, Complex64, Gate, ParameterizedCircuit, QmlTrainingConfig,
    SingleQubitObservable, SmallRng, StateVector,
};
use std::error::Error;
use std::fmt;

/// Errors produced by the QML layer.
#[derive(Clone, Debug, PartialEq)]
pub enum QmlError {
    /// The dataset is empty or rows have inconsistent widths.
    InvalidDataset(String),
    /// A feature vector does not match the feature map's width.
    FeatureCountMismatch {
        /// Expected number of features.
        expected: usize,
        /// Supplied number of features.
        actual: usize,
    },
    /// The kernel matrix is not square or does not match the labels.
    ShapeMismatch(String),
    /// The regularized kernel matrix could not be solved.
    SingularKernel,
    /// A simulator call failed.
    Simulation(String),
}

impl fmt::Display for QmlError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDataset(message) => write!(f, "invalid dataset: {message}"),
            Self::FeatureCountMismatch { expected, actual } => {
                write!(f, "feature map expects {expected} features, got {actual}")
            }
            Self::ShapeMismatch(message) => write!(f, "shape mismatch: {message}"),
            Self::SingularKernel => write!(f, "regularized kernel matrix is singular"),
            Self::Simulation(message) => write!(f, "simulation failed: {message}"),
        }
    }
}

impl Error for QmlError {}

/// The quantum feature map used to encode a data row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FeatureMap {
    /// One `Rx` rotation per feature, applied to `|0...0>`.
    Angle,
    /// Hadamards, per-feature `Rz`, a nearest-neighbour CNOT chain, then
    /// per-feature `Rz` again (the ZZ feature map used in standard tutorials).
    Zz,
}

impl FeatureMap {
    /// Number of qubits required for a row with `features` entries.
    pub fn qubits_for(&self, features: usize) -> usize {
        match self {
            Self::Angle => features,
            Self::Zz => features,
        }
    }
}

/// How the kernel fidelity is estimated.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KernelMode {
    /// Exact inner product from state amplitudes; no sampling.
    Exact,
    /// Seeded shots estimating the all-zero probability after the inverse map.
    Sampled {
        /// Number of shots per kernel entry.
        shots: usize,
        /// Reproducibility seed.
        seed: u64,
    },
}

/// A fidelity quantum kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantumKernel {
    /// Feature map applied to each data row.
    pub feature_map: FeatureMap,
    /// Estimation mode.
    pub mode: KernelMode,
}

fn encode(map: FeatureMap, features: &[f64]) -> Result<Circuit, QmlError> {
    let expected = map.qubits_for(features.len());
    if features.len() != expected {
        return Err(QmlError::FeatureCountMismatch {
            expected,
            actual: features.len(),
        });
    }
    let mut circuit = Circuit::new();
    match map {
        FeatureMap::Angle => {
            for (qubit, &value) in features.iter().enumerate() {
                circuit.push(Gate::Rx(value), qubit);
            }
        }
        FeatureMap::Zz => {
            for qubit in 0..features.len() {
                circuit.push(Gate::H, qubit);
            }
            for (qubit, &value) in features.iter().enumerate() {
                circuit.push(Gate::Rz(value), qubit);
            }
            for qubit in 0..features.len().saturating_sub(1) {
                circuit.cnot(qubit, qubit + 1);
            }
            for (qubit, &value) in features.iter().enumerate() {
                circuit.push(Gate::Rz(value), qubit);
            }
        }
    }
    Ok(circuit)
}

fn invert(circuit: &Circuit) -> Circuit {
    let mut inverse = Circuit::new();
    for operation in circuit.operations().iter().rev() {
        match *operation {
            CircuitOp::SingleQubit { gate, target } => {
                let inverse_gate = match gate {
                    Gate::Rx(angle) => Gate::Rx(-angle),
                    Gate::Ry(angle) => Gate::Ry(-angle),
                    Gate::Rz(angle) => Gate::Rz(-angle),
                    Gate::S => Gate::Sdg,
                    Gate::Sdg => Gate::S,
                    Gate::T => Gate::Tdg,
                    Gate::Tdg => Gate::T,
                    other => other,
                };
                inverse.push(inverse_gate, target);
            }
            CircuitOp::Cnot { control, target } => inverse.cnot(control, target),
            CircuitOp::Cz { first, second } => inverse.cz(first, second),
            CircuitOp::Swap { first, second } => inverse.swap(first, second),
            _ => {}
        }
    }
    inverse
}

fn exact_fidelity(map: FeatureMap, left: &[f64], right: &[f64]) -> Result<f64, QmlError> {
    let qubits = map.qubits_for(left.len());
    let build = |features: &[f64]| -> Result<StateVector, QmlError> {
        let circuit = encode(map, features)?;
        circuit
            .run(StateVector::zero(qubits).map_err(|e| QmlError::Simulation(e.to_string()))?)
            .map_err(|e| QmlError::Simulation(e.to_string()))
    };
    let a = build(left)?;
    let b = build(right)?;
    let mut real = 0.0f64;
    let mut imaginary = 0.0f64;
    for (amplitude_a, amplitude_b) in a.amplitudes().iter().zip(b.amplitudes().iter()) {
        real += amplitude_a.re * amplitude_b.re + amplitude_a.im * amplitude_b.im;
        imaginary += amplitude_a.re * amplitude_b.im - amplitude_a.im * amplitude_b.re;
    }
    Ok(real * real + imaginary * imaginary)
}

fn sampled_fidelity(
    map: FeatureMap,
    left: &[f64],
    right: &[f64],
    shots: usize,
    seed: u64,
) -> Result<f64, QmlError> {
    if shots == 0 {
        return Err(QmlError::InvalidDataset(
            "sampled kernels require at least one shot".to_owned(),
        ));
    }
    let qubits = map.qubits_for(left.len());
    let mut circuit = encode(map, left)?;
    for operation in invert(&encode(map, right)?).operations() {
        match *operation {
            CircuitOp::SingleQubit { gate, target } => circuit.push(gate, target),
            CircuitOp::Cnot { control, target } => circuit.cnot(control, target),
            CircuitOp::Cz { first, second } => circuit.cz(first, second),
            CircuitOp::Swap { first, second } => circuit.swap(first, second),
            _ => {}
        }
    }
    // `run_shots` reports classical bits only; without explicit Measure
    // operations every shot lands in the empty-bitstring bucket.
    for qubit in 0..qubits {
        circuit.measure(qubit, qubit);
    }
    let state = StateVector::zero(qubits).map_err(|e| QmlError::Simulation(e.to_string()))?;
    let result = circuit
        .run_shots(&state, shots, seed)
        .map_err(|e| QmlError::Simulation(e.to_string()))?;
    let zero = vec![0u8; qubits];
    Ok(result.counts.get(&zero).copied().unwrap_or(0) as f64 / shots as f64)
}

impl QuantumKernel {
    /// Evaluates one kernel entry.
    ///
    /// Identical rows return exactly `1.0` even in sampled mode, following
    /// Qiskit's `evaluate_duplicates = off_diagonal` convention: evaluating
    /// the diagonal by shots only adds noise.
    pub fn value(&self, left: &[f64], right: &[f64]) -> Result<f64, QmlError> {
        if left == right {
            return Ok(1.0);
        }
        match self.mode {
            KernelMode::Exact => exact_fidelity(self.feature_map, left, right),
            KernelMode::Sampled { shots, seed } => {
                sampled_fidelity(self.feature_map, left, right, shots, seed)
            }
        }
    }

    /// Builds a kernel matrix between two datasets.
    pub fn matrix(
        &self,
        rows: &[Vec<f64>],
        columns: &[Vec<f64>],
    ) -> Result<Vec<Vec<f64>>, QmlError> {
        if rows.first().is_none_or(|row| row.is_empty())
            || columns.first().is_none_or(|row| row.is_empty())
        {
            return Err(QmlError::InvalidDataset(
                "kernel datasets must be non-empty with at least one feature".to_owned(),
            ));
        }
        let width = rows[0].len();
        if rows
            .iter()
            .chain(columns.iter())
            .any(|row| row.len() != width)
        {
            return Err(QmlError::InvalidDataset(
                "all rows must have the same number of features".to_owned(),
            ));
        }
        rows.iter()
            .map(|left| {
                columns
                    .iter()
                    .map(|right| self.value(left, right))
                    .collect::<Result<Vec<_>, _>>()
            })
            .collect()
    }
}

/// Kernel-target alignment of a square kernel matrix against `+/-1` labels.
///
/// This is the normalized Frobenius inner product between `K` and `y y^T`,
/// bounded by `[-1, 1]`. It is a diagnostic, not a generalization guarantee.
pub fn kernel_target_alignment(kernel: &[Vec<f64>], labels: &[i8]) -> Result<f64, QmlError> {
    let n = kernel.len();
    if n == 0 || labels.len() != n {
        return Err(QmlError::ShapeMismatch(
            "kernel must be square and match the label count".to_owned(),
        ));
    }
    if kernel.iter().any(|row| row.len() != n) {
        return Err(QmlError::ShapeMismatch("kernel is not square".to_owned()));
    }
    let mut numerator = 0.0f64;
    let mut denominator = 0.0f64;
    for i in 0..n {
        for j in 0..n {
            numerator += f64::from(labels[i]) * f64::from(labels[j]) * kernel[i][j];
            denominator += kernel[i][j] * kernel[i][j];
        }
    }
    if denominator == 0.0 {
        return Err(QmlError::SingularKernel);
    }
    Ok(numerator / ((n as f64) * denominator.sqrt()))
}

pub(crate) fn solve(matrix: &[Vec<f64>], rhs: &[f64]) -> Result<Vec<f64>, QmlError> {
    let n = rhs.len();
    if matrix.len() != n || matrix.iter().any(|row| row.len() != n) {
        return Err(QmlError::ShapeMismatch(
            "linear system must be square and match the right-hand side".to_owned(),
        ));
    }
    let mut augmented: Vec<Vec<f64>> = matrix
        .iter()
        .zip(rhs.iter())
        .map(|(row, &value)| {
            let mut line = row.clone();
            line.push(value);
            line
        })
        .collect();
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|a, b| {
                augmented[*a][column]
                    .abs()
                    .partial_cmp(&augmented[*b][column].abs())
                    .unwrap()
            })
            .unwrap();
        if augmented[pivot][column].abs() < 1e-12 {
            return Err(QmlError::SingularKernel);
        }
        augmented.swap(column, pivot);
        for row in (column + 1)..n {
            let factor = augmented[row][column] / augmented[column][column];
            let (upper, lower) = augmented.split_at_mut(row);
            let pivot_row = &upper[column];
            for (target, pivot_value) in lower[0][column..=n].iter_mut().zip(&pivot_row[column..=n])
            {
                *target -= factor * pivot_value;
            }
        }
    }
    let mut solution = vec![0.0f64; n];
    for row in (0..n).rev() {
        let mut value = augmented[row][n];
        for column in (row + 1)..n {
            value -= augmented[row][column] * solution[column];
        }
        solution[row] = value / augmented[row][row];
    }
    Ok(solution)
}

/// A fitted kernel ridge regression model for `+/-1` labels.
#[derive(Clone, Debug, PartialEq)]
pub struct KernelRidgeModel {
    /// Dual coefficients, one per training row.
    pub coefficients: Vec<f64>,
    /// Regularization strength used during fitting.
    pub regularization: f64,
}

impl KernelRidgeModel {
    /// Fits `(K + lambda I) alpha = y`.
    pub fn fit(kernel: &[Vec<f64>], labels: &[i8], regularization: f64) -> Result<Self, QmlError> {
        let n = labels.len();
        if n == 0 || kernel.len() != n || kernel.iter().any(|row| row.len() != n) {
            return Err(QmlError::ShapeMismatch(
                "kernel must be square and match the label count".to_owned(),
            ));
        }
        if !regularization.is_finite() || regularization < 0.0 {
            return Err(QmlError::InvalidDataset(
                "regularization must be finite and non-negative".to_owned(),
            ));
        }
        let matrix: Vec<Vec<f64>> = kernel
            .iter()
            .enumerate()
            .map(|(row, values)| {
                values
                    .iter()
                    .enumerate()
                    .map(|(column, &value)| {
                        value + if row == column { regularization } else { 0.0 }
                    })
                    .collect()
            })
            .collect();
        let targets: Vec<f64> = labels.iter().map(|&value| f64::from(value)).collect();
        Ok(Self {
            coefficients: solve(&matrix, &targets)?,
            regularization,
        })
    }

    /// Predicts real-valued scores; the class is `sign(score)`.
    pub fn predict(&self, kernel: &[Vec<f64>]) -> Result<Vec<f64>, QmlError> {
        if kernel
            .iter()
            .any(|row| row.len() != self.coefficients.len())
        {
            return Err(QmlError::ShapeMismatch(
                "test kernel columns must match the training row count".to_owned(),
            ));
        }
        kernel
            .iter()
            .map(|row| {
                Ok(row
                    .iter()
                    .zip(self.coefficients.iter())
                    .map(|(value, coefficient)| value * coefficient)
                    .sum())
            })
            .collect()
    }

    /// Predicts `+1` / `-1` classes.
    pub fn predict_classes(&self, kernel: &[Vec<f64>]) -> Result<Vec<i8>, QmlError> {
        Ok(self
            .predict(kernel)?
            .into_iter()
            .map(|score| if score >= 0.0 { 1 } else { -1 })
            .collect())
    }
}

/// How a sampled kernel matrix is repaired before fitting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PsdMethod {
    /// Symmetrize, then clip negative eigenvalues to zero. This is the
    /// closest PSD matrix in any unitarily invariant norm, as implemented by
    /// PennyLane's `threshold_matrix`.
    Clip,
    /// Symmetrize, then add `-min_eigenvalue + 1e-12` to the diagonal.
    Shift,
}

fn symmetrize(matrix: &[Vec<f64>]) -> Result<Vec<Vec<f64>>, QmlError> {
    let n = matrix.len();
    if n == 0 || matrix.iter().any(|row| row.len() != n) {
        return Err(QmlError::ShapeMismatch(
            "kernel must be a non-empty square matrix".to_owned(),
        ));
    }
    Ok((0..n)
        .map(|i| {
            (0..n)
                .map(|j| (matrix[i][j] + matrix[j][i]) / 2.0)
                .collect()
        })
        .collect())
}

/// Repairs a sampled kernel matrix and reports its smallest eigenvalue.
///
/// The returned matrix is symmetric and PSD up to numerical tolerance. Its
/// diagonal is not forced back to one: use the original diagonal if that
/// invariant matters more than the PSD projection.
pub fn stabilize_kernel_matrix(
    matrix: &[Vec<f64>],
    method: PsdMethod,
) -> Result<(Vec<Vec<f64>>, f64), QmlError> {
    stabilize_kernel_matrix_with_diagonal(matrix, method, false)
        .map(|(repaired, minimum, _)| (repaired, minimum))
}

/// Repairs a kernel matrix and optionally rescales it to unit diagonal.
///
/// Rescaling divides `K[i][j]` by `sqrt(K[i][i] * K[j][j])`. This is a cheap
/// correlation normalization, not the semidefinite program used by
/// PennyLane's `closest_psd_matrix(fix_diagonal=True)`. The boolean in the
/// result says whether rescaling was applied.
pub fn stabilize_kernel_matrix_with_diagonal(
    matrix: &[Vec<f64>],
    method: PsdMethod,
    fix_diagonal: bool,
) -> Result<(Vec<Vec<f64>>, f64, bool), QmlError> {
    let symmetric = symmetrize(matrix)?;
    let n = symmetric.len();
    let space = HilbertSpace::new(vec![n]).map_err(|e| QmlError::Simulation(e.to_string()))?;
    let entries = symmetric
        .iter()
        .flat_map(|row| row.iter().map(|&value| Complex64::new(value, 0.0)))
        .collect();
    let operator = Operator::new(space.clone(), space, entries)
        .map_err(|e| QmlError::Simulation(e.to_string()))?;
    let system = operator
        .hermitian_eigensystem(1e-10, 1000)
        .map_err(|e| QmlError::Simulation(e.to_string()))?;
    let eigenvalues = system.eigenvalues().to_vec();
    let minimum = eigenvalues.first().copied().unwrap_or(0.0);
    if minimum >= 0.0 && method == PsdMethod::Clip && !fix_diagonal {
        return Ok((symmetric, minimum, false));
    }
    let repaired = match method {
        PsdMethod::Clip => {
            let vectors = system.eigenvectors().entries();
            let clipped: Vec<f64> = eigenvalues
                .iter()
                .map(|&value| if value > 0.0 { value } else { 0.0 })
                .collect();
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| {
                            (0..n)
                                .map(|k| vectors[i * n + k].re * clipped[k] * vectors[j * n + k].re)
                                .sum()
                        })
                        .collect()
                })
                .collect()
        }
        PsdMethod::Shift => {
            let shift = (-minimum).max(0.0) + 1e-12;
            (0..n)
                .map(|i| {
                    (0..n)
                        .map(|j| symmetric[i][j] + if i == j { shift } else { 0.0 })
                        .collect()
                })
                .collect()
        }
    };
    if !fix_diagonal {
        return Ok((repaired, minimum, false));
    }
    let mut scales = vec![0.0f64; n];
    for (index, scale) in scales.iter_mut().enumerate() {
        let value = repaired[index][index];
        if !value.is_finite() || value <= 0.0 {
            return Err(QmlError::SingularKernel);
        }
        *scale = value.sqrt();
    }
    let normalized = (0..n)
        .map(|i| {
            (0..n)
                .map(|j| repaired[i][j] / (scales[i] * scales[j]))
                .collect()
        })
        .collect();
    Ok((normalized, minimum, true))
}

fn inner(left: &[Complex64], right: &[Complex64]) -> Complex64 {
    left.iter()
        .zip(right.iter())
        .map(|(a, b)| a.conj() * *b)
        .fold(Complex64::ZERO, |sum, value| sum + value)
}

fn state_derivative(
    circuit: &ParameterizedCircuit,
    parameters: &[f64],
    inputs: &[f64],
    qubits: usize,
    index: usize,
) -> Result<Vec<Complex64>, QmlError> {
    let delta = 1e-4f64;
    let mut plus = parameters.to_vec();
    let mut minus = parameters.to_vec();
    plus[index] += delta;
    minus[index] -= delta;
    let forward = circuit
        .run_with_inputs(inputs, &plus, qubits)
        .map_err(|e| QmlError::Simulation(e.to_string()))?;
    let backward = circuit
        .run_with_inputs(inputs, &minus, qubits)
        .map_err(|e| QmlError::Simulation(e.to_string()))?;
    Ok(forward
        .amplitudes()
        .iter()
        .zip(backward.amplitudes().iter())
        .map(|(a, b)| (*a - *b) / (2.0 * delta))
        .collect())
}

/// Pure-state quantum Fisher information matrix via finite differences.
///
/// `F_ij = 4 Re(<d_i|d_j> - <d_i|psi><psi|d_j>)`, matching PennyLane's QFIM
/// convention. The caller supplies the parameterised circuit, its parameters,
/// optional encoded inputs and the qubit count.
pub fn quantum_fisher_matrix(
    circuit: &ParameterizedCircuit,
    parameters: &[f64],
    inputs: &[f64],
    qubits: usize,
) -> Result<Vec<Vec<f64>>, QmlError> {
    let count = parameters.len();
    if count != circuit.parameter_count() {
        return Err(QmlError::ShapeMismatch(format!(
            "expected {} parameters, got {count}",
            circuit.parameter_count()
        )));
    }
    let state = circuit
        .run_with_inputs(inputs, parameters, qubits)
        .map_err(|e| QmlError::Simulation(e.to_string()))?;
    let ket = state.amplitudes();
    let derivatives = (0..count)
        .map(|index| state_derivative(circuit, parameters, inputs, qubits, index))
        .collect::<Result<Vec<_>, _>>()?;
    let overlaps = derivatives
        .iter()
        .map(|derivative| inner(derivative, ket))
        .collect::<Vec<_>>();
    Ok((0..count)
        .map(|i| {
            (0..count)
                .map(|j| {
                    let projector = overlaps[i].conj() * overlaps[j];
                    4.0f64 * (inner(&derivatives[i], &derivatives[j]) - projector).re
                })
                .collect()
        })
        .collect())
}

/// Solves `(F + regularization I) natural = gradient`.
pub fn quantum_natural_gradient(
    fisher: &[Vec<f64>],
    gradient: &[f64],
    regularization: f64,
) -> Result<Vec<f64>, QmlError> {
    let count = gradient.len();
    if fisher.len() != count || fisher.iter().any(|row| row.len() != count) {
        return Err(QmlError::ShapeMismatch(
            "QFIM must be square and match the gradient length".to_owned(),
        ));
    }
    if !regularization.is_finite() || regularization < 0.0 {
        return Err(QmlError::InvalidDataset(
            "QNG regularization must be finite and non-negative".to_owned(),
        ));
    }
    let matrix = fisher
        .iter()
        .enumerate()
        .map(|(i, row)| {
            row.iter()
                .enumerate()
                .map(|(j, &value)| value + if i == j { regularization } else { 0.0 })
                .collect()
        })
        .collect::<Vec<Vec<f64>>>();
    solve(&matrix, gradient)
}

impl ParameterizedCircuit {
    /// Trains a binary classifier with quantum natural gradient preconditioning.
    ///
    /// For each minibatch the QFIM is averaged over the encoded inputs, then
    /// `(F + regularization I)^-1 grad` is passed to Adam. This is the full
    /// pure-state QFIM, not PennyLane's block-diagonal approximation, so the
    /// cost grows with the parameter count.
    #[allow(clippy::too_many_arguments)]
    pub fn train_binary_classifier_qng(
        &self,
        data: &[(Vec<f64>, f64)],
        parameters: &[f64],
        qubits: usize,
        observable: SingleQubitObservable,
        observable_qubit: usize,
        config: QmlTrainingConfig,
        regularization: f64,
    ) -> Result<Vec<f64>, QmlError> {
        if !config.learning_rate.is_finite()
            || config.learning_rate <= 0.0
            || config.batch_size == 0
        {
            return Err(QmlError::InvalidDataset(
                "QNG training needs a positive learning rate and batch size".to_owned(),
            ));
        }
        self.binary_cross_entropy_and_gradient(
            data,
            parameters,
            qubits,
            observable,
            observable_qubit,
        )
        .map_err(|error| QmlError::Simulation(error.to_string()))?;
        let count = self.parameter_count();
        let mut weights = parameters.to_vec();
        let mut optimizer = Adam::new(count);
        let mut order: Vec<usize> = (0..data.len()).collect();
        let mut rng = SmallRng::seeded(config.seed);
        for _ in 0..config.epochs {
            for index in (1..order.len()).rev() {
                let other = (rng.next_u64() as usize) % (index + 1);
                order.swap(index, other);
            }
            for indices in order.chunks(config.batch_size) {
                let batch: Vec<(Vec<f64>, f64)> =
                    indices.iter().map(|&index| data[index].clone()).collect();
                let (_, gradient) = self
                    .binary_cross_entropy_and_gradient(
                        &batch,
                        &weights,
                        qubits,
                        observable,
                        observable_qubit,
                    )
                    .map_err(|error| QmlError::Simulation(error.to_string()))?;
                let mut fisher = vec![vec![0.0f64; count]; count];
                for (inputs, _) in &batch {
                    let contribution = quantum_fisher_matrix(self, &weights, inputs, qubits)?;
                    for row in 0..count {
                        for column in 0..count {
                            fisher[row][column] += contribution[row][column];
                        }
                    }
                }
                for row in fisher.iter_mut() {
                    for value in row.iter_mut() {
                        *value /= batch.len() as f64;
                    }
                }
                let natural = quantum_natural_gradient(&fisher, &gradient, regularization)?;
                optimizer
                    .update(&mut weights, &natural, config.learning_rate)
                    .map_err(|error| QmlError::Simulation(error.to_string()))?;
            }
        }
        Ok(weights)
    }
}
