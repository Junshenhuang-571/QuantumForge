//! Sweep-Trained Tensor-Train Born Machine (STTBM).
//!
//! This is a small, deterministic prototype of the fourth design in
//! `docs/research/trainable-quantum-ai-frameworks.md`.
//!
//! A matrix product state (MPS) defines a distribution over `n` binary inputs:
//! `p(x) = |psi(x)|^2 / Z`, where `Z = sum_x |psi(x)|^2`. The trainable
//! parameters are the local core tensors and the bond dimension `chi` bounds
//! capacity.
//!
//! Training uses local two-site sweeps. At each pair of neighbouring sites the
//! other cores give left and right environments. The code builds a local linear
//! least-squares problem for the two-site tensor that fits the square-root
//! amplitudes of the smoothed input distribution, solves it with a regularized
//! solve, splits the result with an SVD, and truncates back to `chi`. There is no
//! gradient tape, no Adam state, and no minibatch backprop.
//!
//! Every quantity is exact in floating-point arithmetic. The full distribution
//! is enumerated over `2^n` inputs, so the cost grows exponentially with `n`.
//! This is a research prototype, not a general-purpose density model and not a
//! claim of quantum advantage.

use faer::Mat;
use num_complex::Complex64 as C;
use std::error::Error;
use std::fmt;

/// Errors from the STTBM model.
#[derive(Clone, Debug, PartialEq)]
pub enum SttbmError {
    /// The training dataset is empty.
    EmptyDataset,
    /// The input row is empty.
    EmptyInput,
    /// An input feature is not `0` or `1`.
    NonBinaryFeature {
        /// Feature position.
        index: usize,
        /// Rejected value.
        value: u8,
    },
    /// Training rows do not all have the same width.
    RowWidthMismatch,
    /// The input width is too small or too large for the sweep trainer.
    InvalidWidth(usize),
    /// The bond dimension is zero.
    InvalidBondDimension(usize),
    /// The sweep count is zero.
    InvalidSweeps(usize),
    /// A regularization or smoothing value is negative or not finite.
    InvalidHyperparameter {
        /// Name of the rejected hyperparameter.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// The regularized local linear system could not be solved.
    SingularSystem,
    /// The MPS has zero norm and cannot define a probability distribution.
    ZeroNorm,
    /// The tensor-network linear algebra failed.
    LinearAlgebra(String),
}

impl fmt::Display for SttbmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyDataset => write!(f, "STTBM training dataset must not be empty"),
            Self::EmptyInput => write!(f, "STTBM input must contain at least one feature"),
            Self::NonBinaryFeature { index, value } => {
                write!(f, "STTBM feature {index} must be 0 or 1, got {value}")
            }
            Self::RowWidthMismatch => {
                write!(f, "STTBM input rows must all have the same width")
            }
            Self::InvalidWidth(width) => {
                write!(f, "STTBM input width must be between 2 and 20, got {width}")
            }
            Self::InvalidBondDimension(value) => {
                write!(f, "STTBM bond dimension must be positive, got {value}")
            }
            Self::InvalidSweeps(value) => {
                write!(f, "STTBM sweep count must be positive, got {value}")
            }
            Self::InvalidHyperparameter { name, value } => write!(
                f,
                "STTBM {name} must be finite and non-negative, got {value}"
            ),
            Self::SingularSystem => write!(f, "STTBM regularized local system is singular"),
            Self::ZeroNorm => write!(f, "STTBM state has zero norm"),
            Self::LinearAlgebra(message) => {
                write!(f, "STTBM tensor-network linear algebra failed: {message}")
            }
        }
    }
}

impl Error for SttbmError {}

/// Hyperparameters for [`TensorTrainBornMachine::fit`].
#[derive(Clone, Debug, PartialEq)]
pub struct SttbmConfig {
    /// Maximum bond dimension `chi` retained after each SVD split.
    pub bond_dim: usize,
    /// Number of left-to-right plus right-to-left sweep cycles.
    pub sweeps: usize,
    /// Ridge regularization added to each local normal-equation system.
    pub regularization: f64,
    /// Laplace smoothing added to each empirical state count.
    pub smoothing: f64,
    /// Seed for the deterministic initial cores.
    pub seed: u64,
}

impl Default for SttbmConfig {
    fn default() -> Self {
        Self {
            bond_dim: 2,
            sweeps: 6,
            regularization: 1e-6,
            smoothing: 0.05,
            seed: 2027,
        }
    }
}

/// A fitted Sweep-Trained Tensor-Train Born Machine.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorTrainBornMachine {
    n_sites: usize,
    bond_dim: usize,
    /// Bond dimensions at every boundary: `bonds[0] = bonds[n] = 1`.
    bonds: Vec<usize>,
    /// Flat site cores. Core `i` has shape `[bonds[i], 2, bonds[i + 1]]`.
    cores: Vec<Vec<C>>,
}

/// Small deterministic pseudo-random generator for core initialization.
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

fn validate_input(input: &[u8]) -> Result<(), SttbmError> {
    if input.is_empty() {
        return Err(SttbmError::EmptyInput);
    }
    for (index, &value) in input.iter().enumerate() {
        if value > 1 {
            return Err(SttbmError::NonBinaryFeature { index, value });
        }
    }
    Ok(())
}

fn validate_samples(samples: &[Vec<u8>]) -> Result<usize, SttbmError> {
    if samples.is_empty() {
        return Err(SttbmError::EmptyDataset);
    }
    let width = samples[0].len();
    if !(2..=20).contains(&width) {
        return Err(SttbmError::InvalidWidth(width));
    }
    for row in samples {
        if row.len() != width {
            return Err(SttbmError::RowWidthMismatch);
        }
        validate_input(row)?;
    }
    Ok(width)
}

fn validate_config(config: &SttbmConfig) -> Result<(), SttbmError> {
    if config.bond_dim == 0 {
        return Err(SttbmError::InvalidBondDimension(config.bond_dim));
    }
    if config.sweeps == 0 {
        return Err(SttbmError::InvalidSweeps(config.sweeps));
    }
    if !config.regularization.is_finite() || config.regularization < 0.0 {
        return Err(SttbmError::InvalidHyperparameter {
            name: "regularization",
            value: config.regularization,
        });
    }
    if !config.smoothing.is_finite() || config.smoothing < 0.0 {
        return Err(SttbmError::InvalidHyperparameter {
            name: "smoothing",
            value: config.smoothing,
        });
    }
    Ok(())
}

fn row_index(row: &[u8]) -> usize {
    row.iter().enumerate().fold(0usize, |index, (site, &bit)| {
        index | (usize::from(bit) << site)
    })
}

/// Deterministic initial bond dimensions, limited by the physical dimension at
/// each cut.
fn initial_bonds(n_sites: usize, bond_dim: usize) -> Vec<usize> {
    let mut bonds = vec![1usize; n_sites + 1];
    for (cut, bond) in bonds.iter_mut().enumerate().take(n_sites).skip(1) {
        let max_left = 1usize << cut;
        let max_right = 1usize << (n_sites - cut);
        *bond = bond_dim.min(max_left).min(max_right).max(1);
    }
    bonds[n_sites] = 1;
    bonds
}

/// Solve a dense complex linear system `matrix * x = rhs` by Gaussian
/// elimination with partial pivoting.
fn solve_complex(matrix: &[C], rhs: &[C], dimension: usize) -> Result<Vec<C>, SttbmError> {
    let mut a = matrix.to_vec();
    let mut b = rhs.to_vec();
    for column in 0..dimension {
        let mut pivot = column;
        let mut best = a[column * dimension + column].norm_sqr();
        for row in (column + 1)..dimension {
            let value = a[row * dimension + column].norm_sqr();
            if value > best {
                best = value;
                pivot = row;
            }
        }
        if best < 1e-30 {
            return Err(SttbmError::SingularSystem);
        }
        if pivot != column {
            for index in column..dimension {
                a.swap(column * dimension + index, pivot * dimension + index);
            }
            b.swap(column, pivot);
        }
        let pivot_value = a[column * dimension + column];
        for row in (column + 1)..dimension {
            let factor = a[row * dimension + column] / pivot_value;
            if factor == C::new(0.0, 0.0) {
                continue;
            }
            a[row * dimension + column] = C::new(0.0, 0.0);
            for index in (column + 1)..dimension {
                let value = a[column * dimension + index];
                a[row * dimension + index] -= factor * value;
            }
            let value = b[column];
            b[row] -= factor * value;
        }
    }
    let mut solution = vec![C::new(0.0, 0.0); dimension];
    for row in (0..dimension).rev() {
        let mut value = b[row];
        for column in (row + 1)..dimension {
            value -= a[row * dimension + column] * solution[column];
        }
        let diagonal = a[row * dimension + row];
        if diagonal.norm_sqr() < 1e-30 {
            return Err(SttbmError::SingularSystem);
        }
        solution[row] = value / diagonal;
    }
    Ok(solution)
}

/// Return type of [`svd_complex`]: `(u, s, vt)`.
type SvdParts = (Vec<C>, Vec<f64>, Vec<C>);

/// Thin complex SVD via faer. Returns `(u, s, vt)` with `u` of shape
/// `rows x k`, `s` of length `k`, and `vt` of shape `k x cols`.
fn svd_complex(matrix: &[C], rows: usize, cols: usize) -> Result<SvdParts, SttbmError> {
    let mut dense = Mat::<C>::zeros(rows, cols);
    for row in 0..rows {
        for column in 0..cols {
            dense[(row, column)] = matrix[row * cols + column];
        }
    }
    let svd = dense
        .thin_svd()
        .map_err(|error| SttbmError::LinearAlgebra(format!("{error:?}")))?;
    let u_mat = svd.U();
    let s_diag = svd.S();
    let v_mat = svd.V();
    let k = rows.min(cols);
    let mut u = vec![C::new(0.0, 0.0); rows * k];
    for row in 0..rows {
        for column in 0..k {
            u[row * k + column] = u_mat[(row, column)];
        }
    }
    let mut s = vec![0.0f64; k];
    for (index, value) in s.iter_mut().enumerate() {
        *value = s_diag[index].re;
    }
    let mut vt = vec![C::new(0.0, 0.0); k * cols];
    for row in 0..k {
        for column in 0..cols {
            vt[row * cols + column] = v_mat[(column, row)].conj();
        }
    }
    Ok((u, s, vt))
}

impl TensorTrainBornMachine {
    /// Fit a Born machine on binary samples with local two-site sweeps.
    ///
    /// `samples` rows must all have the same width between 2 and 20. Each row
    /// is one training example. The target amplitude of every state is the
    /// square root of the Laplace-smoothed empirical frequency.
    pub fn fit(samples: &[Vec<u8>], config: &SttbmConfig) -> Result<Self, SttbmError> {
        let (mut model, targets) = Self::prepare_training(samples, config)?;
        let n_sites = model.n_sites;
        for _ in 0..config.sweeps {
            for site in 0..(n_sites - 1) {
                model.local_update(site, &targets, config.regularization)?;
            }
            model.normalize()?;
            for site in (0..(n_sites - 1)).rev() {
                model.local_update(site, &targets, config.regularization)?;
            }
            model.normalize()?;
        }
        Ok(model)
    }

    fn prepare_training(
        samples: &[Vec<u8>],
        config: &SttbmConfig,
    ) -> Result<(Self, Vec<f64>), SttbmError> {
        let n_sites = validate_samples(samples)?;
        validate_config(config)?;
        let states = 1usize << n_sites;
        let mut counts = vec![0.0f64; states];
        for row in samples {
            counts[row_index(row)] += 1.0;
        }
        let sample_count = samples.len() as f64;
        let total = sample_count + config.smoothing * states as f64;
        let targets: Vec<f64> = counts
            .iter()
            .map(|count| ((count + config.smoothing) / total).max(0.0).sqrt())
            .collect();

        let bonds = initial_bonds(n_sites, config.bond_dim);
        let mut rng = SplitMix64::new(config.seed);
        let mut cores = Vec::with_capacity(n_sites);
        for site in 0..n_sites {
            let entries = bonds[site] * 2 * bonds[site + 1];
            let core = (0..entries)
                .map(|_| C::new(rng.next_signed() * 0.5, rng.next_signed() * 0.5))
                .collect();
            cores.push(core);
        }
        let model = Self {
            n_sites,
            bond_dim: config.bond_dim,
            bonds,
            cores,
        };
        Ok((model, targets))
    }

    /// Number of sites (input bits).
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Maximum bond dimension requested at fit time.
    pub fn bond_dim(&self) -> usize {
        self.bond_dim
    }

    /// Number of trained real scalar parameters: two per complex core entry.
    pub fn parameter_count(&self) -> usize {
        self.cores.iter().map(|core| core.len() * 2).sum()
    }

    /// Site cores of the MPS. Core `i` has shape `[bonds[i], 2, bonds[i + 1]]`.
    pub fn cores(&self) -> &[Vec<C>] {
        &self.cores
    }

    /// Bond dimensions at every boundary: `bonds[0] = bonds[n] = 1`.
    pub fn bonds(&self) -> &[usize] {
        &self.bonds
    }

    fn local_update(
        &mut self,
        site: usize,
        targets: &[f64],
        regularization: f64,
    ) -> Result<(), SttbmError> {
        let n_sites = self.n_sites;
        let bond_l = self.bonds[site];
        let bond_r = self.bonds[site + 2];
        let dimension = bond_l * 4 * bond_r;

        // Build the left environment for every prefix of bits `0..site` once.
        let mut left_table = vec![C::new(1.0, 0.0)];
        let mut left_dim = 1usize;
        for current in 0..site {
            let right_dim = self.bonds[current + 1];
            let core = &self.cores[current];
            let prefixes = left_table.len() / left_dim;
            let mut next = vec![C::new(0.0, 0.0); prefixes * 2 * right_dim];
            for prefix in 0..prefixes {
                for bit in 0..2usize {
                    let out_base = (prefix | (bit << current)) * right_dim;
                    let in_base = prefix * left_dim;
                    for a in 0..left_dim {
                        let value = left_table[in_base + a];
                        if value == C::new(0.0, 0.0) {
                            continue;
                        }
                        let core_base = (a * 2 + bit) * right_dim;
                        for (b, &entry) in core[core_base..core_base + right_dim].iter().enumerate()
                        {
                            next[out_base + b] += value * entry;
                        }
                    }
                }
            }
            left_table = next;
            left_dim = right_dim;
        }

        // Build the right environment for every suffix of bits `site+2..n_sites`
        // once. Entry `s` is indexed by `state >> (site + 2)`.
        let mut right_table = vec![C::new(1.0, 0.0)];
        let mut right_dim = 1usize;
        for current in (site + 2..n_sites).rev() {
            let next_dim = self.bonds[current];
            let core = &self.cores[current];
            let suffixes = right_table.len() / right_dim;
            let mut next = vec![C::new(0.0, 0.0); suffixes * 2 * next_dim];
            for suffix in 0..suffixes {
                for bit in 0..2usize {
                    let out_base = ((suffix << 1) | bit) * next_dim;
                    let in_base = suffix * right_dim;
                    for a in 0..next_dim {
                        let core_base = (a * 2 + bit) * right_dim;
                        let mut sum = C::new(0.0, 0.0);
                        for (b, &entry) in core[core_base..core_base + right_dim].iter().enumerate()
                        {
                            sum += entry * right_table[in_base + b];
                        }
                        next[out_base + a] = sum;
                    }
                }
            }
            right_table = next;
            right_dim = next_dim;
        }

        let left_states = 1usize << site;
        let right_states = 1usize << (n_sites - site - 2);
        let mut normal = vec![C::new(0.0, 0.0); dimension * dimension];
        let mut rhs = vec![C::new(0.0, 0.0); dimension];
        let slots = bond_l * bond_r;
        let mut entries = vec![C::new(0.0, 0.0); slots];
        let mut indices = vec![0usize; slots];

        for left_state in 0..left_states {
            let left = &left_table[left_state * bond_l..(left_state + 1) * bond_l];
            for right_state in 0..right_states {
                let right = &right_table[right_state * bond_r..(right_state + 1) * bond_r];
                let state_base = left_state | (right_state << (site + 2));
                for first in 0..2usize {
                    for second in 0..2usize {
                        let state = state_base | (first << site) | (second << (site + 1));
                        let target = C::new(targets[state], 0.0);
                        for (a, &left_value) in left.iter().enumerate() {
                            for (b, &right_value) in right.iter().enumerate() {
                                let slot = a * bond_r + b;
                                entries[slot] = left_value * right_value;
                                indices[slot] = ((a * 2 + first) * 2 + second) * bond_r + b;
                            }
                        }
                        for (p, &row) in indices.iter().enumerate() {
                            let row_value = entries[p];
                            rhs[row] += row_value.conj() * target;
                            let row_offset = row * dimension;
                            for (q, &column) in indices.iter().enumerate() {
                                normal[row_offset + column] += row_value.conj() * entries[q];
                            }
                        }
                    }
                }
            }
        }

        for diagonal in 0..dimension {
            normal[diagonal * dimension + diagonal] += C::new(regularization, 0.0);
        }
        let theta = solve_complex(&normal, &rhs, dimension)?;
        self.split_theta(site, &theta)
    }

    /// Reshape the solved two-site tensor, split it with an SVD, truncate to the
    /// bond dimension, and write the two new cores back into the model.
    fn split_theta(&mut self, site: usize, theta: &[C]) -> Result<(), SttbmError> {
        let bond_l = self.bonds[site];
        let bond_r = self.bonds[site + 2];
        // Reshape the two-site tensor into a matrix with rows (bond_l, 2) and
        // columns (2, bond_r).
        let rows = bond_l * 2;
        let cols = 2 * bond_r;
        let mut matrix = vec![C::new(0.0, 0.0); rows * cols];
        for a in 0..bond_l {
            for first in 0..2 {
                for second in 0..2 {
                    for b in 0..bond_r {
                        let theta_index = ((a * 2 + first) * 2 + second) * bond_r + b;
                        matrix[(a * 2 + first) * cols + second * bond_r + b] = theta[theta_index];
                    }
                }
            }
        }

        let (u, s, vt) = svd_complex(&matrix, rows, cols)?;
        let k = s.len();
        let mut kept = k.min(self.bond_dim);
        while kept > 1 && s[kept - 1] < 1e-12 {
            kept -= 1;
        }
        if kept == 0 {
            kept = 1;
        }

        let mut left_core = vec![C::new(0.0, 0.0); bond_l * 2 * kept];
        for a in 0..bond_l {
            for first in 0..2 {
                for bond in 0..kept {
                    left_core[(a * 2 + first) * kept + bond] = u[(a * 2 + first) * k + bond];
                }
            }
        }
        let mut right_core = vec![C::new(0.0, 0.0); kept * 2 * bond_r];
        for bond in 0..kept {
            for second in 0..2 {
                for b in 0..bond_r {
                    let value = vt[bond * cols + second * bond_r + b];
                    right_core[(bond * 2 + second) * bond_r + b] = C::new(s[bond], 0.0) * value;
                }
            }
        }
        self.cores[site] = left_core;
        self.cores[site + 1] = right_core;
        self.bonds[site + 1] = kept;
        Ok(())
    }

    /// Amplitudes `psi(x)` for all `2^n` binary inputs, indexed with site 0 as
    /// the least significant bit.
    ///
    /// The table grows one site at a time, so the cost is `O(2^n chi^2)` instead
    /// of contracting each state separately.
    pub fn amplitudes(&self) -> Result<Vec<C>, SttbmError> {
        let mut table = vec![C::new(1.0, 0.0)];
        let mut left_dim = 1usize;
        for site in 0..self.n_sites {
            let right_dim = self.bonds[site + 1];
            let core = &self.cores[site];
            let prefixes = table.len() / left_dim;
            let mut next = vec![C::new(0.0, 0.0); prefixes * 2 * right_dim];
            for prefix in 0..prefixes {
                for bit in 0..2usize {
                    let out_base = (prefix | (bit << site)) * right_dim;
                    let in_base = prefix * left_dim;
                    for a in 0..left_dim {
                        let value = table[in_base + a];
                        if value == C::new(0.0, 0.0) {
                            continue;
                        }
                        let core_base = (a * 2 + bit) * right_dim;
                        for (b, &entry) in core[core_base..core_base + right_dim].iter().enumerate()
                        {
                            next[out_base + b] += value * entry;
                        }
                    }
                }
            }
            table = next;
            left_dim = right_dim;
        }
        Ok(table)
    }

    /// Contract one binary input row to its single amplitude in `O(n chi^2)`.
    fn amplitude_of(&self, input: &[u8]) -> C {
        let mut vector = vec![C::new(1.0, 0.0)];
        for (site, &feature) in input.iter().enumerate() {
            let right_dim = self.bonds[site + 1];
            let core = &self.cores[site];
            let bit = usize::from(feature);
            let mut next = vec![C::new(0.0, 0.0); right_dim];
            for (a, &value) in vector.iter().enumerate() {
                let core_base = (a * 2 + bit) * right_dim;
                for (b, &entry) in core[core_base..core_base + right_dim].iter().enumerate() {
                    next[b] += value * entry;
                }
            }
            vector = next;
        }
        vector[0]
    }

    /// Squared norm of the full state in `O(n chi^4)`, without enumerating the
    /// `2^n` amplitudes.
    fn norm_sqr_transfer(&self) -> f64 {
        let mut environment = vec![C::new(1.0, 0.0)];
        let mut dim = 1usize;
        for site in 0..self.n_sites {
            let right_dim = self.bonds[site + 1];
            let core = &self.cores[site];
            let mut next = vec![C::new(0.0, 0.0); right_dim * right_dim];
            for a in 0..dim {
                for a2 in 0..dim {
                    let value = environment[a * dim + a2];
                    if value == C::new(0.0, 0.0) {
                        continue;
                    }
                    for bit in 0..2usize {
                        let left = &core[(a * 2 + bit) * right_dim..(a * 2 + bit + 1) * right_dim];
                        let right =
                            &core[(a2 * 2 + bit) * right_dim..(a2 * 2 + bit + 1) * right_dim];
                        for (b, &left_value) in left.iter().enumerate() {
                            let scaled = value * left_value.conj();
                            for (b2, &right_value) in right.iter().enumerate() {
                                next[b * right_dim + b2] += scaled * right_value;
                            }
                        }
                    }
                }
            }
            environment = next;
            dim = right_dim;
        }
        environment[0].re
    }

    /// Normalize the state vector to unit norm by scaling all cores.
    fn normalize(&mut self) -> Result<(), SttbmError> {
        let norm_sq = self.norm_sqr_transfer();
        if norm_sq <= 0.0 || !norm_sq.is_finite() {
            return Err(SttbmError::ZeroNorm);
        }
        let scale = 1.0 / norm_sq.sqrt();
        for core in &mut self.cores {
            for value in core {
                *value *= scale;
            }
        }
        Ok(())
    }

    /// Normalized probability distribution over all `2^n` binary inputs.
    ///
    /// Entry `x` is `p(x) = |psi(x)|^2 / Z`. The index uses site 0 as the least
    /// significant bit.
    pub fn distribution(&self) -> Result<Vec<f64>, SttbmError> {
        let amplitudes = self.amplitudes()?;
        let norm: f64 = amplitudes.iter().map(|value| value.norm_sqr()).sum();
        if norm <= 0.0 || !norm.is_finite() {
            return Err(SttbmError::ZeroNorm);
        }
        Ok(amplitudes
            .iter()
            .map(|value| value.norm_sqr() / norm)
            .collect())
    }

    /// Probability of one binary input row.
    ///
    /// This contracts the row directly, so it costs `O(n chi^4)` instead of
    /// enumerating all `2^n` states.
    pub fn probability(&self, input: &[u8]) -> Result<f64, SttbmError> {
        validate_input(input)?;
        if input.len() != self.n_sites {
            return Err(SttbmError::InvalidWidth(input.len()));
        }
        let norm_sq = self.norm_sqr_transfer();
        if norm_sq <= 0.0 || !norm_sq.is_finite() {
            return Err(SttbmError::ZeroNorm);
        }
        Ok(self.amplitude_of(input).norm_sqr() / norm_sq)
    }

    /// Mean negative log-likelihood (in nats per sample) of `samples`.
    pub fn mean_negative_log_likelihood(&self, samples: &[Vec<u8>]) -> Result<f64, SttbmError> {
        if samples.is_empty() {
            return Err(SttbmError::EmptyDataset);
        }
        for row in samples {
            validate_input(row)?;
            if row.len() != self.n_sites {
                return Err(SttbmError::RowWidthMismatch);
            }
        }
        let distribution = self.distribution()?;
        let mut total = 0.0f64;
        for row in samples {
            let probability = distribution[row_index(row)];
            if probability <= 0.0 {
                return Err(SttbmError::ZeroNorm);
            }
            total -= probability.ln();
        }
        Ok(total / samples.len() as f64)
    }
}

#[cfg(feature = "gpu")]
impl TensorTrainBornMachine {
    /// Fit a Born machine with the sweep local updates run on the GPU.
    ///
    /// The GPU builds the left and right environments and the local normal
    /// equations for every site update; the ridge solve and SVD split stay on
    /// the host because the system is small. The result matches [`Self::fit`]
    /// within floating-point rounding.
    ///
    /// Requires a maximum bond dimension of 32 or less, at most 22 sites, and a
    /// two-site tensor dimension up to 256. Larger configurations must use the
    /// CPU path.
    pub fn fit_gpu(samples: &[Vec<u8>], config: &SttbmConfig) -> Result<Self, SttbmError> {
        let (mut model, targets) = Self::prepare_training(samples, config)?;
        let n_sites = model.n_sites;
        match crate::gpu_ai::GpuSttbmTrainer::new(
            &model.cores,
            &model.bonds,
            n_sites,
            config.bond_dim,
            &targets,
        ) {
            Ok(mut trainer) => {
                for _ in 0..config.sweeps {
                    for site in 0..(n_sites - 1) {
                        model.local_update_gpu_resident(
                            site,
                            &mut trainer,
                            config.regularization,
                        )?;
                    }
                    model.normalize()?;
                    trainer
                        .set_cores(&model.cores, &model.bonds)
                        .map_err(|error| SttbmError::LinearAlgebra(error.to_string()))?;
                    for site in (0..(n_sites - 1)).rev() {
                        model.local_update_gpu_resident(
                            site,
                            &mut trainer,
                            config.regularization,
                        )?;
                    }
                    model.normalize()?;
                    trainer
                        .set_cores(&model.cores, &model.bonds)
                        .map_err(|error| SttbmError::LinearAlgebra(error.to_string()))?;
                }
                Ok(model)
            }
            Err(crate::gpu_ai::GpuAiError::InvalidInput(_)) => {
                for _ in 0..config.sweeps {
                    for site in 0..(n_sites - 1) {
                        model.local_update_gpu(site, &targets, config.regularization)?;
                    }
                    model.normalize()?;
                    for site in (0..(n_sites - 1)).rev() {
                        model.local_update_gpu(site, &targets, config.regularization)?;
                    }
                    model.normalize()?;
                }
                Ok(model)
            }
            Err(error) => Err(SttbmError::LinearAlgebra(error.to_string())),
        }
    }

    fn local_update_gpu_resident(
        &mut self,
        site: usize,
        trainer: &mut crate::gpu_ai::GpuSttbmTrainer,
        regularization: f64,
    ) -> Result<(), SttbmError> {
        let (mut normal, rhs) = trainer
            .local_system(site)
            .map_err(|error| SttbmError::LinearAlgebra(error.to_string()))?;
        let dimension = self.bonds[site] * 4 * self.bonds[site + 2];
        for diagonal in 0..dimension {
            normal[diagonal * dimension + diagonal] += C::new(regularization, 0.0);
        }
        let theta = solve_complex(&normal, &rhs, dimension)?;
        self.split_theta(site, &theta)?;
        let map = |error: crate::gpu_ai::GpuAiError| SttbmError::LinearAlgebra(error.to_string());
        trainer.set_bonds(&self.bonds).map_err(map)?;
        trainer.set_core(site, &self.cores[site]).map_err(map)?;
        trainer
            .set_core(site + 1, &self.cores[site + 1])
            .map_err(map)?;
        Ok(())
    }

    fn local_update_gpu(
        &mut self,
        site: usize,
        targets: &[f64],
        regularization: f64,
    ) -> Result<(), SttbmError> {
        let (mut normal, rhs) = crate::gpu_ai::sttbm_local_system(
            &self.cores,
            &self.bonds,
            self.n_sites,
            site,
            targets,
        )
        .map_err(|error| SttbmError::LinearAlgebra(error.to_string()))?;
        let dimension = self.bonds[site] * 4 * self.bonds[site + 2];
        for diagonal in 0..dimension {
            normal[diagonal * dimension + diagonal] += C::new(regularization, 0.0);
        }
        let theta = solve_complex(&normal, &rhs, dimension)?;
        self.split_theta(site, &theta)
    }

    /// Full probability distribution computed by the GPU kernel.
    ///
    /// Requires a maximum bond dimension of 32 or less and at most 22 sites.
    pub fn distribution_gpu(&self) -> Result<Vec<f64>, SttbmError> {
        crate::gpu_ai::sttbm_distribution(&self.cores, &self.bonds, self.n_sites)
            .map_err(|error| SttbmError::LinearAlgebra(error.to_string()))
    }

    /// Mean negative log-likelihood scored from the GPU distribution.
    pub fn mean_negative_log_likelihood_gpu(&self, samples: &[Vec<u8>]) -> Result<f64, SttbmError> {
        if samples.is_empty() {
            return Err(SttbmError::EmptyDataset);
        }
        for row in samples {
            validate_input(row)?;
            if row.len() != self.n_sites {
                return Err(SttbmError::RowWidthMismatch);
            }
        }
        let distribution = self.distribution_gpu()?;
        let mut total = 0.0f64;
        for row in samples {
            let probability = distribution[row_index(row)];
            if probability <= 0.0 {
                return Err(SttbmError::ZeroNorm);
            }
            total -= probability.ln();
        }
        Ok(total / samples.len() as f64)
    }
}
