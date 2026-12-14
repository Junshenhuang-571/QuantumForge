//! Monitored quantum circuits: DMPK equations, Fokker-Planck solver, and Lyapunov spectra.
//!
//! This module implements the random-matrix theory of monitored quantum circuits
//! following Bulchandani, Sondhi, and Chalker (arXiv:2312.09216).
//!
//! Key results implemented:
//! - **Fokker-Planck equation** (Eq. 90-92): ∂ₛP = ∑ₙ [-∂_{zₙ}(DₙP) + ∂²_{zₙ}P]
//!   with Dₙ(z⃗) = 2 ∑_{m≠n} coth(zₙ - zₘ), s = Γt/8
//! - **Lyapunov spectrum for weak measurements** (Eq. 152):
//!   λₙ = -pL log 2 + (Γ/8)(N + 2 - 4n)
//! - **Lyapunov spectrum for projective measurements** (from truncated unitary ensembles)
//! - **Exact solution** of the Fokker-Planck equation (Eq. 114)
//! - **Langevin equation** simulator for stochastic trajectories (Eq. 89)

use rand_distr::{Distribution, Normal};
use std::f64::consts::PI;

/// Hyperbolic cotangent, regularized at both ends of its domain.
///
/// The DMPK drift is coth of coordinate separations, so a Langevin trajectory
/// evaluates it at arguments ranging from 0 (the coincident initial state) to
/// whatever the coordinates wander to. Both endpoints need care: see the
/// implementation for why the cut is at |x| = 700 (where the operands
/// actually overflow) rather than where the ratio already reads as ±1.
fn coth(x: f64) -> f64 {
    // The repulsive core, and one endpoint is a hard singularity while the
    // other is a floating-point limit.
    //
    // At x = 0 the DMPK Langevin equation starts every coordinate coincident
    // (z = 0 for all n) and the drift is literally undefined there:
    // sinh(0) = 0 so cosh(0)/sinh(0) = 1/0 = inf, and one inf multiplied by
    // the Euler step propagates to every coordinate.
    //
    // At large |x| both sinh and cosh overflow to inf at
    // |x| = asinh(f64::MAX) ≈ 710.476, and inf/inf is NaN rather than the
    // correct asymptote ±1. Note that the *quotient* is exactly 1.0 well
    // before that (cosh(x)/sinh(x) rounds to 1.0 from around |x| = 20), so the
    // cut is placed where the operands actually saturate, not where the ratio
    // becomes indistinguishable from its limit — a tighter cut would be
    // silently unreachable for any |x| below it.
    if x.abs() < 1e-12 {
        // Along the measure-zero diagonal the exact net drift vanishes by the
        // pairwise cancellation in Σ_{m≠n} coth(z_n − z_m); returning 0 there
        // avoids an unphysical infinite impulse while the noise immediately
        // separates the coordinates anyway.
        return 0.0;
    }
    if x.abs() > 700.0 {
        return if x > 0.0 { 1.0 } else { -1.0 };
    }
    x.cosh() / x.sinh()
}

/// Parameters for a monitored quantum circuit model.
#[derive(Debug, Clone, Copy)]
pub struct MonitoredCircuitParams {
    /// Number of qubits L
    pub num_qubits: usize,
    /// Measurement density p ∈ [0, 1]
    pub measurement_density: f64,
    /// Weak measurement strength ε ∈ [0, 1]
    pub measurement_strength: f64,
    /// Noise strength Γ (purification rate)
    pub gamma: f64,
    /// Hilbert space dimension N = 2^L
    pub n: usize,
}

impl MonitoredCircuitParams {
    /// Creates parameters for L qubits with given measurement density and strength.
    pub fn new(num_qubits: usize, measurement_density: f64, measurement_strength: f64) -> Self {
        let n = 1 << num_qubits;
        // Γ ≈ 4/N² tr[Λ²] ≈ 4/N² * 2ᴸ * [(1+ε²)^{pL} - 1]
        // For small ε: tr[Λ²] ≈ 2ᴸ * pL * ε²
        let tr_lambda_sq =
            (n as f64) * measurement_density * num_qubits as f64 * measurement_strength.powi(2);
        let gamma = 4.0 / (n as f64).powi(2) * tr_lambda_sq;
        Self {
            num_qubits,
            measurement_density,
            measurement_strength,
            gamma,
            n,
        }
    }

    /// Rescaled time s = Γt/8
    pub fn rescaled_time(&self, t: f64) -> f64 {
        self.gamma * t / 8.0
    }

    /// Purification time τ_P = Γ⁻¹
    pub fn purification_time(&self) -> f64 {
        1.0 / self.gamma
    }
}

/// Drift vector Dₙ(z⃗) = 2 ∑_{m≠n} coth(zₙ - zₘ)
pub fn drift_vector(z: &[f64]) -> Vec<f64> {
    let n = z.len();
    let mut d = vec![0.0; n];
    for i in 0..n {
        let mut sum = 0.0;
        for j in 0..n {
            if i != j {
                let diff = z[i] - z[j];
                sum += coth(diff);
            }
        }
        d[i] = 2.0 * sum;
    }
    d
}

/// Prepotential Φ(z⃗) = -2 ∑_{j<k} log sinh(zⱼ - zₖ)
pub fn prepotential(z: &[f64]) -> f64 {
    let n = z.len();
    let mut phi = 0.0;
    for j in 0..n {
        for k in (j + 1)..n {
            // On the ordered chamber every separation is positive, so the
            // argument of the logarithm is positive. The direct evaluation
            // `sinh(x).ln()` overflows to `inf` once x passes 710.476 (where
            // sinh saturates), which silently destroys the prepotential for
            // any trajectory that wanders far. The asymptotic form
            //
            //   log sinh(x) = x − ln 2 + log(1 − e^{−2x}) ≈ x − ln 2
            //
            // is accurate to better than e^{−2x} < 4e−18 for x > 20, so it
            // agrees with the direct evaluation to machine precision wherever
            // both are defined.
            let separation = z[j] - z[k];
            let log_sinh = if separation > 20.0 {
                separation - std::f64::consts::LN_2
            } else {
                separation.sinh().ln()
            };
            phi -= 2.0 * log_sinh;
        }
    }
    phi
}

/// Exact joint PDF P(z⃗, s) from Eq. (114).
///
/// The result is a density on the ordered chamber z₁ ≥ z₂ ≥ … ≥ z_N; outside
/// it the DMPK probability is zero, and the Vandermonde×sinh product would
/// otherwise be even under any swap of two coordinates and so would silently
/// assign weight to the mirrored configuration. The ordering is enforced
/// explicitly rather than left implicit.
pub fn exact_pdf(z: &[f64], s: f64) -> f64 {
    let n = z.len();
    if n == 0 {
        return 0.0;
    }
    if s <= 0.0 {
        return 0.0;
    }
    // Outside the ordered chamber the density vanishes.
    if z.windows(2).any(|pair| pair[0] < pair[1]) {
        return 0.0;
    }

    // Normalization factor
    let mut norm = 1.0 / (4.0 * PI * s).powf(n as f64 / 2.0);
    norm /= (2.0 * s).powf((n * (n - 1) / 2) as f64);
    for k in 1..n {
        norm /= factorial(k) as f64;
    }
    norm *= (-((n * (n * n - 1) / 3) as f64) * s).exp();

    // Vandermonde × sinh product
    let mut vandermonde_sinh = 1.0;
    for j in 0..n {
        for k in (j + 1)..n {
            let diff = z[j] - z[k];
            vandermonde_sinh *= diff * diff.sinh();
        }
    }

    // Gaussian factor
    let z_norm_sq: f64 = z.iter().map(|&zi| zi * zi).sum();
    let gaussian = (-z_norm_sq / (4.0 * s)).exp();

    norm * vandermonde_sinh * gaussian
}

/// Lyapunov spectrum for weak measurements (Eq. 152)
/// λₙ = -pL log 2 + (Γ/8)(N + 2 - 4n)
pub fn lyapunov_spectrum_weak(params: &MonitoredCircuitParams) -> Vec<f64> {
    let n = params.n;
    let p = params.measurement_density;
    let l = params.num_qubits as f64;
    let gamma = params.gamma;

    (1..=n)
        .map(|i| -p * l * 2.0_f64.ln() + (gamma / 8.0) * (n as f64 + 2.0 - 4.0 * i as f64))
        .collect()
}

/// Lyapunov spectrum for projective measurements (from truncated unitary ensembles)
/// λₙ = ½ [ψ((M-n+1)/2) - ψ((N-n+1)/2)] where M = 2^{(1-p)L}, N = 2^L
/// For n ≪ M this is approximately linear in n
pub fn lyapunov_spectrum_projective(params: &MonitoredCircuitParams) -> Vec<f64> {
    let n = params.n;
    let p = params.measurement_density;
    let l = params.num_qubits as f64;
    let m = (2.0_f64.powf((1.0 - p) * l)) as usize;
    let big_n = n;

    (1..=n)
        .map(|i| {
            let ni = i as f64;
            let mi = m as f64;
            let n_i = big_n as f64;
            0.5 * (digamma((mi - ni + 1.0) / 2.0) - digamma((n_i - ni + 1.0) / 2.0))
        })
        .collect()
}

/// Asymptotic drift velocities cₙ = 2(N + 1 - 2n) (Eq. 147)
pub fn asymptotic_drift_velocities(n: usize) -> Vec<f64> {
    (1..=n)
        .map(|i| 2.0 * (n as f64 + 1.0 - 2.0 * i as f64))
        .collect()
}

/// Long-time approximate PDF P_l.t.(z⃗, s) from Eq. (150)
pub fn long_time_pdf(z: &[f64], s: f64, c: &[f64]) -> f64 {
    let n = z.len();
    if s <= 0.0 || n != c.len() {
        return 0.0;
    }
    // The approximant inherits the ordered-chamber support of the exact
    // solution: outside it the DMPK probability is zero, and the product of
    // one-dimensional Gaussians alone would instead be even under any swap
    // and assign weight to the mirrored configuration.
    if z.windows(2).any(|pair| pair[0] < pair[1]) {
        return 0.0;
    }

    let mut prob = 1.0;
    for i in 0..n {
        let diff = z[i] - c[i] * s;
        prob *= (-diff * diff / (4.0 * s)).exp() / (4.0 * PI * s).sqrt();
    }
    prob
}

/// Improved long-time joint PDF for z₁, z₂ (Eq. 154)
pub fn improved_long_time_pdf_z1_z2(z1: f64, z2: f64, s: f64, c1: f64, c2: f64) -> f64 {
    if s <= 0.0 || z1 <= z2 {
        return 0.0;
    }
    let zeta = z1 - z2;
    let prefactor = zeta / (4.0 * s) * (1.0 - (-2.0 * zeta).exp());
    let gaussian = (-((z1 - c1 * s).powi(2) + (z2 - c2 * s).powi(2)) / (4.0 * s)).exp()
        / (4.0 * PI * s).sqrt();
    prefactor * gaussian
}

/// Fokker-Planck solver using finite differences
pub struct FokkerPlanckSolver {
    params: MonitoredCircuitParams,
    z_min: f64,
    grid_size: usize,
    dz: f64,
    dt: f64,
}

impl FokkerPlanckSolver {
    /// Creates a new Fokker-Planck solver with the given spatial grid.
    pub fn new(params: MonitoredCircuitParams, z_min: f64, z_max: f64, grid_size: usize) -> Self {
        let dz = (z_max - z_min) / (grid_size - 1) as f64;
        // CFL condition for stability: dt ≤ dz²/2
        let dt = 0.4 * dz * dz;
        Self {
            params,
            z_min,
            grid_size,
            dz,
            dt,
        }
    }

    /// Solves ∂ₛP = ∑ₙ [-∂_{zₙ}(DₙP) + ∂²_{zₙ}P] for 1D marginal
    /// This is a simplified 1D version; full N-D is exponentially expensive
    pub fn solve_1d_marginal(&self, s_max: f64, initial_pdf: Option<Vec<f64>>) -> Vec<Vec<f64>> {
        let mut pdf = initial_pdf.unwrap_or_else(|| {
            // Delta function at z=0 approximated as narrow Gaussian
            let mut p = vec![0.0; self.grid_size];
            let center = ((0.0 - self.z_min) / self.dz).round() as usize;
            p[center.min(self.grid_size - 1)] = 1.0 / self.dz;
            p
        });

        let steps = (s_max / self.dt).ceil() as usize;
        let mut history = Vec::with_capacity(steps + 1);
        history.push(pdf.clone());

        let z_grid: Vec<f64> = (0..self.grid_size)
            .map(|i| self.z_min + i as f64 * self.dz)
            .collect();

        for _ in 0..steps {
            let mut new_pdf = pdf.clone();
            let drift = self.compute_effective_drift_1d(&z_grid);

            for i in 1..self.grid_size - 1 {
                // ∂ₛP = -∂_z(D P) + ∂²_z P
                // Upwind for drift, central for diffusion
                let d_drift_p_dz = (drift[i] * pdf[i] - drift[i - 1] * pdf[i - 1]) / self.dz;
                let d2p_dz2 = (pdf[i + 1] - 2.0 * pdf[i] + pdf[i - 1]) / (self.dz * self.dz);

                new_pdf[i] = pdf[i] + self.dt * (-d_drift_p_dz + d2p_dz2);
            }

            // Reflecting boundaries
            new_pdf[0] = new_pdf[1];
            new_pdf[self.grid_size - 1] = new_pdf[self.grid_size - 2];

            // Renormalize
            let sum: f64 = new_pdf.iter().sum::<f64>() * self.dz;
            if sum > 0.0 {
                for v in &mut new_pdf {
                    *v /= sum;
                }
            }

            pdf = new_pdf;
            history.push(pdf.clone());
        }

        history
    }

    /// Effective drift for 1D marginal (mean-field approximation)
    fn compute_effective_drift_1d(&self, z_grid: &[f64]) -> Vec<f64> {
        let n = self.params.n;
        z_grid
            .iter()
            .map(|&z| {
                // Mean-field: other particles distributed uniformly
                // D(z) ≈ 2(n-1) * E[coth(z - z')]
                // For large separations: coth(x) ≈ sign(x)
                // Approximate with coth(z) assuming symmetric distribution
                2.0 * (n as f64 - 1.0) * coth(z)
            })
            .collect()
    }
}

/// Langevin equation simulator for stochastic trajectories (Eq. 89)
/// zₙ(t+1) - zₙ(t) = ½ ηₙ(t) + (Γ/4) ∑_{m≠n} coth(zₙ - zₘ)
pub struct LangevinSimulator {
    params: MonitoredCircuitParams,
    n: usize,
    dt: f64,
    rng: rand::rngs::ThreadRng,
}

impl LangevinSimulator {
    /// Creates a new Langevin simulator.
    pub fn new(params: MonitoredCircuitParams, dt: f64) -> Self {
        let n = params.n;
        let rng = rand::thread_rng();
        Self { params, n, dt, rng }
    }

    /// Runs a single trajectory
    /// Returns (time_steps, z_trajectories) where z_trajectories[t][n] = zₙ at time t
    pub fn run_trajectory(&mut self, num_steps: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
        let mut z = vec![0.0; self.n];
        let mut time_steps = Vec::with_capacity(num_steps + 1);
        let mut trajectories = Vec::with_capacity(num_steps + 1);

        time_steps.push(0.0);
        trajectories.push(z.clone());

        let noise_std = (self.dt).sqrt(); // η ~ N(0, Γ) but we absorb Γ into time rescaling

        for step in 1..=num_steps {
            let drift = drift_vector(&z);
            let noise: Vec<f64> = (0..self.n)
                .map(|_| Normal::new(0.0, noise_std).unwrap().sample(&mut self.rng))
                .collect();

            for i in 0..self.n {
                // zₙ(t+1) - zₙ(t) = ½ ηₙ(t) + (Γ/4) ∑_{m≠n} coth(zₙ - zₘ)
                // In rescaled time s = Γt/8, this becomes the continuous SDE
                z[i] += 0.5 * noise[i] + (self.params.gamma / 4.0) * drift[i] * self.dt;
            }

            // Enforce ordering z₁ ≥ z₂ ≥ ... ≥ zₙ. `total_cmp` (unlike
            // `partial_cmp` + unwrap) cannot panic should a coordinate ever go
            // non-finite.
            z.sort_by(|a, b| b.total_cmp(a));

            time_steps.push(step as f64 * self.dt);
            trajectories.push(z.clone());
        }

        (time_steps, trajectories)
    }

    /// Runs multiple trajectories and returns statistics
    pub fn run_ensemble(
        &mut self,
        num_trajectories: usize,
        num_steps: usize,
    ) -> (Vec<f64>, Vec<Vec<f64>>, Vec<Vec<f64>>) {
        let mut all_z = vec![vec![0.0; self.n]; num_trajectories];
        let mut mean_z = vec![vec![0.0; self.n]; num_steps + 1];
        let mut var_z = vec![vec![0.0; self.n]; num_steps + 1];

        for (traj, trajectory) in (0..num_trajectories)
            .map(|_| self.run_trajectory(num_steps).1)
            .enumerate()
        {
            for (step, z_vals) in trajectory.into_iter().enumerate() {
                mean_z[step]
                    .iter_mut()
                    .zip(z_vals.iter())
                    .for_each(|(m, &v)| *m += v);
                var_z[step]
                    .iter_mut()
                    .zip(z_vals.iter())
                    .for_each(|(v, &val)| *v += val * val);
                all_z[traj].copy_from_slice(&z_vals);
            }
        }

        // Compute mean and variance
        let inv_n = 1.0 / num_trajectories as f64;
        for step in 0..=num_steps {
            mean_z[step].iter_mut().for_each(|m| *m *= inv_n);
            for i in 0..self.n {
                var_z[step][i] = var_z[step][i] * inv_n - mean_z[step][i].powi(2);
            }
        }

        (time_steps_from_dt(self.dt, num_steps), mean_z, var_z)
    }
}

/// Extracts Lyapunov exponents from long-time trajectory data
/// λₙ = lim_{t→∞} zₙ(t) / t
pub fn extract_lyapunov_exponents(time_steps: &[f64], mean_z: &[Vec<f64>]) -> Vec<f64> {
    let num_steps = time_steps.len();
    let n = mean_z[0].len();

    if num_steps < 10 {
        return vec![0.0; n];
    }

    // Fit linear regime in the last 30% of steps
    let start = (num_steps as f64 * 0.7) as usize;
    let mut exponents = vec![0.0; n];

    for i in 0..n {
        let mut sum_t = 0.0;
        let mut sum_z = 0.0;
        let mut sum_tz = 0.0;
        let mut sum_t2 = 0.0;
        let mut count = 0;

        for step in start..num_steps {
            let t = time_steps[step];
            let z = mean_z[step][i];
            sum_t += t;
            sum_z += z;
            sum_tz += t * z;
            sum_t2 += t * t;
            count += 1;
        }

        let count_f = count as f64;
        let slope = (count_f * sum_tz - sum_t * sum_z) / (count_f * sum_t2 - sum_t * sum_t);
        exponents[i] = slope;
    }

    exponents
}

/// Computes Rényi entropies from singular values (Eq. 121)
pub fn renyi_entropy(z: &[f64], alpha: f64) -> f64 {
    // The singular values of a channel's Kraus operators enter as weights
    // w_n ∝ e^{2 z_n}, so the Rényi entropy of the reduced state is
    // S_α = (1/(1-α)) log(Σ w_n^α) + (α/(1-α)) log(Σ w_n)
    //       = (1/(1-α)) [log Σ e^{2α z_n} - α log Σ e^{2 z_n}],
    // which is the closed form below. The α → 1 limit must be taken before
    // the prefactor 1/(1-α) evaluates; doing it afterwards cancels a factor
    // of two, because log w_n = 2 z_n - log(Σ w).
    if (alpha - 1.0).abs() < 1e-12 {
        let sum_ez: f64 = z.iter().map(|&zi| (2.0 * zi).exp()).sum();
        let sum_ez_log: f64 = z.iter().map(|&zi| (2.0 * zi).exp() * zi).sum();
        if sum_ez > 0.0 {
            // S₁ = -2 Σ p_n z_n + log Z with p_n = e^{2 z_n}/Z.
            return -2.0 * (sum_ez_log / sum_ez) + sum_ez.ln();
        }
        return 0.0;
    }

    let num: f64 = z.iter().map(|&zi| (2.0 * alpha * zi).exp()).sum();
    let den: f64 = z.iter().map(|&zi| (2.0 * zi).exp()).sum();

    if den > 0.0 && num > 0.0 {
        (1.0 / (1.0 - alpha)) * (num.ln() - alpha * den.ln())
    } else {
        0.0
    }
}

/// Computes the ratio ν(t) = e^{2(z₂ - z₁)} (Eq. 14)
pub fn nu_ratio(z: &[f64]) -> f64 {
    if z.len() < 2 {
        return 0.0;
    }
    (2.0 * (z[1] - z[0])).exp()
}

/// Factorial helper
fn factorial(n: usize) -> u64 {
    (1..=n).map(|x| x as u64).product()
}

/// Digamma function ψ(x) using series approximation
fn digamma(x: f64) -> f64 {
    if x <= 0.0 {
        return f64::NAN;
    }
    // Use recurrence to shift to x > 5
    let mut result = 0.0;
    let mut xx = x;
    while xx < 5.0 {
        result -= 1.0 / xx;
        xx += 1.0;
    }
    // Asymptotic expansion for large x
    let inv = 1.0 / xx;
    let inv2 = inv * inv;
    result += xx.ln() - 0.5 * inv - inv2 / 12.0 + inv2 * inv2 / 120.0 - inv2 * inv2 * inv2 / 252.0;
    result
}

/// Returns time steps vector
fn time_steps_from_dt(dt: f64, num_steps: usize) -> Vec<f64> {
    (0..=num_steps).map(|i| i as f64 * dt).collect()
}

/// DMPK equation for standard disordered wires (β=2 case)
/// ∂_L P(λ⃗; L) = (1/γ) ∑_n ∂_{λ_n} λ_n(1+λ_n) J ∂_{λ_n} (P/J)
/// where J = ∏_{j<k} |λ_j - λ_k|^β
pub struct DMPKWire {
    n_channels: usize,
    beta: f64,
    length_scale: f64, // l (mean free path)
}

impl DMPKWire {
    /// Creates a new DMPK wire model.
    ///
    /// # Arguments
    /// * `n_channels` - Number of transport channels N
    /// * `beta` - Symmetry class: 1 (orthogonal/COE), 2 (unitary/CUE), 4 (symplectic/CSE)
    /// * `length_scale` - Mean free path l
    pub fn new(n_channels: usize, beta: f64, length_scale: f64) -> Self {
        Self {
            n_channels,
            beta,
            length_scale,
        }
    }

    /// Standard symmetry classes
    /// Orthogonal (β=1, COE): time-reversal symmetry, spin-rotation symmetry
    pub fn orthogonal(n_channels: usize, length_scale: f64) -> Self {
        Self::new(n_channels, 1.0, length_scale)
    }
    /// Unitary (β=2, CUE): broken time-reversal symmetry
    pub fn unitary(n_channels: usize, length_scale: f64) -> Self {
        Self::new(n_channels, 2.0, length_scale)
    }
    /// Symplectic (β=4, CSE): time-reversal symmetry, broken spin-rotation symmetry
    pub fn symplectic(n_channels: usize, length_scale: f64) -> Self {
        Self::new(n_channels, 4.0, length_scale)
    }

    /// Lyapunov exponents for DMPK wire in localized regime (L ≫ l)
    /// γ_n = (β/2)(n - 1/2) + 1/l
    pub fn lyapunov_spectrum(&self) -> Vec<f64> {
        (1..=self.n_channels)
            .map(|n| (self.beta / 2.0) * (n as f64 - 0.5) + 1.0 / self.length_scale)
            .collect()
    }

    /// Conductance from Lyapunov spectrum: G = (2e²/h) ∑ 1/cosh²(γ_n L)
    pub fn conductance(&self, length: f64) -> f64 {
        self.lyapunov_spectrum()
            .iter()
            .map(|&g| 1.0 / (g * length).cosh().powi(2))
            .sum()
    }

    /// Shot noise power: S = ∑ 1/cosh²(γ_n L) * tanh²(γ_n L) / ∑ 1/cosh²(γ_n L)
    pub fn shot_noise(&self, length: f64) -> f64 {
        let spec = self.lyapunov_spectrum();
        let mut num = 0.0;
        let mut den = 0.0;
        for &g in &spec {
            let cosh_sq = (g * length).cosh().powi(2);
            let inv = 1.0 / cosh_sq;
            den += inv;
            num += inv * (g * length).tanh().powi(2);
        }
        if den > 0.0 { num / den } else { 0.0 }
    }

    /// Localization length ξ = 1/γ₁ (smallest Lyapunov exponent)
    pub fn localization_length(&self) -> f64 {
        1.0 / self.lyapunov_spectrum()[0]
    }

    /// Transmission eigenvalue density in the metallic regime (L ≪ ξ)
    /// ρ(τ) = (βN/2) / (τ √(1-τ)) for τ ∈ [0, 1] (DMPK universal limit)
    pub fn transmission_density(&self, tau: f64) -> f64 {
        if tau <= 0.0 || tau >= 1.0 {
            return 0.0;
        }
        (self.beta * self.n_channels as f64 / 2.0) / (tau * (1.0 - tau).sqrt())
    }
}

/// 2D Fokker-Planck solver for the joint PDF P(z₁, z₂; s).
///
/// Both coordinates live on the same grid `[-half_width, half_width]`, so the
/// ordered chamber z₁ ≥ z₂ is exactly the lower triangle `i ≥ j` of the grid.
/// With a shared domain the constraint is well defined; with two unrelated
/// ranges the "forbidden chamber" would either be empty or cover the whole
/// grid, neither of which corresponds to the DMPK integration region.
///
/// ∂ₛP = -∂_{z₁}(D₁P) - ∂_{z₂}(D₂P) + ∂²_{z₁}P + ∂²_{z₂}P
/// with D₁ = 2 coth(z₁ - z₂), D₂ = 2 coth(z₂ - z₁) = -D₁
pub struct FokkerPlanck2D {
    half_width: f64,
    grid_size: usize,
    dz: f64,
    dt: f64,
}

impl FokkerPlanck2D {
    /// Creates a new 2D Fokker-Planck solver with both coordinates on
    /// `[-half_width, half_width]`, discretized on a `grid_size × grid_size`
    /// lattice.
    pub fn new(half_width: f64, grid_size: usize) -> Self {
        let dz = 2.0 * half_width / (grid_size - 1) as f64;
        // Two stability limits bind at once: the diffusive CFL dt ≤ dz²/2 and,
        // because the drift diverges as ~2/Δ on the diagonal, the advective
        // CFL dt ≤ dz/|D|max with |D|max = 2 coth(dz) evaluated at the closest
        // admissible separation Δ = dz. Taking the stricter of the two keeps
        // the explicit update stable where either alone would not.
        let drift_max = 2.0 * coth(dz);
        let dt = 0.4 * (dz * dz).min(dz / drift_max);
        Self {
            half_width,
            grid_size,
            dz,
            dt,
        }
    }

    /// Coordinate value of grid index `i` in either coordinate.
    pub fn coordinate(&self, i: usize) -> f64 {
        -self.half_width + i as f64 * self.dz
    }

    /// Solves the 2D Fokker-Planck equation up to rescaled time s_max.
    /// Returns (time_steps, PDF_history) where PDF_history[t][i][j] = P(z₁ᵢ, z₂ⱼ, s_t),
    /// with `i` indexing z₁ and `j` indexing z₂ on the shared grid.
    pub fn solve(
        &self,
        s_max: f64,
        initial_pdf: Option<Vec<Vec<f64>>>,
    ) -> (Vec<f64>, Vec<Vec<Vec<f64>>>) {
        let mut pdf = initial_pdf.unwrap_or_else(|| self.initial_delta());
        let steps = (s_max / self.dt).ceil() as usize;
        let mut history = Vec::with_capacity(steps + 1);
        history.push(pdf.clone());

        // Only the open chamber 1 ≤ j < i ≤ grid_size-2 is integrated.
        // The diagonal z₁ = z₂ is where D = 2 coth(0) diverges, so the
        // stencil would read an infinite drift there and produce NaN every
        // step; it is a measure-zero line and is excluded from the
        // support, which acts as an absorbing boundary for the separation
        // coordinate.
        for _ in 0..steps {
            let mut new_pdf = vec![vec![0.0; self.grid_size]; self.grid_size];

            for i in 1..self.grid_size - 1 {
                for j in 1..i.min(self.grid_size - 1) {
                    let z1 = self.coordinate(i);
                    let z2 = self.coordinate(j);

                    // Drift at each of the four cell faces. D = 2 coth
                    // diverges as ~2/Δ on the diagonal, which is why the
                    // conservative upwind flux form is required: the naive
                    // (D_i P_i − D_{i−1} P_{i−1})/dz split leaves the scheme
                    // unstable whenever |dt/dz²| is comparable to 1/Δ_min.
                    let d1_left = 2.0 * coth((z1 - 0.5 * self.dz) - z2);
                    let d1_right = 2.0 * coth((z1 + 0.5 * self.dz) - z2);
                    let d2_left = 2.0 * coth(z1 - (z2 - 0.5 * self.dz));
                    let d2_right = 2.0 * coth(z1 - (z2 + 0.5 * self.dz));

                    // Upwind flux F = D·P: the value carried across a face comes from the
                    // cell the flow originates in (`from_lower` when the drift
                    // pushes in the positive direction, otherwise
                    // `from_upper`).
                    let face_flux = |d: f64, from_lower: f64, from_upper: f64| {
                        d * if d >= 0.0 { from_lower } else { from_upper }
                    };

                    let f1_left = face_flux(d1_left, pdf[i - 1][j], pdf[i][j]);
                    let f1_right = face_flux(d1_right, pdf[i][j], pdf[i + 1][j]);
                    let f2_left = face_flux(d2_left, pdf[i][j - 1], pdf[i][j]);
                    let f2_right = face_flux(d2_right, pdf[i][j], pdf[i][j + 1]);

                    let d_d1p_dz1 = (f1_right - f1_left) / self.dz;
                    let d_d2p_dz2 = (f2_right - f2_left) / self.dz;

                    let d2p_dz12 =
                        (pdf[i + 1][j] - 2.0 * pdf[i][j] + pdf[i - 1][j]) / (self.dz * self.dz);
                    let d2p_dz22 =
                        (pdf[i][j + 1] - 2.0 * pdf[i][j] + pdf[i][j - 1]) / (self.dz * self.dz);

                    new_pdf[i][j] =
                        pdf[i][j] + self.dt * (-d_d1p_dz1 - d_d2p_dz2 + d2p_dz12 + d2p_dz22);
                }
            }

            // Reflecting boundaries on both coordinates
            for row in &mut new_pdf {
                row[0] = row[1];
                row[self.grid_size - 1] = row[self.grid_size - 2];
            }
            for i in 0..self.grid_size {
                new_pdf[0][i] = new_pdf[1][i];
                new_pdf[self.grid_size - 1][i] = new_pdf[self.grid_size - 2][i];
            }

            // The forbidden chamber z₁ < z₂ (i < j) is never integrated above;
            // clear it explicitly so a custom initial condition cannot leak
            // probability across the diagonal.
            for (i, row) in new_pdf.iter_mut().enumerate() {
                for v in row.iter_mut().skip(i + 1) {
                    *v = 0.0;
                }
            }

            // A robust positivity floor: with the strongest drift on the grid
            // the explicit update can still dip slightly negative in a few
            // cells. Clamping to zero keeps the density interpretable as a
            // probability; the mass it removes is restored by the
            // renormalization below.
            for row in &mut new_pdf {
                for v in row.iter_mut() {
                    if !v.is_finite() || *v < 0.0 {
                        *v = 0.0;
                    }
                }
            }

            // Renormalize over the ordered chamber only.
            let sum: f64 = new_pdf.iter().flatten().sum::<f64>() * self.dz * self.dz;
            if sum > 0.0 {
                for row in &mut new_pdf {
                    for v in row {
                        *v /= sum;
                    }
                }
            }

            pdf = new_pdf;
            history.push(pdf.clone());
        }

        let time_steps = (0..=steps).map(|s| s as f64 * self.dt).collect();
        (time_steps, history)
    }

    /// Initial condition: delta one grid step off the diagonal at
    /// (z₁, z₂) = (+dz, 0), the closest admissible point to the coincident
    /// short-time DMPK starting configuration. Placing it exactly on the
    /// diagonal would put the initial mass where the drift diverges.
    fn initial_delta(&self) -> Vec<Vec<f64>> {
        let mut pdf = vec![vec![0.0; self.grid_size]; self.grid_size];
        let center = ((0.0 + self.half_width) / self.dz).round() as usize;
        let center = center.clamp(1, self.grid_size - 2);
        pdf[center + 1][center] = 1.0 / (self.dz * self.dz);
        pdf
    }

    /// Grid spacing in both coordinates, for normalizing integrated PDFs.
    pub fn grid_step(&self) -> f64 {
        self.dz
    }

    /// Extracts marginal PDF for z₁ (integrating over z₂)
    pub fn marginal_z1(&self, pdf: &[Vec<f64>]) -> Vec<f64> {
        pdf.iter()
            .map(|row| row.iter().sum::<f64>() * self.dz)
            .collect()
    }

    /// Extracts marginal PDF for z₂ (integrating over z₁)
    pub fn marginal_z2(&self, pdf: &[Vec<f64>]) -> Vec<f64> {
        (0..self.grid_size)
            .map(|j| pdf.iter().map(|row| row[j]).sum::<f64>() * self.dz)
            .collect()
    }

    /// Histogram of the gap Δ = z₁ - z₂, restricted to the ordered chamber
    /// where Δ ≥ 0. Bin `b` covers Δ ∈ [b·dz, (b+1)·dz), so the first gap
    /// bin is centred on the diagonal.
    pub fn gap_distribution(&self, pdf: &[Vec<f64>]) -> Vec<f64> {
        let gap_bins = self.grid_size;
        let dgap = self.dz;
        let mut gap_pdf = vec![0.0; gap_bins];

        for (i, row) in pdf.iter().enumerate() {
            for (j, &val) in row.iter().enumerate().take(i + 1) {
                // Ordered chamber only: i ≥ j, so Δ = (i - j) dz ≥ 0.
                let bin = i - j;
                gap_pdf[bin] += val;
            }
        }

        // Normalize
        let sum: f64 = gap_pdf.iter().sum::<f64>() * dgap;
        if sum > 0.0 {
            for v in &mut gap_pdf {
                *v /= sum;
            }
        }
        gap_pdf
    }
}

/// Measurement-induced phase transition diagnostics
pub mod diagnostics {
    use super::*;

    /// Purification time τ_P from the Lyapunov spectrum
    /// For weak measurements: τ_P = 1 / (Γ/8 * (N + 2 - 4N)) ≈ 8/(ΓN) for large N
    pub fn purification_time_weak(params: &MonitoredCircuitParams) -> f64 {
        let spec = lyapunov_spectrum_weak(params);
        // Smallest (most negative) exponent dominates late-time purification
        let lambda_min = *spec
            .iter()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(&0.0);
        if lambda_min < 0.0 {
            -1.0 / lambda_min
        } else {
            f64::INFINITY
        }
    }

    /// Rényi entropy of the reduced density matrix for weakly monitored
    /// circuits, from the uniform short-time ansatz for the singular-value
    /// density (Eq. 138 of arXiv:2312.09216):
    ///
    /// S̄_α(t) = (1/(1-α)) log [ (1/α) (2/(Γt))^{1-α} sinh(α N Γ t/2) / sinh(N Γ t/2)^α ]
    ///
    /// The ansatz holds in the window 1/N ≪ Γt ≪ 1. It grows from
    /// S̄_α ≈ log N at Γt ≪ 1/N (the Page value) and is reset towards O(1) as
    /// Γt approaches 1, which is the purification of the whole system.
    ///
    /// Writing x = NΓt/2, the von Neumann limit is the regular expression
    /// S̄₁(t) = 1 + log(2/(Γt)) − x coth x + log sinh x, obtained from
    /// −d(log R)/dα at α = 1 because the prefactor 1/(1-α) degenerates there.
    pub fn renyi_entropy_weak_measurements(
        params: &MonitoredCircuitParams,
        t: f64,
        alpha: f64,
    ) -> f64 {
        let n = params.n as f64;
        let gamma_t = params.gamma * t;
        if gamma_t <= 0.0 || n <= 0.0 {
            return 0.0;
        }

        // sinh(x) saturates near x = 710; the ratio of two saturated
        // hyperbolics is finite (1) but inf/inf = NaN if both are unclamped.
        let x = (n * gamma_t / 2.0).min(700.0);

        if (alpha - 1.0).abs() < 1e-12 {
            return 1.0 + (2.0 / gamma_t).ln() - x * coth(x) + x.sinh().ln();
        }

        let numerator = (alpha * x).min(700.0).sinh();
        let denominator = x.sinh().powf(alpha);
        if numerator <= 0.0 || denominator <= 0.0 {
            return 0.0;
        }

        let ratio = (1.0 / alpha) * (2.0 / gamma_t).powf(1.0 - alpha) * numerator / denominator;
        if ratio <= 0.0 {
            return 0.0;
        }
        ratio.ln() / (1.0 - alpha)
    }

    /// Von Neumann entropy of the weakly monitored reduced density matrix:
    /// the `alpha = 1` limit of [`Self::renyi_entropy_weak_measurements`].
    pub fn steady_state_entropy_weak(params: &MonitoredCircuitParams, t: f64) -> f64 {
        renyi_entropy_weak_measurements(params, t, 1.0)
    }

    /// Entanglement entropy scaling near the phase transition
    /// For projective measurements: S ∼ L^{d-1} log L (volume law) for p < p_c
    /// S ∼ L^{d-1} (area law) for p > p_c
    /// At critical point p_c: S ∼ L^{d-1} with log corrections
    pub fn entanglement_scaling(projective: bool, p: f64, l: usize, dim: usize) -> f64 {
        if projective {
            // Projective measurement phase transition (e.g., p_c ≈ 0.16 for 1D Clifford)
            let p_c = 0.16;
            let n = 1usize << l;
            if p < p_c {
                // Volume law: S ∼ n
                (n as f64) * (1.0 - p / p_c).max(0.0)
            } else {
                // Area law: S ∼ L^{d-1}
                (l as f64).powf((dim - 1) as f64) * ((p - p_c) / (1.0 - p_c)).max(0.0)
            }
        } else {
            // Weak measurements: smooth crossover
            let n = 1usize << l;
            (n as f64) * (-p * l as f64).exp()
        }
    }

    /// Mutual information I(A:B) between two subsystems
    /// I(A:B) = S(A) + S(B) - S(A∪B)
    pub fn mutual_information(s_a: f64, s_b: f64, s_ab: f64) -> f64 {
        s_a + s_b - s_ab
    }

    /// Tripartite information I₃(A:B:C) = I(A:B) + I(A:C) - I(A:BC)
    /// Negative I₃ indicates scrambling/chaos
    pub fn tripartite_information(
        s_a: f64,
        s_b: f64,
        s_c: f64,
        s_ab: f64,
        s_ac: f64,
        s_bc: f64,
        s_abc: f64,
    ) -> f64 {
        let i_ab = mutual_information(s_a, s_b, s_ab);
        let i_ac = mutual_information(s_a, s_c, s_ac);
        let _i_bc = mutual_information(s_b, s_c, s_bc);
        let i_a_bc = mutual_information(s_a, s_b + s_c, s_abc);
        i_ab + i_ac - i_a_bc
    }

    /// Butterfly velocity from Lyapunov spectrum
    /// v_B = 2 √(λ₁ D) where D is diffusion constant
    pub fn butterfly_velocity(lambda_1: f64, diffusion_const: f64) -> f64 {
        2.0 * (lambda_1 * diffusion_const).sqrt()
    }

    /// Scrambling time t_* = (1/λ₁) log N
    pub fn scrambling_time(lambda_1: f64, n: usize) -> f64 {
        if lambda_1 > 0.0 {
            (n as f64).ln() / lambda_1
        } else {
            f64::INFINITY
        }
    }

    /// Page curve diagnostic: entropy of subsystem of size k in N-qubit system
    /// For Haar-random: S(k) = min(k, N-k) log 2 - O(1)
    /// For monitored circuits: interpolates between Page curve and area law
    pub fn page_entropy(k: usize, n: usize, p: f64, projective: bool) -> f64 {
        let s_max = (k.min(n - k) as f64) * 2.0_f64.ln();
        if projective {
            let p_c = 0.16;
            if p < p_c {
                s_max * (1.0 - p / p_c).max(0.0)
            } else {
                0.0 // Area law: entropy doesn't scale with subsystem size
            }
        } else {
            s_max * (-p * n as f64).exp()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_drift_vector() {
        let z = vec![1.0, 0.5, 0.0];
        let d = drift_vector(&z);
        assert_eq!(d.len(), 3);
        // d[0] = 2(coth(0.5) + coth(1.0))
        assert!((d[0] - 2.0 * (coth(0.5) + coth(1.0))).abs() < 1e-10);
    }

    #[test]
    fn test_prepotential() {
        let z = vec![1.0, 0.0];
        let phi = prepotential(&z);
        assert!((phi + 2.0 * (1.0_f64.sinh().ln())).abs() < 1e-10);
    }

    #[test]
    fn test_lyapunov_weak() {
        let params = MonitoredCircuitParams::new(4, 0.1, 0.1);
        let spec = lyapunov_spectrum_weak(&params);
        assert_eq!(spec.len(), 16);
        // Should be linear in n
        let diff = spec[0] - spec[1];
        let diff2 = spec[1] - spec[2];
        assert!((diff - diff2).abs() < 1e-10);
    }

    #[test]
    fn test_lyapunov_projective() {
        let params = MonitoredCircuitParams::new(3, 0.2, 0.0); // ε=0 for projective
        let spec = lyapunov_spectrum_projective(&params);
        assert_eq!(spec.len(), 8);
    }

    #[test]
    fn test_asymptotic_drift() {
        let c = asymptotic_drift_velocities(4);
        assert_eq!(c.len(), 4);
        // c = 2(N+1-2n) for N=4: n=1: 6, n=2: 2, n=3: -2, n=4: -6
        assert!((c[0] - 6.0).abs() < 1e-10);
        assert!((c[1] - 2.0).abs() < 1e-10);
        assert!((c[2] - -2.0).abs() < 1e-10);
        assert!((c[3] - -6.0).abs() < 1e-10);
    }

    #[test]
    fn test_renyi_entropy() {
        let z = vec![1.0, 0.5, 0.0];
        let s2 = renyi_entropy(&z, 2.0);
        // S₂ = -log(∑ e⁴ᶻ / (∑ e²ᶻ)²)
        let num = (4.0_f64).exp() + (2.0_f64).exp() + 1.0;
        let den = (2.0_f64).exp() + 1.0_f64.exp() + 1.0;
        let expected = -(num / (den * den)).ln();
        assert!((s2 - expected).abs() < 1e-10);
    }

    #[test]
    fn test_dmpk_wire() {
        let wire = DMPKWire::new(10, 2.0, 1.0);
        let spec = wire.lyapunov_spectrum();
        assert_eq!(spec.len(), 10);
        // β=2: γ_n = n - 1/2 + 1
        assert!((spec[0] - 1.5).abs() < 1e-10);
        assert!((spec[9] - 10.5).abs() < 1e-10);
    }

    #[test]
    fn test_dmpk_symmetry_classes() {
        let wire_orth = DMPKWire::orthogonal(5, 1.0);
        let wire_unit = DMPKWire::unitary(5, 1.0);
        let wire_symp = DMPKWire::symplectic(5, 1.0);
        let spec_orth = wire_orth.lyapunov_spectrum();
        let spec_unit = wire_unit.lyapunov_spectrum();
        let spec_symp = wire_symp.lyapunov_spectrum();
        assert_eq!(spec_orth.len(), 5);
        // β=1: γ_n = 0.5*(n-0.5) + 1 = 0.5n + 0.75
        assert!((spec_orth[0] - 1.25).abs() < 1e-10);
        assert!((spec_orth[4] - 3.25).abs() < 1e-10);
        // β=2: γ_n = n + 0.5
        assert!((spec_unit[0] - 1.5).abs() < 1e-10);
        // β=4: γ_n = 2*(n-0.5) + 1 = 2n
        assert!((spec_symp[0] - 2.0).abs() < 1e-10);
        assert!((spec_symp[4] - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_dmpk_conductance() {
        let wire = DMPKWire::unitary(4, 1.0);
        let g = wire.conductance(0.0);
        // At L=0, all cosh(0)=1, so G = N
        assert!((g - 4.0).abs() < 1e-10);
        let g_long = wire.conductance(10.0);
        assert!(g_long < 1.0); // Localized: exponentially small
    }

    #[test]
    fn test_dmpk_shot_noise() {
        let wire = DMPKWire::unitary(4, 1.0);
        let s = wire.shot_noise(0.0);
        // At L=0, tanh(0)=0, so S = 0
        assert!(s.abs() < 1e-10);
        let s_long = wire.shot_noise(10.0);
        assert!((0.0..=1.0).contains(&s_long));
    }

    #[test]
    fn test_dmpk_localization_length() {
        let wire = DMPKWire::unitary(10, 1.0);
        let xi = wire.localization_length();
        // γ₁ = 1.5, so ξ = 1/1.5 = 2/3
        assert!((xi - 2.0 / 3.0).abs() < 1e-10);
    }

    #[test]
    fn test_fokker_planck_2d() {
        let solver = FokkerPlanck2D::new(2.0, 20);
        let (times, history) = solver.solve(0.1, None);
        assert!(!times.is_empty());
        assert_eq!(history.len(), times.len());
        // Check PDF normalization
        for pdf in &history {
            let sum: f64 =
                pdf.iter().flatten().sum::<f64>() * solver.grid_step() * solver.grid_step();
            assert!((sum - 1.0).abs() < 1e-2);
        }
    }

    #[test]
    fn test_fokker_planck_2d_marginals() {
        let solver = FokkerPlanck2D::new(2.0, 20);
        let (_, history) = solver.solve(0.05, None);
        let final_pdf = &history.last().unwrap();
        let marg1 = solver.marginal_z1(final_pdf);
        let marg2 = solver.marginal_z2(final_pdf);
        assert_eq!(marg1.len(), 20);
        assert_eq!(marg2.len(), 20);
        // Both marginals should be normalized
        let sum1: f64 = marg1.iter().sum::<f64>() * solver.grid_step();
        let sum2: f64 = marg2.iter().sum::<f64>() * solver.grid_step();
        assert!((sum1 - 1.0).abs() < 1e-2);
        assert!((sum2 - 1.0).abs() < 1e-2);
    }

    #[test]
    fn test_fokker_planck_2d_stays_in_the_ordered_chamber() {
        let solver = FokkerPlanck2D::new(2.0, 16);
        let (_, history) = solver.solve(0.05, None);
        for (step, pdf) in history.iter().enumerate() {
            for (i, row) in pdf.iter().enumerate() {
                // The forbidden chamber i < j must stay empty at every step.
                for value in row.iter().skip(i + 1) {
                    assert_eq!(
                        *value, 0.0,
                        "probability leaked into the forbidden chamber at step {step}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_fokker_planck_2d_gap_distribution() {
        let solver = FokkerPlanck2D::new(2.0, 16);
        let (_, history) = solver.solve(0.05, None);
        let gap = solver.gap_distribution(history.last().unwrap());
        assert_eq!(gap.len(), 16);
        // The gap is a normalized density on Δ ≥ 0.
        let sum: f64 = gap.iter().sum::<f64>() * solver.grid_step();
        assert!((sum - 1.0).abs() < 1e-2, "gap density normalized to {sum}");
    }

    #[test]
    fn test_diagnostics_purification_time() {
        let params = MonitoredCircuitParams::new(4, 0.1, 0.1);
        let tau = diagnostics::purification_time_weak(&params);
        assert!(tau.is_finite() && tau > 0.0);
    }

    #[test]
    fn test_diagnostics_steady_state_entropy() {
        let params = MonitoredCircuitParams::new(3, 0.1, 0.1);
        let s = diagnostics::steady_state_entropy_weak(&params, 1.0);
        assert!(s >= 0.0);
    }

    #[test]
    fn test_diagnostics_entanglement_scaling() {
        // Projective, p < p_c: volume law
        let s_vol = diagnostics::entanglement_scaling(true, 0.1, 4, 1);
        assert!(s_vol > 0.0);
        // Projective, p > p_c: area law
        let s_area = diagnostics::entanglement_scaling(true, 0.3, 4, 1);
        assert!((0.0..=4.0).contains(&s_area));
        // Weak measurements
        let s_weak = diagnostics::entanglement_scaling(false, 0.1, 4, 1);
        assert!(s_weak >= 0.0);
    }

    #[test]
    fn test_diagnostics_mutual_info() {
        let i = diagnostics::mutual_information(1.0, 1.0, 1.5);
        assert!((i - 0.5).abs() < 1e-10);
    }

    #[test]
    fn test_diagnostics_tripartite() {
        // For independent systems, I₃ = 0
        let i3 = diagnostics::tripartite_information(1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0);
        assert!(i3.abs() < 1e-10);
    }

    #[test]
    fn test_diagnostics_butterfly_velocity() {
        let v_b = diagnostics::butterfly_velocity(1.0, 0.25);
        assert!((v_b - 1.0).abs() < 1e-10);
    }

    #[test]
    fn test_diagnostics_scrambling_time() {
        let t_star = diagnostics::scrambling_time(1.0, 1024);
        assert!((t_star - (1024.0_f64).ln()).abs() < 1e-10);
    }

    #[test]
    fn test_diagnostics_page_entropy() {
        // Haar random, k = N/2
        let s = diagnostics::page_entropy(8, 16, 0.0, false);
        assert!((s - 8.0 * 2.0_f64.ln()).abs() < 1e-10);
        // Projective, p < p_c: volume law
        let s_vol = diagnostics::page_entropy(8, 16, 0.1, true);
        assert!(s_vol > 0.0 && s_vol < 8.0 * 2.0_f64.ln());
        // Projective, p > p_c: area law -> 0
        let s_area = diagnostics::page_entropy(8, 16, 0.3, true);
        assert!(s_area.abs() < 1e-10);
    }
}
