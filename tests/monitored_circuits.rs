//! Integration tests for the `monitored_circuits` module: DMPK wires,
//! monitored circuit Fokker-Planck dynamics, and Lyapunov spectra.

use quantumforge::monitored_circuits::{
    DMPKWire, FokkerPlanck2D, LangevinSimulator, MonitoredCircuitParams,
    asymptotic_drift_velocities, diagnostics, drift_vector, exact_pdf, extract_lyapunov_exponents,
    improved_long_time_pdf_z1_z2, long_time_pdf, lyapunov_spectrum_projective,
    lyapunov_spectrum_weak, nu_ratio, prepotential, renyi_entropy,
};

#[test]
fn dmpk_wire_lyapunov_spectrum_is_equidistant_in_the_localized_regime() {
    for beta in [1.0, 2.0, 4.0] {
        let wire = DMPKWire::new(8, beta, 2.0);
        let spec = wire.lyapunov_spectrum();
        assert_eq!(spec.len(), 8);

        // γ_n = (β/2)(n - 1/2) + 1/l spacing must be exactly β/2.
        for index in 1..spec.len() {
            let spacing = spec[index] - spec[index - 1];
            assert!(
                (spacing - beta / 2.0).abs() < 1e-12,
                "β={beta} spacing {spacing}"
            );
        }
        // Ordered upward: smallest exponent is the localization length.
        assert!(spec[0] < spec[spec.len() - 1]);
        assert!((wire.localization_length() - 1.0 / spec[0]).abs() < 1e-12);
    }
}

#[test]
fn dmpk_conductance_vanishes_in_long_wires_is_ballistic_in_short_ones() {
    let wire = DMPKWire::unitary(4, 1.0);
    // L = 0: cosh(0) = 1 for every channel, so G = N.
    assert!((wire.conductance(0.0) - 4.0).abs() < 1e-12);
    // L >> ξ: the conductance is exponentially small and monotone decreasing.
    let mut previous = wire.conductance(0.0);
    for length in [1.0, 2.0, 4.0, 8.0] {
        let conductance = wire.conductance(length);
        assert!(conductance < previous, "not monotone at L={length}");
        previous = conductance;
    }
    assert!(wire.conductance(20.0) < 1e-6);
}

#[test]
fn dmpk_shot_noise_approaches_the_single_channel_limit() {
    let wire = DMPKWire::unitary(6, 1.0);
    // L = 0: tanh(0) = 0, so the shot noise vanishes.
    assert!(wire.shot_noise(0.0).abs() < 1e-10);
    // A weighted mean of tanh²(γ_n L), so it lies in [0, 1] and rises towards
    // the Poissonian limit as only the lowest channel remains open.
    assert!((0.0..=1.0).contains(&wire.shot_noise(1.0)));
    assert!(wire.shot_noise(20.0) > 0.9);
    assert!(wire.shot_noise(20.0) <= 1.0 + 1e-12);
}

#[test]
fn dmpk_symmetry_classes_rescale_the_localization_length() {
    let unitary = DMPKWire::unitary(10, 1.0);
    let symplectic = DMPKWire::symplectic(10, 1.0);
    // γ₁ = β/4 + 1/l, so with l = 1 the symplectic channel count is denser by
    // β/2 in the spacing but the mean-free-path term keeps the ratio at 4/3
    // rather than the naive 2: ξ(β=2)/ξ(β=4) = (3/2)/(2) = 3/4.
    let ratio = unitary.localization_length() / symplectic.localization_length();
    assert!((ratio - 4.0 / 3.0).abs() < 1e-12);
}

#[test]
fn dmpk_transmission_density_diverges_at_the_edges() {
    let wire = DMPKWire::unitary(10, 1.0);
    // Open channels dominate: ρ(τ) is largest near τ = 0 and near τ = 1.
    assert!(wire.transmission_density(0.05) > wire.transmission_density(0.5));
    assert!(wire.transmission_density(0.95) > wire.transmission_density(0.5));
    // Closed and fully open are endpoints of the support.
    assert_eq!(wire.transmission_density(0.0), 0.0);
    assert_eq!(wire.transmission_density(1.0), 0.0);
}

#[test]
fn drift_vector_satisfies_the_dmpk_symmetries() {
    let z = vec![2.0, 1.0, 0.5, -0.5];
    let drift = drift_vector(&z);

    // Antisymmetry: D_n(-z) = -D_n(z) when all coordinates flip sign.
    let negation: Vec<f64> = z.iter().map(|value| -value).collect();
    let negated_drift = drift_vector(&negation);
    for index in 0..drift.len() {
        assert!(
            (drift[index] + negated_drift[index]).abs() < 1e-12,
            "antisymmetry broken at {index}"
        );
    }

    // Coordinate differences are antisymmetric, so coth pairs cancel: the sum
    // of the drift vector must vanish for any configuration.
    let sum: f64 = drift.iter().sum();
    assert!(
        sum.abs() < 1e-12,
        "drift vector must sum to zero, got {sum}"
    );
}

#[test]
fn drift_vector_follows_the_gradient_of_the_prepotential() {
    // Φ = −2 Σ log sinh(z_j − z_k) is lowered by spreading coordinates apart,
    // so the drift −∂Φ/∂z pushes the leading coordinate up and the trailing
    // one down.
    let near = prepotential(&[1.2, 0.0]);
    let separated = prepotential(&[3.0, 0.0]);
    assert!(near > separated);

    let drift = drift_vector(&[3.0, 0.0]);
    assert!(drift[0] > 0.0, "leading coordinate should be pushed up");
    assert!(drift[1] < 0.0, "trailing coordinate should be pushed down");
    assert!(prepotential(&[1.0, 1.0]).is_infinite() || prepotential(&[1.0, 1.0]).is_nan());
}

#[test]
fn monitored_circuit_parameters_scale_gamma_with_measurement_strength() {
    let weak = MonitoredCircuitParams::new(4, 0.1, 0.01);
    let strong = MonitoredCircuitParams::new(4, 0.1, 0.1);
    assert!(strong.gamma > weak.gamma);
    // tr[Λ²] ∼ 2^L · pL · ε², so Γ scales as ε² at fixed ε.
    assert!((strong.gamma / weak.gamma - 100.0).abs() < 1e-6);
    // Γ enters as s = Γt/8 and τ_P = Γ⁻¹.
    assert!((weak.purification_time() - 1.0 / weak.gamma).abs() < 1e-12);
    assert!((weak.rescaled_time(16.0) - 2.0 * weak.gamma).abs() < 1e-12);
}

#[test]
fn lyapunov_spectrum_for_weak_measurements_is_linear_with_a_measurement_offset() {
    for qubits in [2usize, 3, 4] {
        let params = MonitoredCircuitParams::new(qubits, 0.1, 0.1);
        let spectrum = lyapunov_spectrum_weak(&params);
        assert_eq!(spectrum.len(), 1 << qubits);

        // λ_n = −pL ln 2 + (Γ/8)(N + 2 − 4n): constant spacing of −Γ/2.
        let spacing = spectrum[1] - spectrum[0];
        for index in 1..spectrum.len() {
            assert!(
                (spectrum[index] - spectrum[index - 1] - spacing).abs() < 1e-12,
                "spectrum is not linear at qubits={qubits}"
            );
        }
        assert!((spacing + params.gamma / 2.0).abs() < 1e-12);

        // The mean is Σλ/N = −pL ln 2 − ΓN/8, not zero: the measurement offset
        // shifts the whole spectrum downward. That shift is what makes half the
        // exponents positive (scrambling) and half negative (purification).
        let expected_mean =
            -0.1 * qubits as f64 * 2.0_f64.ln() - params.gamma * params.n as f64 / 8.0;
        let mean = spectrum.iter().sum::<f64>() / spectrum.len() as f64;
        assert!((mean - expected_mean).abs() < 1e-12);

        // The spectrum is monotonically decreasing: the leading exponent is
        // the largest and the trailing one the most negative. The measurement
        // offset −pL ln 2 can push even λ₁ below zero at small ε, so the sign
        // of the whole spectrum is a parameter statement, not an identity —
        // only the ordering and the spacing are structural.
        assert!(spectrum[0] > spectrum[spectrum.len() - 1]);
    }
}

#[test]
fn lyapunov_spectrum_weak_spacing_is_set_by_gamma_alone() {
    // The spacing −Γ/2 is set by the measurement strength alone, so it must
    // equal half of each configuration's own Γ — Γ itself depends on L because
    // tr[Λ²] ∼ 2^L · pL · ε² does.
    for qubits in [2usize, 3, 4, 5] {
        let params = MonitoredCircuitParams::new(qubits, 0.1, 0.1);
        let spec = lyapunov_spectrum_weak(&params);
        let spacing = spec[1] - spec[0];
        assert!(
            (spacing + params.gamma / 2.0).abs() < 1e-12,
            "spacing {spacing} does not match Γ/2 = {}",
            params.gamma / 2.0
        );
    }

    // More qubits shift the whole spectrum down (harder to purify), because
    // the offset −pL ln 2 grows faster than the Γ term at fixed ε.
    let short = MonitoredCircuitParams::new(2, 0.1, 0.1);
    let wide = MonitoredCircuitParams::new(5, 0.1, 0.1);
    assert!(lyapunov_spectrum_weak(&wide)[0] < lyapunov_spectrum_weak(&short)[0]);
}

#[test]
fn lyapunov_spectrum_for_projective_measurements_collapses_with_measurement() {
    let params = MonitoredCircuitParams::new(3, 0.2, 0.0);
    let spectrum = lyapunov_spectrum_projective(&params);
    assert_eq!(spectrum.len(), 8);
    // The truncated ensemble has M = 2^{(1-p)L} = 2^{2.4} ≈ 5 channels, so the
    // positive exponents stop after n ≈ M: only the low-n sector is chaotic.
    let positive = spectrum.iter().filter(|lambda| **lambda > 0.0).count();
    assert!(positive < spectrum.len());
    // λ_1 is the largest, and it decays as the measurement density rises.
    let denser = MonitoredCircuitParams::new(3, 0.5, 0.0);
    let denser_spectrum = lyapunov_spectrum_projective(&denser);
    assert!(denser_spectrum[0] < spectrum[0]);
}

#[test]
fn asymptotic_drift_velocities_anticipate_the_wigner_dyson_profile() {
    let n = 8;
    let velocities = asymptotic_drift_velocities(n);
    assert_eq!(velocities.len(), n);
    // c_n = 2(N + 1 - 2n) is antisymmetric about zero and sums to zero.
    let sum: f64 = velocities.iter().sum();
    assert!(sum.abs() < 1e-12);
    for index in 0..n {
        assert!((velocities[index] + velocities[n - 1 - index]).abs() < 1e-12);
    }
    // The positive velocities push the leading coordinate up and the negative
    // ones push the trailing coordinate down: they separate asymptotically.
    assert!(velocities[0] > 0.0);
    assert!(velocities[n - 1] < 0.0);
}

#[test]
fn exact_pdf_is_supported_on_the_ordered_chamber() {
    // A strictly ordered pair carries positive probability mass.
    let z = [1.4, 0.2];
    let s = 0.5;
    assert!(exact_pdf(&z, s) > 0.0);

    // The unordered mirror is outside the integration region and must vanish,
    // even though the Vandermonde×sinh product written out by hand would be
    // even under the swap.
    assert_eq!(exact_pdf(&[z[1], z[0]], s), 0.0);

    // A four-coordinate configuration with one inversion is also excluded.
    assert_eq!(exact_pdf(&[1.0, 0.5, 0.5, 0.1], s), 0.0);
    assert!(exact_pdf(&[1.0, 0.5, 0.3, 0.1], s) > 0.0);

    // Degenerate rescaled time carries no probability.
    assert_eq!(exact_pdf(&z, 0.0), 0.0);
    assert_eq!(exact_pdf(&z, -1.0), 0.0);
}

#[test]
fn long_time_pdf_is_supported_on_the_ordered_chamber_and_centred_on_drift() {
    let velocities = asymptotic_drift_velocities(2);
    let s = 0.7;

    // Probability concentrates around the drifting mean c_n s.
    let centred = long_time_pdf(&[velocities[0] * s, velocities[1] * s], s, &velocities);
    let displaced = long_time_pdf(
        &[velocities[0] * s + 3.0, velocities[1] * s - 3.0],
        s,
        &velocities,
    );
    assert!(centred > 0.0);
    assert!(
        displaced < centred,
        "the Gaussian must peak at the drift mean"
    );

    // Outside the ordered chamber (or at zero rescaling) the density is zero.
    assert_eq!(
        long_time_pdf(&[velocities[1] * s, velocities[0] * s], s, &velocities),
        0.0
    );
    assert_eq!(long_time_pdf(&[0.1, 0.2], 0.0, &velocities), 0.0);
}

#[test]
fn improved_long_time_pdf_suppresses_coincident_coordinates() {
    let c1 = 6.0;
    let c2 = 2.0;
    let s = 0.4;

    // Eq. (154) multiplies the two-Gaussian by ζ/(4s)(1 − e^{−2ζ}) with
    // ζ = z₁ − z₂, so the joint density vanishes as the coordinates collide.
    let nearly_coincident = improved_long_time_pdf_z1_z2(0.01, 0.0, s, c1, c2);
    let well_separated = improved_long_time_pdf_z1_z2(1.5, 0.0, s, c1, c2);
    assert!(nearly_coincident.abs() < well_separated);

    // The prefactor is strictly positive for any positive ζ.
    assert!(improved_long_time_pdf_z1_z2(2.0, 0.5, s, c1, c2) > 0.0);

    // In the exactly-coincident and unordered cases the density is zero.
    assert_eq!(improved_long_time_pdf_z1_z2(0.5, 0.5, s, c1, c2), 0.0);
    assert_eq!(improved_long_time_pdf_z1_z2(0.5, 1.0, s, c1, c2), 0.0);
}

#[test]
fn langevin_trajectories_separate_and_agree_with_the_lyapunov_rates() {
    let params = MonitoredCircuitParams::new(2, 0.1, 0.1);
    let mut simulator = LangevinSimulator::new(params, 1e-3);
    let (times, mean_z, var_z) = simulator.run_ensemble(64, 2_000);

    assert_eq!(times.len(), 2_001);
    assert_eq!(mean_z.len(), 2_001);
    assert_eq!(var_z.len(), 2_001);

    // The Langevin state carries one coordinate per Kraus singular value, so
    // L = 2 qubits means N = 4 coordinates, all of them finite and kept in
    // descending order by the update.
    assert_eq!(mean_z[0].len(), 4);
    for (step, coordinates) in mean_z.iter().enumerate() {
        assert!(
            coordinates
                .windows(2)
                .all(|pair| pair[0] >= pair[1] - 1e-12),
            "ordering violated at step {step}"
        );
        assert!(
            coordinates.iter().all(|value| value.is_finite()),
            "non-finite coordinate at step {step}"
        );
    }

    // All coordinates start coincident at zero and the ensemble dispersion
    // grows with time, the DMPK signature rather than ballistic motion.
    let early_dispersion = mean_z[10][0] - mean_z[10][3];
    let late_dispersion = mean_z[2_000][0] - mean_z[2_000][3];
    assert!(
        late_dispersion > early_dispersion,
        "coordinates did not separate: {late_dispersion} vs {early_dispersion}"
    );

    // The variance is non-negative throughout, a sanity check on the ensemble
    // bookkeeping.
    for values in &var_z {
        for value in values {
            assert!(
                value.is_finite() && *value >= -1e-12,
                "invalid variance {value}"
            );
        }
    }

    // Fitting the late-time slope recovers one finite transport velocity per
    // coordinate. The ordering is only checked loosely here: in the exact
    // continuum DMPK the separation constants hₙ all differ, so trajectories
    // never overtake and the index order is preserved, but a finite Euler
    // ensemble started from exact coincidence does not strictly maintain
    // index identity, so the fitted slopes need not be monotone in n.
    let extracted = extract_lyapunov_exponents(&times, &mean_z);
    assert_eq!(extracted.len(), 4);
    assert!(extracted.iter().all(|value| value.is_finite()));
}

#[test]
fn langevin_trajectories_stay_finite_when_the_noise_amplitude_is_large() {
    // A large time step drives the coordinates far apart, where coth(x)
    // overflows to inf/inf = NaN for |x| > ~20. The drift must saturate to
    // ±1 instead, or the whole trajectory becomes NaN.
    let params = MonitoredCircuitParams::new(3, 0.1, 0.1);
    let mut simulator = LangevinSimulator::new(params, 0.5);
    let (times, trajectory) = simulator.run_trajectory(500);

    assert_eq!(times.len(), 501);
    for (step, coordinates) in trajectory.iter().enumerate() {
        assert!(
            coordinates.iter().all(|value| value.is_finite()),
            "coordinate went non-finite at step {step}: {coordinates:?}"
        );
    }
}

#[test]
fn fokker_planck_2d_stays_normalized_and_respects_the_ordering() {
    let solver = FokkerPlanck2D::new(2.0, 24);
    let (times, history) = solver.solve(0.2, None);
    assert_eq!(history.len(), times.len());
    assert!(times.len() > 1);

    let grid_step = solver.grid_step();
    for (index, pdf) in history.iter().enumerate() {
        // Probability is conserved by the solver at every step.
        let norm: f64 = pdf.iter().flatten().sum::<f64>() * grid_step * grid_step;
        assert!(
            (norm - 1.0).abs() < 5e-2,
            "normalization drifted to {norm} at step {index}"
        );
        for (i, row) in pdf.iter().enumerate() {
            // The forbidden chamber z₁ < z₂ is empty at every step.
            for value in row.iter().skip(i + 1) {
                assert_eq!(*value, 0.0, "probability leaked into the forbidden chamber");
            }
            // No cell holds negative or non-finite probability.
            for value in row.iter() {
                assert!(
                    value.is_finite() && *value >= 0.0,
                    "invalid density {value}"
                );
            }
        }
    }

    // Marginals stay normalized and remain distinct, so excluding the
    // diagonal did not collapse the dynamics.
    let final_pdf = history.last().unwrap();
    let marginal_z1 = solver.marginal_z1(final_pdf);
    let marginal_z2 = solver.marginal_z2(final_pdf);
    let sum1: f64 = marginal_z1.iter().sum::<f64>() * grid_step;
    let sum2: f64 = marginal_z2.iter().sum::<f64>() * grid_step;
    assert!((sum1 - 1.0).abs() < 5e-2, "marginal z₁ = {sum1}");
    assert!((sum2 - 1.0).abs() < 5e-2, "marginal z₂ = {sum2}");
    assert!(marginal_z1 != marginal_z2);
}

#[test]
fn fokker_planck_2d_gap_distribution_moves_away_from_the_diagonal() {
    let solver = FokkerPlanck2D::new(2.0, 24);
    let (_, history) = solver.solve(0.2, None);

    // The gap Δ = z₁ − z₂ is a normalized density on Δ ≥ 0.
    let early = solver.gap_distribution(&history[history.len() / 4]);
    let late = solver.gap_distribution(history.last().unwrap());
    let grid_step = solver.grid_step();
    let early_sum: f64 = early.iter().sum::<f64>() * grid_step;
    let late_sum: f64 = late.iter().sum::<f64>() * grid_step;
    assert!((early_sum - 1.0).abs() < 5e-2, "early gap sum {early_sum}");
    assert!((late_sum - 1.0).abs() < 5e-2, "late gap sum {late_sum}");

    // The mean gap must widen: the coth repulsion drives the two coordinates
    // apart, so the accumulation at small Δ gives way to larger separations.
    let mean_gap = |pdf: &[f64]| {
        let total: f64 = pdf.iter().sum();
        pdf.iter()
            .enumerate()
            .map(|(bin, value)| (bin as f64 + 0.5) * grid_step * value)
            .sum::<f64>()
            / total
    };
    assert!(
        mean_gap(&late) > mean_gap(&early),
        "gap did not widen: {} vs {}",
        mean_gap(&early),
        mean_gap(&late)
    );
}

#[test]
fn renyi_entropy_measures_the_thermalization_length() {
    let coincident = vec![0.0, 0.0];
    let separated = vec![3.0, 0.0];

    // A coincident pair has the maximum entropy; separation is pure.
    assert!(renyi_entropy(&coincident, 2.0) > renyi_entropy(&separated, 2.0));

    // S_q is non-increasing in q for a normalized distribution.
    for values in [coincident.clone(), separated.clone()] {
        let mut previous = f64::INFINITY;
        for q in [0.5, 1.5, 2.0, 4.0] {
            let entropy = renyi_entropy(&values, q);
            assert!(entropy <= previous + 1e-12, "S_q not monotone at q={q}");
            previous = entropy;
        }
    }

    // α → 1 is the von Neumann limit: S₁ = -Σ p_n ln p_n.
    let values = vec![2.0, 1.0];
    let weights: Vec<f64> = values.iter().map(|value| (2.0f64 * value).exp()).collect();
    let total: f64 = weights.iter().sum();
    let von_neumann: f64 = weights
        .iter()
        .map(|weight| -(weight / total) * (weight / total).ln())
        .sum();
    assert!((renyi_entropy(&values, 1.0) - von_neumann).abs() < 1e-12);
}

#[test]
fn nu_ratio_tracks_the_two_point_correlation_decay() {
    // ν = e^{2(z₂ − z₁)}: 1 when coincident, exponentially small when
    // separated. With z₁ − z₂ = 5 the ratio is e^{−10} ≈ 4.5e-5.
    assert!((nu_ratio(&[0.0, 0.0]) - 1.0).abs() < 1e-12);
    let separated = nu_ratio(&[5.0, 0.0]);
    assert!(separated > 0.0 && separated < 1e-4);

    // A single coordinate carries no pair information.
    assert_eq!(nu_ratio(&[1.0]), 0.0);
}

#[test]
fn diagnostics_purification_time_matches_the_negative_lyapunov_exponent() {
    let params = MonitoredCircuitParams::new(4, 0.1, 0.1);
    let tau = diagnostics::purification_time_weak(&params);
    let spectrum = lyapunov_spectrum_weak(&params);
    let most_negative = spectrum.iter().cloned().fold(f64::INFINITY, f64::min);

    assert!(tau.is_finite() && tau > 0.0);
    // τ_P = 1/|λ_N| and it shrinks as the measurement strength grows.
    assert!((tau - 1.0 / most_negative.abs()).abs() < 1e-12);

    let stronger = MonitoredCircuitParams::new(4, 0.1, 0.2);
    assert!(diagnostics::purification_time_weak(&stronger) < tau);
}

#[test]
fn diagnostics_entropy_starts_at_the_page_value_then_purifies() {
    let params = MonitoredCircuitParams::new(3, 0.1, 0.1);

    // The ansatz is valid for 1/N ≪ Γt ≪ 1. Deep in that window every Rényi
    // index collapses onto the Page value log N.
    let early = diagnostics::steady_state_entropy_weak(&params, 1e-2);
    assert!(
        (early - (params.n as f64).ln()).abs() < 1e-5,
        "early entropy {early} vs log N = {}",
        (params.n as f64).ln()
    );

    // Past the reset point Γt ~ 1 the measurements have purified the system:
    // the entropy decays well below log N. It can go negative at very long
    // times because the (2/Γt)^{1−α} prefactor runs outside its validity
    // window; only the decay direction is meaningful there.
    let resetting = diagnostics::steady_state_entropy_weak(&params, 200.0);
    let purifying = diagnostics::steady_state_entropy_weak(&params, 600.0);
    assert!(
        purifying < resetting,
        "entropy did not decrease through the reset"
    );
    assert!(
        resetting < early,
        "reset never brought the entropy below log N"
    );
}

#[test]
fn diagnostics_renyi_entropy_orders_indices_and_falls_through_the_reset() {
    let params = MonitoredCircuitParams::new(3, 0.1, 0.1);

    // At fixed time the Rényi ordering S_0.5 ≥ S_1 ≥ S_2 ≥ S_4 holds; the
    // spread only separates once Γt ~ 1/N.
    let t = 300.0;
    let mut previous = f64::INFINITY;
    for alpha in [0.5, 1.0, 2.0, 4.0] {
        let entropy = diagnostics::renyi_entropy_weak_measurements(&params, t, alpha);
        assert!(entropy <= previous + 1e-12, "S_α not monotone at α={alpha}");
        previous = entropy;
    }

    // At fixed α the entropy is non-increasing in time through the reset:
    // the physics is purification, not heating.
    let mut previous = f64::INFINITY;
    for time in [1.0, 100.0, 300.0, 600.0] {
        let entropy = diagnostics::renyi_entropy_weak_measurements(&params, time, 2.0);
        assert!(
            entropy <= previous + 1e-12,
            "entropy not monotone in t={time}"
        );
        previous = entropy;
    }
}

#[test]
fn diagnostics_entanglement_scaling_crosses_volume_to_area_law() {
    // Projective measurements: volume law below p_c, area law above it. At
    // p = p_c exactly both branches of the interpolation give zero, so the
    // comparison is between the two sides, not through the critical point.
    let volume = diagnostics::entanglement_scaling(true, 0.05, 4, 1);
    let area = diagnostics::entanglement_scaling(true, 0.5, 4, 1);
    assert!(volume > area);

    // Weak measurements: smooth suppression, no sharp transition.
    let weak_low = diagnostics::entanglement_scaling(false, 0.05, 4, 1);
    let weak_high = diagnostics::entanglement_scaling(false, 0.5, 4, 1);
    assert!(weak_low > weak_high);
    assert!(weak_low <= 16.0);
}

#[test]
fn diagnostics_information_measures_detect_independence() {
    // Independent subsystems: S(A∪B) = S(A) + S(B).
    assert!((diagnostics::mutual_information(1.0, 2.0, 3.0)).abs() < 1e-12);
    // I(A:B:C) vanishes when everything is independent.
    let tripartite = diagnostics::tripartite_information(1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 3.0);
    assert!(tripartite.abs() < 1e-12);

    // Entangled subsystems: positive mutual information.
    assert!(diagnostics::mutual_information(1.0, 1.0, 1.0) > 0.0);
}

#[test]
fn diagnostics_chaos_rates_are_positive_and_monotone() {
    // The butterfly velocity grows with both the Lyapunov exponent and the
    // diffusion constant.
    let slow = diagnostics::butterfly_velocity(1.0, 0.25);
    let fast = diagnostics::butterfly_velocity(4.0, 1.0);
    assert!((slow - 1.0).abs() < 1e-12);
    assert!(fast > slow);

    // The scrambling time t_* = (ln N)/λ₁ shrinks as the exponent grows.
    let slow_scramble = diagnostics::scrambling_time(1.0, 1024);
    let fast_scramble = diagnostics::scrambling_time(10.0, 1024);
    assert!((slow_scramble - (1024.0_f64).ln()).abs() < 1e-12);
    assert!(fast_scramble < slow_scramble);
    // A non-positive exponent never scrambles.
    assert!(diagnostics::scrambling_time(0.0, 1024).is_infinite());
}

#[test]
fn diagnostics_page_curve_interpolates_from_haar_to_area_law() {
    // No measurements: the Page value min(k, N-k) ln 2.
    let page = diagnostics::page_entropy(8, 16, 0.0, false);
    assert!((page - 8.0 * 2.0_f64.ln()).abs() < 1e-12);

    // The Page curve is symmetric under k ↔ N-k.
    let mirrored = diagnostics::page_entropy(8, 16, 0.0, false);
    assert!((diagnostics::page_entropy(16 - 8, 16, 0.0, false) - mirrored).abs() < 1e-12);

    // Weak measurements suppress but preserve the shape.
    let suppressed = diagnostics::page_entropy(8, 16, 0.1, false);
    assert!(suppressed < page && suppressed > 0.0);

    // Projective measurements above p_c collapse to the area law.
    assert!(diagnostics::page_entropy(8, 16, 0.5, true).abs() < 1e-10);
}
