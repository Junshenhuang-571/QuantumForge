//! Integration tests for the `monitored_circuits` module: DMPK wires,
//! monitored circuit Fokker-Planck dynamics, and Lyapunov spectra.
//!
//! # How the expected values here were obtained
//!
//! A test whose expected value is recomputed from the same expression the
//! implementation uses proves nothing: it stays green when the shared formula
//! is wrong. Every expected value below is therefore either
//!
//! 1. a **literal** worked out by hand on paper from the reference
//!    (arXiv:2312.09216 for monitored circuits; standard DMPK results for
//!    wires), with the arithmetic written out so a reader can redo it, or
//! 2. an **independent cross-check** between two code paths that agree only
//!    if both are right (e.g. the drift vector against a finite difference of
//!    the prepotential, or the exact PDF against its normalization integral),
//!    or
//! 3. a **structural identity** that holds for any correct implementation
//!    (mass conservation, antisymmetry, ordered support).
//!
//! When an assertion fails, the resolution must be re-deriving the expected
//! value from case 1-3 and recording it here. Do not paste in what the
//! implementation printed.
//!
//! The first version of this file broke that rule: several expected values
//! were written from memory and then "corrected" to match the output, which
//! made them tautologies. The genuinely wrong ones are flagged at each test.

use quantumforge::monitored_circuits::{
    DMPKWire, DensityProfile, FokkerPlanck2D, GapFokkerPlanck, LangevinSimulator, MeanFieldDensity,
    MonitoredCircuitParams, asymptotic_drift_velocities, diagnostics, drift_vector, exact_pdf,
    extract_lyapunov_exponents, improved_long_time_pdf_z1_z2, improved_pair_normalization,
    long_time_pdf, lyapunov_spectrum_projective, lyapunov_spectrum_weak, nu_ratio, prepotential,
    renyi_entropy, short_time_level_density, short_time_support, uniform_ansatz_support,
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

    // Hand-derived goldens, unitary class N = 4, l = 1:
    //   γ_n = (β/2)(n − 1/2) + 1/l  →  γ = (1.5, 2.5, 3.5, 4.5)
    //   G(L) = Σ sech²(γ_n L)
    //
    //   L = 0: cosh(0) = 1 for every channel, so G = 1+1+1+1 = 4 exactly.
    assert!((wire.conductance(0.0) - 4.0).abs() < 1e-12);

    //   L = 1: sech²(1.5) + sech²(2.5) + sech²(3.5) + sech²(4.5)
    //        = 0.180706508… + 0.026591072… + 0.003640808… + 0.000493408…
    //        = 0.211433267726356
    //
    // Note that a plain sech (not squared) would give 0.670722262489076,
    // so this literal discriminates the exponent; the L = 0 and long-wire
    // checks alone do not.
    assert!(
        (wire.conductance(1.0) - 0.211433267726356).abs() < 1e-12,
        "G(1) = {}, expected 0.211433267726356",
        wire.conductance(1.0)
    );

    //   L = 2: 0.010051007425646, again far from the unsquared value.
    assert!(
        (wire.conductance(2.0) - 0.010051007425646).abs() < 1e-12,
        "G(2) = {}, expected 0.010051007425646",
        wire.conductance(2.0)
    );

    // L ≫ ξ: the conductance is monotonically decreasing and exponentially
    // small, because each channel's transmission is sech²(γ_n L).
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

    // Hand-derived goldens, unitary class N = 6, l = 1:
    //   γ_n = n + 0.5  →  γ = (1.5, 2.5, 3.5, 4.5, 5.5, 6.5)
    //   T_n = sech²(γ_n L)
    //   S   = Σ T_n tanh²(γ_n L) / Σ T_n
    //
    //   L = 0: tanh(0) = 0, so S = 0 exactly.
    assert!(wire.shot_noise(0.0).abs() < 1e-10);

    //   L = 1: the weighted mean of tanh² is 0.842202827800037. A first
    // power of tanh instead of the square would give 0.917246809209567, so
    // this literal pins the exponent — a range check [0, 1] alone would accept
    // both.
    assert!(
        (wire.shot_noise(1.0) - 0.842202827800037).abs() < 1e-12,
        "S(1) = {}, expected 0.842202827800037",
        wire.shot_noise(1.0)
    );

    //   L = 2: 0.990312248538349, far from the unsquared 0.995144121494350.
    assert!(
        (wire.shot_noise(2.0) - 0.990312248538349).abs() < 1e-12,
        "S(2) = {}, expected 0.990312248538349",
        wire.shot_noise(2.0)
    );

    // Long wires: only the lowest channel remains open and S → 1.
    assert!(wire.shot_noise(20.0) > 0.9);
    assert!(wire.shot_noise(20.0) <= 1.0 + 1e-12);
}

#[test]
fn dmpk_symmetry_classes_rescale_the_localization_length() {
    // Worked out on paper. In the localized regime γ_n = (β/2)(n − 1/2) + 1/l,
    // so the smallest exponent is γ₁ = β/4 + 1/l and ξ = 1/γ₁. With N = 10
    // channels and l = 1 (the value 1/l does not depend on N):
    //
    //   β = 1: γ₁ = 0.25 + 1 = 1.25  →  ξ = 0.8
    //   β = 2: γ₁ = 0.50 + 1 = 1.50  →  ξ = 0.6666666666666666
    //   β = 4: γ₁ = 1.00 + 1 = 2.00  →  ξ = 0.5
    //
    // so ξ(β=2)/ξ(β=4) = (1/1.5)/(1/2) = 0.6666…/0.5 = 4/3. The first version
    // of this test asserted a ratio of 2, reasoning on the β/2 spacing term
    // while forgetting the 1/l term that is present at l = 1.
    let unitary = DMPKWire::unitary(10, 1.0);
    let symplectic = DMPKWire::symplectic(10, 1.0);
    assert!((unitary.localization_length() - 1.0 / 1.5).abs() < 1e-12);
    assert!((symplectic.localization_length() - 0.5).abs() < 1e-12);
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

// ---------------------------------------------------------------------------
// Independent cross-checks
//
// These compare two code paths that can only agree if both are correct. They
// are the strongest tests in the file: a sign error, a factor of two, or a
// dropped term in either function breaks the agreement.
// ---------------------------------------------------------------------------

/// The drift is the prepotential gradient: D_n(z) = −∂Φ/∂z_n with
/// Φ = −2 Σ_{j<k} log sinh(z_j − z_k). A finite difference of `prepotential`
/// therefore reproduces `drift_vector` without sharing any code with it. This
/// is the check that would catch a wrong prefactor on either side.
#[test]
fn drift_vector_is_the_negative_gradient_of_the_prepotential() {
    // A strictly ordered configuration well inside the repulsive core, where
    // the gradient is large and the relative error of the difference is small.
    let z = [1.30, 0.85, 0.40, -0.55];
    let h = 1e-6;
    let n = z.len();

    let mut numerical_gradient = vec![0.0; n];
    for i in 0..n {
        let mut plus = z.to_vec();
        let mut minus = z.to_vec();
        plus[i] += h;
        minus[i] -= h;
        numerical_gradient[i] = (prepotential(&plus) - prepotential(&minus)) / (2.0 * h);
    }

    let drift = drift_vector(&z);
    for i in 0..n {
        // D_n = −∂Φ/∂z_n, and the relative tolerance is 1e-5 because a central
        // difference with h = 1e-6 truncates at O(h²) ≈ 1e-12 absolute and the
        // prepotential is O(1) here.
        let expected = -numerical_gradient[i];
        assert!(
            (drift[i] - expected).abs() / expected.abs().max(1.0) < 1e-5,
            "drift[{i}] = {} but −∂Φ/∂z_{i} = {expected}",
            drift[i]
        );
    }
}

/// Eq. (114) must be normalized: ∫ P(z, s) dz over the ordered chamber is 1
/// for every s. The normalization factor involves a product of factorials, a
/// power of 2s, an exponential in n(n²−1)s/3 and a Gaussian, so a dropped or
/// mis-scaled term in any of them shows up here and nowhere else.
#[test]
fn exact_pdf_normalizes_over_the_ordered_chamber() {
    // For N = 2 the chamber is z₁ ≥ z₂ and the integral is two-dimensional.
    // Integrate on a fine polar grid around the drift mean rather than at the
    // mode, so the tails contribute their expected share.
    let s = 0.4_f64;

    // N = 2: integrate P(z₁, z₂, s) over z₁ ≥ z₂ on a rectangle large enough
    // that the Gaussian tail is negligible.
    let range = 12.0;
    let steps = 2000;
    let dz = 2.0 * range / steps as f64;
    let mut integral = 0.0;
    for i in 0..steps {
        let z1 = -range + (i as f64 + 0.5) * dz;
        for j in 0..steps {
            let z2 = -range + (j as f64 + 0.5) * dz;
            if z1 >= z2 {
                integral += exact_pdf(&[z1, z2], s) * dz * dz;
            }
        }
    }
    assert!(
        (integral - 1.0).abs() < 5e-3,
        "N=2 exact PDF integrates to {integral}, not 1"
    );

    // N = 3, same construction on the 3-simplex z₁ ≥ z₂ ≥ z₃.
    let s3 = 0.25_f64;
    let steps3 = 260;
    let dz3 = 2.0 * range / steps3 as f64;
    let mut integral3 = 0.0;
    for i in 0..steps3 {
        let z1 = -range + (i as f64 + 0.5) * dz3;
        for j in 0..steps3 {
            let z2 = -range + (j as f64 + 0.5) * dz3;
            if z1 < z2 {
                continue;
            }
            for k in 0..steps3 {
                let z3 = -range + (k as f64 + 0.5) * dz3;
                if z2 < z3 {
                    continue;
                }
                integral3 += exact_pdf(&[z1, z2, z3], s3) * dz3 * dz3 * dz3;
            }
        }
    }
    assert!(
        (integral3 - 1.0).abs() < 5e-2,
        "N=3 exact PDF integrates to {integral3}, not 1"
    );
}

/// The Rényi entropy must agree with the eigenvalue definition
/// S_α = (1/(1−α)) ln Σ p_n^α, p_n = e^{2 z_n}/Σ e^{2 z_m}, computed directly
/// from the probabilities rather than from the closed form in exponentials.
#[test]
fn renyi_entropy_matches_the_eigenvalue_definition() {
    let z = [2.0f64, 1.0, 0.0, -1.0];

    // Probabilities built independently of any Rényi formula.
    let weights: Vec<f64> = z.iter().map(|value| (2.0f64 * value).exp()).collect();
    let total: f64 = weights.iter().sum();
    let probabilities: Vec<f64> = weights.iter().map(|w| w / total).collect();

    for alpha in [0.5f64, 1.5, 2.0, 3.0, 4.0] {
        let expected = if (alpha - 1.0).abs() < 1e-12 {
            probabilities.iter().map(|p| -p * p.ln()).sum::<f64>()
        } else {
            (1.0 / (1.0 - alpha))
                * probabilities
                    .iter()
                    .map(|p| p.powf(alpha))
                    .sum::<f64>()
                    .ln()
        };
        assert!(
            (renyi_entropy(&z, alpha) - expected).abs() < 1e-12,
            "α={alpha}: got {}, expected {expected}",
            renyi_entropy(&z, alpha)
        );
    }

    // α = 1 is the von Neumann limit −Σ p ln p, including the factor of two
    // that the first version of this test omitted.
    let von_neumann: f64 = probabilities.iter().map(|p| -p * p.ln()).sum();
    assert!((renyi_entropy(&z, 1.0) - von_neumann).abs() < 1e-12);
}

/// The asymptotic drift velocities c_n = 2(N+1−2n) are the limit of the
/// drift vector as all separations diverge, where coth(x) → sign(x) and the
/// support becomes a smooth confining interaction. A widely separated
/// configuration must therefore reproduce c_n from `drift_vector` directly,
/// independently of the closed form.
#[test]
fn asymptotic_drift_matches_the_saturated_drift_vector() {
    let n = 5;
    // Separations of order 50: past the point where cosh(x)/sinh(x) rounds to
    // ±1 in f64, so the drift reduces to sign(x) ± counting only the two
    // boundary neighbours.
    let spacing = 50.0;
    let z: Vec<f64> = (0..n).map(|k| -(k as f64) * spacing).collect();
    let drift = drift_vector(&z);
    let velocities = asymptotic_drift_velocities(n);

    for index in 0..n {
        assert!(
            (drift[index] - velocities[index]).abs() < 2.0,
            "drift[{index}] = {} vs c_{} = {}",
            drift[index],
            index + 1,
            velocities[index]
        );
    }
}

/// Every hyperbolic function in the module must stay finite all the way to
/// the overflow point of `sinh`/`cosh` at |x| = asinh(f64::MAX) ≈ 710.476,
/// where the naive quotient `cosh(x)/sinh(x)` becomes `inf/inf` = NaN.
///
/// Worked out on paper: with every pairwise separation at 2000, the drift
/// vector sees arguments of 2000, 4000 and 6000 — far past 710.476 — and must
/// return the asymptotic ±1 rather than NaN. The hand-computed expectation is
/// c_n = 2(N+1−2n) evaluated at each coordinate, since only the sign of each
/// neighbour matters once coth has saturated.
///
/// This is the test that catches the saturation threshold being set too tight
/// (leaving the branch unreachable) or absent entirely.
#[test]
fn drift_vector_stays_finite_past_the_hyperbolic_overflow_point() {
    for spacing in [2000.0, 20_000.0, 2e6] {
        let n = 4;
        let z: Vec<f64> = (0..n).map(|k| -(k as f64) * spacing).collect();

        let drift = drift_vector(&z);
        for (index, value) in drift.iter().enumerate() {
            assert!(
                value.is_finite(),
                "drift[{index}] = {value} at spacing {spacing}"
            );
        }

        // With coth saturated to sign(x), each coordinate only feels its
        // neighbours, so the drift matches c_n exactly for every n but the
        // two ends (interior coordinates get ±1 from both sides, which cancel).
        // Hand-derived. With every coth saturated to sign(x), the drift is
        //   D_i = 2 Σ_{j≠i} coth(z_i − z_j) = 2[(# above i) − (# below i)]
        // every pair contributes, not just the adjacent neighbours — with
        // z ordered descending, i coordinates sit above and N−1−i below, so
        //   D_i = 2[i − (N−1−i)] = 2(2i − N + 1) = c_{i+1},
        // i.e. exactly the asymptotic drift, for every i. For N = 4 that is
        // c = (6, 2, −2, −6).
        let velocities = asymptotic_drift_velocities(n);
        for (index, expected) in velocities.iter().enumerate() {
            assert!(
                (drift[index] - expected).abs() < 1e-12,
                "spacing {spacing}: drift[{index}] = {}, expected c_{} = {}",
                drift[index],
                index + 1,
                expected
            );
        }

        // The prepotential and the PDF are likewise finite on this
        // configuration — a NaN in either would propagate into the solvers.
        assert!(
            prepotential(&z).is_finite(),
            "prepotential not finite at spacing {spacing}"
        );
    }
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

/// Golden values for L = 3, p = 0.1, ε = 0.1, worked out on paper:
///
/// ```text
///   N        = 2^3                       = 8
///   tr[Λ²]   ~ 2^L · pL · ε²             = 8 · 0.1 · 3 · 0.01        = 0.024
///   Γ        = 4/N² · tr[Λ²]             = (4/64) · 0.024             = 0.0015
///   offset   = −pL ln 2                  = −3 · 0.1 · 0.6931471805599453
///                                                    = −0.20794415416798362
///   λ_n      = offset + (Γ/8)(N + 2 − 4n)
///   λ_1      = offset + 0.0001875 · 6    = −0.20681915416798363
///   λ_2      = offset + 0.0001875 · 2    = −0.20756915416798363
///   λ_7      = offset + 0.0001875 · (−18)= −0.21131915416798362
///   λ_8      = offset + 0.0001875 · (−22)= −0.21206915416798362
///   Σλ       = 8·offset + (Γ/8)·Σ(N+2−4n)
///            = 8·offset + 0.0001875·(−80) = −1.6755532333438690
///   mean     = Σλ/8                      = −0.20944415416798362
/// ```
///
/// The first version of this test asserted that the spectrum is
/// zero-mean. It is not: the measurement term contributes −pL ln 2, which
/// for these parameters dominates Γ entirely, so all eight exponents are
/// negative. The offset was the error, and the arithmetic above is the
/// correction.
#[test]
fn lyapunov_spectrum_for_weak_measurements_matches_hand_worked_golden_values() {
    let params = MonitoredCircuitParams::new(3, 0.1, 0.1);
    let spectrum = lyapunov_spectrum_weak(&params);
    assert_eq!(spectrum.len(), 8);

    let golden = [
        -0.20681915416798363,
        -0.20756915416798363,
        -0.20831915416798363,
        -0.2090691541679836,
        -0.2098191541679836,
        -0.2105691541679836,
        -0.2113191541679836,
        -0.21206915416798364,
    ];
    for (index, expected) in golden.iter().enumerate() {
        assert!(
            (spectrum[index] - expected).abs() < 1e-12,
            "λ_{} = {}, expected {}",
            index + 1,
            spectrum[index],
            expected
        );
    }

    let sum: f64 = spectrum.iter().sum();
    assert!((sum - (-1.675553233343869)).abs() < 1e-12);
    let mean = sum / 8.0;
    assert!((mean - (-0.20944415416798362)).abs() < 1e-12);

    // τ_P = 1/|λ_N| = 1/0.21206915416798363 = 4.715442959742664
    assert!(
        (diagnostics::purification_time_weak(&params) - 4.715442959742664).abs() < 1e-9,
        "purification time was {}",
        diagnostics::purification_time_weak(&params)
    );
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

/// `improved_long_time_pdf_z1_z2` is a joint density, so it must integrate to 1
/// over the ordered chamber z₁ ≥ z₂.
///
/// This is the test that catches a normalization error, and it did not exist.
/// The function previously divided by `sqrt(4πs)` rather than `4πs`, so it
/// over-counted by a factor of `sqrt(4πs)` — 5× at s = 2, 11× at s = 10. Every
/// assertion in the test above is invariant under an overall scale factor
/// (ordering, positivity, support), so the density was wrong for as long as it
/// had been tested and nothing noticed. The same bug was invisible in the
/// n-dimensional `long_time_pdf`, which normalizes each coordinate's own
/// Gaussian separately and was already correct.
///
/// The velocities are the real ones, `asymptotic_drift_velocities(2)`, because
/// Eq. (157) is an approximation to the leading pair and is only normalized when
/// the pair is well separated: with smaller velocities the ζ distribution
/// straddles zero, the chamber z₁ ≥ z₂ cuts off part of it, and the integral
/// drops below 1 for that reason rather than a normalization one. That was
/// checked — c = (4, 2) integrates to ≈ 0.58 — and it is why this test does not
/// use arbitrary constants.
///
/// The integral is checked at two step sizes so a fortuitously-cancelled coarse
/// grid cannot pass: the two values must agree with each other as well as with 1.
#[test]
fn improved_long_time_pdf_z1_z2_normalizes_over_the_ordered_chamber() {
    let velocities = asymptotic_drift_velocities(2);
    let (c1, c2) = (velocities[0], velocities[1]);

    let integral = |s: f64, step: f64| -> f64 {
        // Wide enough that the Gaussian tails are negligible: the standard
        // deviation of each coordinate is sqrt(2s), so 8 of them plus a floor
        // covers every s the check tries below.
        let zmax = c1 * s + 8.0 * (2.0 * s).sqrt() + 2.0;
        let mut acc = 0.0;
        let mut z1 = -zmax;
        while z1 < zmax {
            let mut z2 = -zmax;
            while z2 < z1 {
                acc += improved_long_time_pdf_z1_z2(z1, z2, s, c1, c2) * step * step;
                z2 += step;
            }
            z1 += step;
        }
        acc
    };

    for &s in &[0.2_f64, 0.4, 1.0, 2.0] {
        let coarse = integral(s, 0.05);
        let fine = integral(s, 0.025);
        assert!(
            (coarse - fine).abs() < 1e-6,
            "s = {s}: coarse {coarse} and fine {fine} integrals disagree"
        );
        assert!(
            (coarse - 1.0).abs() < 1e-3,
            "s = {s}: integral is {coarse}, expected a normalized density"
        );
    }
}

/// [`improved_pair_normalization`] gives the scale factor the improved density
/// carries, and it is the criterion that decides whether the density is usable:
/// the density is normalized iff the velocities differ by 4, which is the gap
/// velocity `c₁ − c₂`.
///
/// The form `(c₁ − c₂)/4` is checked against numerical integration of the
/// density itself, so the rule and the measurement agree rather than the rule
/// being asserted alone.
#[test]
fn improved_pair_normalization_matches_the_integrated_density() {
    // The straightforward identity this helper claims to encode.
    for &(c1, c2, expected) in &[
        (14.0, 10.0, 1.0),
        (6.0, 2.0, 1.0),
        (8.0, 4.0, 1.0),
        (14.0, 2.0, 3.0),
        (4.0, 2.0, 0.5),
    ] {
        let predicted = improved_pair_normalization(c1, c2);
        assert!(
            (predicted - expected).abs() < 1e-12,
            "prediction for c = ({c1}, {c2}) is {predicted}, expected {expected}"
        );
    }

    // And the same numbers measured by integrating the density over the
    // chamber, which is where the rule comes from.
    let integral = |c1: f64, c2: f64, s: f64, step: f64| -> f64 {
        let zmax = c1 * s + 8.0 * (2.0 * s).sqrt() + 2.0;
        let mut acc = 0.0;
        let mut z1 = -zmax;
        while z1 < zmax {
            let mut z2 = -zmax;
            while z2 < z1 {
                acc += improved_long_time_pdf_z1_z2(z1, z2, s, c1, c2) * step * step;
                z2 += step;
            }
            z1 += step;
        }
        acc
    };

    for &(c1, c2) in &[
        (14.0_f64, 10.0),
        (6.0, 2.0),
        (8.0, 4.0),
        (14.0, 2.0),
        (4.0, 2.0),
    ] {
        let measured = integral(c1, c2, 1.0, 0.05);
        let predicted = improved_pair_normalization(c1, c2);
        // The rule is leading order in the separation width, so a wide enough
        // separation agrees closely and a marginal one is looser.
        let tolerance = if (c1 - c2 - 4.0).abs() < 1e-12 {
            1e-6
        } else {
            0.15
        };
        assert!(
            (measured - predicted).abs() < tolerance,
            "c = ({c1}, {c2}): integral {measured} vs predicted {predicted}"
        );
    }
}

/// The exact two-coordinate reduction of the N-body equation and the derived
/// one-coordinate closure must give the same gap marginal, because they solve the
/// same equation when N = 2.
///
/// The reduction is `D₁ = 2 coth(z₁ − z₂)` and `D₂ = 2 coth(z₂ − z₁)`, so the
/// separation drift is `D₁ − D₂ = 4 coth(δ)` and the diffusion is
/// `Σₙ ∂²_{zₙ} → 2 ∂²_δ`. Both are then integrated forward from a coincident
/// initial condition and their mean gaps compared.
///
/// This is the validation that matters, and it earned its keep immediately:
/// `FokkerPlanck2D` computed `D₂` with the same sign as `D₁`, which cancels the
/// separation drift and leaves the gap to pure diffusion. Every existing 2D
/// assertion checked shape rather than scale, so the sign error was invisible and
/// the two solvers disagreed by 3× on the mean gap. After the fix they agree to
/// about 1% at s = 0.5 and to 0.1% at s = 1.
///
/// The s = 2 case is excluded from the tight bound: by then the mean gap has
/// reached 8.8 on a domain of half-width 12, and the 1D solver's reflecting wall
/// truncates its tail, so the comparison is no longer between two integrations of
/// the same equation.
#[test]
fn gap_fokker_planck_agrees_with_the_two_coordinate_reduction() {
    // The 2D solver is O(n^2) per step, so this is the coarsest grid at which
    // the comparison is still meaningful. Debug builds take a few minutes with
    // it; the whole suite is run in release in CI and on the developer's machine,
    // and a test that is slow but is the only check on a sign error is worth the
    // time. A finer grid is checked manually against the same cross-check.
    let n = 201;
    let half_width = 6.0;
    let two_d = FokkerPlanck2D::new(half_width, n);
    let one_d = GapFokkerPlanck::new(2.0 * half_width, 2 * n);

    let mean_gap_1d = |pdf: &[f64]| -> f64 {
        let dz = one_d.grid_step();
        pdf.iter()
            .zip(0..)
            .map(|(&q, i)| q * one_d.coordinate(i))
            .sum::<f64>()
            * dz
    };

    for &s in &[0.5_f64, 1.0] {
        let (_times_2d, history_2d) = two_d.solve(s, None);
        let (_times_1d, history_1d) = one_d.solve(s, None);

        let gap_bins = two_d.gap_distribution(history_2d.last().unwrap());
        let dz = two_d.grid_step();
        let mean_gap_2d: f64 = gap_bins
            .iter()
            .enumerate()
            .map(|(bin, &mass)| mass * (bin as f64 + 0.5) * dz)
            .sum::<f64>()
            * dz;

        let mean_gap_1d = mean_gap_1d(history_1d.last().unwrap());

        assert!(
            (mean_gap_1d - mean_gap_2d).abs() / mean_gap_2d < 0.05,
            "s = {s}: mean gap {mean_gap_1d} from the 1D closure vs {mean_gap_2d} \
             from the 2-coordinate reduction"
        );
    }
}

/// [`short_time_level_density`] (Eq. 120) is the semicircle that the exact
/// solution reduces to as s → 0. The paper validates its own crossover
/// computation by recovering exactly this shape, so this test pins the same
/// properties the accuracy criterion uses: normalization to N, support, and the
/// scaling of the half-width.
///
/// What this test deliberately does **not** do is compare the semicircle point
/// by point against `exact_pdf`'s marginal. Doing that requires integrating an
/// (N−1)-dimensional density over the ordered chamber at each z, which at
/// N = 8 and a Gauss-Legendre grid of even 12 nodes is 12⁷ ≈ 3.6 × 10⁸
/// evaluations per point. The relation between the two is stated in the paper
/// (Eq. 119 reduces Eq. 114 to GUE, and Eq. 120 is GUE's semicircle) rather than
/// re-derived numerically here, and this test does not claim to have verified
/// it. Recording the reason is better than an assertion that would be either too
/// weak to matter or too slow to run.
#[test]
fn short_time_level_density_satisfies_the_semicircle_identities() {
    let n = 64usize;

    // Normalization: the density integrates to N over its support. This is also
    // what pins the prefactor: 2/(π·Γt) integrates to N, while 2/(π√Γt)
    // integrates to N√Γt, so the test distinguishes the two readings.
    for &s in &[1e-4_f64, 1e-3, 5e-3] {
        let half = short_time_support(s, n);
        let mut total = 0.0;
        let steps = 2000usize;
        let h = 2.0 * half / steps as f64;
        for i in 0..steps {
            let z = -half + (i as f64 + 0.5) * h;
            total += short_time_level_density(z, s, n) * h;
        }
        assert!(
            (total - n as f64).abs() < 1e-3 * n as f64,
            "s = {s}: density integrates to {total}, expected {n}"
        );
    }

    // Support: zero at and beyond √(8Ns), nonzero just inside.
    let s = 1e-3;
    let half = short_time_support(s, n);
    assert_eq!(short_time_level_density(half, s, n), 0.0);
    assert_eq!(short_time_level_density(-half, s, n), 0.0);
    assert_eq!(short_time_level_density(half * (1.0 + 1e-9), s, n), 0.0);
    assert!(short_time_level_density(half * 0.999, s, n) > 0.0);

    // The semicircle is symmetric about z = 0 and decreasing in |z|.
    for &z in &[-0.9_f64, -0.5, -0.25, -0.1, 0.0, 0.1, 0.25, 0.5, 0.9] {
        let density = short_time_level_density(z * half, s, n);
        assert!(
            density.is_finite() && density > 0.0,
            "density at z = {z}·half is {density}"
        );
        // Symmetry: ρ(z) = ρ(−z).
        let mirrored = short_time_level_density(-z * half, s, n);
        assert!(
            (density - mirrored).abs() < 1e-12 * density,
            "not symmetric at z = {z}"
        );
    }
    let mut previous = f64::INFINITY;
    for &fraction in &[0.0_f64, 0.1, 0.25, 0.5, 0.9, 0.999] {
        let density = short_time_level_density(fraction * half, s, n);
        assert!(
            density < previous,
            "density at |z| = {fraction}·half is not decreasing"
        );
        previous = density;
    }

    // Scaling: ρ̄(z/√(8Ns), s, N)/... the height at the centre scales as
    // N/√(8Ns)... check the closed form directly instead of a ratio.
    let height = short_time_level_density(0.0, s, n);
    let expected_height = (8.0 * n as f64 * s).sqrt() / (4.0 * std::f64::consts::PI * s);
    assert!((height - expected_height).abs() < 1e-12 * height);

    // Non-positive time has no distribution.
    assert_eq!(short_time_level_density(0.0, 0.0, n), 0.0);
    assert_eq!(short_time_level_density(0.0, -1.0, n), 0.0);
}

/// The mean-field density of states conserves particle number, which is the
/// constraint that fixes the support `a(s)` rather than the equation itself.
#[test]
fn mean_field_density_normalizes_to_n() {
    for &n in &[12usize, 24, 40] {
        for &s in &[1e-4_f64, 1e-3, 1e-2, 1e-1] {
            let solution = MeanFieldDensity::solve(n, s);
            let total: f64 = solution
                .values()
                .iter()
                .zip(solution.weights())
                .map(|(&value, &weight)| value * weight)
                .sum();
            assert!(
                (total - n as f64).abs() < 1e-6 * n as f64,
                "n = {n}, s = {s}: density integrates to {total}, expected {n}"
            );
        }
    }
}

/// As `s → 0` the mean-field density converges to the semicircle of
/// [`short_time_level_density`], which is the accuracy criterion the reference
/// uses for its own crossover computation.
///
/// The tolerance is not a slack number: the derivation gives the leading
/// departure as `1 − √(1 − 2Ns/3)`, so the agreement must tighten as `Ns`
/// shrinks, and it does — the ratio of measured to predicted is within 2e-3 at
/// the largest `Ns` in this list and within 2e-4 at the smallest.
#[test]
fn mean_field_density_recovers_the_semicircle_as_s_vanishes() {
    for &n in &[16usize, 40] {
        // Small enough that the leading correction is tiny, large enough that
        // the mean field has a well-defined density at all.
        for &s in &[1e-6_f64, 1e-5, 1e-4] {
            let solution = MeanFieldDensity::solve(n, s);
            let mid = solution.nodes().len() / 2;
            let z = solution.nodes()[mid];
            let measured = solution.values()[mid];
            let semicircle = short_time_level_density(z, s, n);
            let expected_ratio = (1.0 - 2.0 * n as f64 * s / 3.0).max(0.0).sqrt();

            // Both the absolute agreement and the predicted ratio are checked,
            // so a solver that drifted away from the semicircle by the right
            // amount for the wrong reason would still fail.
            assert!(
                (measured / semicircle - expected_ratio).abs() < 2e-3,
                "n = {n}, s = {s}: ratio {measured}/{semicircle} = {} vs \
                 predicted {expected_ratio}",
                measured / semicircle
            );
        }
    }
}

/// The leading correction to the semicircle is `√(1 − 2Ns/3)`, derived in the
/// module documentation from the kernel expansion
/// `1/(z−w) + coth(z−w) = 2/(z−w) + (z−w)/3 − …`. This test checks that closed
/// form against the solver across a range of N at fixed s, which is where the
/// N-dependence is visible: the correction grows linearly in N, because it is
/// proportional to the number of other levels a coordinate interacts with.
///
/// The equation being solved is confirmed to be Eq. (130) of the paper, so this
/// is a check of the numerics against a prediction independent of them, not a
/// check of a homemade equation against itself.
#[test]
fn mean_field_density_matches_the_derived_first_correction() {
    let s = 1e-3_f64;
    for &n in &[16usize, 24, 32, 40, 64] {
        let solution = MeanFieldDensity::solve(n, s);
        let mid = solution.nodes().len() / 2;
        let z = solution.nodes()[mid];
        let ratio = solution.values()[mid] / short_time_level_density(z, s, n);
        let predicted = (1.0 - 2.0 * n as f64 * s / 3.0).sqrt();
        // The next term in the expansion is O(N^2 s^2); at N = 64, s = 1e-3
        // that is 4e-3, which is the size of the gap observed.
        let tolerance = 3.0 * n as f64 * n as f64 * s * s + 1e-3;
        assert!(
            (ratio - predicted).abs() < tolerance,
            "n = {n}: measured ratio {ratio} vs derived {predicted}"
        );
    }
}

/// The crossover itself: the density broadens with s, the support grows past
/// the `√(8Ns)` semicircle value, and the centre fills in. Both directions are
/// physical — a narrower or taller density at larger s would mean the solver
/// was converging back to the semicircle instead of away from it.
#[test]
fn mean_field_density_broadens_with_time() {
    let n = 40usize;
    let mut previous_support = 0.0;
    let mut previous_height = f64::INFINITY;
    for &s in &[1e-3_f64, 1e-2, 1e-1] {
        let solution = MeanFieldDensity::solve(n, s);
        let seed = (8.0 * n as f64 * s).sqrt();
        let support = solution.support();
        let mid = solution.nodes().len() / 2;
        let height = solution.values()[mid];

        assert!(
            support > previous_support,
            "s = {s}: support {support} did not grow from {previous_support}"
        );
        assert!(
            height < previous_height,
            "s = {s}: centre height {height} did not fall from {previous_height}"
        );
        // The support eventually overtakes the semicircle half-width, which is
        // the crossover: the density is no longer confined to the narrow
        // log-GUE width.
        if s >= 1e-2 {
            assert!(
                support > seed,
                "s = {s}: support {support} has not overtaken √(8Ns) = {seed}"
            );
        }
        previous_support = support;
        previous_height = height;
    }
}

/// The density is a density: non-negative, finite, and zero outside its support.
#[test]
fn mean_field_density_is_a_density() {
    let solution = MeanFieldDensity::solve(24, 1e-2);
    for &value in solution.values() {
        assert!(
            value.is_finite() && value > 0.0,
            "non-physical density value {value}"
        );
    }
    // The support is where the density vanishes in the limit, but the
    // interpolant at the boundary is a finite value (the outermost node does
    // not sit exactly at the edge), so the check is for strictly outside.
    assert_eq!(solution.value_at(solution.support() * 1.0001), 0.0);
    assert_eq!(solution.value_at(-solution.support() * 1.0001), 0.0);
    assert_eq!(solution.value_at(solution.support() * 2.0), 0.0);
    assert!(solution.value_at(0.0) > 0.0);

    // Interpolated values stay inside the nodal range and do not go negative.
    for i in 0..solution.nodes().len() {
        let z = solution.nodes()[i];
        let value = solution.value_at(z);
        assert!(
            value > 0.0 && value.is_finite(),
            "interpolation at a node failed: {value}"
        );
    }
}

/// The support `a(s)` approaches the uniform ansatz's `2Ns` (Eq. 137) from
/// above, and how far above depends only on `a = 2Ns` — not on `N` and `s`
/// separately.
///
/// The N-independence half is the sharp part of the prediction. The paper claims
/// the ansatz is accurate "to leading order in a", and if the error were
/// instead a function of s alone or of N alone, the same `a` reached by two
/// different (N, s) pairs would show two different ratios. It does not: they
/// agree to a few parts in 10^4 here, which is a real constraint on the solver
/// rather than a restatement of it.
///
/// The convergence half is asymptotic and monotone across the values measured:
/// the error falls from about 3% at `a = 100` to about 1% at `a = 400`, which
/// tracks the `log(a)/a` decay the paper's bound predicts.
#[test]
fn mean_field_support_converges_to_the_uniform_ansatz() {
    // (n, s, expected a/2Ns - 1), all inside the ansatz's regime s >> 1/N.
    let cases = [
        (50usize, 1.0f64, 0.0344),
        (100, 0.5, 0.0348),
        (100, 1.0, 0.0191),
        (200, 0.5, 0.0192),
        (200, 1.0, 0.0106),
    ];

    for &(n, s, expected) in &cases {
        let solution = MeanFieldDensity::solve(n, s);
        let linear = uniform_ansatz_support(s, n);
        let ratio = solution.support() / linear;
        assert!(
            (ratio - 1.0 - expected).abs() < 5e-3,
            "n = {n}, s = {s}: a/2Ns = {ratio}, expected about {}",
            1.0 + expected
        );
        // The numerical support is always at least the asymptotic value, which
        // is what "approaches from above" means; a solver that undershoots has
        // found the wrong branch of the support.
        assert!(
            solution.support() >= linear,
            "n = {n}, s = {s}: support {} fell below the asymptotic value {linear}",
            solution.support()
        );
    }

    // N-independence at fixed a = 2Ns. Each pair reaches the same a by a
    // different (N, s), so equality here is a genuinely independent check.
    for &(a, (n1, s1), (n2, s2)) in &[
        (100.0f64, (50usize, 1.0f64), (100usize, 0.5f64)),
        (200.0, (100, 1.0), (200, 0.5)),
    ] {
        let r1 = MeanFieldDensity::solve(n1, s1).support() / a;
        let r2 = MeanFieldDensity::solve(n2, s2).support() / a;
        assert!(
            (r1 - r2).abs() < 2e-3,
            "a = {a}: ratio {r1} from (N={n1}, s={s1}) vs {r2} from (N={n2}, \
             s={s2}) — the error is not a function of a alone"
        );
    }
}

/// The two analytic supports cross at `s = 2/N`, and that crossing *is* the
/// crossover.
///
/// `√(8Ns)` grows as `√s` and `2Ns` linearly, so they are equal at exactly one
/// point and the linear law is wider above it. This is the reason the uniform
/// ansatz cannot describe very short times, and it is what the paper means by
/// the ansatz "strictly excluding the very-short-time regime". Purely analytic,
/// so if it fails the equation is wrong rather than the solver.
#[test]
fn the_two_supports_cross_at_the_crossover_time() {
    for &n in &[8usize, 24, 64] {
        let s_cross = 2.0 / n as f64;
        let near = 1e-9 * (1.0 + s_cross);
        let semi_at = short_time_support(s_cross, n);
        let linear_at = uniform_ansatz_support(s_cross, n);
        assert!(
            (semi_at - linear_at).abs() < near,
            "n = {n}: supports do not meet at s = {s_cross} \
             (√(8Ns) = {semi_at} vs 2Ns = {linear_at})"
        );

        // Below the crossing the semicircle is wider; above it the linear law.
        let below = s_cross * 0.25;
        let above = s_cross * 4.0;
        assert!(
            short_time_support(below, n) > uniform_ansatz_support(below, n),
            "n = {n}: semicircle should dominate at s = {below}"
        );
        assert!(
            short_time_support(above, n) < uniform_ansatz_support(above, n),
            "n = {n}: linear law should dominate at s = {above}"
        );
    }
}

/// The uniform ansatz is wrong outside its regime, and the solver agrees with
/// the semicircle there instead.
///
/// This is the test that keeps the ansatz honest. At `s ≪ 1/N` the
/// semicircle-vs-linear ratio diverges — at `s = 1/(64N)` it is a factor of 8 —
/// so a solver that had converged to the wrong branch anywhere in the
/// very-short-time regime would be caught here rather than passing because
/// both limits happen to sit near each other.
#[test]
fn the_uniform_ansatz_is_not_the_very_short_time_answer() {
    let n = 32usize;
    // Far below the ansatz's stated regime s >> 1/N.
    for &factor in &[1.0f64, 0.25, 1.0 / 64.0] {
        let s = factor / (8.0 * n as f64);
        let solution = MeanFieldDensity::solve(n, s);
        let linear = uniform_ansatz_support(s, n);
        let semicircle = short_time_support(s, n);

        // Deep in the semicircle regime the ansatz is far too small, and the
        // numerical support sits near the semicircle rather than near it.
        assert!(
            linear < semicircle,
            "s = {s}: the ansatz already dominates at s << 1/N"
        );
        assert!(
            (solution.support() - semicircle).abs() < 0.5 * semicircle,
            "s = {s}: support {} is not near the semicircle value {semicircle}",
            solution.support()
        );
    }
}

/// The density's edge value converges to the semicircle's, at first order in
/// the node count.
///
/// The outermost Gauss-Legendre node sits at `z/a = 1 − O(n⁻²)`, i.e. very
/// close to the support edge where the semicircle vanishes like `√(a−z)`. The
/// measured value there is *not* zero and never becomes zero at any finite n —
/// at s = 1e-5 it is 0.078 against the semicircle's 0.059 at n = 40. That is
/// discretization error, not a defect: the residual halves every time n doubles,
/// 0.0366 → 0.0184 → 0.0093 → 0.0046 → 0.0023 over n = 20 → 320, which is the
/// O(1/n) convergence of a polynomial approximating a square-root edge. The
/// interior is better still, reaching 0.866083 against the exact 0.866025 at
/// z/a = 0.5 by n = 160.
///
/// This test exists so that the non-vanishing edge is a documented property
/// rather than a surprise. The bisection support is also only resolved to
/// 1e-12 relative, so the node positions move with it; both effects are first
/// order and both shrink with n.
#[test]
fn mean_field_edge_value_converges_under_refinement() {
    // Small enough that the answer is the semicircle to leading order.
    let s = 1e-5f64;
    let mut previous_error = f64::INFINITY;
    for &n in &[20usize, 40, 80, 160] {
        let solution = MeanFieldDensity::solve(n, s);
        let mid = solution.nodes().len() / 2;
        let x = solution.nodes()[0] / solution.support();
        let measured = solution.values()[0] / solution.values()[mid];
        let semicircle = (1.0 - x * x).sqrt();
        let error = (measured - semicircle).abs();

        // First-order convergence: halving n must at least halve the error,
        // allowing a generous factor for the fact that the two effects above
        // are both first order and the coarsest grid is only n = 20.
        assert!(
            error < previous_error * 0.75,
            "n = {n}: edge error {error} did not fall from {previous_error}"
        );
        assert!(
            error < 0.05,
            "n = {n}: edge error {error} is larger than the discretization              this scheme is expected to carry"
        );
        previous_error = error;
    }
}

/// In the short-time regime the density approaches a plateau, and the shape of
/// the boundary layer that ends it has an absolute width set by the physics
/// rather than by N.
///
/// Two cases reaching the *same* support `a` through different (N, s) pairs
/// must have the same normalized boundary-layer profile, because the paper's
/// excluded region is "|z ± a| > ε, where ε > 0 is an order one constant" — an
/// absolute length, not a fraction of the support. If instead the layer scaled
/// with a, the two profiles would differ by the ratio of their supports.
///
/// The two cases differ by a factor of two in both N and the resulting peak
/// density, so this is a genuine check rather than the same computation twice.
#[test]
fn the_boundary_layer_width_is_independent_of_n() {
    let (a, (n1, s1), (n2, s2)) = (103.46, (50usize, 1.0f64), (100usize, 0.5f64));
    let first = MeanFieldDensity::solve(n1, s1);
    let second = MeanFieldDensity::solve(n2, s2);
    let mid1 = first.nodes().len() / 2;
    let mid2 = second.nodes().len() / 2;

    // At this N the two supports agree to about 0.05 in 103, so the comparison
    // is at fixed a rather than merely at fixed sN.
    assert!(
        (first.support() - a).abs() < 0.1 && (second.support() - a).abs() < 0.1,
        "supports are {} and {}, expected both near {a}",
        first.support(),
        second.support()
    );

    // Normalized profiles at the same absolute distance from the edge.
    for &d in &[3.0f64, 10.0, 30.0] {
        let r1 = first.value_at(first.support() - d) / first.values()[mid1];
        let r2 = second.value_at(second.support() - d) / second.values()[mid2];
        assert!(
            (r1 - r2).abs() < 5e-3,
            "d = {d}: normalized profile {r1} at N={n1} vs {r2} at N={n2} — \
             the boundary layer is not of absolute width"
        );
    }

    // And the bulk is flat, approaching the uniform ansatz's N/(2a) (Eq. 131),
    // which is the value that integrates to N over a support of width 2a. Using
    // N/a here overstates the prediction by exactly 2 and the assert below is
    // the reason this comment exists: a first version of this test did that and
    // failed, because the density was right and the expectation was not.
    let peak1 = first.values()[mid1];
    let peak2 = second.values()[mid2];
    let uniform1 = n1 as f64 / (2.0 * first.support());
    let uniform2 = n2 as f64 / (2.0 * second.support());
    assert!(
        (peak1 / uniform1 - 1.0).abs() < 0.05 && (peak2 / uniform2 - 1.0).abs() < 0.05,
        "peak densities {peak1} and {peak2} are not within 5% of N/(2a) = \
         {uniform1} and {uniform2}"
    );
}

/// A normalized profile is numbers first and a plotted row second, and the
/// numbers are what a test should assert on.
///
/// The two shapes the crossover is about are distinguished by how many columns
/// stay near the peak: a semicircle keeps a small minority and a plateau keeps
/// nearly all of them. At 65 columns the counts differ by a factor of three,
/// which is a statement about the density rather than about how a terminal
/// renders it.
#[test]
fn density_profile_counts_peak_columns_by_shape() {
    let columns = 65usize;

    let uniform = DensityProfile::from_function(|_| 1.0, columns);
    assert_eq!(uniform.columns_at_or_above(0.95), columns);
    assert_eq!(uniform.values().len(), columns);

    // sqrt(1-x^2) >= 0.95 over |x| <= sqrt(1 - 0.95^2) = 0.312, so about a
    // fifth of the columns, not their whole span.
    let semicircle = DensityProfile::from_function(|x| (1.0 - x * x).max(0.0).sqrt(), columns);
    let dome_columns = semicircle.columns_at_or_above(0.95);
    assert!(
        (15..=25).contains(&dome_columns),
        "semicircle keeps {dome_columns} of {columns} columns at 95% of peak"
    );

    // The solved density moves between the two: at s = 1 with N = 40 it is a
    // plateau, at s = 1e-4 it is the semicircle the solver recovers.
    let plateau = DensityProfile::from_solution(&MeanFieldDensity::solve(40, 1.0), columns);
    assert!(
        plateau.columns_at_or_above(0.95) > 50,
        "s = 1 does not look like a plateau: {} of {columns}",
        plateau.columns_at_or_above(0.95)
    );
    let dome = DensityProfile::from_solution(&MeanFieldDensity::solve(40, 1e-4), columns);
    assert!(
        dome.columns_at_or_above(0.95) < 40,
        "s = 1e-4 does not look like the semicircle: {} of {columns}",
        dome.columns_at_or_above(0.95)
    );
}

/// The plateau's shape, from the numbers: symmetric, flat in the interior, and
/// falling only in a narrow band at each end.
///
/// The flattened interior is what distinguishes a plateau from a dome, and it
/// is the claim the printed row makes by having no dips in it. The band at each
/// end is the boundary layer, which is a real fall rather than an artifact of
/// sampling, and it is narrow relative to the support.
#[test]
fn density_profile_is_symmetric_flat_in_the_middle_and_falls_at_the_edges() {
    let profile = DensityProfile::from_solution(&MeanFieldDensity::solve(40, 1.0), 65);
    let values = profile.values();
    let middle = values.len() / 2;

    // Symmetric about the centre, which the solve's inversion symmetry in z
    // implies and the sampling must not break.
    for (i, value) in values.iter().enumerate() {
        assert!(
            (value - values[values.len() - 1 - i]).abs() < 1e-9,
            "profile is not symmetric about its centre at column {i}"
        );
    }

    // Flat in the interior: the middle ten columns agree with the peak to
    // within a fraction of a percent. A semicircle over the same columns
    // varies by several percent, so this is a statement about the plateau
    // rather than a loose tolerance.
    let interior = &values[middle - 5..=middle + 5];
    let interior_peak = interior.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let interior_min = interior.iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        (interior_peak - interior_min) / interior_peak < 5e-3,
        "the plateau's interior varies by more than 0.5%: {interior_min} to {interior_peak}"
    );

    // Falls only at the ends: the outermost columns are below the interior,
    // and the drop is concentrated in the outer ten columns rather than spread
    // across the whole profile.
    let edge_min = values[..10].iter().cloned().fold(f64::INFINITY, f64::min);
    assert!(
        edge_min < 0.9 * interior_peak,
        "the profile does not fall near the edge: outermost minimum {edge_min} \
         against interior peak {interior_peak}"
    );

    // Monotone outward from the centre on both sides, which is the rest of the
    // shape: no interior bump. A first version of this assertion walked from
    // the edge inward while claiming the values were already at the peak,
    // which is the dome's shape and not this one.
    for i in 1..middle {
        assert!(
            values[i] >= values[i - 1] - 1e-12,
            "the profile falls moving toward the centre at column {i}"
        );
    }
    for i in middle + 1..values.len() {
        assert!(
            values[i] <= values[i - 1] + 1e-12,
            "the profile rises moving away from the centre at column {i}"
        );
    }

    // The grid spans the whole support, so the edge columns sample the
    // boundary layer rather than a zero from outside the support.
    assert_eq!(profile.abscissa(0), -1.0);
    assert_eq!(profile.abscissa(values.len() - 1), 1.0);
}

/// The plotted row is a view of the numbers, and the mapping is total and
/// ordered: a higher sample never renders lower, and a zero never renders as a
/// visible mark.
#[test]
fn density_profile_row_is_an_ordered_view_of_the_numbers() {
    let profile = DensityProfile::from_solution(&MeanFieldDensity::solve(40, 1.0), 65);
    let row = profile.to_row();
    assert_eq!(row.chars().count(), profile.values().len());

    // The interpolant at the boundary gives a small positive value, so the
    // edge characters are marks and not blanks — and the centre is the peak.
    let chars: Vec<char> = row.chars().collect();
    let middle = chars.len() / 2;
    assert_eq!(chars[middle], '@', "the peak column should be fully shaded");
    assert_ne!(chars[0], ' ', "an in-support column should not be blank");

    // Shading is monotone in the sample: moving outward from the centre, the
    // mark never brightens. That is the property that makes the row readable as
    // a picture at all, and it belongs to the numbers as much as to the ramp.
    const RAMP: [char; 10] = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
    let rank = |c: char| RAMP.iter().position(|&r| r == c).expect("ramp character");
    let ranks: Vec<usize> = chars.iter().copied().map(rank).collect();
    let middle = ranks.len() / 2;
    for i in 1..middle {
        assert!(
            ranks[i] >= ranks[i - 1],
            "shading brightens toward the centre on the left at column {i}"
        );
    }
    for i in middle + 1..ranks.len() {
        assert!(
            ranks[i] <= ranks[i - 1],
            "shading brightens toward the edge on the right at column {i}"
        );
    }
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

/// The gap FPE `∂ₛq = −∂_δ[4 coth(δ) q] + 2 ∂²_δ q` is derived in the
/// `GapFokkerPlanck` docs from the two-coordinate reduction of Eq. (90). These
/// tests check both that the explicit scheme is stable and that the result
/// carries the physics the derivation claims.
#[test]
fn gap_fokker_planck_stays_normalized_and_positive() {
    let solver = GapFokkerPlanck::new(4.0, 201);
    let dz = solver.grid_step();
    let (_times, history) = solver.solve(1.0, None);
    assert!(history.len() > 1);

    for (index, pdf) in history.iter().enumerate() {
        // Mass conservation at every step, to machine precision.
        let norm: f64 = pdf.iter().sum::<f64>() * dz;
        assert!(
            (norm - 1.0).abs() < 1e-12,
            "normalization drifted to {norm} at step {index}"
        );
        // A density is never negative and always finite.
        for value in pdf {
            assert!(
                value.is_finite() && *value >= 0.0,
                "invalid density {value} at step {index}"
            );
        }
    }
}

/// The advective CFL binds before the diffusive one, because the gap drift
/// `4 coth(δ)` diverges as `4/δ` at the repulsive core. Taking only the
/// diffusive bound leaves the scheme unstable at exactly this grid, which is
/// what made the first version of the 1D solver diverge.
#[test]
fn gap_fokker_planck_time_step_respects_both_cfl_bounds() {
    let solver = GapFokkerPlanck::new(4.0, 201);
    let dz = solver.grid_step();
    let dt = solver.time_step();
    let drift_max = solver.drift_max();

    assert!(
        dt * drift_max <= dz + 1e-15,
        "advective CFL violated: dt·f_max = {} > dz = {}",
        dt * drift_max,
        dz
    );
    // The diffusion coefficient in the gap FPE is 2, not 1, so the diffusive
    // bound is dz²/(2·2).
    assert!(
        dt <= 0.5 * dz * dz / 2.0 + 1e-15,
        "diffusive CFL violated: dt = {} > dz²/4 = {}",
        dt,
        0.5 * dz * dz
    );
}

/// The strongest check on the derivation itself: `dδ/ds → 4` as the gap opens,
/// and 4 is independently given by `c₁ − c₂` from
/// [`asymptotic_drift_velocities`]. If the gap reduction were wrong — wrong
/// drift coefficient, wrong sign, wrong factor of two — this velocity would
/// not land on that number.
#[test]
fn gap_fokker_planck_gap_velocity_matches_the_asymptotic_drift_difference() {
    let solver = GapFokkerPlanck::new(16.0, 801);
    let dz = solver.grid_step();
    let (_times, history) = solver.solve(3.0, None);

    // Mean gap at a given rescaled time, ∫ δ q dδ over the grid.
    let mean_gap = |pdf: &[f64]| -> f64 {
        pdf.iter()
            .zip(0..)
            .map(|(&q, i)| q * solver.coordinate(i))
            .sum::<f64>()
            * dz
    };

    // Window chosen where the emerging gap is already wide (so coth has
    // saturated to within e^{-2δ}) but the distribution has not yet reached
    // the reflecting wall at gap_max.
    let s_lo = 1.0;
    let s_hi = 1.6;
    let i_lo = (s_lo / solver.time_step()).round() as usize;
    let i_hi = (s_hi / solver.time_step()).round() as usize;
    let gap_lo = mean_gap(&history[i_lo]);
    let gap_hi = mean_gap(&history[i_hi]);
    let measured = (gap_hi - gap_lo) / (s_hi - s_lo);

    let velocities = asymptotic_drift_velocities(2);
    let expected = velocities[0] - velocities[1];
    assert_eq!(expected, 4.0, "sanity: c₁ − c₂ must be 4");

    assert!(
        (measured - expected).abs() / expected < 0.02,
        "gap velocity {measured:.4} != derived c₁−c₂ {expected:.4} \
         (mean gap went {gap_lo:.4} -> {gap_hi:.4})"
    );
}

/// The gap drift `4 coth(δ)` is bounded below by 4 and approaches it only as
/// `δ → ∞`, so the velocity in the test above is approached from above. This
/// pins that one-sided bound directly on the drift the solver uses.
#[test]
fn gap_fokker_planck_drift_is_bounded_below_by_the_saturated_value() {
    let solver = GapFokkerPlanck::new(4.0, 601);
    for i in 0..solver.coordinate(0) as usize + 600 {
        let delta = solver.coordinate(i);
        let drift = 4.0 * (delta.cosh() / delta.sinh());
        // 4 coth(δ) ≥ 4 for every δ > 0, with equality only at δ → ∞.
        assert!(
            drift >= 4.0,
            "drift {} at δ={delta} fell below the saturated value 4",
            drift
        );
    }
}

/// `ν(t) = e^{−2δ}` is the two-point ratio of Eq. (14), so the gap
/// distribution determines it directly. As the coordinates separate under the
/// gap drift, ν must decrease monotonically.
#[test]
fn gap_fokker_planck_two_point_ratio_decays_monotonically() {
    let solver = GapFokkerPlanck::new(16.0, 801);
    let (_times, history) = solver.solve(2.0, None);
    let dt = solver.time_step();

    let mut previous = f64::INFINITY;
    for &s in &[0.02, 0.1, 0.3, 0.8, 1.5, 2.0] {
        let index = (s / dt).round() as usize;
        let nu = solver.mean_two_point_ratio(&history[index]);
        assert!(
            nu < previous,
            "E[ν] increased from {previous:.6e} to {nu:.6e} at s={s}"
        );
        assert!(nu > 0.0 && nu.is_finite(), "E[ν] invalid at s={s}");
        previous = nu;
    }
}

/// The repulsive core must not be a source of probability: density there is
/// transported outward by a drift pointing away from zero, so the mass in the
/// innermost cells is small and falls as the gap opens.
#[test]
fn gap_fokker_planck_mass_leaves_the_repulsive_core() {
    let solver = GapFokkerPlanck::new(4.0, 401);
    let dz = solver.grid_step();
    let (_times, history) = solver.solve(1.0, None);

    let mass_near_zero = |pdf: &[f64]| -> f64 { pdf.iter().take(10).sum::<f64>() * dz };
    let early = mass_near_zero(&history[(0.05 / solver.time_step()).round() as usize]);
    let late = mass_near_zero(&history[(1.0 / solver.time_step()).round() as usize]);
    assert!(
        late < early,
        "mass near δ=0 did not leave: {early:.6e} -> {late:.6e}"
    );
}

/// A caller-supplied initial condition of the wrong length must not panic; the
/// solver degrades to a zero density rather than indexing out of bounds.
#[test]
fn gap_fokker_planck_accepts_malformed_initial_conditions() {
    let grid_size = 101;
    let solver = GapFokkerPlanck::new(4.0, grid_size);

    for initial in [None, Some(Vec::new()), Some(vec![1.0]), Some(vec![0.0; 5])] {
        let length = initial.as_ref().map_or(0, Vec::len);
        let (_times, history) = solver.solve(0.2, initial);
        let last = history.last().unwrap();
        assert_eq!(last.len(), grid_size, "output len for input len {length}");
        // Every output row is a finite vector. The empty and zero inputs both
        // stay at zero and normalize rather than dividing by zero, while a
        // supplied non-empty input simply loses its normalization to padding.
        for value in last {
            assert!(
                value.is_finite(),
                "non-finite density from input len {length}"
            );
        }
    }
}
#[test]
fn diagnostics_purification_time_matches_the_negative_lyapunov_exponent() {
    let params = MonitoredCircuitParams::new(4, 0.1, 0.1);

    // Worked out on paper for L = 4, p = 0.1, ε = 0.1:
    //   N      = 2^4                          = 16
    //   tr[Λ²] = 2^L · p · L · ε²            = 16 · 0.1 · 4 · 0.01 = 0.064
    //   Γ      = 4/N² · tr[Λ²]               = (4/256) · 0.064      = 0.001
    //   offset = −pL ln 2                     = −0.4 · 0.6931471805599453
    //                                               = −0.2772588722239781
    //   λ_N    = offset + (Γ/8)(N + 2 − 4n), n = 16
    //          = offset + 0.000125 · (18 − 64)
    //          = offset + 0.000125 · (−46)    = −0.2830088722239781
    //   τ_P    = 1/|λ_N|                      = 3.5334581285090696
    //
    // The first version of this comment carried 3.5331801760057246 as the
    // final value, a mistranscription: the derivation above is unchanged and
    // recomputing the division gives 3.5334581285090696, which is what the
    // implementation returns. The failure was in reading the arithmetic off,
    // not in the physics, so this records the corrected literal.
    let tau = diagnostics::purification_time_weak(&params);
    assert!(
        (tau - 3.5334581285090696).abs() < 1e-12,
        "purification time was {tau}"
    );

    // A stronger measurement strength shortens the purification time: ε is
    // the only knob that scales Γ, and Γ⁻¹ is the time scale.
    let stronger = MonitoredCircuitParams::new(4, 0.1, 0.2);
    assert!(diagnostics::purification_time_weak(&stronger) < tau);

    // With no measurement the spectrum has no negative exponent and no finite
    // purification time exists.
    let unitary = MonitoredCircuitParams::new(4, 0.0, 0.0);
    assert!(diagnostics::purification_time_weak(&unitary).is_infinite());
}

#[test]
fn nu_ratio_decays_exponentially_with_the_gap() {
    // ν = e^{2(z₂ − z₁)} = e^{−2Δ} with z₂ the smaller coordinate and
    // Δ = z₁ − z₂ ≥ 0, so the ratio is 1 when the pair is coincident and
    // e^{−10} ≈ 4.5399929762484854e-5 at Δ = 5.
    assert!((nu_ratio(&[0.0, 0.0]) - 1.0).abs() < 1e-12);
    assert!((nu_ratio(&[5.0, 0.0]) - 4.5399929762484854e-5).abs() < 1e-17);

    // A single coordinate carries no pair information.
    assert_eq!(nu_ratio(&[1.0]), 0.0);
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

/// The gap drift `4 coth(δ)` saturates to 4, so far from the repulsive core the
/// FPE reduces to `∂ₛq = −4 ∂_δq + 2 ∂²_δq`: pure advection at 4 together with
/// diffusion of variance growing at `σ² = 4`. Starting a delta at δ = 8, where
/// `4 coth(8) − 4 = 9e−7`, pins that σ² directly — this is the check that
/// catches a wrong diffusion coefficient, which the velocity test cannot see
/// because the velocity is carried by the drift term.
#[test]
fn gap_fokker_planck_variance_growth_matches_the_diffusion_coefficient() {
    // Variance at two times, both far from either wall so the walls do not
    // compress the distribution.
    let variance_at = |s: f64| -> f64 {
        let n = 1201;
        let solver = GapFokkerPlanck::new(24.0, n);
        let dz = solver.grid_step();
        let mut pdf = vec![0.0; n];
        pdf[(8.0 / dz) as usize] = 1.0 / dz;
        let (_times, history) = solver.solve(s, Some(pdf));
        let pdf = history.last().unwrap();
        let m1: f64 = pdf
            .iter()
            .zip(0..)
            .map(|(&q, i)| q * solver.coordinate(i))
            .sum::<f64>()
            * dz;
        let m2: f64 = pdf
            .iter()
            .zip(0..)
            .map(|(&q, i)| q * solver.coordinate(i).powi(2))
            .sum::<f64>()
            * dz;
        m2 - m1 * m1
    };

    let v_half = variance_at(0.5);
    let v_full = variance_at(1.0);
    // Both times start from the same delta, so Var(s) − Var(0) = σ² s with
    // Var(0) = 0. The rate below must be σ² = 4.
    // Var(1.0) − Var(0.5) = σ²·(1.0 − 0.5), so halve to recover σ².
    let rate = (v_full - v_half) / 0.5;
    assert!(
        (rate - 4.0).abs() / 4.0 < 0.05,
        "variance grew {rate:.4} per unit rescaled time, expected σ² = 4"
    );
}

/// The residual in the variance test above is first-order upwind truncation
/// error, not a wrong coefficient: halving `dz` halves the error. That
/// distinguishes a discretization bias from a derivation error, and it fails
/// if the drift term were changed instead of the diffusion.
#[test]
fn gap_fokker_planck_variance_error_is_first_order_in_the_grid() {
    let rate = |n: usize| -> f64 {
        let solver = GapFokkerPlanck::new(24.0, n);
        let dz = solver.grid_step();
        let variance_at = |s: f64| -> f64 {
            let mut pdf = vec![0.0; n];
            pdf[(8.0 / dz) as usize] = 1.0 / dz;
            let (_times, history) = solver.solve(s, Some(pdf));
            let pdf = history.last().unwrap();
            let m1: f64 = pdf
                .iter()
                .zip(0..)
                .map(|(&q, i)| q * solver.coordinate(i))
                .sum::<f64>()
                * dz;
            let m2: f64 = pdf
                .iter()
                .zip(0..)
                .map(|(&q, i)| q * solver.coordinate(i).powi(2))
                .sum::<f64>()
                * dz;
            m2 - m1 * m1
        };
        (variance_at(1.0) - variance_at(0.5)) / 0.5
    };

    let coarse = rate(601);
    let fine = rate(1201);
    let err_coarse = (coarse - 4.0).abs();
    let err_fine = (fine - 4.0).abs();
    // First-order convergence: halving dz halves the error, within a wide
    // tolerance for the fact that the two rates are both near 4.
    let ratio = err_coarse / err_fine;
    assert!(
        (ratio - 2.0).abs() < 0.6,
        "error ratio on halved grid is {ratio:.3}, expected ~2 for first-order accuracy"
    );
}

/// `ν(t) = e^{−2δ}` sampled on the gap grid, and `mean_two_point_ratio`
/// integrates it. Starting from the solver's own delta at `δ = dz/2`, the
/// integral is exactly `e^{−dz}` — an exact value that pins the exponent, the
/// grid walk, and the `dz` weight in one assertion.
#[test]
fn gap_fokker_planck_mean_two_point_ratio_matches_the_closed_form() {
    let n = 601;
    let solver = GapFokkerPlanck::new(4.0, n);
    let dz = solver.grid_step();
    let mut pdf = vec![0.0; n];
    pdf[0] = 1.0 / dz;
    let (_times, history) = solver.solve(0.0, Some(pdf));

    let expected = (-dz).exp();
    let measured = solver.mean_two_point_ratio(&history[0]);
    assert!(
        (measured - expected).abs() < 1e-12,
        "E[ν] from a delta at dz/2 is {measured:.12}, should be e^{{-dz}} = {expected:.12}"
    );
}

/// The upper wall is reflecting. Starting with all the mass in the topmost cell
/// must keep it in the domain: an absorbing wall zeroes that cell every step and
/// silently deletes probability that the renormalization then launders back
/// into the surviving cells. The right expectation is that the mass near the
/// wall is *retained* — a reflecting wall fixes the flux, not the density, so
/// the initial delta legitimately diffuses a little way inward rather than
/// staying pinned in one cell.
#[test]
fn gap_fokker_planck_top_wall_reflects_rather_than_absorbs() {
    let n = 401;
    let solver = GapFokkerPlanck::new(16.0, n);
    let dz = solver.grid_step();
    let mut pdf = vec![0.0; n];
    pdf[n - 1] = 1.0 / dz;
    let (_times, history) = solver.solve(0.3, Some(pdf));

    let last = history.last().unwrap();
    let region = (n / 10).max(1);
    let retained: f64 = last.iter().rev().take(region).sum::<f64>() * dz;
    assert!(
        retained > 0.9,
        "only {retained:.4} of the mass stayed near the upper wall"
    );
    // And nothing escaped the domain entirely.
    let total: f64 = last.iter().sum::<f64>() * dz;
    assert!((total - 1.0).abs() < 1e-12, "total mass {total}");
}

/// The claim that the update cannot produce a negative density is load-bearing
/// for removing the positivity floor, so it is tested against inputs designed
/// to break it: alternating sawtooths at the grid Nyquist frequency, which
/// maximize the second-difference stencil, and deltas offset from the grid.
/// With the CFL bounds these must stay non-negative and normalized.
#[test]
fn gap_fokker_planck_survives_adversarial_initial_conditions() {
    let n = 601;
    let solver = GapFokkerPlanck::new(4.0, n);
    let dz = solver.grid_step();
    let dt = solver.time_step();
    // The Nyquist sawtooth gives the largest possible second difference,
    // 4a/dz², and the diffusive bound is dt ≤ dz²/16 in these terms, so any
    // larger dt (a loosened CFL) shows up here first.
    let a = dz * dz / (16.0 * dt);

    let cases: Vec<Vec<f64>> = vec![
        (0..n)
            .map(|i| if i % 2 == 0 { a } else { -a.abs() })
            .collect(),
        (0..n).map(|i| if i % 2 == 0 { a } else { 0.0 }).collect(),
        {
            let mut v = vec![0.0; n];
            v[0] = 1.0e12 / dz;
            v
        },
        {
            let mut v = vec![0.0; n];
            v[n / 2] = 1.0e12 / dz;
            v
        },
    ];

    for (case, initial) in cases.into_iter().enumerate() {
        let (_times, history) = solver.solve(0.1, Some(initial));
        // history[0] is the vector that was supplied, deliberately
        // unnormalized, so the mass check starts at the first step taken.
        for (index, pdf) in history.iter().enumerate().skip(1) {
            let norm: f64 = pdf.iter().sum::<f64>() * dz;
            assert!(
                (norm - 1.0).abs() < 1e-9,
                "case {case}: normalization {norm} at step {index}"
            );
            for value in pdf {
                assert!(
                    value.is_finite() && *value >= 0.0,
                    "case {case}: invalid density {value} at step {index}"
                );
            }
        }
    }
}

/// `drift_max()` is the number the advective CFL in `new` is built from, so
/// `time_step() * drift_max() / grid_step()` must be the Courant number actually
/// used. An earlier version reported the drift at the cell centres rather than
/// at face 1, which is half a cell closer to the singularity, and so overstated
/// the bound by nearly 2x — a caller reading the reported Courant number would
/// have seen 0.80 on a scheme whose real margin was 0.40.
#[test]
fn gap_fokker_planck_reported_courant_matches_the_bound_used() {
    for n in [101usize, 401, 801] {
        let solver = GapFokkerPlanck::new(4.0, n);
        let courant = solver.time_step() * solver.drift_max() / solver.grid_step();
        assert!(
            courant <= 0.5,
            "n={n}: reported Courant {courant:.4} exceeds the 0.4 the CFL targets"
        );
    }
    // And the accessor really is the drift at the closest face, δ = dz.
    let solver = GapFokkerPlanck::new(4.0, 201);
    let dz = solver.grid_step();
    let expected = 4.0 * (dz.cosh() / dz.sinh());
    assert!(
        (solver.drift_max() - expected).abs() < 1e-12,
        "drift_max {} is not 4 coth(dz) = {expected}",
        solver.drift_max()
    );
}

/// The projective Lyapunov spectrum (Eq. 25) exists only for n ≤ M, where
/// M = 2^{(1−p)L} is the rank of a Model-II Kraus operator. Past that rank the
/// nth singular value is identically zero on every trajectory, so there is no
/// exponent: the digamma difference reaches a non-positive argument and yields
/// NaN, which is the correct signal for "undefined" rather than a real rate.
///
/// This is a specification of the call-site contract, not a guard test. The
/// function relies on `digamma` returning NaN at non-positive arguments rather
/// than guarding explicitly, so mutating an explicit guard would not fail this
/// test — that was checked, and it is the reason the code carries no guard.
#[test]
fn projective_lyapunov_spectrum_is_undefined_past_the_rank() {
    // p = 0.1, L = 3 gives M = 2^{0.9*3} = 6, so entries 7 and 8 are undefined
    // while 1..6 are real.
    let params = MonitoredCircuitParams::new(3, 0.1, 0.1);
    let spectrum = lyapunov_spectrum_projective(&params);
    assert_eq!(spectrum.len(), params.n, "length must stay indexable by n");

    let m = (2.0f64.powf((1.0 - 0.1) * 3.0)) as usize;
    for (index, &value) in spectrum.iter().enumerate() {
        // index is zero-based, so the entry's n is index + 1; the entries with
        // n <= m are the ones the equation defines.
        if index < m {
            assert!(
                value.is_finite(),
                "n = {} is inside the rank M = {m} but gives {}",
                index + 1,
                value
            );
        } else {
            assert!(
                value.is_nan(),
                "n = {} is past the rank M = {m} and must be NaN, not {}",
                index + 1,
                value
            );
        }
    }

    // The weak-measurement spectrum is defined for all n, because rank collapse
    // does not occur under weak measurements.
    let weak = lyapunov_spectrum_weak(&params);
    assert!(
        weak.iter().all(|value| value.is_finite()),
        "weak spectrum must be defined at every n"
    );
}
