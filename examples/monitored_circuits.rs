//! Monitored quantum circuits: Lyapunov spectra and the gap Fokker-Planck solver.
//!
//! ```bash
//! cargo run --release --example monitored_circuits
//! ```
//!
//! Runs three things that together show what the module is for.
//!
//! 1. The Lyapunov spectra for weak and projective measurements, compared with
//!    the purification time read off the most negative exponent.
//! 2. The long-time drift velocities, and the gap velocity c1 - c2 that the
//!    derived gap Fokker-Planck equation predicts.
//! 3. `GapFokkerPlanck` solved forward in rescaled time, printing E[nue] and
//!    the mean gap so the velocity prediction can be read off the output
//!    directly rather than taken on trust.
//!
//! Everything is computed for the stated parameters; nothing here is compared
//! against hardware. See `docs/wiki/DMPK-and-Monitored-Circuits.md` for the
//! model, the derivation, and what is claimed versus not.

use quantumforge::monitored_circuits::{
    GapFokkerPlanck, MeanFieldDensity, MonitoredCircuitParams, asymptotic_drift_velocities,
    diagnostics, lyapunov_spectrum_projective, lyapunov_spectrum_weak, nu_ratio,
    short_time_level_density, short_time_support, uniform_ansatz_support,
};

/// One row of the density profile: `columns` characters spanning the support,
/// each shaded by how close the density there is to the peak.
///
/// The ramp is ten levels because that is the most that stays readable in a
/// terminal column without the eye losing track of where one step ends and the
/// next begins. Every level but the first is a visible mark, so a density that
/// is nearly flat prints as an almost unbroken run rather than a blank row.
fn profile_row(solution: &MeanFieldDensity, columns: usize) -> String {
    const RAMP: [char; 10] = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
    let peak = solution
        .values()
        .iter()
        .cloned()
        .fold(f64::NEG_INFINITY, f64::max);
    (0..columns)
        .map(|c| {
            // x spans the support, including both edges, so the plot shows the
            // boundary layer rather than stopping short of it.
            let x = -1.0 + 2.0 * c as f64 / (columns as f64 - 1.0);
            let value = solution.value_at(x * solution.support()) / peak;
            let level = (value * 9.0).round().clamp(0.0, 9.0) as usize;
            RAMP[level]
        })
        .collect()
}

/// The same row shape for a closed form, so the numerical density can be placed
/// directly above and below its two analytic limits and compared by eye.
fn analytic_row(f: impl Fn(f64) -> f64, columns: usize) -> String {
    const RAMP: [char; 10] = [' ', '.', ':', '-', '=', '+', '*', '#', '%', '@'];
    (0..columns)
        .map(|c| {
            let x = -1.0 + 2.0 * c as f64 / (columns as f64 - 1.0);
            let level = (f(x) * 9.0).round().clamp(0.0, 9.0) as usize;
            RAMP[level]
        })
        .collect()
}

fn main() {
    let (qubits, p, epsilon) = (3usize, 0.1f64, 0.1f64);
    let params = MonitoredCircuitParams::new(qubits, p, epsilon);
    let n = params.n;

    println!("Monitored quantum circuits — DMPK and Fokker-Planck");
    println!(
        "L = {qubits} qubits, N = {n} Kraus singular values, p = {p}, measured strength = {epsilon}"
    );

    // ------------------------------------------------------------------
    // 1. Lyapunov spectra
    // ------------------------------------------------------------------
    let weak = lyapunov_spectrum_weak(&params);
    let projective = lyapunov_spectrum_projective(&params);
    let tau_p = diagnostics::purification_time_weak(&params);

    // Eq. 25 defines the projective exponent only for n ≤ M = 2^{(1-p)L}, the
    // rank of a Model-II Kraus operator; past that the singular value is zero
    // and the exponent does not exist. Print only the defined range and say so,
    // rather than leaving a column of NaNs for the reader to interpret.
    let m = (2.0f64.powf((1.0 - p) * qubits as f64)) as usize;
    println!(
        "\nLyapunov spectra (Eq. 152 for weak measurements, truncated unitary ensembles for projective)"
    );
    println!("{:>4} {:>12} {:>14}", "n", "weak", "projective");
    for i in 0..m.min(n) {
        println!("{:>4} {:>12.6} {:>14.6}", i + 1, weak[i], projective[i]);
    }
    if m < n {
        println!("n > {m}: undefined — the nth singular value is zero (rank M = {m} of N = {n})");
    }
    // The weak-measurement spectrum is linear in n for all n; the projective one
    // is linear only for n << M. Report the spacing so that is visible rather
    // than asserted.
    let spacing_first = if n > 1 {
        (weak[1] - weak[0]).abs()
    } else {
        0.0
    };
    let spacing_last = if n > 1 {
        (weak[n - 1] - weak[n - 2]).abs()
    } else {
        0.0
    };
    println!(
        "weak spacing: first = {spacing_first:.6}, last = {spacing_last:.6} (equal ⇒ linear in n)"
    );
    println!("purification time tau_P = {tau_p:.6}");

    // ------------------------------------------------------------------
    // 2. Drift velocities and the gap velocity
    // ------------------------------------------------------------------
    let velocities = asymptotic_drift_velocities(n);
    let gap_velocity = velocities[0] - velocities[1];
    println!("\nAsymptotic drift velocities (Eq. 147)");
    print!("  c = [");
    for (i, c) in velocities.iter().enumerate() {
        if i > 0 {
            print!(", ");
        }
        print!("{c:.3}");
    }
    println!("]");
    println!("  c1 - c2 = {gap_velocity:.6} — the gap velocity the derived equation predicts");

    // ------------------------------------------------------------------
    // 3. Gap Fokker-Planck forward in time
    // ------------------------------------------------------------------
    let grid_size = 801usize;
    let solver = GapFokkerPlanck::new(16.0, grid_size);
    let dz = solver.grid_step();
    let dt = solver.time_step();
    let (_times, history) = solver.solve(2.5, None);

    println!(
        "\nGap Fokker-Planck: gap = {:.1} on {grid_size} cells (dz = {dz:.5}, dt = {dt:.4e})",
        solver.gap_max()
    );
    println!(
        "  advective CFL: dt*f_max/dz = {:.4}",
        dt * solver.drift_max() / dz
    );

    let moments = |pdf: &[f64]| -> (f64, f64) {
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
        (m1, m2 - m1 * m1)
    };

    println!("\n  s        <gap>     var        E[nu]");
    for &s in &[0.02, 0.1, 0.25, 0.5, 1.0, 1.6, 2.0, 2.5] {
        let index = (s / dt).round() as usize;
        if index >= history.len() {
            continue;
        }
        let (m1, variance) = moments(&history[index]);
        let nu = solver.mean_two_point_ratio(&history[index]);
        println!("  {s:6.3}   {m1:8.4}   {variance:8.5}   {nu:.6e}");
    }

    // Read the velocity off the late-time linear regime and compare it with the
    // prediction from step 2, so the check is visible in the output.
    let mean_gap = |s: f64| -> Option<f64> {
        let index = (s / dt).round() as usize;
        let (m1, _) = moments(history.get(index)?);
        Some(m1)
    };
    if let (Some(early), Some(late)) = (mean_gap(1.0), mean_gap(1.6)) {
        let measured = (late - early) / 0.6;
        println!(
            "\n  measured gap velocity over s in [1.0, 1.6]: {measured:.4} \
             (predicted {gap_velocity:.4}, relative error {:.4}%)",
            (measured - gap_velocity).abs() / gap_velocity * 100.0
        );
    }

    // ------------------------------------------------------------------
    // 4. What the gap means for entropy
    // ------------------------------------------------------------------
    // nue(t) = e^{2(z2 - z1)} = e^{-2 gap}, which is what the entropy is
    // dominated by. Show it directly for one configuration so the connection is
    // not left implicit.
    println!("\nTwo-point ratio e^{{2(z2 - z1)}} from configurations");
    for gap in [0.5_f64, 1.0, 2.0, 4.0] {
        let z = [gap / 2.0, -gap / 2.0];
        println!("  z1 - z2 = {gap:4.1}  =>  nu = {:.6e}", nu_ratio(&z));
    }

    // ------------------------------------------------------------------
    // 5. The density of states: semicircle to square
    // ------------------------------------------------------------------
    // The mean-field equation of Eq. 130, solved for the support and the
    // density, compared with the two analytic limits the paper gives:
    //   * the semicircle of Eq. 120 at very short times, support sqrt(8Ns),
    //   * the uniform ansatz of Eq. 131, support 2Ns, valid for s >> 1/N.
    // The two supports cross at s = 2/N, which is the crossover itself.
    let n_density = 40usize;
    let crossover_time = 2.0 / n_density as f64;
    println!("\nDensity of states: the semicircle-to-square crossover (N = {n_density})");
    println!("  Eq. 130 solved on [-a(s), a(s)] with a(s) from number conservation");
    println!("  the two analytic supports meet at s = 2/N = {crossover_time:.4}");

    println!(
        "\n  {:>8} {:>10} {:>10} {:>10} {:>9}",
        "s", "a(s)", "2Ns", "sqrt(8Ns)", "a/2Ns-1"
    );
    for &s in &[
        crossover_time / 8.0,
        crossover_time,
        crossover_time * 8.0,
        1.0,
    ] {
        let solution = MeanFieldDensity::solve(n_density, s);
        let linear = uniform_ansatz_support(s, n_density);
        let semicircle = short_time_support(s, n_density);
        // The ansatz is only claimed for s >> 1/N; mark where it is not valid
        // rather than printing a ratio the reader might take at face value.
        let regime = if s > 8.0 / n_density as f64 {
            "ok"
        } else {
            "--"
        };
        println!(
            "  {:>8.4} {:>10.4} {:>10.4} {:>10.4} {:>9.4}  {regime}",
            s,
            solution.support(),
            linear,
            semicircle,
            solution.support() / linear - 1.0
        );
    }

    // The normalized profile is where the crossover is legible: a semicircle is
    // a dome and a uniform density is a plateau, and the difference survives
    // any rescaling of either axis, which the raw numbers do not.
    let columns = 65usize;
    println!("\n  rho(z)/rho(0) across the support, -1 to +1 in {columns} columns:");
    println!("  {:>14}", "z/a = -1");
    println!(
        "  {:>14}  {}",
        "semicircle",
        analytic_row(|x| (1.0 - x * x).max(0.0).sqrt(), columns)
    );
    for &s in &[1e-4f64, 1e-2, 1e-1, 1.0] {
        let solution = MeanFieldDensity::solve(n_density, s);
        println!(
            "  {:>14}  {}",
            format!("s = {s:.0e}"),
            profile_row(&solution, columns)
        );
    }
    println!("  {:>14}  {}", "uniform", analytic_row(|_| 1.0, columns));

    // Say what the last two rows are showing, because the edge is the part the
    // eye reads as a defect: the plateau ends in a boundary layer of absolute
    // width of order one, which is the region the paper excludes from its
    // ansatz, not a failure of the solve.
    println!("\n  the flat-topped rows end in a boundary layer of absolute width ~1:");
    println!("  the paper's ansatz is a bulk statement, excluding |z +- a| < eps.");
    let s = 1.0f64;
    let solution = MeanFieldDensity::solve(n_density, s);
    let peak = solution.values()[solution.nodes().len() / 2];
    // The probes are absolute distances, so they only mean anything when they
    // fit inside the support. N = 40 at s = 1 puts the support at 83 and every
    // probe fits with room to spare; the filter keeps the printout honest if
    // either is changed, because a probe wider than the support evaluates on
    // the far side of the origin and reports a density for the wrong edge.
    let probes: Vec<f64> = [0.5f64, 1.0, 2.0, 5.0]
        .into_iter()
        .filter(|&d| d < solution.support())
        .collect();
    if probes.is_empty() {
        println!(
            "    (support is {}, narrower than the 0.5 probe)",
            solution.support()
        );
    }
    for &d in &probes {
        println!(
            "    {d:>5} from the edge: rho/rho0 = {:.3}",
            solution.value_at(solution.support() - d) / peak
        );
    }
    println!(
        "    peak = {peak:.6} against the uniform value N/(2a) = {:.6}",
        n_density as f64 / (2.0 * solution.support())
    );

    // ------------------------------------------------------------------
    // 6. Accuracy of the solve, measured rather than asserted
    // ------------------------------------------------------------------
    // The scheme resolves a square-root edge with a polynomial, so the outermost
    // node is where the error lives. Print the convergence so the accuracy is a
    // number in the output rather than a claim in the documentation.
    println!("\n  edge accuracy at s = 1e-5, where the answer is the semicircle:");
    println!(
        "  {:>6} {:>12} {:>12} {:>10}",
        "n", "measured", "semicircle", "error"
    );
    let mut previous_error = f64::INFINITY;
    for (step, &n) in [20usize, 40, 80, 160].iter().enumerate() {
        let solution = MeanFieldDensity::solve(n, 1e-5);
        let mid = solution.nodes().len() / 2;
        let x = solution.nodes()[0] / solution.support();
        let measured = solution.values()[0] / solution.values()[mid];
        let semicircle = (1.0 - x * x).sqrt();
        let error = (measured - semicircle).abs();
        // Print how much the error fell, so the halving is checkable from the
        // output rather than taken from the documentation.
        let halving = if step == 0 {
            String::from("    -")
        } else {
            format!("{:>5.2}", previous_error / error)
        };
        println!("  {n:>6} {measured:>12.6} {semicircle:>12.6} {error:>10.6}  fell x{halving}");
        previous_error = error;
    }
    println!("  the error halves each time n doubles — O(1/n), not a stability problem.");

    // The very-short-time density itself, probed at a fixed fraction of its own
    // support so the point is actually inside it. A fixed absolute z would fall
    // outside for every s shown here, because the support sqrt(8Ns) shrinks
    // faster than any constant, and would print a column of zeros that says
    // nothing.
    let z_fraction = 0.5f64;
    println!("\n  short_time_level_density at z = {z_fraction}*support, N = {n_density}:");
    for &s in &[1e-5f64, 1e-4, 1e-3] {
        let z = z_fraction * short_time_support(s, n_density);
        println!(
            "    s = {s:.0e}: z = {z:.6}, rho = {:.6} (peak {:.6})",
            short_time_level_density(z, s, n_density),
            short_time_level_density(0.0, s, n_density)
        );
    }
}
