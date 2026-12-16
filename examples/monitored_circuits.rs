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
    GapFokkerPlanck, MonitoredCircuitParams, asymptotic_drift_velocities, diagnostics,
    lyapunov_spectrum_projective, lyapunov_spectrum_weak, nu_ratio,
};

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
}
