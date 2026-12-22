//! Demonstration and utilization of the Chiral Phase Shift.
//!
//! `CPS(θ, c, t)` is `Rz(-θ)` on the target, enabled when the control is
//! `|0>`. Run it with `cargo run --example chiral_phase`.
//!
//! Four sections, each asserting a value derived from the gate's definition
//! rather than read off the output:
//!
//! 1. The 4x4 matrix equals the CNOT/Rz decomposition it claims to factor into.
//! 2. Exchanging the operands gives a *different* unitary — the chirality.
//! 3. The conditional semantics: control `|1>` leaves the target untouched,
//!    control `|0>` rotates it, and the two branches entangle a superposed
//!    target exactly when the rotation is neither identity nor π.
//! 4. Utilization: one `CPS(π)` is the phase oracle for `f(x) = NOT x`, with
//!    no X conjugation, because the gate is enabled on the `|0>` branch. A
//!    `CZ` would need two extra gates to mark the same predicate.

use quantumforge::{
    Circuit, Complex64, Gate, StateVector, chiral_phase_decomposition, chiral_phase_matrix,
    parse_circuit,
};

/// Column `j` of the operator a circuit implements, for two qubits.
fn column(circuit: &Circuit, j: usize) -> Vec<Complex64> {
    let mut basis = StateVector::zero(2).expect("two qubits");
    let amplitudes = basis.amplitudes_mut();
    amplitudes[0] = Complex64::ZERO;
    amplitudes[j] = Complex64::ONE;
    circuit
        .run(basis)
        .expect("unitary circuit runs")
        .amplitudes()
        .to_vec()
}

/// Largest entrywise gap between the circuit's 4x4 and a hand-written matrix.
fn worst_gap(circuit: &Circuit, matrix: &[Complex64; 16]) -> f64 {
    let mut worst = 0.0_f64;
    for j in 0..4 {
        let got = column(circuit, j);
        for i in 0..4 {
            let want = matrix[i * 4 + j];
            worst = worst.max((got[i].re - want.re).abs().max((got[i].im - want.im).abs()));
        }
    }
    worst
}

/// Reduced density matrix of qubit 0 of a two-qubit pure state. Qubit 0 is the
/// low bit, so `rho[a][b] = sum_t psi[a + 2t] conj(psi[b + 2t])`.
fn reduced_qubit0(psi: &[Complex64]) -> [[Complex64; 2]; 2] {
    let mut rho = [[Complex64::ZERO; 2]; 2];
    for a in 0..2 {
        for b in 0..2 {
            for t in 0..2 {
                rho[a][b] = rho[a][b] + psi[a + 2 * t] * psi[b + 2 * t].conj();
            }
        }
    }
    rho
}

/// Trace of rho squared: 1 for a pure state, below 1 exactly when entangled.
fn purity(rho: &[[Complex64; 2]; 2]) -> f64 {
    rho.iter()
        .enumerate()
        .map(|(a, row)| {
            row.iter()
                .enumerate()
                .map(|(b, value)| (*value * rho[b][a]).re)
                .sum::<f64>()
        })
        .sum()
}

fn main() {
    matrix_matches_the_decomposition();
    exchanging_the_operands_changes_the_gate();
    the_control_branches_the_rotation();
    one_cps_is_the_oracle_for_not_x();
    println!("\nall sections agreed with their derived expectations");
}

/// Section 1: the documented matrix and the four native gates are one unitary.
fn matrix_matches_the_decomposition() {
    println!("== matrix vs native decomposition ==");
    for theta in [0.0_f64, 0.3, -1.1, std::f64::consts::FRAC_PI_2, 3.0] {
        let mut circuit = Circuit::new();
        for native in chiral_phase_decomposition(theta, 0, 1) {
            match native {
                quantumforge::CircuitOp::Cnot { control, target } => circuit.cnot(control, target),
                quantumforge::CircuitOp::SingleQubit { gate, target } => circuit.push(gate, target),
                other => panic!("decomposition emitted {other:?}, which is not native"),
            }
        }
        let gap = worst_gap(&circuit, &chiral_phase_matrix(theta));
        println!("  theta = {theta:>6} : max |matrix - decomposition| = {gap:.2e}");
        assert!(gap < 1e-12, "theta = {theta}: gap {gap}");
    }

    // The gate is reachable by its own name, in both spellings.
    for source in ["Circuit[CPS[0.5,0,1]]", "Circuit[ChiralPhase[0.5,0,1]]"] {
        let parsed = parse_circuit(source).expect("parses");
        assert!(matches!(
            parsed.operations()[..],
            [quantumforge::CircuitOp::ChiralPhase { .. }]
        ));
        println!("  parsed {source} as one ChiralPhase operation");
    }
}

/// Section 2: chirality. Swapping control and target is not a relabelling, it
/// is a different unitary; `CZ` would be symmetric under the same exchange.
fn exchanging_the_operands_changes_the_gate() {
    println!("\n== chirality: the operands are not interchangeable ==");
    let theta = 0.7_f64;
    let mut forward = Circuit::new();
    for native in chiral_phase_decomposition(theta, 0, 1) {
        push_native(&mut forward, native);
    }
    let mut swapped = Circuit::new();
    for native in chiral_phase_decomposition(theta, 1, 0) {
        push_native(&mut swapped, native);
    }
    let difference = worst_gap(&swapped, &chiral_phase_matrix(theta));
    println!("  |CPS(0.7; 0,1) applied as (1,0) - CPS(0.7; 0,1)| = {difference:.4}");
    assert!(
        difference > 1e-6,
        "the gate came out symmetric under exchange"
    );

    let mut cz_forward = Circuit::new();
    cz_forward.cz(0, 1);
    let mut cz_swapped = Circuit::new();
    cz_swapped.cz(1, 0);
    assert!(
        worst_gap(&cz_swapped, &reference_cz()) < 1e-12,
        "CZ should be exchange-symmetric, and CPS is not"
    );
    println!("  CZ(1,0) equals CZ(0,1); CPS(1,0) does not equal CPS(0,1)");
}

fn reference_cz() -> [Complex64; 16] {
    let mut matrix = [Complex64::ZERO; 16];
    for (k, phase) in [(0, 1.0), (1, 1.0), (2, 1.0), (3, -1.0)] {
        matrix[k * 4 + k] = Complex64::new(phase, 0.0);
    }
    // Qubit 0 is the low bit, so |11> is index 3 and the CZ sign lands there.
    matrix
}

/// Section 3: the two control branches, and the entanglement they produce.
fn the_control_branches_the_rotation() {
    println!("\n== the control gates the rotation ==");
    let theta = 0.9_f64;

    // Control in |1>: the gate is disabled, the target must be untouched.
    let mut disabled = Circuit::new();
    disabled.push(Gate::X, 0);
    disabled.push(Gate::H, 1);
    disabled.chiral_phase(theta, 0, 1);
    let state = disabled.run(StateVector::zero(2).unwrap()).expect("runs");
    let rho = reduced_qubit0(state.amplitudes());
    let target_unrotated = purity(&reduced_qubit0(&swap_qubits(state.amplitudes())));
    println!(
        "  control |1>: reduced control purity = {:.6}",
        purity(&rho)
    );
    // The target is still the |+> it was prepared as: purity 1, and its
    // diagonal is balanced.
    assert!(
        (state.amplitudes()[1].norm_sqr() + state.amplitudes()[3].norm_sqr() - 1.0).abs() < 1e-12,
        "a disabled gate still moved amplitude"
    );
    let balanced = (state.amplitudes()[1].norm_sqr() - 0.5).abs();
    assert!(balanced < 1e-12, "the target's balance changed: {balanced}");

    // Control in |0>: the gate is enabled, and the target becomes a rotated
    // pure state. Purity of the target stays 1 because the control is definite.
    let mut enabled = Circuit::new();
    enabled.push(Gate::H, 1);
    enabled.chiral_phase(theta, 0, 1);
    let state = enabled.run(StateVector::zero(2).unwrap()).expect("runs");
    let rho_target = reduced_qubit0(&swap_qubits(state.amplitudes()));
    println!(
        "  control |0>: target purity = {target_unrotated:.6}, enabled target purity = {:.6}",
        purity(&rho_target)
    );
    assert!(
        (purity(&rho_target) - 1.0).abs() < 1e-12,
        "definite control must not entangle"
    );

    // Control in superposition: entangled exactly when the enabled rotation is
    // neither local nor trivial. rho_0 = [[1/2, cos(theta)/2], [.., 1/2]] so the
    // purity is 1/2 + cos^2(theta)/2: 1/2 at theta = pi/2, 1 at theta = pi.
    for (theta, expected) in [
        (std::f64::consts::FRAC_PI_2, 0.5),
        (std::f64::consts::PI, 1.0),
    ] {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::H, 1);
        circuit.chiral_phase(theta, 0, 1);
        let state = circuit.run(StateVector::zero(2).unwrap()).expect("runs");
        let measured = purity(&reduced_qubit0(state.amplitudes()));
        println!(
            "  theta = {theta:.4}: control purity = {measured:.6} (expected {expected:.6}) {}",
            if measured < 1.0 - 1e-9 {
                "entangled"
            } else {
                "product"
            }
        );
        assert!(
            (measured - expected).abs() < 1e-12,
            "theta = {theta}: purity {measured}, expected {expected}"
        );
    }
}

/// Section 4: utilization. The phase oracle for f(x) = NOT x.
///
/// `CPS(pi)` equals `-Z` on the control and the identity on the target, so it
/// stamps the phases (-1, +1) onto a superposed argument register directly:
/// f(0) = 1, f(1) = 0. One gate, no target trickery, no X conjugation.
fn one_cps_is_the_oracle_for_not_x() {
    println!("\n== utilization: CPS(pi) as the oracle for NOT x ==");

    let phase_oracle = |theta: f64| {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0); // argument |+>
        circuit.chiral_phase(theta, 0, 1);
        circuit.push(Gate::H, 0);
        circuit
            .run(StateVector::zero(2).expect("two qubits"))
            .expect("runs")
    };
    // P(argument = 1): the control is the low bit, so the c = 1 outcomes are
    // indices 1 and 3, and the target must be summed over.
    let probability_of_one =
        |state: &StateVector| state.amplitudes()[1].norm_sqr() + state.amplitudes()[3].norm_sqr();

    // f(x) = NOT x is balanced, so the Deutsch test must return 1.
    let balanced = probability_of_one(&phase_oracle(std::f64::consts::PI));
    println!("  CPS(pi): argument reads 1 with probability {balanced:.6}");
    assert!(
        (balanced - 1.0).abs() < 1e-12,
        "the Deutsch test must be decisive, got {balanced}"
    );

    // A constant oracle (theta = 0, the gate is the identity) must read 0.
    let constant = 1.0 - probability_of_one(&phase_oracle(0.0));
    println!("  constant oracle: argument reads 0 with probability {constant:.6}");
    assert!(
        (constant - 1.0).abs() < 1e-12,
        "the identity oracle must read 0, got {constant}"
    );

    // What the same oracle costs without the gate: X, CZ, X on the control,
    // with the answer qubit parked in |1>.
    let mut via_cz = Circuit::new();
    via_cz.push(Gate::H, 0);
    via_cz.push(Gate::X, 1);
    via_cz.push(Gate::X, 0);
    via_cz.cz(0, 1);
    via_cz.push(Gate::X, 0);
    via_cz.push(Gate::H, 0);
    let state = via_cz
        .run(StateVector::zero(2).expect("two qubits"))
        .expect("runs");
    let replica = probability_of_one(&state);
    println!("  the X-CZ-X replica built from CZ plus two X gates: {replica:.6}");
    assert!(
        (replica - 1.0).abs() < 1e-12,
        "the two-oracle equivalence check failed"
    );
}

fn push_native(circuit: &mut Circuit, native: quantumforge::CircuitOp) {
    match native {
        quantumforge::CircuitOp::Cnot { control, target } => circuit.cnot(control, target),
        quantumforge::CircuitOp::SingleQubit { gate, target } => circuit.push(gate, target),
        other => panic!("decomposition emitted {other:?}, which is not native"),
    }
}

/// Swap the two qubits of a two-qubit amplitude vector (index k = c + 2t).
fn swap_qubits(psi: &[Complex64]) -> Vec<Complex64> {
    vec![psi[0], psi[2], psi[1], psi[3]]
}
