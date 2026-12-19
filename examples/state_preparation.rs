//! Demonstration and utilization of the state-preparation isometry.
//!
//! `prepare_state(psi, qubits)` loads a classical vector into a quantum
//! register as one compiler node, and the lowering pass expands it to
//! multiplexed `Ry`/`Rz` with a CNOT ladder. Run it with
//! `cargo run --example state_preparation`.
//!
//! Five sections, each asserting a value derived from the gate's definition
//! rather than read off the output:
//!
//! 1. The black box: the exact matrix action prepares `psi`, and the lowered
//!    gate sequence reproduces it up to one global phase.
//! 2. Cost: the CNOT count of the decomposition grows as `2^(m+2) - 4m - 4`,
//!    which is the "massive depth of CNOTs" the high-level node hides.
//! 3. Utilization (QML): a data vector becomes a quantum state, and a
//!    kernel-style readout distinguishes two inputs by their overlap.
//! 4. Utilization (chemistry-style ancilla): the isometry runs on
//!    non-contiguous wires, so an encoded state can live inside a larger
//!    register without SWAPs.
//! 5. A genuine `n -> m` isometry (`n = 1`), checked against an encoding map
//!    written out by hand rather than produced by the library.

use quantumforge::isometry::{Isometry, isometry_decomposition};
use quantumforge::{Circuit, Complex64, Gate, StateVector};

/// Overlap magnitude `|<a|b>|`, insensitive to global phase.
fn overlap(a: &[Complex64], b: &[Complex64]) -> f64 {
    let mut acc = Complex64::ZERO;
    for (x, y) in a.iter().zip(b) {
        acc = acc + y.conj() * *x;
    }
    acc.abs()
}

/// Normalizes in place, so the example's vectors are valid states by
/// construction rather than by luck.
fn normalize(psi: &mut [Complex64]) {
    let norm: f64 = psi.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
    for a in psi.iter_mut() {
        *a = *a * (1.0 / norm);
    }
}

/// A data vector to load: not unit-norm, so the normalization is visible.
fn data_vector(m: usize, seed: f64) -> Vec<Complex64> {
    let dim = 1usize << m;
    let mut psi: Vec<Complex64> = (0..dim)
        .map(|k| {
            let r = 0.2 + (k as f64 + 1.0) * seed;
            Complex64::new(r, 0.1 * (k as f64))
        })
        .collect();
    normalize(&mut psi);
    psi
}

fn main() {
    the_black_box_and_its_lowering();
    the_lowering_cost();
    qml_data_loading();
    ancilla_wires();
    a_general_isometry();
    println!("\nall sections agreed with their derived expectations");
}

/// Section 1: exact action vs decomposition.
///
/// The node applies `V` directly, so its output is `psi` amplitude for
/// amplitude. The synthesis merges the state down by phase-and-magnitude
/// rotations, which pins every relative phase but leaves one global phase
/// free — the same freedom `chiral_phase_matrix` documents. So the comparison
/// aligns the global phase first, then checks the amplitudes entrywise: a
/// fidelity-only check would pass on a state with wrong relative phases.
fn the_black_box_and_its_lowering() {
    println!("== the node and its lowering ==");
    let m = 3usize;
    let psi = data_vector(m, 0.3);
    let qubits: Vec<usize> = (0..m).collect();

    let mut boxed = Circuit::new();
    boxed.prepare_state(&psi, &qubits);
    let boxed = boxed.run(StateVector::zero(m).unwrap()).unwrap();
    let node_gap: f64 = (0..(1usize << m))
        .map(|k| (boxed.amplitudes()[k] - psi[k]).abs())
        .fold(0.0_f64, f64::max);
    println!("  the node reproduces psi exactly: max |diff| = {node_gap:.2e}");
    assert!(node_gap < 1e-12, "the exact action did not prepare psi");

    let iso = Isometry::from_state(&psi).expect("normalized");
    let native = isometry_decomposition(&iso, &qubits).expect("state prep lowers");
    let mut lowered = Circuit::new();
    for op in native.clone() {
        lowered.operations_mut().push(op);
    }
    let lowered = lowered.run(StateVector::zero(m).unwrap()).unwrap();

    // Global phase from the largest-magnitude amplitude, then entrywise.
    let pivot = (0..(1usize << m))
        .max_by(|a, b| {
            lowered.amplitudes()[*a]
                .norm_sqr()
                .partial_cmp(&lowered.amplitudes()[*b].norm_sqr())
                .unwrap()
        })
        .unwrap();
    let phase =
        psi[pivot] * lowered.amplitudes()[pivot].conj() / lowered.amplitudes()[pivot].norm_sqr();
    let worst: f64 = (0..(1usize << m))
        .map(|k| (phase * lowered.amplitudes()[k] - psi[k]).abs())
        .fold(0.0_f64, f64::max);
    let residual_phase = (phase.norm_sqr() - 1.0).abs();
    println!(
        "  {} lowered gates reproduce psi up to one global phase: max |diff| = {worst:.2e}",
        native.len()
    );
    assert!(
        residual_phase < 1e-12,
        "the aligning factor was not a phase"
    );
    assert!(
        worst < 1e-12,
        "the lowering disagrees with psi in relative phase"
    );
}

/// Section 2: what the single node is hiding.
fn the_lowering_cost() {
    println!("\n== what the node hides ==");
    for m in 2..=6 {
        let psi = data_vector(m, 0.25);
        let qubits: Vec<usize> = (0..m).collect();
        let iso = Isometry::from_state(&psi).expect("normalized");
        let native = isometry_decomposition(&iso, &qubits).expect("lowers");
        let cnots = native
            .iter()
            .filter(|op| matches!(op, quantumforge::CircuitOp::Cnot { .. }))
            .count();
        // The merge uses one multiplexed Rz and one multiplexed Ry per level,
        // and a k-control multiplexor costs 2^(k+1) - 2 CNOTs by the recursion
        // C(k) = 2 C(k-1) + 2, so level b costs 2 (2^(b+1) - 2) and the sum
        // over b = 0..m-1 is 2^(m+2) - 4m - 4.
        let expected = (1usize << (m + 2)) - 4 * m - 4;
        println!(
            "  {m} qubits: {} gates, {cnots} CNOTs (expected {expected})",
            native.len()
        );
        assert_eq!(
            cnots, expected,
            "CNOT count drifted from the derived formula"
        );
    }
}

/// Section 3: the QML use case from the design note. Two data vectors become
/// two states; their inner product is the kernel value, and it must match the
/// classical inner product of the (normalized) vectors.
fn qml_data_loading() {
    println!("== utilization: loading data for a quantum kernel ==");
    let a = data_vector(3, 0.3);
    let b = data_vector(3, 0.7);

    let mut circuit = Circuit::new();
    circuit.prepare_state(&a, &[0, 1, 2]);
    let state_a = circuit.run(StateVector::zero(3).unwrap()).unwrap();

    // <a|b> computed through the simulator, then classically.
    let mut quantum_inner = Complex64::ZERO;
    let mut classical_inner = Complex64::ZERO;
    for (x, y) in state_a.amplitudes().iter().zip(&b) {
        quantum_inner = quantum_inner + x.conj() * *y;
    }
    for (x, y) in a.iter().zip(&b) {
        classical_inner = classical_inner + x.conj() * *y;
    }
    let gap = (quantum_inner - classical_inner).abs();
    println!(
        "  kernel k(a,b) = {:.6} (classical {:.6}), gap {gap:.2e}",
        quantum_inner.norm_sqr(),
        classical_inner.norm_sqr()
    );
    assert!(gap < 1e-12, "the loaded states lost their inner product");

    // Identical data must give kernel 1 and different data strictly less.
    let same = overlap(&a, &a).powi(2);
    let different = overlap(&a, &b).powi(2);
    assert!((same - 1.0).abs() < 1e-12, "self-overlap must be 1");
    assert!(
        different < 1.0 - 1e-6,
        "distinct data must not collapse onto one state"
    );
    println!("  k(a,a) = {same:.6}, k(a,b) = {different:.6}");

    // The gate composes with everything else: a rotation after preparation
    // still sees the prepared state.
    let mut pipeline = Circuit::new();
    pipeline.prepare_state(&a, &[0, 1, 2]);
    pipeline.push(Gate::H, 0);
    let after = pipeline.run(StateVector::zero(3).unwrap()).unwrap();
    let mut reference = Circuit::new();
    reference.prepare_state(&a, &[0, 1, 2]);
    let before = reference.run(StateVector::zero(3).unwrap()).unwrap();
    let moved: f64 = (0..8)
        .map(|k| (after.amplitudes()[k] - before.amplitudes()[k]).norm_sqr())
        .sum();
    println!("  a Hadamard after preparation moved {moved:.6} of the norm");
    assert!(
        moved > 0.5,
        "the Hadamard did not act on the prepared state"
    );
}

/// Section 4: the isometry runs on any wires, so an encoded register can sit
/// inside a larger one — the chemistry-style embedding.
fn ancilla_wires() {
    println!("\n== utilization: an encoded state inside a larger register ==");
    let psi = data_vector(2, 0.5);
    // Logical qubits live on wires 1 and 3; wires 0 and 2 stay idle.
    let mut circuit = Circuit::new();
    circuit.prepare_state(&psi, &[1, 3]);
    let got = circuit.run(StateVector::zero(4).unwrap()).unwrap();

    // Independent reference: amplitude at global g is psi[(bit1) + 2*(bit3)]
    // when bits 0 and 2 are zero.
    let mut worst = 0.0_f64;
    for g in 0..16 {
        let want = if (g & 1) == 0 && (g & 4) == 0 {
            psi[((g >> 1) & 1) + 2 * ((g >> 3) & 1)]
        } else {
            Complex64::ZERO
        };
        worst = worst.max((got.amplitudes()[g] - want).abs());
    }
    println!("  2 logical qubits on wires 1 and 3 of a 4-qubit register: max |diff| = {worst:.2e}");
    assert!(
        worst < 1e-12,
        "the embedding placed the state on the wrong wires"
    );
}

/// Section 5: a genuine `n -> m` isometry, `n = 1`.
///
/// The gate encodes one logical qubit into two physical ones with an entangling
/// map, `|0_L> = (|00> + |11>)/sqrt2` and `|1_L> = (|00> - |11>)/sqrt2`. These
/// columns are orthonormal, so they define a valid isometry, and the closed
/// form of its action on `alpha|0> + beta|1>` is
///
/// ```text
///   ((alpha + beta)/sqrt2) |00> + ((alpha - beta)/sqrt2) |11>
/// ```
///
/// which is written out by hand below rather than taken from the library. That
/// is what makes this a check on the general lowering and not a restatement of
/// it: the elimination that produced the gate list had to reproduce a phase map
/// derived independently here.
fn a_general_isometry() {
    println!("\n== utilization: a 1 -> 2 encoding isometry ==");
    let s = std::f64::consts::FRAC_1_SQRT_2;
    // V^dagger V = I: both columns have norm 1 and are orthogonal.
    let entries = vec![
        Complex64::new(s, 0.0),
        Complex64::new(s, 0.0),
        Complex64::ZERO,
        Complex64::ZERO,
        Complex64::ZERO,
        Complex64::ZERO,
        Complex64::new(s, 0.0),
        Complex64::new(-s, 0.0),
    ];
    let iso = Isometry::new(entries, 4, 2).expect("orthonormal columns");
    let qubits = [0usize, 1];
    let native = isometry_decomposition(&iso, &qubits).expect("general isometries lower");
    let cnots = native
        .iter()
        .filter(|op| matches!(op, quantumforge::CircuitOp::Cnot { .. }))
        .count();

    // The map is entangling, so it cannot be two single-qubit rotations.
    assert!(cnots > 0, "an entangling encoding lowered with no CNOTs");
    println!(
        "  the 1 -> 2 encoding lowers to {} gates, {cnots} of them CNOTs",
        native.len()
    );

    let inputs = [
        (Complex64::ONE, Complex64::ZERO),
        (Complex64::ZERO, Complex64::ONE),
        (Complex64::new(s, 0.0), Complex64::new(0.0, s)),
    ];
    for (alpha, beta) in inputs {
        // Hand-written closed form, local index = q0 + 2*q1.
        let mut want = [Complex64::ZERO; 4];
        want[0] = (alpha + beta) * Complex64::new(s, 0.0);
        want[3] = (alpha - beta) * Complex64::new(s, 0.0);

        let mut lowered = Circuit::new();
        for op in native.clone() {
            lowered.operations_mut().push(op);
        }
        // The input state: alpha on |00>, beta on |10> (qubit 0 is the low bit),
        // with the ancilla wire q1 at |0> throughout.
        let mut start = StateVector::zero(2).unwrap();
        start.amplitudes_mut()[0] = alpha;
        start.amplitudes_mut()[1] = beta;
        let got = lowered.run(start).expect("runs");

        // The lowering fixes relative phases and leaves one global phase free,
        // so align before comparing.
        let pivot = (0..4)
            .max_by(|a, b| {
                want[*a]
                    .norm_sqr()
                    .partial_cmp(&want[*b].norm_sqr())
                    .unwrap()
            })
            .unwrap();
        let phase =
            want[pivot] * got.amplitudes()[pivot].conj() / got.amplitudes()[pivot].norm_sqr();
        let worst = (0..4)
            .map(|k| (phase * got.amplitudes()[k] - want[k]).abs())
            .fold(0.0_f64, f64::max);
        println!("  input a={alpha:?} b={beta:?}: max |diff| = {worst:.2e}");
        assert!(
            worst < 1e-9,
            "the 1 -> 2 lowering missed the hand-written map"
        );
    }
}
