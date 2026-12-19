//! State-preparation isometries and their decomposition into native gates.
//!
//! An isometry `V: C^{2^n} -> C^{2^m}` (with `m >= n`) is a "black box" gate
//! that maps an `n`-qubit input register, tensored with `m - n` ancilla qubits
//! prepared in `|0>`, onto a `2^m`-dimensional output. The special case
//! `n = 0` is state preparation: `|0...0> -> |psi>`, the `prepare_state(vector)`
//! the design notes ask for.
//!
//! The gate is carried through the compiler as a single [`CircuitOp::Isometry`]
//! node, and `isometry_decomposition` lowers it to `Ry`/`Rz`/`CNOT` for every
//! shape. The state-preparation case (`n = 0`) uses the multiplexed merge
//! synthesis in `prepare_state_ops`; a general `n >= 1` isometry has its
//! orthonormal columns completed to a full unitary, which
//! `linalg::reduce_unitary` then strips to a diagonal with `SU(2)` two-level
//! blocks. Neither route needs a cosine-sine decomposition: because every
//! two-level block is special unitary, no slot-dependent global phase is ever
//! created, so a single overall phase is all that remains unfixed.
//!
//! The synthesis is verified numerically against the exact matrix action. The
//! two paths are independent — the interpreter multiplies by `V`, the
//! decomposition runs a gate sequence — so agreement is a real check and not
//! self-consistency. This crate has already been bitten by sign errors in
//! exactly this class of code (the chiral phase's `Rz` sign), which is why the
//! comparison is entrywise.

use crate::{Circuit, CircuitOp, Complex64, DensityMatrix, Gate, QuantumError, StateVector};

/// A validated isometry `V: C^{2^n} -> C^{2^m}`.
///
/// `entries` is row-major with `rows = 2^m` and `cols = 2^n`, and satisfies
/// `V^dagger V = I`.
#[derive(Clone, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Isometry {
    entries: Vec<Complex64>,
    output_qubits: usize,
    input_qubits: usize,
}

/// Argument errors specific to constructing an isometry.
#[derive(Clone, Debug, PartialEq)]
pub enum IsometryError {
    /// A dimension is not a positive power of two.
    NotPowerOfTwo(usize),
    /// The row count is smaller than the column count (not an isometry).
    TooFewRows {
        /// Row count supplied.
        rows: usize,
        /// Column count supplied.
        cols: usize,
    },
    /// The entries length does not equal rows * cols.
    WrongLength {
        /// Entries supplied.
        entries: usize,
        /// `rows * cols`.
        expected: usize,
    },
    /// The columns are not orthonormal, or a state is not normalized.
    NotAnIsometry {
        /// Max deviation from the expected identity/normalization.
        worst: f64,
    },
    /// The amplitude vector is empty.
    EmptyState,
}

impl std::fmt::Display for IsometryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotPowerOfTwo(d) => {
                write!(f, "isometry dimension {d} is not a positive power of two")
            }
            Self::TooFewRows { rows, cols } => {
                write!(
                    f,
                    "isometry needs rows >= cols, got {rows} rows, {cols} columns"
                )
            }
            Self::WrongLength { entries, expected } => {
                write!(f, "isometry has {entries} entries, expected {expected}")
            }
            Self::NotAnIsometry { worst } => {
                write!(f, "isometry condition violated: max deviation {worst:.3e}")
            }
            Self::EmptyState => write!(f, "state vector is empty"),
        }
    }
}
impl std::error::Error for IsometryError {}

impl From<IsometryError> for QuantumError {
    fn from(e: IsometryError) -> Self {
        QuantumError::UnsupportedOperation(e.to_string())
    }
}

/// The argument of a complex number (`atan2(im, re)`; `0` maps to `0`).
fn carg(z: Complex64) -> f64 {
    z.im.atan2(z.re)
}

impl Isometry {
    /// Builds an isometry from a row-major `rows x cols` matrix, validating the
    /// shape and `V^dagger V = I`.
    pub fn new(entries: Vec<Complex64>, rows: usize, cols: usize) -> Result<Self, IsometryError> {
        if cols == 0 || !cols.is_power_of_two() {
            return Err(IsometryError::NotPowerOfTwo(cols));
        }
        if rows == 0 || !rows.is_power_of_two() {
            return Err(IsometryError::NotPowerOfTwo(rows));
        }
        if rows < cols {
            return Err(IsometryError::TooFewRows { rows, cols });
        }
        if entries.len() != rows * cols {
            return Err(IsometryError::WrongLength {
                entries: entries.len(),
                expected: rows * cols,
            });
        }
        let mut worst = 0.0_f64;
        for a in 0..cols {
            for b in 0..cols {
                let mut acc = Complex64::ZERO;
                for r in 0..rows {
                    acc = acc + entries[r * cols + a].conj() * entries[r * cols + b];
                }
                let want = if a == b {
                    Complex64::ONE
                } else {
                    Complex64::ZERO
                };
                worst = worst.max((acc - want).abs());
            }
        }
        if worst >= 1e-9 {
            return Err(IsometryError::NotAnIsometry { worst });
        }
        Ok(Self {
            entries,
            output_qubits: rows.ilog2() as usize,
            input_qubits: cols.ilog2() as usize,
        })
    }

    /// Builds the state-preparation isometry `|0...0> -> |psi>` from a
    /// normalized amplitude vector of length `2^m`.
    pub fn from_state(psi: &[Complex64]) -> Result<Self, IsometryError> {
        let rows = psi.len();
        if rows == 0 {
            return Err(IsometryError::EmptyState);
        }
        if !rows.is_power_of_two() {
            return Err(IsometryError::NotPowerOfTwo(rows));
        }
        let norm: f64 = psi.iter().map(|a| a.norm_sqr()).sum();
        if (norm - 1.0).abs() > 1e-9 {
            return Err(IsometryError::NotAnIsometry {
                worst: (norm - 1.0).abs(),
            });
        }
        Ok(Self {
            entries: psi.to_vec(),
            output_qubits: rows.ilog2() as usize,
            input_qubits: 0,
        })
    }

    /// Number of output (target) qubits the isometry acts on.
    pub fn output_qubits(&self) -> usize {
        self.output_qubits
    }
    /// Number of input (source) qubits the isometry reads.
    pub fn input_qubits(&self) -> usize {
        self.input_qubits
    }
    /// Row-major entries, `2^output_qubits` rows by `2^input_qubits` columns.
    pub fn entries(&self) -> &[Complex64] {
        &self.entries
    }
    /// Column `k` of the matrix, as a `2^output_qubits`-length vector.
    pub fn column(&self, k: usize) -> Vec<Complex64> {
        let cols = 1usize << self.input_qubits;
        (0..(1usize << self.output_qubits))
            .map(|r| self.entries[r * cols + k])
            .collect()
    }
}

/// The local bit `t` of `r` lives on qubit `qubits[t]`; `base` carries every
/// qubit the isometry does not act on.
fn embed(base: usize, qubits: &[usize], local: usize) -> usize {
    let mut g = base;
    for (t, &q) in qubits.iter().enumerate() {
        if (local >> t) & 1 == 1 {
            g |= 1 << q;
        }
    }
    g
}

/// Every global index formed from the qubits outside `qubits`, so the isometry
/// can be applied block by block without disturbing the rest of the register.
fn outside_bases(qubits: &[usize], total: usize) -> Vec<usize> {
    let used: usize = qubits.iter().fold(0, |acc, &q| acc | (1 << q));
    let free: Vec<usize> = (0..total).filter(|&b| (used >> b) & 1 == 0).collect();
    (0..(1usize << free.len()))
        .map(|pattern| {
            let mut base = 0usize;
            for (t, &b) in free.iter().enumerate() {
                if (pattern >> t) & 1 == 1 {
                    base |= 1 << b;
                }
            }
            base
        })
        .collect()
}

/// Applies an isometry to a state vector in place.
///
/// Local bit `t` is qubit `qubits[t]`. The low `input_qubits` bits carry the
/// input register; the remaining ancilla bits must hold no population, because
/// `V` has nowhere to send them. Output support legitimately reaches the
/// ancilla bits — that is how `|0...0>` becomes a general `|psi>`.
pub(crate) fn apply_isometry_to_state(
    state: &mut StateVector,
    iso: &Isometry,
    qubits: &[usize],
) -> Result<(), QuantumError> {
    let m = iso.output_qubits();
    let n = iso.input_qubits();
    validate_target(qubits, m, state.qubits())?;
    let cols = 1usize << n;
    let rows = 1usize << m;
    for base in outside_bases(qubits, state.qubits()) {
        for r in cols..rows {
            let amp = state.amplitudes()[embed(base, qubits, r)];
            if amp.abs() >= 1e-12 {
                return Err(QuantumError::UnsupportedOperation(
                    "isometry applied while an ancilla qubit holds population".to_owned(),
                ));
            }
        }
        let psi: Vec<Complex64> = (0..cols)
            .map(|k| state.amplitudes()[embed(base, qubits, k)])
            .collect();
        let out: Vec<Complex64> = (0..rows)
            .map(|r| {
                (0..cols)
                    .map(|k| iso.entries()[r * cols + k] * psi[k])
                    .fold(Complex64::ZERO, |acc, term| acc + term)
            })
            .collect();
        let amps = state.amplitudes_mut();
        for r in 0..rows {
            amps[embed(base, qubits, r)] = out[r];
        }
    }
    Ok(())
}

/// Applies an isometry to a density matrix in place: `rho -> V rho V^dagger`,
/// block by block over the qubits the isometry does not act on.
pub(crate) fn apply_isometry_to_density(
    state: &mut DensityMatrix,
    iso: &Isometry,
    qubits: &[usize],
) -> Result<(), QuantumError> {
    let m = iso.output_qubits();
    let n = iso.input_qubits();
    validate_target(qubits, m, state.qubits())?;
    let cols = 1usize << n;
    let rows = 1usize << m;
    let dim = state.dimension();
    for g in 0..dim {
        let population = state.entries()[g * dim + g];
        if population.abs() >= 1e-12 && qubits[n..].iter().any(|&q| (g >> q) & 1 == 1) {
            return Err(QuantumError::UnsupportedOperation(
                "isometry applied while an ancilla qubit holds population".to_owned(),
            ));
        }
    }
    let bases = outside_bases(qubits, state.qubits());
    let mut out = vec![Complex64::ZERO; dim * dim];
    for &base_row in &bases {
        for &base_col in &bases {
            for r in 0..rows {
                for s in 0..rows {
                    let mut acc = Complex64::ZERO;
                    for k in 0..cols {
                        for l in 0..cols {
                            acc = acc
                                + iso.entries()[r * cols + k]
                                    * state.entries()[embed(base_row, qubits, k) * dim
                                        + embed(base_col, qubits, l)]
                                    * iso.entries()[s * cols + l].conj();
                        }
                    }
                    out[embed(base_row, qubits, r) * dim + embed(base_col, qubits, s)] = acc;
                }
            }
        }
    }
    *state = DensityMatrix::from_entries(out, state.qubits());
    Ok(())
}

/// Shared argument checks for the two application paths.
fn validate_target(qubits: &[usize], m: usize, total: usize) -> Result<(), QuantumError> {
    if qubits.len() != m {
        return Err(QuantumError::UnsupportedOperation(format!(
            "isometry acts on {m} qubits, got {}",
            qubits.len()
        )));
    }
    for (t, &q) in qubits.iter().enumerate() {
        if q >= total {
            return Err(QuantumError::QubitOutOfRange {
                qubit: q,
                qubits: total,
            });
        }
        if let Some(&earlier) = qubits[..t].iter().find(|&&other| other == q) {
            return Err(QuantumError::InvalidQubitPair {
                first: earlier,
                second: q,
            });
        }
    }
    Ok(())
}

/// Uniformly controlled `Ry` on `target`: `angles[i]` applies when the control
/// register reads `i` (bit `t` is `controls[t]`). Splitting the angle list into
/// half-sum and half-difference on the last control is the standard
/// multiplexed-Ry synthesis; the CNOT pair is self-inverse, so the branch that
/// must not rotate sees `Ry(a) Ry(-a) = I`.
fn mux_ry(circuit: &mut Circuit, target: usize, controls: &[usize], angles: &[f64]) {
    if controls.is_empty() {
        if let Some(&a) = angles.first().filter(|a| a.abs() > 1e-15) {
            circuit.push(Gate::Ry(a), target);
        }
        return;
    }
    let last = *controls.last().unwrap();
    let rest = &controls[..controls.len() - 1];
    let h = angles.len() / 2;
    let plus: Vec<f64> = (0..h).map(|i| (angles[i] + angles[i + h]) / 2.0).collect();
    let minus: Vec<f64> = (0..h).map(|i| (angles[i] - angles[i + h]) / 2.0).collect();
    mux_ry(circuit, target, rest, &plus);
    circuit.cnot(last, target);
    mux_ry(circuit, target, rest, &minus);
    circuit.cnot(last, target);
}

/// Uniformly controlled `Rz`, the phase counterpart of [`mux_ry`].
fn mux_rz(circuit: &mut Circuit, target: usize, controls: &[usize], angles: &[f64]) {
    if controls.is_empty() {
        if let Some(&a) = angles.first().filter(|a| a.abs() > 1e-15) {
            circuit.push(Gate::Rz(a), target);
        }
        return;
    }
    let last = *controls.last().unwrap();
    let rest = &controls[..controls.len() - 1];
    let h = angles.len() / 2;
    let plus: Vec<f64> = (0..h).map(|i| (angles[i] + angles[i + h]) / 2.0).collect();
    let minus: Vec<f64> = (0..h).map(|i| (angles[i] - angles[i + h]) / 2.0).collect();
    mux_rz(circuit, target, rest, &plus);
    circuit.cnot(last, target);
    mux_rz(circuit, target, rest, &minus);
    circuit.cnot(last, target);
}

/// Gates that merge `psi` down to `|0...0>` (up to a global phase), processing
/// local bits from the high one down. `a` is indexed by the *local* index, so
/// the qubits the caller names need not be contiguous.
///
/// For the pair `(x, y)` sharing the low bits and differing in local bit `b`:
/// `Rz(phi)` with `phi = arg(x) - arg(y)` makes them co-rotating (the argument
/// difference goes to zero, the sum is untouched), and `Ry(theta)` with
/// `theta = -2 atan2(|y|, |x|)` zeroes `y` while `x` takes the quadrature
/// magnitude `sqrt(|x|^2 + |y|^2)` at phase `(arg(x) + arg(y)) / 2`. Both steps
/// were derived against this crate's half-angle `Ry`/`Rz` matrices, including
/// the degenerate `|x| = 0` case, where `arg(0) = 0` still reproduces the gate
/// sequence exactly.
fn unprepare_ops(psi: &[Complex64], qubits: &[usize]) -> Vec<CircuitOp> {
    let m = qubits.len();
    let mut a: Vec<Complex64> = psi.to_vec();
    let mut ops = Vec::new();
    for b in (0..m).rev() {
        let controls = &qubits[..b];
        let qb = qubits[b];
        let groups = 1usize << b;
        let mut ry_angles = vec![0.0_f64; groups];
        let mut rz_angles = vec![0.0_f64; groups];
        let mut touched = false;
        for p in 0..groups {
            let i1 = p | (1 << b);
            let x = a[p];
            let y = a[i1];
            if y.abs() < 1e-15 {
                continue;
            }
            touched = true;
            let alpha = carg(x);
            let beta = carg(y);
            let r = (x.norm_sqr() + y.norm_sqr()).sqrt();
            let half = (alpha + beta) / 2.0;
            ry_angles[p] = -2.0 * y.abs().atan2(x.abs());
            rz_angles[p] = alpha - beta;
            a[p] = Complex64::new(r * half.cos(), r * half.sin());
            a[i1] = Complex64::ZERO;
        }
        if touched {
            let mut c = Circuit::new();
            mux_rz(&mut c, qb, controls, &rz_angles);
            mux_ry(&mut c, qb, controls, &ry_angles);
            ops.extend(c.operations().iter().cloned());
        }
    }
    ops
}

/// The adjoint of a native gate produced by the multiplexors. Only `Ry`, `Rz`
/// and `CNOT` are emitted there, so anything else is a caller error rather than
/// a case to guess at.
fn adjoint_native(op: &CircuitOp) -> Option<CircuitOp> {
    match op {
        CircuitOp::SingleQubit {
            gate: Gate::Ry(t),
            target,
        } => Some(CircuitOp::SingleQubit {
            gate: Gate::Ry(-t),
            target: *target,
        }),
        CircuitOp::SingleQubit {
            gate: Gate::Rz(t),
            target,
        } => Some(CircuitOp::SingleQubit {
            gate: Gate::Rz(-t),
            target: *target,
        }),
        CircuitOp::Cnot { control, target } => Some(CircuitOp::Cnot {
            control: *control,
            target: *target,
        }),
        _ => None,
    }
}

/// Gates that map `|0...0>` on `qubits` to `psi` up to a global phase: the
/// `unprepare_ops` merge read backwards with negated angles.
pub fn prepare_state_ops(psi: &[Complex64], qubits: &[usize]) -> Vec<CircuitOp> {
    unprepare_ops(psi, qubits)
        .iter()
        .rev()
        .filter_map(adjoint_native)
        .collect()
}

/// Emits one `SU(2)` two-level block as three multiplexed rotations.
///
/// The block acts on the two local basis states whose `m`-bit patterns are
/// `block.p` and `block.q`; they differ only in bit `b`, which the isometry maps
/// to qubit `qubits[b]`, so the block is a rotation on that qubit selected by the
/// shared control pattern `block.slot()`. Every other control pattern gets angle
/// zero and so contributes the identity, which is exactly what makes a two-level
/// block a uniformly controlled rotation.
///
/// `block` is expected to already be the adjoint the circuit must apply.
fn emit_two_level(circuit: &mut Circuit, qubits: &[usize], block: &crate::linalg::TwoLevel) {
    let m = qubits.len();
    let b = block.target_bit();
    let controls: Vec<usize> = (0..m).filter(|&k| k != b).map(|k| qubits[k]).collect();
    let slots = 1usize << (m - 1);
    let slot = block.slot();
    let (phi, theta, lambda) = crate::linalg::su2_zyz(block.a, block.b);
    let at_slot = |angle: f64| -> Vec<f64> {
        let mut angles = vec![0.0_f64; slots];
        angles[slot] = angle;
        angles
    };
    // Operator order Rz(phi) Ry(theta) Rz(lambda) means lambda meets the ket
    // first.
    mux_rz(circuit, qubits[b], &controls, &at_slot(lambda));
    mux_ry(circuit, qubits[b], &controls, &at_slot(theta));
    mux_rz(circuit, qubits[b], &controls, &at_slot(phi));
}

/// Lowers a general isometry `V: C^{2^n} -> C^{2^m}` to native gates.
///
/// `V`'s orthonormal columns are completed to a full `2^m` unitary `U`; a circuit
/// for `U` therefore agrees with `V` on the ancilla-`|0>` input subspace, which is
/// the only region the gate is defined on. `reduce_unitary` strips `U` back to a
/// diagonal with `SU(2)` two-level blocks, so
///
/// ```text
///   U = B_1^dag B_2^dag ... B_k^dag D
/// ```
///
/// and the circuit applies `D` first, then `B_k^dag` down to `B_1^dag`. The
/// constant Walsh coefficient that `diagonal_rz_layers` drops is one global phase
/// over the whole register, so the circuit realizes `V` up to that global phase,
/// exactly as the state-preparation case does.
fn decompose_general(iso: &Isometry, qubits: &[usize]) -> Vec<CircuitOp> {
    let m = iso.output_qubits();
    let n = iso.input_qubits();
    let dim = 1usize << m;
    let columns: Vec<Vec<Complex64>> = (0..(1usize << n)).map(|k| iso.column(k)).collect();
    let unitary = crate::linalg::complete_to_unitary(&columns, dim);
    let reduction = crate::linalg::reduce_unitary(&unitary);

    let mut circuit = Circuit::new();
    // The diagonal first: it is the rightmost factor of U, so it meets the ket
    // before any block does.
    let thetas: Vec<f64> = reduction
        .diagonal
        .iter()
        .map(|phase| phase.im.atan2(phase.re))
        .collect();
    for (j, controls, angles) in crate::linalg::diagonal_rz_layers(&thetas, m) {
        let control_qubits: Vec<usize> = controls.iter().map(|&k| qubits[k]).collect();
        mux_rz(&mut circuit, qubits[j], &control_qubits, &angles);
    }
    for block in reduction.blocks.iter().rev() {
        emit_two_level(&mut circuit, qubits, &block.adjoint());
    }
    circuit.operations().to_vec()
}

/// Lowers an isometry to native gates.
///
/// Both shapes decompose to `Ry`/`Rz`/`CNOT`: `n = 0` state preparation through
/// the merge synthesis in `prepare_state_ops`, general `n >= 1` through the
/// completion-plus-elimination route in `decompose_general`. Either way the
/// circuit reproduces the gate up to one global phase.
pub fn isometry_decomposition(
    iso: &Isometry,
    qubits: &[usize],
) -> Result<Vec<CircuitOp>, QuantumError> {
    if qubits.len() != iso.output_qubits() {
        return Err(QuantumError::UnsupportedOperation(format!(
            "isometry acts on {} qubits, got {}",
            iso.output_qubits(),
            qubits.len()
        )));
    }
    if iso.input_qubits() == 0 {
        let psi = iso.column(0);
        Ok(prepare_state_ops(&psi, qubits))
    } else {
        Ok(decompose_general(iso, qubits))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::StateVector;

    /// Overlap magnitude `|<a|b>|`, insensitive to global phase.
    fn overlap(a: &[Complex64], b: &[Complex64]) -> f64 {
        let mut acc = Complex64::ZERO;
        for (x, y) in a.iter().zip(b) {
            acc = acc + y.conj() * *x;
        }
        acc.abs()
    }

    /// A generic normalized complex state of `m` qubits.
    fn generic_state(m: usize) -> Vec<Complex64> {
        let dim = 1usize << m;
        let mut psi: Vec<Complex64> = (0..dim)
            .map(|k| {
                let r = 0.4 + 0.6 * ((k as f64) * 1.3).sin().abs();
                let ph = (k as f64) * 0.7;
                Complex64::new(r * ph.cos(), r * ph.sin())
            })
            .collect();
        let norm: f64 = psi.iter().map(|a| a.norm_sqr()).sum::<f64>().sqrt();
        for a in psi.iter_mut() {
            *a = *a * (1.0 / norm);
        }
        psi
    }

    #[test]
    fn mux_ry_matches_a_controlled_rotation() {
        let (t0, t1) = (0.3_f64, -1.1_f64);
        for ctrl in 0..2 {
            let mut c = Circuit::new();
            if ctrl == 1 {
                c.push(Gate::X, 1);
            }
            mux_ry(&mut c, 0, &[1], &[t0, t1]);
            let got = c.run(StateVector::zero(2).unwrap()).unwrap();

            let theta = if ctrl == 0 { t0 } else { t1 };
            let mut reference = Circuit::new();
            if ctrl == 1 {
                reference.push(Gate::X, 1);
            }
            if ctrl == 0 {
                reference.push(Gate::Ry(theta), 0);
            } else {
                reference.push(Gate::Ry(theta / 2.0), 0);
                reference.cnot(1, 0);
                reference.push(Gate::Ry(-theta / 2.0), 0);
                reference.cnot(1, 0);
            }
            let want = reference.run(StateVector::zero(2).unwrap()).unwrap();
            let fidelity = overlap(got.amplitudes(), want.amplitudes()).powi(2);
            assert!(
                (fidelity - 1.0).abs() < 1e-12,
                "ctrl {ctrl}: mux_ry fidelity {fidelity}"
            );
        }
    }

    /// The decomposition must reproduce the exact matrix action, not merely
    /// produce a normalized state.
    #[test]
    fn prepare_decomposition_matches_the_exact_isometry() {
        for m in 1..=4 {
            let psi = generic_state(m);
            let iso = Isometry::from_state(&psi).expect("normalized state");
            let qubits: Vec<usize> = (0..m).collect();

            let mut exact = Circuit::new();
            exact.isometry(iso.clone(), &qubits);
            let exact = exact.run(StateVector::zero(m).unwrap()).unwrap();

            let mut lowered = Circuit::new();
            for op in isometry_decomposition(&iso, &qubits).expect("state prep lowers") {
                lowered.operations_mut().push(op);
            }
            let lowered = lowered.run(StateVector::zero(m).unwrap()).unwrap();

            let fidelity = overlap(lowered.amplitudes(), exact.amplitudes()).powi(2);
            assert!(
                (fidelity - 1.0).abs() < 1e-9,
                "m = {m}: decomposition fidelity {fidelity}"
            );
        }
    }

    /// The qubits the isometry names need not be contiguous, and the merge
    /// works on the local index, so the result is the same state placed on the
    /// named wires.
    #[test]
    fn prepare_works_on_non_contiguous_qubits() {
        let psi = generic_state(2);
        let iso = Isometry::from_state(&psi).expect("normalized state");
        let qubits = [1usize, 3];
        let mut lowered = Circuit::new();
        for op in isometry_decomposition(&iso, &qubits).expect("lowers") {
            lowered.operations_mut().push(op);
        }
        let got = lowered.run(StateVector::zero(4).unwrap()).unwrap();
        let mut want = StateVector::zero(4).unwrap();
        apply_isometry_to_state(&mut want, &iso, &qubits).expect("applies");
        let fidelity = overlap(got.amplitudes(), want.amplitudes()).powi(2);
        assert!(
            (fidelity - 1.0).abs() < 1e-9,
            "non-contiguous decomposition fidelity {fidelity}"
        );
    }

    /// A state whose first half is entirely zero exercises the degenerate
    /// `|x| = 0` branch of the merge, where `arg(0) = 0` has to still give the
    /// right phase.
    #[test]
    fn prepare_handles_zero_amplitudes() {
        let r = std::f64::consts::FRAC_1_SQRT_2;
        let psi = vec![
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::new(r, 0.0),
            Complex64::new(0.0, r),
        ];
        let iso = Isometry::from_state(&psi).expect("normalized state");
        let qubits = [0usize, 1];
        let mut exact = Circuit::new();
        exact.isometry(iso.clone(), &qubits);
        let exact = exact.run(StateVector::zero(2).unwrap()).unwrap();
        let mut lowered = Circuit::new();
        for op in isometry_decomposition(&iso, &qubits).expect("lowers") {
            lowered.operations_mut().push(op);
        }
        let lowered = lowered.run(StateVector::zero(2).unwrap()).unwrap();
        let fidelity = overlap(lowered.amplitudes(), exact.amplitudes()).powi(2);
        assert!(
            (fidelity - 1.0).abs() < 1e-9,
            "zero-amplitude case fidelity {fidelity}"
        );
    }

    #[test]
    fn validation_rejects_non_isometries() {
        let bad = vec![Complex64::ONE; 4];
        assert_eq!(
            Isometry::from_state(&bad),
            Err(IsometryError::NotAnIsometry { worst: 3.0 })
        );
        // Rows fewer than columns is not an isometry.
        let cols2 = vec![Complex64::ONE; 2];
        assert_eq!(
            Isometry::new(cols2, 2, 4),
            Err(IsometryError::TooFewRows { rows: 2, cols: 4 })
        );
        // A unitary 2x2 with orthonormal columns is accepted.
        let o = Complex64::ONE;
        let z = Complex64::ZERO;
        assert!(Isometry::new(vec![o, z, z, o], 2, 2).is_ok());
    }

    /// A general `n -> m` isometry must lower to a gate sequence that matches
    /// the exact matrix action on its whole input subspace, entrywise and up to
    /// one global phase.
    ///
    /// `n = 1, m = 2` here: qubit 0 is the input, qubit 1 the ancilla. The
    /// embedding maps both input basis states to entangled outputs, so a
    /// decomposition that got the control routing wrong shows up as a phase or
    /// amplitude error at more than one index rather than hiding behind a single
    /// basis state.
    #[test]
    fn multi_input_isometry_lowers_to_the_exact_action() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        // V columns: |0_in> -> (|00>+|11>)/sqrt2, |1_in> -> (|00>-|11>)/sqrt2.
        // Both are orthonormal, so V^dagger V = I.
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

        // Feed it a general input on qubit 0, ancilla |1>... no: ancilla must be
        // |0>, so the input is (alpha|0> + beta|1>) on qubit 0, tensor |0> on q1.
        for (alpha, beta) in [
            (Complex64::ONE, Complex64::ZERO),
            (Complex64::ZERO, Complex64::ONE),
            (Complex64::new(s, 0.0), Complex64::new(0.0, s)),
        ] {
            let mut start = StateVector::zero(2).unwrap();
            start.amplitudes_mut()[0] = alpha; // |00>: q0=0
            start.amplitudes_mut()[1] = beta; // |10>: q0=1 (low bit)

            let mut exact_circuit = Circuit::new();
            exact_circuit.isometry(iso.clone(), &qubits);
            let exact = exact_circuit.run(start.clone()).unwrap();

            let native = isometry_decomposition(&iso, &qubits).expect("now lowers");
            let mut lowered_circuit = Circuit::new();
            for op in native {
                lowered_circuit.operations_mut().push(op);
            }
            let lowered = lowered_circuit.run(start).unwrap();

            // Align the global phase on the largest amplitude of the exact run.
            let pivot = (0..4)
                .max_by(|a, b| {
                    exact.amplitudes()[*a]
                        .norm_sqr()
                        .partial_cmp(&exact.amplitudes()[*b].norm_sqr())
                        .unwrap()
                })
                .unwrap();
            let phase = exact.amplitudes()[pivot] * lowered.amplitudes()[pivot].conj()
                / lowered.amplitudes()[pivot].norm_sqr();
            for k in 0..4 {
                let diff = (phase * lowered.amplitudes()[k] - exact.amplitudes()[k]).abs();
                assert!(
                    diff < 1e-9,
                    "input ({alpha:?}, {beta:?}) index {k}: |diff| = {diff}"
                );
            }
        }
    }

    /// The completed-unitary route must preserve the ancilla-|0> guarantee:
    /// feeding the isometry a state with ancilla population is still an error,
    /// not something the completion quietly absorbs.
    #[test]
    fn multi_input_isometry_still_rejects_an_occupied_ancilla() {
        let s = std::f64::consts::FRAC_1_SQRT_2;
        let entries = vec![
            Complex64::new(s, 0.0),
            Complex64::ZERO,
            Complex64::ZERO,
            Complex64::new(s, 0.0),
            Complex64::ZERO,
            Complex64::new(s, 0.0),
            Complex64::new(s, 0.0),
            Complex64::ZERO,
        ];
        let iso = Isometry::new(entries, 4, 2).expect("orthonormal columns");
        let mut circuit = Circuit::new();
        circuit.push(Gate::X, 1); // ancilla q1 = 1
        circuit.isometry(iso, &[0, 1]);
        let err = circuit
            .run(StateVector::zero(2).unwrap())
            .expect_err("ancilla occupied");
        assert!(err.to_string().contains("ancilla"), "unexpected: {err}");
    }
}
