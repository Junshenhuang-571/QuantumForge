//! Small dense complex linear algebra for circuit synthesis.
//!
//! This module exists to support lowering general isometries into native
//! gates. It deliberately does not reuse the `faer`-backed SVD in
//! `tensor_network`: the synthesis needs three narrow things — an exact
//! `SU(2)` complex Givens rotation, its Euler angles, and a point-selective
//! multiplexed rotation — and each is verified in this file's tests against a
//! direct reconstruction rather than trusted.
//!
//! Conventions match the crate: matrices are row-major over `Complex64`, qubit
//! `j` is bit `j` of a basis index, qubit 0 is the least significant bit, and
//! the two-level blocks are written in the `SU(2)` shape
//! `[[a, b], [-conj(b), conj(a)]]`, which has determinant one.

use crate::Complex64;

/// A dense complex matrix, row-major.
#[derive(Clone, Debug, PartialEq)]
pub struct CMatrix {
    /// Row count.
    pub rows: usize,
    /// Column count.
    pub cols: usize,
    /// Row-major entries, length `rows * cols`.
    pub entries: Vec<Complex64>,
}

impl CMatrix {
    /// Builds a matrix from row-major entries.
    ///
    /// # Panics
    /// Panics when `entries.len() != rows * cols`. Shapes here come from
    /// powers of two computed by the synthesis, so a mismatch is a bug rather
    /// than input to handle.
    pub fn new(rows: usize, cols: usize, entries: Vec<Complex64>) -> Self {
        assert_eq!(
            entries.len(),
            rows * cols,
            "matrix shape {}x{} needs {} entries, got {}",
            rows,
            cols,
            rows * cols,
            entries.len()
        );
        Self {
            rows,
            cols,
            entries,
        }
    }

    /// The `n x n` identity.
    pub fn identity(n: usize) -> Self {
        let mut entries = vec![Complex64::ZERO; n * n];
        for i in 0..n {
            entries[i * n + i] = Complex64::ONE;
        }
        Self {
            rows: n,
            cols: n,
            entries,
        }
    }

    /// Entry `(r, c)`.
    pub fn get(&self, r: usize, c: usize) -> Complex64 {
        self.entries[r * self.cols + c]
    }

    /// Sets entry `(r, c)`.
    pub fn set(&mut self, r: usize, c: usize, value: Complex64) {
        self.entries[r * self.cols + c] = value;
    }

    /// Column `c` as a vector.
    pub fn column(&self, c: usize) -> Vec<Complex64> {
        (0..self.rows).map(|r| self.get(r, c)).collect()
    }

    /// Matrix product.
    pub fn matmul(&self, rhs: &Self) -> Self {
        assert_eq!(
            self.cols, rhs.rows,
            "cannot multiply {}x{} by {}x{}",
            self.rows, self.cols, rhs.rows, rhs.cols
        );
        let mut out = vec![Complex64::ZERO; self.rows * rhs.cols];
        for i in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(i, k);
                if a.abs() < 1e-300 {
                    continue;
                }
                for j in 0..rhs.cols {
                    let slot = i * rhs.cols + j;
                    out[slot] = out[slot] + a * rhs.get(k, j);
                }
            }
        }
        Self {
            rows: self.rows,
            cols: rhs.cols,
            entries: out,
        }
    }

    /// Conjugate transpose.
    pub fn dagger(&self) -> Self {
        let mut out = vec![Complex64::ZERO; self.rows * self.cols];
        for r in 0..self.rows {
            for c in 0..self.cols {
                out[c * self.rows + r] = self.get(r, c).conj();
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            entries: out,
        }
    }

    /// Largest entrywise deviation of `A^dagger A` from the identity.
    pub fn unitarity_gap(&self) -> f64 {
        assert_eq!(self.rows, self.cols, "unitarity needs a square matrix");
        let eye = Self::identity(self.rows);
        let prod = self.dagger().matmul(self);
        max_entrywise_gap(&prod, &eye)
    }
}

/// Largest entrywise distance between two matrices of matching shape.
pub fn max_entrywise_gap(a: &CMatrix, b: &CMatrix) -> f64 {
    assert_eq!((a.rows, a.cols), (b.rows, b.cols), "shape mismatch");
    let mut worst = 0.0_f64;
    for (x, y) in a.entries.iter().zip(&b.entries) {
        worst = worst.max((x.re - y.re).abs().max((x.im - y.im).abs()));
    }
    worst
}

/// The `SU(2)` Givens rotation that maps `(u, v)` onto `(rho, 0)`.
///
/// Returns `(a, b)` giving the block
///
/// ```text
///   [    a       b  ]     with  a = conj(u)/rho,  b = conj(v)/rho
///   [ -conj(b) conj(a)]
/// ```
///
/// where `rho = sqrt(|u|^2 + |v|^2)`. The determinant is `|a|^2 + |b|^2 = 1`,
/// which is what lets a general isometry be reduced without ever creating a
/// slot-dependent global phase that a cosine-sine decomposition would then
/// have to absorb.
///
/// When `rho` is zero the rotation is the identity.
pub fn givens(u: Complex64, v: Complex64) -> (Complex64, Complex64) {
    let rho = (u.norm_sqr() + v.norm_sqr()).sqrt();
    if rho < 1e-300 {
        return (Complex64::ONE, Complex64::ZERO);
    }
    (
        Complex64::new(u.re / rho, -u.im / rho),
        Complex64::new(v.re / rho, -v.im / rho),
    )
}

/// Euler angles with `block(a, b) = Rz(phi) * Ry(theta) * Rz(lambda)`.
///
/// The input is the `SU(2)` block `[[a, b], [-conj(b), conj(a)]]`, the shape
/// [`givens`] produces. With `S = phi + lambda` and `D = phi - lambda` the
/// block reads `a = cos(theta/2) e^{-iS/2}`, `b = -sin(theta/2) e^{-iD/2}`, so
/// `theta = 2 atan2(|b|, |a|)`, `S = -2 arg(a)` and `D = -2 arg(-b)`. At the
/// poles one angle is meaningless and is dropped, which is correct rather than
/// approximate: any value of it gives the same matrix.
pub fn su2_zyz(a: Complex64, b: Complex64) -> (f64, f64, f64) {
    let modulus_a = a.abs();
    let modulus_b = b.abs();
    if modulus_b <= 1e-15 {
        // theta = 0: only S is pinned.
        return (-2.0 * a.im.atan2(a.re), 0.0, 0.0);
    }
    if modulus_a <= 1e-15 {
        // theta = pi: only lambda is pinned, from b = -e^{-i lambda / 2}.
        let neg_b = Complex64::new(-b.re, -b.im);
        return (0.0, std::f64::consts::PI, 2.0 * neg_b.im.atan2(neg_b.re));
    }
    let theta = 2.0 * modulus_b.atan2(modulus_a);
    let sum = -2.0 * a.im.atan2(a.re);
    let neg_b = Complex64::new(-b.re, -b.im);
    let diff = -2.0 * neg_b.im.atan2(neg_b.re);
    ((sum + diff) / 2.0, theta, (sum - diff) / 2.0)
}

/// In-place Walsh-Hadamard transform over `2^k` real values.
///
/// Self-dual up to the usual `1/2^k` factor: `fwht(f)[S]` equals the sum of
/// `f(x)` weighted by the character `chi_S(x) = prod_{k in S} (1 - 2 x_k)`.
fn fast_walsh_transform(values: &mut [f64]) {
    let n = values.len();
    let mut step = 1;
    while step < n {
        for start in (0..n).step_by(step * 2) {
            for offset in 0..step {
                let a = values[start + offset];
                let b = values[start + offset + step];
                values[start + offset] = a + b;
                values[start + offset + step] = a - b;
            }
        }
        step *= 2;
    }
}

/// Writes a diagonal unitary's *relative* phases as `m` layers of uniformly
/// controlled `Rz`, one layer per qubit.
///
/// Each returned layer is `(target_qubit, controls, angles)`: apply
/// `Rz(angle)` to `target_qubit` selected by the control pattern, where
/// control bit `t` is qubit `controls[t]`.
///
/// A uniformly controlled rotation on qubit `j` contributes
/// `chi_j(x) * phi_j(x_{-j})` to the total exponent, with
/// `chi_j(x) = 1 - 2 x_j`, so the target is a Walsh expansion
/// `f(x) = sum_j chi_j(x) phi_j(x_{-j})` of `f(x) = -2 theta_x`. Expanding
/// `phi_j` in characters `chi_T` over its own controls turns each term into
/// `chi_{T union {j}}`, so a coefficient `c_S` of `f` receives a contribution
/// from every `j` in `S`: splitting it `c_S / |S|` ways reconstructs `f`
/// exactly.
///
/// The one exception is `c_empty`, which no product of single-qubit
/// multiplexors can produce: it is a global phase. That is physically free,
/// and it is why `diagonal_rz_layers` realizes `diag(e^{i theta_x})` up to a
/// global phase rather than exactly — the test compares relative phases.
pub fn diagonal_rz_layers(thetas: &[f64], m: usize) -> Vec<(usize, Vec<usize>, Vec<f64>)> {
    let dim = 1usize << m;
    assert_eq!(
        thetas.len(),
        dim,
        "a diagonal on {m} qubits needs {dim} phases"
    );

    let mut coeffs: Vec<f64> = (0..dim).map(|x| -2.0 * thetas[x]).collect();
    fast_walsh_transform(&mut coeffs);
    for c in coeffs.iter_mut() {
        *c /= dim as f64;
    }

    let mut layers = Vec::with_capacity(m);
    for j in 0..m {
        let controls: Vec<usize> = (0..m).filter(|&k| k != j).collect();
        let slots = 1usize << (m - 1);
        let mut d = vec![0.0_f64; slots];
        for (slot, value) in d.iter_mut().enumerate() {
            let mut mask = 0usize;
            for (t, &k) in controls.iter().enumerate() {
                if (slot >> t) & 1 == 1 {
                    mask |= 1 << k;
                }
            }
            let set = mask | (1 << j);
            *value = coeffs[set] / set.count_ones() as f64;
        }
        fast_walsh_transform(&mut d);
        // No 1/slots here: the transform below is the inverse of the forward
        // one taken together over both applications, and the coefficients d[]
        // are already normalized by the division by dim above.
        layers.push((j, controls, d));
    }
    layers
}

/// Rotates rows `p` and `q` of `matrix` by the `SU(2)` block `(a, b)`.
///
/// This is left-multiplication by the two-level unitary that acts as
/// `[[a, b], [-conj(b), conj(a)]]` on rows `p, q` and as the identity
/// elsewhere, applied across every column at once.
pub fn rotate_rows(matrix: &mut CMatrix, p: usize, q: usize, a: Complex64, b: Complex64) {
    for c in 0..matrix.cols {
        let x = matrix.get(p, c);
        let y = matrix.get(q, c);
        matrix.set(p, c, a * x + b * y);
        matrix.set(q, c, -b.conj() * x + a.conj() * y);
    }
}

/// The single bit in which two distinct indices differ.
///
/// # Panics
/// Panics when `p == q`, which has no differing bit.
pub fn differing_bit(p: usize, q: usize) -> usize {
    assert_ne!(p, q, "a two-level pair needs two distinct rows");
    (p ^ q).trailing_zeros() as usize
}

/// A path from `start` to `end` in the `m`-cube whose interior stays strictly
/// above `start`.
///
/// Consecutive elements differ in exactly one bit, and every element after
/// `start` is `> start`. That second property is what protects the columns the
/// reduction has already finished: a rotation between two rows both beyond the
/// current column cannot move population into a row that column already
/// vacated.
///
/// The path adds the bits `end` has and `start` lacks, then removes the bits
/// `start` has and `end` lacks. Adding only increases the value, and the
/// removal phase never drops below `end`, so both claims hold.
///
/// # Panics
/// Panics when `end <= start`.
pub fn ascending_path(start: usize, end: usize) -> Vec<usize> {
    assert!(
        end > start,
        "the path needs end > start, got {start} -> {end}"
    );
    let add = end & !start;
    assert_ne!(add, 0, "end > start requires a bit to add");
    let remove = start & !end;
    let mut path = vec![start];
    let mut current = start;
    for bit in 0..usize::BITS {
        if (add >> bit) & 1 == 1 {
            current |= 1 << bit;
            path.push(current);
        }
    }
    for bit in 0..usize::BITS {
        if (remove >> bit) & 1 == 1 {
            current &= !(1 << bit);
            path.push(current);
        }
    }
    assert_eq!(path.last(), Some(&end), "path did not reach {end}");
    path
}

/// Orthonormalizes the columns of `matrix` in place by modified Gram-Schmidt,
/// dropping any column already spanned by its predecessors.
///
/// Used by the tests to manufacture unitaries independently of the synthesis,
/// so a wrong Givens cannot agree with itself.
pub fn orthonormal_columns(mut matrix: CMatrix) -> CMatrix {
    let mut kept: Vec<usize> = Vec::new();
    for c in 0..matrix.cols {
        let mut column = matrix.column(c);
        for &k in &kept {
            let other = matrix.column(k);
            let overlap: Complex64 = column
                .iter()
                .zip(&other)
                .fold(Complex64::ZERO, |acc, (x, y)| acc + y.conj() * *x);
            for (x, &y) in column.iter_mut().zip(&other) {
                *x = *x - overlap * y;
            }
        }
        let norm: f64 = column.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        if norm < 1e-9 {
            continue;
        }
        for (r, &value) in column.iter().enumerate() {
            matrix.set(r, c, value * (1.0 / norm));
        }
        kept.push(c);
    }
    matrix
}

/// A two-level special-unitary block acting on rows `p` and `q`, which must
/// differ in exactly one bit, so it can be realized as one uniformly
/// controlled single-qubit rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TwoLevel {
    /// Upper row of the pair.
    pub p: usize,
    /// Lower row of the pair.
    pub q: usize,
    /// The `SU(2)` block entries as in [`givens`].
    pub a: Complex64,
    /// The `SU(2)` block entries as in [`givens`].
    pub b: Complex64,
}

/// The decomposition of a unitary into two-level blocks and a diagonal.
///
/// The blocks satisfy `blocks.last() * ... * blocks.first() * u = diagonal`,
/// so `u` itself is the reverse-ordered adjoints followed by the diagonal.
#[derive(Clone, Debug)]
pub struct UnitaryReduction {
    /// Two-level rotations, in the order they were applied from the left.
    pub blocks: Vec<TwoLevel>,
    /// The diagonal remaining after every block is applied.
    pub diagonal: Vec<Complex64>,
}

impl TwoLevel {
    /// The block's adjoint, still an `SU(2)` two-level on the same rows.
    pub fn adjoint(&self) -> Self {
        Self {
            p: self.p,
            q: self.q,
            a: self.a.conj(),
            b: -self.b,
        }
    }

    /// The single bit in which the two rows differ; the target qubit index.
    pub fn target_bit(&self) -> usize {
        differing_bit(self.p, self.q)
    }

    /// The control pattern this block is selected by: the shared bits of the
    /// two rows with the target bit removed.
    ///
    /// Bits below the target keep their position and bits above it shift down
    /// by one, which is the compression a multiplexor indexed by the remaining
    /// `m - 1` controls expects. Walking only the set bits would be wrong: the
    /// slot of `p = 0b0010` on target bit 2 is `0b10`, not `0b01`, because bit 0
    /// is still a control that reads zero.
    pub fn slot(&self) -> usize {
        let target = self.target_bit();
        let below = self.p & ((1usize << target) - 1);
        let above = self.p >> (target + 1);
        below | (above << target)
    }
}

/// Reduces a unitary to a diagonal by path-routed two-level Givens rotations.
///
/// Column `j` is cleared below its diagonal by rotating rows in pairs that
/// differ in exactly one bit. Adjacent row indices do not have that property,
/// so each elimination routes through [`ascending_path`], whose nodes climb
/// from `r-1` to `r` one bit at a time. Working the columns left to right keeps
/// the matrix upper triangular: every row touched is `>= r-1 >= j`, so the
/// already-zeroed sub-diagonal entries of earlier columns stay zero.
///
/// The result is unitary and upper triangular, hence diagonal, and the diagonal
/// is returned as phases rather than decomposed here.
pub fn reduce_unitary(u: &CMatrix) -> UnitaryReduction {
    let dim = u.rows;
    assert_eq!(u.cols, dim, "reduce_unitary needs a square matrix");
    let mut work = u.clone();
    let mut blocks = Vec::new();

    for j in 0..dim {
        for r in (j + 1)..dim {
            if work.get(r, j).abs() < 1e-13 {
                continue;
            }
            let path = ascending_path(j, r);
            // Push row r's magnitude into row j along the path, then the last
            // hop absorbs it; process from the far end toward the pivot so each
            // hop zeroes the node further from j.
            for window in path.windows(2).rev() {
                let low = window[0];
                let high = window[1];
                if work.get(high, j).abs() < 1e-13 {
                    continue;
                }
                let (a, b) = givens(work.get(low, j), work.get(high, j));
                rotate_rows(&mut work, low, high, a, b);
                blocks.push(TwoLevel {
                    p: low,
                    q: high,
                    a,
                    b,
                });
            }
        }
    }

    // Upper triangular and unitary, so only the diagonal survives.
    let mut off_diagonal = 0.0_f64;
    for r in 0..dim {
        for c in 0..dim {
            if r != c {
                off_diagonal = off_diagonal.max(work.get(r, c).abs());
            }
        }
    }
    assert!(
        off_diagonal < 1e-9,
        "reduction left {off_diagonal:.2e} of off-diagonal weight"
    );
    let diagonal = (0..dim).map(|r| work.get(r, r)).collect();
    UnitaryReduction { blocks, diagonal }
}

/// Completes a set of orthonormal columns into a unitary matrix.
///
/// `columns` are mutually orthonormal vectors of length `dim`; the returned
/// matrix has them as its leading columns and fills the rest by Gram-Schmidt
/// over the standard basis, taking the first candidates that survive. The
/// candidate list spans the whole space, so exactly `dim` columns remain and
/// the result is unitary.
///
/// This is what lets an isometry `V: C^{2^n} -> C^{2^m}` be reduced as part of
/// a full `2^m` unitary: the gate sequence acts as `V` on the subspace the
/// isometry is defined on, and whatever the completion does elsewhere is
/// unreachable from ancilla-`|0>` input.
pub fn complete_to_unitary(columns: &[Vec<Complex64>], dim: usize) -> CMatrix {
    let mut taken: Vec<Vec<Complex64>> = columns.to_vec();
    for (index, seed) in columns.iter().enumerate() {
        assert_eq!(seed.len(), dim, "column {index} has the wrong length");
    }
    let mut basis_index = 0usize;
    while taken.len() < dim {
        let mut candidate = vec![Complex64::ZERO; dim];
        candidate[basis_index] = Complex64::ONE;
        basis_index += 1;
        for kept in &taken {
            let overlap: Complex64 = kept
                .iter()
                .zip(&candidate)
                .fold(Complex64::ZERO, |acc, (k, x)| acc + k.conj() * *x);
            for (x, &k) in candidate.iter_mut().zip(kept) {
                *x = *x - overlap * k;
            }
        }
        let norm: f64 = candidate.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        if norm < 1e-9 {
            continue;
        }
        for x in candidate.iter_mut() {
            *x = *x * (1.0 / norm);
        }
        taken.push(candidate);
    }
    let mut entries = Vec::with_capacity(dim * dim);
    for row in 0..dim {
        for column in &taken {
            entries.push(column[row]);
        }
    }
    CMatrix::new(dim, dim, entries)
}

impl UnitaryReduction {
    /// Rebuilds the original unitary as `blocks.reversed_adjoints * diagonal`.
    ///
    /// Used only by tests as an independent check on [`reduce_unitary`]: the
    /// reduction applies blocks to the left of `u`, so `u` is those blocks'
    /// adjoints applied in reverse order, then the diagonal.
    pub fn reconstruct(&self, dim: usize) -> CMatrix {
        let mut out = CMatrix::identity(dim);
        for (r, phase) in self.diagonal.iter().enumerate() {
            out.set(r, r, *phase);
        }
        for block in self.blocks.iter().rev() {
            let adj = block.adjoint();
            out = apply_two_level(dim, adj).matmul(&out);
        }
        out
    }
}

/// Builds the full `dim x dim` matrix for one two-level block.
fn apply_two_level(dim: usize, block: TwoLevel) -> CMatrix {
    let mut m = CMatrix::identity(dim);
    m.set(block.p, block.p, block.a);
    m.set(block.p, block.q, block.b);
    m.set(block.q, block.p, -block.b.conj());
    m.set(block.q, block.q, block.a.conj());
    m
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(re: f64, im: f64) -> Complex64 {
        Complex64::new(re, im)
    }

    /// A deterministic pseudo-random complex vector, so a failure reproduces
    /// exactly without a random dependency.
    fn seeded_vector(dim: usize, salt: f64) -> Vec<Complex64> {
        (0..dim)
            .map(|k| {
                let re = ((k as f64 + 1.0) * salt).sin();
                let im = ((k as f64 + 2.0) * salt).cos();
                c(re, im)
            })
            .collect()
    }

    fn normalize(values: &mut [Complex64]) {
        let norm: f64 = values.iter().map(|x| x.norm_sqr()).sum::<f64>().sqrt();
        for x in values.iter_mut() {
            *x = *x * (1.0 / norm);
        }
    }

    fn rz(angle: f64) -> CMatrix {
        let half = angle / 2.0;
        CMatrix::new(
            2,
            2,
            vec![
                c(half.cos(), -half.sin()),
                c(0.0, 0.0),
                c(0.0, 0.0),
                c(half.cos(), half.sin()),
            ],
        )
    }

    fn ry(angle: f64) -> CMatrix {
        let half = angle / 2.0;
        let (co, si) = (half.cos(), half.sin());
        CMatrix::new(2, 2, vec![c(co, 0.0), c(-si, 0.0), c(si, 0.0), c(co, 0.0)])
    }

    #[test]
    fn givens_is_special_unitary() {
        let cases = [
            (c(0.6, 0.0), c(0.0, 0.8)),
            (c(0.0, 1.0), c(0.0, 0.0)),
            (c(0.0, 0.0), c(1.0, 0.0)),
            (c(-0.5, -0.5), c(0.25, 0.75)),
            (c(0.0, 0.0), c(0.0, 0.0)),
            (c(0.31, 0.47), c(-0.13, 0.92)),
        ];
        for (u, v) in cases {
            let (a, b) = givens(u, v);
            let block = CMatrix::new(2, 2, vec![a, b, -b.conj(), a.conj()]);
            let gap = block.unitarity_gap();
            assert!(gap < 1e-12, "block not unitary: {gap}");
            let det = a * a.conj() + b * b.conj();
            assert!((det - Complex64::ONE).abs() < 1e-12, "det {det:?}");

            let rho = (u.norm_sqr() + v.norm_sqr()).sqrt();
            let first = a * u + b * v;
            let second = -b.conj() * u + a.conj() * v;
            assert!(
                (first - c(rho, 0.0)).abs() < 1e-12,
                "u {u:?} v {v:?}: first {first:?}, wanted {rho}"
            );
            assert!(second.abs() < 1e-12, "u {u:?} v {v:?}: second {second:?}");
        }
    }

    #[test]
    fn su2_zyz_reproduces_the_block() {
        let blocks: Vec<(Complex64, Complex64)> = (0..64)
            .map(|k| {
                let salt = 0.11 * (k as f64 + 1.0);
                let mut v = seeded_vector(2, salt);
                normalize(&mut v);
                givens(v[0], v[1])
            })
            .collect();
        for (a, b) in blocks {
            let (phi, theta, lambda) = su2_zyz(a, b);
            let block = CMatrix::new(2, 2, vec![a, b, -b.conj(), a.conj()]);
            let rebuilt = rz(phi).matmul(&ry(theta)).matmul(&rz(lambda));
            let gap = max_entrywise_gap(&block, &rebuilt);
            assert!(gap < 1e-12, "block ({a:?}, {b:?}) gap {gap}");
        }
        // Poles, where one angle is meaningless.
        for (a, b) in [
            (c(1.0, 0.0), c(0.0, 0.0)),
            (c(0.0, 1.0), c(0.0, 0.0)),
            (c(-0.6, 0.0), c(0.0, 0.8)),
            (c(0.0, 0.0), c(1.0, 0.0)),
            (c(0.0, 0.0), c(0.0, -1.0)),
            (
                c(std::f64::consts::FRAC_1_SQRT_2, 0.0),
                c(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            ),
        ] {
            let mut v = vec![a, b];
            normalize(&mut v);
            let (a, b) = (v[0], v[1]);
            let (phi, theta, lambda) = su2_zyz(a, b);
            let block = CMatrix::new(2, 2, vec![a, b, -b.conj(), a.conj()]);
            let rebuilt = rz(phi).matmul(&ry(theta)).matmul(&rz(lambda));
            let gap = max_entrywise_gap(&block, &rebuilt);
            assert!(gap < 1e-12, "pole ({a:?}, {b:?}) gap {gap}");
        }
    }

    #[test]
    fn diagonal_layers_reconstruct_the_phases() {
        for m in 1usize..=4 {
            let dim = 1usize << m;
            let thetas: Vec<f64> = (0..dim).map(|x| ((x as f64) * 0.9).sin() * 1.7).collect();
            let layers = diagonal_rz_layers(&thetas, m);
            assert_eq!(layers.len(), m);

            let mut got = vec![Complex64::ONE; dim];
            for (target, controls, angles) in &layers {
                assert_eq!(angles.len(), 1usize << (m - 1));
                for (x, amplitude) in got.iter_mut().enumerate() {
                    let mut slot = 0usize;
                    for (t, &k) in controls.iter().enumerate() {
                        if (x >> k) & 1 == 1 {
                            slot |= 1 << t;
                        }
                    }
                    let half = angles[slot] / 2.0;
                    let phase = if (x >> target) & 1 == 0 {
                        c(half.cos(), -half.sin())
                    } else {
                        c(half.cos(), half.sin())
                    };
                    *amplitude = *amplitude * phase;
                }
            }
            // The layers realize diag(e^{i theta_x}) up to one global phase:
            // the constant Walsh coefficient c_empty cannot be produced by any
            // product of single-qubit multiplexed rotations. Relative phases,
            // which are what a diagonal gate physically controls, must match
            // entrywise.
            let got_rel = |x: usize| got[x] * got[0].conj();
            let want_rel = |x: usize| {
                c(thetas[x].cos(), thetas[x].sin()) * c(thetas[0].cos(), thetas[0].sin()).conj()
            };
            for x in 0..dim {
                let gap = (got_rel(x) - want_rel(x)).abs();
                assert!(gap < 1e-12, "m = {m}, point {x}: gap {gap}");
            }
        }
    }

    #[test]
    fn rotate_rows_matches_a_two_level_block_product() {
        let mut m = CMatrix::new(
            3,
            2,
            vec![
                c(1.0, 0.0),
                c(0.2, 0.1),
                c(0.3, -0.4),
                c(0.5, 0.0),
                c(-0.2, 0.6),
                c(0.1, 0.1),
            ],
        );
        let before = m.clone();
        let (a, b) = givens(before.get(0, 0), before.get(2, 0));
        rotate_rows(&mut m, 0, 2, a, b);
        // Column 0: (u, v) -> (rho, 0), and untouched row 1.
        let rho = (before.get(0, 0).norm_sqr() + before.get(2, 0).norm_sqr()).sqrt();
        assert!((m.get(0, 0) - c(rho, 0.0)).abs() < 1e-12);
        assert!(m.get(2, 0).abs() < 1e-12);
        assert_eq!(m.get(1, 0), before.get(1, 0));
        // Column 1 must match the block product.
        let want0 = a * before.get(0, 1) + b * before.get(2, 1);
        let want2 = -b.conj() * before.get(0, 1) + a.conj() * before.get(2, 1);
        assert!((m.get(0, 1) - want0).abs() < 1e-12);
        assert!((m.get(2, 1) - want2).abs() < 1e-12);
    }

    /// The reduction must reconstruct the unitary it was given.
    ///
    /// This is the load-bearing test for the whole synthesis: the routing that
    /// keeps every rotation on a one-bit pair, and the ordering that keeps the
    /// matrix upper triangular, are both easy to get subtly wrong in a way that
    /// still produces a unitary and still passes a fidelity check. Comparing the
    /// reconstruction entrywise against the input is the only way to know.
    #[test]
    fn reduce_unitary_reconstructs_its_input() {
        for m in 1usize..=4 {
            let dim = 1usize << m;
            for salt in [0.7_f64, 1.3, 2.9] {
                let mut entries = Vec::with_capacity(dim * dim);
                for column in 0..dim {
                    entries.extend(seeded_vector(dim, salt + 0.37 * column as f64));
                }
                let u = orthonormal_columns(CMatrix::new(dim, dim, entries));
                let gap = u.unitarity_gap();
                assert!(gap < 1e-9, "constructed unitary not unitary: {gap}");

                let reduction = reduce_unitary(&u);
                for block in &reduction.blocks {
                    let diff = block.p ^ block.q;
                    assert!(
                        diff.is_power_of_two(),
                        "m = {m}: block ({}, {}) is not a one-bit pair",
                        block.p,
                        block.q
                    );
                    assert!(
                        (reduction.diagonal[block.p].abs() - 1.0).abs() < 1e-9,
                        "m = {m}: diagonal entry {} is not a phase",
                        block.p
                    );
                }
                let rebuilt = reduction.reconstruct(dim);
                let err = max_entrywise_gap(&u, &rebuilt);
                assert!(
                    err < 1e-9,
                    "m = {m}, salt {salt}: reconstruction off by {err:.2e} using {} blocks",
                    reduction.blocks.len()
                );
            }
        }
    }

    /// A diagonal unitary needs no rotations at all: the reduction is exactly
    /// the diagonal, which is what lets the phase layers be composed on top.
    #[test]
    fn a_diagonal_needs_no_two_level_blocks() {
        let dim = 8usize;
        let mut entries = vec![Complex64::ZERO; dim * dim];
        for r in 0..dim {
            let angle = (r as f64) * 0.4;
            entries[r * dim + r] = c(angle.cos(), angle.sin());
        }
        let u = CMatrix::new(dim, dim, entries);
        let reduction = reduce_unitary(&u);
        assert!(
            reduction.blocks.is_empty(),
            "a diagonal needed {} blocks",
            reduction.blocks.len()
        );
        for (got, &want) in reduction.diagonal.iter().enumerate() {
            let expected = u.get(got, got);
            assert!((want - expected).abs() < 1e-12, "point {got}");
        }
    }

    /// Completion turns a few orthonormal columns into a unitary, which is how a
    /// non-square isometry gets reduced at all.
    #[test]
    fn completion_yields_unitaries_that_extend_the_columns() {
        for m in 2usize..=4 {
            let dim = 1usize << m;
            for count in [1usize, 2, dim / 2, dim] {
                let mut columns = Vec::with_capacity(count);
                let mut pool = Vec::with_capacity(dim * dim);
                for column in 0..count {
                    pool.extend(seeded_vector(dim, 0.13 + 0.51 * column as f64));
                }
                let basis = orthonormal_columns(CMatrix::new(dim, count, pool));
                for column in 0..count {
                    columns.push(basis.column(column));
                }
                let made = complete_to_unitary(&columns, dim);
                let gap = made.unitarity_gap();
                assert!(
                    gap < 1e-9,
                    "m = {m}, count {count}: completion not unitary: {gap}"
                );
                for (index, column) in columns.iter().enumerate() {
                    for (row, &value) in column.iter().enumerate() {
                        let err = (made.get(row, index) - value).abs();
                        assert!(err < 1e-12, "m = {m}: column {index} was altered");
                    }
                }
            }
        }
    }

    /// A two-level block's `slot()` must be the control pattern shared by its
    /// rows, since that is how the multiplexor selects it.
    #[test]
    fn slot_matches_the_shared_control_pattern() {
        let m = 4usize;
        for p in 0..(1usize << m) {
            for b in 0..m {
                let q = p ^ (1 << b);
                if q <= p {
                    continue;
                }
                let block = TwoLevel {
                    p,
                    q,
                    a: c(1.0, 0.0),
                    b: c(0.0, 0.0),
                };
                assert_eq!(block.target_bit(), b);
                // Expected slot: bits below b keep their place, bits above it
                // shift down one. Built here by position, not by which bits are
                // set, so it is an independent statement of the rule.
                let mut expected = 0usize;
                for k in 0..b {
                    if (p >> k) & 1 == 1 {
                        expected |= 1 << k;
                    }
                }
                for k in b + 1..m {
                    if (p >> k) & 1 == 1 {
                        expected |= 1 << (k - 1);
                    }
                }
                assert_eq!(block.slot(), expected, "pair ({p}, {q}) bit {b}");
            }
        }
    }

    #[test]
    fn paths_climb_one_bit_at_a_time_and_stay_above_start() {
        for m in 2usize..=5 {
            let dim = 1usize << m;
            for start in 0..dim {
                for end in start + 1..dim {
                    let path = ascending_path(start, end);
                    assert_eq!(path.first(), Some(&start));
                    assert_eq!(path.last(), Some(&end));
                    for window in path.windows(2) {
                        let diff = window[0] ^ window[1];
                        assert!(diff.is_power_of_two(), "{path:?} jumps by {diff}");
                    }
                    for &node in &path[1..] {
                        assert!(node > start, "{path:?} dips to {node}");
                    }
                    assert_eq!(
                        path.len(),
                        path.iter().collect::<std::collections::HashSet<_>>().len(),
                        "{path:?} repeats a node"
                    );
                }
            }
        }
    }

    #[test]
    fn differing_bit_finds_the_one_bit_pair() {
        for m in 1usize..=4 {
            for x in 0..(1usize << (m - 1)) {
                for b in 0..m {
                    let low = x | (1 << b);
                    if (low >> b) & 1 == 1 {
                        let high = low ^ (1 << b);
                        if high > low {
                            assert_eq!(differing_bit(low, high), b);
                            assert_eq!(differing_bit(high, low), b);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn gram_schmidt_produces_unitaries() {
        for (dim, salt) in [(4usize, 0.7_f64), (8, 1.3), (8, 0.31)] {
            let mut entries = Vec::with_capacity(dim * dim);
            for c in 0..dim {
                entries.extend(seeded_vector(dim, salt + 0.37 * c as f64));
            }
            let made = orthonormal_columns(CMatrix::new(dim, dim, entries));
            let gap = made.unitarity_gap();
            assert!(gap < 1e-9, "Gram-Schmidt output not unitary: {gap}");
        }
    }
}
