//! Exact matrix checks for the field-theoretic gates and their QASM extension.

use quantumforge::field_gates::{
    PauliAxis, bogoliubov_decomposition, hopping_decomposition, pairing_decomposition,
    pauli_rotation_decomposition,
};
use quantumforge::optimizer::verify_unitary_equivalent;
use quantumforge::{Circuit, Gate, StateVector};

#[derive(Clone, Copy, Debug)]
struct C {
    re: f64,
    im: f64,
}

impl C {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn add(self, other: Self) -> Self {
        Self::new(self.re + other.re, self.im + other.im)
    }
    fn mul(self, other: Self) -> Self {
        Self::new(
            self.re * other.re - self.im * other.im,
            self.re * other.im + self.im * other.re,
        )
    }
    fn scale(self, factor: f64) -> Self {
        Self::new(self.re * factor, self.im * factor)
    }
    fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
    fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }
}

type Mat = Vec<Vec<C>>;

fn identity(dim: usize) -> Mat {
    (0..dim)
        .map(|row| {
            (0..dim)
                .map(|col| {
                    if row == col {
                        C::new(1.0, 0.0)
                    } else {
                        C::new(0.0, 0.0)
                    }
                })
                .collect()
        })
        .collect()
}

/// Kronecker product with `high` as the more-significant factor.
fn kron(high: &Mat, low: &Mat) -> Mat {
    let (hr, hc) = (high.len(), high[0].len());
    let (lr, lc) = (low.len(), low[0].len());
    let mut out = vec![vec![C::new(0.0, 0.0); hc * lc]; hr * lr];
    for hi in 0..hr {
        for hj in 0..hc {
            for li in 0..lr {
                for lj in 0..lc {
                    out[hi * lr + li][hj * lc + lj] = high[hi][hj].mul(low[li][lj]);
                }
            }
        }
    }
    out
}

fn mat_mul(a: &Mat, b: &Mat) -> Mat {
    let dim = a.len();
    let mut out = vec![vec![C::new(0.0, 0.0); dim]; dim];
    for i in 0..dim {
        for j in 0..dim {
            let mut sum = C::new(0.0, 0.0);
            for k in 0..dim {
                sum = sum.add(a[i][k].mul(b[k][j]));
            }
            out[i][j] = sum;
        }
    }
    out
}

fn pauli(axis: PauliAxis) -> Mat {
    match axis {
        PauliAxis::X => vec![
            vec![C::new(0.0, 0.0), C::new(1.0, 0.0)],
            vec![C::new(1.0, 0.0), C::new(0.0, 0.0)],
        ],
        PauliAxis::Y => vec![
            vec![C::new(0.0, 0.0), C::new(0.0, -1.0)],
            vec![C::new(0.0, 1.0), C::new(0.0, 0.0)],
        ],
        PauliAxis::Z => vec![
            vec![C::new(1.0, 0.0), C::new(0.0, 0.0)],
            vec![C::new(0.0, 0.0), C::new(-1.0, 0.0)],
        ],
    }
}

/// `exp(-i theta/2 * P)` where `axes[q]` is the Pauli on qubit q (bit q).
fn rotation_matrix(theta: f64, axes: &[PauliAxis]) -> Mat {
    let dim = 1usize << axes.len();
    let mut generator = vec![vec![C::new(1.0, 0.0)]];
    for &axis in axes {
        generator = kron(&pauli(axis), &generator);
    }
    let cos = (theta / 2.0).cos();
    let sin = (theta / 2.0).sin();
    let mut out = identity(dim);
    for i in 0..dim {
        for j in 0..dim {
            let entry = generator[i][j];
            // -i * sin * entry = sin * (entry.im, -entry.re)
            let term = C::new(entry.im * sin, -entry.re * sin);
            let diag = if i == j { cos } else { 0.0 };
            out[i][j] = C::new(diag, 0.0).add(term);
        }
    }
    out
}

#[allow(clippy::needless_range_loop)]
fn assert_circuit_matches_matrix(circuit: &Circuit, qubits: usize, expected: &Mat) {
    let dim = 1usize << qubits;
    assert_eq!(expected.len(), dim);
    let mut max_error = 0.0f64;
    for basis in 0..dim {
        let mut state = StateVector::zero(qubits).unwrap();
        for qubit in 0..qubits {
            if (basis >> qubit) & 1 == 1 {
                state.apply(Gate::X, qubit).unwrap();
            }
        }
        let output = circuit.run(state).unwrap();
        let actual = output.amplitudes();
        let column: Vec<C> = (0..dim)
            .map(|row| C::new(expected[row][basis].re, expected[row][basis].im))
            .collect();
        let pivot = column
            .iter()
            .position(|amp| amp.abs() > 1e-9)
            .expect("unitary column has a nonzero entry");
        let reference = column[pivot];
        let phase = C::new(actual[pivot].re, actual[pivot].im)
            .mul(reference.conj())
            .scale(1.0 / (reference.abs() * reference.abs()));
        for (row, amp) in actual.iter().enumerate() {
            let predicted = phase.mul(column[row]);
            max_error = max_error.max((amp.re - predicted.re).abs());
            max_error = max_error.max((amp.im - predicted.im).abs());
        }
    }
    assert!(
        max_error < 1e-8,
        "circuit matrix mismatch: max amplitude error {max_error:e}"
    );
}

fn circuit_from(operations: Vec<quantumforge::CircuitOp>) -> Circuit {
    let mut circuit = Circuit::new();
    circuit.operations = operations;
    circuit
}

#[test]
fn pauli_rotation_matches_exponential_of_its_generator() {
    type RotationCase = (Vec<PauliAxis>, Vec<(PauliAxis, usize)>);
    let theta = 0.73;
    let cases: Vec<RotationCase> = vec![
        (vec![PauliAxis::Z], vec![(PauliAxis::Z, 0)]),
        (
            vec![PauliAxis::X, PauliAxis::Y],
            vec![(PauliAxis::X, 0), (PauliAxis::Y, 1)],
        ),
        (
            vec![PauliAxis::Y, PauliAxis::Z, PauliAxis::X],
            vec![(PauliAxis::Y, 0), (PauliAxis::Z, 1), (PauliAxis::X, 2)],
        ),
        (
            vec![PauliAxis::Z, PauliAxis::Z, PauliAxis::Z, PauliAxis::Z],
            vec![
                (PauliAxis::Z, 0),
                (PauliAxis::Z, 1),
                (PauliAxis::Z, 2),
                (PauliAxis::Z, 3),
            ],
        ),
    ];
    for (axes, factors) in cases {
        let operations = pauli_rotation_decomposition(theta, &factors).unwrap();
        let circuit = circuit_from(operations);
        let expected = rotation_matrix(theta, &axes);
        assert_circuit_matches_matrix(&circuit, axes.len(), &expected);
    }
}

#[test]
fn bogoliubov_hopping_and_pairing_match_two_generator_exponentials() {
    let theta = 0.61;
    let commute = |a: &Mat, b: &Mat| {
        let ab = mat_mul(a, b);
        let ba = mat_mul(b, a);
        for i in 0..ab.len() {
            for j in 0..ab.len() {
                let err = ab[i][j].add(ba[i][j].scale(-1.0)).abs();
                assert!(err < 1e-12, "generators do not commute");
            }
        }
    };

    let xx = rotation_matrix(theta, &[PauliAxis::X, PauliAxis::X]);
    let yy = rotation_matrix(theta, &[PauliAxis::Y, PauliAxis::Y]);
    let xy = rotation_matrix(theta, &[PauliAxis::X, PauliAxis::Y]);
    let yx = rotation_matrix(-theta, &[PauliAxis::Y, PauliAxis::X]);
    commute(&xx, &yy);
    commute(&xy, &yx);

    let hopping = circuit_from(hopping_decomposition(theta, 0, 1).unwrap());
    assert_circuit_matches_matrix(&hopping, 2, &mat_mul(&xx, &yy));

    let pairing = circuit_from(pairing_decomposition(theta, 0, 1).unwrap());
    let yy_negative = rotation_matrix(-theta, &[PauliAxis::Y, PauliAxis::Y]);
    assert_circuit_matches_matrix(&pairing, 2, &mat_mul(&xx, &yy_negative));

    let bogoliubov = circuit_from(bogoliubov_decomposition(theta, 0, 1).unwrap());
    assert_circuit_matches_matrix(&bogoliubov, 2, &mat_mul(&xy, &yx));

    // Swapping the two operands gives a different Bogoliubov gate.
    let swapped = circuit_from(bogoliubov_decomposition(theta, 1, 0).unwrap());
    let swapped_xy = rotation_matrix(theta, &[PauliAxis::Y, PauliAxis::X]);
    let swapped_yx = rotation_matrix(-theta, &[PauliAxis::X, PauliAxis::Y]);
    assert_circuit_matches_matrix(&swapped, 2, &mat_mul(&swapped_xy, &swapped_yx));
}

#[test]
fn builder_methods_append_exact_decompositions() {
    let mut circuit = Circuit::new();
    circuit.bogoliubov(0.3, 0, 1).unwrap();
    circuit.hopping(0.2, 1, 2).unwrap();
    circuit.pairing(0.4, 0, 2).unwrap();
    assert!(!circuit.operations().is_empty());
    // Every emitted gate is one of the native families used by the compiler.
    assert!(circuit.operations().iter().all(|op| matches!(
        op,
        quantumforge::CircuitOp::Cnot { .. } | quantumforge::CircuitOp::SingleQubit { .. }
    )));
    // A builder method rejects ill-formed operands.
    assert!(circuit.bogoliubov(0.3, 2, 2).is_err());
}

#[test]
fn qasm_extension_matches_builder_for_every_field_gate() {
    let qasm = "\
OPENQASM 2.0;
qreg q[3];
bogoliubov(0.4) q[0], q[1];
hopping(0.3) q[1], q[2];
pairing(0.2) q[0], q[2];
";
    let parsed = quantumforge::qasm::parse_qasm(qasm).expect("field gate QASM parses");

    let mut built = Circuit::new();
    built.bogoliubov(0.4, 0, 1).unwrap();
    built.hopping(0.3, 1, 2).unwrap();
    built.pairing(0.2, 0, 2).unwrap();

    let check =
        verify_unitary_equivalent(&parsed, &built, 3, 1e-10).expect("unitary check succeeds");
    assert!(check.equivalent, "QASM and builder disagree: {check:?}");
    assert_eq!(parsed.operations().len(), built.operations().len());
}

const PAIRWISE_SPELLINGS: &[&str] = &[
    "bogoliubov",
    "Bogoliubov",
    "BOGOLIUBOV",
    "hopping",
    "Hopping",
    "HOPPING",
    "pairing",
    "Pairing",
    "PAIRING",
];

fn qasm_source(body: &str) -> String {
    format!("OPENQASM 2.0;\nqreg q[6];\n{body}\n")
}

fn qubit_arguments(count: usize) -> String {
    (0..count)
        .map(|qubit| format!("q[{qubit}]"))
        .collect::<Vec<_>>()
        .join(", ")
}

fn gate_call(name: &str, theta: f64, count: usize) -> String {
    format!("{name}({theta}) {};", qubit_arguments(count))
}

fn parse_error(body: &str) -> String {
    match quantumforge::qasm::parse_qasm(&qasm_source(body)) {
        Ok(_) => panic!("expected rejection for: {body}"),
        Err(error) => error.to_string(),
    }
}

fn assert_arity_error(name: &str, theta: f64, count: usize, expected_phrase: &str) {
    let body = gate_call(name, theta, count);
    let message = parse_error(&body);
    assert!(
        message.contains(&format!("gate '{name}'")) && message.contains(expected_phrase),
        "unexpected error for `{body}`: {message}"
    );
}

#[test]
fn qasm_field_gate_aliases_parse_to_the_same_operations() {
    let groups: &[(&[&str], usize, f64)] = &[
        (&["bogoliubov", "Bogoliubov", "BOGOLIUBOV"], 2, 0.4),
        (&["hopping", "Hopping", "HOPPING"], 2, 0.3),
        (&["pairing", "Pairing", "PAIRING"], 2, 0.2),
    ];
    for &(spellings, arity, theta) in groups {
        let baseline =
            quantumforge::qasm::parse_qasm(&qasm_source(&gate_call(spellings[0], theta, arity)))
                .unwrap_or_else(|error| panic!("baseline {} failed: {error}", spellings[0]));
        for &spelling in &spellings[1..] {
            let parsed =
                quantumforge::qasm::parse_qasm(&qasm_source(&gate_call(spelling, theta, arity)))
                    .unwrap_or_else(|error| panic!("spelling {spelling} failed: {error}"));
            assert_eq!(
                parsed.operations(),
                baseline.operations(),
                "spelling {spelling} produced different operations"
            );
        }
    }
}

#[test]
fn qasm_pairwise_field_gates_reject_every_wrong_arity() {
    for &name in PAIRWISE_SPELLINGS {
        for count in [0, 1, 3, 4, 6] {
            assert_arity_error(name, 0.3, count, "expects 2 qubit argument(s)");
        }
        // The valid arity parses.
        let valid = gate_call(name, 0.3, 2);
        assert!(quantumforge::qasm::parse_qasm(&qasm_source(&valid)).is_ok());
        // A repeated qubit is still rejected at the valid arity.
        let repeated = format!("{name}(0.3) q[1], q[1];");
        let message = parse_error(&repeated);
        assert!(
            message.contains("requires distinct qubit arguments"),
            "unexpected error for `{repeated}`: {message}"
        );
    }
}

#[test]
fn qasm_field_gate_parameter_count_is_enforced_for_every_family() {
    for &name in PAIRWISE_SPELLINGS {
        let arity = 2;
        let missing = format!("{name} {};", qubit_arguments(arity));
        let message = parse_error(&missing);
        assert!(
            message.contains(&format!("gate '{name}'"))
                && message.contains("expects 1 parameter(s)"),
            "unexpected error for `{missing}`: {message}"
        );
        let extra = format!("{name}(0.1, 0.2) {};", qubit_arguments(arity));
        let message = parse_error(&extra);
        assert!(
            message.contains(&format!("gate '{name}'"))
                && message.contains("expects 1 parameter(s) but got 2"),
            "unexpected error for `{extra}`: {message}"
        );
    }
}

#[test]
fn compiler_optimizes_field_gate_programs_without_changing_the_unitary() {
    // The two hopping gates cancel. The optimizer must remove them and still
    // return a circuit equivalent to the unoptimized field-gate program.
    let source = "\
OPENQASM 2.0;
qreg q[3];
bogoliubov(0.4) q[0], q[1];
hopping(0.3) q[0], q[1];
hopping(-0.3) q[0], q[1];
";
    let unoptimized = quantumforge::compiler::compile_qasm2_with_options(
        source,
        quantumforge::compiler::CompileOptions::unoptimized(),
    )
    .unwrap();
    let optimized = quantumforge::compiler::compile_qasm2(source).unwrap();
    assert!(
        optimized.ir().operations().len() < unoptimized.ir().operations().len(),
        "optimizer should remove the canceling hopping pair"
    );
    let check = verify_unitary_equivalent(
        &unoptimized.ir().to_circuit(),
        &optimized.ir().to_circuit(),
        3,
        1e-9,
    )
    .unwrap();
    assert!(check.equivalent, "optimized field-gate program differs");
    assert!(
        matches!(optimized.optimization(), Some(stats) if stats.cancellations > 0 || stats.phase_polynomials > 0)
    );
}
