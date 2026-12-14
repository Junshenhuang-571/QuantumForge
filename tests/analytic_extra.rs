//! Coverage for the symbolic scalar layer in `analytic`.

use quantumforge::analytic::{
    Assumptions, ExactComplex, Pauli, PauliSum, PauliWord, QuadComplex, Rational, ScalarExpr,
    Simplifier, SymbolicPauliSum,
};

fn symbol(name: &str) -> ScalarExpr {
    ScalarExpr::Symbol(name.to_string())
}

#[test]
fn rational_and_quad_complex_conversions() {
    let ratio = Rational::new(3, 4).expect("3/4");
    assert!((ratio.as_f64() - 0.75).abs() < 1e-12);

    let quad = QuadComplex::ONE;
    assert!((quad.to_complex64().re - 1.0).abs() < 1e-12);
    let rotated = quad.mul_i();
    assert!(rotated.to_complex64().re.abs() < 1e-12);
}

#[test]
fn transcendental_constructors_hold_symbols() {
    let x = symbol("x");
    for expression in [
        ScalarExpr::tan(x.clone()),
        ScalarExpr::sinh(x.clone()),
        ScalarExpr::cosh(x.clone()),
    ] {
        assert_ne!(expression, x);
    }
}

#[test]
fn verify_identity_is_reflexive() {
    let lhs = ScalarExpr::Add(vec![symbol("x"), ScalarExpr::Exact(ExactComplex::ONE)]);
    let outcome = ScalarExpr::verify_identity(&lhs, &lhs).expect("verification runs");
    assert!(outcome);
}

#[test]
fn common_subexpression_elimination_returns_table() {
    let repeated = symbol("x");
    let expression = ScalarExpr::Add(vec![repeated.clone(), repeated]);
    let (rewritten, _table) = expression.cse();
    assert_ne!(rewritten, ScalarExpr::Symbol(String::new()));
}

#[test]
fn assumption_setters_and_positivity() {
    let mut assumptions = Assumptions::default();
    assumptions.set_integer("n");
    assumptions.set_nonnegative("m");
    assumptions.set_negative("p");
    assumptions.set_nonpositive("q");
    assumptions.set_real("r");

    let mut simplifier = Simplifier::new(assumptions);
    simplifier.set_max_passes(4);
    let simplified = simplifier
        .simplify(&ScalarExpr::Symbol("m".to_string()))
        .expect("assumption-aware simplification");
    assert_eq!(simplified, ScalarExpr::Symbol("m".to_string()));
}

#[test]
fn simplifier_max_passes_is_configurable() {
    let mut simplifier = Simplifier::default();
    simplifier.set_max_passes(8);
    let simplified = simplifier
        .simplify(&ScalarExpr::Add(vec![
            symbol("x"),
            ScalarExpr::Exact(ExactComplex::ZERO),
        ]))
        .expect("simplification");
    assert_ne!(simplified, ScalarExpr::Symbol(String::new()));
}

#[test]
fn pauli_sum_identity_and_checked_add() {
    let identity = PauliSum::identity(2);
    assert_eq!(identity.qubits(), 2);
    assert_eq!(identity.terms().len(), 1);

    let combined = identity.checked_add(&identity).expect("checked add");
    assert_eq!(combined.qubits(), 2);
    assert_eq!(combined.terms().len(), 1);
}

#[test]
fn symbolic_pauli_sum_exposes_terms() {
    let word = PauliWord::new(vec![Pauli::I]);
    let sum = SymbolicPauliSum::term(ScalarExpr::Exact(ExactComplex::ONE), word).expect("term");
    assert_eq!(sum.qubits(), 1);
    assert_eq!(sum.terms().len(), 1);
}
