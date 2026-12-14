//! Coverage for the dimension-aware linear-algebra layer (`quantum` module).

use quantumforge::Complex64;
use quantumforge::quantum::{
    HilbertSpace, Ket, Observable, Operator, SparseKet, SparseObservable, SparseOperator,
};

fn one_qubit() -> HilbertSpace {
    HilbertSpace::qubits(1).expect("1-qubit space")
}

#[test]
fn hilbert_space_metadata_and_tensor() {
    let space = HilbertSpace::new(vec![2, 3]).expect("2x3 space");
    assert_eq!(space.dimension(), 6);
    assert_eq!(space.subsystem_dimensions(), &[2, 3]);

    let tensored = one_qubit().tensor(&one_qubit()).expect("tensor");
    assert_eq!(tensored.dimension(), 4);

    assert!(HilbertSpace::new(vec![]).is_err());
    assert!(HilbertSpace::new(vec![2, 0]).is_err());
}

#[test]
fn ket_normalisation_and_bra_accessors() {
    let space = one_qubit();
    let mut ket = Ket::new(
        space.clone(),
        vec![Complex64::new(2.0, 0.0), Complex64::ZERO],
    )
    .expect("ket");
    assert_eq!(ket.space().dimension(), 2);
    assert_eq!(ket.amplitudes().len(), 2);

    ket.normalize().expect("normalise");
    assert!((ket.norm_sqr() - 1.0).abs() < 1e-12);

    let bra = ket.bra();
    assert_eq!(bra.space().dimension(), 2);
    assert_eq!(bra.amplitudes().len(), 2);
}

#[test]
fn ket_operator_application_and_expectation() {
    let space = one_qubit();
    let ket = Ket::basis(space.clone(), 0).expect("|0>");
    let x = Operator::pauli_x();
    let flipped = ket.apply(&x).expect("X|0>");
    assert!((flipped.amplitudes()[1].re - 1.0).abs() < 1e-12);

    let observable = Observable::new(Operator::pauli_z(), 1e-9).expect("Z observable");
    let value = ket.expectation(&observable).expect("expectation");
    assert!((value.re - 1.0).abs() < 1e-12);
}

#[test]
fn operator_trace_and_tensor() {
    let identity = Operator::identity(one_qubit());
    assert!((identity.trace().expect("trace").re - 2.0).abs() < 1e-12);

    let doubled = Operator::hadamard()
        .tensor(&Operator::pauli_z())
        .expect("tensor");
    assert_eq!(doubled.input_space().dimension(), 4);
    assert_eq!(doubled.output_space().dimension(), 4);
    assert_eq!(doubled.entries().len(), 16);
}

#[test]
fn sparse_operator_round_trip() {
    let dense = Operator::pauli_z();
    let sparse = SparseOperator::from_dense(&dense, 1e-12).expect("from_dense");

    assert_eq!(sparse.input_space().dimension(), 2);
    assert_eq!(sparse.output_space().dimension(), 2);
    assert_eq!(sparse.column_indices().len(), sparse.values().len());
    assert!(sparse.nonzero_count() >= 2);

    let back = sparse.to_dense().expect("to_dense");
    assert_eq!(back.entries().len(), 4);

    let observable = SparseObservable::new(sparse, 1e-12).expect("observable");
    let ket = Ket::basis(one_qubit(), 0).expect("|0>");
    let value = observable.expectation_ket(&ket).expect("expectation");
    assert!((value.re - 1.0).abs() < 1e-12);
}

#[test]
fn sparse_ket_normalisation_and_expectation_path() {
    let dense = Ket::basis(one_qubit(), 1).expect("|1>");
    let mut sparse = SparseKet::from_ket(&dense);
    assert_eq!(sparse.nonzero_count(), 1);
    sparse.normalize().expect("normalise");
    assert!((sparse.norm_sqr() - 1.0).abs() < 1e-12);
    assert_eq!(sparse.space().dimension(), 2);

    let restored = sparse.to_ket().expect("to_ket");
    assert_eq!(restored.amplitudes().len(), 2);
}
