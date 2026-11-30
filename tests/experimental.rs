//! Keeps the experimental namespace visible to the module-coverage gate.

#[test]
fn experimental_namespace_declares_its_status() {
    assert_eq!(
        quantumforge::experimental::STATUS,
        "unsupported experimental interfaces"
    );
}
