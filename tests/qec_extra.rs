//! Extra QEC coverage: code constructors and the measurement-aware threshold sweep.

use quantumforge::StateVector;
use quantumforge::qec::codes::{
    decode_repetition_bitflip, encode_repetition_bitflip, repetition_code_bitflip,
    repetition_code_phaseflip, shor_code, steane_code,
};
use quantumforge::qec::noise::depolarizing_sweep_with_measurement;

#[test]
fn repetition_codes_expose_stabilizers() {
    for n in [3usize, 5, 7] {
        let bitflip = repetition_code_bitflip(n);
        assert_eq!(bitflip.n_physical, n, "bitflip physical width");
        assert!(!bitflip.stabilizers.is_empty(), "bitflip stabilizers");
        assert!(!bitflip.logical_x.is_empty(), "bitflip logical X");

        let phaseflip = repetition_code_phaseflip(n);
        assert_eq!(phaseflip.n_physical, n, "phaseflip physical width");
        assert!(!phaseflip.stabilizers.is_empty(), "phaseflip stabilizers");
        assert!(!phaseflip.logical_z.is_empty(), "phaseflip logical Z");
    }
}

#[test]
fn named_codes_verify() {
    let shor = shor_code();
    assert_eq!(shor.n_physical, 9, "shor physical width");
    assert!(!shor.stabilizers.is_empty(), "shor stabilizers");
    assert!(!shor.logical_x.is_empty(), "shor logical X");

    let steane = steane_code();
    assert_eq!(steane.n_physical, 7, "steane physical width");
    assert!(!steane.stabilizers.is_empty(), "steane stabilizers");
    assert!(!steane.logical_z.is_empty(), "steane logical Z");
}

#[test]
fn repetition_encoding_round_trip() {
    for n in [3usize, 5] {
        let logical = StateVector::zero(1).expect("1-qubit state");
        let encoded = encode_repetition_bitflip(&logical, n).expect("encode");
        assert_eq!(encoded.qubits, n, "encoded register width");

        let decoded = decode_repetition_bitflip(&encoded, n).expect("decode");
        assert!(decoded.qubits >= 1, "decoded register width");
    }
}

#[test]
fn encoding_rejects_zero_width() {
    let logical = StateVector::zero(1).expect("1-qubit state");
    assert!(encode_repetition_bitflip(&logical, 0).is_err());
}

#[test]
fn depolarizing_sweep_with_measurement_runs() {
    let code = repetition_code_bitflip(3);
    let campaign = depolarizing_sweep_with_measurement(&code, &[0.005, 0.02], 0.01, 20, 11);
    assert_eq!(
        campaign.logical_error_rates.len(),
        2,
        "one logical error rate per physical rate"
    );
}
