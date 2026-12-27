//! Tests for per-qubit and per-edge target calibration.
//!
//! The claim under test is narrow: attaching a fidelity snapshot changes which
//! placement the compiler picks and how success probability is scored, while
//! removing the snapshot restores the previous behavior exactly. Both halves
//! matter — a calibration path that also silently rewired the uncalibrated
//! default would regress every existing target.

use quantumforge::optimizer::CouplingMap;
use quantumforge::quantum_ir::QuantumIr;
use quantumforge::target::{
    EntanglerBasis, InitialPlacement, TargetAdaptiveConfig, TargetCalibration, TargetProfile,
    TargetValidationError, adaptive_optimize_for_target, lower_to_target,
};
use quantumforge::{Circuit, Gate};

/// A 4-qubit linear chain: edges (0,1), (1,2), (2,3).
fn linear_four() -> TargetProfile {
    TargetProfile::new(
        CouplingMap {
            num_qubits: 4,
            edges: vec![(0, 1), (1, 2), (2, 3)],
        },
        EntanglerBasis::Cnot,
    )
    .unwrap()
    .with_initial_placement(InitialPlacement::SwapCount)
}

/// A single entangling pair, which every candidate placement can serve with no
/// inserted SWAPs, so the only thing that separates placements is edge quality.
fn one_interaction() -> Circuit {
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.cnot(0, 1);
    circuit
}

/// Every adjacent physical pair costs zero SWAPs, so without calibration the
/// search has nothing to prefer and returns the identity placement.
#[test]
fn placement_without_calibration_keeps_the_swap_count_objective() {
    let circuit = one_interaction();
    let ir = QuantumIr::from_circuit(&circuit, 2, 0).unwrap();
    let lowered = lower_to_target(&ir, &linear_four()).unwrap();
    assert_eq!(
        lowered.logical_to_physical(),
        vec![0, 1],
        "uncalibrated SwapCount placement moved off the identity"
    );
    assert_eq!(lowered.routing_swaps(), 0);
}

/// With the (0,1) edge noisy, a placement that still needs no SWAPs but lands
/// on (1,2) must win: equal routing cost, lower expected error.
#[test]
fn placement_prefers_a_reliable_edge_over_a_noisy_one() {
    let calibrated = linear_four()
        .with_fidelities(
            vec![0.999, 0.999, 0.999, 0.999],
            vec![((0, 1), 0.50), ((1, 2), 0.995), ((2, 3), 0.990)],
        )
        .unwrap();
    let circuit = one_interaction();
    let ir = QuantumIr::from_circuit(&circuit, 2, 0).unwrap();
    let lowered = lower_to_target(&ir, &calibrated).unwrap();
    let placement = lowered.logical_to_physical();
    assert_eq!(
        lowered.routing_swaps(),
        0,
        "the fidelity-aware search inserted SWAPs it did not need"
    );
    assert_ne!(
        placement,
        vec![0, 1],
        "the interaction stayed on the deliberately noisy edge (0,1)"
    );
    assert!(
        calibrated
            .fidelities()
            .unwrap()
            .entangler_fidelity(placement[0], placement[1])
            > 0.9,
        "placement {placement:?} still sits on a low-fidelity edge"
    );
}

/// An edge the snapshot omits reports perfect fidelity, so partial calibration
/// degrades to the uncalibrated behavior instead of poisoning every pair.
#[test]
fn omitted_edges_report_unity() {
    let partial = linear_four()
        .with_fidelities(vec![1.0, 1.0, 1.0, 1.0], vec![((1, 2), 0.60)])
        .unwrap();
    let snapshot = partial.fidelities().unwrap();
    assert_eq!(snapshot.entangler_fidelity(1, 2), 0.60);
    assert_eq!(
        snapshot.entangler_fidelity(2, 1),
        0.60,
        "edge fidelity must be symmetric"
    );
    assert_eq!(snapshot.entangler_fidelity(0, 1), 1.0);
    assert_eq!(snapshot.entangler_entries().len(), 1);
}

/// Reversed edge order is the same physical edge and must be caught.
#[test]
fn reversed_duplicate_edges_are_rejected() {
    let error =
        linear_four().with_fidelities(vec![1.0, 1.0, 1.0, 1.0], vec![((1, 2), 0.9), ((2, 1), 0.8)]);
    assert!(matches!(
        error,
        Err(TargetValidationError::DuplicateFidelityEdge { .. })
    ));
}

/// Non-edges, wrong lengths and out-of-range fidelities each get their own
/// reason, so a malformed calibration file says what is wrong with it.
#[test]
fn calibration_validation_reports_the_specific_defect() {
    assert_eq!(
        linear_four()
            .with_fidelities(vec![1.0, 1.0], vec![])
            .unwrap_err(),
        TargetValidationError::FidelityVectorLength {
            provided: 2,
            expected: 4
        }
    );
    let absent = linear_four().with_fidelities(vec![1.0, 1.0, 1.0, 1.0], vec![((0, 3), 0.9)]);
    assert_eq!(
        absent.unwrap_err(),
        TargetValidationError::FidelityEdgeAbsent {
            first: 0,
            second: 3
        }
    );
    let out_of_range = linear_four().with_fidelities(vec![1.0, 1.4, 1.0, 1.0], vec![]);
    assert!(matches!(
        out_of_range,
        Err(TargetValidationError::FidelityOutOfRange { .. })
    ));
    // Zero is excluded: log(0) is not a finite error cost.
    assert!(matches!(
        linear_four().with_fidelities(vec![0.0, 1.0, 1.0, 1.0], vec![]),
        Err(TargetValidationError::FidelityOutOfRange { .. })
    ));
}

/// The snapshot must survive a JSON round trip, since the CLI reads targets
/// from a file.
#[test]
fn calibration_survives_a_json_round_trip() {
    let original = linear_four()
        .with_fidelities(
            vec![0.999, 0.998, 0.997, 0.996],
            vec![((0, 1), 0.99), ((1, 2), 0.95), ((2, 3), 0.90)],
        )
        .unwrap();
    let json = original.to_json().unwrap();
    assert!(
        json.contains("one_qubit_fidelities") && json.contains("entangler_fidelities"),
        "serialized target dropped the calibration: {json}"
    );
    let restored = TargetProfile::from_json(&json).unwrap();
    let left = original.fidelities().unwrap();
    let right = restored.fidelities().unwrap();
    assert_eq!(left.num_qubits(), right.num_qubits());
    for qubit in 0..4 {
        assert_eq!(
            left.single_qubit_fidelity(qubit),
            right.single_qubit_fidelity(qubit)
        );
    }
    for edge in [(0, 1), (1, 2), (2, 3)] {
        assert_eq!(
            left.entangler_fidelity(edge.0, edge.1),
            right.entangler_fidelity(edge.0, edge.1)
        );
    }
    // An identical placement must come out of the restored profile.
    let circuit = one_interaction();
    let ir = QuantumIr::from_circuit(&circuit, 2, 0).unwrap();
    assert_eq!(
        lower_to_target(&ir, &original)
            .unwrap()
            .logical_to_physical(),
        lower_to_target(&ir, &restored)
            .unwrap()
            .logical_to_physical()
    );
}

/// A profile without calibration keeps its old serialized shape.
#[test]
fn uncalibrated_targets_serialize_without_the_new_fields() {
    let json = linear_four().to_json().unwrap();
    assert!(
        !json.contains("one_qubit_fidelities"),
        "an uncalibrated target gained a field: {json}"
    );
    assert!(
        TargetProfile::from_json(&json)
            .unwrap()
            .fidelities()
            .is_none()
    );
}

/// A malformed calibration in a file is rejected at load, not silently clamped.
#[test]
fn loading_a_bad_calibration_fails() {
    let json = r#"{
        "num_qubits": 3,
        "edges": [[0,1],[1,2]],
        "native_entangler": "cx",
        "one_qubit_fidelities": [0.99, 0.99],
        "entangler_fidelities": []
    }"#;
    let error = TargetProfile::from_json(json).expect_err("short vector must fail");
    assert!(
        error.to_string().contains("fidelity vector"),
        "unexpected error: {error}"
    );

    let json = r#"{
        "num_qubits": 3,
        "edges": [[0,1],[1,2]],
        "native_entangler": "cx",
        "one_qubit_fidelities": [0.99, 0.99, 0.99],
        "entangler_fidelities": [{"edge": [0,2], "fidelity": 0.9}]
    }"#;
    let error = TargetProfile::from_json(json).expect_err("non-edge must fail");
    assert!(
        error.to_string().contains("not a coupling edge"),
        "unexpected error: {error}"
    );
}

/// Success probability must come from the snapshot when there is one: a noisy
/// edge lowers it below what the flat per-arity rates alone would report.
#[test]
fn success_probability_uses_the_snapshot() {
    let circuit = one_interaction();
    let config = || TargetAdaptiveConfig {
        calibration: TargetCalibration {
            one_qubit_duration: 0.0,
            two_qubit_duration: 0.0,
            one_qubit_error_rate: 0.0,
            two_qubit_error_rate: 0.0,
        },
        duration_model: quantumforge::target::TargetDurationModel::SerialSum,
        duration_weight: 0.0,
        ..TargetAdaptiveConfig::default()
    };

    // Flat rates are zero here, so without a snapshot every candidate is perfect.
    let optimistic = adaptive_optimize_for_target(&circuit, &linear_four(), &config()).unwrap();
    assert_eq!(optimistic.selected_success_probability, 1.0);
    assert_eq!(
        optimistic.duration_model,
        quantumforge::target::TargetDurationModel::SerialSum
    );

    // The snapshot then supplies the only error in the model.
    let noisy = linear_four()
        .with_fidelities(
            vec![0.999, 0.999, 0.999, 0.999],
            vec![((0, 1), 0.99), ((1, 2), 0.99), ((2, 3), 0.99)],
        )
        .unwrap();
    let scored = adaptive_optimize_for_target(&circuit, &noisy, &config()).unwrap();
    assert!(
        scored.selected_success_probability < 1.0,
        "the snapshot did not reach the probability model: {}",
        scored.selected_success_probability
    );
    // Two emitted operations meet the snapshot: the H on the physical qubit
    // hosting logical 0, and the entangler on the edge it landed on. The
    // lowered program places them on (0,1) because every edge is equally noisy,
    // so the product is one single-qubit fidelity times one entangler
    // fidelity — not two, which is why the flat per-arity count is not reused.
    let expected = 0.999 * 0.99;
    assert!(
        (scored.selected_success_probability - expected).abs() < 1e-12,
        "expected {expected}, got {}",
        scored.selected_success_probability
    );
}

/// Two targets differing only in entangler quality must rank differently, so
/// the probability responds to the snapshot rather than to gate counts alone.
#[test]
fn a_noisier_edge_scores_worse() {
    let circuit = one_interaction();
    let with_edges = |fidelity: f64| {
        linear_four()
            .with_fidelities(
                vec![1.0, 1.0, 1.0, 1.0],
                vec![((0, 1), fidelity), ((1, 2), fidelity), ((2, 3), fidelity)],
            )
            .unwrap()
    };
    let good = adaptive_optimize_for_target(&circuit, &with_edges(0.999), &Default::default())
        .unwrap()
        .selected_success_probability;
    let bad = adaptive_optimize_for_target(&circuit, &with_edges(0.90), &Default::default())
        .unwrap()
        .selected_success_probability;
    assert!(
        good > bad,
        "edge fidelity did not reach the probability: {good} vs {bad}"
    );
}

/// A floor the snapshot cannot clear must reject every candidate rather than
/// fall back to the flattering flat-rate estimate.
#[test]
fn a_success_floor_can_reject_a_noisy_target() {
    // Every edge is imperfect, so no placement reaches certainty, and the
    // circuit has an odd entangler left after inverse cancellation.
    let noisy = linear_four()
        .with_fidelities(
            vec![1.0, 1.0, 1.0, 1.0],
            vec![((0, 1), 0.9), ((1, 2), 0.95), ((2, 3), 0.98)],
        )
        .unwrap();
    let result = adaptive_optimize_for_target(
        &one_interaction(),
        &noisy,
        &TargetAdaptiveConfig {
            minimum_success_probability: 1.0,
            ..TargetAdaptiveConfig::default()
        },
    );
    assert!(result.is_err(), "a 0.98-best edge passed a certainty floor");
}
