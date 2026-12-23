use quantumforge::Circuit;
use quantumforge::optimizer::{CircuitCostModel, CouplingMap};
use quantumforge::target::{
    EntanglerBasis, TargetAdaptiveConfig, TargetAdaptiveError, TargetCalibration,
    TargetDurationModel, TargetProfile, adaptive_optimize_for_target,
};

fn line_target() -> TargetProfile {
    TargetProfile::new(CouplingMap::linear(3), EntanglerBasis::Cnot).unwrap()
}

#[test]
fn adaptive_search_scores_routed_native_circuit_and_error_model() {
    let mut circuit = Circuit::new();
    circuit.cnot(0, 2);
    circuit.cnot(0, 2);
    let config = TargetAdaptiveConfig {
        resource_cost: CircuitCostModel::default(),
        calibration: TargetCalibration {
            one_qubit_duration: 0.02,
            two_qubit_duration: 0.2,
            one_qubit_error_rate: 0.001,
            two_qubit_error_rate: 0.01,
        },
        duration_weight: 1.0,
        minimum_success_probability: 0.99,
        ..TargetAdaptiveConfig::default()
    };

    let result = adaptive_optimize_for_target(&circuit, &line_target(), &config).unwrap();
    assert!(result.applied);
    assert!(result.selected_native_profile.cnot_gates < result.original_native_profile.cnot_gates);
    assert!(result.selected_cost < result.original_cost);
    assert!(result.selected_estimated_duration < result.original_estimated_duration);
    assert!(result.selected_success_probability > result.original_success_probability);
    assert_eq!(result.lowered_program.ir().num_qubits(), 3);
    assert!(result.lowered_program.ir().operations().is_empty());
}

#[test]
fn adaptive_target_search_rejects_no_feasible_native_candidate() {
    let mut circuit = Circuit::new();
    circuit.cnot(0, 1);
    let config = TargetAdaptiveConfig {
        calibration: TargetCalibration {
            one_qubit_duration: 1.0,
            two_qubit_duration: 1.0,
            one_qubit_error_rate: 0.0,
            two_qubit_error_rate: 0.1,
        },
        minimum_success_probability: 0.95,
        ..TargetAdaptiveConfig::default()
    };
    assert!(matches!(
        adaptive_optimize_for_target(&circuit, &line_target(), &config),
        Err(TargetAdaptiveError::NoCandidateMeetsThreshold)
    ));
}

#[test]
fn adaptive_target_search_accounts_for_basis_expansion() {
    let target = TargetProfile::new(CouplingMap::linear(2), EntanglerBasis::Cz).unwrap();
    let mut circuit = Circuit::new();
    circuit.cnot(0, 1);
    let result =
        adaptive_optimize_for_target(&circuit, &target, &TargetAdaptiveConfig::default()).unwrap();
    assert_eq!(result.selected_native_profile.cz_gates, 1);
    assert!(result.selected_native_profile.single_qubit_gates >= 2);
}

#[test]
fn dependency_duration_estimate_overlaps_disjoint_native_gates() {
    let target = TargetProfile::new(CouplingMap::linear(2), EntanglerBasis::Cnot).unwrap();
    let mut circuit = Circuit::new();
    circuit.push(quantumforge::Gate::H, 0);
    circuit.push(quantumforge::Gate::H, 1);
    let config = TargetAdaptiveConfig {
        calibration: TargetCalibration {
            one_qubit_duration: 1.0,
            two_qubit_duration: 4.0,
            one_qubit_error_rate: 0.0,
            two_qubit_error_rate: 0.0,
        },
        duration_model: TargetDurationModel::QubitDependency,
        duration_weight: 1.0,
        ..TargetAdaptiveConfig::default()
    };
    let result = adaptive_optimize_for_target(&circuit, &target, &config).unwrap();
    assert_eq!(result.duration_model, TargetDurationModel::QubitDependency);
    assert_eq!(result.original_estimated_duration, 1.0);
    assert_eq!(result.selected_estimated_duration, 1.0);
    let serial = adaptive_optimize_for_target(
        &circuit,
        &target,
        &TargetAdaptiveConfig {
            duration_model: TargetDurationModel::SerialSum,
            ..config
        },
    )
    .unwrap();
    assert_eq!(serial.original_estimated_duration, 2.0);
}
