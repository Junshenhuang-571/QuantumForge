use quantumforge::optimizer::{
    AdaptiveErrorModel, AdaptiveOptimizeConfig, AdaptiveOptimizeError, adaptive_optimize_circuit,
};
use quantumforge::{Circuit, Gate};

#[test]
fn adaptive_search_selects_verified_lower_cost_circuit() {
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.push(Gate::H, 0);
    circuit.cnot(0, 1);
    let (optimized, report) =
        adaptive_optimize_circuit(&circuit, &AdaptiveOptimizeConfig::default()).unwrap();

    assert_eq!(optimized.operations().len(), 1);
    assert!(report.applied);
    assert!(report.selected_cost < report.original_cost);
    assert!(report.verified_candidates >= 2);
}

#[test]
fn adaptive_search_respects_error_floor_and_exposes_proxy() {
    let mut circuit = Circuit::new();
    circuit.cnot(0, 1);
    circuit.cnot(0, 1);
    let config = AdaptiveOptimizeConfig {
        error_model: Some(AdaptiveErrorModel {
            one_qubit_error_rate: 0.01,
            two_qubit_error_rate: 0.1,
        }),
        minimum_success_probability: 0.99,
        ..AdaptiveOptimizeConfig::default()
    };
    let (optimized, report) = adaptive_optimize_circuit(&circuit, &config).unwrap();
    assert!(optimized.operations().is_empty());
    assert_eq!(report.selected_success_probability, Some(1.0));
    assert!(report.original_success_probability.unwrap() < 1.0);
}

#[test]
fn adaptive_search_rejects_invalid_error_rates_and_nonunitary_circuits() {
    let mut circuit = Circuit::new();
    circuit.push(Gate::H, 0);
    circuit.push(Gate::H, 0);
    let invalid_model = AdaptiveOptimizeConfig {
        error_model: Some(AdaptiveErrorModel {
            one_qubit_error_rate: 1.1,
            two_qubit_error_rate: 0.01,
        }),
        ..AdaptiveOptimizeConfig::default()
    };
    assert!(matches!(
        adaptive_optimize_circuit(&circuit, &invalid_model),
        Err(AdaptiveOptimizeError::InvalidProbability { .. })
    ));

    let mut measured = Circuit::new();
    measured.push(Gate::H, 0);
    measured.measure(0, 0);
    assert!(matches!(
        adaptive_optimize_circuit(&measured, &AdaptiveOptimizeConfig::default()),
        Err(AdaptiveOptimizeError::Equivalence(_))
    ));
}

#[test]
fn adaptive_search_reports_when_no_candidate_meets_the_floor() {
    let mut circuit = Circuit::new();
    circuit.cnot(0, 1);
    let config = AdaptiveOptimizeConfig {
        error_model: Some(AdaptiveErrorModel {
            one_qubit_error_rate: 0.0,
            two_qubit_error_rate: 0.1,
        }),
        minimum_success_probability: 0.99,
        ..AdaptiveOptimizeConfig::default()
    };
    assert!(matches!(
        adaptive_optimize_circuit(&circuit, &config),
        Err(AdaptiveOptimizeError::NoCandidateMeetsThreshold)
    ));
}
