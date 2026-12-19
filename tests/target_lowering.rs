use quantumforge::compiler::{CompileOptions, compile_qasm2_for_target};
use quantumforge::optimizer::{CouplingMap, RoutingError, verify_unitary_equivalent};
use quantumforge::quantum_ir::{QuantumIr, QuantumIrBuilder};
use quantumforge::target::{
    EntanglerBasis, InitialPlacement, LoweredProgram, OneQubitBasis, SingleQubitGate, TargetError,
    TargetProfile, TargetValidationError, lower_to_target,
};
use quantumforge::{Circuit, CircuitOp, Gate, NoiseChannel};

fn linear_target(num_qubits: usize, basis: EntanglerBasis) -> TargetProfile {
    TargetProfile::new(CouplingMap::linear(num_qubits), basis).unwrap()
}

fn remap_circuit(circuit: &Circuit, mapping: &[usize]) -> Circuit {
    let mut remapped = Circuit::new();
    for operation in circuit.operations() {
        let operation = match operation.clone() {
            CircuitOp::SingleQubit { gate, target } => CircuitOp::SingleQubit {
                gate,
                target: mapping[target],
            },
            CircuitOp::Cnot { control, target } => CircuitOp::Cnot {
                control: mapping[control],
                target: mapping[target],
            },
            CircuitOp::Cz { first, second } => CircuitOp::Cz {
                first: mapping[first],
                second: mapping[second],
            },
            CircuitOp::Swap { first, second } => CircuitOp::Swap {
                first: mapping[first],
                second: mapping[second],
            },
            CircuitOp::ChiralPhase {
                theta,
                control,
                target,
            } => CircuitOp::ChiralPhase {
                theta,
                control: mapping[control],
                target: mapping[target],
            },
            CircuitOp::Isometry { iso, qubits } => CircuitOp::Isometry {
                iso,
                qubits: qubits.iter().map(|&q| mapping[q]).collect(),
            },
            CircuitOp::Channel { channel, target } => CircuitOp::Channel {
                channel,
                target: mapping[target],
            },
            CircuitOp::Measure {
                target,
                classical_bit,
            } => CircuitOp::Measure {
                target: mapping[target],
                classical_bit,
            },
            CircuitOp::ConditionalSingleQubit {
                classical_bit,
                value,
                gate,
                target,
            } => CircuitOp::ConditionalSingleQubit {
                classical_bit,
                value,
                gate,
                target: mapping[target],
            },
        };
        remapped.operations_mut().push(operation);
    }
    remapped
}

#[test]
fn target_profile_json_round_trip_preserves_capabilities() {
    let profile = linear_target(3, EntanglerBasis::Cz)
        .with_single_qubit_gates(vec![SingleQubitGate::H, SingleQubitGate::Rx])
        .unwrap()
        .with_measurement_support(false)
        .with_classical_control_support(false);

    let json = profile.to_json().unwrap();
    let restored = TargetProfile::from_json(&json).unwrap();

    assert_eq!(restored.num_qubits(), 3);
    assert_eq!(restored.entangler_basis(), EntanglerBasis::Cz);
    assert_eq!(
        restored.single_qubit_gates(),
        &[SingleQubitGate::H, SingleQubitGate::Rx]
    );
    assert!(!restored.supports_measurement());
    assert!(!restored.supports_classical_control());

    let mut malformed: serde_json::Value = serde_json::from_str(&json).unwrap();
    malformed["native_entangler"] = serde_json::json!("zz");
    assert!(TargetProfile::from_json(&malformed.to_string()).is_err());

    malformed = serde_json::from_str(&json).unwrap();
    malformed["edges"] = serde_json::json!([[0, 1], [1, 0]]);
    assert!(TargetProfile::from_json(&malformed.to_string()).is_err());
}

#[test]
fn rz_h_basis_decomposes_supported_gates_equivalently() {
    let target = linear_target(1, EntanglerBasis::Cnot)
        .with_single_qubit_gates(vec![SingleQubitGate::H, SingleQubitGate::Rz])
        .unwrap()
        .with_one_qubit_basis(OneQubitBasis::RzH)
        .unwrap();
    let profile_restored = TargetProfile::from_json(&target.to_json().unwrap()).unwrap();
    assert_eq!(profile_restored.one_qubit_basis(), Some(OneQubitBasis::RzH));

    let gates = [
        Gate::I,
        Gate::X,
        Gate::Y,
        Gate::Z,
        Gate::H,
        Gate::S,
        Gate::Sdg,
        Gate::T,
        Gate::Tdg,
        Gate::Rx(0.37),
        Gate::Ry(-1.23),
        Gate::Rz(2.41),
    ];
    for gate in gates {
        let mut builder = QuantumIrBuilder::new(1, 0);
        builder.gate(gate, 0);
        let ir = builder.build().unwrap();
        let lowered = lower_to_target(&ir, &target).unwrap();
        assert_eq!(lowered.one_qubit_basis(), Some(OneQubitBasis::RzH));
        for operation in lowered.ir().operations() {
            match operation {
                quantumforge::quantum_ir::IrOperation::Gate { gate, .. } => {
                    assert!(matches!(gate, Gate::H | Gate::Rz(_)));
                }
                other => panic!("unexpected lowered operation: {other:?}"),
            }
        }
        assert!(
            verify_unitary_equivalent(&ir.to_circuit(), &lowered.ir().to_circuit(), 1, 1e-10)
                .unwrap()
                .equivalent,
            "RZ/H decomposition not equivalent for {gate:?}"
        );
        let restored = LoweredProgram::from_json(&lowered.to_json().unwrap()).unwrap();
        assert_eq!(restored, lowered);
    }
}

#[test]
fn rz_h_basis_rejects_missing_native_gates_and_preserves_conditions() {
    let no_rz = linear_target(1, EntanglerBasis::Cnot)
        .with_single_qubit_gates(vec![SingleQubitGate::H])
        .unwrap();
    assert_eq!(
        no_rz.with_one_qubit_basis(OneQubitBasis::RzH).unwrap_err(),
        TargetValidationError::MissingBasisGate {
            basis: OneQubitBasis::RzH,
            gate: SingleQubitGate::Rz,
        }
    );

    let target = linear_target(1, EntanglerBasis::Cnot)
        .with_single_qubit_gates(vec![SingleQubitGate::H, SingleQubitGate::Rz])
        .unwrap()
        .with_one_qubit_basis(OneQubitBasis::RzH)
        .unwrap();
    let mut builder = QuantumIrBuilder::new(1, 1);
    builder.conditional_gate(0, 1, Gate::X, 0);
    let ir = builder.build().unwrap();
    let lowered = lower_to_target(&ir, &target).unwrap();
    assert_eq!(lowered.one_qubit_decompositions(), 1);
    for operation in lowered.ir().operations() {
        match operation {
            quantumforge::quantum_ir::IrOperation::ConditionalGate { gate, .. } => {
                assert!(matches!(gate, Gate::H | Gate::Rz(_)));
            }
            other => panic!("unexpected conditional lowering: {other:?}"),
        }
    }
}

#[test]
fn rz_h_basis_handles_finite_rotation_edge_values() {
    let target = linear_target(1, EntanglerBasis::Cnot)
        .with_single_qubit_gates(vec![SingleQubitGate::H, SingleQubitGate::Rz])
        .unwrap()
        .with_one_qubit_basis(OneQubitBasis::RzH)
        .unwrap();
    for gate in [
        Gate::Rx(0.0),
        Gate::Ry(std::f64::consts::PI),
        Gate::Rz(-std::f64::consts::PI),
        Gate::Rx(1.0e100),
        Gate::Ry(-1.0e100),
    ] {
        let mut builder = QuantumIrBuilder::new(1, 0);
        builder.gate(gate, 0);
        let ir = builder.build().unwrap();
        let lowered = lower_to_target(&ir, &target).unwrap();
        assert!(
            verify_unitary_equivalent(&ir.to_circuit(), &lowered.ir().to_circuit(), 1, 1e-9)
                .unwrap()
                .equivalent,
            "finite-angle edge case not equivalent for {gate:?}"
        );
        assert!(lowered.ir().operations().iter().all(|operation| matches!(
            operation,
            quantumforge::quantum_ir::IrOperation::Gate {
                gate: Gate::H | Gate::Rz(_),
                ..
            }
        )));
    }
}

#[test]
fn directed_cnot_correction_is_equivalent_and_round_trips() {
    let mut builder = QuantumIrBuilder::new(2, 0);
    builder.cnot(0, 1);
    let ir = builder.build().unwrap();
    let target = linear_target(2, EntanglerBasis::Cnot)
        .with_directed_cx_edges(vec![(1, 0)])
        .unwrap();

    let lowered = lower_to_target(&ir, &target).unwrap();
    assert_eq!(lowered.direction_corrections(), 1);
    assert_eq!(lowered.directed_cx_edges(), Some(&[(1, 0)][..]));
    assert!(
        verify_unitary_equivalent(&ir.to_circuit(), &lowered.ir().to_circuit(), 2, 1e-10)
            .unwrap()
            .equivalent
    );
    for operation in lowered.ir().operations() {
        if let quantumforge::quantum_ir::IrOperation::Cnot { control, target } = operation {
            assert_eq!((control.index(), target.index()), (1, 0));
        }
    }
    let restored = LoweredProgram::from_json(&lowered.to_json().unwrap()).unwrap();
    assert_eq!(restored, lowered);
    let profile_restored = TargetProfile::from_json(&target.to_json().unwrap()).unwrap();
    assert_eq!(profile_restored.directed_cx_edges(), Some(&[(1, 0)][..]));
    let mut artifact: serde_json::Value =
        serde_json::from_str(&lowered.to_json().unwrap()).unwrap();
    artifact["target"]["directed_cx_edges"] = serde_json::json!([]);
    assert!(LoweredProgram::from_json(&artifact.to_string()).is_err());
}

#[test]
fn directed_cnot_rejection_is_precise() {
    let mut builder = QuantumIrBuilder::new(2, 0);
    let no_reverse = linear_target(2, EntanglerBasis::Cnot)
        .with_directed_cx_edges(vec![])
        .unwrap();
    builder.cnot(1, 0);
    let ir = builder.build().unwrap();
    assert_eq!(
        lower_to_target(&ir, &no_reverse).unwrap_err(),
        TargetError::UnsupportedCnotDirection {
            operation_index: 0,
            control: 1,
            target: 0,
        }
    );

    let mut reverse_builder = QuantumIrBuilder::new(2, 0);
    reverse_builder.cnot(0, 1);
    let reverse_ir = reverse_builder.build().unwrap();
    let no_h = linear_target(2, EntanglerBasis::Cnot)
        .with_directed_cx_edges(vec![(1, 0)])
        .unwrap()
        .with_single_qubit_gates(vec![SingleQubitGate::X])
        .unwrap();
    assert_eq!(
        lower_to_target(&reverse_ir, &no_h).unwrap_err(),
        TargetError::UnsupportedCnotDirectionCorrection {
            operation_index: 0,
            control: 0,
            target: 1,
        }
    );
}

#[test]
fn lowers_and_routes_to_cnot_basis_with_unitary_equivalence() {
    let mut builder = QuantumIrBuilder::new(3, 0);
    builder.gate(Gate::H, 0).cz(0, 2).swap(0, 2).cnot(2, 0);
    let ir = builder.build().unwrap();
    let target = linear_target(3, EntanglerBasis::Cnot);

    let lowered = lower_to_target(&ir, &target).unwrap();
    assert_eq!(lowered.logical_num_qubits(), 3);
    assert_eq!(lowered.ir().num_qubits(), 3);
    assert_eq!(lowered.logical_to_physical(), &[0, 1, 2]);
    assert!(lowered.routing_swaps() > 0);
    assert_eq!(lowered.entangler_basis(), EntanglerBasis::Cnot);
    for operation in lowered.ir().operations() {
        assert!(!matches!(
            operation,
            quantumforge::quantum_ir::IrOperation::Cz { .. }
                | quantumforge::quantum_ir::IrOperation::Swap { .. }
        ));
        if let quantumforge::quantum_ir::IrOperation::Cnot { control, target } = operation {
            assert_eq!(control.index().abs_diff(target.index()), 1);
        }
    }
    assert!(
        verify_unitary_equivalent(&ir.to_circuit(), &lowered.ir().to_circuit(), 3, 1e-10)
            .unwrap()
            .equivalent
    );
    let artifact: serde_json::Value = serde_json::from_str(&lowered.to_json().unwrap()).unwrap();
    assert_eq!(artifact["schema_version"], 1);
    assert_eq!(artifact["target"]["native_entangler"], "cx");
    assert!(artifact["logical_schedule"]["depth"].as_u64().is_some());
    assert_eq!(
        artifact["logical_to_physical"],
        serde_json::json!([0, 1, 2])
    );
    assert_eq!(
        QuantumIr::from_json(&artifact["circuit"].to_string()).unwrap(),
        *lowered.ir()
    );
    let artifact_json = lowered.to_json().unwrap();
    let restored = LoweredProgram::from_json(&artifact_json).unwrap();
    assert_eq!(restored, lowered);
    assert_eq!(restored.to_json().unwrap(), artifact_json);
    let mut inconsistent_schedule: serde_json::Value =
        serde_json::from_str(&artifact_json).unwrap();
    inconsistent_schedule["logical_schedule"]["depth"] = serde_json::json!(999);
    assert!(LoweredProgram::from_json(&inconsistent_schedule.to_string()).is_err());

    let mut invalid_topology = artifact.clone();
    invalid_topology["target"]["coupling_edges"] = serde_json::json!([]);
    assert!(LoweredProgram::from_json(&invalid_topology.to_string()).is_err());

    let mut invalid_layout = artifact;
    invalid_layout["logical_to_physical"] = serde_json::json!([0, 0, 2]);
    assert!(LoweredProgram::from_json(&invalid_layout.to_string()).is_err());

    let mut legacy_artifact: serde_json::Value = serde_json::from_str(&artifact_json).unwrap();
    legacy_artifact["target"]
        .as_object_mut()
        .unwrap()
        .remove("single_qubit_gates");
    legacy_artifact["target"]
        .as_object_mut()
        .unwrap()
        .remove("supports_measurement");
    legacy_artifact["target"]
        .as_object_mut()
        .unwrap()
        .remove("supports_classical_control");
    assert_eq!(
        LoweredProgram::from_json(&legacy_artifact.to_string()).unwrap(),
        lowered
    );
}

#[test]
fn lowered_artifact_preserves_idle_physical_width() {
    let mut builder = QuantumIrBuilder::new(2, 0);
    builder.cnot(0, 1);
    let logical = builder.build().unwrap();
    let lowered = lower_to_target(&logical, &linear_target(3, EntanglerBasis::Cnot)).unwrap();

    assert_eq!(lowered.logical_num_qubits(), 2);
    assert_eq!(lowered.ir().num_qubits(), 3);
    let restored = LoweredProgram::from_json(&lowered.to_json().unwrap()).unwrap();
    assert_eq!(restored.logical_num_qubits(), 2);
    assert_eq!(restored.ir().num_qubits(), 3);
    assert_eq!(restored, lowered);
}

#[test]
fn interaction_degree_layout_is_explicit_and_mapped_equivalent() {
    let mut builder = QuantumIrBuilder::new(4, 0);
    builder.cnot(0, 1).cnot(1, 3).cz(0, 3);
    let ir = builder.build().unwrap();
    let target = TargetProfile::new(
        CouplingMap {
            num_qubits: 5,
            edges: vec![(0, 2), (1, 2), (3, 2), (2, 4)],
        },
        EntanglerBasis::Cnot,
    )
    .unwrap()
    .with_initial_placement(InitialPlacement::InteractionDegree);

    let lowered = lower_to_target(&ir, &target).unwrap();
    let initial = lowered.logical_to_physical();
    assert_eq!(lowered.final_logical_to_physical(), initial);
    assert_eq!(
        lowered.initial_placement(),
        InitialPlacement::InteractionDegree
    );
    assert_eq!(initial.len(), 4);
    assert_eq!(lowered.ir().num_qubits(), 5);

    let mapped_reference = remap_circuit(&ir.to_circuit(), initial);
    assert!(
        verify_unitary_equivalent(&mapped_reference, &lowered.ir().to_circuit(), 5, 1e-10,)
            .unwrap()
            .equivalent
    );
    let restored = LoweredProgram::from_json(&lowered.to_json().unwrap()).unwrap();
    assert_eq!(restored, lowered);
    assert_eq!(
        restored.final_logical_to_physical(),
        lowered.final_logical_to_physical()
    );
    let profile_restored = TargetProfile::from_json(&target.to_json().unwrap()).unwrap();
    assert_eq!(
        profile_restored.initial_placement(),
        InitialPlacement::InteractionDegree
    );
}

#[test]
fn swap_count_placement_reduces_router_swaps_and_preserves_mapping_semantics() {
    let mut builder = QuantumIrBuilder::new(4, 0);
    builder.cnot(0, 1).cnot(0, 1).cnot(0, 1);
    let ir = builder.build().unwrap();
    let target = TargetProfile::new(
        CouplingMap {
            num_qubits: 5,
            edges: vec![(4, 0), (4, 1), (4, 2), (4, 3)],
        },
        EntanglerBasis::Cnot,
    )
    .unwrap()
    .with_directed_cx_edges(vec![(4, 0), (4, 1), (4, 2), (4, 3)])
    .unwrap();

    let baseline = lower_to_target(&ir, &target).unwrap();
    let optimized_target = target
        .clone()
        .with_initial_placement(InitialPlacement::SwapCount);
    let optimized = lower_to_target(&ir, &optimized_target).unwrap();
    let restored_target = TargetProfile::from_json(&optimized_target.to_json().unwrap()).unwrap();

    assert_eq!(
        restored_target.initial_placement(),
        InitialPlacement::SwapCount
    );
    assert!(optimized.routing_swaps() < baseline.routing_swaps());
    assert_eq!(optimized.routing_swaps(), 0);
    assert_ne!(optimized.logical_to_physical(), &[0, 1, 2, 3]);
    assert_eq!(
        optimized.final_logical_to_physical(),
        optimized.logical_to_physical()
    );
    assert_eq!(optimized.ir().num_qubits(), 5);
    assert!(optimized.direction_corrections() > 0);
    for operation in optimized.ir().operations() {
        if let quantumforge::quantum_ir::IrOperation::Cnot { control, target } = operation {
            assert!(
                optimized
                    .directed_cx_edges()
                    .unwrap()
                    .contains(&(control.index(), target.index()))
            );
        }
    }
    let mapped_input = remap_circuit(&ir.to_circuit(), optimized.logical_to_physical());
    assert!(
        verify_unitary_equivalent(&mapped_input, &optimized.ir().to_circuit(), 5, 1e-10)
            .unwrap()
            .equivalent
    );

    let restored = LoweredProgram::from_json(&optimized.to_json().unwrap()).unwrap();
    assert_eq!(restored, optimized);
}

#[test]
fn swap_count_placement_preserves_swap_fallback_and_reports_unreachable_interactions() {
    let mut swap_builder = QuantumIrBuilder::new(3, 0);
    swap_builder.swap(0, 2);
    let swap_ir = swap_builder.build().unwrap();
    let target =
        linear_target(3, EntanglerBasis::Cnot).with_initial_placement(InitialPlacement::SwapCount);
    let lowered = lower_to_target(&swap_ir, &target).unwrap();
    assert_eq!(lowered.logical_to_physical(), &[0, 1, 2]);
    assert_eq!(lowered.routing_swaps(), 2);

    let mut disconnected_builder = QuantumIrBuilder::new(3, 0);
    disconnected_builder.cnot(0, 1).cnot(1, 2);
    let disconnected_ir = disconnected_builder.build().unwrap();
    let disconnected_target = TargetProfile::new(
        CouplingMap {
            num_qubits: 3,
            edges: vec![(0, 1)],
        },
        EntanglerBasis::Cnot,
    )
    .unwrap()
    .with_initial_placement(InitialPlacement::SwapCount);
    assert!(matches!(
        lower_to_target(&disconnected_ir, &disconnected_target),
        Err(TargetError::Routing(RoutingError::Disconnected { .. }))
    ));
}

#[test]
fn target_capabilities_reject_unsupported_gate_families_and_classical_ops() {
    let target = linear_target(2, EntanglerBasis::Cnot)
        .with_single_qubit_gates(vec![SingleQubitGate::X])
        .unwrap()
        .with_measurement_support(false)
        .with_classical_control_support(false);

    let mut gate_builder = QuantumIrBuilder::new(1, 0);
    gate_builder.gate(Gate::H, 0);
    let gate_ir = gate_builder.build().unwrap();
    assert_eq!(
        lower_to_target(&gate_ir, &target).unwrap_err(),
        TargetError::UnsupportedSingleQubitGate {
            operation_index: 0,
            gate: SingleQubitGate::H,
        }
    );

    let mut measure_builder = QuantumIrBuilder::new(1, 1);
    measure_builder.measure(0, 0);
    let measured = measure_builder.build().unwrap();
    assert_eq!(
        lower_to_target(&measured, &target).unwrap_err(),
        TargetError::UnsupportedMeasurement { operation_index: 0 }
    );

    let mut conditional_builder = QuantumIrBuilder::new(1, 1);
    conditional_builder.conditional_gate(0, 1, Gate::X, 0);
    let conditional = conditional_builder.build().unwrap();
    assert_eq!(
        lower_to_target(&conditional, &target).unwrap_err(),
        TargetError::UnsupportedClassicalControl { operation_index: 0 }
    );
}

#[test]
fn lowered_artifact_loader_enforces_measurement_and_classical_capabilities() {
    let target = linear_target(1, EntanglerBasis::Cnot);
    let mut measure_builder = QuantumIrBuilder::new(1, 1);
    measure_builder.measure(0, 0);
    let measured = lower_to_target(&measure_builder.build().unwrap(), &target).unwrap();
    let mut artifact: serde_json::Value =
        serde_json::from_str(&measured.to_json().unwrap()).unwrap();
    artifact["target"]["supports_measurement"] = serde_json::json!(false);
    assert!(LoweredProgram::from_json(&artifact.to_string()).is_err());

    let mut conditional_builder = QuantumIrBuilder::new(1, 1);
    conditional_builder.conditional_gate(0, 1, Gate::X, 0);
    let conditional = lower_to_target(&conditional_builder.build().unwrap(), &target).unwrap();
    artifact = serde_json::from_str(&conditional.to_json().unwrap()).unwrap();
    artifact["target"]["supports_classical_control"] = serde_json::json!(false);
    assert!(LoweredProgram::from_json(&artifact.to_string()).is_err());
}

#[test]
fn target_capability_metadata_round_trips_and_checks_generated_gates() {
    let target = linear_target(2, EntanglerBasis::Cnot)
        .with_single_qubit_gates(vec![SingleQubitGate::X])
        .unwrap()
        .with_measurement_support(false)
        .with_classical_control_support(false);
    let mut builder = QuantumIrBuilder::new(2, 0);
    builder.gate(Gate::X, 0);
    let lowered = lower_to_target(&builder.build().unwrap(), &target).unwrap();
    let artifact = lowered.to_json().unwrap();
    assert_eq!(LoweredProgram::from_json(&artifact).unwrap(), lowered);
    let mut invalid_capabilities: serde_json::Value = serde_json::from_str(&artifact).unwrap();
    invalid_capabilities["target"]["single_qubit_gates"] = serde_json::json!([]);
    assert!(LoweredProgram::from_json(&invalid_capabilities.to_string()).is_err());
    invalid_capabilities["target"]["single_qubit_gates"] = serde_json::json!(["x", "x"]);
    assert!(LoweredProgram::from_json(&invalid_capabilities.to_string()).is_err());

    let mut decomposed_builder = QuantumIrBuilder::new(2, 0);
    decomposed_builder.cz(0, 1);
    let decomposed = lower_to_target(&decomposed_builder.build().unwrap(), &target).unwrap_err();
    assert_eq!(
        decomposed,
        TargetError::UnsupportedSingleQubitGate {
            operation_index: 0,
            gate: SingleQubitGate::H,
        }
    );
}

#[test]
fn lowers_and_routes_to_cz_basis_with_unitary_equivalence() {
    let mut builder = QuantumIrBuilder::new(3, 0);
    builder.gate(Gate::H, 2).cnot(0, 2).swap(0, 2).cz(1, 2);
    let ir = builder.build().unwrap();
    let target = linear_target(3, EntanglerBasis::Cz);

    let lowered = lower_to_target(&ir, &target).unwrap();
    assert_eq!(lowered.routing_swaps(), 4);
    for operation in lowered.ir().operations() {
        assert!(!matches!(
            operation,
            quantumforge::quantum_ir::IrOperation::Cnot { .. }
                | quantumforge::quantum_ir::IrOperation::Swap { .. }
        ));
        if let quantumforge::quantum_ir::IrOperation::Cz { first, second } = operation {
            assert_eq!(first.index().abs_diff(second.index()), 1);
        }
    }
    assert!(
        verify_unitary_equivalent(&ir.to_circuit(), &lowered.ir().to_circuit(), 3, 1e-10)
            .unwrap()
            .equivalent
    );
}

#[test]
fn compiler_target_entry_point_runs_optimizer_then_target_lowering() {
    let source = "OPENQASM 2.0;\nqreg q[3];\nh q[0];\nh q[0];\ncz q[0], q[2];";
    let original = quantumforge::qasm::parse_qasm_ir(source).unwrap();
    let target = linear_target(3, EntanglerBasis::Cnot);
    let lowered = compile_qasm2_for_target(source, CompileOptions::default(), &target).unwrap();

    assert_eq!(lowered.logical_num_qubits(), 3);
    assert!(lowered.routing_swaps() > 0);
    assert!(
        verify_unitary_equivalent(&original.to_circuit(), &lowered.ir().to_circuit(), 3, 1e-10,)
            .unwrap()
            .equivalent
    );
}

#[test]
fn target_lowering_reports_invalid_profiles_capacity_and_unsupported_channels() {
    assert_eq!(
        TargetProfile::new(
            CouplingMap {
                num_qubits: 0,
                edges: Vec::new(),
            },
            EntanglerBasis::Cnot,
        )
        .unwrap_err(),
        TargetValidationError::EmptyTopology
    );
    assert_eq!(
        TargetProfile::new(
            CouplingMap {
                num_qubits: 2,
                edges: vec![(0, 1), (1, 0)],
            },
            EntanglerBasis::Cnot,
        )
        .unwrap_err(),
        TargetValidationError::DuplicateEdge {
            first: 1,
            second: 0
        }
    );
    assert_eq!(
        TargetProfile::new(
            CouplingMap {
                num_qubits: 1,
                edges: vec![(0, 0)],
            },
            EntanglerBasis::Cnot,
        )
        .unwrap_err(),
        TargetValidationError::SelfLoop { qubit: 0 }
    );
    assert_eq!(
        TargetProfile::new(
            CouplingMap {
                num_qubits: 1,
                edges: vec![(0, 1)],
            },
            EntanglerBasis::Cnot,
        )
        .unwrap_err(),
        TargetValidationError::QubitOutOfRange {
            qubit: 1,
            num_qubits: 1,
        }
    );

    let logical = QuantumIrBuilder::new(3, 0).build().unwrap();
    let small_target = linear_target(2, EntanglerBasis::Cnot);
    assert_eq!(
        lower_to_target(&logical, &small_target).unwrap_err(),
        TargetError::InsufficientQubits {
            logical: 3,
            physical: 2,
        }
    );

    let mut noisy_builder = QuantumIrBuilder::new(1, 0);
    noisy_builder.channel(NoiseChannel::Depolarizing { probability: 0.1 }, 0);
    let noisy = noisy_builder.build().unwrap();
    assert_eq!(
        lower_to_target(&noisy, &linear_target(1, EntanglerBasis::Cnot)).unwrap_err(),
        TargetError::UnsupportedNoiseChannel { operation_index: 0 }
    );
}

#[test]
fn rejects_disconnected_topology_and_preserves_input() {
    let mut builder = QuantumIrBuilder::new(3, 0);
    builder.cnot(0, 2);
    let ir = builder.build().unwrap();
    let target = TargetProfile::new(
        CouplingMap {
            num_qubits: 3,
            edges: vec![(0, 1)],
        },
        EntanglerBasis::Cnot,
    )
    .unwrap();

    let before = ir.clone();
    assert!(matches!(
        lower_to_target(&ir, &target),
        Err(TargetError::Routing(_))
    ));
    assert_eq!(ir, before);
}
