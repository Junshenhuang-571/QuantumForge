use quantumforge::quantum_ir::{
    IrOperation, IrValidationError, MAX_CLASSICAL_BITS, QuantumIr, QuantumIrBuilder,
};
use quantumforge::{Circuit, CircuitOp, Gate, NoiseChannel, parse_circuit};

#[test]
fn logical_schedule_parallelizes_disjoint_resources_deterministically() {
    let mut builder = QuantumIrBuilder::new(3, 0);
    builder.gate(Gate::H, 0).gate(Gate::H, 1).cnot(0, 2);
    let ir = builder.build().unwrap();
    let schedule = ir.logical_schedule();

    assert_eq!(schedule.depth, 2);
    assert_eq!(schedule.operation_layers, vec![0, 0, 1]);
    assert_eq!(schedule.layers, vec![vec![0, 1], vec![2]]);
    assert_eq!(schedule.frontier, vec![2]);
    assert_eq!(schedule.max_parallelism, 2);
    assert_eq!(schedule.qubit_depth, vec![2, 1, 2]);
    assert_eq!(schedule.classical_bit_depth, Vec::<usize>::new());
}

#[test]
fn logical_schedule_orders_same_qubit_and_measurement_classical_dependencies() {
    let mut builder = QuantumIrBuilder::new(2, 1);
    builder
        .gate(Gate::H, 0)
        .gate(Gate::H, 0)
        .measure(1, 0)
        .conditional_gate(0, 1, Gate::X, 1);
    let ir = builder.build().unwrap();
    let schedule = ir.logical_schedule();

    assert_eq!(schedule.operation_layers, vec![0, 1, 0, 1]);
    assert_eq!(schedule.depth, 2);
    assert_eq!(schedule.qubit_depth, vec![2, 2]);
    assert_eq!(schedule.classical_bit_depth, vec![2]);
    assert_eq!(schedule.control_flow_barriers, 1);
}

#[test]
fn logical_schedule_serializes_control_flow_from_all_prior_resources() {
    let mut builder = QuantumIrBuilder::new(3, 1);
    builder
        .gate(Gate::H, 0)
        .measure(1, 0)
        .conditional_gate(0, 1, Gate::Z, 2)
        .gate(Gate::H, 0);
    let ir = builder.build().unwrap();
    let schedule = ir.logical_schedule();

    assert_eq!(schedule.operation_layers, vec![0, 0, 1, 2]);
    assert_eq!(schedule.depth, 3);
    assert_eq!(schedule.control_flow_barriers, 1);
    assert_eq!(schedule.frontier, vec![3]);
}

#[test]
fn typed_ir_preserves_declared_widths_and_round_trips_operations() {
    let circuit =
        parse_circuit("Circuit[H[0], CNOT[0,1], CZ[1,2], SWAP[2,3], Measure[3,1], IfBit[1,1,X,0]]")
            .expect("parses");
    let ir = QuantumIr::from_circuit(&circuit, 5, 3).expect("validates");

    assert_eq!(ir.num_qubits(), 5);
    assert_eq!(ir.num_classical_bits(), 3);
    assert_eq!(ir.operations().len(), circuit.operations().len());
    assert_eq!(ir.to_circuit(), circuit);

    let IrOperation::Gate { target, .. } = ir.operations()[0] else {
        panic!("first operation should be a gate");
    };
    assert_eq!(target.index(), 0);
    let IrOperation::Measure {
        target,
        classical_bit,
    } = ir.operations()[4]
    else {
        panic!("fifth operation should be a measurement");
    };
    assert_eq!(target.index(), 3);
    assert_eq!(classical_bit.index(), 1);
}

#[test]
fn builder_constructs_validated_typed_operations() {
    let mut builder = QuantumIrBuilder::new(2, 1);
    builder
        .gate(Gate::H, 0)
        .cnot(0, 1)
        .measure(1, 0)
        .channel(NoiseChannel::AmplitudeDamping { gamma: 0.2 }, 1)
        .conditional_gate(0, 1, Gate::X, 0);

    let ir = builder.build().expect("validates");
    assert_eq!(ir.num_qubits(), 2);
    assert_eq!(ir.num_classical_bits(), 1);
    assert_eq!(ir.operations().len(), 5);
    assert_eq!(ir.to_circuit().operations().len(), 5);
    assert!(matches!(
        ir.operations()[3],
        IrOperation::Channel {
            channel: NoiseChannel::AmplitudeDamping { gamma: 0.2 },
            ..
        }
    ));
}

#[test]
fn operation_reconstruction_revalidates_ids_from_other_irs() {
    let wide_ir = QuantumIrBuilder::new(3, 0)
        .gate(Gate::H, 2)
        .build()
        .unwrap();
    assert_eq!(
        QuantumIr::from_operations(2, 0, wide_ir.operations().to_vec()).unwrap_err(),
        IrValidationError::QubitOutOfRange {
            operation_index: 0,
            qubit: 2,
            num_qubits: 2,
        }
    );
}

#[test]
fn typed_identity_pass_preserves_widths_and_is_idempotent() {
    let mut builder = QuantumIrBuilder::new(4, 3);
    builder
        .gate(Gate::I, 0)
        .gate(Gate::Rx(2.0 * std::f64::consts::PI), 1)
        .gate(Gate::H, 2)
        .measure(2, 0);
    let ir = builder.build().unwrap();

    let (optimized, removed) = quantumforge::optimizer::remove_identity_gates_ir(&ir).unwrap();
    assert_eq!(removed, 2);
    assert_eq!(optimized.num_qubits(), 4);
    assert_eq!(optimized.num_classical_bits(), 3);
    assert_eq!(optimized.operations().len(), 2);
    assert_eq!(
        quantumforge::optimizer::remove_identity_gates_ir(&optimized).unwrap(),
        (optimized, 0)
    );
}

#[test]
fn typed_inverse_cancellation_handles_supported_unitary_pairs() {
    let mut builder = QuantumIrBuilder::new(4, 2);
    builder
        .gate(Gate::H, 0)
        .gate(Gate::H, 0)
        .gate(Gate::S, 1)
        .gate(Gate::Sdg, 1)
        .gate(Gate::T, 2)
        .gate(Gate::Tdg, 2)
        .gate(Gate::Rx(0.7), 3)
        .gate(Gate::Rx(-0.7), 3)
        .cnot(0, 1)
        .cnot(0, 1)
        .cz(1, 2)
        .cz(2, 1)
        .swap(2, 3)
        .swap(3, 2)
        .gate(Gate::H, 0);
    let ir = builder.build().unwrap();

    let (optimized, cancellations) = quantumforge::optimizer::cancel_inverse_pairs_ir(&ir).unwrap();
    assert_eq!(cancellations, 7);
    assert_eq!(optimized.num_qubits(), 4);
    assert_eq!(optimized.num_classical_bits(), 2);
    assert!(matches!(
        optimized.operations(),
        [IrOperation::Gate {
            gate: Gate::H,
            target
        }] if target.index() == 0
    ));
    assert!(
        quantumforge::optimizer::verify_unitary_equivalent(
            &ir.to_circuit(),
            &optimized.to_circuit(),
            ir.num_qubits(),
            1e-10,
        )
        .unwrap()
        .equivalent
    );
}

#[test]
fn typed_inverse_cancellation_does_not_cross_nonunitary_operations() {
    let mut builder = QuantumIrBuilder::new(2, 1);
    builder
        .gate(Gate::H, 0)
        .measure(0, 0)
        .gate(Gate::H, 0)
        .channel(NoiseChannel::Depolarizing { probability: 0.1 }, 1)
        .gate(Gate::X, 1)
        .conditional_gate(0, 1, Gate::X, 1)
        .gate(Gate::X, 1);
    let ir = builder.build().unwrap();

    let (optimized, cancellations) = quantumforge::optimizer::cancel_inverse_pairs_ir(&ir).unwrap();
    assert_eq!(cancellations, 0);
    assert_eq!(optimized, ir);
}

#[test]
fn typed_inverse_cancellation_crosses_only_disjoint_unitary_gates() {
    let mut builder = QuantumIrBuilder::new(4, 1);
    builder
        .gate(Gate::H, 0)
        .gate(Gate::X, 2)
        .gate(Gate::H, 0)
        .cnot(0, 1)
        .gate(Gate::T, 3)
        .cnot(0, 1);
    let ir = builder.build().unwrap();

    let (optimized, cancellations) = quantumforge::optimizer::cancel_inverse_pairs_ir(&ir).unwrap();
    assert_eq!(cancellations, 2);
    assert_eq!(optimized.operations().len(), 2);
    assert!(matches!(
        optimized.operations()[0],
        IrOperation::Gate {
            gate: Gate::X,
            target
        } if target.index() == 2
    ));
    assert!(matches!(
        optimized.operations()[1],
        IrOperation::Gate {
            gate: Gate::T,
            target
        } if target.index() == 3
    ));
    assert!(
        quantumforge::optimizer::verify_unitary_equivalent(
            &ir.to_circuit(),
            &optimized.to_circuit(),
            ir.num_qubits(),
            1e-10,
        )
        .unwrap()
        .equivalent
    );
}

#[test]
fn typed_inverse_cancellation_stops_at_a_disjoint_measurement() {
    let mut builder = QuantumIrBuilder::new(2, 1);
    builder.gate(Gate::H, 0).measure(1, 0).gate(Gate::H, 0);
    let ir = builder.build().unwrap();

    let (optimized, cancellations) = quantumforge::optimizer::cancel_inverse_pairs_ir(&ir).unwrap();
    assert_eq!(cancellations, 0);
    assert_eq!(optimized, ir);
}

#[test]
fn typed_rotation_fusion_preserves_unitary_up_to_global_phase() {
    let mut builder = QuantumIrBuilder::new(7, 1);
    builder
        .gate(Gate::Rx(0.3), 0)
        .gate(Gate::Rx(0.7), 0)
        .gate(Gate::Ry(0.4), 1)
        .gate(Gate::Ry(-0.4), 1)
        .gate(Gate::Rz(2.4), 2)
        .gate(Gate::Rz(2.4), 2)
        .gate(Gate::S, 3)
        .gate(Gate::S, 3)
        .gate(Gate::T, 4)
        .gate(Gate::T, 4)
        .gate(Gate::Sdg, 5)
        .gate(Gate::Sdg, 5)
        .gate(Gate::Tdg, 6)
        .gate(Gate::Tdg, 6);
    let ir = builder.build().unwrap();

    let (optimized, fusions) = quantumforge::optimizer::fuse_rotations_ir(&ir).unwrap();
    assert_eq!(fusions, 7);
    assert_eq!(optimized.num_qubits(), 7);
    assert_eq!(optimized.num_classical_bits(), 1);
    assert!(matches!(
        optimized.operations(),
        [
            IrOperation::Gate {
                gate: Gate::Rx(angle),
                target: q0,
            },
            IrOperation::Gate {
                gate: Gate::I,
                target: q1,
            },
            IrOperation::Gate {
                gate: Gate::Rz(angle2),
                target: q2,
            },
            IrOperation::Gate {
                gate: Gate::Rz(angle3),
                target: q3,
            },
            IrOperation::Gate {
                gate: Gate::S,
                target: q4,
            },
            IrOperation::Gate {
                gate: Gate::Rz(angle4),
                target: q5,
            },
            IrOperation::Gate {
                gate: Gate::Sdg,
                target: q6,
            },
        ] if (*angle - 1.0).abs() < 1e-12
            && q0.index() == 0
            && q1.index() == 1
            && (*angle2 + 2.0 * std::f64::consts::PI - 4.8).abs() < 1e-12
            && (*angle3 - std::f64::consts::PI).abs() < 1e-12
            && q2.index() == 2
            && q3.index() == 3
            && q4.index() == 4
            && (*angle4 + std::f64::consts::PI).abs() < 1e-12
            && q5.index() == 5
            && q6.index() == 6
    ));
    assert!(
        quantumforge::optimizer::verify_unitary_equivalent(
            &ir.to_circuit(),
            &optimized.to_circuit(),
            ir.num_qubits(),
            1e-10,
        )
        .unwrap()
        .equivalent
    );
}

#[test]
fn typed_rotation_fusion_handles_precision_overflow_and_barriers() {
    let beyond_threshold = 2e-10;
    let mut builder = QuantumIrBuilder::new(4, 1);
    builder
        .gate(Gate::Rx(4e-11), 0)
        .gate(Gate::Rx(4e-11), 0)
        .gate(Gate::Ry(beyond_threshold), 1)
        .gate(Gate::Ry(0.0), 1)
        .gate(Gate::Rz(f64::MAX), 2)
        .gate(Gate::Rz(f64::MAX), 2)
        .gate(Gate::Rx(0.2), 3)
        .measure(0, 0)
        .gate(Gate::Rx(0.3), 3)
        .channel(NoiseChannel::Depolarizing { probability: 0.1 }, 2)
        .gate(Gate::X, 2)
        .conditional_gate(0, 1, Gate::X, 2)
        .gate(Gate::X, 2);
    let ir = builder.build().unwrap();

    let (optimized, fusions) = quantumforge::optimizer::fuse_rotations_ir(&ir).unwrap();
    assert_eq!(fusions, 2);
    assert_eq!(optimized.num_qubits(), ir.num_qubits());
    assert_eq!(optimized.num_classical_bits(), ir.num_classical_bits());
    assert!(
        optimized
            .operations()
            .iter()
            .all(|operation| match operation {
                IrOperation::Gate { gate, .. } =>
                    gate.params().iter().all(|value| value.is_finite()),
                _ => true,
            })
    );
    assert!(matches!(
        optimized.operations()[0],
        IrOperation::Gate { gate: Gate::I, .. }
    ));
    assert!(matches!(
        optimized.operations()[1],
        IrOperation::Gate {
            gate: Gate::Ry(angle),
            ..
        } if (angle - beyond_threshold).abs() < f64::EPSILON
    ));
    assert!(matches!(
        optimized.operations()[2..4],
        [
            IrOperation::Gate {
                gate: Gate::Rz(first),
                ..
            },
            IrOperation::Gate {
                gate: Gate::Rz(second),
                ..
            }
        ] if first == f64::MAX && second == f64::MAX
    ));
    assert!(matches!(
        optimized.operations()[4..7],
        [
            IrOperation::Gate {
                gate: Gate::Rx(0.2),
                ..
            },
            IrOperation::Measure { .. },
            IrOperation::Gate {
                gate: Gate::Rx(0.3),
                ..
            },
        ]
    ));
    assert!(
        optimized
            .operations()
            .iter()
            .any(|operation| matches!(operation, IrOperation::ConditionalGate { .. }))
    );
    assert!(
        quantumforge::optimizer::verify_unitary_equivalent(
            &QuantumIrBuilder::new(2, 0)
                .gate(Gate::Rx(4e-11), 0)
                .gate(Gate::Rx(4e-11), 0)
                .build()
                .unwrap()
                .to_circuit(),
            &Circuit::new(),
            1,
            1e-10,
        )
        .unwrap()
        .equivalent
    );
}

#[test]
fn typed_rotation_fusion_does_not_cross_measurement_channel_or_condition() {
    let mut builder = QuantumIrBuilder::new(1, 1);
    builder
        .gate(Gate::Rx(0.1), 0)
        .measure(0, 0)
        .gate(Gate::Rx(0.2), 0)
        .channel(NoiseChannel::Depolarizing { probability: 0.1 }, 0)
        .gate(Gate::Rx(0.3), 0)
        .conditional_gate(0, 1, Gate::X, 0)
        .gate(Gate::Rx(0.4), 0);
    let ir = builder.build().unwrap();

    let (optimized, fusions) = quantumforge::optimizer::fuse_rotations_ir(&ir).unwrap();
    assert_eq!(fusions, 0);
    assert_eq!(optimized, ir);
}

#[test]
fn typed_optimization_pipeline_uses_documented_pass_order_and_is_idempotent() {
    let mut builder = QuantumIrBuilder::new(3, 2);
    builder
        .gate(Gate::I, 0)
        .gate(Gate::H, 0)
        .gate(Gate::H, 0)
        .gate(Gate::Rx(0.2), 1)
        .gate(Gate::Rx(0.3), 1)
        .gate(Gate::Rx(-0.5), 1);
    let ir = builder.build().unwrap();

    let (optimized, stats) = quantumforge::optimizer::optimize_quantum_ir(&ir).unwrap();
    assert_eq!(optimized.num_qubits(), 3);
    assert_eq!(optimized.num_classical_bits(), 2);
    assert_eq!(stats.identities_removed, 2);
    assert_eq!(stats.cancellations, 1);
    assert_eq!(stats.fusions, 2);
    assert!(optimized.operations().is_empty());
    assert!(
        quantumforge::optimizer::verify_unitary_equivalent(
            &ir.to_circuit(),
            &optimized.to_circuit(),
            ir.num_qubits(),
            1e-10,
        )
        .unwrap()
        .equivalent
    );

    let (optimized_again, stats_again) =
        quantumforge::optimizer::optimize_quantum_ir(&optimized).unwrap();
    assert_eq!(optimized_again, optimized);
    assert_eq!(stats_again, Default::default());
}

#[test]
fn validates_all_qubit_operands_and_two_qubit_distinctness() {
    let cases = [
        (
            CircuitOp::SingleQubit {
                gate: Gate::H,
                target: 2,
            },
            IrValidationError::QubitOutOfRange {
                operation_index: 0,
                qubit: 2,
                num_qubits: 2,
            },
        ),
        (
            CircuitOp::Cnot {
                control: 0,
                target: 2,
            },
            IrValidationError::QubitOutOfRange {
                operation_index: 0,
                qubit: 2,
                num_qubits: 2,
            },
        ),
        (
            CircuitOp::Cnot {
                control: 0,
                target: 0,
            },
            IrValidationError::RepeatedQubit {
                operation_index: 0,
                qubit: 0,
            },
        ),
        (
            CircuitOp::Cz {
                first: 1,
                second: 2,
            },
            IrValidationError::QubitOutOfRange {
                operation_index: 0,
                qubit: 2,
                num_qubits: 2,
            },
        ),
        (
            CircuitOp::Cz {
                first: 1,
                second: 1,
            },
            IrValidationError::RepeatedQubit {
                operation_index: 0,
                qubit: 1,
            },
        ),
        (
            CircuitOp::Swap {
                first: 2,
                second: 1,
            },
            IrValidationError::QubitOutOfRange {
                operation_index: 0,
                qubit: 2,
                num_qubits: 2,
            },
        ),
        (
            CircuitOp::Swap {
                first: 1,
                second: 1,
            },
            IrValidationError::RepeatedQubit {
                operation_index: 0,
                qubit: 1,
            },
        ),
        (
            CircuitOp::Channel {
                channel: NoiseChannel::AmplitudeDamping { gamma: 0.2 },
                target: 3,
            },
            IrValidationError::QubitOutOfRange {
                operation_index: 0,
                qubit: 3,
                num_qubits: 2,
            },
        ),
        (
            CircuitOp::Measure {
                target: 2,
                classical_bit: 0,
            },
            IrValidationError::QubitOutOfRange {
                operation_index: 0,
                qubit: 2,
                num_qubits: 2,
            },
        ),
        (
            CircuitOp::ConditionalSingleQubit {
                classical_bit: 0,
                value: 1,
                gate: Gate::X,
                target: 2,
            },
            IrValidationError::QubitOutOfRange {
                operation_index: 0,
                qubit: 2,
                num_qubits: 2,
            },
        ),
    ];

    for (operation, expected) in cases {
        let mut circuit = Circuit::new();
        circuit.operations_mut().push(operation);
        assert_eq!(
            QuantumIr::from_circuit(&circuit, 2, 1).unwrap_err(),
            expected
        );
    }
}

#[test]
fn validates_classical_widths_references_and_condition_values() {
    assert_eq!(
        QuantumIr::from_circuit(&Circuit::new(), 0, MAX_CLASSICAL_BITS + 1).unwrap_err(),
        IrValidationError::ClassicalWidthOutOfRange {
            requested: MAX_CLASSICAL_BITS + 1,
            maximum: MAX_CLASSICAL_BITS,
        }
    );

    let mut measure = Circuit::new();
    measure.measure(0, 1);
    assert_eq!(
        QuantumIr::from_circuit(&measure, 1, 1).unwrap_err(),
        IrValidationError::ClassicalBitOutOfRange {
            operation_index: 0,
            bit: 1,
            num_classical_bits: 1,
        }
    );

    let mut condition = Circuit::new();
    condition
        .operations_mut()
        .push(CircuitOp::ConditionalSingleQubit {
            classical_bit: 0,
            value: 2,
            gate: Gate::X,
            target: 0,
        });
    assert_eq!(
        QuantumIr::from_circuit(&condition, 1, 1).unwrap_err(),
        IrValidationError::InvalidClassicalCondition {
            operation_index: 0,
            value: 2,
        }
    );

    let mut condition_bit = Circuit::new();
    condition_bit.if_classical_bit(1, 1, Gate::X, 0);
    assert_eq!(
        QuantumIr::from_circuit(&condition_bit, 1, 1).unwrap_err(),
        IrValidationError::ClassicalBitOutOfRange {
            operation_index: 0,
            bit: 1,
            num_classical_bits: 1,
        }
    );
}

#[test]
fn validates_finite_gate_and_noise_parameters() {
    for gate in [
        Gate::Rx(f64::NAN),
        Gate::Ry(f64::INFINITY),
        Gate::Rz(f64::NEG_INFINITY),
    ] {
        let mut circuit = Circuit::new();
        circuit.push(gate, 0);
        assert_eq!(
            QuantumIr::from_circuit(&circuit, 1, 0).unwrap_err(),
            IrValidationError::NonFiniteGateParameter { operation_index: 0 }
        );
    }

    for channel in [
        NoiseChannel::Depolarizing { probability: -0.1 },
        NoiseChannel::AmplitudeDamping { gamma: 1.1 },
        NoiseChannel::PhaseDamping { gamma: f64::NAN },
        NoiseChannel::ThermalDamping {
            gamma_down: 0.2,
            beta_delta: -1.0,
        },
        NoiseChannel::ThermalDamping {
            gamma_down: f64::INFINITY,
            beta_delta: 1.0,
        },
    ] {
        let mut circuit = Circuit::new();
        circuit.channel(0, channel);
        assert_eq!(
            QuantumIr::from_circuit(&circuit, 1, 0).unwrap_err(),
            IrValidationError::InvalidNoiseParameter { operation_index: 0 }
        );
    }
}
