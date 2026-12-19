//! Validated, typed circuit representation for compiler workflows.
//!
//! [`QuantumIr`](crate::quantum_ir::QuantumIr) is an immutable view of a [`Circuit`] with explicit register
//! widths and typed qubit/classical-bit operands. Its constructor validates
//! operation indices and local operation invariants before exposing the
//! operation stream. The legacy [`Circuit`] remains the execution and
//! serialization format while compiler passes migrate to this IR.
//!
//! ```
//! use quantumforge::quantum_ir::QuantumIrBuilder;
//! use quantumforge::Gate;
//!
//! let mut builder = QuantumIrBuilder::new(2, 1);
//! builder.gate(Gate::H, 0).cnot(0, 1).measure(1, 0);
//! let ir = builder.build()?;
//! assert_eq!(ir.num_qubits(), 2);
//! assert_eq!(ir.operations().len(), 3);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use crate::{Circuit, CircuitOp, Gate, NoiseChannel};
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt;

/// Maximum classical-bit index supported by shot execution, plus one.
pub const MAX_CLASSICAL_BITS: usize = 4096;

/// A qubit operand validated against a [`QuantumIr`]'s declared width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct QubitId(usize);

impl QubitId {
    /// Return the zero-based qubit index.
    pub fn index(self) -> usize {
        self.0
    }
}

/// A classical-bit operand validated against a [`QuantumIr`]'s declared width.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ClassicalBitId(usize);

impl ClassicalBitId {
    /// Return the zero-based classical-bit index.
    pub fn index(self) -> usize {
        self.0
    }
}

/// One operation in a validated quantum circuit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum IrOperation {
    /// A one-qubit gate.
    Gate {
        /// Gate applied.
        gate: Gate,
        /// Target qubit.
        target: QubitId,
    },
    /// A controlled-X gate.
    Cnot {
        /// Control qubit.
        control: QubitId,
        /// Target qubit.
        target: QubitId,
    },
    /// A controlled-Z gate.
    Cz {
        /// First operand.
        first: QubitId,
        /// Second operand.
        second: QubitId,
    },
    /// A SWAP gate.
    Swap {
        /// First operand.
        first: QubitId,
        /// Second operand.
        second: QubitId,
    },
    /// A simulator noise channel.
    Channel {
        /// Channel applied.
        channel: NoiseChannel,
        /// Target qubit.
        target: QubitId,
    },
    /// A projective measurement into a classical bit.
    Measure {
        /// Measured qubit.
        target: QubitId,
        /// Destination classical bit.
        classical_bit: ClassicalBitId,
    },
    /// A one-qubit gate controlled by a classical bit.
    ConditionalGate {
        /// Bit used as the condition.
        classical_bit: ClassicalBitId,
        /// Required condition value.
        value: bool,
        /// Gate applied when the condition matches.
        gate: Gate,
        /// Target qubit.
        target: QubitId,
    },
}

/// A quantum circuit with explicit widths and validated typed operands.
///
/// The IR is immutable so its invariants cannot be invalidated after
/// construction. Convert to the legacy [`Circuit`] with [`Self::to_circuit`]
/// when calling existing simulation or serialization APIs.
#[derive(Clone, Debug, PartialEq)]
pub struct QuantumIr {
    num_qubits: usize,
    num_classical_bits: usize,
    operations: Vec<IrOperation>,
}

impl QuantumIr {
    /// Validate and lower a legacy circuit into the typed IR.
    ///
    /// Widths are explicit because [`Circuit`] does not retain declared idle
    /// register bits. An empty circuit may have zero-width registers.
    pub fn from_circuit(
        circuit: &Circuit,
        num_qubits: usize,
        num_classical_bits: usize,
    ) -> Result<Self, IrValidationError> {
        if num_classical_bits > MAX_CLASSICAL_BITS {
            return Err(IrValidationError::ClassicalWidthOutOfRange {
                requested: num_classical_bits,
                maximum: MAX_CLASSICAL_BITS,
            });
        }

        let mut operations = Vec::with_capacity(circuit.operations().len());
        for (operation_index, operation) in circuit.operations().iter().enumerate() {
            let qubit = |index| {
                if index < num_qubits {
                    Ok(QubitId(index))
                } else {
                    Err(IrValidationError::QubitOutOfRange {
                        operation_index,
                        qubit: index,
                        num_qubits,
                    })
                }
            };
            let classical_bit = |index| {
                if index < num_classical_bits {
                    Ok(ClassicalBitId(index))
                } else {
                    Err(IrValidationError::ClassicalBitOutOfRange {
                        operation_index,
                        bit: index,
                        num_classical_bits,
                    })
                }
            };
            let pair = |first, second| {
                if first == second {
                    return Err(IrValidationError::RepeatedQubit {
                        operation_index,
                        qubit: first,
                    });
                }
                Ok((qubit(first)?, qubit(second)?))
            };
            let ir_operation = match *operation {
                CircuitOp::SingleQubit { gate, target } => {
                    validate_gate(operation_index, gate)?;
                    IrOperation::Gate {
                        gate,
                        target: qubit(target)?,
                    }
                }
                CircuitOp::Cnot { control, target } => {
                    let (control, target) = pair(control, target)?;
                    IrOperation::Cnot { control, target }
                }
                CircuitOp::Cz { first, second } => {
                    let (first, second) = pair(first, second)?;
                    IrOperation::Cz { first, second }
                }
                CircuitOp::Swap { first, second } => {
                    let (first, second) = pair(first, second)?;
                    IrOperation::Swap { first, second }
                }
                // The IR has no chiral-phase primitive. Lowering to the native
                // decomposition here keeps the IR a faithful description rather
                // than an approximation, and costs nothing downstream because
                // every IR consumer already knows `Cnot` and `Rz`.
                CircuitOp::ChiralPhase {
                    theta,
                    control,
                    target,
                } => {
                    // `pair` validates that the two qubits are distinct and in
                    // range, returning `QubitId`s the IR wants. The decomposition
                    // takes plain indices, so the decomposition is driven from the
                    // original indices and its output is converted back with the
                    // helper the other arms use.
                    let (control_id, target_id) = pair(control, target)?;
                    for native in crate::chiral_phase_decomposition(theta, control, target) {
                        match native {
                            crate::CircuitOp::Cnot { control, target } => {
                                operations.push(IrOperation::Cnot {
                                    control: qubit(control)?,
                                    target: qubit(target)?,
                                });
                            }
                            crate::CircuitOp::SingleQubit { gate, target } => {
                                validate_gate(operation_index, gate)?;
                                operations.push(IrOperation::Gate {
                                    gate,
                                    target: qubit(target)?,
                                });
                            }
                            _ => {}
                        }
                    }
                    let _ = (control_id, target_id);
                    // `ir_operation` is still required to bind, but nothing is
                    // pushed for it: the loop below would push whatever this
                    // arm produced, and the decomposition pushed its own ops.
                    continue;
                }
                CircuitOp::Isometry {
                    ref iso,
                    ref qubits,
                } => {
                    // The IR has no isometry primitive, so every shape lowers
                    // to its multiplexed Ry/Rz/CNOT form here, the same way the
                    // chiral phase does. The error arm is a guard rather than a
                    // routine path: an IR that claims to describe the circuit
                    // must drop nothing, so a shape that could not be lowered
                    // would have to be reported instead of silently approximated.
                    let native =
                        crate::isometry::isometry_decomposition(iso, qubits).map_err(|error| {
                            IrValidationError::IsometryNotLowerable {
                                operation_index,
                                input_qubits: iso.input_qubits(),
                                reason: error.to_string(),
                            }
                        })?;
                    for &q in qubits {
                        if q >= num_qubits {
                            return Err(IrValidationError::IsometryQubitsInvalid {
                                operation_index,
                                reason: format!(
                                    "qubit {q} is outside the {num_qubits}-qubit register"
                                ),
                            });
                        }
                    }
                    for op in native {
                        match op {
                            crate::CircuitOp::Cnot { control, target } => {
                                operations.push(IrOperation::Cnot {
                                    control: qubit(control)?,
                                    target: qubit(target)?,
                                });
                            }
                            crate::CircuitOp::SingleQubit { gate, target } => {
                                validate_gate(operation_index, gate)?;
                                operations.push(IrOperation::Gate {
                                    gate,
                                    target: qubit(target)?,
                                });
                            }
                            _ => {}
                        }
                    }
                    continue;
                }
                CircuitOp::Channel { channel, target } => {
                    validate_channel(operation_index, channel)?;
                    IrOperation::Channel {
                        channel,
                        target: qubit(target)?,
                    }
                }
                CircuitOp::Measure {
                    target,
                    classical_bit: bit,
                } => IrOperation::Measure {
                    target: qubit(target)?,
                    classical_bit: classical_bit(bit)?,
                },
                CircuitOp::ConditionalSingleQubit {
                    classical_bit: bit,
                    value,
                    gate,
                    target,
                } => {
                    if value > 1 {
                        return Err(IrValidationError::InvalidClassicalCondition {
                            operation_index,
                            value,
                        });
                    }
                    validate_gate(operation_index, gate)?;
                    IrOperation::ConditionalGate {
                        classical_bit: classical_bit(bit)?,
                        value: value == 1,
                        gate,
                        target: qubit(target)?,
                    }
                }
            };
            operations.push(ir_operation);
        }

        Ok(Self {
            num_qubits,
            num_classical_bits,
            operations,
        })
    }

    /// Validate typed operations against explicit register widths.
    ///
    /// This is intended for compiler passes that transform an existing IR.
    /// Operands are checked again because IDs copied from another IR may not
    /// belong to these declared widths.
    pub fn from_operations(
        num_qubits: usize,
        num_classical_bits: usize,
        operations: Vec<IrOperation>,
    ) -> Result<Self, IrValidationError> {
        let mut circuit = Circuit::new();
        for operation in operations {
            match operation {
                IrOperation::Gate { gate, target } => circuit.push(gate, target.index()),
                IrOperation::Cnot { control, target } => {
                    circuit.cnot(control.index(), target.index())
                }
                IrOperation::Cz { first, second } => circuit.cz(first.index(), second.index()),
                IrOperation::Swap { first, second } => circuit.swap(first.index(), second.index()),
                IrOperation::Channel { channel, target } => {
                    circuit.channel(target.index(), channel)
                }
                IrOperation::Measure {
                    target,
                    classical_bit,
                } => circuit.measure(target.index(), classical_bit.index()),
                IrOperation::ConditionalGate {
                    classical_bit,
                    value,
                    gate,
                    target,
                } => circuit
                    .operations_mut()
                    .push(CircuitOp::ConditionalSingleQubit {
                        classical_bit: classical_bit.index(),
                        value: u8::from(value),
                        gate,
                        target: target.index(),
                    }),
            }
        }
        Self::from_circuit(&circuit, num_qubits, num_classical_bits)
    }

    /// Return the declared qubit-register width.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Return the declared classical-register width.
    pub fn num_classical_bits(&self) -> usize {
        self.num_classical_bits
    }

    /// Return the validated operations in execution order.
    pub fn operations(&self) -> &[IrOperation] {
        &self.operations
    }

    /// Lower this validated IR to the existing circuit representation.
    pub fn to_circuit(&self) -> Circuit {
        let mut circuit = Circuit::new();
        for operation in &self.operations {
            match *operation {
                IrOperation::Gate { gate, target } => circuit.push(gate, target.index()),
                IrOperation::Cnot { control, target } => {
                    circuit.cnot(control.index(), target.index())
                }
                IrOperation::Cz { first, second } => circuit.cz(first.index(), second.index()),
                IrOperation::Swap { first, second } => circuit.swap(first.index(), second.index()),
                IrOperation::Channel { channel, target } => {
                    circuit.channel(target.index(), channel)
                }
                IrOperation::Measure {
                    target,
                    classical_bit,
                } => circuit.measure(target.index(), classical_bit.index()),
                IrOperation::ConditionalGate {
                    classical_bit,
                    value,
                    gate,
                    target,
                } => circuit.if_classical_bit(
                    classical_bit.index(),
                    u8::from(value),
                    gate,
                    target.index(),
                ),
            }
        }
        circuit
    }

    /// Analyze deterministic ASAP logical scheduling without gate durations.
    ///
    /// Operations sharing a qubit or classical resource remain ordered.
    /// Disjoint operations may share a layer. A conditional gate creates a
    /// conservative control-flow barrier: later operations cannot move into
    /// any earlier layer, and later conditional operations remain serialized.
    pub fn logical_schedule(&self) -> LogicalSchedule {
        let mut qubit_ready = vec![0usize; self.num_qubits];
        let mut classical_ready = vec![0usize; self.num_classical_bits];
        let mut qubit_depth = vec![0usize; self.num_qubits];
        let mut classical_depth = vec![0usize; self.num_classical_bits];
        let mut operation_layers = Vec::with_capacity(self.operations.len());
        let mut layers: Vec<Vec<usize>> = Vec::new();
        let mut control_flow_barrier = 0usize;
        let mut control_flow_barriers = 0usize;

        for (operation_index, operation) in self.operations.iter().enumerate() {
            let layer = match *operation {
                IrOperation::Gate { target, .. } | IrOperation::Channel { target, .. } => {
                    qubit_ready[target.index()].max(control_flow_barrier)
                }
                IrOperation::Cnot { control, target } => qubit_ready[control.index()]
                    .max(qubit_ready[target.index()])
                    .max(control_flow_barrier),
                IrOperation::Cz { first, second } | IrOperation::Swap { first, second } => {
                    qubit_ready[first.index()]
                        .max(qubit_ready[second.index()])
                        .max(control_flow_barrier)
                }
                IrOperation::Measure {
                    target,
                    classical_bit,
                } => qubit_ready[target.index()]
                    .max(classical_ready[classical_bit.index()])
                    .max(control_flow_barrier),
                IrOperation::ConditionalGate {
                    classical_bit,
                    target,
                    ..
                } => {
                    control_flow_barriers += 1;
                    qubit_ready[target.index()]
                        .max(classical_ready[classical_bit.index()])
                        .max(control_flow_barrier)
                }
            };

            while layers.len() <= layer {
                layers.push(Vec::new());
            }
            layers[layer].push(operation_index);
            operation_layers.push(layer);

            match *operation {
                IrOperation::Gate { target, .. } | IrOperation::Channel { target, .. } => {
                    qubit_ready[target.index()] = layer + 1;
                    qubit_depth[target.index()] = layer + 1;
                }
                IrOperation::Cnot { control, target } => {
                    qubit_ready[control.index()] = layer + 1;
                    qubit_ready[target.index()] = layer + 1;
                    qubit_depth[control.index()] = layer + 1;
                    qubit_depth[target.index()] = layer + 1;
                }
                IrOperation::Cz { first, second } | IrOperation::Swap { first, second } => {
                    qubit_ready[first.index()] = layer + 1;
                    qubit_ready[second.index()] = layer + 1;
                    qubit_depth[first.index()] = layer + 1;
                    qubit_depth[second.index()] = layer + 1;
                }
                IrOperation::Measure {
                    target,
                    classical_bit,
                } => {
                    qubit_ready[target.index()] = layer + 1;
                    classical_ready[classical_bit.index()] = layer + 1;
                    qubit_depth[target.index()] = layer + 1;
                    classical_depth[classical_bit.index()] = layer + 1;
                }
                IrOperation::ConditionalGate {
                    classical_bit,
                    target,
                    ..
                } => {
                    qubit_ready[target.index()] = layer + 1;
                    classical_ready[classical_bit.index()] = layer + 1;
                    qubit_depth[target.index()] = layer + 1;
                    classical_depth[classical_bit.index()] = layer + 1;
                    control_flow_barrier = layer + 1;
                }
            }
        }

        let max_parallelism = layers.iter().map(Vec::len).max().unwrap_or(0);
        let frontier = layers.last().cloned().unwrap_or_default();
        LogicalSchedule {
            depth: layers.len(),
            qubit_depth,
            classical_bit_depth: classical_depth,
            operation_layers,
            layers,
            frontier,
            max_parallelism,
            control_flow_barriers,
        }
    }
}

/// Device-independent ASAP logical scheduling analysis.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LogicalSchedule {
    /// Number of logical operation layers.
    pub depth: usize,
    /// Latest layer plus one for each declared qubit resource.
    pub qubit_depth: Vec<usize>,
    /// Latest layer plus one for each declared classical resource.
    pub classical_bit_depth: Vec<usize>,
    /// Zero-based layer assigned to each original operation.
    pub operation_layers: Vec<usize>,
    /// Operation indices grouped into deterministic ASAP layers.
    pub layers: Vec<Vec<usize>>,
    /// Operation indices in the final layer.
    pub frontier: Vec<usize>,
    /// Largest number of operations in any layer.
    pub max_parallelism: usize,
    /// Number of conservative control-flow barriers.
    pub control_flow_barriers: usize,
}

/// Builder for creating a [`QuantumIr`] directly with explicit register widths.
///
/// The builder accepts legacy integer indices at its input boundary; [`Self::build`]
/// validates them and returns an immutable IR with typed operands.
#[derive(Clone, Debug)]
pub struct QuantumIrBuilder {
    circuit: Circuit,
    num_qubits: usize,
    num_classical_bits: usize,
}

impl QuantumIrBuilder {
    /// Create an empty circuit builder with the given declared register widths.
    pub fn new(num_qubits: usize, num_classical_bits: usize) -> Self {
        Self {
            circuit: Circuit::new(),
            num_qubits,
            num_classical_bits,
        }
    }

    /// Append a one-qubit gate.
    pub fn gate(&mut self, gate: Gate, target: usize) -> &mut Self {
        self.circuit.push(gate, target);
        self
    }

    /// Append a controlled-X gate.
    pub fn cnot(&mut self, control: usize, target: usize) -> &mut Self {
        self.circuit.cnot(control, target);
        self
    }

    /// Append a controlled-Z gate.
    pub fn cz(&mut self, first: usize, second: usize) -> &mut Self {
        self.circuit.cz(first, second);
        self
    }

    /// Append a SWAP gate.
    pub fn swap(&mut self, first: usize, second: usize) -> &mut Self {
        self.circuit.swap(first, second);
        self
    }

    /// Append a simulator noise channel.
    pub fn channel(&mut self, channel: NoiseChannel, target: usize) -> &mut Self {
        self.circuit.channel(target, channel);
        self
    }

    /// Append a projective measurement into a classical bit.
    pub fn measure(&mut self, target: usize, classical_bit: usize) -> &mut Self {
        self.circuit.measure(target, classical_bit);
        self
    }

    /// Append a classically conditioned one-qubit gate.
    pub fn conditional_gate(
        &mut self,
        classical_bit: usize,
        value: u8,
        gate: Gate,
        target: usize,
    ) -> &mut Self {
        self.circuit
            .operations_mut()
            .push(CircuitOp::ConditionalSingleQubit {
                classical_bit,
                value,
                gate,
                target,
            });
        self
    }

    /// Validate the accumulated operations and return an immutable typed IR.
    pub fn build(&self) -> Result<QuantumIr, IrValidationError> {
        QuantumIr::from_circuit(&self.circuit, self.num_qubits, self.num_classical_bits)
    }
}

/// Validation failure while converting a legacy circuit into [`QuantumIr`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IrValidationError {
    /// An operation refers to a qubit outside the declared register.
    QubitOutOfRange {
        /// Operation position in the input circuit.
        operation_index: usize,
        /// Referenced qubit index.
        qubit: usize,
        /// Declared qubit width.
        num_qubits: usize,
    },
    /// An operation refers to a classical bit outside the declared register.
    ClassicalBitOutOfRange {
        /// Operation position in the input circuit.
        operation_index: usize,
        /// Referenced classical-bit index.
        bit: usize,
        /// Declared classical-bit width.
        num_classical_bits: usize,
    },
    /// The declared classical width exceeds the current simulator limit.
    ClassicalWidthOutOfRange {
        /// Requested classical width.
        requested: usize,
        /// Maximum supported classical width.
        maximum: usize,
    },
    /// A two-qubit operation refers to the same qubit twice.
    RepeatedQubit {
        /// Operation position in the input circuit.
        operation_index: usize,
        /// Repeated qubit index.
        qubit: usize,
    },
    /// A rotation gate contains a non-finite angle.
    NonFiniteGateParameter {
        /// Operation position in the input circuit.
        operation_index: usize,
    },
    /// A noise channel contains a non-finite or out-of-domain parameter.
    InvalidNoiseParameter {
        /// Operation position in the input circuit.
        operation_index: usize,
    },
    /// A legacy classical condition is not a single-bit value.
    InvalidClassicalCondition {
        /// Operation position in the input circuit.
        operation_index: usize,
        /// Invalid condition value.
        value: u8,
    },
    /// An isometry cannot be lowered to native operations.
    IsometryNotLowerable {
        /// Operation position in the input circuit.
        operation_index: usize,
        /// Input qubit count of the isometry.
        input_qubits: usize,
        /// Why the lowering failed.
        reason: String,
    },
    /// An isometry lists a qubit outside the declared register, or repeats one.
    IsometryQubitsInvalid {
        /// Operation position in the input circuit.
        operation_index: usize,
        /// Description of the problem.
        reason: String,
    },
}

impl fmt::Display for IrValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::QubitOutOfRange {
                operation_index,
                qubit,
                num_qubits,
            } => write!(
                f,
                "operation {operation_index} uses qubit {qubit}, outside the declared {num_qubits}-qubit register"
            ),
            Self::ClassicalBitOutOfRange {
                operation_index,
                bit,
                num_classical_bits,
            } => write!(
                f,
                "operation {operation_index} uses classical bit {bit}, outside the declared {num_classical_bits}-bit register"
            ),
            Self::ClassicalWidthOutOfRange { requested, maximum } => write!(
                f,
                "declared classical width {requested} exceeds the supported maximum of {maximum}"
            ),
            Self::RepeatedQubit {
                operation_index,
                qubit,
            } => write!(
                f,
                "operation {operation_index} uses qubit {qubit} for both operands"
            ),
            Self::NonFiniteGateParameter { operation_index } => {
                write!(
                    f,
                    "operation {operation_index} has a non-finite gate parameter"
                )
            }
            Self::InvalidNoiseParameter { operation_index } => {
                write!(
                    f,
                    "operation {operation_index} has an invalid noise parameter"
                )
            }
            Self::InvalidClassicalCondition {
                operation_index,
                value,
            } => write!(
                f,
                "operation {operation_index} has classical condition value {value}; expected 0 or 1"
            ),
            Self::IsometryNotLowerable {
                operation_index,
                input_qubits,
                reason,
            } => write!(
                f,
                "operation {operation_index} is a {input_qubits}-input isometry that cannot be lowered to native operations: {reason}"
            ),
            Self::IsometryQubitsInvalid {
                operation_index,
                reason,
            } => write!(
                f,
                "operation {operation_index} has invalid isometry qubits: {reason}"
            ),
        }
    }
}

impl Error for IrValidationError {}

fn validate_gate(operation_index: usize, gate: Gate) -> Result<(), IrValidationError> {
    if gate.params().iter().any(|parameter| !parameter.is_finite()) {
        Err(IrValidationError::NonFiniteGateParameter { operation_index })
    } else {
        Ok(())
    }
}

fn validate_channel(
    operation_index: usize,
    channel: NoiseChannel,
) -> Result<(), IrValidationError> {
    let valid = match channel {
        NoiseChannel::Depolarizing { probability } => gamma_or_probability_valid(probability),
        NoiseChannel::AmplitudeDamping { gamma } | NoiseChannel::PhaseDamping { gamma } => {
            gamma_or_probability_valid(gamma)
        }
        NoiseChannel::ThermalDamping {
            gamma_down,
            beta_delta,
        } => gamma_or_probability_valid(gamma_down) && beta_delta.is_finite() && beta_delta >= 0.0,
    };
    if valid {
        Ok(())
    } else {
        Err(IrValidationError::InvalidNoiseParameter { operation_index })
    }
}

fn gamma_or_probability_valid(value: f64) -> bool {
    value.is_finite() && (0.0..=1.0).contains(&value)
}
