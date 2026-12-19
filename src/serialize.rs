//! Circuit serialization (JSON, QASM, binary).
//!
//! Provides save/load functionality for circuits in multiple formats.

use crate::quantum_ir::{IrOperation, IrValidationError, QuantumIr};
use crate::{Circuit, CircuitOp, Complex64, Gate};
use serde::{Deserialize, Serialize};

/// Serialized circuit format (JSON-compatible).
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct SerializedCircuit {
    /// Number of qubits in the circuit.
    pub num_qubits: usize,
    /// Number of classical bits in the circuit.
    pub num_classical_bits: usize,
    /// Circuit operations in execution order.
    pub operations: Vec<SerializedOp>,
}

/// Serialized operation.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(tag = "type")]
pub enum SerializedOp {
    /// A single-qubit gate applied to one target.
    #[serde(rename = "single")]
    SingleQubit {
        /// Gate name (for example `H`, `X`, or `Rx`).
        gate: String,
        /// Target qubit index.
        target: usize,
        /// Gate parameters such as rotation angles.
        params: Vec<f64>,
    },
    /// A controlled-X gate.
    #[serde(rename = "cx")]
    Cnot {
        /// Control qubit index.
        control: usize,
        /// Target qubit index.
        target: usize,
    },
    /// A controlled-Z gate.
    #[serde(rename = "cz")]
    Cz {
        /// First qubit index.
        first: usize,
        /// Second qubit index.
        second: usize,
    },
    /// A Chiral Phase Shift.
    ///
    /// Serialized as itself rather than as its decomposition, so a round trip
    /// restores the gate the caller built instead of four native gates they did
    /// not write.
    #[serde(rename = "cps")]
    ChiralPhase {
        /// Rotation angle, in radians.
        theta: f64,
        /// Control qubit, whose `|0>` branch carries the rotation.
        control: usize,
        /// Target qubit the rotation acts on.
        target: usize,
    },
    /// A SWAP gate.
    #[serde(rename = "swap")]
    Swap {
        /// First qubit index.
        first: usize,
        /// Second qubit index.
        second: usize,
    },
    /// A measurement of a qubit into a classical bit.
    #[serde(rename = "measure")]
    Measure {
        /// Measured qubit index.
        target: usize,
        /// Destination classical bit index.
        classical_bit: usize,
    },
    /// A single-qubit gate applied when a classical bit equals `value`.
    #[serde(rename = "conditional")]
    ConditionalSingleQubit {
        /// Classical bit to test.
        classical_bit: usize,
        /// Value the classical bit must equal.
        value: u8,
        /// Gate name (for example `H`, `X`, or `Rx`).
        gate: String,
        /// Target qubit index.
        target: usize,
        /// Gate parameters such as rotation angles.
        params: Vec<f64>,
    },
    /// A noise channel applied to one qubit.
    #[serde(rename = "channel")]
    Channel {
        /// Noise channel name (for example `Depolarizing`).
        channel: String,
        /// Target qubit index.
        target: usize,
        /// Channel parameters such as probabilities.
        params: Vec<f64>,
    },
    /// A state-preparation isometry.
    ///
    /// Serialized as its matrix rather than its decomposition, so a round trip
    /// restores the exact isometry the caller built. Rebuilding re-runs the
    /// orthonormality check, so a hand-edited file cannot smuggle in a
    /// non-isometry.
    #[serde(rename = "isometry")]
    Isometry {
        /// Input qubit count `n`.
        input_qubits: usize,
        /// Output qubit count `m`.
        output_qubits: usize,
        /// Qubits the isometry acts on, local bit `t` mapped to `qubits[t]`.
        qubits: Vec<usize>,
        /// Row-major entries, `2^output_qubits` rows by `2^input_qubits` columns.
        entries: Vec<Complex64>,
    },
}

impl Circuit {
    /// Serialize circuit to JSON string.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        let serialized = self.to_serialized()?;
        serde_json::to_string_pretty(&serialized)
    }

    /// Serialize circuit to compact JSON bytes.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        let serialized = self.to_serialized()?;
        serde_json::to_vec(&serialized)
    }

    /// Convert to serializable format.
    fn to_serialized(&self) -> Result<SerializedCircuit, serde_json::Error> {
        // Count qubits and classical bits from operations
        let mut max_qubit = 0;
        let mut max_cbit = 0;

        for op in self.operations() {
            match op {
                crate::CircuitOp::SingleQubit { target, .. } => {
                    max_qubit = max_qubit.max(*target);
                }
                crate::CircuitOp::Cnot { control, target } => {
                    max_qubit = max_qubit.max(*control).max(*target);
                }
                crate::CircuitOp::Cz { first, second } => {
                    max_qubit = max_qubit.max(*first).max(*second);
                }
                crate::CircuitOp::Swap { first, second } => {
                    max_qubit = max_qubit.max(*first).max(*second);
                }
                crate::CircuitOp::ChiralPhase {
                    control, target, ..
                } => {
                    max_qubit = max_qubit.max(*control).max(*target);
                }
                crate::CircuitOp::Isometry { qubits, .. } => {
                    for &q in qubits {
                        max_qubit = max_qubit.max(q);
                    }
                }
                crate::CircuitOp::Measure {
                    target,
                    classical_bit,
                } => {
                    max_qubit = max_qubit.max(*target);
                    max_cbit = max_cbit.max(*classical_bit);
                }
                crate::CircuitOp::ConditionalSingleQubit {
                    classical_bit,
                    target,
                    ..
                } => {
                    max_qubit = max_qubit.max(*target);
                    max_cbit = max_cbit.max(*classical_bit);
                }
                crate::CircuitOp::Channel { target, .. } => {
                    max_qubit = max_qubit.max(*target);
                }
            }
        }

        let num_qubits = max_qubit + 1;
        let num_classical_bits = max_cbit + 1;

        let mut operations = Vec::new();
        for op in self.operations() {
            operations.push(serialize_op(op)?);
        }

        Ok(SerializedCircuit {
            num_qubits,
            num_classical_bits,
            operations,
        })
    }

    /// Deserialize circuit from JSON string.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let serialized: SerializedCircuit = serde_json::from_str(json)?;
        serialized.to_circuit()
    }

    /// Deserialize circuit from JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        let serialized: SerializedCircuit = serde_json::from_slice(bytes)?;
        serialized.to_circuit()
    }
}

impl SerializedCircuit {
    /// Convert back to Circuit.
    pub fn to_circuit(&self) -> Result<Circuit, serde_json::Error> {
        let mut circuit = Circuit::new();

        for op in &self.operations {
            match op {
                SerializedOp::SingleQubit {
                    gate: gate_name,
                    target,
                    params,
                } => {
                    let gate = deserialize_gate(gate_name, params)?;
                    circuit.push(gate, *target);
                }
                SerializedOp::Cnot { control, target } => {
                    circuit.cnot(*control, *target);
                }
                SerializedOp::Cz { first, second } => {
                    circuit.cz(*first, *second);
                }
                SerializedOp::Swap { first, second } => {
                    circuit.swap(*first, *second);
                }
                // Serialized as itself, so the round trip restores the gate the
                // caller built rather than four native gates they did not write.
                SerializedOp::ChiralPhase {
                    theta,
                    control,
                    target,
                } => {
                    circuit.chiral_phase(*theta, *control, *target);
                }
                SerializedOp::Isometry {
                    input_qubits,
                    output_qubits,
                    qubits,
                    entries,
                } => {
                    let iso = crate::isometry::Isometry::new(
                        entries.clone(),
                        1usize << output_qubits,
                        1usize << input_qubits,
                    )
                    .map_err(|error| invalid_serialized_data(error.to_string()))?;
                    circuit.isometry(iso, qubits);
                }
                SerializedOp::Measure {
                    target,
                    classical_bit,
                } => {
                    circuit.measure(*target, *classical_bit);
                }
                SerializedOp::ConditionalSingleQubit {
                    classical_bit,
                    value,
                    gate: gate_name,
                    target,
                    params,
                } => {
                    let gate = deserialize_gate(gate_name, params)?;
                    circuit.if_classical_bit(*classical_bit, *value, gate, *target);
                }
                SerializedOp::Channel {
                    channel: chan_name,
                    target,
                    params,
                } => {
                    let channel = deserialize_channel(chan_name, params)?;
                    circuit.channel(*target, channel);
                }
            }
        }

        Ok(circuit)
    }

    /// Validate and convert this document into a typed circuit IR.
    ///
    /// Unlike [`Self::to_circuit`], this preserves the declared register
    /// widths and rejects operations that violate them.
    pub fn to_quantum_ir(&self) -> Result<QuantumIr, serde_json::Error> {
        if let Some(value) = self
            .operations
            .iter()
            .find_map(|operation| match operation {
                SerializedOp::ConditionalSingleQubit { value, .. } if *value > 1 => Some(*value),
                _ => None,
            })
        {
            return Err(invalid_serialized_data(format!(
                "classical condition value {value} is not binary"
            )));
        }
        for operation in &self.operations {
            match operation {
                SerializedOp::SingleQubit { gate, params, .. }
                | SerializedOp::ConditionalSingleQubit { gate, params, .. } => {
                    validate_gate_parameter_arity(gate, params)?;
                }
                SerializedOp::Channel {
                    channel, params, ..
                } => validate_channel_parameter_arity(channel, params)?,
                _ => {}
            }
        }

        let circuit = self.to_circuit()?;
        QuantumIr::from_circuit(&circuit, self.num_qubits, self.num_classical_bits)
            .map_err(validation_error)
    }
}

impl QuantumIr {
    /// Serialize the typed IR to pretty-printed JSON, including idle register
    /// widths.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&self.to_serialized()?)
    }

    /// Serialize the typed IR to compact JSON bytes, including idle register
    /// widths.
    pub fn to_json_bytes(&self) -> Result<Vec<u8>, serde_json::Error> {
        serde_json::to_vec(&self.to_serialized()?)
    }

    /// Deserialize and validate a typed circuit IR from JSON.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let serialized: SerializedCircuit = serde_json::from_str(json)?;
        serialized.to_quantum_ir()
    }

    /// Deserialize and validate a typed circuit IR from JSON bytes.
    pub fn from_json_bytes(bytes: &[u8]) -> Result<Self, serde_json::Error> {
        let serialized: SerializedCircuit = serde_json::from_slice(bytes)?;
        serialized.to_quantum_ir()
    }

    fn to_serialized(&self) -> Result<SerializedCircuit, serde_json::Error> {
        let operations = self
            .operations()
            .iter()
            .map(|operation| {
                let operation = match *operation {
                    IrOperation::Gate { gate, target } => CircuitOp::SingleQubit {
                        gate,
                        target: target.index(),
                    },
                    IrOperation::Cnot { control, target } => CircuitOp::Cnot {
                        control: control.index(),
                        target: target.index(),
                    },
                    IrOperation::Cz { first, second } => CircuitOp::Cz {
                        first: first.index(),
                        second: second.index(),
                    },
                    IrOperation::Swap { first, second } => CircuitOp::Swap {
                        first: first.index(),
                        second: second.index(),
                    },
                    IrOperation::Channel { channel, target } => CircuitOp::Channel {
                        channel,
                        target: target.index(),
                    },
                    IrOperation::Measure {
                        target,
                        classical_bit,
                    } => CircuitOp::Measure {
                        target: target.index(),
                        classical_bit: classical_bit.index(),
                    },
                    IrOperation::ConditionalGate {
                        classical_bit,
                        value,
                        gate,
                        target,
                    } => CircuitOp::ConditionalSingleQubit {
                        classical_bit: classical_bit.index(),
                        value: u8::from(value),
                        gate,
                        target: target.index(),
                    },
                };
                serialize_op(&operation)
            })
            .collect::<Result<Vec<_>, _>>()?;

        Ok(SerializedCircuit {
            num_qubits: self.num_qubits(),
            num_classical_bits: self.num_classical_bits(),
            operations,
        })
    }
}

/// Serialize a CircuitOp to SerializedOp.
fn serialize_op(op: &CircuitOp) -> Result<SerializedOp, serde_json::Error> {
    use CircuitOp::*;
    Ok(match op {
        SingleQubit { gate, target } => {
            let (gate_name, params) = gate_to_serialized(gate);
            SerializedOp::SingleQubit {
                gate: gate_name,
                target: *target,
                params,
            }
        }
        Cnot { control, target } => SerializedOp::Cnot {
            control: *control,
            target: *target,
        },
        Cz { first, second } => SerializedOp::Cz {
            first: *first,
            second: *second,
        },
        Swap { first, second } => SerializedOp::Swap {
            first: *first,
            second: *second,
        },
        // No `SerializedOp` variant exists for the chiral phase, so it round-trips
        // as its native decomposition rather than being silently dropped: a file
        // that reads back as four gates is a faithful description, and a file
        // that reads back as nothing is not.
        ChiralPhase {
            theta,
            control,
            target,
        } => SerializedOp::ChiralPhase {
            theta: *theta,
            control: *control,
            target: *target,
        },
        Isometry { iso, qubits } => SerializedOp::Isometry {
            input_qubits: iso.input_qubits(),
            output_qubits: iso.output_qubits(),
            qubits: qubits.clone(),
            entries: iso.entries().to_vec(),
        },
        Measure {
            target,
            classical_bit,
        } => SerializedOp::Measure {
            target: *target,
            classical_bit: *classical_bit,
        },
        ConditionalSingleQubit {
            classical_bit,
            value,
            gate,
            target,
        } => {
            let (gate_name, params) = gate_to_serialized(gate);
            SerializedOp::ConditionalSingleQubit {
                classical_bit: *classical_bit,
                value: *value,
                gate: gate_name,
                target: *target,
                params,
            }
        }
        Channel { channel, target } => {
            let (chan_name, params) = channel_to_serialized(channel);
            SerializedOp::Channel {
                channel: chan_name,
                target: *target,
                params,
            }
        }
    })
}

/// Convert Gate to (name, params).
fn gate_to_serialized(gate: &Gate) -> (String, Vec<f64>) {
    use Gate::*;
    match gate {
        I => ("I".to_string(), vec![]),
        X => ("X".to_string(), vec![]),
        Y => ("Y".to_string(), vec![]),
        Z => ("Z".to_string(), vec![]),
        H => ("H".to_string(), vec![]),
        S => ("S".to_string(), vec![]),
        Sdg => ("Sdg".to_string(), vec![]),
        T => ("T".to_string(), vec![]),
        Tdg => ("Tdg".to_string(), vec![]),
        Rx(a) => ("Rx".to_string(), vec![*a]),
        Ry(a) => ("Ry".to_string(), vec![*a]),
        Rz(a) => ("Rz".to_string(), vec![*a]),
    }
}

/// Convert NoiseChannel to (name, params).
fn channel_to_serialized(channel: &crate::NoiseChannel) -> (String, Vec<f64>) {
    use crate::NoiseChannel::*;
    match channel {
        Depolarizing { probability } => ("Depolarizing".to_string(), vec![*probability]),
        AmplitudeDamping { gamma } => ("AmplitudeDamping".to_string(), vec![*gamma]),
        PhaseDamping { gamma } => ("PhaseDamping".to_string(), vec![*gamma]),
        ThermalDamping {
            gamma_down,
            beta_delta,
        } => ("ThermalDamping".to_string(), vec![*gamma_down, *beta_delta]),
    }
}

/// Convert SerializedOp back to Gate (for deserialization).
fn deserialize_gate(name: &str, params: &[f64]) -> Result<Gate, serde_json::Error> {
    use Gate::*;
    Ok(match name {
        "I" => I,
        "X" => X,
        "Y" => Y,
        "Z" => Z,
        "H" => H,
        "S" => S,
        "Sdg" => Sdg,
        "T" => T,
        "Tdg" => Tdg,
        "Rx" => Rx(*params.first().unwrap_or(&0.0)),
        "Ry" => Ry(*params.first().unwrap_or(&0.0)),
        "Rz" => Rz(*params.first().unwrap_or(&0.0)),
        _ => unreachable!("gate name and parameter count were checked above"),
    })
}

/// Convert SerializedOp back to NoiseChannel (for deserialization).
fn deserialize_channel(
    name: &str,
    params: &[f64],
) -> Result<crate::NoiseChannel, serde_json::Error> {
    use crate::NoiseChannel::*;
    Ok(match name {
        "Depolarizing" => Depolarizing {
            probability: *params.first().unwrap_or(&0.0),
        },
        "AmplitudeDamping" => AmplitudeDamping {
            gamma: *params.first().unwrap_or(&0.0),
        },
        "PhaseDamping" => PhaseDamping {
            gamma: *params.first().unwrap_or(&0.0),
        },
        "ThermalDamping" => ThermalDamping {
            gamma_down: *params.first().unwrap_or(&0.0),
            beta_delta: *params.get(1).unwrap_or(&0.0),
        },
        _ => unreachable!("channel name and parameter count were checked above"),
    })
}

fn validate_gate_parameter_arity(name: &str, params: &[f64]) -> Result<(), serde_json::Error> {
    let expected = match name {
        "Rx" | "Ry" | "Rz" => 1,
        "I" | "X" | "Y" | "Z" | "H" | "S" | "Sdg" | "T" | "Tdg" => 0,
        _ => {
            return Err(invalid_serialized_data(format!("unknown gate: {name}")));
        }
    };
    validate_parameter_arity("gate", name, params.len(), expected)
}

fn validate_channel_parameter_arity(name: &str, params: &[f64]) -> Result<(), serde_json::Error> {
    let expected = match name {
        "Depolarizing" | "AmplitudeDamping" | "PhaseDamping" => 1,
        "ThermalDamping" => 2,
        _ => {
            return Err(invalid_serialized_data(format!(
                "unknown noise channel: {name}"
            )));
        }
    };
    validate_parameter_arity("noise channel", name, params.len(), expected)
}

fn validate_parameter_arity(
    kind: &str,
    name: &str,
    actual: usize,
    expected: usize,
) -> Result<(), serde_json::Error> {
    if actual == expected {
        Ok(())
    } else {
        Err(invalid_serialized_data(format!(
            "{kind} {name} expects {expected} parameter(s), received {actual}"
        )))
    }
}

fn invalid_serialized_data(message: impl Into<String>) -> serde_json::Error {
    serde_json::Error::io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

fn validation_error(error: IrValidationError) -> serde_json::Error {
    invalid_serialized_data(error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_serialize_circuit() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::X, 0);
        circuit.cnot(0, 1);
        circuit.measure(0, 0);
        circuit.measure(1, 1);

        let json = circuit.to_json().unwrap();
        assert!(json.contains("H"));
        assert!(json.contains("X"));
        assert!(json.contains("cx"));
        assert!(json.contains("measure"));
    }

    #[test]
    fn test_serialize_gate() {
        assert_eq!(gate_to_serialized(&Gate::H), ("H".to_string(), vec![]));
        assert_eq!(
            gate_to_serialized(&Gate::Rx(1.57)),
            ("Rx".to_string(), vec![1.57])
        );
        assert_eq!(
            gate_to_serialized(&Gate::Rx(0.0)),
            ("Rx".to_string(), vec![0.0])
        );
    }

    #[test]
    fn test_serialize_channel() {
        use crate::NoiseChannel::*;
        assert_eq!(
            channel_to_serialized(&Depolarizing { probability: 0.1 }),
            ("Depolarizing".to_string(), vec![0.1])
        );
        assert_eq!(
            channel_to_serialized(&AmplitudeDamping { gamma: 0.2 }),
            ("AmplitudeDamping".to_string(), vec![0.2])
        );
    }

    #[test]
    fn test_round_trip_serialization() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::Rx(1.57), 0);
        circuit.cnot(0, 1);
        circuit.cz(0, 1);
        circuit.swap(0, 1);
        circuit.measure(0, 0);
        circuit.measure(1, 1);
        circuit.if_classical_bit(0, 1, Gate::X, 1);
        circuit.channel(0, crate::NoiseChannel::Depolarizing { probability: 0.1 });
        circuit.channel(1, crate::NoiseChannel::AmplitudeDamping { gamma: 0.05 });

        let json = circuit.to_json().unwrap();
        let restored = Circuit::from_json(&json).unwrap();

        let orig_json = circuit.to_json().unwrap();
        let restored_json = restored.to_json().unwrap();
        assert_eq!(orig_json, restored_json);
    }

    #[test]
    fn typed_ir_json_round_trip_preserves_idle_register_widths() {
        let ir = QuantumIr::from_circuit(&Circuit::new(), 4, 3).unwrap();
        let json = ir.to_json().unwrap();
        let restored = QuantumIr::from_json(&json).unwrap();

        assert_eq!(restored, ir);
        assert_eq!(restored.num_qubits(), 4);
        assert_eq!(restored.num_classical_bits(), 3);
        assert_eq!(
            QuantumIr::from_json_bytes(&ir.to_json_bytes().unwrap()).unwrap(),
            ir
        );
    }

    #[test]
    fn typed_ir_json_rejects_malformed_operands_conditions_and_parameters() {
        for json in [
            r#"{"num_qubits":1,"num_classical_bits":0,"operations":[{"type":"single","gate":"H","target":1,"params":[]}]}"#,
            r#"{"num_qubits":1,"num_classical_bits":1,"operations":[{"type":"conditional","classical_bit":0,"value":2,"gate":"X","target":0,"params":[]}]}"#,
            r#"{"num_qubits":1,"num_classical_bits":0,"operations":[{"type":"single","gate":"Rx","target":0,"params":[]}]}"#,
            r#"{"num_qubits":1,"num_classical_bits":0,"operations":[{"type":"channel","channel":"Depolarizing","target":0,"params":[]}]}"#,
            r#"{"num_qubits":1,"num_classical_bits":0,"operations":[{"type":"single","gate":"UnknownGate","target":0,"params":[]}]}"#,
            r#"{"num_qubits":1,"num_classical_bits":0,"operations":[{"type":"channel","channel":"UnknownChannel","target":0,"params":[]}]}"#,
        ] {
            assert!(
                QuantumIr::from_json(json).is_err(),
                "expected invalid document to fail: {json}"
            );
        }
    }
}
