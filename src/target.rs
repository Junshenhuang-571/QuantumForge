//! Target-neutral topology and two-qubit-basis lowering.
//!
//! These types describe constraints for a compiler transformation. They do
//! not identify a vendor, calibrate gates, schedule pulses, or establish that
//! a generated artifact is executable on physical hardware.

use crate::optimizer::{
    CircuitCostModel, CircuitCostProfile, CouplingMap, EquivalenceCheckError, OptimizeConfig,
    OptimizeResult, RoutingError, optimize_circuit, try_route_to_hardware,
    verify_unitary_equivalent,
};
use crate::quantum_ir::{IrOperation, IrValidationError, LogicalSchedule, QuantumIr};
use crate::{CircuitOp, Gate};
use serde::{Deserialize, Serialize};
use std::error::Error;
use std::fmt;

/// Supported native entangling-gate basis for target lowering.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EntanglerBasis {
    /// Controlled-X is the native two-qubit operation.
    Cnot,
    /// Controlled-Z is the native two-qubit operation.
    Cz,
}

/// Initial logical-to-physical placement strategy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InitialPlacement {
    /// Preserve logical indices as physical indices.
    #[default]
    Identity,
    /// Rank logical interaction degree against physical coupling degree.
    InteractionDegree,
    /// Improve the initial placement using the router's exact inserted-SWAP
    /// count as a local-search objective, or, when the target carries a
    /// calibration snapshot, minimize expected log-error first and SWAP count
    /// only to break ties.
    SwapCount,
}

/// A bounded canonical one-qubit target basis.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OneQubitBasis {
    /// RZ rotations plus H (and I where identity is omitted).
    RzH,
}

/// One-qubit operation families a target profile can accept.
///
/// Rotation angles remain operation parameters; this enum describes support
/// for the corresponding gate family.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SingleQubitGate {
    /// Identity.
    I,
    /// Pauli X.
    X,
    /// Pauli Y.
    Y,
    /// Pauli Z.
    Z,
    /// Hadamard.
    H,
    /// S phase gate.
    S,
    /// Adjoint S phase gate.
    Sdg,
    /// T phase gate.
    T,
    /// Adjoint T phase gate.
    Tdg,
    /// Rotation around X.
    Rx,
    /// Rotation around Y.
    Ry,
    /// Rotation around Z.
    Rz,
}

impl From<Gate> for SingleQubitGate {
    fn from(gate: Gate) -> Self {
        match gate {
            Gate::I => Self::I,
            Gate::X => Self::X,
            Gate::Y => Self::Y,
            Gate::Z => Self::Z,
            Gate::H => Self::H,
            Gate::S => Self::S,
            Gate::Sdg => Self::Sdg,
            Gate::T => Self::T,
            Gate::Tdg => Self::Tdg,
            Gate::Rx(_) => Self::Rx,
            Gate::Ry(_) => Self::Ry,
            Gate::Rz(_) => Self::Rz,
        }
    }
}

/// A validated device-neutral topology, native entangler constraint, and
/// optional calibration snapshot.
///
/// The calibration is data the caller supplies, mirroring a device snapshot;
/// nothing here fetches it from hardware or refreshes it over time.
#[derive(Clone, Debug)]
pub struct TargetProfile {
    coupling: CouplingMap,
    entangler_basis: EntanglerBasis,
    directed_cx_edges: Option<Vec<(usize, usize)>>,
    initial_placement: InitialPlacement,
    one_qubit_basis: Option<OneQubitBasis>,
    single_qubit_gates: Vec<SingleQubitGate>,
    supports_measurement: bool,
    supports_classical_control: bool,
    fidelities: Option<TargetFidelities>,
}

impl TargetProfile {
    /// Construct a target profile from a physical coupling graph and native
    /// entangler.
    pub fn new(
        coupling: CouplingMap,
        entangler_basis: EntanglerBasis,
    ) -> Result<Self, TargetValidationError> {
        if coupling.num_qubits == 0 {
            return Err(TargetValidationError::EmptyTopology);
        }
        for (index, &(first, second)) in coupling.edges.iter().enumerate() {
            for qubit in [first, second] {
                if qubit >= coupling.num_qubits {
                    return Err(TargetValidationError::QubitOutOfRange {
                        qubit,
                        num_qubits: coupling.num_qubits,
                    });
                }
            }
            if first == second {
                return Err(TargetValidationError::SelfLoop { qubit: first });
            }
            if coupling.edges[..index]
                .iter()
                .any(|&(a, b)| (a == first && b == second) || (a == second && b == first))
            {
                return Err(TargetValidationError::DuplicateEdge { first, second });
            }
        }
        Ok(Self {
            coupling,
            entangler_basis,
            directed_cx_edges: None,
            initial_placement: InitialPlacement::Identity,
            one_qubit_basis: None,
            single_qubit_gates: default_single_qubit_gates(),
            supports_measurement: true,
            supports_classical_control: true,
            fidelities: None,
        })
    }

    /// Restrict accepted one-qubit gate families.
    ///
    /// The compiler rejects unsupported families rather than attempting an
    /// unconfigured one-qubit decomposition.
    pub fn with_single_qubit_gates(
        mut self,
        gates: Vec<SingleQubitGate>,
    ) -> Result<Self, TargetValidationError> {
        for (index, gate) in gates.iter().enumerate() {
            if gates[..index].contains(gate) {
                return Err(TargetValidationError::DuplicateSingleQubitGate { gate: *gate });
            }
        }
        self.single_qubit_gates = gates;
        Ok(self)
    }

    /// Set whether measurements are supported by this target profile.
    pub fn with_measurement_support(mut self, supported: bool) -> Self {
        self.supports_measurement = supported;
        self
    }

    /// Set whether classically conditioned gates are supported.
    pub fn with_classical_control_support(mut self, supported: bool) -> Self {
        self.supports_classical_control = supported;
        self
    }

    /// Attach a gate-fidelity calibration snapshot to this target.
    ///
    /// `one_qubit` gives the fidelity of the native single-qubit gate on each
    /// physical qubit and `two_qubit` the fidelity of the native entangler on
    /// each coupling edge, both indexed to match `coupling()`. Fidelity is the
    /// complement of error rate: `1.0` is perfect, `0.5` is a coin flip.
    ///
    /// Placement under `InitialPlacement::SwapCount` weighs every entangler by
    /// its log-fidelity cost, so interactions land on reliable edges first,
    /// and `adaptive_optimize_for_target` scores candidate success
    /// probabilities edge-by-edge instead of one flat per-arity rate. Without
    /// a snapshot both paths keep their prior uniform behavior.
    ///
    /// Fails when a vector length does not match the topology, an entry is
    /// outside `(0, 1]`, or an edge key is not a coupling edge.
    pub fn with_fidelities(
        mut self,
        one_qubit: Vec<f64>,
        two_qubit: Vec<((usize, usize), f64)>,
    ) -> Result<Self, TargetValidationError> {
        let num_qubits = self.coupling.num_qubits;
        if one_qubit.len() != num_qubits {
            return Err(TargetValidationError::FidelityVectorLength {
                provided: one_qubit.len(),
                expected: num_qubits,
            });
        }
        for (index, value) in one_qubit.iter().enumerate() {
            if !(value.is_finite() && *value > 0.0 && *value <= 1.0) {
                return Err(TargetValidationError::FidelityOutOfRange {
                    location: format!("one-qubit qubit {index}"),
                    value: value.to_string(),
                });
            }
        }
        let mut table = vec![1.0f64; num_qubits * num_qubits];
        for (index, (pair, value)) in two_qubit.iter().enumerate() {
            let (first, second) = *pair;
            if !(value.is_finite() && *value > 0.0 && *value <= 1.0) {
                return Err(TargetValidationError::FidelityOutOfRange {
                    location: format!("two-qubit edge ({first}, {second})"),
                    value: value.to_string(),
                });
            }
            if !self.coupling.are_connected(first, second) {
                return Err(TargetValidationError::FidelityEdgeAbsent { first, second });
            }
            let (low, high) = canonical_pair(first, second);
            if index > 0
                && two_qubit[..index]
                    .iter()
                    .any(|(earlier, _)| canonical_pair(earlier.0, earlier.1) == (low, high))
            {
                return Err(TargetValidationError::DuplicateFidelityEdge { first, second });
            }
            table[low * num_qubits + high] = *value;
            table[high * num_qubits + low] = *value;
        }
        self.fidelities = Some(TargetFidelities {
            one_qubit,
            entries: two_qubit,
            table,
            num_qubits,
        });
        Ok(self)
    }

    /// The attached calibration snapshot, or `None` for uniform fidelity.
    pub fn fidelities(&self) -> Option<&TargetFidelities> {
        self.fidelities.as_ref()
    }

    /// Restrict native CNOT operations to explicit directed edges.
    ///
    /// This option is valid only for CX entangler targets. `None` preserves
    /// the historical undirected behavior. A CNOT in the reverse direction
    /// can be corrected only when the reverse edge exists and H is supported.
    pub fn with_directed_cx_edges(
        mut self,
        edges: Vec<(usize, usize)>,
    ) -> Result<Self, TargetValidationError> {
        if self.entangler_basis != EntanglerBasis::Cnot {
            return Err(TargetValidationError::DirectedEdgesRequireCnot);
        }
        let mut unique = Vec::new();
        for &(control, target) in &edges {
            if control >= self.coupling.num_qubits || target >= self.coupling.num_qubits {
                return Err(TargetValidationError::DirectedEdgeOutOfRange {
                    control,
                    target,
                    num_qubits: self.coupling.num_qubits,
                });
            }
            if control == target {
                return Err(TargetValidationError::DirectedEdgeSelfLoop { qubit: control });
            }
            if !self.coupling.are_connected(control, target) {
                return Err(TargetValidationError::DirectedEdgeAbsent { control, target });
            }
            if unique.contains(&(control, target)) {
                return Err(TargetValidationError::DuplicateDirectedEdge { control, target });
            }
            unique.push((control, target));
        }
        self.directed_cx_edges = Some(unique);
        Ok(self)
    }

    /// Select a bounded canonical one-qubit basis.
    ///
    /// `RzH` decomposes supported fixed gates and Rx/Ry/Rz operations into
    /// RZ and H. It is not a general arbitrary-basis synthesis model.
    pub fn with_one_qubit_basis(
        mut self,
        basis: OneQubitBasis,
    ) -> Result<Self, TargetValidationError> {
        match basis {
            OneQubitBasis::RzH => {
                if !self.single_qubit_gates.contains(&SingleQubitGate::Rz)
                    || !self.single_qubit_gates.contains(&SingleQubitGate::H)
                {
                    return Err(TargetValidationError::MissingBasisGate {
                        basis,
                        gate: if !self.single_qubit_gates.contains(&SingleQubitGate::Rz) {
                            SingleQubitGate::Rz
                        } else {
                            SingleQubitGate::H
                        },
                    });
                }
            }
        }
        self.one_qubit_basis = Some(basis);
        Ok(self)
    }

    /// Number of physical qubits in this target profile.
    pub fn num_qubits(&self) -> usize {
        self.coupling.num_qubits
    }

    /// Read-only coupling graph.
    pub fn coupling(&self) -> &CouplingMap {
        &self.coupling
    }

    /// Native two-qubit basis selected for lowering.
    pub fn entangler_basis(&self) -> EntanglerBasis {
        self.entangler_basis
    }

    /// Explicit canonical one-qubit basis, or `None` for no lowering.
    pub fn one_qubit_basis(&self) -> Option<OneQubitBasis> {
        self.one_qubit_basis
    }

    /// Explicit native CNOT directions, or `None` for undirected behavior.
    pub fn directed_cx_edges(&self) -> Option<&[(usize, usize)]> {
        self.directed_cx_edges.as_deref()
    }

    /// Configure initial logical-to-physical placement.
    pub fn with_initial_placement(mut self, placement: InitialPlacement) -> Self {
        self.initial_placement = placement;
        self
    }

    /// Initial logical-to-physical placement strategy.
    pub fn initial_placement(&self) -> InitialPlacement {
        self.initial_placement
    }

    /// Accepted one-qubit gate families.
    pub fn single_qubit_gates(&self) -> &[SingleQubitGate] {
        &self.single_qubit_gates
    }

    /// Whether measurement operations are supported.
    pub fn supports_measurement(&self) -> bool {
        self.supports_measurement
    }

    /// Whether classical conditional operations are supported.
    pub fn supports_classical_control(&self) -> bool {
        self.supports_classical_control
    }

    /// Serialize a target profile as a neutral JSON configuration.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(&TargetProfileDocument {
            num_qubits: self.coupling.num_qubits,
            edges: self.coupling.edges.clone(),
            native_entangler: match self.entangler_basis {
                EntanglerBasis::Cnot => "cx".to_owned(),
                EntanglerBasis::Cz => "cz".to_owned(),
            },
            directed_cx_edges: self.directed_cx_edges.clone(),
            initial_placement: self.initial_placement,
            one_qubit_basis: self.one_qubit_basis,
            single_qubit_gates: self.single_qubit_gates.clone(),
            supports_measurement: self.supports_measurement,
            supports_classical_control: self.supports_classical_control,
            one_qubit_fidelities: self
                .fidelities
                .as_ref()
                .map(|snapshot| snapshot.one_qubit.clone()),
            entangler_fidelities: self.fidelities.as_ref().map(|snapshot| {
                snapshot
                    .entries
                    .iter()
                    .map(|(edge, fidelity)| EntanglerFidelityEntry {
                        edge: *edge,
                        fidelity: *fidelity,
                    })
                    .collect()
            }),
        })
    }

    /// Deserialize and validate a neutral target-profile JSON configuration.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let document: TargetProfileDocument = serde_json::from_str(json)?;
        let entangler_basis = match document.native_entangler.as_str() {
            "cx" => EntanglerBasis::Cnot,
            "cz" => EntanglerBasis::Cz,
            other => {
                return Err(invalid_artifact(format!(
                    "unsupported native entangler '{other}'"
                )));
            }
        };
        let coupling = CouplingMap {
            num_qubits: document.num_qubits,
            edges: document.edges,
        };
        let profile = Self::new(coupling, entangler_basis)
            .map_err(|error| invalid_artifact(error.to_string()))?;
        let profile = if let Some(directed_edges) = document.directed_cx_edges.clone() {
            profile
                .with_directed_cx_edges(directed_edges)
                .map_err(|error| invalid_artifact(error.to_string()))?
        } else {
            profile
        };
        let mut profile = profile;
        profile.single_qubit_gates = document.single_qubit_gates.clone();
        profile.initial_placement = document.initial_placement;
        let profile = if let Some(basis) = document.one_qubit_basis {
            profile
                .with_one_qubit_basis(basis)
                .map_err(|error| invalid_artifact(error.to_string()))?
        } else {
            profile
        };
        for (index, gate) in document.single_qubit_gates.iter().enumerate() {
            if document.single_qubit_gates[..index].contains(gate) {
                return Err(invalid_artifact(
                    "target profile contains duplicate one-qubit gate families",
                ));
            }
        }
        let profile = match (
            document.one_qubit_fidelities.clone(),
            document.entangler_fidelities.clone(),
        ) {
            (None, None) => profile,
            (one_qubit, entangler) => {
                let pairs: Vec<((usize, usize), f64)> = entangler
                    .unwrap_or_default()
                    .into_iter()
                    .map(|entry| ((entry.edge.0, entry.edge.1), entry.fidelity))
                    .collect();
                profile
                    .with_fidelities(one_qubit.unwrap_or_default(), pairs)
                    .map_err(|error| invalid_artifact(error.to_string()))?
            }
        };
        Ok(Self {
            coupling: profile.coupling,
            entangler_basis,
            directed_cx_edges: profile.directed_cx_edges,
            initial_placement: profile.initial_placement,
            one_qubit_basis: profile.one_qubit_basis,
            single_qubit_gates: document.single_qubit_gates,
            supports_measurement: document.supports_measurement,
            supports_classical_control: document.supports_classical_control,
            fidelities: profile.fidelities,
        })
    }
}

/// Typed result of lowering a logical circuit to the selected target profile.
#[derive(Clone, Debug)]
pub struct LoweredProgram {
    ir: QuantumIr,
    logical_num_qubits: usize,
    logical_to_physical: Vec<usize>,
    final_logical_to_physical: Vec<usize>,
    coupling: CouplingMap,
    directed_cx_edges: Option<Vec<(usize, usize)>>,
    initial_placement: InitialPlacement,
    one_qubit_basis: Option<OneQubitBasis>,
    single_qubit_gates: Vec<SingleQubitGate>,
    supports_measurement: bool,
    supports_classical_control: bool,
    routing_swaps: usize,
    direction_corrections: usize,
    one_qubit_decompositions: usize,
    entangler_basis: EntanglerBasis,
}

/// Per-qubit and per-edge gate fidelities supplied with a target profile.
///
/// The snapshot is caller-provided device data. `one_qubit[p]` is the fidelity
/// of the native single-qubit gate on physical qubit `p`; entangler fidelities
/// are stored symmetrically in a `num_qubits`-wide row-major table, with
/// unlisted edges left at `1.0`.
#[derive(Clone, Debug, PartialEq)]
pub struct TargetFidelities {
    one_qubit: Vec<f64>,
    entries: Vec<((usize, usize), f64)>,
    table: Vec<f64>,
    num_qubits: usize,
}

impl TargetFidelities {
    /// Native single-qubit gate fidelity on physical qubit `qubit`.
    pub fn single_qubit_fidelity(&self, qubit: usize) -> f64 {
        self.one_qubit[qubit]
    }

    /// Native entangler fidelity on the undirected edge `(first, second)`.
    ///
    /// Edges absent from the snapshot report `1.0`.
    pub fn entangler_fidelity(&self, first: usize, second: usize) -> f64 {
        self.table[first * self.num_qubits + second]
    }

    /// The edges the snapshot actually lists, in the order supplied.
    pub fn entangler_entries(&self) -> &[((usize, usize), f64)] {
        &self.entries
    }

    /// Number of physical qubits the snapshot covers.
    pub fn num_qubits(&self) -> usize {
        self.num_qubits
    }
}

/// Order an undirected qubit pair so `(a, b)` and `(b, a)` compare equal.
fn canonical_pair(first: usize, second: usize) -> (usize, usize) {
    if first <= second {
        (first, second)
    } else {
        (second, first)
    }
}

/// Gate-class duration and error assumptions for target-aware adaptive search.
///
/// Values apply to the native one- and two-qubit operations emitted after
/// placement, routing, and basis lowering. They can come from a device
/// calibration snapshot, but this flat model does not represent per-qubit,
/// per-edge, time-varying, leakage, readout, or correlated errors.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetCalibration {
    /// Duration assigned to each emitted one-qubit operation.
    pub one_qubit_duration: f64,
    /// Duration assigned to each emitted native entangler.
    pub two_qubit_duration: f64,
    /// Independent error probability assigned to each emitted one-qubit gate.
    pub one_qubit_error_rate: f64,
    /// Independent error probability assigned to each emitted entangler.
    pub two_qubit_error_rate: f64,
}

/// Approximation used to combine native gate durations into a circuit time.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TargetDurationModel {
    /// Add the duration of every native gate in program order.
    #[default]
    SerialSum,
    /// Schedule disjoint operations concurrently and return the dependency
    /// critical path. This ignores pulse conflicts and device-specific
    /// scheduling constraints beyond shared qubits.
    QubitDependency,
}

impl Default for TargetCalibration {
    fn default() -> Self {
        Self {
            one_qubit_duration: 1.0,
            two_qubit_duration: 5.0,
            one_qubit_error_rate: 0.001,
            two_qubit_error_rate: 0.01,
        }
    }
}

/// Cost and calibration settings for compiling adaptive candidates to a target.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TargetAdaptiveConfig {
    /// Weights for counts and depth in the emitted native circuit.
    pub resource_cost: CircuitCostModel,
    /// Gate-class duration and error assumptions.
    pub calibration: TargetCalibration,
    /// How gate durations are combined into the estimated circuit time.
    pub duration_model: TargetDurationModel,
    /// Nonnegative multiplier for the estimated gate duration under
    /// `duration_model`.
    pub duration_weight: f64,
    /// Minimum modeled no-fault probability required for selection.
    pub minimum_success_probability: f64,
    /// Amplitude tolerance for exhaustive logical equivalence verification.
    pub equivalence_tolerance: f64,
}

impl Default for TargetAdaptiveConfig {
    fn default() -> Self {
        Self {
            resource_cost: CircuitCostModel::default(),
            calibration: TargetCalibration::default(),
            duration_model: TargetDurationModel::SerialSum,
            duration_weight: 0.0,
            minimum_success_probability: 0.0,
            equivalence_tolerance: 1e-10,
        }
    }
}

/// Result of compiling and scoring adaptive candidates against a target profile.
#[derive(Clone, Debug)]
pub struct TargetAdaptiveResult {
    /// Selected logical circuit before target lowering.
    pub logical_circuit: crate::Circuit,
    /// Selected circuit after target placement, routing, and basis lowering.
    pub lowered_program: LoweredProgram,
    /// Logical resource profile of the original circuit.
    pub original_logical_profile: CircuitCostProfile,
    /// Native resource profile of the original circuit after target lowering.
    pub original_native_profile: CircuitCostProfile,
    /// Native resource profile of the selected target circuit.
    pub selected_native_profile: CircuitCostProfile,
    /// Original candidate objective value.
    pub original_cost: f64,
    /// Selected candidate objective value.
    pub selected_cost: f64,
    /// Estimated duration of the original native circuit under `duration_model`.
    pub original_estimated_duration: f64,
    /// Estimated duration of the selected native circuit under `duration_model`.
    pub selected_estimated_duration: f64,
    /// Duration-combination model used for both estimates.
    pub duration_model: TargetDurationModel,
    /// Modeled no-fault probability of the original native circuit.
    pub original_success_probability: f64,
    /// Modeled no-fault probability of the selected native circuit.
    pub selected_success_probability: f64,
    /// Number of distinct candidates that passed exact logical equivalence.
    pub verified_candidates: usize,
    /// Rewrite statistics for the selected candidate.
    pub selected_rewrites: OptimizeResult,
    /// Whether the selected logical circuit differs from the input.
    pub applied: bool,
}

/// Errors from adaptive target compilation and scoring.
#[derive(Clone, Debug, PartialEq)]
pub enum TargetAdaptiveError {
    /// Invalid cost, duration, probability, or tolerance input.
    InvalidConfig(&'static str),
    /// A candidate failed the exhaustive logical equivalence check.
    Equivalence(EquivalenceCheckError),
    /// Candidate conversion or target lowering failed.
    Target(TargetError),
    /// No verified, target-lowered candidate met the configured error floor.
    NoCandidateMeetsThreshold,
}

impl fmt::Display for TargetAdaptiveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => {
                write!(f, "invalid target adaptive configuration: {reason}")
            }
            Self::Equivalence(error) => write!(f, "candidate equivalence check failed: {error}"),
            Self::Target(error) => write!(f, "target candidate could not be compiled: {error}"),
            Self::NoCandidateMeetsThreshold => write!(
                f,
                "no verified target candidate meets the modeled no-fault probability floor"
            ),
        }
    }
}

impl Error for TargetAdaptiveError {}

/// Search equivalent rewrite candidates after lowering each one to a target.
///
/// Candidate scoring uses the emitted native resource profile, the supplied
/// gate-class durations, and an independent per-gate no-fault model. Thus
/// routing swaps and native-basis expansion affect both cost and estimated
/// reliability. Duration is either a serial sum or a qubit-dependency critical
/// path; neither is a pulse schedule or device wall-time guarantee. Equivalence
/// is exhaustive on the logical circuit and supports up to
/// ten qubits; target-lowerable operations are limited to the typed IR subset.
pub fn adaptive_optimize_for_target(
    circuit: &crate::Circuit,
    target: &TargetProfile,
    config: &TargetAdaptiveConfig,
) -> Result<TargetAdaptiveResult, TargetAdaptiveError> {
    let calibration = config.calibration;
    if !config.duration_weight.is_finite() || config.duration_weight < 0.0 {
        return Err(TargetAdaptiveError::InvalidConfig(
            "duration_weight must be finite and nonnegative",
        ));
    }
    if !config.minimum_success_probability.is_finite()
        || !(0.0..=1.0).contains(&config.minimum_success_probability)
    {
        return Err(TargetAdaptiveError::InvalidConfig(
            "minimum_success_probability must be in [0, 1]",
        ));
    }
    if !config.equivalence_tolerance.is_finite() || config.equivalence_tolerance <= 0.0 {
        return Err(TargetAdaptiveError::InvalidConfig(
            "equivalence_tolerance must be finite and positive",
        ));
    }
    for (name, value) in [
        ("one_qubit_duration", calibration.one_qubit_duration),
        ("two_qubit_duration", calibration.two_qubit_duration),
    ] {
        if !value.is_finite() || value < 0.0 {
            return Err(TargetAdaptiveError::InvalidConfig(name));
        }
    }
    for (name, value) in [
        ("one_qubit_error_rate", calibration.one_qubit_error_rate),
        ("two_qubit_error_rate", calibration.two_qubit_error_rate),
    ] {
        if !value.is_finite() || !(0.0..=1.0).contains(&value) {
            return Err(TargetAdaptiveError::InvalidConfig(name));
        }
    }

    let qubits = circuit.num_qubits();
    verify_unitary_equivalent(circuit, circuit, qubits, config.equivalence_tolerance)
        .map_err(TargetAdaptiveError::Equivalence)?;
    let compile_candidate = |candidate: &crate::Circuit| {
        let ir = QuantumIr::from_circuit(candidate, qubits, 0)
            .map_err(|error| TargetAdaptiveError::Target(TargetError::Validation(error)))?;
        lower_to_target(&ir, target).map_err(TargetAdaptiveError::Target)
    };
    let score = |program: &LoweredProgram| -> Result<(CircuitCostProfile, f64, f64, f64), TargetAdaptiveError> {
        let native = program.ir().to_circuit();
        let profile = CircuitCostProfile::from_circuit(&native);
        let duration = estimate_native_duration(&native, calibration, config.duration_model);
        let cost = config.resource_cost.estimate(&profile)
            .map_err(|_| TargetAdaptiveError::InvalidConfig("resource_cost"))?
            + config.duration_weight * duration;
        if !cost.is_finite() || !duration.is_finite() {
            return Err(TargetAdaptiveError::InvalidConfig("native cost or duration overflowed"));
        }
        let one_count = profile.single_qubit_gates + profile.t_gates + profile.tdg_gates;
        let two_count = profile.cnot_gates + profile.cz_gates + profile.swap_gates;
        let probability = match target.fidelities() {
            // Per-qubit and per-edge snapshot: every emitted gate is weighted by
            // the fidelity of the specific wire or edge it landed on, so a
            // placement that parks interactions on noisy edges scores worse even
            // when the gate count is unchanged.
            Some(snapshot) => program
                .ir()
                .operations()
                .iter()
                .fold(1.0f64, |acc, operation| {
                    acc * match *operation {
                        IrOperation::Gate { target, .. }
                        | IrOperation::Channel { target, .. }
                        | IrOperation::Measure { target, .. }
                        | IrOperation::ConditionalGate { target, .. } => {
                            snapshot.single_qubit_fidelity(target.index())
                        }
                        IrOperation::Cnot { control, target } => {
                            snapshot.entangler_fidelity(control.index(), target.index())
                        }
                        IrOperation::Cz { first, second }
                        | IrOperation::Swap { first, second } => {
                            snapshot.entangler_fidelity(first.index(), second.index())
                        }
                    }
                }),
            None => (1.0 - calibration.one_qubit_error_rate).powf(one_count as f64)
                * (1.0 - calibration.two_qubit_error_rate).powf(two_count as f64),
        };
        Ok((profile, duration, cost, probability))
    };

    let original_logical_profile = CircuitCostProfile::from_circuit(circuit);
    let original_program = compile_candidate(circuit)?;
    let (
        original_native_profile,
        original_estimated_duration,
        original_cost,
        original_success_probability,
    ) = score(&original_program)?;
    let original_meets_floor = original_success_probability >= config.minimum_success_probability;
    let mut selected = original_meets_floor.then(|| circuit.clone());
    let mut selected_program = original_meets_floor.then_some(original_program);
    let mut selected_profile = original_meets_floor.then(|| original_native_profile.clone());
    let mut selected_duration = original_meets_floor.then_some(original_estimated_duration);
    let mut selected_cost = original_meets_floor.then_some(original_cost);
    let mut selected_probability = original_meets_floor.then_some(original_success_probability);
    let mut selected_rewrites = OptimizeResult::default();
    let mut verified_candidates = 1usize;

    for mask in 0..16 {
        let rewrite = OptimizeConfig {
            fuse_rotations: mask & 1 != 0,
            cancel_inverses: mask & 2 != 0,
            remove_identity: mask & 4 != 0,
            commute_gates: mask & 8 != 0,
        };
        let mut candidate = circuit.clone();
        let rewrites = optimize_circuit(&mut candidate, &rewrite);
        if candidate == *circuit || selected.as_ref().is_some_and(|value| candidate == *value) {
            continue;
        }
        verify_unitary_equivalent(circuit, &candidate, qubits, config.equivalence_tolerance)
            .map_err(TargetAdaptiveError::Equivalence)?;
        verified_candidates += 1;
        let program = compile_candidate(&candidate)?;
        let (profile, duration, cost, probability) = score(&program)?;
        if probability < config.minimum_success_probability {
            continue;
        }
        let better = selected_cost.is_none_or(|current| cost < current)
            || (selected_cost == Some(cost) && probability > selected_probability.unwrap_or(0.0));
        if better {
            selected = Some(candidate);
            selected_program = Some(program);
            selected_profile = Some(profile);
            selected_duration = Some(duration);
            selected_cost = Some(cost);
            selected_probability = Some(probability);
            selected_rewrites = rewrites;
        }
    }
    let logical_circuit = selected.ok_or(TargetAdaptiveError::NoCandidateMeetsThreshold)?;
    let applied = logical_circuit != *circuit;
    Ok(TargetAdaptiveResult {
        logical_circuit,
        lowered_program: selected_program.ok_or(TargetAdaptiveError::NoCandidateMeetsThreshold)?,
        original_logical_profile,
        original_native_profile,
        selected_native_profile: selected_profile
            .ok_or(TargetAdaptiveError::NoCandidateMeetsThreshold)?,
        original_cost,
        selected_cost: selected_cost.ok_or(TargetAdaptiveError::NoCandidateMeetsThreshold)?,
        original_estimated_duration,
        selected_estimated_duration: selected_duration
            .ok_or(TargetAdaptiveError::NoCandidateMeetsThreshold)?,
        duration_model: config.duration_model,
        original_success_probability,
        selected_success_probability: selected_probability
            .ok_or(TargetAdaptiveError::NoCandidateMeetsThreshold)?,
        verified_candidates,
        selected_rewrites,
        applied,
    })
}

fn estimate_native_duration(
    circuit: &crate::Circuit,
    calibration: TargetCalibration,
    model: TargetDurationModel,
) -> f64 {
    use CircuitOp::{
        Channel, ChiralPhase, Cnot, ConditionalSingleQubit, Cz, Isometry, Measure, SingleQubit,
        Swap,
    };

    let operation_resources = circuit
        .operations()
        .iter()
        .map(|operation| match operation {
            SingleQubit { target, .. }
            | Channel { target, .. }
            | Measure { target, .. }
            | ConditionalSingleQubit { target, .. } => {
                (vec![*target], calibration.one_qubit_duration)
            }
            Cnot { control, target } => (vec![*control, *target], calibration.two_qubit_duration),
            Cz { first, second } | Swap { first, second } => {
                (vec![*first, *second], calibration.two_qubit_duration)
            }
            ChiralPhase {
                control, target, ..
            } => (vec![*control, *target], calibration.two_qubit_duration),
            Isometry { qubits, .. } => (
                qubits.clone(),
                if qubits.len() > 1 {
                    calibration.two_qubit_duration
                } else {
                    calibration.one_qubit_duration
                },
            ),
        });
    match model {
        TargetDurationModel::SerialSum => operation_resources.map(|(_, duration)| duration).sum(),
        TargetDurationModel::QubitDependency => {
            let mut completion = vec![0.0; circuit.num_qubits()];
            for (resources, duration) in operation_resources {
                let start = resources
                    .iter()
                    .filter_map(|qubit| completion.get(*qubit))
                    .copied()
                    .fold(0.0, f64::max);
                let finish = start + duration;
                for qubit in resources {
                    if let Some(time) = completion.get_mut(qubit) {
                        *time = finish;
                    }
                }
            }
            completion.into_iter().fold(0.0, f64::max)
        }
    }
}

impl PartialEq for LoweredProgram {
    fn eq(&self, other: &Self) -> bool {
        self.ir == other.ir
            && self.logical_num_qubits == other.logical_num_qubits
            && self.logical_to_physical == other.logical_to_physical
            && self.final_logical_to_physical == other.final_logical_to_physical
            && self.coupling.num_qubits == other.coupling.num_qubits
            && self.coupling.edges == other.coupling.edges
            && self.directed_cx_edges == other.directed_cx_edges
            && self.initial_placement == other.initial_placement
            && self.one_qubit_basis == other.one_qubit_basis
            && self.single_qubit_gates == other.single_qubit_gates
            && self.supports_measurement == other.supports_measurement
            && self.supports_classical_control == other.supports_classical_control
            && self.routing_swaps == other.routing_swaps
            && self.direction_corrections == other.direction_corrections
            && self.one_qubit_decompositions == other.one_qubit_decompositions
            && self.entangler_basis == other.entangler_basis
    }
}

impl LoweredProgram {
    /// IR containing operations over the target's physical-qubit index space.
    pub fn ir(&self) -> &QuantumIr {
        &self.ir
    }

    /// Number of logical qubits in the original compiled program.
    pub fn logical_num_qubits(&self) -> usize {
        self.logical_num_qubits
    }

    /// Initial logical-to-physical placement used by the local router.
    ///
    /// Current routing restores temporary swaps after every remote gate, so
    /// this remains the identity placement.
    pub fn logical_to_physical(&self) -> &[usize] {
        &self.logical_to_physical
    }

    /// Final logical-to-physical placement after routing.
    ///
    /// Current routing restores temporary swaps after remote CNOT/CZ operations,
    /// so this is initially the same permutation as the initial placement.
    pub fn final_logical_to_physical(&self) -> &[usize] {
        &self.final_logical_to_physical
    }

    /// Placement strategy used to construct the initial mapping.
    pub fn initial_placement(&self) -> InitialPlacement {
        self.initial_placement
    }

    /// Number of temporary routing SWAP operations inserted before basis
    /// decomposition.
    pub fn routing_swaps(&self) -> usize {
        self.routing_swaps
    }

    /// Number of CNOT direction reversals introduced by H-H-CX-H-H.
    pub fn direction_corrections(&self) -> usize {
        self.direction_corrections
    }

    /// Canonical one-qubit basis selected for lowering, if any.
    pub fn one_qubit_basis(&self) -> Option<OneQubitBasis> {
        self.one_qubit_basis
    }

    /// Number of source one-qubit operations decomposed into the basis.
    pub fn one_qubit_decompositions(&self) -> usize {
        self.one_qubit_decompositions
    }

    /// Explicit native CNOT directions, or `None` for undirected behavior.
    pub fn directed_cx_edges(&self) -> Option<&[(usize, usize)]> {
        self.directed_cx_edges.as_deref()
    }

    /// Native two-qubit gate basis used for this artifact.
    pub fn entangler_basis(&self) -> EntanglerBasis {
        self.entangler_basis
    }

    /// Analyze device-independent ASAP logical scheduling for the lowered IR.
    pub fn logical_schedule(&self) -> LogicalSchedule {
        self.ir.logical_schedule()
    }

    /// Serialize the lowered circuit and target-neutral metadata as JSON.
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        let circuit: crate::serialize::SerializedCircuit =
            serde_json::from_str(&self.ir.to_json()?)?;
        let document = LoweredProgramDocument {
            schema_version: 1,
            target: LoweredTargetDocument {
                physical_qubits: self.ir.num_qubits(),
                native_entangler: match self.entangler_basis {
                    EntanglerBasis::Cnot => "cx".to_owned(),
                    EntanglerBasis::Cz => "cz".to_owned(),
                },
                coupling_edges: self.coupling.edges.clone(),
                directed_cx_edges: self.directed_cx_edges.clone(),
                initial_placement: self.initial_placement,
                one_qubit_basis: self.one_qubit_basis,
                single_qubit_gates: self.single_qubit_gates.clone(),
                supports_measurement: self.supports_measurement,
                supports_classical_control: self.supports_classical_control,
            },
            logical_qubits: self.logical_num_qubits,
            logical_to_physical: self.logical_to_physical.clone(),
            final_logical_to_physical: Some(self.final_logical_to_physical.clone()),
            routing_swaps: self.routing_swaps,
            direction_corrections: self.direction_corrections,
            one_qubit_decompositions: self.one_qubit_decompositions,
            logical_schedule: Some(self.logical_schedule()),
            circuit,
        };
        serde_json::to_string_pretty(&document)
    }

    /// Deserialize and validate a lowered artifact, including topology,
    /// entangler-basis, layout, and circuit constraints.
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        let document: LoweredProgramDocument = serde_json::from_str(json)?;
        if document.schema_version != 1 {
            return Err(invalid_artifact(format!(
                "unsupported lowered artifact schema version {}",
                document.schema_version
            )));
        }
        let entangler_basis = match document.target.native_entangler.as_str() {
            "cx" => EntanglerBasis::Cnot,
            "cz" => EntanglerBasis::Cz,
            other => {
                return Err(invalid_artifact(format!(
                    "unsupported native entangler '{other}'"
                )));
            }
        };
        let coupling = CouplingMap {
            num_qubits: document.target.physical_qubits,
            edges: document.target.coupling_edges,
        };
        TargetProfile::new(coupling.clone(), entangler_basis)
            .map_err(|error| invalid_artifact(format!("invalid target metadata: {error}")))?;
        for (index, gate) in document.target.single_qubit_gates.iter().enumerate() {
            if document.target.single_qubit_gates[..index].contains(gate) {
                return Err(invalid_artifact(
                    "target metadata contains duplicate one-qubit gate families",
                ));
            }
        }
        let mut target = TargetProfile::new(coupling.clone(), entangler_basis)
            .map_err(|error| invalid_artifact(format!("invalid target metadata: {error}")))?;
        if let Some(directed_edges) = document.target.directed_cx_edges {
            target = target
                .with_directed_cx_edges(directed_edges)
                .map_err(|error| invalid_artifact(format!("invalid target metadata: {error}")))?;
        }
        target.single_qubit_gates = document.target.single_qubit_gates;
        target.supports_measurement = document.target.supports_measurement;
        target.supports_classical_control = document.target.supports_classical_control;
        target.initial_placement = document.target.initial_placement;
        if let Some(basis) = document.target.one_qubit_basis {
            target = target
                .with_one_qubit_basis(basis)
                .map_err(|error| invalid_artifact(format!("invalid target metadata: {error}")))?;
        }
        let ir = document.circuit.to_quantum_ir()?;
        if ir.num_qubits() != coupling.num_qubits {
            return Err(invalid_artifact(
                "circuit physical width does not match target metadata",
            ));
        }
        if document.logical_qubits > coupling.num_qubits
            || document.logical_to_physical.len() != document.logical_qubits
        {
            return Err(invalid_artifact(
                "logical width and logical-to-physical mapping do not match",
            ));
        }
        let mut mapped = vec![false; coupling.num_qubits];
        for &physical in &document.logical_to_physical {
            if physical >= coupling.num_qubits || mapped[physical] {
                return Err(invalid_artifact(
                    "logical-to-physical mapping is out of range or not injective",
                ));
            }
            mapped[physical] = true;
        }
        let final_mapping = document
            .final_logical_to_physical
            .unwrap_or_else(|| document.logical_to_physical.clone());
        if final_mapping.len() != document.logical_qubits {
            return Err(invalid_artifact(
                "final logical-to-physical mapping width does not match logical width",
            ));
        }
        let mut final_mapped = vec![false; coupling.num_qubits];
        for &physical in &final_mapping {
            if physical >= coupling.num_qubits || final_mapped[physical] {
                return Err(invalid_artifact(
                    "final logical-to-physical mapping is out of range or not injective",
                ));
            }
            final_mapped[physical] = true;
        }
        validate_target_operations(&ir, &target)
            .map_err(|error| invalid_artifact(error.to_string()))?;
        let recomputed_schedule = ir.logical_schedule();
        if let Some(saved_schedule) = &document.logical_schedule
            && saved_schedule != &recomputed_schedule
        {
            return Err(invalid_artifact(
                "lowered artifact logical schedule is inconsistent with the circuit",
            ));
        }
        Ok(Self {
            ir,
            logical_num_qubits: document.logical_qubits,
            logical_to_physical: document.logical_to_physical,
            final_logical_to_physical: final_mapping,
            initial_placement: target.initial_placement,
            coupling: target.coupling,
            directed_cx_edges: target.directed_cx_edges,
            one_qubit_basis: target.one_qubit_basis,
            single_qubit_gates: target.single_qubit_gates,
            supports_measurement: target.supports_measurement,
            supports_classical_control: target.supports_classical_control,
            routing_swaps: document.routing_swaps,
            direction_corrections: document.direction_corrections,
            one_qubit_decompositions: document.one_qubit_decompositions,
            entangler_basis,
        })
    }
}

#[derive(Serialize, Deserialize)]
struct LoweredProgramDocument {
    schema_version: u32,
    target: LoweredTargetDocument,
    logical_qubits: usize,
    logical_to_physical: Vec<usize>,
    #[serde(default)]
    final_logical_to_physical: Option<Vec<usize>>,
    routing_swaps: usize,
    #[serde(default)]
    direction_corrections: usize,
    #[serde(default)]
    one_qubit_decompositions: usize,
    #[serde(default)]
    logical_schedule: Option<LogicalSchedule>,
    circuit: crate::serialize::SerializedCircuit,
}

#[derive(Serialize, Deserialize)]
struct LoweredTargetDocument {
    physical_qubits: usize,
    native_entangler: String,
    coupling_edges: Vec<(usize, usize)>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    directed_cx_edges: Option<Vec<(usize, usize)>>,
    #[serde(default)]
    initial_placement: InitialPlacement,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    one_qubit_basis: Option<OneQubitBasis>,
    #[serde(default = "default_single_qubit_gates")]
    single_qubit_gates: Vec<SingleQubitGate>,
    #[serde(default = "default_true")]
    supports_measurement: bool,
    #[serde(default = "default_true")]
    supports_classical_control: bool,
}

fn default_single_qubit_gates() -> Vec<SingleQubitGate> {
    vec![
        SingleQubitGate::I,
        SingleQubitGate::X,
        SingleQubitGate::Y,
        SingleQubitGate::Z,
        SingleQubitGate::H,
        SingleQubitGate::S,
        SingleQubitGate::Sdg,
        SingleQubitGate::T,
        SingleQubitGate::Tdg,
        SingleQubitGate::Rx,
        SingleQubitGate::Ry,
        SingleQubitGate::Rz,
    ]
}

fn default_true() -> bool {
    true
}

#[derive(Serialize, Deserialize)]
struct TargetProfileDocument {
    num_qubits: usize,
    edges: Vec<(usize, usize)>,
    native_entangler: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    directed_cx_edges: Option<Vec<(usize, usize)>>,
    #[serde(default)]
    initial_placement: InitialPlacement,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    one_qubit_basis: Option<OneQubitBasis>,
    #[serde(default = "default_single_qubit_gates")]
    single_qubit_gates: Vec<SingleQubitGate>,
    #[serde(default = "default_true")]
    supports_measurement: bool,
    #[serde(default = "default_true")]
    supports_classical_control: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    one_qubit_fidelities: Option<Vec<f64>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    entangler_fidelities: Option<Vec<EntanglerFidelityEntry>>,
}

/// One calibrated coupling edge in a serialized target profile.
#[derive(Clone, Serialize, Deserialize)]
struct EntanglerFidelityEntry {
    edge: (usize, usize),
    fidelity: f64,
}

fn invalid_artifact(message: impl Into<String>) -> serde_json::Error {
    serde_json::Error::io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        message.into(),
    ))
}

/// Error from validating a target topology or lowering a circuit to it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetError {
    /// The coupling map is structurally invalid.
    InvalidTopology(TargetValidationError),
    /// The logical program uses more qubits than the target provides.
    InsufficientQubits {
        /// Logical program width.
        logical: usize,
        /// Physical target width.
        physical: usize,
    },
    /// Existing topology routing failed.
    Routing(RoutingError),
    /// Simulator-only noise channels do not have a target gate lowering.
    UnsupportedNoiseChannel {
        /// Position of the unsupported operation.
        operation_index: usize,
    },
    /// One-qubit gate family is not accepted by the target.
    UnsupportedSingleQubitGate {
        /// Position of the unsupported operation.
        operation_index: usize,
        /// Unsupported gate family.
        gate: SingleQubitGate,
    },
    /// Target profile does not support measurement.
    UnsupportedMeasurement {
        /// Position of the unsupported operation.
        operation_index: usize,
    },
    /// Target profile does not support classically conditioned gates.
    UnsupportedClassicalControl {
        /// Position of the unsupported operation.
        operation_index: usize,
    },
    /// Neither CNOT direction is supported for a routed operand pair.
    UnsupportedCnotDirection {
        /// Position of the unsupported operation.
        operation_index: usize,
        /// Unsupported control qubit.
        control: usize,
        /// Unsupported target qubit.
        target: usize,
    },
    /// CNOT reversal is needed but native H support is absent.
    UnsupportedCnotDirectionCorrection {
        /// Position of the unsupported operation.
        operation_index: usize,
        /// Original control qubit.
        control: usize,
        /// Original target qubit.
        target: usize,
    },
    /// An operation in a lowered artifact contradicts target constraints.
    InvalidLoweredOperation {
        /// Position of the invalid operation.
        operation_index: usize,
        /// Constraint the operation violates.
        reason: &'static str,
    },
    /// Revalidation of the lowered operation stream failed.
    Validation(IrValidationError),
}

impl fmt::Display for TargetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidTopology(error) => write!(f, "invalid target topology: {error}"),
            Self::InsufficientQubits { logical, physical } => write!(
                f,
                "target has {physical} qubits but the logical circuit requires {logical}"
            ),
            Self::Routing(error) => write!(f, "could not route circuit: {error}"),
            Self::UnsupportedNoiseChannel { operation_index } => write!(
                f,
                "simulator noise channel at operation {operation_index} has no target gate lowering"
            ),
            Self::UnsupportedSingleQubitGate {
                operation_index,
                gate,
            } => write!(
                f,
                "one-qubit gate {gate:?} at operation {operation_index} is unsupported by target"
            ),
            Self::UnsupportedMeasurement { operation_index } => write!(
                f,
                "measurement at operation {operation_index} is unsupported by target"
            ),
            Self::UnsupportedClassicalControl { operation_index } => write!(
                f,
                "classical conditional at operation {operation_index} is unsupported by target"
            ),
            Self::UnsupportedCnotDirection {
                operation_index,
                control,
                target,
            } => write!(
                f,
                "CNOT direction {control}->{target} at operation {operation_index} is unsupported and neither direction is available"
            ),
            Self::UnsupportedCnotDirectionCorrection {
                operation_index,
                control,
                target,
            } => write!(
                f,
                "reversing CNOT {control}->{target} at operation {operation_index} requires native H gates"
            ),
            Self::InvalidLoweredOperation {
                operation_index,
                reason,
            } => write!(
                f,
                "lowered operation {operation_index} violates target constraints: {reason}"
            ),
            Self::Validation(error) => write!(f, "lowered circuit failed validation: {error}"),
        }
    }
}

impl Error for TargetError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidTopology(error) => Some(error),
            Self::Routing(error) => Some(error),
            Self::Validation(error) => Some(error),
            Self::InsufficientQubits { .. }
            | Self::UnsupportedNoiseChannel { .. }
            | Self::UnsupportedSingleQubitGate { .. }
            | Self::UnsupportedMeasurement { .. }
            | Self::UnsupportedClassicalControl { .. }
            | Self::UnsupportedCnotDirection { .. }
            | Self::UnsupportedCnotDirectionCorrection { .. }
            | Self::InvalidLoweredOperation { .. } => None,
        }
    }
}

/// Error when a target profile's topology is invalid.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TargetValidationError {
    /// A target must contain at least one physical qubit.
    EmptyTopology,
    /// An edge endpoint is outside the physical-qubit range.
    QubitOutOfRange {
        /// Invalid physical-qubit index.
        qubit: usize,
        /// Number of physical qubits.
        num_qubits: usize,
    },
    /// Coupling edges cannot connect a qubit to itself.
    SelfLoop {
        /// Physical qubit on the invalid edge.
        qubit: usize,
    },
    /// A coupling edge appears more than once, in either endpoint order.
    DuplicateEdge {
        /// First physical qubit.
        first: usize,
        /// Second physical qubit.
        second: usize,
    },
    /// A one-qubit gate family appears more than once.
    DuplicateSingleQubitGate {
        /// Repeated one-qubit gate family.
        gate: SingleQubitGate,
    },
    /// Directed CNOT edges require CX as the native entangler.
    DirectedEdgesRequireCnot,
    /// A directed CNOT endpoint is outside the target.
    DirectedEdgeOutOfRange {
        /// Native CNOT control qubit.
        control: usize,
        /// Native CNOT target qubit.
        target: usize,
        /// Number of physical qubits.
        num_qubits: usize,
    },
    /// A directed CNOT edge connects a qubit to itself.
    DirectedEdgeSelfLoop {
        /// Invalid qubit index.
        qubit: usize,
    },
    /// A directed CNOT edge is absent from the undirected coupling graph.
    DirectedEdgeAbsent {
        /// Directed CNOT control qubit.
        control: usize,
        /// Directed CNOT target qubit.
        target: usize,
    },
    /// A directed CNOT edge appears more than once.
    DuplicateDirectedEdge {
        /// Directed CNOT control qubit.
        control: usize,
        /// Directed CNOT target qubit.
        target: usize,
    },
    /// A selected canonical one-qubit basis lacks a required native gate.
    MissingBasisGate {
        /// Selected basis.
        basis: OneQubitBasis,
        /// Missing native gate family.
        gate: SingleQubitGate,
    },
    /// A fidelity vector length does not match the topology.
    FidelityVectorLength {
        /// Vector length supplied.
        provided: usize,
        /// Number of physical qubits.
        expected: usize,
    },
    /// A fidelity is not finite or outside `(0, 1]`.
    FidelityOutOfRange {
        /// Which qubit or edge carried the bad value.
        location: String,
        /// The invalid value, formatted for display so the error stays `Eq`.
        value: String,
    },
    /// A fidelity references a pair that is not a coupling edge.
    FidelityEdgeAbsent {
        /// First qubit of the pair.
        first: usize,
        /// Second qubit of the pair.
        second: usize,
    },
    /// The same undirected edge appears twice in the fidelity list.
    DuplicateFidelityEdge {
        /// First qubit of the edge as supplied.
        first: usize,
        /// Second qubit of the edge as supplied.
        second: usize,
    },
}

impl fmt::Display for TargetValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyTopology => write!(f, "target topology must contain at least one qubit"),
            Self::QubitOutOfRange { qubit, num_qubits } => write!(
                f,
                "topology qubit {qubit} is outside the {num_qubits}-qubit target"
            ),
            Self::SelfLoop { qubit } => {
                write!(f, "topology contains a self-loop on qubit {qubit}")
            }
            Self::DuplicateEdge { first, second } => {
                write!(f, "topology contains duplicate edge ({first}, {second})")
            }
            Self::DuplicateSingleQubitGate { gate } => {
                write!(f, "target gate family {gate:?} appears more than once")
            }
            Self::DirectedEdgesRequireCnot => {
                write!(f, "directed CNOT edges require CX as the native entangler")
            }
            Self::DirectedEdgeOutOfRange {
                control,
                target,
                num_qubits,
            } => write!(
                f,
                "directed CNOT edge ({control}, {target}) is outside the {num_qubits}-qubit target"
            ),
            Self::DirectedEdgeSelfLoop { qubit } => {
                write!(f, "directed CNOT edge connects qubit {qubit} to itself")
            }
            Self::DirectedEdgeAbsent { control, target } => write!(
                f,
                "directed CNOT edge ({control}, {target}) is absent from the coupling graph"
            ),
            Self::DuplicateDirectedEdge { control, target } => write!(
                f,
                "target contains duplicate directed CNOT edge ({control}, {target})"
            ),
            Self::MissingBasisGate { basis, gate } => write!(
                f,
                "one-qubit basis {basis:?} requires native gate family {gate:?}"
            ),
            Self::FidelityVectorLength { provided, expected } => write!(
                f,
                "fidelity vector has {provided} entries but the target has {expected} qubits"
            ),
            Self::FidelityOutOfRange { location, value } => write!(
                f,
                "fidelity for {location} is {value}, expected a finite value in (0, 1]"
            ),
            Self::FidelityEdgeAbsent { first, second } => write!(
                f,
                "fidelity references ({first}, {second}) which is not a coupling edge"
            ),
            Self::DuplicateFidelityEdge { first, second } => write!(
                f,
                "fidelity for edge ({first}, {second}) is given more than once"
            ),
        }
    }
}

impl Error for TargetValidationError {}

fn interaction_degree_mapping(ir: &QuantumIr, target: &TargetProfile) -> Vec<usize> {
    if target.initial_placement == InitialPlacement::Identity
        || ir
            .operations()
            .iter()
            .any(|operation| matches!(operation, IrOperation::Swap { .. }))
    {
        return (0..ir.num_qubits()).collect();
    }
    let mut logical_degree = vec![0usize; ir.num_qubits()];
    for operation in ir.operations() {
        match *operation {
            IrOperation::Cnot { control, target } => {
                logical_degree[control.index()] += 1;
                logical_degree[target.index()] += 1;
            }
            IrOperation::Cz { first, second } => {
                logical_degree[first.index()] += 1;
                logical_degree[second.index()] += 1;
            }
            IrOperation::Swap { first, second } => {
                logical_degree[first.index()] += 1;
                logical_degree[second.index()] += 1;
            }
            IrOperation::Gate { target, .. }
            | IrOperation::Channel { target, .. }
            | IrOperation::Measure { target, .. }
            | IrOperation::ConditionalGate { target, .. } => {
                logical_degree[target.index()] += 1;
            }
        }
    }
    let mut logical_rank: Vec<usize> = (0..ir.num_qubits()).collect();
    logical_rank.sort_by(|&a, &b| {
        logical_degree[b]
            .cmp(&logical_degree[a])
            .then_with(|| a.cmp(&b))
    });
    let mut physical_degree = vec![0usize; target.num_qubits()];
    for &(first, second) in &target.coupling().edges {
        physical_degree[first] += 1;
        physical_degree[second] += 1;
    }
    let mut physical_rank: Vec<usize> = (0..target.num_qubits()).collect();
    physical_rank.sort_by(|&a, &b| {
        physical_degree[b]
            .cmp(&physical_degree[a])
            .then_with(|| a.cmp(&b))
    });
    let mut mapping = vec![0usize; ir.num_qubits()];
    for (logical, &physical) in logical_rank.iter().zip(physical_rank.iter()) {
        mapping[*logical] = physical;
    }
    mapping
}

/// A placement candidate scored by expected log-error, then by inserted SWAPs.
///
/// `log_error` is zero for every candidate when the target carries no
/// calibration snapshot, which leaves the comparison entirely to `swaps` and so
/// reproduces the original swap-count objective exactly.
#[derive(Clone, Copy, Debug)]
struct PlacementCost {
    log_error: f64,
    swaps: usize,
}

impl PlacementCost {
    /// Whether `self` is strictly better than `other`.
    fn is_better_than(self, other: Self) -> bool {
        self.log_error < other.log_error - 1e-12
            || ((self.log_error - other.log_error).abs() <= 1e-12 && self.swaps < other.swaps)
    }

    /// Whether two costs tie closely enough that the mapping order decides.
    fn ties(self, other: Self) -> bool {
        (self.log_error - other.log_error).abs() <= 1e-12 && self.swaps == other.swaps
    }
}

/// The negated natural log of a fidelity, i.e. the weight of a perfect gate.
fn log_error(fidelity: f64) -> f64 {
    -fidelity.ln()
}

/// Per-entangler cost of the best coupling path between two physical qubits,
/// as `(log-error, hops)` under lexicographic minimization.
///
/// Without a calibration snapshot every edge weighs zero, so the search
/// degenerates to hop count and the reported errors match the topological
/// distances the previous implementation used. A SWAP is priced at two
/// entangler equivalents because lowering one needs more than one native
/// entangler; the constant is a modeling choice, not a device measurement.
fn topology_path_costs(target: &TargetProfile) -> Vec<Vec<Option<(f64, usize)>>> {
    let coupling = target.coupling();
    let count = coupling.num_qubits;
    let edge_error = |first: usize, second: usize| -> f64 {
        target.fidelities().map_or(0.0, |calibration| {
            log_error(calibration.entangler_fidelity(first, second))
        })
    };
    (0..count)
        .map(|start| {
            let mut best: Vec<Option<(f64, usize)>> = vec![None; count];
            best[start] = Some((0.0, 0));
            // Dense relaxation: the topologies here are small device graphs,
            // so repeated passes over the edge list are simpler than a heap
            // and terminate because every weight is non-negative.
            loop {
                let mut changed = false;
                for &(first, second) in &coupling.edges {
                    for (from, to) in [(first, second), (second, first)] {
                        let Some((cost, hops)) = best[from] else {
                            continue;
                        };
                        let next = (cost + edge_error(from, to), hops + 1);
                        let better = match best[to] {
                            None => true,
                            Some(current) => {
                                next.0 < current.0 - 1e-15
                                    || ((next.0 - current.0).abs() <= 1e-15 && next.1 < current.1)
                            }
                        };
                        if better {
                            best[to] = Some(next);
                            changed = true;
                        }
                    }
                }
                if !changed {
                    break;
                }
            }
            best
        })
        .collect()
}

fn estimated_routing_swaps(
    ir: &QuantumIr,
    mapping: &[usize],
    paths: &[Vec<Option<(f64, usize)>>],
) -> usize {
    let mut total = 0usize;
    for operation in ir.operations() {
        let (first, second) = match *operation {
            IrOperation::Cnot { control, target } => (control.index(), target.index()),
            IrOperation::Cz { first, second } | IrOperation::Swap { first, second } => {
                (first.index(), second.index())
            }
            _ => continue,
        };
        let Some((_, hops)) = paths[mapping[first]][mapping[second]] else {
            return usize::MAX;
        };
        total = total.saturating_add(hops.saturating_sub(1).saturating_mul(2));
    }
    total
}

/// The expected log-error of running `ir` under `mapping`.
///
/// Covers both the entanglers priced along their routing path and the
/// single-qubit operations priced on the physical qubit hosting each logical
/// one, so a logical qubit moved onto a noisy wire pays for every gate it
/// carries. Returns `None` when the target has no calibration snapshot.
fn placement_log_error(
    ir: &QuantumIr,
    mapping: &[usize],
    paths: &[Vec<Option<(f64, usize)>>],
    calibration: &TargetFidelities,
) -> Option<f64> {
    let mut total = 0.0f64;
    for operation in ir.operations() {
        match *operation {
            IrOperation::Cnot { control, target } => {
                let (cost, _) = paths[mapping[control.index()]][mapping[target.index()]]?;
                total += cost;
            }
            IrOperation::Cz { first, second } | IrOperation::Swap { first, second } => {
                let (cost, _) = paths[mapping[first.index()]][mapping[second.index()]]?;
                total += cost;
            }
            IrOperation::Gate { target, .. }
            | IrOperation::Channel { target, .. }
            | IrOperation::Measure { target, .. }
            | IrOperation::ConditionalGate { target, .. } => {
                total += log_error(calibration.single_qubit_fidelity(mapping[target.index()]));
            }
        }
    }
    Some(total)
}

fn swap_count_mapping(ir: &QuantumIr, target: &TargetProfile) -> Vec<usize> {
    let physical_qubits = target.num_qubits();
    let logical_qubits = ir.num_qubits();
    if ir
        .operations()
        .iter()
        .any(|operation| matches!(operation, IrOperation::Swap { .. }))
    {
        return (0..logical_qubits).collect();
    }
    let paths = topology_path_costs(target);
    let calibration = target.fidelities();
    let identity: Vec<usize> = (0..logical_qubits).collect();
    let degree_seed = interaction_degree_mapping(ir, target);

    let cost = |mapping: &[usize]| -> PlacementCost {
        PlacementCost {
            log_error: calibration
                .and_then(|snapshot| placement_log_error(ir, mapping, &paths, snapshot))
                .unwrap_or(0.0),
            swaps: estimated_routing_swaps(ir, mapping, &paths),
        }
    };

    let improve = |mut mapping: Vec<usize>| {
        let mut current_cost = cost(&mapping);
        for _ in 0..physical_qubits {
            let mut best_mapping = None;
            let mut best_cost = current_cost;
            for first_logical in 0..logical_qubits {
                for second_logical in (first_logical + 1)..logical_qubits {
                    let mut candidate = mapping.clone();
                    candidate.swap(first_logical, second_logical);
                    let candidate_cost = cost(&candidate);
                    if candidate_cost.is_better_than(best_cost)
                        || (candidate_cost.ties(best_cost)
                            && best_mapping.as_ref().is_some_and(|best| candidate < *best))
                    {
                        best_mapping = Some(candidate);
                        best_cost = candidate_cost;
                    }
                }
                for physical in 0..physical_qubits {
                    if mapping.contains(&physical) {
                        continue;
                    }
                    let mut candidate = mapping.clone();
                    candidate[first_logical] = physical;
                    let candidate_cost = cost(&candidate);
                    if candidate_cost.is_better_than(best_cost)
                        || (candidate_cost.ties(best_cost)
                            && best_mapping.as_ref().is_some_and(|best| candidate < *best))
                    {
                        best_mapping = Some(candidate);
                        best_cost = candidate_cost;
                    }
                }
            }
            let Some(next_mapping) = best_mapping else {
                break;
            };
            mapping = next_mapping;
            current_cost = best_cost;
        }
        mapping
    };

    let identity = improve(identity);
    let degree_seed = improve(degree_seed);
    let identity_cost = cost(&identity);
    let degree_cost = cost(&degree_seed);
    if degree_cost.is_better_than(identity_cost)
        || (degree_cost.ties(identity_cost) && degree_seed < identity)
    {
        degree_seed
    } else {
        identity
    }
}

fn remap_circuit_for_layout(circuit: &crate::Circuit, mapping: &[usize]) -> crate::Circuit {
    let mut remapped = crate::Circuit::new();
    for operation in circuit.operations() {
        let remapped_operation = match operation.clone() {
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
        remapped.operations_mut().push(remapped_operation);
    }
    remapped
}

/// Route and decompose a logical IR for the supplied neutral target profile.
///
/// The existing router temporarily swaps logical operands along shortest paths
/// and restores their original index mapping after each remote gate. All
/// operations are therefore expressed in the target physical index space,
/// whose width is retained in the returned IR. A CNOT basis rewrites CZ and
/// SWAP; a CZ basis rewrites CNOT and SWAP. Single-qubit gates are left as-is.
pub fn lower_to_target(
    ir: &QuantumIr,
    target: &TargetProfile,
) -> Result<LoweredProgram, TargetError> {
    let logical_num_qubits = ir.num_qubits();
    if logical_num_qubits > target.num_qubits() {
        return Err(TargetError::InsufficientQubits {
            logical: logical_num_qubits,
            physical: target.num_qubits(),
        });
    }
    if let Some((operation_index, _)) = ir
        .operations()
        .iter()
        .enumerate()
        .find(|(_, operation)| matches!(operation, IrOperation::Channel { .. }))
    {
        return Err(TargetError::UnsupportedNoiseChannel { operation_index });
    }
    let logical_to_physical = match target.initial_placement {
        InitialPlacement::Identity => (0..ir.num_qubits()).collect(),
        InitialPlacement::InteractionDegree => interaction_degree_mapping(ir, target),
        InitialPlacement::SwapCount => swap_count_mapping(ir, target),
    };
    let mapped_circuit = remap_circuit_for_layout(&ir.to_circuit(), &logical_to_physical);
    let mut routed = mapped_circuit;
    let routing_swaps =
        try_route_to_hardware(&mut routed, target.coupling()).map_err(TargetError::Routing)?;
    let mut operations = Vec::new();
    for operation in routed.operations() {
        match (target.entangler_basis(), operation) {
            (EntanglerBasis::Cnot, CircuitOp::Cz { first, second }) => {
                operations.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: *second,
                });
                operations.push(CircuitOp::Cnot {
                    control: *first,
                    target: *second,
                });
                operations.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: *second,
                });
            }
            (EntanglerBasis::Cnot, CircuitOp::Swap { first, second }) => {
                operations.push(CircuitOp::Cnot {
                    control: *first,
                    target: *second,
                });
                operations.push(CircuitOp::Cnot {
                    control: *second,
                    target: *first,
                });
                operations.push(CircuitOp::Cnot {
                    control: *first,
                    target: *second,
                });
            }
            (EntanglerBasis::Cz, CircuitOp::Cnot { control, target }) => {
                operations.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: *target,
                });
                operations.push(CircuitOp::Cz {
                    first: *control,
                    second: *target,
                });
                operations.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: *target,
                });
            }
            (EntanglerBasis::Cz, CircuitOp::Swap { first, second }) => {
                for (control, target) in [(*first, *second), (*second, *first), (*first, *second)] {
                    operations.push(CircuitOp::SingleQubit {
                        gate: Gate::H,
                        target,
                    });
                    operations.push(CircuitOp::Cz {
                        first: control,
                        second: target,
                    });
                    operations.push(CircuitOp::SingleQubit {
                        gate: Gate::H,
                        target,
                    });
                }
            }
            (_, operation) => operations.push(operation.clone()),
        }
    }

    let lowered_circuit = {
        let mut circuit = crate::Circuit::new();
        *circuit.operations_mut() = operations;
        circuit
    };
    let mut lowered_circuit = lowered_circuit;
    let direction_corrections = correct_cnot_directions(&mut lowered_circuit, target)?;
    let one_qubit_decompositions = decompose_one_qubit_gates(&mut lowered_circuit, target)?;
    let lowered_ir = QuantumIr::from_circuit(
        &lowered_circuit,
        target.num_qubits(),
        ir.num_classical_bits(),
    )
    .map_err(TargetError::Validation)?;
    validate_target_operations(&lowered_ir, target)?;

    Ok(LoweredProgram {
        ir: lowered_ir,
        logical_num_qubits,
        logical_to_physical: logical_to_physical.clone(),
        final_logical_to_physical: logical_to_physical,
        coupling: target.coupling.clone(),
        directed_cx_edges: target.directed_cx_edges.clone(),
        initial_placement: target.initial_placement,
        one_qubit_basis: target.one_qubit_basis,
        single_qubit_gates: target.single_qubit_gates.clone(),
        supports_measurement: target.supports_measurement,
        supports_classical_control: target.supports_classical_control,
        routing_swaps,
        direction_corrections,
        one_qubit_decompositions,
        entangler_basis: target.entangler_basis(),
    })
}

fn correct_cnot_directions(
    circuit: &mut crate::Circuit,
    target: &TargetProfile,
) -> Result<usize, TargetError> {
    let Some(directed_edges) = &target.directed_cx_edges else {
        return Ok(0);
    };
    let mut corrected = Vec::with_capacity(circuit.operations().len());
    let mut corrections = 0;
    for (operation_index, operation) in circuit.operations().iter().cloned().enumerate() {
        match operation {
            CircuitOp::Cnot {
                control,
                target: target_qubit,
            } if !directed_edges.contains(&(control, target_qubit)) => {
                if !directed_edges.contains(&(target_qubit, control)) {
                    return Err(TargetError::UnsupportedCnotDirection {
                        operation_index,
                        control,
                        target: target_qubit,
                    });
                }
                if !target.single_qubit_gates.contains(&SingleQubitGate::H) {
                    return Err(TargetError::UnsupportedCnotDirectionCorrection {
                        operation_index,
                        control,
                        target: target_qubit,
                    });
                }
                corrected.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: control,
                });
                corrected.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: target_qubit,
                });
                corrected.push(CircuitOp::Cnot {
                    control: target_qubit,
                    target: control,
                });
                corrected.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: control,
                });
                corrected.push(CircuitOp::SingleQubit {
                    gate: Gate::H,
                    target: target_qubit,
                });
                corrections += 1;
            }
            _ => corrected.push(operation),
        }
    }
    *circuit.operations_mut() = corrected;
    Ok(corrections)
}

fn decompose_one_qubit_gates(
    circuit: &mut crate::Circuit,
    target: &TargetProfile,
) -> Result<usize, TargetError> {
    let Some(OneQubitBasis::RzH) = target.one_qubit_basis else {
        return Ok(0);
    };
    let mut decomposed = Vec::with_capacity(circuit.operations().len());
    let mut count = 0;
    for operation in circuit.operations().iter().cloned() {
        match operation {
            CircuitOp::SingleQubit {
                gate,
                target: qubit,
            } => {
                let segments = rz_h_segments(gate);
                if !segments.is_empty() && segments.as_slice() != [gate] {
                    count += 1;
                }
                for segment in segments {
                    decomposed.push(CircuitOp::SingleQubit {
                        gate: segment,
                        target: qubit,
                    });
                }
            }
            CircuitOp::ConditionalSingleQubit {
                classical_bit,
                value,
                gate,
                target: qubit,
            } => {
                let segments = rz_h_segments(gate);
                if !segments.is_empty() && segments.as_slice() != [gate] {
                    count += 1;
                }
                for segment in segments {
                    decomposed.push(CircuitOp::ConditionalSingleQubit {
                        classical_bit,
                        value,
                        gate: segment,
                        target: qubit,
                    });
                }
            }
            other => decomposed.push(other),
        }
    }
    *circuit.operations_mut() = decomposed;
    Ok(count)
}

fn rz_h_segments(gate: Gate) -> Vec<Gate> {
    match gate {
        Gate::I => Vec::new(),
        Gate::H => vec![Gate::H],
        Gate::Rz(theta) => vec![Gate::Rz(theta)],
        Gate::X => vec![Gate::H, Gate::Rz(std::f64::consts::PI), Gate::H],
        Gate::Y => vec![
            Gate::Rz(std::f64::consts::FRAC_PI_2),
            Gate::H,
            Gate::Rz(std::f64::consts::PI),
            Gate::H,
            Gate::Rz(-std::f64::consts::FRAC_PI_2),
        ],
        Gate::Z => vec![Gate::Rz(std::f64::consts::PI)],
        Gate::S => vec![Gate::Rz(std::f64::consts::FRAC_PI_2)],
        Gate::Sdg => vec![Gate::Rz(-std::f64::consts::FRAC_PI_2)],
        Gate::T => vec![Gate::Rz(std::f64::consts::FRAC_PI_4)],
        Gate::Tdg => vec![Gate::Rz(-std::f64::consts::FRAC_PI_4)],
        Gate::Rx(theta) => vec![Gate::H, Gate::Rz(theta), Gate::H],
        Gate::Ry(theta) => vec![
            Gate::Rz(-std::f64::consts::FRAC_PI_2),
            Gate::H,
            Gate::Rz(theta),
            Gate::H,
            Gate::Rz(std::f64::consts::FRAC_PI_2),
        ],
    }
}

fn validate_target_operations(ir: &QuantumIr, target: &TargetProfile) -> Result<(), TargetError> {
    for (operation_index, operation) in ir.operations().iter().enumerate() {
        match operation {
            IrOperation::Channel { .. } => {
                return Err(TargetError::UnsupportedNoiseChannel { operation_index });
            }
            IrOperation::Gate { gate, .. } => {
                let family = SingleQubitGate::from(*gate);
                if !target.single_qubit_gates.contains(&family) {
                    return Err(TargetError::UnsupportedSingleQubitGate {
                        operation_index,
                        gate: family,
                    });
                }
            }
            IrOperation::Cnot {
                control,
                target: qubit,
            } => {
                if target.entangler_basis != EntanglerBasis::Cnot
                    || !target
                        .coupling
                        .are_connected(control.index(), qubit.index())
                {
                    return Err(TargetError::InvalidLoweredOperation {
                        operation_index,
                        reason: "CNOT violates entangler-basis or coupling constraints",
                    });
                }
                if let Some(directed_edges) = &target.directed_cx_edges
                    && !directed_edges.contains(&(control.index(), qubit.index()))
                {
                    return Err(TargetError::InvalidLoweredOperation {
                        operation_index,
                        reason: "CNOT violates directed-edge constraints",
                    });
                }
            }
            IrOperation::Cz { first, second } => {
                if target.entangler_basis != EntanglerBasis::Cz
                    || !target.coupling.are_connected(first.index(), second.index())
                {
                    return Err(TargetError::InvalidLoweredOperation {
                        operation_index,
                        reason: "CZ violates entangler-basis or coupling constraints",
                    });
                }
            }
            IrOperation::Swap { .. } => {
                return Err(TargetError::InvalidLoweredOperation {
                    operation_index,
                    reason: "lowered program contains an undecomposed SWAP",
                });
            }
            IrOperation::Measure { .. } if !target.supports_measurement => {
                return Err(TargetError::UnsupportedMeasurement { operation_index });
            }
            IrOperation::ConditionalGate { .. } if !target.supports_classical_control => {
                return Err(TargetError::UnsupportedClassicalControl { operation_index });
            }
            IrOperation::ConditionalGate { gate, .. } => {
                let family = SingleQubitGate::from(*gate);
                if !target.single_qubit_gates.contains(&family) {
                    return Err(TargetError::UnsupportedSingleQubitGate {
                        operation_index,
                        gate: family,
                    });
                }
            }
            IrOperation::Measure { .. } => {}
        }
    }
    Ok(())
}
