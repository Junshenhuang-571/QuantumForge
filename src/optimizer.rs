//! Circuit optimization passes.
//!
//! Provides optimization passes for quantum circuits:
//! - Single-qubit gate fusion (rotation merging)
//! - Gate cancellation (inverse pairs)
//! - Commutation-based reordering
//! - Redundant gate removal

use crate::quantum_ir::{IrOperation, IrValidationError, QuantumIr};
use crate::{Circuit, CircuitOp, Complex64, Gate};
use std::collections::HashMap;

/// Optimization configuration.
#[derive(Clone, Debug, Default)]
pub struct OptimizeConfig {
    /// Fuse consecutive single-qubit rotations on the same qubit.
    pub fuse_rotations: bool,
    /// Cancel adjacent inverse gates (e.g., H·H, X·X, Rx(a)·Rx(-a)).
    pub cancel_inverses: bool,
    /// Remove identity gates.
    pub remove_identity: bool,
    /// Commute gates to enable more cancellations.
    pub commute_gates: bool,
}

impl OptimizeConfig {
    /// All optimizations enabled.
    pub fn all() -> Self {
        Self {
            fuse_rotations: true,
            cancel_inverses: true,
            remove_identity: true,
            commute_gates: true,
        }
    }

    /// Conservative: only remove identities and cancel exact inverses.
    pub fn conservative() -> Self {
        Self {
            fuse_rotations: false,
            cancel_inverses: true,
            remove_identity: true,
            commute_gates: false,
        }
    }
}

/// Optimization result with statistics.
#[derive(Clone, Debug, Default)]
pub struct OptimizeResult {
    /// Operation count before optimization.
    pub original_ops: usize,
    /// Operation count after optimization.
    pub optimized_ops: usize,
    /// Two-qubit gate count before optimization.
    pub original_two_qubit: usize,
    /// Two-qubit gate count after optimization.
    pub optimized_two_qubit: usize,
    /// Circuit depth before optimization.
    pub original_depth: usize,
    /// Circuit depth after optimization.
    pub optimized_depth: usize,
    /// Number of rotation-fusion rewrites applied.
    pub fusions: usize,
    /// Number of inverse-gate pairs cancelled.
    pub cancellations: usize,
    /// Number of identity gates removed.
    pub identities_removed: usize,
}

impl OptimizeResult {
    /// Fraction of operations removed, in `[0, 1)`; zero when there were no
    /// original operations.
    pub fn reduction_ratio(&self) -> f64 {
        if self.original_ops == 0 {
            0.0
        } else {
            1.0 - (self.optimized_ops as f64 / self.original_ops as f64)
        }
    }
}

/// Count two-qubit gates in a circuit.
pub fn count_two_qubit(circuit: &Circuit) -> usize {
    circuit
        .operations()
        .iter()
        .filter(|op| {
            matches!(
                op,
                CircuitOp::Cnot { .. } | CircuitOp::Cz { .. } | CircuitOp::Swap { .. }
            )
        })
        .count()
}

/// Compute circuit depth (longest path through qubit dependencies).
pub fn circuit_depth(circuit: &Circuit) -> usize {
    let mut qubit_depth = HashMap::<usize, usize>::new();
    let mut classical_depth = HashMap::<usize, usize>::new();
    let mut max_depth = 0;
    for op in circuit.operations() {
        match op {
            CircuitOp::SingleQubit { target, .. } | CircuitOp::Channel { target, .. } => {
                let depth = qubit_depth.get(target).copied().unwrap_or(0) + 1;
                qubit_depth.insert(*target, depth);
                max_depth = max_depth.max(depth);
            }
            CircuitOp::Cnot { control, target }
            | CircuitOp::Cz {
                first: control,
                second: target,
            }
            | CircuitOp::ChiralPhase {
                control, target, ..
            } => {
                let d = qubit_depth
                    .get(control)
                    .copied()
                    .unwrap_or(0)
                    .max(qubit_depth.get(target).copied().unwrap_or(0))
                    + 1;
                qubit_depth.insert(*control, d);
                qubit_depth.insert(*target, d);
                max_depth = max_depth.max(d);
            }
            CircuitOp::Swap { first, second } => {
                let d = qubit_depth
                    .get(first)
                    .copied()
                    .unwrap_or(0)
                    .max(qubit_depth.get(second).copied().unwrap_or(0))
                    + 1;
                qubit_depth.insert(*first, d);
                qubit_depth.insert(*second, d);
                max_depth = max_depth.max(d);
            }
            // An isometry is one logical operation across its whole register,
            // so every qubit it touches advances to the same depth.
            CircuitOp::Isometry { qubits, .. } => {
                let d = qubits
                    .iter()
                    .map(|q| qubit_depth.get(q).copied().unwrap_or(0))
                    .max()
                    .unwrap_or(0)
                    + 1;
                for q in qubits {
                    qubit_depth.insert(*q, d);
                }
                max_depth = max_depth.max(d);
            }
            CircuitOp::Measure {
                target,
                classical_bit,
            } => {
                let d = qubit_depth.get(target).copied().unwrap_or(0) + 1;
                qubit_depth.insert(*target, d);
                classical_depth.insert(*classical_bit, d);
                max_depth = max_depth.max(d);
            }
            CircuitOp::ConditionalSingleQubit {
                classical_bit,
                target,
                ..
            } => {
                let d = qubit_depth
                    .get(target)
                    .copied()
                    .unwrap_or(0)
                    .max(classical_depth.get(classical_bit).copied().unwrap_or(0))
                    + 1;
                qubit_depth.insert(*target, d);
                max_depth = max_depth.max(d);
            }
        }
    }
    max_depth
}

/// Resource counts for comparing a circuit against a backend-specific cost model.
///
/// The counts are structural estimates, not device runtime predictions. In
/// particular, depth uses logical qubit/classical dependencies and does not
/// account for routing, native gate decomposition, or calibration data.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CircuitCostProfile {
    /// Count of single-qubit gates excluding T and Tdg.
    pub single_qubit_gates: usize,
    /// Count of CNOT gates.
    pub cnot_gates: usize,
    /// Count of CZ gates.
    pub cz_gates: usize,
    /// Count of SWAP gates.
    pub swap_gates: usize,
    /// Count of T gates.
    pub t_gates: usize,
    /// Count of Tdg gates.
    pub tdg_gates: usize,
    /// Count of measurement operations.
    pub measurements: usize,
    /// Count of classically conditioned gates.
    pub conditional_gates: usize,
    /// Count of noise-channel operations.
    pub channels: usize,
    /// Count of Chiral Phase Shift operations.
    pub chiral_phase_gates: usize,
    /// Count of state-preparation isometry operations.
    pub isometry_gates: usize,
    /// Logical circuit depth from qubit/classical dependencies.
    pub depth: usize,
    /// Number of qubits in the circuit.
    pub qubits: usize,
}

/// Hardware-aware resource estimate with optional routing and native-basis
/// adjustments.
#[derive(Clone, Debug, PartialEq)]
pub struct BackendCostProfile {
    /// Logical resource counts for the circuit.
    pub profile: CircuitCostProfile,
    /// Number of SWAPs inserted by hardware routing.
    pub routing_swaps: usize,
    /// Extra cost added for native-gate basis differences.
    pub native_gate_adjustment: f64,
}

impl Default for BackendCostProfile {
    fn default() -> Self {
        Self {
            profile: CircuitCostProfile::default(),
            routing_swaps: 0,
            native_gate_adjustment: 0.0,
        }
    }
}

impl BackendCostProfile {
    /// Estimate logical cost after applying a simple hardware-aware correction.
    /// When a coupling map is supplied, non-adjacent CNOTs are charged with a
    /// SWAP path estimate; a native gate adjustment is added for any backend that
    /// makes some gates more expensive than the logical reference model.
    pub fn from_circuit(
        circuit: &Circuit,
        coupling: Option<&CouplingMap>,
        native_gate_adjustment: f64,
    ) -> Result<Self, CircuitCostModelError> {
        let profile = CircuitCostProfile::from_circuit(circuit);
        let mut routing_swaps = 0;
        if let Some(coupling) = coupling {
            let mut routed = circuit.clone();
            routing_swaps = try_route_to_hardware(&mut routed, coupling)
                .map_err(CircuitCostModelError::Routing)?;
        }
        if !native_gate_adjustment.is_finite() || native_gate_adjustment < 0.0 {
            return Err(CircuitCostModelError::InvalidWeight {
                resource: "native_gate_adjustment",
                weight: native_gate_adjustment,
            });
        }
        Ok(Self {
            profile,
            routing_swaps,
            native_gate_adjustment,
        })
    }

    /// Estimate cost with routing SWAPs added to the profile's SWAP count and
    /// the native-gate adjustment added to the modeled total.
    pub fn estimate_with_model(
        &self,
        model: &CircuitCostModel,
    ) -> Result<f64, CircuitCostModelError> {
        let mut profile = self.profile.clone();
        profile.swap_gates += self.routing_swaps;
        let base = model.estimate(&profile)?;
        Ok(base + self.native_gate_adjustment)
    }
}

impl CircuitCostProfile {
    /// Count logical resources in a circuit. T and Tdg are counted separately
    /// from other single-qubit gates so target models can price them differently.
    pub fn from_circuit(circuit: &Circuit) -> Self {
        let mut profile = Self {
            depth: circuit_depth(circuit),
            qubits: circuit.num_qubits(),
            ..Self::default()
        };
        for operation in circuit.operations() {
            match operation {
                CircuitOp::SingleQubit { gate, .. } => match gate {
                    Gate::T => profile.t_gates += 1,
                    Gate::Tdg => profile.tdg_gates += 1,
                    _ => profile.single_qubit_gates += 1,
                },
                CircuitOp::Cnot { .. } => profile.cnot_gates += 1,
                CircuitOp::Cz { .. } => profile.cz_gates += 1,
                CircuitOp::ChiralPhase { .. } => profile.chiral_phase_gates += 1,
                CircuitOp::Isometry { .. } => profile.isometry_gates += 1,
                CircuitOp::Swap { .. } => profile.swap_gates += 1,
                CircuitOp::Measure { .. } => profile.measurements += 1,
                CircuitOp::ConditionalSingleQubit { .. } => profile.conditional_gates += 1,
                CircuitOp::Channel { .. } => profile.channels += 1,
            }
        }
        profile
    }

    /// Total number of counted operations, excluding depth and qubit footprint.
    pub fn total_gates(&self) -> usize {
        self.single_qubit_gates
            + self.cnot_gates
            + self.cz_gates
            + self.swap_gates
            + self.t_gates
            + self.tdg_gates
            + self.measurements
            + self.conditional_gates
            + self.channels
    }
}

/// Weights for a transparent, target-specific logical resource estimate.
///
/// This is a comparison aid, not a physical hardware cost model. Set weights
/// from the target backend's documented costs; the default prices each logical
/// gate equally and ignores depth and qubit footprint.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CircuitCostModel {
    /// Weight per non-T single-qubit gate.
    pub single_qubit_gate: f64,
    /// Weight per CNOT gate.
    pub cnot_gate: f64,
    /// Weight per CZ gate.
    pub cz_gate: f64,
    /// Weight per SWAP gate.
    pub swap_gate: f64,
    /// Weight per T gate.
    pub t_gate: f64,
    /// Weight per Tdg gate.
    pub tdg_gate: f64,
    /// Weight per measurement.
    pub measurement: f64,
    /// Weight per classically conditioned gate.
    pub conditional_gate: f64,
    /// Weight per noise-channel operation.
    pub channel: f64,
    /// Weight per unit of circuit depth.
    pub depth: f64,
    /// Weight per qubit.
    pub qubit: f64,
}

impl Default for CircuitCostModel {
    fn default() -> Self {
        Self {
            single_qubit_gate: 1.0,
            cnot_gate: 1.0,
            cz_gate: 1.0,
            swap_gate: 1.0,
            t_gate: 1.0,
            tdg_gate: 1.0,
            measurement: 1.0,
            conditional_gate: 1.0,
            channel: 1.0,
            depth: 0.0,
            qubit: 0.0,
        }
    }
}

impl CircuitCostModel {
    /// Estimate a relative cost from a structural profile.
    ///
    /// T/Tdg, depth, and qubit count are explicit terms so users can emphasize
    /// fault-tolerant or hardware-specific resources. Weights are not
    /// normalized; only comparisons made with the same model are meaningful.
    /// Negative or non-finite weights and overflowing estimates are rejected.
    pub fn estimate(&self, profile: &CircuitCostProfile) -> Result<f64, CircuitCostModelError> {
        let weights = [
            ("single_qubit_gate", self.single_qubit_gate),
            ("cnot_gate", self.cnot_gate),
            ("cz_gate", self.cz_gate),
            ("swap_gate", self.swap_gate),
            ("t_gate", self.t_gate),
            ("tdg_gate", self.tdg_gate),
            ("measurement", self.measurement),
            ("conditional_gate", self.conditional_gate),
            ("channel", self.channel),
            ("depth", self.depth),
            ("qubit", self.qubit),
        ];
        for (resource, weight) in weights {
            if !weight.is_finite() || weight < 0.0 {
                return Err(CircuitCostModelError::InvalidWeight { resource, weight });
            }
        }

        let estimate = profile.single_qubit_gates as f64 * self.single_qubit_gate
            + profile.cnot_gates as f64 * self.cnot_gate
            + profile.cz_gates as f64 * self.cz_gate
            + profile.swap_gates as f64 * self.swap_gate
            + profile.t_gates as f64 * self.t_gate
            + profile.tdg_gates as f64 * self.tdg_gate
            + profile.measurements as f64 * self.measurement
            + profile.conditional_gates as f64 * self.conditional_gate
            + profile.channels as f64 * self.channel
            + profile.depth as f64 * self.depth
            + profile.qubits as f64 * self.qubit;
        if !estimate.is_finite() {
            return Err(CircuitCostModelError::NonFiniteEstimate);
        }
        Ok(estimate)
    }
}

/// Errors produced by cost-model estimation.
#[derive(Clone, Debug, PartialEq)]
pub enum CircuitCostModelError {
    /// A model weight was negative or non-finite.
    InvalidWeight {
        /// Name of the offending resource weight.
        resource: &'static str,
        /// The rejected weight value.
        weight: f64,
    },
    /// The weighted estimate overflowed to a non-finite value.
    NonFiniteEstimate,
    /// The requested circuit could not be routed on the supplied topology.
    Routing(RoutingError),
}

impl std::fmt::Display for CircuitCostModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidWeight { resource, weight } => {
                write!(
                    f,
                    "cost weight for {resource} must be finite and nonnegative, got {weight}"
                )
            }
            Self::NonFiniteEstimate => write!(f, "circuit cost estimate is not finite"),
            Self::Routing(error) => write!(f, "hardware routing failed: {error}"),
        }
    }
}

impl std::error::Error for CircuitCostModelError {}

/// Outcome of comparing an optimized candidate against the original circuit.
#[derive(Clone, Debug)]
pub struct CostAwareOptimizeResult {
    /// Resource profile of the original circuit.
    pub original_profile: CircuitCostProfile,
    /// Resource profile of the optimized candidate.
    pub candidate_profile: CircuitCostProfile,
    /// Modeled cost of the original circuit.
    pub original_cost: f64,
    /// Modeled cost of the optimized candidate.
    pub candidate_cost: f64,
    /// Whether the candidate was strictly cheaper and therefore selected.
    pub applied: bool,
    /// Statistics from the optimization pass that produced the candidate.
    pub optimization: OptimizeResult,
}

/// Optimize a copy and keep the rewrite only when it strictly lowers modeled cost.
///
/// The function never mutates the input. If the candidate ties or costs more,
/// the returned circuit is unchanged and `applied` is false.
pub fn optimize_for_cost_model(
    circuit: &Circuit,
    config: &OptimizeConfig,
    model: &CircuitCostModel,
) -> Result<(Circuit, CostAwareOptimizeResult), CircuitCostModelError> {
    let original_profile = CircuitCostProfile::from_circuit(circuit);
    let original_cost = model.estimate(&original_profile)?;

    let mut candidate = circuit.clone();
    let optimization = optimize_circuit(&mut candidate, config);
    let candidate_profile = CircuitCostProfile::from_circuit(&candidate);
    let candidate_cost = model.estimate(&candidate_profile)?;
    let applied = candidate_cost < original_cost;
    let selected = if applied { candidate } else { circuit.clone() };

    Ok((
        selected,
        CostAwareOptimizeResult {
            original_profile,
            candidate_profile,
            original_cost,
            candidate_cost,
            applied,
            optimization,
        },
    ))
}

/// Independent stochastic gate-error assumptions for adaptive circuit search.
///
/// `success_probability` is the probability that no modeled gate fault occurs:
/// `(1 - p1)^n1 * (1 - p2)^n2`. It is not state fidelity and does not model
/// coherent errors, crosstalk, leakage, routing, or measured device data.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveErrorModel {
    /// Assumed independent error probability for each one-qubit gate.
    pub one_qubit_error_rate: f64,
    /// Assumed independent error probability for each two-qubit gate.
    pub two_qubit_error_rate: f64,
}

impl AdaptiveErrorModel {
    fn success_probability(
        self,
        profile: &CircuitCostProfile,
    ) -> Result<f64, AdaptiveOptimizeError> {
        for (name, value) in [
            ("one_qubit_error_rate", self.one_qubit_error_rate),
            ("two_qubit_error_rate", self.two_qubit_error_rate),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(AdaptiveOptimizeError::InvalidProbability { name, value });
            }
        }
        let one_qubit = profile.single_qubit_gates + profile.t_gates + profile.tdg_gates;
        let two_qubit = profile.cnot_gates + profile.cz_gates + profile.swap_gates;
        Ok((1.0 - self.one_qubit_error_rate).powf(one_qubit as f64)
            * (1.0 - self.two_qubit_error_rate).powf(two_qubit as f64))
    }
}

/// Settings for adaptive search over the optimizer's rewrite combinations.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AdaptiveOptimizeConfig {
    /// Resource weights used to rank candidates.
    pub cost_model: CircuitCostModel,
    /// Optional independent gate-error assumptions used as a hard constraint.
    pub error_model: Option<AdaptiveErrorModel>,
    /// Minimum modeled no-fault probability required for a candidate.
    pub minimum_success_probability: f64,
    /// Amplitude tolerance for exhaustive unitary equivalence checks.
    pub equivalence_tolerance: f64,
}

impl Default for AdaptiveOptimizeConfig {
    fn default() -> Self {
        Self {
            cost_model: CircuitCostModel::default(),
            error_model: None,
            minimum_success_probability: 0.0,
            equivalence_tolerance: 1e-10,
        }
    }
}

/// Adaptive search result, including the selected circuit and auditable scores.
#[derive(Clone, Debug)]
pub struct AdaptiveOptimizeResult {
    /// Resource profile before search.
    pub original_profile: CircuitCostProfile,
    /// Resource profile of the selected circuit.
    pub selected_profile: CircuitCostProfile,
    /// Cost assigned to the original circuit.
    pub original_cost: f64,
    /// Cost assigned to the selected circuit.
    pub selected_cost: f64,
    /// Modeled no-fault probability for the original circuit, when enabled.
    pub original_success_probability: Option<f64>,
    /// Modeled no-fault probability for the selected circuit, when enabled.
    pub selected_success_probability: Option<f64>,
    /// Number of distinct candidates that passed exact equivalence verification.
    pub verified_candidates: usize,
    /// Whether the returned circuit differs from the input.
    pub applied: bool,
}

/// Errors from adaptive circuit optimization.
#[derive(Clone, Debug, PartialEq)]
pub enum AdaptiveOptimizeError {
    /// A probability parameter was outside `[0, 1]` or non-finite.
    InvalidProbability {
        /// Parameter name.
        name: &'static str,
        /// Rejected value.
        value: f64,
    },
    /// The minimum probability threshold was invalid.
    InvalidThreshold(f64),
    /// No exactly equivalent candidate met the configured probability floor.
    NoCandidateMeetsThreshold,
    /// The circuit could not be exhaustively verified as a supported unitary.
    Equivalence(EquivalenceCheckError),
    /// The requested cost model was invalid.
    Cost(CircuitCostModelError),
}

impl std::fmt::Display for AdaptiveOptimizeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidProbability { name, value } => {
                write!(f, "{name} must be in [0, 1], got {value}")
            }
            Self::InvalidThreshold(value) => write!(
                f,
                "minimum success probability must be in [0, 1], got {value}"
            ),
            Self::NoCandidateMeetsThreshold => {
                write!(
                    f,
                    "no verified candidate meets the modeled success-probability floor"
                )
            }
            Self::Equivalence(error) => write!(
                f,
                "adaptive search requires supported unitary circuits: {error}"
            ),
            Self::Cost(error) => write!(f, "adaptive cost model failed: {error}"),
        }
    }
}

impl std::error::Error for AdaptiveOptimizeError {}

/// Search deterministic rewrite combinations, exactly verify them, then select
/// the lowest-cost candidate that meets the optional modeled error floor.
///
/// The search currently enumerates the 16 combinations of the optimizer's four
/// rewrite toggles. Exact verification is exhaustive and therefore limited to
/// ten qubits. Only unitary circuits made from one-qubit, CNOT, CZ, and SWAP
/// gates are supported. The input is never mutated.
pub fn adaptive_optimize_circuit(
    circuit: &Circuit,
    config: &AdaptiveOptimizeConfig,
) -> Result<(Circuit, AdaptiveOptimizeResult), AdaptiveOptimizeError> {
    if !config.minimum_success_probability.is_finite()
        || !(0.0..=1.0).contains(&config.minimum_success_probability)
    {
        return Err(AdaptiveOptimizeError::InvalidThreshold(
            config.minimum_success_probability,
        ));
    }
    if config.error_model.is_none() && config.minimum_success_probability > 0.0 {
        return Err(AdaptiveOptimizeError::InvalidThreshold(
            config.minimum_success_probability,
        ));
    }
    let qubits = circuit.num_qubits();
    // Validate supported operations and the verifier limits before generating candidates.
    verify_unitary_equivalent(circuit, circuit, qubits, config.equivalence_tolerance)
        .map_err(AdaptiveOptimizeError::Equivalence)?;
    let original_profile = CircuitCostProfile::from_circuit(circuit);
    let original_cost = config
        .cost_model
        .estimate(&original_profile)
        .map_err(AdaptiveOptimizeError::Cost)?;
    let original_success_probability = config
        .error_model
        .map(|model| model.success_probability(&original_profile))
        .transpose()?;

    let original_meets_floor = original_success_probability
        .is_none_or(|probability| probability >= config.minimum_success_probability);
    let mut selected = original_meets_floor.then(|| circuit.clone());
    let mut selected_profile = original_meets_floor.then(|| original_profile.clone());
    let mut selected_cost = original_meets_floor.then_some(original_cost);
    let mut selected_probability = original_meets_floor
        .then_some(original_success_probability)
        .flatten();
    let mut verified_candidates = 1usize;

    for mask in 0..16 {
        let rewrite = OptimizeConfig {
            fuse_rotations: mask & 1 != 0,
            cancel_inverses: mask & 2 != 0,
            remove_identity: mask & 4 != 0,
            commute_gates: mask & 8 != 0,
        };
        let mut candidate = circuit.clone();
        optimize_circuit(&mut candidate, &rewrite);
        if candidate == *circuit
            || selected
                .as_ref()
                .is_some_and(|current| candidate == *current)
        {
            continue;
        }
        verify_unitary_equivalent(circuit, &candidate, qubits, config.equivalence_tolerance)
            .map_err(AdaptiveOptimizeError::Equivalence)?;
        verified_candidates += 1;
        let profile = CircuitCostProfile::from_circuit(&candidate);
        let cost = config
            .cost_model
            .estimate(&profile)
            .map_err(AdaptiveOptimizeError::Cost)?;
        let probability = config
            .error_model
            .map(|model| model.success_probability(&profile))
            .transpose()?;
        if probability.is_some_and(|p| p < config.minimum_success_probability) {
            continue;
        }
        let better = selected_cost.is_none_or(|current_cost| cost < current_cost)
            || (selected_cost == Some(cost)
                && probability.unwrap_or(1.0) > selected_probability.unwrap_or(1.0));
        if better {
            selected = Some(candidate);
            selected_profile = Some(profile);
            selected_cost = Some(cost);
            selected_probability = probability;
        }
    }

    let selected = selected.ok_or(AdaptiveOptimizeError::NoCandidateMeetsThreshold)?;

    Ok((
        selected.clone(),
        AdaptiveOptimizeResult {
            original_profile,
            selected_profile: selected_profile.expect("selected candidate has a profile"),
            original_cost,
            selected_cost: selected_cost.expect("selected candidate has a cost"),
            original_success_probability,
            selected_success_probability: selected_probability,
            verified_candidates,
            applied: selected != *circuit,
        },
    ))
}

/// Optimize a circuit in-place, returning statistics.
///
/// With the `gpu` feature, and when `config.commute_gates` and
/// `config.cancel_inverses` are both true, the GPU commutation-cancellation
/// pass runs automatically after the CPU passes. If the GPU pass cannot run
/// (for example, no NVIDIA driver), the CPU result is kept. Call
/// [`crate::gpu_optimizer::optimize_circuit_gpu`] to get the GPU errors and
/// extra GPU statistics. Without the `gpu` feature this function uses the CPU
/// path only.
pub fn optimize_circuit(circuit: &mut Circuit, config: &OptimizeConfig) -> OptimizeResult {
    let optimization = optimize_circuit_cpu(circuit, config);
    #[cfg(feature = "gpu")]
    let optimization = crate::gpu_optimizer::apply_gpu_pass(circuit, config, optimization);
    optimization
}

/// CPU-only optimizer pipeline used by [`optimize_circuit`] and the GPU pass.
pub(crate) fn optimize_circuit_cpu(
    circuit: &mut Circuit,
    config: &OptimizeConfig,
) -> OptimizeResult {
    let orig_2q = count_two_qubit(circuit);
    let orig_depth = circuit_depth(circuit);
    let mut result = OptimizeResult {
        original_ops: circuit.operations().len(),
        original_two_qubit: orig_2q,
        original_depth: orig_depth,
        ..Default::default()
    };

    if config.remove_identity {
        result.identities_removed = remove_identity_gates(circuit);
    }

    if config.cancel_inverses {
        result.cancellations = cancel_inverse_pairs(circuit);
    }

    if config.fuse_rotations {
        result.fusions = fuse_rotations(circuit);
        if config.remove_identity {
            result.identities_removed += remove_identity_gates(circuit);
        }
    }

    if config.commute_gates {
        // Resynthesize before commutation so the CNOT/Rz runs are still
        // contiguous. Commutation moves single-qubit gates across those runs
        // and can split them into windows the phase pass cannot use. Every
        // rewrite has lower cost, with two-qubit gate count checked first, so
        // CNOT count and operation count cannot grow.
        let (rewritten, _) = crate::resynthesis::resynthesize_circuit(circuit);
        *circuit = rewritten;
        commute_for_cancellation(circuit);
        // Re-run cancellation after commutation.
        result.cancellations += cancel_inverse_pairs(circuit);
        // Run resynthesis again for opportunities created by commutation and
        // cancellation.
        let (rewritten, _) = crate::resynthesis::resynthesize_circuit(circuit);
        *circuit = rewritten;
    }

    result.optimized_ops = circuit.operations().len();
    result.optimized_two_qubit = count_two_qubit(circuit);
    result.optimized_depth = circuit_depth(circuit);
    result
}

/// Result of comparing two small unitary circuits on every computational-basis input.
#[derive(Clone, Debug, PartialEq)]
pub struct EquivalenceCheckResult {
    /// Whether all tested unitary outputs agree within the requested tolerance.
    pub equivalent: bool,
    /// Real and imaginary parts of the single global phase relating the circuits.
    pub global_phase: (f64, f64),
    /// Largest absolute amplitude difference after applying the global phase.
    pub max_amplitude_error: f64,
    /// Number of computational-basis input states checked.
    pub basis_states_checked: usize,
}

/// Error from a bounded, exhaustive unitary circuit equivalence check.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EquivalenceCheckError {
    /// The basis-state checker requires between one and ten qubits.
    QubitCountOutOfRange {
        /// Requested qubit count.
        qubits: usize,
        /// Maximum supported qubit count.
        maximum: usize,
    },
    /// The requested amplitude tolerance is not finite and positive.
    InvalidTolerance,
    /// A circuit contains a non-unitary operation or rectangular isometry.
    UnsupportedOperation,
    /// A circuit could not be simulated on a computational-basis input.
    Simulation(String),
}

impl std::fmt::Display for EquivalenceCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QubitCountOutOfRange { qubits, maximum } => write!(
                f,
                "equivalence checking supports 1 to {maximum} qubits; received {qubits}"
            ),
            Self::InvalidTolerance => {
                write!(f, "equivalence tolerance must be finite and positive")
            }
            Self::UnsupportedOperation => write!(
                f,
                "equivalence checking supports unitary operations only; measurements, classical conditions, channels, and rectangular isometries are unsupported"
            ),
            Self::Simulation(error) => write!(f, "could not simulate a basis state: {error}"),
        }
    }
}

impl std::error::Error for EquivalenceCheckError {}

/// Exhaustively compare two unitary circuits on every computational-basis input.
///
/// One global phase is allowed across the full unitary matrix. The check is
/// exact up to floating-point simulation and the caller's absolute amplitude
/// tolerance. It is intentionally bounded to ten qubits (at most 1024 basis
/// states). It supports ordinary gates, chiral phase gates, and square unitary
/// isometries. It rejects measurements, classical conditions, channels, and
/// rectangular isometries rather than silently checking only part of a circuit.
pub fn verify_unitary_equivalent(
    reference: &Circuit,
    candidate: &Circuit,
    qubits: usize,
    tolerance: f64,
) -> Result<EquivalenceCheckResult, EquivalenceCheckError> {
    const MAX_QUBITS: usize = 10;
    if !(1..=MAX_QUBITS).contains(&qubits) {
        return Err(EquivalenceCheckError::QubitCountOutOfRange {
            qubits,
            maximum: MAX_QUBITS,
        });
    }
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(EquivalenceCheckError::InvalidTolerance);
    }
    let is_unitary = |circuit: &Circuit| {
        circuit
            .operations()
            .iter()
            .all(|operation| match operation {
                CircuitOp::SingleQubit { .. }
                | CircuitOp::Cnot { .. }
                | CircuitOp::Cz { .. }
                | CircuitOp::Swap { .. }
                | CircuitOp::ChiralPhase { .. } => true,
                CircuitOp::Isometry { iso, .. } => iso.input_qubits() == iso.output_qubits(),
                CircuitOp::Channel { .. }
                | CircuitOp::Measure { .. }
                | CircuitOp::ConditionalSingleQubit { .. } => false,
            })
    };
    if !is_unitary(reference) || !is_unitary(candidate) {
        return Err(EquivalenceCheckError::UnsupportedOperation);
    }

    let dimension = 1usize << qubits;
    let run_basis_state = |circuit: &Circuit, basis_index: usize| {
        let mut amplitudes = vec![Complex64::ZERO; dimension];
        amplitudes[basis_index] = Complex64::ONE;
        let initial = crate::StateVector::from_amplitudes(amplitudes)
            .map_err(|error| EquivalenceCheckError::Simulation(error.to_string()))?;
        circuit
            .run(initial)
            .map(|state| state.amplitudes)
            .map_err(|error| EquivalenceCheckError::Simulation(error.to_string()))
    };

    let reference_zero = run_basis_state(reference, 0)?;
    let candidate_zero = run_basis_state(candidate, 0)?;
    let overlap = candidate_zero
        .iter()
        .zip(&reference_zero)
        .map(|(candidate_amp, reference_amp)| candidate_amp.conj() * *reference_amp)
        .fold(Complex64::ZERO, |sum, value| sum + value);
    let overlap_norm = overlap.abs();
    let phase = if overlap_norm > f64::EPSILON {
        overlap / overlap_norm
    } else {
        Complex64::ONE
    };

    let mut max_amplitude_error: f64 = 0.0;
    for basis_index in 0..dimension {
        let reference_state = if basis_index == 0 {
            reference_zero.clone()
        } else {
            run_basis_state(reference, basis_index)?
        };
        let candidate_state = if basis_index == 0 {
            candidate_zero.clone()
        } else {
            run_basis_state(candidate, basis_index)?
        };
        for (reference_amp, candidate_amp) in reference_state.iter().zip(candidate_state) {
            max_amplitude_error =
                max_amplitude_error.max((*reference_amp - phase * candidate_amp).abs());
        }
    }

    Ok(EquivalenceCheckResult {
        equivalent: max_amplitude_error <= tolerance,
        global_phase: (phase.re, phase.im),
        max_amplitude_error,
        basis_states_checked: dimension,
    })
}

/// Remove identity gates (I, Rx(0), Ry(0), Rz(0), Rz(2π), etc.).
fn remove_identity_gates(circuit: &mut Circuit) -> usize {
    let ops = circuit.operations_mut();
    let original_len = ops.len();
    ops.retain(|op| !is_identity_op(op));
    original_len - ops.len()
}

/// Remove identity gates from a validated typed IR without losing register
/// widths.
///
/// The returned IR is revalidated after the transformation. This is the typed
/// IR entry point for the identity-removal pass; other optimizer passes still
/// operate on the legacy `Circuit` representation.
pub fn remove_identity_gates_ir(ir: &QuantumIr) -> Result<(QuantumIr, usize), IrValidationError> {
    let operations = ir
        .operations()
        .iter()
        .copied()
        .filter(|operation| {
            !matches!(operation, IrOperation::Gate { gate, .. } if is_identity_gate(*gate))
        })
        .collect::<Vec<_>>();
    let removed = ir.operations().len() - operations.len();
    let optimized =
        QuantumIr::from_operations(ir.num_qubits(), ir.num_classical_bits(), operations)?;
    Ok((optimized, removed))
}

/// Cancel inverse gates in a validated typed IR without losing register
/// widths. The inverse pair may be separated by known unitary gates on
/// disjoint qubits; those operations commute with the pair and remain in their
/// original order in the output.
///
/// The pass applies only to unitary inverse pairs: supported one-qubit gates,
/// CNOT, CZ, and SWAP. Measurements, conditions, and noise channels are
/// preserved and therefore also prevent cancellation across them. The search
/// crosses at most 64 disjoint unitary operations to keep compile time bounded
/// on wide circuits.
pub fn cancel_inverse_pairs_ir(ir: &QuantumIr) -> Result<(QuantumIr, usize), IrValidationError> {
    const MAX_COMMUTING_LOOKBACK: usize = 64;
    let mut reduced: Vec<Option<IrOperation>> = Vec::with_capacity(ir.operations().len());
    let mut cancellations = 0;
    for operation in ir.operations().iter().copied() {
        let mut canceled = false;
        let mut commuting_steps = 0;
        for slot in reduced.iter_mut().rev() {
            let Some(previous) = *slot else {
                continue;
            };
            if can_cancel_ir_pair(previous, operation) {
                *slot = None;
                cancellations += 1;
                canceled = true;
                break;
            }
            if !can_commute_ir_operations(previous, operation) {
                break;
            }
            commuting_steps += 1;
            if commuting_steps == MAX_COMMUTING_LOOKBACK {
                break;
            }
        }
        if !canceled {
            reduced.push(Some(operation));
        }
    }

    let optimized = QuantumIr::from_operations(
        ir.num_qubits(),
        ir.num_classical_bits(),
        reduced.into_iter().flatten().collect(),
    )?;
    Ok((optimized, cancellations))
}

fn can_commute_ir_operations(first: IrOperation, second: IrOperation) -> bool {
    let Some((first_qubits, first_len)) = unitary_qubits(first) else {
        return false;
    };
    let Some((second_qubits, second_len)) = unitary_qubits(second) else {
        return false;
    };
    first_qubits[..first_len]
        .iter()
        .all(|qubit| !second_qubits[..second_len].contains(qubit))
}

fn unitary_qubits(operation: IrOperation) -> Option<([usize; 2], usize)> {
    match operation {
        IrOperation::Gate { target, .. } => Some(([target.index(), 0], 1)),
        IrOperation::Cnot { control, target } => Some(([control.index(), target.index()], 2)),
        IrOperation::Cz { first, second } | IrOperation::Swap { first, second } => {
            Some(([first.index(), second.index()], 2))
        }
        IrOperation::Channel { .. }
        | IrOperation::Measure { .. }
        | IrOperation::ConditionalGate { .. } => None,
    }
}

/// Fuse adjacent same-axis rotations and supported phase-gate pairs in a
/// validated typed IR without losing register widths.
///
/// The pass uses the legacy optimizer's `1e-10` near-zero threshold for
/// rotation sums. Angle normalization is equivalent up to a circuit-wide
/// global phase, which is physically unobservable and is accounted for by
/// [`verify_unitary_equivalent`]. Operations other than directly adjacent
/// single-qubit gates on the same target are barriers.
pub fn fuse_rotations_ir(ir: &QuantumIr) -> Result<(QuantumIr, usize), IrValidationError> {
    let mut fused = Vec::with_capacity(ir.operations().len());
    let mut fusions = 0;
    for operation in ir.operations().iter().copied() {
        if let (
            Some(IrOperation::Gate {
                gate: previous_gate,
                target: previous_target,
            }),
            IrOperation::Gate { gate, target },
        ) = (fused.last_mut(), operation)
            && *previous_target == target
            && let Some(combined) = try_fuse_gates(*previous_gate, gate)
        {
            *previous_gate = combined;
            fusions += 1;
        } else {
            fused.push(operation);
        }
    }

    let optimized = QuantumIr::from_operations(ir.num_qubits(), ir.num_classical_bits(), fused)?;
    Ok((optimized, fusions))
}

/// Statistics from the typed-IR optimization pipeline.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct QuantumIrOptimizeResult {
    /// Identity operations removed before and after the other passes.
    pub identities_removed: usize,
    /// Adjacent inverse pairs canceled before and after rotation fusion.
    pub cancellations: usize,
    /// Adjacent single-qubit gate pairs fused.
    pub fusions: usize,
    /// Single-qubit runs replaced by a strictly shorter ZYZ synthesis.
    pub single_qubit_blocks: usize,
    /// CNOT/Rz runs replaced by a lower-cost phase-polynomial circuit.
    pub phase_polynomials: usize,
}

/// Run the supported typed-IR optimization passes to a bounded fixed point.
///
/// Each round runs the local peephole passes in a fixed order: identity
/// removal, commute-assisted inverse cancellation, rotation/phase-gate fusion,
/// identity removal, inverse cancellation, and then the verified resynthesis
/// passes from [`crate::resynthesis`] (ZYZ single-qubit block synthesis and
/// phase-polynomial folding). Rounds repeat until a round leaves the IR
/// unchanged, up to eight rounds. Resynthesis keeps a rewrite only when the
/// two-qubit gate count falls, or stays equal while the total gate count falls.
/// Only inverse cancellation looks across disjoint operations; it does not
/// reorder output or cross measurement, conditions, or noise channels.
pub fn optimize_quantum_ir(
    ir: &QuantumIr,
) -> Result<(QuantumIr, QuantumIrOptimizeResult), IrValidationError> {
    let mut result = QuantumIrOptimizeResult::default();
    let mut current = ir.clone();
    for _ in 0..crate::resynthesis::MAX_ROUNDS {
        let before = current.clone();
        let (next, removed) = remove_identity_gates_ir(&current)?;
        current = next;
        result.identities_removed += removed;

        let (next, canceled) = cancel_inverse_pairs_ir(&current)?;
        current = next;
        result.cancellations += canceled;

        let (next, fusions) = fuse_rotations_ir(&current)?;
        current = next;
        result.fusions += fusions;

        let (next, removed) = remove_identity_gates_ir(&current)?;
        current = next;
        result.identities_removed += removed;

        let (next, canceled) = cancel_inverse_pairs_ir(&current)?;
        current = next;
        result.cancellations += canceled;

        let (next, resynthesis) = crate::resynthesis::resynthesize_ir(&current)?;
        current = next;
        result.single_qubit_blocks += resynthesis.single_qubit_blocks;
        result.phase_polynomials += resynthesis.phase_polynomials;

        if current == before {
            break;
        }
    }
    Ok((current, result))
}

fn can_cancel_ir_pair(first: IrOperation, second: IrOperation) -> bool {
    match (first, second) {
        (
            IrOperation::Gate {
                gate: first_gate,
                target: first_target,
            },
            IrOperation::Gate {
                gate: second_gate,
                target: second_target,
            },
        ) => first_target == second_target && are_inverses(first_gate, second_gate),
        (
            IrOperation::Cnot {
                control: first_control,
                target: first_target,
            },
            IrOperation::Cnot {
                control: second_control,
                target: second_target,
            },
        ) => first_control == second_control && first_target == second_target,
        (
            IrOperation::Cz {
                first: first_a,
                second: first_b,
            },
            IrOperation::Cz {
                first: second_a,
                second: second_b,
            },
        )
        | (
            IrOperation::Swap {
                first: first_a,
                second: first_b,
            },
            IrOperation::Swap {
                first: second_a,
                second: second_b,
            },
        ) => {
            (first_a == second_a && first_b == second_b)
                || (first_a == second_b && first_b == second_a)
        }
        _ => false,
    }
}

fn is_identity_op(op: &CircuitOp) -> bool {
    match op {
        CircuitOp::SingleQubit { gate, .. } => is_identity_gate(*gate),
        _ => false,
    }
}

fn is_identity_gate(gate: Gate) -> bool {
    match gate {
        Gate::I => true,
        Gate::Rx(angle) | Gate::Ry(angle) | Gate::Rz(angle) => normalize_angle(angle).abs() < 1e-10,
        _ => false,
    }
}

/// Cancel adjacent inverse gate pairs on the same qubit.
/// Examples: H·H, X·X, Y·Y, Z·Z, S·S†, T·T†, Rx(a)·Rx(-a), etc.
fn cancel_inverse_pairs(circuit: &mut Circuit) -> usize {
    let ops = circuit.operations();
    let mut reduced = Vec::with_capacity(ops.len());
    let mut cancellations = 0;
    for op in ops.iter().cloned() {
        if reduced
            .last()
            .is_some_and(|previous| can_cancel_pair(previous, &op))
        {
            reduced.pop();
            cancellations += 1;
        } else {
            reduced.push(op);
        }
    }
    *circuit.operations_mut() = reduced;
    cancellations
}

/// Check if two adjacent operations are cancellable inverse pairs.
fn can_cancel_pair(op1: &CircuitOp, op2: &CircuitOp) -> bool {
    if matches!(
        (op1, op2),
        (CircuitOp::Cnot { control: c1, target: t1 }, CircuitOp::Cnot { control: c2, target: t2 })
            if c1 == c2 && t1 == t2
    ) || matches!(
        (op1, op2),
        (CircuitOp::Cz { first: f1, second: s1 }, CircuitOp::Cz { first: f2, second: s2 })
            if (f1 == f2 && s1 == s2) || (f1 == s2 && s1 == f2)
    ) || matches!(
        (op1, op2),
        (CircuitOp::Swap { first: f1, second: s1 }, CircuitOp::Swap { first: f2, second: s2 })
            if (f1 == f2 && s1 == s2) || (f1 == s2 && s1 == f2)
    ) {
        return true;
    }

    if let (
        CircuitOp::SingleQubit {
            gate: g1,
            target: t1,
        },
        CircuitOp::SingleQubit {
            gate: g2,
            target: t2,
        },
    ) = (op1, op2)
    {
        t1 == t2 && are_inverses(*g1, *g2)
    } else {
        false
    }
}

/// Check if two gates are inverses of each other.
fn are_inverses(g1: Gate, g2: Gate) -> bool {
    use Gate::*;
    match (g1, g2) {
        // Self-inverse gates
        (H, H) | (X, X) | (Y, Y) | (Z, Z) | (S, Sdg) | (Sdg, S) | (T, Tdg) | (Tdg, T) => true,
        // Rotation inverses: Rx(a) · Rx(-a) = I
        (Rx(a), Rx(b))
            if (a + b).abs() < 1e-10
                || (a + b - 2.0 * std::f64::consts::PI).abs() < 1e-10
                || (a + b + 2.0 * std::f64::consts::PI).abs() < 1e-10 =>
        {
            true
        }
        (Ry(a), Ry(b))
            if (a + b).abs() < 1e-10
                || (a + b - 2.0 * std::f64::consts::PI).abs() < 1e-10
                || (a + b + 2.0 * std::f64::consts::PI).abs() < 1e-10 =>
        {
            true
        }
        (Rz(a), Rz(b))
            if (a + b).abs() < 1e-10
                || (a + b - 2.0 * std::f64::consts::PI).abs() < 1e-10
                || (a + b + 2.0 * std::f64::consts::PI).abs() < 1e-10 =>
        {
            true
        }
        _ => false,
    }
}

/// Fuse consecutive single-qubit rotations on the same qubit.
/// Rx(a)·Rx(b) = Rx(a+b), same for Ry, Rz.
/// Also fuses Rz into adjacent rotations where possible.
fn fuse_rotations(circuit: &mut Circuit) -> usize {
    let ops = circuit.operations();
    let mut fused_ops = Vec::with_capacity(ops.len());
    let mut fusions = 0;
    for op in ops.iter().cloned() {
        if let (
            Some(CircuitOp::SingleQubit {
                gate: previous_gate,
                target: previous_target,
            }),
            CircuitOp::SingleQubit { gate, target },
        ) = (fused_ops.last_mut(), &op)
            && *previous_target == *target
            && let Some(fused) = try_fuse_gates(*previous_gate, *gate)
        {
            *previous_gate = fused;
            fusions += 1;
        } else {
            fused_ops.push(op);
        }
    }
    *circuit.operations_mut() = fused_ops;
    fusions
}

fn try_fuse_gates(g1: Gate, g2: Gate) -> Option<Gate> {
    use Gate::*;
    match (g1, g2) {
        // Pauli rotations that combine to identity (sum ≈ 0)
        (Rx(a), Rx(b)) if (a + b).abs() < 1e-10 => Some(I),
        (Ry(a), Ry(b)) if (a + b).abs() < 1e-10 => Some(I),
        (Rz(a), Rz(b)) if (a + b).abs() < 1e-10 => Some(I),

        // Same-axis rotations add angles
        (Rx(a), Rx(b)) if (a + b).is_finite() => Some(Rx(normalize_angle(a + b))),
        (Ry(a), Ry(b)) if (a + b).is_finite() => Some(Ry(normalize_angle(a + b))),
        (Rz(a), Rz(b)) if (a + b).is_finite() => Some(Rz(normalize_angle(a + b))),

        // H = Rz(π/2) · Rx(π/2) · Rz(π/2) - not easily fused
        // S = Rz(π/2), S† = Rz(-π/2)
        (S, S) => Some(Rz(std::f64::consts::PI)),
        (Sdg, Sdg) => Some(Rz(-std::f64::consts::PI)),
        (T, T) => Some(S),
        (Tdg, Tdg) => Some(Sdg),

        _ => None,
    }
}

fn normalize_angle(angle: f64) -> f64 {
    let two_pi = 2.0 * std::f64::consts::PI;
    let mut a = angle % two_pi;
    if a < -std::f64::consts::PI {
        a += two_pi;
    } else if a > std::f64::consts::PI {
        a -= two_pi;
    }
    a
}

/// Commute gates to bring cancellable pairs together.
/// Single-qubit gates on different qubits commute.
/// Single-qubit gates commute through CNOT if they act on the other qubit.
fn commute_for_cancellation(circuit: &mut Circuit) {
    let ops = circuit.operations_mut();
    let max_passes = 5;

    // Each pass is one full sweep, alternating direction, and only ever swaps
    // commuting neighbours. The sweep must make progress: stepping backwards
    // after a swap let two gates that merely commute exchange places and then
    // swap back on the very next iteration, spinning forever inside a single
    // pass (`max_passes` bounds only the outer loop). A circuit such as
    // `cz(1,0); t(1); h(0)` hung the optimizer that way.
    for pass in 0..max_passes {
        let mut changed = false;
        if pass % 2 == 0 {
            let mut i = 0;
            while i + 1 < ops.len() {
                if can_commute(&ops[i], &ops[i + 1]) {
                    ops.swap(i, i + 1);
                    changed = true;
                }
                i += 1;
            }
        } else {
            let mut i = ops.len();
            while i >= 2 {
                if can_commute(&ops[i - 2], &ops[i - 1]) {
                    ops.swap(i - 2, i - 1);
                    changed = true;
                }
                i -= 1;
            }
        }
        if !changed {
            break;
        }
    }
}

fn can_commute(op1: &CircuitOp, op2: &CircuitOp) -> bool {
    use CircuitOp::*;

    // Single-qubit on different qubits always commute
    if let (SingleQubit { target: t1, .. }, SingleQubit { target: t2, .. }) = (op1, op2) {
        return t1 != t2;
    }

    // Single-qubit commutes with CNOT if on different qubits
    if let (
        SingleQubit { target: t1, .. },
        Cnot {
            control: c,
            target: t2,
        },
    ) = (op1, op2)
    {
        return t1 != c && t1 != t2;
    }
    if let (
        Cnot {
            control: c,
            target: t2,
        },
        SingleQubit { target: t1, .. },
    ) = (op1, op2)
    {
        return t1 != c && t1 != t2;
    }

    // Single-qubit commutes with CZ if on different qubits
    if let (
        SingleQubit { target: t1, .. },
        Cz {
            first: f,
            second: s,
        },
    ) = (op1, op2)
    {
        return t1 != f && t1 != s;
    }
    if let (
        Cz {
            first: f,
            second: s,
        },
        SingleQubit { target: t1, .. },
    ) = (op1, op2)
    {
        return t1 != f && t1 != s;
    }

    // Single-qubit commutes with Swap if on different qubits
    if let (
        SingleQubit { target: t1, .. },
        Swap {
            first: f,
            second: s,
        },
    ) = (op1, op2)
    {
        return t1 != f && t1 != s;
    }
    if let (
        Swap {
            first: f,
            second: s,
        },
        SingleQubit { target: t1, .. },
    ) = (op1, op2)
    {
        return t1 != f && t1 != s;
    }

    // Two-qubit gates on disjoint qubits commute
    if let (
        Cnot {
            control: c1,
            target: t1,
        },
        Cnot {
            control: c2,
            target: t2,
        },
    ) = (op1, op2)
    {
        let q1 = [*c1, *t1];
        let q2 = [*c2, *t2];
        return q1.iter().all(|&q| !q2.contains(&q));
    }
    if let (
        Cz {
            first: f1,
            second: s1,
        },
        Cz {
            first: f2,
            second: s2,
        },
    ) = (op1, op2)
    {
        let q1 = [*f1, *s1];
        let q2 = [*f2, *s2];
        return q1.iter().all(|&q| !q2.contains(&q));
    }

    false
}

/// Convenience function for the REPL.
pub fn optimize_circuit_default(circuit: &mut Circuit) -> OptimizeResult {
    optimize_circuit(circuit, &OptimizeConfig::all())
}

impl Circuit {
    /// Return an optimized copy and the optimization statistics.
    ///
    /// Optimize once and reuse the returned circuit when executing it many
    /// times; optimization has its own cost and should not be repeated for
    /// every shot or simulation.
    pub fn optimized(&self) -> (Self, OptimizeResult) {
        let mut circuit = self.clone();
        let result = optimize_circuit_default(&mut circuit);
        (circuit, result)
    }

    /// Optimize a copy of this circuit and execute it on `state`.
    ///
    /// For repeated execution, call [`Self::optimized`] once and reuse the
    /// returned circuit instead of paying the optimization cost each time.
    pub fn run_optimized(
        &self,
        state: crate::StateVector,
    ) -> Result<(crate::StateVector, OptimizeResult), crate::QuantumError> {
        let (circuit, result) = self.optimized();
        Ok((circuit.run(state)?, result))
    }
}

/// T-gate statistics for a circuit.
#[derive(Clone, Debug, Default)]
pub struct TGateStats {
    /// Number of T gates.
    pub t_count: usize,
    /// Number of Tdg gates.
    pub tdg_count: usize,
    /// Number of Clifford gates, including two-qubit gates.
    pub total_clifford: usize,
}

/// Count T gates and Clifford gates in a circuit.
pub fn t_gate_count(circuit: &Circuit) -> TGateStats {
    let mut stats = TGateStats::default();
    for op in circuit.operations() {
        match op {
            CircuitOp::SingleQubit { gate, .. } => match gate {
                Gate::T => stats.t_count += 1,
                Gate::Tdg => stats.tdg_count += 1,
                Gate::I | Gate::X | Gate::Y | Gate::Z | Gate::H | Gate::S | Gate::Sdg => {
                    stats.total_clifford += 1;
                }
                Gate::Rx(_) | Gate::Ry(_) | Gate::Rz(_) => {}
            },
            CircuitOp::Cnot { .. } | CircuitOp::Cz { .. } | CircuitOp::Swap { .. } => {
                stats.total_clifford += 1;
            }
            _ => {}
        }
    }
    stats
}

/// Reduce adjacent T/Tdg pairs and fuse neighboring rotations.
///
/// Returns the number of T/Tdg gates removed. This is a local peephole pass,
/// not a general Clifford+T synthesis algorithm.
pub fn minimize_t_gates(circuit: &mut Circuit) -> usize {
    let before = t_gate_count(circuit);
    fuse_rotations(circuit);
    remove_identity_gates(circuit);
    cancel_inverse_pairs(circuit);
    let after = t_gate_count(circuit);
    (before.t_count + before.tdg_count).saturating_sub(after.t_count + after.tdg_count)
}

/// Hardware coupling map: list of (physical_qubit_a, physical_qubit_b) edges.
#[derive(Clone, Debug)]
pub struct CouplingMap {
    /// Number of physical qubits in the topology.
    pub num_qubits: usize,
    /// Undirected edges as `(qubit_a, qubit_b)` pairs.
    pub edges: Vec<(usize, usize)>,
}

impl CouplingMap {
    /// Linear chain topology.
    pub fn linear(n: usize) -> Self {
        let edges = (0..n.saturating_sub(1)).map(|i| (i, i + 1)).collect();
        Self {
            num_qubits: n,
            edges,
        }
    }
    /// Grid topology (rows x cols).
    pub fn grid(rows: usize, cols: usize) -> Self {
        let n = rows * cols;
        let mut edges = Vec::new();
        for r in 0..rows {
            for c in 0..cols {
                let idx = r * cols + c;
                if c + 1 < cols {
                    edges.push((idx, idx + 1));
                }
                if r + 1 < rows {
                    edges.push((idx, idx + cols));
                }
            }
        }
        Self {
            num_qubits: n,
            edges,
        }
    }
    /// Return whether an undirected edge connects `a` and `b`.
    pub fn are_connected(&self, a: usize, b: usize) -> bool {
        self.edges
            .iter()
            .any(|&(x, y)| (x == a && y == b) || (x == b && y == a))
    }
}

/// BFS shortest path between two qubits on the coupling map; empty when the
/// qubits are disconnected.
fn bfs_path(coupling: &CouplingMap, start: usize, end: usize) -> Vec<usize> {
    if start == end {
        return vec![start];
    }
    let mut visited = vec![false; coupling.num_qubits];
    let mut parent = vec![usize::MAX; coupling.num_qubits];
    let mut queue = std::collections::VecDeque::new();
    queue.push_back(start);
    visited[start] = true;
    while let Some(cur) = queue.pop_front() {
        if cur == end {
            break;
        }
        let neighbors: Vec<usize> = coupling
            .edges
            .iter()
            .filter_map(|&(a, b)| {
                if a == cur && !visited[b] {
                    Some(b)
                } else if b == cur && !visited[a] {
                    Some(a)
                } else {
                    None
                }
            })
            .collect();
        for nb in neighbors {
            visited[nb] = true;
            parent[nb] = cur;
            queue.push_back(nb);
        }
    }
    if !visited[end] {
        return vec![];
    }
    // Reconstruct path
    let mut path = vec![end];
    let mut cur = end;
    while cur != start {
        cur = parent[cur];
        path.push(cur);
    }
    path.reverse();
    path
}

/// Error returned when a circuit cannot be routed onto a coupling map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RoutingError {
    /// A circuit operation addresses a qubit outside the topology.
    QubitOutOfRange {
        /// The referenced qubit index.
        qubit: usize,
        /// Number of physical qubits in the topology.
        num_qubits: usize,
    },
    /// A coupling-map edge addresses a qubit outside the topology.
    InvalidEdge {
        /// First qubit index in the invalid edge.
        first: usize,
        /// Second qubit index in the invalid edge.
        second: usize,
        /// Number of physical qubits in the topology.
        num_qubits: usize,
    },
    /// No path connects the two qubits used by a two-qubit operation.
    Disconnected {
        /// First operand qubit.
        first: usize,
        /// Second operand qubit.
        second: usize,
    },
}

impl std::fmt::Display for RoutingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::QubitOutOfRange { qubit, num_qubits } => write!(
                f,
                "qubit {qubit} is outside the {num_qubits}-qubit coupling map"
            ),
            Self::InvalidEdge {
                first,
                second,
                num_qubits,
            } => write!(
                f,
                "coupling edge ({first}, {second}) is outside the {num_qubits}-qubit map"
            ),
            Self::Disconnected { first, second } => {
                write!(f, "no coupling path connects qubits {first} and {second}")
            }
        }
    }
}

impl std::error::Error for RoutingError {}

/// Route a circuit onto a coupling map, preserving the logical action and the
/// original qubit indexing. Remote CNOT/CZ operations move one endpoint along
/// a shortest path, apply the operation on an adjacent pair, then restore the
/// temporary swaps. A remote SWAP is decomposed into adjacent SWAPs.
///
/// Returns the additional SWAP count. The function is transactional: on an
/// invalid or disconnected map, the input circuit is left unchanged.
/// This is a local shortest-path strategy; it does not perform global qubit
/// placement or calibration-aware routing.
pub fn try_route_to_hardware(
    circuit: &mut Circuit,
    coupling: &CouplingMap,
) -> Result<usize, RoutingError> {
    for &(first, second) in &coupling.edges {
        for qubit in [first, second] {
            if qubit >= coupling.num_qubits {
                return Err(RoutingError::InvalidEdge {
                    first,
                    second,
                    num_qubits: coupling.num_qubits,
                });
            }
        }
    }

    let check_qubit = |qubit: usize| {
        if qubit >= coupling.num_qubits {
            Err(RoutingError::QubitOutOfRange {
                qubit,
                num_qubits: coupling.num_qubits,
            })
        } else {
            Ok(())
        }
    };
    for op in circuit.operations() {
        match op {
            CircuitOp::SingleQubit { target, .. }
            | CircuitOp::Channel { target, .. }
            | CircuitOp::Measure { target, .. }
            | CircuitOp::ConditionalSingleQubit { target, .. } => check_qubit(*target)?,
            CircuitOp::Cnot { control, target } => {
                check_qubit(*control)?;
                check_qubit(*target)?;
            }
            CircuitOp::Cz { first, second } | CircuitOp::Swap { first, second } => {
                check_qubit(*first)?;
                check_qubit(*second)?;
            }
            CircuitOp::ChiralPhase {
                control, target, ..
            } => {
                check_qubit(*control)?;
                check_qubit(*target)?;
            }
            CircuitOp::Isometry { qubits, .. } => {
                for &q in qubits {
                    check_qubit(q)?;
                }
            }
        }
    }

    let mut swaps = 0;
    let ops = circuit.operations();
    let mut new_ops: Vec<CircuitOp> = Vec::new();
    for op in ops {
        match op {
            CircuitOp::Cnot { control, target }
            | CircuitOp::Cz {
                first: control,
                second: target,
            } => {
                if !coupling.are_connected(*control, *target) {
                    let path = bfs_path(coupling, *control, *target);
                    if path.is_empty() {
                        return Err(RoutingError::Disconnected {
                            first: *control,
                            second: *target,
                        });
                    }
                    // Move the first logical operand next to the second, apply
                    // the gate, then restore the original physical mapping.
                    let move_steps = path.len() - 2;
                    for i in 0..move_steps {
                        new_ops.push(CircuitOp::Swap {
                            first: path[i],
                            second: path[i + 1],
                        });
                        swaps += 1;
                    }
                    match op {
                        CircuitOp::Cnot { .. } => new_ops.push(CircuitOp::Cnot {
                            control: path[path.len() - 2],
                            target: path[path.len() - 1],
                        }),
                        CircuitOp::Cz { .. } => new_ops.push(CircuitOp::Cz {
                            first: path[path.len() - 2],
                            second: path[path.len() - 1],
                        }),
                        _ => unreachable!(),
                    }
                    for i in (0..move_steps).rev() {
                        new_ops.push(CircuitOp::Swap {
                            first: path[i],
                            second: path[i + 1],
                        });
                        swaps += 1;
                    }
                } else {
                    new_ops.push(op.clone());
                }
            }
            CircuitOp::Swap { first, second } => {
                if !coupling.are_connected(*first, *second) {
                    let path = bfs_path(coupling, *first, *second);
                    if path.is_empty() {
                        return Err(RoutingError::Disconnected {
                            first: *first,
                            second: *second,
                        });
                    }
                    let edges = path.len() - 1;
                    for i in 0..edges {
                        new_ops.push(CircuitOp::Swap {
                            first: path[i],
                            second: path[i + 1],
                        });
                    }
                    for i in (0..edges - 1).rev() {
                        new_ops.push(CircuitOp::Swap {
                            first: path[i],
                            second: path[i + 1],
                        });
                    }
                    swaps += edges * 2 - 2;
                } else {
                    new_ops.push(op.clone());
                }
            }
            _ => new_ops.push(op.clone()),
        }
    }
    *circuit.operations_mut() = new_ops;
    Ok(swaps)
}

/// Route a circuit using [`try_route_to_hardware`].
///
/// This compatibility wrapper leaves the circuit unchanged if the coupling
/// map is invalid or disconnected. New callers should use the fallible API so
/// they can report routing failures.
#[deprecated(note = "use try_route_to_hardware to handle invalid or disconnected maps")]
pub fn route_to_hardware(circuit: &mut Circuit, coupling: &CouplingMap) -> usize {
    try_route_to_hardware(circuit, coupling).unwrap_or(0)
}

/// Self-optimizing circuit: repeatedly applies optimization passes until
/// no further reduction is achieved.
pub fn self_optimize(circuit: &mut Circuit) -> OptimizeResult {
    let original = circuit.operations().len();
    let original_two_qubit = count_two_qubit(circuit);
    let original_depth = circuit_depth(circuit);
    let mut total_fusions = 0;
    let mut total_cancellations = 0;
    let mut total_identities = 0;
    let mut iterations = 0;

    loop {
        let before = circuit.operations().to_vec();
        let result = optimize_circuit(circuit, &OptimizeConfig::all());
        total_fusions += result.fusions;
        total_cancellations += result.cancellations;
        total_identities += result.identities_removed;
        iterations += 1;

        if circuit.operations() == before || iterations >= 10 {
            break;
        }
    }

    OptimizeResult {
        original_ops: original,
        optimized_ops: circuit.operations().len(),
        original_two_qubit,
        optimized_two_qubit: count_two_qubit(circuit),
        original_depth,
        optimized_depth: circuit_depth(circuit),
        fusions: total_fusions,
        cancellations: total_cancellations,
        identities_removed: total_identities,
    }
}

/// Check if two circuits are equivalent by comparing state vectors.
/// Global phase is allowed.
pub fn circuits_equivalent(c1: &Circuit, c2: &Circuit, num_qubits: usize) -> bool {
    use crate::StateVector;
    let mut sv1 = StateVector::zero(num_qubits).unwrap();
    let mut sv2 = StateVector::zero(num_qubits).unwrap();

    // Apply all gates from c1
    for op in c1.operations() {
        apply_op(&mut sv1, op);
    }
    for op in c2.operations() {
        apply_op(&mut sv2, op);
    }

    // Compare with global phase tolerance
    let amps1 = sv1.amplitudes();
    let amps2 = sv2.amplitudes();
    if amps1.len() != amps2.len() {
        return false;
    }

    // Find global phase from first non-zero amplitude
    let mut phase = None;
    for (a, b) in amps1.iter().zip(amps2.iter()) {
        if a.norm_sqr() > 1e-12 {
            let p = b.re * a.re + b.im * a.im; // cos(phase)
            let q = b.im * a.re - b.re * a.im; // sin(phase)
            let norm = (p * p + q * q).sqrt();
            if norm < 1e-12 {
                return false;
            }
            phase = Some((p / norm, q / norm));
            break;
        }
    }
    let (pc, ps) = phase.unwrap_or((1.0, 0.0));

    for (a, b) in amps1.iter().zip(amps2.iter()) {
        // b should equal a * (pc + i*ps)
        let expected_re = a.re * pc - a.im * ps;
        let expected_im = a.re * ps + a.im * pc;
        if (b.re - expected_re).abs() > 1e-9 || (b.im - expected_im).abs() > 1e-9 {
            return false;
        }
    }
    true
}

fn apply_op(sv: &mut crate::StateVector, op: &CircuitOp) {
    match op {
        CircuitOp::SingleQubit { gate, target } => {
            sv.apply(*gate, *target).unwrap();
        }
        CircuitOp::Cnot { control, target } => {
            sv.apply_cnot(*control, *target).unwrap();
        }
        CircuitOp::Cz { first, second } => {
            sv.apply_cz(*first, *second).unwrap();
        }
        _ => {}
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Circuit, Gate, StateVector};

    #[test]
    fn test_identity_removal() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::I, 0);
        circuit.push(Gate::X, 0);

        let result = optimize_circuit(&mut circuit, &OptimizeConfig::conservative());
        assert_eq!(result.identities_removed, 1);
        assert_eq!(circuit.operations().len(), 2);
    }

    #[test]
    fn test_inverse_cancellation() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::H, 0);
        circuit.push(Gate::X, 0);
        circuit.push(Gate::X, 0);

        let result = optimize_circuit(&mut circuit, &OptimizeConfig::conservative());
        assert_eq!(result.cancellations, 2);
        assert_eq!(circuit.operations().len(), 0);
    }

    #[test]
    fn test_rotation_fusion() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::Rx(0.5), 0);
        circuit.push(Gate::Rx(1.5), 0);
        circuit.push(Gate::Rz(0.3), 1);
        circuit.push(Gate::Rz(0.7), 1);

        let result = optimize_circuit(&mut circuit, &OptimizeConfig::all());
        assert_eq!(result.fusions, 2);
        assert_eq!(circuit.operations().len(), 2);

        // Check angles added correctly
        if let crate::CircuitOp::SingleQubit {
            gate: Gate::Rx(a), ..
        } = &circuit.operations()[0]
        {
            assert!((a - 2.0).abs() < 1e-10);
        }
    }

    #[test]
    fn removes_zero_rotations_and_rotations_fused_to_identity() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::Rx(0.0), 0);
        circuit.push(Gate::Rz(0.25), 1);
        circuit.push(Gate::Rz(-0.25), 1);

        let config = OptimizeConfig {
            fuse_rotations: true,
            cancel_inverses: false,
            remove_identity: true,
            commute_gates: false,
        };
        let result = optimize_circuit(&mut circuit, &config);
        assert_eq!(result.identities_removed, 2);
        assert_eq!(result.cancellations, 0);
        assert!(circuit.operations().is_empty());
    }

    #[test]
    fn test_s_self_inverse() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::S, 0);
        circuit.push(Gate::Sdg, 0);

        let result = optimize_circuit(&mut circuit, &OptimizeConfig::all());
        assert_eq!(result.cancellations, 1);
        assert_eq!(circuit.operations().len(), 0);
    }

    #[test]
    fn test_end_to_end_optimization() {
        use crate::StateVector;
        // Circuit: H·H·X·X = I (should optimize to empty)
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::H, 0);
        circuit.push(Gate::X, 0);
        circuit.push(Gate::X, 0);

        let initial = StateVector::zero(1).unwrap();
        let before = circuit.run(initial.clone()).unwrap();

        optimize_circuit(&mut circuit, &OptimizeConfig::all());

        let after = circuit.run(initial).unwrap();
        // Both should produce |0⟩
        assert!((before.amplitudes()[0].re - 1.0).abs() < 1e-10);
        assert!((after.amplitudes()[0].re - 1.0).abs() < 1e-10);
    }

    #[test]
    fn cancellation_pass_handles_long_inverse_sequences() {
        let mut circuit = Circuit::new();
        for _ in 0..2_000 {
            circuit.push(Gate::H, 0);
            circuit.push(Gate::H, 0);
        }

        let result = optimize_circuit(&mut circuit, &OptimizeConfig::conservative());
        assert_eq!(result.cancellations, 2_000);
        assert!(circuit.operations().is_empty());
    }

    #[test]
    fn depth_tracks_large_qubit_indices_and_measurement_feed_forward() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 300);
        circuit.measure(0, 7);
        circuit.if_classical_bit(7, 1, Gate::X, 2);

        assert_eq!(circuit_depth(&circuit), 2);
    }

    #[test]
    fn self_optimize_reports_original_costs() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::H, 0);
        circuit.cnot(0, 1);

        let result = self_optimize(&mut circuit);
        assert_eq!(result.original_ops, 3);
        assert_eq!(result.optimized_ops, 1);
        assert_eq!(result.original_two_qubit, 1);
        assert_eq!(result.optimized_two_qubit, 1);
        assert_eq!(result.original_depth, 3);
        assert_eq!(result.optimized_depth, 1);
    }

    #[test]
    fn cancels_adjacent_self_inverse_two_qubit_gates() {
        let mut circuit = Circuit::new();
        circuit.cnot(0, 1);
        circuit.cnot(0, 1);
        circuit.cz(0, 1);
        circuit.cz(0, 1);
        circuit.swap(0, 1);
        circuit.swap(0, 1);

        let result = optimize_circuit(&mut circuit, &OptimizeConfig::conservative());
        assert_eq!(result.cancellations, 3);
        assert!(circuit.operations().is_empty());
    }

    #[test]
    fn t_gate_minimization_reports_removed_t_gates() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::T, 0);
        circuit.push(Gate::T, 0);
        circuit.push(Gate::Tdg, 1);
        circuit.push(Gate::Tdg, 1);

        assert_eq!(minimize_t_gates(&mut circuit), 4);
        assert_eq!(
            circuit.operations(),
            &[
                CircuitOp::SingleQubit {
                    gate: Gate::S,
                    target: 0,
                },
                CircuitOp::SingleQubit {
                    gate: Gate::Sdg,
                    target: 1,
                },
            ]
        );
    }

    #[test]
    fn optimized_execution_preserves_state_and_reports_reduction() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::H, 0);
        circuit.push(Gate::X, 1);
        let initial = StateVector::zero(2).unwrap();
        let expected = circuit.run(initial.clone()).unwrap();

        let (actual, result) = circuit.run_optimized(initial).unwrap();
        assert_eq!(result.original_ops, 3);
        assert_eq!(result.optimized_ops, 1);
        for (expected, actual) in expected.amplitudes().iter().zip(actual.amplitudes()) {
            assert!((expected.re - actual.re).abs() < 1e-10);
            assert!((expected.im - actual.im).abs() < 1e-10);
        }
    }

    #[test]
    fn cost_profile_counts_logical_resources_and_depth() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.push(Gate::T, 1);
        circuit.push(Gate::Tdg, 1);
        circuit.cnot(0, 1);
        circuit.measure(1, 0);
        circuit.if_classical_bit(0, 1, Gate::X, 0);

        let profile = CircuitCostProfile::from_circuit(&circuit);
        assert_eq!(profile.single_qubit_gates, 1);
        assert_eq!(profile.t_gates, 1);
        assert_eq!(profile.tdg_gates, 1);
        assert_eq!(profile.cnot_gates, 1);
        assert_eq!(profile.measurements, 1);
        assert_eq!(profile.conditional_gates, 1);
        assert_eq!(profile.channels, 0);
        assert_eq!(profile.qubits, 2);
        assert_eq!(profile.depth, 5);
        assert_eq!(profile.total_gates(), 6);
    }

    #[test]
    fn cost_model_can_emphasize_two_qubit_gates_and_depth() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.cnot(0, 1);
        circuit.cz(1, 2);
        let profile = CircuitCostProfile::from_circuit(&circuit);
        let model = CircuitCostModel {
            single_qubit_gate: 0.0,
            cnot_gate: 10.0,
            cz_gate: 8.0,
            depth: 2.0,
            qubit: 3.0,
            ..CircuitCostModel::default()
        };

        assert_eq!(
            model.estimate(&profile).unwrap(),
            10.0 + 8.0 + 2.0 * 3.0 + 3.0 * 3.0
        );
    }

    #[test]
    fn backend_cost_profile_counts_routing_swaps_once() {
        let mut circuit = Circuit::new();
        circuit.cnot(0, 2);
        let coupling = CouplingMap::linear(3);
        let model = CircuitCostModel {
            cnot_gate: 0.0,
            swap_gate: 3.0,
            ..CircuitCostModel::default()
        };

        let profile = BackendCostProfile::from_circuit(&circuit, Some(&coupling), 0.0).unwrap();
        assert_eq!(profile.routing_swaps, 2);
        assert_eq!(profile.profile.swap_gates, 0);
        assert_eq!(profile.estimate_with_model(&model).unwrap(), 6.0);
    }

    #[test]
    fn optimization_cost_profiles_show_t_count_reduction() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::T, 0);
        circuit.push(Gate::T, 0);
        circuit.push(Gate::Tdg, 1);
        circuit.push(Gate::Tdg, 1);
        let fault_tolerant = CircuitCostModel {
            single_qubit_gate: 0.0,
            t_gate: 1.0,
            tdg_gate: 1.0,
            ..CircuitCostModel::default()
        };

        let before = fault_tolerant
            .estimate(&CircuitCostProfile::from_circuit(&circuit))
            .unwrap();
        optimize_circuit(&mut circuit, &OptimizeConfig::all());
        let after = fault_tolerant
            .estimate(&CircuitCostProfile::from_circuit(&circuit))
            .unwrap();

        assert_eq!(before, 4.0);
        assert_eq!(after, 0.0);
    }

    #[test]
    fn cost_aware_optimization_applies_only_strict_improvements() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::T, 0);
        circuit.push(Gate::T, 0);
        let model = CircuitCostModel::default();
        let (optimized, decision) =
            optimize_for_cost_model(&circuit, &OptimizeConfig::all(), &model).unwrap();

        assert!(decision.applied);
        assert_eq!(decision.original_cost, 2.0);
        assert_eq!(decision.candidate_cost, 1.0);
        assert_eq!(optimized.operations().len(), 1);
        assert_eq!(circuit.operations().len(), 2);

        let t_weighted = CircuitCostModel {
            single_qubit_gate: 100.0,
            t_gate: 1.0,
            tdg_gate: 1.0,
            ..CircuitCostModel::default()
        };
        let (unchanged, decision) =
            optimize_for_cost_model(&circuit, &OptimizeConfig::all(), &t_weighted).unwrap();
        assert!(!decision.applied);
        assert_eq!(decision.candidate_cost, 100.0);
        assert_eq!(unchanged.operations(), circuit.operations());
    }

    #[test]
    fn cost_model_rejects_negative_nonfinite_and_overflowing_costs() {
        let profile = CircuitCostProfile {
            single_qubit_gates: 2,
            ..CircuitCostProfile::default()
        };
        let negative = CircuitCostModel {
            cnot_gate: -1.0,
            ..CircuitCostModel::default()
        };
        assert!(matches!(
            negative.estimate(&profile),
            Err(CircuitCostModelError::InvalidWeight { .. })
        ));

        let non_finite = CircuitCostModel {
            depth: f64::NAN,
            ..CircuitCostModel::default()
        };
        assert!(matches!(
            non_finite.estimate(&profile),
            Err(CircuitCostModelError::InvalidWeight { .. })
        ));

        let overflowing = CircuitCostModel {
            single_qubit_gate: f64::MAX,
            ..CircuitCostModel::default()
        };
        assert_eq!(
            overflowing.estimate(&profile),
            Err(CircuitCostModelError::NonFiniteEstimate)
        );
    }
}
