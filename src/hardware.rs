//! Hardware backend abstractions and a local simulator.
//! Hardware backend interfaces for quantum cloud providers.
//!
//! IBM Quantum, IonQ, and Rigetti modules currently define API scaffolds; their
//! provider operations return `UnsupportedOperation` until implemented.

use crate::{Circuit, CircuitOp, Gate, QuantumError};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::result::Result as StdResult;
use std::time::Duration;

type Result<T> = StdResult<T, QuantumError>;

/// Trait for quantum hardware backends.
pub trait HardwareBackend: Send + Sync {
    /// Provider name (e.g., "ibm", "ionq", "rigetti").
    fn name(&self) -> &str;

    /// List available devices/backends.
    fn list_devices(&self) -> Result<Vec<DeviceInfo>>;

    /// Get device properties (qubit count, topology, error rates, etc.).
    fn get_device(&self, device_id: &str) -> Result<DeviceInfo>;

    /// Submit a circuit for execution.
    fn submit_job(&self, job: &JobRequest) -> Result<JobHandle>;

    /// Check job status.
    fn job_status(&self, handle: &JobHandle) -> Result<JobStatus>;

    /// Get job results when complete.
    fn job_results(&self, handle: &JobHandle) -> Result<JobResults>;

    /// Cancel a running job.
    fn cancel_job(&self, handle: &JobHandle) -> Result<()>;

    /// Wait for job completion with timeout.
    fn wait_for_job(&self, handle: &JobHandle, timeout: Duration) -> Result<JobResults> {
        let start = std::time::Instant::now();
        loop {
            let status = self.job_status(handle)?;
            if matches!(
                status,
                JobStatus::Completed | JobStatus::Failed | JobStatus::Cancelled
            ) {
                return self.job_results(handle);
            }
            if start.elapsed() > timeout {
                return Err(QuantumError::Timeout);
            }
            std::thread::sleep(Duration::from_secs(2));
        }
    }
}

/// Device information.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DeviceInfo {
    /// Device identifier used when submitting jobs.
    pub id: String,
    /// Human-readable device name.
    pub name: String,
    /// Provider that owns the device.
    pub provider: String,
    /// Number of qubits the device provides.
    pub num_qubits: usize,
    /// Coupling-map edges as qubit-index pairs.
    pub topology: Vec<(usize, usize)>, // Coupling map edges
    /// Gate set supported natively by the device.
    pub basis_gates: Vec<String>,
    /// Maximum number of shots accepted per job.
    pub max_shots: usize,
    /// Maximum number of experiments accepted per job.
    pub max_experiments: usize,
    /// Whether the device is a simulator rather than real hardware.
    pub simulator: bool,
    /// Whether the device is currently operational.
    pub operational: bool,
    /// Average readout error rate, when the provider reports one.
    pub avg_readout_error: Option<f64>,
    /// Average CNOT error rate, when the provider reports one.
    pub avg_cnot_error: Option<f64>,
    /// Average single-qubit error rate, when the provider reports one.
    pub avg_single_qubit_error: Option<f64>,
}

/// Job submission request.
#[derive(Debug, Clone, Serialize)]
pub struct JobRequest {
    /// Identifier of the device the circuit should run on.
    pub device_id: String,
    /// Circuit serialized as OpenQASM 2.0
    pub circuit_qasm: String,
    /// Number of measurement shots to run.
    pub shots: usize,
    /// Optional RNG seed for reproducible sampling.
    pub seed: Option<u64>,
    /// Arbitrary metadata to associate with the job.
    pub metadata: HashMap<String, serde_json::Value>,
}

/// Opaque job handle.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq, Hash)]
pub struct JobHandle {
    /// Provider-assigned job identifier.
    pub id: String,
    /// Provider that owns the job.
    pub provider: String,
}

/// Job execution status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum JobStatus {
    /// The job is waiting in the provider queue.
    Queued,
    /// The job is currently executing.
    Running,
    /// The job finished successfully.
    Completed,
    /// The job terminated with an error.
    Failed,
    /// The job was cancelled before completion.
    Cancelled,
}

/// Job results.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct JobResults {
    /// Handle of the job that produced these results.
    pub handle: JobHandle,
    /// Final status of the job.
    pub status: JobStatus,
    /// Measured bitstrings mapped to their occurrence counts.
    pub counts: HashMap<Vec<u8>, usize>, // bitstring -> count
    /// Number of shots that were requested for the job.
    pub shots: usize,
    /// Wall-clock time spent executing the job.
    pub execution_time: Duration,
    /// Metadata echoed from the job request.
    pub metadata: HashMap<String, serde_json::Value>,
}

/// IBM Quantum backend (requires Qiskit Runtime service).
#[cfg(feature = "ibm")]
pub mod ibm {
    use super::{
        DeviceInfo, HardwareBackend, JobHandle, JobRequest, JobResults, JobStatus, QuantumError,
        Result,
    };
    use reqwest::Client;

    /// IBM Quantum backend using Qiskit Runtime REST API.
    ///
    /// Scaffold: all trait methods currently return `UnsupportedOperation`.
    #[allow(dead_code)]
    pub struct IbmBackend {
        client: Client,
        api_token: String,
        instance: String, // hub/group/project
        base_url: String,
    }

    impl IbmBackend {
        /// Create a new IBM Quantum backend.
        /// `api_token` from IBM Quantum Platform.
        /// `instance` format: "hub/group/project" (e.g., "ibm-q/open/main").
        pub fn new(api_token: String, instance: String) -> Self {
            Self {
                client: Client::new(),
                api_token,
                instance,
                base_url: "https://api.quantum-computing.ibm.com".to_string(),
            }
        }

        #[allow(dead_code)]
        fn auth_header(&self) -> String {
            format!("Bearer {}", self.api_token)
        }
    }

    impl HardwareBackend for IbmBackend {
        fn name(&self) -> &str {
            "ibm"
        }

        fn list_devices(&self) -> Result<Vec<DeviceInfo>> {
            // TODO: Implement REST API call to /v1/devices
            Err(QuantumError::UnsupportedOperation(
                "IBM backend not fully implemented".into(),
            ))
        }

        fn get_device(&self, _device_id: &str) -> Result<DeviceInfo> {
            Err(QuantumError::UnsupportedOperation(
                "IBM backend not fully implemented".into(),
            ))
        }

        fn submit_job(&self, _job: &JobRequest) -> Result<JobHandle> {
            Err(QuantumError::UnsupportedOperation(
                "IBM backend not fully implemented".into(),
            ))
        }

        fn job_status(&self, _handle: &JobHandle) -> Result<JobStatus> {
            Err(QuantumError::UnsupportedOperation(
                "IBM backend not fully implemented".into(),
            ))
        }

        fn job_results(&self, _handle: &JobHandle) -> Result<JobResults> {
            Err(QuantumError::UnsupportedOperation(
                "IBM backend not fully implemented".into(),
            ))
        }

        fn cancel_job(&self, _handle: &JobHandle) -> Result<()> {
            Err(QuantumError::UnsupportedOperation(
                "IBM backend not fully implemented".into(),
            ))
        }
    }
}

/// IonQ backend (requires IonQ API access).
#[cfg(feature = "ionq")]
pub mod ionq {
    use super::{
        DeviceInfo, HardwareBackend, JobHandle, JobRequest, JobResults, JobStatus, QuantumError,
        Result,
    };
    use reqwest::Client;

    /// IonQ backend using IonQ REST API.
    ///
    /// Scaffold: all trait methods currently return `UnsupportedOperation`.
    #[allow(dead_code)]
    pub struct IonqBackend {
        client: Client,
        api_key: String,
        base_url: String,
    }

    impl IonqBackend {
        /// Create a new IonQ backend.
        /// `api_key` from IonQ Cloud Console.
        pub fn new(api_key: String) -> Self {
            Self {
                client: Client::new(),
                api_key,
                base_url: "https://api.ionq.co/v0.3".to_string(),
            }
        }
    }

    impl HardwareBackend for IonqBackend {
        fn name(&self) -> &str {
            "ionq"
        }

        fn list_devices(&self) -> Result<Vec<DeviceInfo>> {
            Err(QuantumError::UnsupportedOperation(
                "IonQ backend not fully implemented".into(),
            ))
        }

        fn get_device(&self, _device_id: &str) -> Result<DeviceInfo> {
            Err(QuantumError::UnsupportedOperation(
                "IonQ backend not fully implemented".into(),
            ))
        }

        fn submit_job(&self, _job: &JobRequest) -> Result<JobHandle> {
            Err(QuantumError::UnsupportedOperation(
                "IonQ backend not fully implemented".into(),
            ))
        }

        fn job_status(&self, _handle: &JobHandle) -> Result<JobStatus> {
            Err(QuantumError::UnsupportedOperation(
                "IonQ backend not fully implemented".into(),
            ))
        }

        fn job_results(&self, _handle: &JobHandle) -> Result<JobResults> {
            Err(QuantumError::UnsupportedOperation(
                "IonQ backend not fully implemented".into(),
            ))
        }

        fn cancel_job(&self, _handle: &JobHandle) -> Result<()> {
            Err(QuantumError::UnsupportedOperation(
                "IonQ backend not fully implemented".into(),
            ))
        }
    }
}

/// Rigetti QCS backend (requires QCS credentials).
#[cfg(feature = "rigetti")]
pub mod rigetti {
    use super::{
        DeviceInfo, HardwareBackend, JobHandle, JobRequest, JobResults, JobStatus, QuantumError,
        Result,
    };
    use reqwest::Client;

    /// Rigetti QCS backend.
    ///
    /// Scaffold: all trait methods currently return `UnsupportedOperation`.
    #[allow(dead_code)]
    pub struct RigettiBackend {
        client: Client,
        api_key: String,
        base_url: String,
    }

    impl RigettiBackend {
        /// Create a new Rigetti QCS backend.
        /// `api_key` from Rigetti QCS.
        pub fn new(api_key: String) -> Self {
            Self {
                client: Client::new(),
                api_key,
                base_url: "https://qcs.rigetti.com".to_string(),
            }
        }
    }

    impl HardwareBackend for RigettiBackend {
        fn name(&self) -> &str {
            "rigetti"
        }

        fn list_devices(&self) -> Result<Vec<DeviceInfo>> {
            Err(QuantumError::UnsupportedOperation(
                "Rigetti backend not fully implemented".into(),
            ))
        }

        fn get_device(&self, _device_id: &str) -> Result<DeviceInfo> {
            Err(QuantumError::UnsupportedOperation(
                "Rigetti backend not fully implemented".into(),
            ))
        }

        fn submit_job(&self, _job: &JobRequest) -> Result<JobHandle> {
            Err(QuantumError::UnsupportedOperation(
                "Rigetti backend not fully implemented".into(),
            ))
        }

        fn job_status(&self, _handle: &JobHandle) -> Result<JobStatus> {
            Err(QuantumError::UnsupportedOperation(
                "Rigetti backend not fully implemented".into(),
            ))
        }

        fn job_results(&self, _handle: &JobHandle) -> Result<JobResults> {
            Err(QuantumError::UnsupportedOperation(
                "Rigetti backend not fully implemented".into(),
            ))
        }

        fn cancel_job(&self, _handle: &JobHandle) -> Result<()> {
            Err(QuantumError::UnsupportedOperation(
                "Rigetti backend not fully implemented".into(),
            ))
        }
    }
}

/// Local simulator backend (always available, no credentials needed).
pub mod local {
    use super::{
        CircuitOp, DeviceInfo, HardwareBackend, JobHandle, JobRequest, JobResults, JobStatus,
        QuantumError, Result,
    };
    #[cfg(feature = "cuda")]
    use crate::cuda::CudaBackend;
    use crate::{Circuit, StateVector};
    use std::collections::HashMap;

    /// Local CPU/GPU simulator backend.
    #[cfg(feature = "cuda")]
    pub struct LocalBackend {
        cuda_backend: Option<CudaBackend>,
    }

    /// Local CPU simulator backend, used when the `cuda` feature is disabled.
    #[cfg(not(feature = "cuda"))]
    pub struct LocalBackend;

    impl LocalBackend {
        /// Create a local backend, attaching CUDA device 0 when the `cuda`
        /// feature is enabled.
        pub fn new() -> Self {
            #[cfg(feature = "cuda")]
            let cuda_backend = CudaBackend::new(0).ok();
            #[cfg(feature = "cuda")]
            return Self { cuda_backend };
            #[cfg(not(feature = "cuda"))]
            return Self;
        }

        /// Execute and measure every qubit with the default reproducible seed (42).
        /// Use [`Self::run_circuit_with_seed`] to choose a seed.
        pub fn run_circuit(&self, circuit: &Circuit, shots: usize) -> Result<Vec<u64>> {
            self.run_circuit_with_seed(circuit, shots, 42)
        }

        /// Execute the circuit and sample all qubits using a reproducible seed.
        ///
        /// The returned bitstrings are encoded little-endian in `u64` values.
        /// At most 64 qubits can be represented by this return type.
        pub fn run_circuit_with_seed(
            &self,
            circuit: &Circuit,
            shots: usize,
            seed: u64,
        ) -> Result<Vec<u64>> {
            let n = circuit.num_qubits();
            if n > u64::BITS as usize {
                return Err(QuantumError::UnsupportedOperation(
                    "local backend results support at most 64 qubits".into(),
                ));
            }

            let mut classical_offset = 0;
            for operation in circuit.operations() {
                let bit = match operation {
                    CircuitOp::Measure { classical_bit, .. }
                    | CircuitOp::ConditionalSingleQubit { classical_bit, .. } => {
                        Some(*classical_bit)
                    }
                    _ => None,
                };
                if let Some(bit) = bit {
                    if bit >= 4096 {
                        return Err(QuantumError::ClassicalBitOutOfRange(bit));
                    }
                    classical_offset = classical_offset.max(bit + 1);
                }
            }
            if n > 4096 - classical_offset {
                return Err(QuantumError::ClassicalBitOutOfRange(4096));
            }
            let mut measured_circuit = circuit.clone();
            for qubit in 0..n {
                measured_circuit.operations_mut().push(CircuitOp::Measure {
                    target: qubit,
                    classical_bit: classical_offset + qubit,
                });
            }

            let initial_state = StateVector::zero(n)?;
            #[cfg(feature = "cuda")]
            let sample = if let Some(cuda_backend) = &self.cuda_backend {
                cuda_backend
                    .run_circuit_shots(&initial_state, &measured_circuit, shots, seed)
                    .map_err(|error| QuantumError::UnsupportedOperation(error.to_string()))?
            } else {
                measured_circuit.run_shots(&initial_state, shots, seed)?
            };
            #[cfg(not(feature = "cuda"))]
            let sample = measured_circuit.run_shots(&initial_state, shots, seed)?;
            let mut results = Vec::with_capacity(shots);
            for (bits, count) in sample.counts {
                let outcome = (0..n).fold(0u64, |value, qubit| {
                    value | (u64::from(bits[classical_offset + qubit]) << qubit)
                });
                results.extend(std::iter::repeat_n(outcome, count));
            }
            let mut rng = crate::SmallRng::seeded(seed ^ 0x5341_4d50_4c45);
            for index in (1..results.len()).rev() {
                let other = ((u128::from(rng.next_u64()) * (index as u128 + 1)) >> 64) as usize;
                results.swap(index, other);
            }
            Ok(results)
        }

        /// Create a local backend bound to the given CUDA device.
        ///
        /// Returns [`QuantumError::UnsupportedOperation`] when the `cuda`
        /// feature is disabled.
        pub fn with_cuda(device: i32) -> Result<Self> {
            #[cfg(feature = "cuda")]
            {
                let _ = device; // suppress unused warning when feature is disabled
                Ok(Self {
                    cuda_backend: Some(
                        CudaBackend::new(device)
                            .map_err(|e| QuantumError::UnsupportedOperation(e.to_string()))?,
                    ),
                })
            }
            #[cfg(not(feature = "cuda"))]
            {
                let _ = device;
                Err(QuantumError::UnsupportedOperation(
                    "CUDA feature not enabled".into(),
                ))
            }
        }
    }

    impl Default for LocalBackend {
        fn default() -> Self {
            Self::new()
        }
    }

    impl HardwareBackend for LocalBackend {
        fn name(&self) -> &str {
            "local"
        }

        fn list_devices(&self) -> Result<Vec<DeviceInfo>> {
            let mut devices = vec![DeviceInfo {
                id: "cpu".to_string(),
                name: "Local CPU Simulator".to_string(),
                provider: "local".to_string(),
                num_qubits: 30,
                topology: vec![],
                basis_gates: vec![
                    "H".into(),
                    "X".into(),
                    "Y".into(),
                    "Z".into(),
                    "RX".into(),
                    "RY".into(),
                    "RZ".into(),
                    "CNOT".into(),
                    "CZ".into(),
                    "SWAP".into(),
                ],
                max_shots: 1_000_000,
                max_experiments: 1,
                simulator: true,
                operational: true,
                avg_readout_error: None,
                avg_cnot_error: None,
                avg_single_qubit_error: None,
            }];

            #[cfg(feature = "cuda")]
            if let Some(cuda_backend) = &self.cuda_backend {
                let _ = cuda_backend;
                devices.push(DeviceInfo {
                    id: "cuda:0".to_string(),
                    name: "Local GPU Simulator (CUDA)".to_string(),
                    provider: "local".to_string(),
                    num_qubits: 28,
                    topology: vec![],
                    basis_gates: vec![
                        "H".into(),
                        "X".into(),
                        "Y".into(),
                        "Z".into(),
                        "RX".into(),
                        "RY".into(),
                        "RZ".into(),
                        "CNOT".into(),
                        "CZ".into(),
                        "SWAP".into(),
                    ],
                    max_shots: 100_000,
                    max_experiments: 10_000,
                    simulator: true,
                    operational: true,
                    avg_readout_error: None,
                    avg_cnot_error: None,
                    avg_single_qubit_error: None,
                });
            }

            #[cfg(not(feature = "cuda"))]
            let _ = &mut devices; // suppress unused_mut without cuda

            Ok(devices)
        }

        fn get_device(&self, device_id: &str) -> Result<DeviceInfo> {
            self.list_devices()?
                .into_iter()
                .find(|d| d.id == device_id)
                .ok_or(QuantumError::QubitOutOfRange {
                    qubit: 0,
                    qubits: 0,
                })
        }

        fn submit_job(&self, job: &JobRequest) -> Result<JobHandle> {
            use std::time::Instant;

            // Parse the QASM circuit
            let circuit = crate::qasm::parse_qasm(&job.circuit_qasm)
                .map_err(|e| QuantumError::UnsupportedOperation(e.to_string()))?;

            // Execute locally
            let seed = job.seed.unwrap_or(42);
            let shots = job.shots;
            let start = Instant::now();
            let raw = self
                .run_circuit_with_seed(&circuit, shots, seed)
                .map_err(|e| QuantumError::UnsupportedOperation(e.to_string()))?;
            let elapsed = start.elapsed();

            // Build counts
            let mut counts: HashMap<Vec<u8>, usize> = HashMap::new();
            for &bits in &raw {
                let n = circuit.num_qubits();
                let mut bytes = vec![0u8; n];
                for (i, b) in bytes.iter_mut().enumerate().take(n) {
                    *b = ((bits >> i) & 1) as u8;
                }
                *counts.entry(bytes).or_insert(0) += 1;
            }

            let handle = JobHandle {
                id: format!("local-{}", super::uuid_simple()),
                provider: "local".to_string(),
            };

            let results = JobResults {
                handle: handle.clone(),
                status: JobStatus::Completed,
                counts,
                shots,
                execution_time: elapsed,
                metadata: job.metadata.clone(),
            };

            // Store in global map
            super::LOCAL_JOB_STORE
                .lock()
                .unwrap()
                .insert(handle.id.clone(), results);

            Ok(handle)
        }

        fn job_status(&self, handle: &JobHandle) -> Result<JobStatus> {
            let store = super::LOCAL_JOB_STORE.lock().unwrap();
            store.get(&handle.id).map(|r| r.status).ok_or_else(|| {
                QuantumError::UnsupportedOperation(format!("unknown job: {}", handle.id))
            })
        }

        fn job_results(&self, handle: &JobHandle) -> Result<JobResults> {
            let store = super::LOCAL_JOB_STORE.lock().unwrap();
            store.get(&handle.id).cloned().ok_or_else(|| {
                QuantumError::UnsupportedOperation(format!("unknown job: {}", handle.id))
            })
        }

        fn cancel_job(&self, handle: &JobHandle) -> Result<()> {
            let mut store = super::LOCAL_JOB_STORE.lock().unwrap();
            if let Some(r) = store.get_mut(&handle.id) {
                r.status = JobStatus::Cancelled;
                Ok(())
            } else {
                Err(QuantumError::UnsupportedOperation(format!(
                    "unknown job: {}",
                    handle.id
                )))
            }
        }
    }
}

use std::sync::Mutex as StdMutex;
static LOCAL_JOB_STORE: std::sync::LazyLock<
    StdMutex<std::collections::HashMap<String, JobResults>>,
> = std::sync::LazyLock::new(|| StdMutex::new(std::collections::HashMap::new()));

fn uuid_simple() -> u64 {
    use std::time::SystemTime;
    SystemTime::now()
        .duration_since(SystemTime::UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos() as u64
}
/// Circuit transpilation to provider interchange formats (OpenQASM 2.0,
/// Qiskit JSON, IonQ JSON, and Rigetti Quil).
pub mod transpile {
    use super::{Circuit, CircuitOp, Gate};
    use crate::qasm_export;

    /// Convert circuit to OpenQASM 2.0 string.
    pub fn to_openqasm(circuit: &Circuit) -> String {
        qasm_export::export_qasm(circuit)
    }

    /// Convert circuit to Qiskit-compatible JSON.
    pub fn to_qiskit_json(circuit: &Circuit) -> serde_json::Value {
        let mut gates = Vec::new();
        for op in circuit.operations() {
            match op {
                CircuitOp::SingleQubit { gate, target } => {
                    gates.push(serde_json::json!({
                        "name": gate.to_string().to_lowercase(),
                        "qubits": [target],
                        "params": gate.params(),
                    }));
                }
                CircuitOp::Cnot { control, target } => {
                    gates.push(serde_json::json!({
                        "name": "cx",
                        "qubits": [control, target],
                    }));
                }
                CircuitOp::Cz { first, second } => {
                    gates.push(serde_json::json!({
                        "name": "cz",
                        "qubits": [first, second],
                    }));
                }
                CircuitOp::Swap { first, second } => {
                    gates.push(serde_json::json!({
                        "name": "swap",
                        "qubits": [first, second],
                    }));
                }
                // An isometry has no backend primitive either, so it exports as
                // its native decomposition. A multi-input isometry has no
                // decomposition yet and is skipped rather than mis-exported; the
                // IR layer rejects those, so this path is not silently reachable
                // through a compiled pipeline.
                CircuitOp::Isometry { iso, qubits } => {
                    if let Ok(native) = crate::isometry::isometry_decomposition(iso, qubits) {
                        for op in native {
                            match op {
                                CircuitOp::Cnot { control, target } => {
                                    gates.push(serde_json::json!({
                                        "name": "cx",
                                        "qubits": [control, target],
                                    }));
                                }
                                CircuitOp::SingleQubit { gate, target } => {
                                    gates.push(serde_json::json!({
                                        "name": gate.to_string().to_lowercase(),
                                        "qubits": [target],
                                        "params": gate.params(),
                                    }));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // A Chiral Phase Shift has no primitive name on any backend, so
                // it is exported as its native decomposition rather than
                // dropped: the four gates it expands to, in application order.
                CircuitOp::ChiralPhase {
                    theta,
                    control,
                    target,
                } => {
                    for native in crate::chiral_phase_decomposition(*theta, *control, *target) {
                        match native {
                            crate::CircuitOp::Cnot { control, target } => {
                                gates.push(serde_json::json!({
                                    "name": "cx",
                                    "qubits": [control, target],
                                }));
                            }
                            crate::CircuitOp::SingleQubit { gate, target } => {
                                gates.push(serde_json::json!({
                                    "name": gate.to_string().to_lowercase(),
                                    "qubits": [target],
                                    "params": gate.params(),
                                }));
                            }
                            _ => {}
                        }
                    }
                }
                CircuitOp::Measure {
                    target,
                    classical_bit,
                } => {
                    gates.push(serde_json::json!({
                        "name": "measure",
                        "qubits": [target],
                        "clbits": [classical_bit],
                    }));
                }
                CircuitOp::ConditionalSingleQubit {
                    classical_bit,
                    value,
                    gate,
                    target,
                } => {
                    gates.push(serde_json::json!({
                        "name": gate.to_string().to_lowercase(),
                        "qubits": [target],
                        "params": gate.params(),
                        "condition": {
                            "register": "c",
                            "bit": classical_bit,
                            "value": value,
                        },
                    }));
                }
                CircuitOp::Channel { channel, target } => {
                    gates.push(serde_json::json!({
                        "name": format!("{channel:?}").to_lowercase(),
                        "qubits": [target],
                        "params": channel.params(),
                    }));
                }
            }
        }
        serde_json::json!({
            "n_qubits": circuit.num_qubits(),
            "gates": gates,
        })
    }

    /// Convert circuit to IonQ JSON format.
    pub fn to_ionq_json(circuit: &Circuit) -> serde_json::Value {
        // IonQ uses native gates: GPI, GPI2, MS
        // This would need a transpilation pass
        to_qiskit_json(circuit)
    }

    /// Convert circuit to Rigetti Quil format.
    pub fn to_quil(circuit: &Circuit) -> String {
        let mut lines = vec!["DEFCIRCUIT QUANTUMFORGE_CIRCUIT:".to_string()];
        for op in circuit.operations() {
            match op {
                CircuitOp::SingleQubit { gate, target } => {
                    lines.push(format!("    {} {}", gate_to_quil(*gate), target));
                }
                CircuitOp::Cnot { control, target } => {
                    lines.push(format!("    CNOT {control} {target}"));
                }
                CircuitOp::Cz { first, second } => {
                    lines.push(format!("    CZ {first} {second}"));
                }
                CircuitOp::Swap { first, second } => {
                    lines.push(format!("    SWAP {first} {second}"));
                }
                // Quil has no isometry primitive, so it gets the same native
                // decomposition as the other backends.
                CircuitOp::Isometry { iso, qubits } => {
                    if let Ok(native) = crate::isometry::isometry_decomposition(iso, qubits) {
                        for op in native {
                            match op {
                                CircuitOp::Cnot { control, target } => {
                                    lines.push(format!("    CNOT {control} {target}"));
                                }
                                CircuitOp::SingleQubit { gate, target } => {
                                    lines.push(format!("    {} {target}", gate_to_quil(gate)));
                                }
                                _ => {}
                            }
                        }
                    }
                }
                // Quil has no chiral-phase primitive either, so it also gets the
                // native decomposition.
                CircuitOp::ChiralPhase {
                    theta,
                    control,
                    target,
                } => {
                    for native in crate::chiral_phase_decomposition(*theta, *control, *target) {
                        match native {
                            crate::CircuitOp::Cnot { control, target } => {
                                lines.push(format!("    CNOT {control} {target}"));
                            }
                            crate::CircuitOp::SingleQubit { gate, target } => {
                                lines.push(format!("    {} {target}", gate_to_quil(gate)));
                            }
                            _ => {}
                        }
                    }
                }
                CircuitOp::Measure {
                    target,
                    classical_bit,
                } => {
                    lines.push(format!("    MEASURE {target} ro[{classical_bit}]"));
                }
                CircuitOp::ConditionalSingleQubit {
                    classical_bit,
                    value,
                    gate,
                    target,
                } => {
                    lines.push(format!(
                        "    JUMP-WHEN @ro[{}] {} {} {}",
                        classical_bit,
                        value,
                        gate_to_quil(*gate),
                        target
                    ));
                }
                CircuitOp::Channel { channel, target } => {
                    lines.push(format!(
                        "    # Channel {channel:?} on qubit {target} (not native)"
                    ));
                }
            }
        }
        lines.join("\n")
    }

    fn gate_to_quil(gate: Gate) -> &'static str {
        match gate {
            Gate::H => "H",
            Gate::X => "X",
            Gate::Y => "Y",
            Gate::Z => "Z",
            Gate::S => "S",
            Gate::Sdg => "S†",
            Gate::T => "T",
            Gate::Tdg => "T†",
            Gate::Rx(_) => "RX",
            Gate::Ry(_) => "RY",
            Gate::Rz(_) => "RZ",
            _ => "GATE",
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::{Circuit, Gate, hardware::HardwareBackend, hardware::local, hardware::transpile};

    #[test]
    fn test_local_backend_devices() {
        let backend = local::LocalBackend::new();
        let devices = backend.list_devices().unwrap();
        assert!(!devices.is_empty());
        assert_eq!(devices[0].id, "cpu");
        assert_eq!(devices[0].provider, "local");
    }

    #[test]
    fn test_transpile_openqasm() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.cnot(0, 1);
        let qasm = transpile::to_openqasm(&circuit);
        assert!(qasm.contains("OPENQASM 2.0"));
        assert!(qasm.contains("h q[0]"));
        assert!(qasm.contains("cx q[0], q[1]"));
    }

    #[test]
    fn test_transpile_quil() {
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.cnot(0, 1);
        let quil = transpile::to_quil(&circuit);
        assert!(quil.contains("H 0"));
        assert!(quil.contains("CNOT 0 1"));
    }

    #[test]
    fn local_backend_samples_bell_state_reproducibly() {
        let backend = local::LocalBackend::new();
        let mut circuit = Circuit::new();
        circuit.push(Gate::H, 0);
        circuit.cnot(0, 1);

        let first = backend.run_circuit_with_seed(&circuit, 512, 1234).unwrap();
        let second = backend.run_circuit_with_seed(&circuit, 512, 1234).unwrap();

        assert_eq!(first, second);
        assert_eq!(first.len(), 512);
        assert!(first.iter().all(|outcome| matches!(outcome, 0 | 3)));
        assert!(first.contains(&0));
        assert!(first.contains(&3));
        assert!(first.windows(2).any(|pair| pair[0] != pair[1]));
    }
}
