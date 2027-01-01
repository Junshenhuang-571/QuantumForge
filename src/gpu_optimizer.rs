//! GPU-accelerated circuit optimizer pass.
//!
//! The pass looks for inverse gate pairs that can cancel after one gate
//! commutes past the operations in between. A CUDA kernel compiled at runtime
//! with NVRTC scans all operations in parallel, one thread per operation, and
//! writes the nearest cancellable partner. The host selects non-overlapping
//! pairs and rebuilds the circuit. Measurements, noise channels, classical
//! conditions, and other opaque operations are barriers and never commute.
//!
//! Requires the `gpu` feature and an NVIDIA driver. The pass preserves the
//! unitary exactly. With the `gpu` feature, [`crate::optimizer::optimize_circuit`]
//! runs this pass automatically after the CPU passes and falls back to the CPU
//! result when the GPU pass cannot run. Call [`optimize_circuit_gpu`] when you
//! want GPU errors reported and the extra GPU statistics.

use crate::optimizer::{
    OptimizeConfig, OptimizeResult, circuit_depth, count_two_qubit, optimize_circuit_cpu,
};
use crate::{Circuit, CircuitOp, Gate};
use cudarc::driver::{CudaDevice, CudaFunction, LaunchAsync, LaunchConfig};
use cudarc::nvrtc::compile_ptx;
use std::error::Error;
use std::fmt;
use std::sync::{Arc, OnceLock};

const MAX_GPU_ROUNDS: usize = 8;
const DEFAULT_GPU_WINDOW: usize = 64;

/// Errors from the GPU optimizer path.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuOptimizeError {
    /// The CUDA driver or device could not be initialized.
    Device(String),
    /// The NVRTC kernel source did not compile.
    Compile(String),
    /// A device allocation, transfer, kernel launch, or size check failed.
    Runtime(String),
}

impl fmt::Display for GpuOptimizeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Device(message) => write!(f, "GPU device error: {message}"),
            Self::Compile(message) => write!(f, "GPU kernel compile error: {message}"),
            Self::Runtime(message) => write!(f, "GPU runtime error: {message}"),
        }
    }
}

impl Error for GpuOptimizeError {}

/// Result from [`optimize_circuit_gpu`].
#[derive(Clone, Debug)]
pub struct GpuOptimizeResult {
    /// Statistics from the full optimization pipeline.
    pub optimization: OptimizeResult,
    /// Inverse-pair cancellations removed by the GPU kernel pass.
    pub gpu_cancellations: usize,
    /// Number of GPU pass rounds that changed the circuit.
    pub gpu_rounds: usize,
}

const MODULE_NAME: &str = "qf_gpu_optimizer";
const KERNEL_NAME: &str = "find_cancellations";

// Operation kinds: 0 barrier, 1 single-qubit, 2 CNOT, 3 CZ, 4 SWAP.
// Single-qubit gate ids: 0..=4 self-inverse (I, X, Y, Z, H), 5/6 S/Sdg,
// 7/8 T/Tdg, 9..=11 Rx/Ry/Rz. These match `encode_operation` on the host.
const KERNEL_SOURCE: &str = r#"
__device__ int qf_touches(int kind, int q0, int q1, int qubit) {
    if (kind == 1) return q0 == qubit;
    if (kind >= 2) return q0 == qubit || q1 == qubit;
    return 1;
}

__device__ int qf_commute(
    int ki, int q0i, int q1i,
    int kj, int q0j, int q1j
) {
    if (ki == 0 || kj == 0) return 0;
    if (ki == 1) return !qf_touches(kj, q0j, q1j, q0i);
    if (kj == 1) return !qf_touches(ki, q0i, q1i, q0j);
    if (q0i == q0j || q0i == q1j || q1i == q0j || q1i == q1j) return 0;
    return 1;
}

__device__ int qf_same_qubit_pair(int ki, int q0i, int q1i, int q0j, int q1j) {
    if (q0i == q0j && q1i == q1j) return 1;
    if (ki == 2) return 0;
    return q0i == q1j && q1i == q0j;
}

__device__ int qf_is_inverse(
    int ki, int gi, double ai, int q0i, int q1i,
    int kj, int gj, double aj, int q0j, int q1j
) {
    if (ki == 0 || ki != kj) return 0;
    if (ki >= 2) return qf_same_qubit_pair(ki, q0i, q1i, q0j, q1j);
    if (q0i != q0j) return 0;
    if (gi != gj) {
        return (gi == 5 && gj == 6) || (gi == 6 && gj == 5)
            || (gi == 7 && gj == 8) || (gi == 8 && gj == 7);
    }
    if (gi <= 4) return 1;
    if (gi < 9) return 0;
    double two_pi = 6.283185307179586476925286766559;
    double sum = ai + aj;
    double wrapped = sum - two_pi * floor(sum / two_pi + 0.5);
    return fabs(wrapped) < 1e-10;
}

extern "C" __global__ void find_cancellations(
    const int* kind,
    const int* q0,
    const int* q1,
    const int* gate_id,
    const double* angle,
    int n,
    int window,
    int* target
) {
    int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= n) return;
    int partner = -1;
    if (kind[i] != 0) {
        int limit = i + window;
        if (limit > n - 1) limit = n - 1;
        for (int j = i + 1; j <= limit; ++j) {
            if (qf_is_inverse(kind[i], gate_id[i], angle[i], q0[i], q1[i],
                              kind[j], gate_id[j], angle[j], q0[j], q1[j])) {
                partner = j;
                break;
            }
            if (!qf_commute(kind[i], q0[i], q1[i], kind[j], q0[j], q1[j])) {
                break;
            }
        }
    }
    target[i] = partner;
}
"#;

struct CachedKernel {
    device: Arc<CudaDevice>,
    function: CudaFunction,
}

fn cached_kernel() -> Result<&'static CachedKernel, GpuOptimizeError> {
    static CACHED: OnceLock<Result<CachedKernel, GpuOptimizeError>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            let device =
                CudaDevice::new(0).map_err(|error| GpuOptimizeError::Device(error.to_string()))?;
            let ptx = compile_ptx(KERNEL_SOURCE)
                .map_err(|error| GpuOptimizeError::Compile(error.to_string()))?;
            device
                .load_ptx(ptx, MODULE_NAME, &[KERNEL_NAME])
                .map_err(|error| GpuOptimizeError::Runtime(error.to_string()))?;
            let function = device.get_func(MODULE_NAME, KERNEL_NAME).ok_or_else(|| {
                GpuOptimizeError::Runtime("GPU optimizer kernel was not loaded".to_owned())
            })?;
            Ok(CachedKernel { device, function })
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn encode_operation(operation: &CircuitOp) -> (i32, i32, i32, i32, f64) {
    match operation {
        CircuitOp::SingleQubit { gate, target } => {
            let (gate_id, angle) = match *gate {
                Gate::I => (0, 0.0),
                Gate::X => (1, 0.0),
                Gate::Y => (2, 0.0),
                Gate::Z => (3, 0.0),
                Gate::H => (4, 0.0),
                Gate::S => (5, 0.0),
                Gate::Sdg => (6, 0.0),
                Gate::T => (7, 0.0),
                Gate::Tdg => (8, 0.0),
                Gate::Rx(theta) => (9, theta),
                Gate::Ry(theta) => (10, theta),
                Gate::Rz(theta) => (11, theta),
            };
            (1, *target as i32, *target as i32, gate_id, angle)
        }
        CircuitOp::Cnot { control, target } => (2, *control as i32, *target as i32, 0, 0.0),
        CircuitOp::Cz { first, second } => (3, *first as i32, *second as i32, 0, 0.0),
        CircuitOp::Swap { first, second } => (4, *first as i32, *second as i32, 0, 0.0),
        _ => (0, 0, 0, 0, 0.0),
    }
}

/// Cancel inverse gate pairs that can commute past the operations between them.
///
/// Each operation is checked in parallel on the GPU against later operations
/// inside a bounded window of `window` operations. The GPU returns the nearest
/// inverse partner that the operation commutes past; the host then keeps a
/// non-overlapping set of pairs and removes both operations of each pair.
/// Operations the pass does not model, such as measurements, channels, and
/// classical conditions, are barriers.
///
/// Returns the rewritten circuit and the number of removed pairs. The input is
/// never mutated. A zero window, a circuit with fewer than two operations, or
/// a circuit with no cancellable pair returns a copy and zero.
pub fn gpu_commutation_cancellation(
    circuit: &Circuit,
    window: usize,
) -> Result<(Circuit, usize), GpuOptimizeError> {
    let operations = circuit.operations();
    let n = operations.len();
    if n < 2 || window == 0 {
        return Ok((circuit.clone(), 0));
    }
    if n > i32::MAX as usize {
        return Err(GpuOptimizeError::Runtime(
            "circuit has more operations than the GPU kernel can index".to_owned(),
        ));
    }
    if circuit.num_qubits().saturating_sub(1) > i32::MAX as usize {
        return Err(GpuOptimizeError::Runtime(
            "circuit has qubit indices that exceed the GPU kernel range".to_owned(),
        ));
    }

    let mut kinds = Vec::with_capacity(n);
    let mut q0 = Vec::with_capacity(n);
    let mut q1 = Vec::with_capacity(n);
    let mut gate_ids = Vec::with_capacity(n);
    let mut angles = Vec::with_capacity(n);
    for operation in operations {
        let (kind, first, second, gate_id, angle) = encode_operation(operation);
        kinds.push(kind);
        q0.push(first);
        q1.push(second);
        gate_ids.push(gate_id);
        angles.push(angle);
    }

    let kernel = cached_kernel()?;
    let runtime =
        |error: cudarc::driver::result::DriverError| GpuOptimizeError::Runtime(error.to_string());
    let device = &kernel.device;
    let kind_gpu = device.htod_copy(kinds).map_err(runtime)?;
    let q0_gpu = device.htod_copy(q0).map_err(runtime)?;
    let q1_gpu = device.htod_copy(q1).map_err(runtime)?;
    let gate_gpu = device.htod_copy(gate_ids).map_err(runtime)?;
    let angle_gpu = device.htod_copy(angles).map_err(runtime)?;
    let mut target_gpu = device.alloc_zeros::<i32>(n).map_err(runtime)?;

    let window_i32 = window.min(n - 1) as i32;
    let launch_config = LaunchConfig {
        grid_dim: ((n as u32).div_ceil(256), 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        kernel.function.clone().launch(
            launch_config,
            (
                &kind_gpu,
                &q0_gpu,
                &q1_gpu,
                &gate_gpu,
                &angle_gpu,
                n as i32,
                window_i32,
                &mut target_gpu,
            ),
        )
    }
    .map_err(runtime)?;
    device.synchronize().map_err(runtime)?;
    let targets: Vec<i32> = device.dtoh_sync_copy(&target_gpu).map_err(runtime)?;

    let mut candidates: Vec<(usize, usize)> = targets
        .iter()
        .enumerate()
        .filter_map(|(index, &partner)| (partner >= 0).then_some((partner as usize, index)))
        .collect();
    candidates.sort_unstable();
    let mut used = vec![false; n];
    let mut removed = 0usize;
    for (partner, index) in candidates {
        if !used[index] && !used[partner] {
            used[index] = true;
            used[partner] = true;
            removed += 1;
        }
    }
    if removed == 0 {
        return Ok((circuit.clone(), 0));
    }
    let mut result = Circuit::new();
    for (index, operation) in operations.iter().enumerate() {
        if !used[index] {
            result.operations_mut().push(operation.clone());
        }
    }
    Ok((result, removed))
}

/// Run the full optimizer, then repeat the GPU commutation-cancellation pass.
///
/// The CPU pipeline runs first with `config`. When `config.commute_gates` and
/// `config.cancel_inverses` are both true, the GPU pass then repeats up to
/// eight times until it finds no pair. The CPU pipeline runs once
/// more after the GPU pass to fuse and resynthesize newly exposed windows. The
/// return value records both the pipeline statistics and the extra GPU
/// cancellations. On error the input circuit is unchanged.
pub fn optimize_circuit_gpu(
    circuit: &mut Circuit,
    config: &OptimizeConfig,
) -> Result<GpuOptimizeResult, GpuOptimizeError> {
    let optimization = optimize_circuit_cpu(circuit, config);
    run_gpu_pass(circuit, config, optimization)
}

fn run_gpu_pass(
    circuit: &mut Circuit,
    config: &OptimizeConfig,
    mut optimization: OptimizeResult,
) -> Result<GpuOptimizeResult, GpuOptimizeError> {
    let mut candidate = circuit.clone();
    let mut gpu_cancellations = 0usize;
    let mut gpu_rounds = 0usize;
    if config.commute_gates && config.cancel_inverses {
        for _ in 0..MAX_GPU_ROUNDS {
            let (next, cancellations) =
                gpu_commutation_cancellation(&candidate, DEFAULT_GPU_WINDOW)?;
            if cancellations == 0 {
                break;
            }
            candidate = next;
            gpu_cancellations += cancellations;
            gpu_rounds += 1;
        }
        if gpu_cancellations > 0 {
            let cleanup = optimize_circuit_cpu(&mut candidate, config);
            optimization.cancellations += gpu_cancellations + cleanup.cancellations;
            optimization.fusions += cleanup.fusions;
            optimization.identities_removed += cleanup.identities_removed;
            optimization.optimized_ops = candidate.operations().len();
            optimization.optimized_two_qubit = count_two_qubit(&candidate);
            optimization.optimized_depth = circuit_depth(&candidate);
        }
    }
    *circuit = candidate;
    Ok(GpuOptimizeResult {
        optimization,
        gpu_cancellations,
        gpu_rounds,
    })
}

/// Apply the GPU pass for [`crate::optimizer::optimize_circuit`]. If the GPU
/// pass cannot run, the circuit and statistics from the CPU pipeline are kept
/// unchanged.
pub(crate) fn apply_gpu_pass(
    circuit: &mut Circuit,
    config: &OptimizeConfig,
    optimization: OptimizeResult,
) -> OptimizeResult {
    if !(config.commute_gates && config.cancel_inverses) {
        return optimization;
    }
    match run_gpu_pass(circuit, config, optimization.clone()) {
        Ok(result) => result.optimization,
        Err(_) => optimization,
    }
}
