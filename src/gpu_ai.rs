//! GPU-accelerated kernels for the quantum-AI framework prototypes.
//!
//! This module is available with the `gpu` feature. It compiles CUDA kernels at
//! runtime with NVRTC, the same way [`crate::gpu_optimizer`] does, and runs
//! three workloads on the GPU:
//!
//! - [`pfic_parity_features`] simulates the fixed PFIC circuit for a batch of
//!   input rows in parallel, one thread block per row.
//! - [`sttbm_distribution`] contracts the tensor-train state for all `2^n`
//!   inputs in parallel, one thread per input. It bounds the bond dimension at
//!   32 because each thread keeps its environment vectors in local memory.
//! - [`GpuMfelStates`] keeps the MFEL shot trajectories on the device and runs
//!   one complete time step in a single kernel launch, one thread block per
//!   shot: input rotations, fixed layers, measurement, collapse, feedback
//!   rotations, and bit averaging.
//!
//! All three paths are simulated on classical hardware. A faster run on the GPU
//! is not quantum-hardware advantage. See `docs/quantum-ai-gpu.md` for measured
//! results and limits.

use crate::{SmallRng, StateVector};
use cudarc::driver::{
    CudaDevice, CudaFunction, CudaSlice, DevicePtr, DeviceSlice, LaunchAsync, LaunchConfig,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::error::Error;
use std::fmt;
use std::sync::{Arc, OnceLock};

/// Errors from the GPU quantum-AI kernels.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuAiError {
    /// The CUDA driver or device could not be initialized.
    Device(String),
    /// The NVRTC kernel source did not compile.
    Compile(String),
    /// A device allocation, transfer, kernel launch, or size check failed.
    Runtime(String),
    /// An input was outside the range the kernel supports.
    InvalidInput(String),
}

impl fmt::Display for GpuAiError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Device(message) => write!(f, "GPU device error: {message}"),
            Self::Compile(message) => write!(f, "GPU kernel compile error: {message}"),
            Self::Runtime(message) => write!(f, "GPU runtime error: {message}"),
            Self::InvalidInput(message) => write!(f, "GPU AI input error: {message}"),
        }
    }
}

impl Error for GpuAiError {}

const MODULE_NAME: &str = "qf_gpu_ai";
const PFIC_KERNEL: &str = "pfic_batch";
const STTBM_KERNEL: &str = "sttbm_amplitudes";
const STTBM_ROWS_KERNEL: &str = "sttbm_rows";
const STTBM_REDUCE_KERNEL: &str = "sttbm_reduce";
const STTBM_NORMAL_KERNEL: &str = "sttbm_rows_normal";
const STTBM_REDUCE_BLOCKS_KERNEL: &str = "sttbm_reduce_blocks";
const MFEL_KERNEL: &str = "mfel_step";

/// Maximum qubits for the shared-memory PFIC kernel: `2^11 * 16 = 32 KiB`.
const PFIC_MAX_QUBITS: usize = 11;
/// Maximum bond dimension for the per-thread STTBM kernel.
const STTBM_MAX_BOND: usize = 32;
/// Maximum sites for the STTBM kernel.
const STTBM_MAX_SITES: usize = 22;
/// Maximum two-site tensor dimension for the STTBM training kernel.
const STTBM_TRAIN_MAX_DIM: usize = 256;
/// Maximum row buffer size in bytes for the STTBM training kernel.
const STTBM_TRAIN_MAX_ROWS_BYTES: usize = 512 * 1024 * 1024;
/// Maximum two-site tensor dimension for the shared-memory normal-matrix kernel.
const STTBM_NORMAL_MAX_DIM: usize = 48;
/// Maximum threads per block for the normal-matrix kernel.
const STTBM_NORMAL_BLOCK: usize = 128;
/// Shared-memory bytes available per block for the state rows.
const STTBM_NORMAL_SHARED_BYTES: usize = 48 * 1024;

fn normal_block_size(dimension: usize) -> usize {
    let fit = STTBM_NORMAL_SHARED_BYTES / (dimension * 16);
    (fit.min(STTBM_NORMAL_BLOCK) / 32 * 32).max(32)
}

const KERNEL_SOURCE: &str = r#"
__device__ double2 qf_add(double2 a, double2 b) {
    return make_double2(a.x + b.x, a.y + b.y);
}
__device__ double2 qf_mul(double2 a, double2 b) {
    return make_double2(a.x * b.x - a.y * b.y, a.x * b.y + a.y * b.x);
}
__device__ double2 qf_scale(double2 a, double s) {
    return make_double2(a.x * s, a.y * s);
}
__device__ void qf_single_thread(double2* s, int n, int qubit,
    double2 m00, double2 m01, double2 m10, double2 m11) {
    int mask = 1 << qubit;
    int step = mask << 1;
    for (int block = 0; block < n; block += step) {
        for (int off = 0; off < mask; ++off) {
            int i0 = block + off;
            int i1 = i0 + mask;
            double2 a = s[i0];
            double2 b = s[i1];
            s[i0] = qf_add(qf_mul(m00, a), qf_mul(m01, b));
            s[i1] = qf_add(qf_mul(m10, a), qf_mul(m11, b));
        }
    }
}
__device__ void qf_cnot_thread(double2* s, int n, int control, int target) {
    int cm = 1 << control;
    int tm = 1 << target;
    for (int i = 0; i < n; ++i) {
        if ((i & cm) != 0 && (i & tm) == 0) {
            double2 value = s[i];
            s[i] = s[i | tm];
            s[i | tm] = value;
        }
    }
}
__device__ void qf_block_single(double2* s, int n, int qubit,
    double2 m00, double2 m01, double2 m10, double2 m11, int tid, int stride) {
    int mask = 1 << qubit;
    int step = mask << 1;
    int pairs = n >> 1;
    for (int p = tid; p < pairs; p += stride) {
        int i0 = (p / mask) * step + (p % mask);
        int i1 = i0 + mask;
        double2 a = s[i0];
        double2 b = s[i1];
        s[i0] = qf_add(qf_mul(m00, a), qf_mul(m01, b));
        s[i1] = qf_add(qf_mul(m10, a), qf_mul(m11, b));
    }
}
__device__ void qf_block_cnot(double2* s, int n, int control, int target, int tid, int stride) {
    int cm = 1 << control;
    int tm = 1 << target;
    for (int i = tid; i < n; i += stride) {
        if ((i & cm) != 0 && (i & tm) == 0) {
            double2 value = s[i];
            s[i] = s[i | tm];
            s[i | tm] = value;
        }
    }
}
extern "C" __global__ void pfic_batch(
    const unsigned char* inputs,
    const double* phase_angles,
    int rows,
    int qubits,
    double* probs
) {
    extern __shared__ double2 state[];
    int row = (int)blockIdx.x;
    if (row >= rows) return;
    int n = 1 << qubits;
    int tid = (int)threadIdx.x;
    int stride = (int)blockDim.x;
    for (int i = tid; i < n; i += stride) {
        state[i] = make_double2(i == 0 ? 1.0 : 0.0, 0.0);
    }
    __syncthreads();
    double h = 0.70710678118654752440;
    double2 h00 = make_double2(h, 0.0);
    double2 h11 = make_double2(-h, 0.0);
    for (int q = 0; q < qubits; ++q) {
        qf_block_single(state, n, q, h00, h00, h00, h11, tid, stride);
        __syncthreads();
    }
    for (int q = 0; q < qubits; ++q) {
        if (inputs[row * qubits + q] != 0) {
            double2 r0 = make_double2(0.0, -1.0);
            double2 r1 = make_double2(0.0, 1.0);
            double2 zero = make_double2(0.0, 0.0);
            qf_block_single(state, n, q, r0, zero, zero, r1, tid, stride);
            __syncthreads();
        }
    }
    for (int q = 0; q + 1 < qubits; ++q) {
        qf_block_cnot(state, n, q, q + 1, tid, stride);
        __syncthreads();
    }
    for (int q = 0; q < qubits; ++q) {
        double half = phase_angles[q] * 0.5;
        double2 r0 = make_double2(cos(half), -sin(half));
        double2 r1 = make_double2(cos(half), sin(half));
        double2 zero = make_double2(0.0, 0.0);
        qf_block_single(state, n, q, r0, zero, zero, r1, tid, stride);
        __syncthreads();
    }
    for (int q = 0; q < qubits; ++q) {
        qf_block_single(state, n, q, h00, h00, h00, h11, tid, stride);
        __syncthreads();
    }
    for (int i = tid; i < n; i += stride) {
        probs[row * n + i] = state[i].x * state[i].x + state[i].y * state[i].y;
    }
}
extern "C" __global__ void sttbm_amplitudes(
    const double* cores,
    const int* offsets,
    const int* left_bonds,
    const int* right_bonds,
    int n_sites,
    int states,
    double* out
) {
    int state = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (state >= states) return;
    double2 vec[32];
    double2 next[32];
    vec[0] = make_double2(1.0, 0.0);
    for (int site = 0; site < n_sites; ++site) {
        int lb = left_bonds[site];
        int rb = right_bonds[site];
        const double* core = cores + 2 * offsets[site];
        int bit = (state >> site) & 1;
        for (int b = 0; b < rb; ++b) next[b] = make_double2(0.0, 0.0);
        for (int a = 0; a < lb; ++a) {
            double2 v = vec[a];
            for (int b = 0; b < rb; ++b) {
                int index = ((a * 2 + bit) * rb + b) * 2;
                double2 w = make_double2(core[index], core[index + 1]);
                next[b] = qf_add(next[b], qf_mul(v, w));
            }
        }
        for (int b = 0; b < rb; ++b) vec[b] = next[b];
    }
    out[2 * state] = vec[0].x;
    out[2 * state + 1] = vec[0].y;
}
extern "C" __global__ void sttbm_rows(
    const double* cores,
    const int* offsets,
    const int* left_bonds,
    const int* right_bonds,
    int n_sites,
    int site,
    int states,
    int dimension,
    double* rows
) {
    int state = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (state >= states) return;
    double2 vec[32];
    double2 next[32];
    double2 left_vec[32];
    vec[0] = make_double2(1.0, 0.0);
    int left_dim = 1;
    for (int current = 0; current < site; ++current) {
        int rb = right_bonds[current];
        const double* core = cores + 2 * offsets[current];
        int bit = (state >> current) & 1;
        for (int b = 0; b < rb; ++b) next[b] = make_double2(0.0, 0.0);
        for (int a = 0; a < left_dim; ++a) {
            double2 v = vec[a];
            for (int b = 0; b < rb; ++b) {
                int index = ((a * 2 + bit) * rb + b) * 2;
                double2 w = make_double2(core[index], core[index + 1]);
                next[b] = qf_add(next[b], qf_mul(v, w));
            }
        }
        for (int b = 0; b < rb; ++b) vec[b] = next[b];
        left_dim = rb;
    }
    for (int a = 0; a < left_dim; ++a) left_vec[a] = vec[a];
    int bond_l = left_dim;
    vec[0] = make_double2(1.0, 0.0);
    int right_dim = 1;
    for (int current = n_sites - 1; current >= site + 2; --current) {
        int lb = left_bonds[current];
        const double* core = cores + 2 * offsets[current];
        int bit = (state >> current) & 1;
        for (int a = 0; a < lb; ++a) {
            double2 sum = make_double2(0.0, 0.0);
            for (int b = 0; b < right_dim; ++b) {
                int index = ((a * 2 + bit) * right_dim + b) * 2;
                double2 w = make_double2(core[index], core[index + 1]);
                sum = qf_add(sum, qf_mul(w, vec[b]));
            }
            next[a] = sum;
        }
        for (int a = 0; a < lb; ++a) vec[a] = next[a];
        right_dim = lb;
    }
    int bond_r = right_dim;
    int first = (state >> site) & 1;
    int second = (state >> (site + 1)) & 1;
    for (int a = 0; a < bond_l; ++a) {
        for (int b = 0; b < bond_r; ++b) {
            int row_index = ((a * 2 + first) * 2 + second) * bond_r + b;
            double2 entry = qf_mul(left_vec[a], vec[b]);
            int base = (state * dimension + row_index) * 2;
            rows[base] = entry.x;
            rows[base + 1] = entry.y;
        }
    }
}
extern "C" __global__ void sttbm_rows_normal(
    const double* cores,
    const int* offsets,
    const int* left_bonds,
    const int* right_bonds,
    int n_sites,
    int site,
    int states,
    int dimension,
    const double* targets,
    double* partials
) {
    extern __shared__ double shared[];
    int tid = (int)threadIdx.x;
    int stride = (int)blockDim.x;
    int start = (int)(blockIdx.x * blockDim.x);
    int count = states - start;
    if (count > stride) count = stride;
    int state = start + tid;
    double* my_row = shared + tid * dimension * 2;
    for (int p = 0; p < dimension * 2; ++p) my_row[p] = 0.0;
    if (state < states) {
        double2 vec[32];
        double2 next[32];
        double2 left_vec[32];
        vec[0] = make_double2(1.0, 0.0);
        int left_dim = 1;
        for (int current = 0; current < site; ++current) {
            int rb = right_bonds[current];
            const double* core = cores + 2 * offsets[current];
            int bit = (state >> current) & 1;
            for (int b = 0; b < rb; ++b) next[b] = make_double2(0.0, 0.0);
            for (int a = 0; a < left_dim; ++a) {
                double2 v = vec[a];
                for (int b = 0; b < rb; ++b) {
                    int index = ((a * 2 + bit) * rb + b) * 2;
                    double2 w = make_double2(core[index], core[index + 1]);
                    next[b] = qf_add(next[b], qf_mul(v, w));
                }
            }
            for (int b = 0; b < rb; ++b) vec[b] = next[b];
            left_dim = rb;
        }
        for (int a = 0; a < left_dim; ++a) left_vec[a] = vec[a];
        int bond_l = left_dim;
        vec[0] = make_double2(1.0, 0.0);
        int right_dim = 1;
        for (int current = n_sites - 1; current >= site + 2; --current) {
            int lb = left_bonds[current];
            const double* core = cores + 2 * offsets[current];
            int bit = (state >> current) & 1;
            for (int a = 0; a < lb; ++a) {
                double2 sum = make_double2(0.0, 0.0);
                for (int b = 0; b < right_dim; ++b) {
                    int index = ((a * 2 + bit) * right_dim + b) * 2;
                    double2 w = make_double2(core[index], core[index + 1]);
                    sum = qf_add(sum, qf_mul(w, vec[b]));
                }
                next[a] = sum;
            }
            for (int a = 0; a < lb; ++a) vec[a] = next[a];
            right_dim = lb;
        }
        int bond_r = right_dim;
        int first = (state >> site) & 1;
        int second = (state >> (site + 1)) & 1;
        for (int a = 0; a < bond_l; ++a) {
            for (int b = 0; b < bond_r; ++b) {
                int row_index = ((a * 2 + first) * 2 + second) * bond_r + b;
                double2 entry = qf_mul(left_vec[a], vec[b]);
                my_row[row_index * 2] = entry.x;
                my_row[row_index * 2 + 1] = entry.y;
            }
        }
    }
    __syncthreads();
    int outputs = dimension * dimension + dimension;
    int block = (int)blockIdx.x;
    for (int output = tid; output < outputs; output += stride) {
        double sum_re = 0.0;
        double sum_im = 0.0;
        if (output < dimension * dimension) {
            int p = output / dimension;
            int q = output - p * dimension;
            for (int s = 0; s < count; ++s) {
                const double* rp = shared + (s * dimension + p) * 2;
                const double* rq = shared + (s * dimension + q) * 2;
                double ax = rp[0];
                double ay = rp[1];
                double bx = rq[0];
                double by = rq[1];
                sum_re += ax * bx + ay * by;
                sum_im += ax * by - ay * bx;
            }
        } else {
            int p = output - dimension * dimension;
            for (int s = 0; s < count; ++s) {
                const double* rp = shared + (s * dimension + p) * 2;
                double t = targets[start + s];
                sum_re += rp[0] * t;
                sum_im -= rp[1] * t;
            }
        }
        int base = (block * outputs + output) * 2;
        partials[base] = sum_re;
        partials[base + 1] = sum_im;
    }
}
extern "C" __global__ void sttbm_reduce_blocks(
    const double* partials,
    int blocks,
    int outputs,
    double* out
) {
    __shared__ double reduction[512];
    int output = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    double sum_re = 0.0;
    double sum_im = 0.0;
    for (int b = tid; b < blocks; b += (int)blockDim.x) {
        int base = (b * outputs + output) * 2;
        sum_re += partials[base];
        sum_im += partials[base + 1];
    }
    reduction[tid * 2] = sum_re;
    reduction[tid * 2 + 1] = sum_im;
    __syncthreads();
    for (int step = ((int)blockDim.x) >> 1; step > 0; step >>= 1) {
        if (tid < step) {
            reduction[tid * 2] += reduction[(tid + step) * 2];
            reduction[tid * 2 + 1] += reduction[(tid + step) * 2 + 1];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[output * 2] = reduction[0];
        out[output * 2 + 1] = reduction[1];
    }
}
extern "C" __global__ void sttbm_reduce(
    const double* rows,
    const double* targets,
    int states,
    int dimension,
    double* out
) {
    __shared__ double reduction[512];
    int output = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    double sum_re = 0.0;
    double sum_im = 0.0;
    if (output < dimension * dimension) {
        int p = output / dimension;
        int q = output - p * dimension;
        for (int s = tid; s < states; s += (int)blockDim.x) {
            int bp = (s * dimension + p) * 2;
            int bq = (s * dimension + q) * 2;
            double ax = rows[bp];
            double ay = rows[bp + 1];
            double bx = rows[bq];
            double by = rows[bq + 1];
            sum_re += ax * bx + ay * by;
            sum_im += ax * by - ay * bx;
        }
    } else {
        int p = output - dimension * dimension;
        for (int s = tid; s < states; s += (int)blockDim.x) {
            int bp = (s * dimension + p) * 2;
            double t = targets[s];
            sum_re += rows[bp] * t;
            sum_im -= rows[bp + 1] * t;
        }
    }
    reduction[tid * 2] = sum_re;
    reduction[tid * 2 + 1] = sum_im;
    __syncthreads();
    for (int step = ((int)blockDim.x) >> 1; step > 0; step >>= 1) {
        if (tid < step) {
            reduction[tid * 2] += reduction[(tid + step) * 2];
            reduction[tid * 2 + 1] += reduction[(tid + step) * 2 + 1];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[output * 2] = reduction[0];
        out[output * 2 + 1] = reduction[1];
    }
}
extern "C" __global__ void mfel_step(
    double2* states,
    int shots,
    int qubits,
    int layers,
    double input,
    double input_scale,
    const double* params,
    double* bits
) {
    extern __shared__ double2 state[];
    __shared__ double reduction[64];
    __shared__ double shared_bits[10];
    int shot = (int)blockIdx.x;
    if (shot >= shots) return;
    int n = 1 << qubits;
    int tid = (int)threadIdx.x;
    int stride = (int)blockDim.x;
    const double* uniforms = params;
    const double* gains = uniforms + shots * qubits;
    const double* input_weights = gains + qubits * qubits;
    const double* angles = input_weights + qubits;
    double2* global = states + shot * n;
    for (int i = tid; i < n; i += stride) state[i] = global[i];
    __syncthreads();
    for (int q = 0; q < qubits; ++q) {
        double theta = input_weights[q] * input_scale * input;
        double c = cos(theta * 0.5);
        double si = sin(theta * 0.5);
        qf_block_single(state, n, q,
            make_double2(c, 0.0), make_double2(-si, 0.0),
            make_double2(si, 0.0), make_double2(c, 0.0), tid, stride);
        __syncthreads();
    }
    for (int layer = 0; layer < layers; ++layer) {
        for (int q = 0; q < qubits; ++q) {
            double half = angles[layer * qubits + q] * 0.5;
            double c = cos(half);
            double si = sin(half);
            double2 zero = make_double2(0.0, 0.0);
            qf_block_single(state, n, q,
                make_double2(c, -si), zero, zero, make_double2(c, si), tid, stride);
            __syncthreads();
        }
        if (qubits > 1) {
            for (int q = 0; q < qubits; ++q) {
                qf_block_cnot(state, n, q, (q + 1) % qubits, tid, stride);
                __syncthreads();
            }
        }
    }
    for (int q = 0; q < qubits; ++q) {
        int mask = 1 << q;
        double partial = 0.0;
        for (int i = tid; i < n; i += stride) {
            if ((i & mask) != 0) {
                partial += state[i].x * state[i].x + state[i].y * state[i].y;
            }
        }
        reduction[tid] = partial;
        __syncthreads();
        for (int s = stride >> 1; s > 0; s >>= 1) {
            if (tid < s) reduction[tid] += reduction[tid + s];
            __syncthreads();
        }
        double p1 = reduction[0];
        if (p1 < 0.0) p1 = 0.0;
        if (p1 > 1.0) p1 = 1.0;
        double u = uniforms[shot * qubits + q];
        int outcome = (u < p1) ? 1 : 0;
        double weight = outcome ? p1 : (1.0 - p1);
        double inv = weight > 0.0 ? 1.0 / sqrt(weight) : 0.0;
        for (int i = tid; i < n; i += stride) {
            if (((i >> q) & 1) != outcome) {
                state[i] = make_double2(0.0, 0.0);
            } else {
                state[i] = qf_scale(state[i], inv);
            }
        }
        if (tid == 0) {
            shared_bits[q] = (double)outcome;
            bits[shot * qubits + q] = (double)outcome;
        }
        __syncthreads();
    }
    for (int target = 0; target < qubits; ++target) {
        double angle = 0.0;
        for (int source = 0; source < qubits; ++source) {
            angle += gains[target * qubits + source]
                * (2.0 * shared_bits[source] - 1.0);
        }
        double c = cos(angle * 0.5);
        double si = sin(angle * 0.5);
        qf_block_single(state, n, target,
            make_double2(c, 0.0), make_double2(-si, 0.0),
            make_double2(si, 0.0), make_double2(c, 0.0), tid, stride);
        __syncthreads();
    }
    for (int i = tid; i < n; i += stride) global[i] = state[i];
}
"#;

struct CachedKernels {
    device: Arc<CudaDevice>,
    pfic: CudaFunction,
    sttbm: CudaFunction,
    sttbm_rows: CudaFunction,
    sttbm_reduce: CudaFunction,
    sttbm_normal: CudaFunction,
    sttbm_reduce_blocks: CudaFunction,
    mfel: CudaFunction,
}

fn cached_kernels() -> Result<&'static CachedKernels, GpuAiError> {
    static CACHED: OnceLock<Result<CachedKernels, GpuAiError>> = OnceLock::new();
    CACHED
        .get_or_init(|| {
            let device =
                CudaDevice::new(0).map_err(|error| GpuAiError::Device(error.to_string()))?;
            let options = CompileOptions {
                arch: Some("compute_60"),
                ..CompileOptions::default()
            };
            let ptx = compile_ptx_with_opts(KERNEL_SOURCE, options)
                .map_err(|error| GpuAiError::Compile(error.to_string()))?;
            device
                .load_ptx(
                    ptx,
                    MODULE_NAME,
                    &[
                        PFIC_KERNEL,
                        STTBM_KERNEL,
                        STTBM_ROWS_KERNEL,
                        STTBM_REDUCE_KERNEL,
                        STTBM_NORMAL_KERNEL,
                        STTBM_REDUCE_BLOCKS_KERNEL,
                        MFEL_KERNEL,
                    ],
                )
                .map_err(|error| GpuAiError::Runtime(error.to_string()))?;
            let fetch = |name: &str| {
                device.get_func(MODULE_NAME, name).ok_or_else(|| {
                    GpuAiError::Runtime(format!("GPU AI kernel {name} was not loaded"))
                })
            };
            Ok(CachedKernels {
                pfic: fetch(PFIC_KERNEL)?,
                sttbm: fetch(STTBM_KERNEL)?,
                sttbm_rows: fetch(STTBM_ROWS_KERNEL)?,
                sttbm_reduce: fetch(STTBM_REDUCE_KERNEL)?,
                sttbm_normal: fetch(STTBM_NORMAL_KERNEL)?,
                sttbm_reduce_blocks: fetch(STTBM_REDUCE_BLOCKS_KERNEL)?,
                mfel: fetch(MFEL_KERNEL)?,
                device,
            })
        })
        .as_ref()
        .map_err(Clone::clone)
}

fn runtime(error: cudarc::driver::result::DriverError) -> GpuAiError {
    GpuAiError::Runtime(error.to_string())
}

fn walsh_hadamard(values: &mut [f64]) {
    let mut len = 1usize;
    while len < values.len() {
        for start in (0..values.len()).step_by(2 * len) {
            for offset in 0..len {
                let first = values[start + offset];
                let second = values[start + offset + len];
                values[start + offset] = first + second;
                values[start + offset + len] = first - second;
            }
        }
        len *= 2;
    }
}

/// Compute the PFIC lifted parity features on the GPU for a batch of rows.
///
/// Each row is simulated by one thread block with the same fixed circuit as
/// `pfic::parity_fourier_features`: Hadamards, input `Rz(pi)` phases, the CNOT
/// parity ladder, the fixed `phase_angles` layer, and Hadamards. The host takes
/// the Walsh-Hadamard transform of each row's measured probabilities.
///
/// Supports 1 to 11 input bits. Every row must have the same width and contain
/// only `0` and `1`.
pub fn pfic_parity_features(
    inputs: &[Vec<u8>],
    phase_angles: &[f64],
) -> Result<Vec<Vec<f64>>, GpuAiError> {
    if inputs.is_empty() {
        return Err(GpuAiError::InvalidInput(
            "at least one input row is required".to_owned(),
        ));
    }
    let qubits = inputs[0].len();
    if qubits == 0 || qubits > PFIC_MAX_QUBITS {
        return Err(GpuAiError::InvalidInput(format!(
            "PFIC GPU kernel supports 1 to {PFIC_MAX_QUBITS} qubits, got {qubits}"
        )));
    }
    if phase_angles.len() != qubits || phase_angles.iter().any(|value| !value.is_finite()) {
        return Err(GpuAiError::InvalidInput(
            "phase_angles must be finite and match the input width".to_owned(),
        ));
    }
    for (index, row) in inputs.iter().enumerate() {
        if row.len() != qubits {
            return Err(GpuAiError::InvalidInput(format!(
                "row {index} has width {} but expected {qubits}",
                row.len()
            )));
        }
        if row.iter().any(|&value| value > 1) {
            return Err(GpuAiError::InvalidInput(
                "PFIC inputs must be binary".to_owned(),
            ));
        }
    }
    let rows = inputs.len();
    let states = 1usize << qubits;
    let flat: Vec<u8> = inputs.iter().flat_map(|row| row.iter().copied()).collect();
    let kernel = cached_kernels()?;
    let device = &kernel.device;
    let inputs_gpu = device.htod_copy(flat).map_err(runtime)?;
    let angles_gpu = device.htod_copy(phase_angles.to_vec()).map_err(runtime)?;
    let mut probs_gpu = device.alloc_zeros::<f64>(rows * states).map_err(runtime)?;
    let launch_config = LaunchConfig {
        grid_dim: (rows as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: (states * 2 * std::mem::size_of::<f64>()) as u32,
    };
    unsafe {
        kernel.pfic.clone().launch(
            launch_config,
            (
                &inputs_gpu,
                &angles_gpu,
                rows as i32,
                qubits as i32,
                &mut probs_gpu,
            ),
        )
    }
    .map_err(runtime)?;
    device.synchronize().map_err(runtime)?;
    let probs: Vec<f64> = device.dtoh_sync_copy(&probs_gpu).map_err(runtime)?;
    let mut features = Vec::with_capacity(rows);
    for row in 0..rows {
        let mut row_features = probs[row * states..(row + 1) * states].to_vec();
        walsh_hadamard(&mut row_features);
        features.push(row_features);
    }
    Ok(features)
}

/// Compute the full STTBM probability distribution on the GPU.
///
/// `cores`, `bonds`, and `n_sites` describe the MPS exactly as stored by
/// [`crate::sttbm::TensorTrainBornMachine`]. Each GPU thread contracts one of
/// the `2^n_sites` inputs, and the host normalizes the squared amplitudes.
///
/// Supports 1 to 22 sites and a maximum bond dimension of 32. Larger bond
/// dimensions must use the CPU path.
pub fn sttbm_distribution(
    cores: &[Vec<num_complex::Complex64>],
    bonds: &[usize],
    n_sites: usize,
) -> Result<Vec<f64>, GpuAiError> {
    if n_sites == 0 || n_sites > STTBM_MAX_SITES {
        return Err(GpuAiError::InvalidInput(format!(
            "STTBM GPU kernel supports 1 to {STTBM_MAX_SITES} sites, got {n_sites}"
        )));
    }
    if cores.len() != n_sites || bonds.len() != n_sites + 1 {
        return Err(GpuAiError::InvalidInput(
            "cores and bonds do not match the site count".to_owned(),
        ));
    }
    if bonds[0] != 1 || bonds[n_sites] != 1 {
        return Err(GpuAiError::InvalidInput(
            "the first and last bonds must be one".to_owned(),
        ));
    }
    if let Some(&bond) = bonds.iter().find(|&&bond| bond > STTBM_MAX_BOND) {
        return Err(GpuAiError::InvalidInput(format!(
            "STTBM GPU kernel supports bond dimensions up to {STTBM_MAX_BOND}, got {bond}"
        )));
    }
    let mut flat = Vec::new();
    let mut offsets = Vec::with_capacity(n_sites);
    let mut left_bonds = Vec::with_capacity(n_sites);
    let mut right_bonds = Vec::with_capacity(n_sites);
    for (site, core) in cores.iter().enumerate() {
        let left = bonds[site];
        let right = bonds[site + 1];
        if core.len() != left * 2 * right {
            return Err(GpuAiError::InvalidInput(format!(
                "core {site} has length {} but expected {}",
                core.len(),
                left * 2 * right
            )));
        }
        offsets.push((flat.len() / 2) as i32);
        left_bonds.push(left as i32);
        right_bonds.push(right as i32);
        for value in core {
            flat.push(value.re);
            flat.push(value.im);
        }
    }
    let states = 1usize << n_sites;
    let kernel = cached_kernels()?;
    let device = &kernel.device;
    let cores_gpu = device.htod_copy(flat).map_err(runtime)?;
    let offsets_gpu = device.htod_copy(offsets).map_err(runtime)?;
    let left_gpu = device.htod_copy(left_bonds).map_err(runtime)?;
    let right_gpu = device.htod_copy(right_bonds).map_err(runtime)?;
    let mut amplitudes_gpu = device.alloc_zeros::<f64>(states * 2).map_err(runtime)?;
    let launch_config = LaunchConfig {
        grid_dim: ((states as u32).div_ceil(128), 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        kernel.sttbm.clone().launch(
            launch_config,
            (
                &cores_gpu,
                &offsets_gpu,
                &left_gpu,
                &right_gpu,
                n_sites as i32,
                states as i32,
                &mut amplitudes_gpu,
            ),
        )
    }
    .map_err(runtime)?;
    device.synchronize().map_err(runtime)?;
    let amplitudes: Vec<f64> = device.dtoh_sync_copy(&amplitudes_gpu).map_err(runtime)?;
    let mut probabilities: Vec<f64> = amplitudes
        .chunks_exact(2)
        .map(|pair| pair[0] * pair[0] + pair[1] * pair[1])
        .collect();
    let norm: f64 = probabilities.iter().sum();
    if norm <= 0.0 || !norm.is_finite() {
        return Err(GpuAiError::Runtime(
            "STTBM state has zero norm on the GPU".to_owned(),
        ));
    }
    for probability in &mut probabilities {
        *probability /= norm;
    }
    Ok(probabilities)
}

/// Build the two-site local normal equation for one STTBM sweep update on the GPU.
///
/// The kernel enumerates every state with one thread, builds the left and right
/// environments and the two-site row vector, then reduces the outer products
/// into the `dimension x dimension` normal matrix and the `dimension` right-hand
/// side. Returns `(normal, rhs)` as complex entries. The host adds the ridge
/// term, solves the small system, and runs the SVD split on the CPU.
///
/// Supports 2 to 22 sites, bond dimensions up to 32, and a two-site tensor
/// dimension up to 256. Larger problems must use the CPU sweep path.
pub fn sttbm_local_system(
    cores: &[Vec<num_complex::Complex64>],
    bonds: &[usize],
    n_sites: usize,
    site: usize,
    targets: &[f64],
) -> Result<(Vec<num_complex::Complex64>, Vec<num_complex::Complex64>), GpuAiError> {
    if !(2..=STTBM_MAX_SITES).contains(&n_sites) {
        return Err(GpuAiError::InvalidInput(format!(
            "STTBM training GPU kernel supports 2 to {STTBM_MAX_SITES} sites, got {n_sites}"
        )));
    }
    if site + 1 >= n_sites {
        return Err(GpuAiError::InvalidInput(format!(
            "STTBM local update site {site} is out of range for {n_sites} sites"
        )));
    }
    if cores.len() != n_sites || bonds.len() != n_sites + 1 {
        return Err(GpuAiError::InvalidInput(
            "cores and bonds do not match the site count".to_owned(),
        ));
    }
    if bonds[0] != 1 || bonds[n_sites] != 1 {
        return Err(GpuAiError::InvalidInput(
            "the first and last bonds must be one".to_owned(),
        ));
    }
    if let Some(&bond) = bonds.iter().find(|&&bond| bond > STTBM_MAX_BOND) {
        return Err(GpuAiError::InvalidInput(format!(
            "STTBM GPU kernel supports bond dimensions up to {STTBM_MAX_BOND}, got {bond}"
        )));
    }
    let states = 1usize << n_sites;
    if targets.len() != states {
        return Err(GpuAiError::InvalidInput(format!(
            "STTBM targets have length {} but expected {states}",
            targets.len()
        )));
    }
    if targets.iter().any(|value| !value.is_finite()) {
        return Err(GpuAiError::InvalidInput(
            "STTBM targets must be finite".to_owned(),
        ));
    }
    let dimension = bonds[site] * 4 * bonds[site + 2];
    if dimension > STTBM_TRAIN_MAX_DIM {
        return Err(GpuAiError::InvalidInput(format!(
            "STTBM training GPU kernel supports two-site dimension up to {STTBM_TRAIN_MAX_DIM}, got {dimension}"
        )));
    }
    if states
        .checked_mul(dimension)
        .and_then(|entries| entries.checked_mul(16))
        .is_none_or(|bytes| bytes > STTBM_TRAIN_MAX_ROWS_BYTES)
    {
        return Err(GpuAiError::InvalidInput(
            "STTBM row buffer for the training GPU kernel is too large".to_owned(),
        ));
    }
    let mut flat = Vec::new();
    let mut offsets = Vec::with_capacity(n_sites);
    let mut left_bonds = Vec::with_capacity(n_sites);
    let mut right_bonds = Vec::with_capacity(n_sites);
    for (index, core) in cores.iter().enumerate() {
        let left = bonds[index];
        let right = bonds[index + 1];
        if core.len() != left * 2 * right {
            return Err(GpuAiError::InvalidInput(format!(
                "core {index} has length {} but expected {}",
                core.len(),
                left * 2 * right
            )));
        }
        offsets.push((flat.len() / 2) as i32);
        left_bonds.push(left as i32);
        right_bonds.push(right as i32);
        for value in core {
            flat.push(value.re);
            flat.push(value.im);
        }
    }
    let outputs = dimension * dimension + dimension;
    let kernel = cached_kernels()?;
    let device = &kernel.device;
    let cores_gpu = device.htod_copy(flat).map_err(runtime)?;
    let offsets_gpu = device.htod_copy(offsets).map_err(runtime)?;
    let left_gpu = device.htod_copy(left_bonds).map_err(runtime)?;
    let right_gpu = device.htod_copy(right_bonds).map_err(runtime)?;
    let targets_gpu = device.htod_copy(targets.to_vec()).map_err(runtime)?;
    let mut rows_gpu = device
        .alloc_zeros::<f64>(states * dimension * 2)
        .map_err(runtime)?;
    let mut out_gpu = device.alloc_zeros::<f64>(outputs * 2).map_err(runtime)?;
    let row_config = LaunchConfig {
        grid_dim: ((states as u32).div_ceil(128), 1, 1),
        block_dim: (128, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        kernel.sttbm_rows.clone().launch(
            row_config,
            (
                &cores_gpu,
                &offsets_gpu,
                &left_gpu,
                &right_gpu,
                n_sites as i32,
                site as i32,
                states as i32,
                dimension as i32,
                &mut rows_gpu,
            ),
        )
    }
    .map_err(runtime)?;
    let reduce_config = LaunchConfig {
        grid_dim: (outputs as u32, 1, 1),
        block_dim: (256, 1, 1),
        shared_mem_bytes: 0,
    };
    unsafe {
        kernel.sttbm_reduce.clone().launch(
            reduce_config,
            (
                &rows_gpu,
                &targets_gpu,
                states as i32,
                dimension as i32,
                &mut out_gpu,
            ),
        )
    }
    .map_err(runtime)?;
    device.synchronize().map_err(runtime)?;
    let out: Vec<f64> = device.dtoh_sync_copy(&out_gpu).map_err(runtime)?;
    let normal = out[..dimension * dimension * 2]
        .chunks_exact(2)
        .map(|pair| num_complex::Complex64::new(pair[0], pair[1]))
        .collect();
    let rhs = out[dimension * dimension * 2..]
        .chunks_exact(2)
        .map(|pair| num_complex::Complex64::new(pair[0], pair[1]))
        .collect();
    Ok((normal, rhs))
}

fn memcpy_htod<T>(slice: &CudaSlice<T>, src: &[T]) -> Result<(), GpuAiError>
where
    T: cudarc::driver::DeviceRepr,
{
    assert_eq!(slice.len(), src.len());
    let view = slice.slice(..);
    unsafe { cudarc::driver::result::memcpy_htod_sync(*view.device_ptr(), src) }.map_err(runtime)
}

/// Maximum bond at every cut for a given bond dimension and site count.
fn max_bonds(n_sites: usize, bond_dim: usize) -> Vec<usize> {
    (0..=n_sites)
        .map(|cut| {
            bond_dim
                .min(1usize << cut)
                .min(1usize << (n_sites - cut))
                .max(1)
        })
        .collect()
}

/// Device-resident training state for the STTBM sweep local updates.
///
/// The cores, the targets, and the bond layout stay in one set of device
/// buffers across all site updates and sweeps. Each [`Self::local_system`] call
/// runs a single kernel that builds each state's left and right environments,
/// forms the two-site row, and accumulates the local normal matrix and
/// right-hand side in shared memory, then merges block partials into the
/// output buffer. The host only updates the two changed cores and the bond
/// array after each SVD split and reads back the small local system.
///
/// Supports 2 to 22 sites, bond dimensions up to 32, and every reachable
/// two-site dimension up to 48 (for example bond dimension up to 3). Larger
/// configurations must use [`sttbm_local_system`] or the CPU sweep path.
pub struct GpuSttbmTrainer {
    kernel: &'static CachedKernels,
    cores: CudaSlice<f64>,
    offsets_gpu: CudaSlice<i32>,
    left_gpu: CudaSlice<i32>,
    right_gpu: CudaSlice<i32>,
    targets_gpu: CudaSlice<f64>,
    partials_gpu: CudaSlice<f64>,
    out_gpu: CudaSlice<f64>,
    offsets: Vec<usize>,
    max_bonds: Vec<usize>,
    bonds: Vec<usize>,
    n_sites: usize,
    states: usize,
}

impl GpuSttbmTrainer {
    /// Upload the cores, bonds, and targets for one STTBM fit.
    ///
    /// `bond_dim` is the fit's maximum bond dimension; the kernel layout is
    /// sized for the largest bond at every cut so cores never move between
    /// buffers.
    pub fn new(
        cores: &[Vec<num_complex::Complex64>],
        bonds: &[usize],
        n_sites: usize,
        bond_dim: usize,
        targets: &[f64],
    ) -> Result<Self, GpuAiError> {
        if !(2..=STTBM_MAX_SITES).contains(&n_sites) {
            return Err(GpuAiError::InvalidInput(format!(
                "STTBM training GPU kernel supports 2 to {STTBM_MAX_SITES} sites, got {n_sites}"
            )));
        }
        if bond_dim == 0 {
            return Err(GpuAiError::InvalidInput(
                "STTBM bond dimension must be positive".to_owned(),
            ));
        }
        if cores.len() != n_sites || bonds.len() != n_sites + 1 {
            return Err(GpuAiError::InvalidInput(
                "cores and bonds do not match the site count".to_owned(),
            ));
        }
        if bonds[0] != 1 || bonds[n_sites] != 1 {
            return Err(GpuAiError::InvalidInput(
                "the first and last bonds must be one".to_owned(),
            ));
        }
        if let Some(&bond) = bonds.iter().find(|&&bond| bond > STTBM_MAX_BOND) {
            return Err(GpuAiError::InvalidInput(format!(
                "STTBM GPU kernel supports bond dimensions up to {STTBM_MAX_BOND}, got {bond}"
            )));
        }
        let states = 1usize << n_sites;
        if targets.len() != states {
            return Err(GpuAiError::InvalidInput(format!(
                "STTBM targets have length {} but expected {states}",
                targets.len()
            )));
        }
        if targets.iter().any(|value| !value.is_finite()) {
            return Err(GpuAiError::InvalidInput(
                "STTBM targets must be finite".to_owned(),
            ));
        }
        let max_bonds = max_bonds(n_sites, bond_dim);
        let max_dim = (0..(n_sites - 1))
            .map(|site| max_bonds[site] * 4 * max_bonds[site + 2])
            .max()
            .unwrap_or(0);
        if max_dim > STTBM_NORMAL_MAX_DIM {
            return Err(GpuAiError::InvalidInput(format!(
                "STTBM resident training kernel supports two-site dimension up to {STTBM_NORMAL_MAX_DIM}, got {max_dim}"
            )));
        }
        let mut offsets = Vec::with_capacity(n_sites);
        let mut total = 0usize;
        for site in 0..n_sites {
            offsets.push(total);
            total += max_bonds[site] * 2 * max_bonds[site + 1];
        }
        let flat = pack_cores(cores, bonds, &offsets, &max_bonds, total)?;
        let kernel = cached_kernels()?;
        let device = &kernel.device;
        let cores_gpu = device.alloc_zeros::<f64>(total * 2).map_err(runtime)?;
        memcpy_htod(&cores_gpu, &flat)?;
        let offsets_gpu = device.alloc_zeros::<i32>(n_sites).map_err(runtime)?;
        let flat_offsets: Vec<i32> = offsets.iter().map(|&value| value as i32).collect();
        memcpy_htod(&offsets_gpu, &flat_offsets)?;
        let (left, right) = bond_arrays(bonds);
        let left_gpu = device.alloc_zeros::<i32>(n_sites).map_err(runtime)?;
        memcpy_htod(&left_gpu, &left)?;
        let right_gpu = device.alloc_zeros::<i32>(n_sites).map_err(runtime)?;
        memcpy_htod(&right_gpu, &right)?;
        let targets_gpu = device.htod_copy(targets.to_vec()).map_err(runtime)?;
        let max_outputs = max_dim * max_dim + max_dim;
        let out_gpu = device
            .alloc_zeros::<f64>(max_outputs * 2)
            .map_err(runtime)?;
        let max_partials = (0..(n_sites - 1))
            .map(|site| {
                let dim = max_bonds[site] * 4 * max_bonds[site + 2];
                let block = normal_block_size(dim);
                states.div_ceil(block) * (dim * dim + dim)
            })
            .max()
            .unwrap_or(0);
        if max_partials
            .checked_mul(16)
            .is_none_or(|bytes| bytes > STTBM_TRAIN_MAX_ROWS_BYTES)
        {
            return Err(GpuAiError::InvalidInput(
                "STTBM partial buffer for the resident training GPU kernel is too large".to_owned(),
            ));
        }
        let partials_gpu = device
            .alloc_zeros::<f64>(max_partials * 2)
            .map_err(runtime)?;
        Ok(Self {
            kernel,
            cores: cores_gpu,
            offsets_gpu,
            left_gpu,
            right_gpu,
            targets_gpu,
            partials_gpu,
            out_gpu,
            offsets,
            max_bonds,
            bonds: bonds.to_vec(),
            n_sites,
            states,
        })
    }

    /// Number of sites in the resident model.
    pub fn n_sites(&self) -> usize {
        self.n_sites
    }

    /// Number of binary states (`2^n_sites`) in the resident targets.
    pub fn states(&self) -> usize {
        self.states
    }

    /// Replace the resident bond array after an SVD split.
    pub fn set_bonds(&mut self, bonds: &[usize]) -> Result<(), GpuAiError> {
        if bonds.len() != self.n_sites + 1 {
            return Err(GpuAiError::InvalidInput(
                "bonds do not match the site count".to_owned(),
            ));
        }
        if bonds[0] != 1 || bonds[self.n_sites] != 1 {
            return Err(GpuAiError::InvalidInput(
                "the first and last bonds must be one".to_owned(),
            ));
        }
        for site in 0..self.n_sites {
            if bonds[site] > self.max_bonds[site] || bonds[site + 1] > self.max_bonds[site + 1] {
                return Err(GpuAiError::InvalidInput(
                    "bond dimension exceeds the resident layout".to_owned(),
                ));
            }
        }
        let (left, right) = bond_arrays(bonds);
        memcpy_htod(&self.left_gpu, &left)?;
        memcpy_htod(&self.right_gpu, &right)?;
        self.bonds = bonds.to_vec();
        Ok(())
    }

    /// Replace one resident core at its fixed layout offset.
    pub fn set_core(
        &mut self,
        site: usize,
        core: &[num_complex::Complex64],
    ) -> Result<(), GpuAiError> {
        if site >= self.n_sites {
            return Err(GpuAiError::InvalidInput(format!(
                "STTBM core site {site} is out of range for {} sites",
                self.n_sites
            )));
        }
        let expected = self.bonds[site] * 2 * self.bonds[site + 1];
        if core.len() != expected {
            return Err(GpuAiError::InvalidInput(format!(
                "core {site} has length {} but expected {expected}",
                core.len()
            )));
        }
        let capacity = self.max_bonds[site] * 2 * self.max_bonds[site + 1];
        if core.len() > capacity {
            return Err(GpuAiError::InvalidInput(
                "core does not fit the resident layout".to_owned(),
            ));
        }
        let mut flat = Vec::with_capacity(core.len() * 8 + capacity * 2);
        for value in core {
            flat.push(value.re);
            flat.push(value.im);
        }
        flat.resize(capacity * 2, 0.0);
        let start = self.offsets[site] * 2;
        let view = self.cores.slice(start..start + capacity * 2);
        unsafe { cudarc::driver::result::memcpy_htod_sync(*view.device_ptr(), &flat) }
            .map_err(runtime)
    }

    /// Replace every resident core and the bond array, for example after a
    /// host normalization that scaled all cores.
    pub fn set_cores(
        &mut self,
        cores: &[Vec<num_complex::Complex64>],
        bonds: &[usize],
    ) -> Result<(), GpuAiError> {
        if cores.len() != self.n_sites || bonds.len() != self.n_sites + 1 {
            return Err(GpuAiError::InvalidInput(
                "cores and bonds do not match the site count".to_owned(),
            ));
        }
        let total: usize = (0..self.n_sites)
            .map(|site| self.max_bonds[site] * 2 * self.max_bonds[site + 1])
            .sum();
        let flat = pack_cores(cores, bonds, &self.offsets, &self.max_bonds, total)?;
        memcpy_htod(&self.cores, &flat)?;
        self.set_bonds(bonds)
    }

    /// Build the local normal equations for the sweep update at `site`.
    ///
    /// Uses the resident cores, bonds, and targets. One kernel keeps each
    /// block's state rows in shared memory and forms the block's normal matrix
    /// and right-hand side there; a small second kernel sums the block partials.
    /// The full per-state row buffer is never written to device memory.
    pub fn local_system(
        &mut self,
        site: usize,
    ) -> Result<(Vec<num_complex::Complex64>, Vec<num_complex::Complex64>), GpuAiError> {
        if site + 1 >= self.n_sites {
            return Err(GpuAiError::InvalidInput(format!(
                "STTBM local update site {site} is out of range for {} sites",
                self.n_sites
            )));
        }
        let dimension = self.bonds[site] * 4 * self.bonds[site + 2];
        if dimension > STTBM_NORMAL_MAX_DIM {
            return Err(GpuAiError::InvalidInput(format!(
                "STTBM resident training kernel supports two-site dimension up to {STTBM_NORMAL_MAX_DIM}, got {dimension}"
            )));
        }
        let outputs = dimension * dimension + dimension;
        let block = normal_block_size(dimension);
        let blocks = self.states.div_ceil(block);
        if blocks * outputs * 2 > self.partials_gpu.len() {
            return Err(GpuAiError::InvalidInput(
                "STTBM partial buffer is smaller than the requested system".to_owned(),
            ));
        }
        let device = &self.kernel.device;
        let row_config = LaunchConfig {
            grid_dim: (blocks as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block * dimension * 16) as u32,
        };
        unsafe {
            self.kernel.sttbm_normal.clone().launch(
                row_config,
                (
                    &self.cores,
                    &self.offsets_gpu,
                    &self.left_gpu,
                    &self.right_gpu,
                    self.n_sites as i32,
                    site as i32,
                    self.states as i32,
                    dimension as i32,
                    &self.targets_gpu,
                    &mut self.partials_gpu,
                ),
            )
        }
        .map_err(runtime)?;
        let reduce_config = LaunchConfig {
            grid_dim: (outputs as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe {
            self.kernel.sttbm_reduce_blocks.clone().launch(
                reduce_config,
                (
                    &self.partials_gpu,
                    blocks as i32,
                    outputs as i32,
                    &mut self.out_gpu,
                ),
            )
        }
        .map_err(runtime)?;
        device.synchronize().map_err(runtime)?;
        let out: Vec<f64> = device
            .dtoh_sync_copy(&self.out_gpu.slice(..outputs * 2))
            .map_err(runtime)?;
        let normal = out[..dimension * dimension * 2]
            .chunks_exact(2)
            .map(|pair| num_complex::Complex64::new(pair[0], pair[1]))
            .collect();
        let rhs = out[dimension * dimension * 2..]
            .chunks_exact(2)
            .map(|pair| num_complex::Complex64::new(pair[0], pair[1]))
            .collect();
        Ok((normal, rhs))
    }
}

fn bond_arrays(bonds: &[usize]) -> (Vec<i32>, Vec<i32>) {
    let n_sites = bonds.len() - 1;
    let mut left = Vec::with_capacity(n_sites);
    let mut right = Vec::with_capacity(n_sites);
    for site in 0..n_sites {
        left.push(bonds[site] as i32);
        right.push(bonds[site + 1] as i32);
    }
    (left, right)
}

fn pack_cores(
    cores: &[Vec<num_complex::Complex64>],
    bonds: &[usize],
    offsets: &[usize],
    max_bonds: &[usize],
    total: usize,
) -> Result<Vec<f64>, GpuAiError> {
    let mut flat = vec![0.0f64; total * 2];
    for (site, core) in cores.iter().enumerate() {
        let expected = bonds[site] * 2 * bonds[site + 1];
        if core.len() != expected {
            return Err(GpuAiError::InvalidInput(format!(
                "core {site} has length {} but expected {expected}",
                core.len()
            )));
        }
        if bonds[site] > max_bonds[site] || bonds[site + 1] > max_bonds[site + 1] {
            return Err(GpuAiError::InvalidInput(
                "bond dimension exceeds the resident layout".to_owned(),
            ));
        }
        let base = offsets[site] * 2;
        for (index, value) in core.iter().enumerate() {
            flat[base + index * 2] = value.re;
            flat[base + index * 2 + 1] = value.im;
        }
    }
    Ok(flat)
}

/// Device-resident shot trajectories for the MFEL learner.
///
/// The trajectories stay on the GPU across time steps. [`Self::step`] runs the
/// whole step in one kernel launch, so the host only sends a small parameter
/// block and reads back the measured bits.
pub struct GpuMfelStates {
    kernel: &'static CachedKernels,
    states: CudaSlice<f64>,
    params: CudaSlice<f64>,
    bits: CudaSlice<f64>,
    shots: usize,
    qubits: usize,
    layers: usize,
}

impl GpuMfelStates {
    /// Upload shot state vectors to the GPU.
    ///
    /// `states` must be non-empty, all with `qubits` qubits, and `qubits` must
    /// be between 1 and 10.
    pub fn new(qubits: usize, layers: usize, states: &[StateVector]) -> Result<Self, GpuAiError> {
        if states.is_empty() {
            return Err(GpuAiError::InvalidInput(
                "at least one MFEL shot state is required".to_owned(),
            ));
        }
        if !(1..=10).contains(&qubits) {
            return Err(GpuAiError::InvalidInput(format!(
                "MFEL GPU kernel supports 1 to 10 qubits, got {qubits}"
            )));
        }
        if layers == 0 {
            return Err(GpuAiError::InvalidInput(
                "MFEL needs at least one layer".to_owned(),
            ));
        }
        let dimension = 1usize << qubits;
        let shots = states.len();
        if shots.checked_mul(dimension).is_none_or(|v| v > (1 << 22)) {
            return Err(GpuAiError::InvalidInput(
                "MFEL shots times state size is too large".to_owned(),
            ));
        }
        let mut flat = Vec::with_capacity(shots * dimension * 2);
        for state in states {
            if state.qubits() != qubits || state.amplitudes().len() != dimension {
                return Err(GpuAiError::InvalidInput(
                    "all MFEL shot states must match the qubit count".to_owned(),
                ));
            }
            for amplitude in state.amplitudes() {
                flat.push(amplitude.re);
                flat.push(amplitude.im);
            }
        }
        let params = shots * qubits + qubits * qubits + qubits + qubits * layers;
        let kernel = cached_kernels()?;
        let device = &kernel.device;
        let states_gpu = device.htod_copy(flat).map_err(runtime)?;
        let params_gpu = device.alloc_zeros::<f64>(params).map_err(runtime)?;
        let bits_gpu = device.alloc_zeros::<f64>(shots * qubits).map_err(runtime)?;
        Ok(Self {
            kernel,
            states: states_gpu,
            params: params_gpu,
            bits: bits_gpu,
            shots,
            qubits,
            layers,
        })
    }

    /// Number of shot trajectories kept on the GPU.
    pub fn shots(&self) -> usize {
        self.shots
    }

    /// Advance every shot trajectory by one time step on the GPU.
    ///
    /// `angles` has `layers * qubits` entries, `input_weights` has `qubits`
    /// entries, and `feedback_gains` is indexed `[target * qubits + source]`.
    /// The random generator supplies one uniform per shot and qubit for the
    /// measurement outcomes. Returns `[1, mean measured bit 0, ...]`.
    pub fn step(
        &mut self,
        input: f64,
        input_scale: f64,
        angles: &[f64],
        input_weights: &[f64],
        feedback_gains: &[f64],
        rng: &mut SmallRng,
    ) -> Result<Vec<f64>, GpuAiError> {
        if !input.is_finite() || !input_scale.is_finite() {
            return Err(GpuAiError::InvalidInput(
                "MFEL input and input scale must be finite".to_owned(),
            ));
        }
        let qubits = self.qubits;
        let shots = self.shots;
        if angles.len() != self.layers * qubits
            || input_weights.len() != qubits
            || feedback_gains.len() != qubits * qubits
        {
            return Err(GpuAiError::InvalidInput(
                "MFEL parameter lengths do not match the register".to_owned(),
            ));
        }
        let mut packed = Vec::with_capacity(self.params.len());
        for _ in 0..shots * qubits {
            packed.push(rng.next_f64());
        }
        packed.extend_from_slice(feedback_gains);
        packed.extend_from_slice(input_weights);
        packed.extend_from_slice(angles);
        let device = &self.kernel.device;
        device
            .htod_copy_into(packed, &mut self.params)
            .map_err(runtime)?;
        let launch_config = LaunchConfig {
            grid_dim: (shots as u32, 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: ((1usize << qubits) * 2 * std::mem::size_of::<f64>()) as u32,
        };
        unsafe {
            self.kernel.mfel.clone().launch(
                launch_config,
                (
                    &mut self.states,
                    shots as i32,
                    qubits as i32,
                    self.layers as i32,
                    input,
                    input_scale,
                    &self.params,
                    &mut self.bits,
                ),
            )
        }
        .map_err(runtime)?;
        device.synchronize().map_err(runtime)?;
        let bits: Vec<f64> = device.dtoh_sync_copy(&self.bits).map_err(runtime)?;
        let mut features = vec![0.0f64; qubits + 1];
        features[0] = 1.0;
        for shot in 0..shots {
            for (qubit, slot) in features.iter_mut().enumerate().skip(1) {
                *slot += bits[shot * qubits + (qubit - 1)] / shots as f64;
            }
        }
        Ok(features)
    }
}
