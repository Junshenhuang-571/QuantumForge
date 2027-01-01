# GPU Acceleration

## Feature Flags

| Flag | Backend | Use Case | Compiled in CI |
|------|---------|----------|----------------|
| `--features gpu` | cudarc (CUDA 12) | Sparse Lanczos, batched circuits, GPU optimizer | **no** |
| `--features cuda` | Native CUDA driver | Batched circuit execution | **no** |

**Neither CUDA feature is covered by CI.** cudarc's build script probes for
`include/cuda.h` at build time, so `--features gpu` needs the toolkit headers
even though it loads the driver dynamically at runtime; `cuda` additionally
links `libcuda`. A broken build of either would not be caught by any push or
PR, and a local `CUDA_PATH` makes it compile on a developer machine while CI
fails. Compile both locally before relying on them:

```bash
cargo check --features gpu
cargo check --features cuda   # needs a CUDA toolkit and a driver
```

The non-CUDA paths are unaffected: everything else in the crate builds and is
tested without a GPU.

## GPU Paths

### 1. Sparse Lanczos (DMRG)
- Generic for any `SparseOperator`/`PauliSum`
- Works with 2D/3D spin models
- VRAM-scaled qubit limit (no hard cap)
- Automatic GPU detection

### 2. Batched Circuit Execution
- `run_circuit_batch()` — 13x speedup at 20 qubits
- Batch of 32, depth 20: CPU 29.2s vs GPU 2.2s

### 3. GPU QNN Training
- `qnn ... gpu` command in REPL
- Batched Ry rotations on CUDA

### 4. Circuit Optimization
- With the `gpu` feature, `optimizer::optimize_circuit` runs the GPU
  commutation-cancellation pass automatically after its CPU passes when both
  `commute_gates` and `cancel_inverses` are enabled. If the GPU pass cannot
  run, the CPU result is kept. When the feature is off, the CPU path is
  unchanged.
- `gpu_optimizer::optimize_circuit_gpu(&mut circuit, &OptimizeConfig::all())` runs
  the same pipeline but reports GPU errors and returns the extra GPU statistics
  (`gpu_cancellations`, `gpu_rounds`).
- One CUDA thread per operation looks ahead in a bounded window for an inverse
  partner that the operation can commute past. The host keeps a non-overlapping
  set of pairs and removes both operations of each pair.
- Measurements, channels, classical conditions, and isometries are barriers.
- Requires the `gpu` feature and is not covered by CI; verify it locally with
  `cargo test --features gpu --test gpu_optimizer`.

## VRAM Scaling

```rust
// Detect GPU VRAM
let vram_mb = detect_gpu_vram_mb();
let max_qubits = max_qubits_for_vram(vram_mb);
```

No hardcoded qubit caps — scales with available VRAM.

## CPU Scaling

```rust
// CPU sparse Lanczos scales with RAM
let max_qubits = cpu_max_qubits_sparse(); // 50% of RAM
```

## Building with GPU

```bash
# NVIDIA (cudarc)
cargo build --features gpu

# Native CUDA driver
cargo build --features cuda

# Both
cargo build --features "gpu cuda"
```

## Benchmarking

```bash
cargo run --example gpu_bench --features gpu
```
