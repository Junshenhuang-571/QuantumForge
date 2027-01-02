# Quantum-AI frameworks on GPU and faster CPU paths

Artifact: [`docs/artifacts/quantum-ai-gpu-benchmark.json`](artifacts/quantum-ai-gpu-benchmark.json)
· Generator: `examples/bench_quantum_ai_gpu.rs` · GPU kernels:
[`src/gpu_ai.rs`](../src/gpu_ai.rs) · Design:
[`docs/research/trainable-quantum-ai-frameworks.md`](research/trainable-quantum-ai-frameworks.md)

This page records three things: the GPU kernels for the three implemented
quantum-AI frameworks, the CPU algorithm changes that made the same frameworks
faster, and the cases where the GPU still loses. Every result is simulated on
classical hardware. No speedup here is evidence of quantum advantage.

## Reproduce

```bash
cargo run --release --features gpu --example bench_quantum_ai_gpu -- docs/artifacts/quantum-ai-gpu-benchmark.json
```

CPU-only paths and tests still work with default features. The GPU tests need
the `gpu` feature and an NVIDIA driver:

```bash
cargo test --features gpu --test gpu_ai
```

## What runs on the GPU

`src/gpu_ai.rs` compiles CUDA kernels at runtime with NVRTC, the same pattern as
`gpu_optimizer`. Each framework has one kernel that matches its CPU semantics:

- **PFIC** (`gpu_ai::pfic_parity_features`, `ParityFourierClassifier::fit_with_masks_gpu`,
  `decision_functions_gpu`): one thread block per input row simulates the fixed
  Hadamard, input-phase, CNOT-ladder, phase-layer, Hadamard circuit in shared
  memory. The host applies the Walsh-Hadamard transform and the regularized
  linear solve.
- **STTBM** (`gpu_ai::sttbm_distribution`, `sttbm_local_system`,
  `TensorTrainBornMachine::fit_gpu`, `distribution_gpu`,
  `mean_negative_log_likelihood_gpu`): one GPU thread per input state contracts
  the MPS to an amplitude; the host normalizes the squared amplitudes. For
  training, `fit_gpu` keeps the cores and targets resident on the device in
  `GpuSttbmTrainer` for the whole fit. Each sweep local update runs one row
  kernel: one thread per state builds the left and right environments and the
  two-site row, keeps the block's rows in shared memory, and forms the block's
  local normal matrix and right-hand side there. A small second kernel sums the
  block partials. The full per-state row buffer is never written to device
  memory. The host only updates the two changed cores and the bond array after
  each SVD split and reads back the small local system. The ridge solve and SVD
  split stay on the host because the local system is small.
- **MFEL** (`gpu_ai::GpuMfelStates`, `MeasurementFeedbackEchoLearner::gpu_engine`,
  `step_gpu`, `train_gpu`, `predict_series_gpu`): shot states stay on the device
  across time steps. One kernel launch runs a full step, one thread block per
  shot: input rotations, fixed layers, measurement, collapse, feedback
  rotations, and measured-bit features. Only the parameter block and measured
  bits cross the host-device bus per step.

The CPU modules keep their existing API. The GPU methods are additive and exist
only with the `gpu` feature.

## Faster CPU algorithms

The original CPU prototypes built circuits and cloned state vectors per gate or
per shot. Three changes removed that overhead without changing model
definitions or scores:

- `StateVector::apply` now updates amplitude pairs in place instead of cloning
  the full state for every gate; CNOT, CZ, and SWAP use one linear scan instead
  of per-call free-qubit index tables. This helps every simulator user, not
  only the AI frameworks.
- MFEL `step` applies gates directly to each shot state in place. It no longer
  builds a `Circuit` and clones a state for every shot.
- STTBM keeps the same math but writes it as a sweep-local algorithm: amplitudes
  grow one site at a time in `O(2^n chi^2)`, normalization uses a transfer-matrix
  contraction in `O(n chi^4)`, `probability` contracts a single input in
  `O(n chi^4)`, and each local update builds the left and right environments
  for every prefix and suffix once instead of recomputing them for every state.

Measured effect on the same benchmarks (median wall time of 5 runs, same held-out
scores):

| Framework | Before (ms) | After (ms) | Speedup | Held-out score |
| --- | ---: | ---: | ---: | ---: |
| PFIC | 17.4352 | 0.1838 | ~95x | accuracy 1.0000 |
| STTBM | 11.0647 | 1.1031 | ~10x | NLL 2.8201 |
| MFEL | 894.6976 | 6.5586 | ~136x | RMSE 0.016531 |

The classical baselines still win. PFIC is now about 9 times slower than the
classical parity ridge (0.0199 ms). STTBM is about 26 times slower than the
classical bigram (0.0422 ms). MFEL is about 19 times slower than the classical
echo-state network (0.3508 ms) and still more accurate only than the train-mean
baseline.

## GPU versus CPU measured results

Small benchmark sizes, same data and held-out scores as the CPU reports. Wall
time is the median of 5 runs and includes training and held-out scoring.

| Framework | Path | Parameters | Held-out score | Wall time (ms) |
| --- | --- | ---: | ---: | ---: |
| MFEL | CPU | 21 | RMSE 0.0165 | 6.3093 |
| MFEL | GPU | 21 | RMSE 0.0165 | 65.8068 |
| PFIC | CPU | 16 | accuracy 1.0000 | 0.1862 |
| PFIC | GPU | 16 | accuracy 1.0000 | 0.5791 |
| STTBM | CPU | 112 | NLL 2.8201 | 1.0439 |
| STTBM | GPU | 112 | NLL 2.8201 | 26.5827 |

At these sizes the GPU is **slower** than the optimized CPU path. The workloads
are too small to fill the device, and one kernel launch plus transfers costs
more than the CPU work.

The scaling rows show where the GPU starts to win:

| Framework | Larger workload | CPU (ms) | GPU (ms) | Result |
| --- | --- | ---: | ---: | ---: |
| PFIC | 10 qubits, 512 train + 512 test rows, fit+score | 59.3957 | 17.0034 | GPU ~3.5x faster, both 1.0000 accuracy |
| MFEL | 8 qubits, 64 shots, 200 train + 100 test steps | 312.7118 | 68.6573 | GPU ~4.6x faster, both RMSE 0.0155 |

STTBM training now beats the CPU at larger sizes. The table below times the
full fit plus held-out scoring for the same ring task, bond dimension 2, 2
sweeps, 512 training samples, and 512 held-out samples. Both paths reach the
same held-out NLL at every size.

| Sites | CPU fit+score (ms) | GPU fit+score (ms) | Held-out NLL (both) | Result |
| ---: | ---: | ---: | ---: | --- |
| 8 | 0.3507 | 9.2172 | 2.9161 | CPU ~26x faster |
| 12 | 6.0219 | 14.7451 | 4.7342 | CPU ~2.4x faster |
| 14 | 28.3562 | 28.6224 | 8.0677 | about equal |
| 16 | 131.7147 | 77.8216 | 9.6158 | GPU ~1.7x faster |
| 18 | 748.0235 | 284.0576 | 11.6586 | GPU ~2.6x faster |
| 20 | 4563.3533 | 1244.9602 | 13.2980 | GPU ~3.7x faster |

The crossover is between 14 and 16 sites. At small sizes each local update
still needs kernel launches and a host round trip for the small solve and SVD,
and 2 sweeps over 8 sites is only 28 updates. Keeping the cores and targets
resident on the device and forming the normal matrix inside the row kernel
removed the large intermediate row buffer and its redundant reads. That made
the GPU faster from 16 sites up. Both paths still scale exponentially with the
number of sites, and the classical bigram baseline is much faster at the small
benchmark size.

## Limits

1. **Simulation only.** All speedups compare classical CPU and GPU simulation
   of the same model. They do not compare against quantum hardware.
2. **Launch and transfer overhead.** A CUDA launch costs on the order of
   10 microseconds. PFIC needs one launch per fit/predict batch, STTBM one per
   distribution, and MFEL one per time step. STTBM training needs two launches
   per local update (the row kernel and a small block-partial sum) plus a host
   round trip, so small states lose to the CPU.
3. **Size caps in the GPU kernels.** PFIC uses shared memory and supports up
   to 11 qubits (`2^11 * 16 = 32 KiB` per block). MFEL stores each shot state in
   shared memory and supports up to 10 qubits. STTBM keeps per-thread
   environment vectors and supports bond dimensions up to 32 and up to 22
   sites. The STTBM training kernels cap the two-site tensor dimension at 256
  for the row-buffer path and 48 for the resident shared-memory path (bond
  dimension up to 3), and cap intermediate device buffers at 512 MiB. Larger
  inputs must use the CPU path.
4. **What stays on the host.** PFIC's linear solve, MFEL's readout RLS and
   feedback-gain updates, and STTBM's small ridge solve and SVD split stay on
   the CPU. Only the state, sweep-equation, and shot parts run on the GPU.
5. **Exponential state cost.** PFIC and STTBM cost grows with `2^n` inputs;
   MFEL costs `shots * 2^n` amplitudes per time step. The GPU raises the
   constant, not the exponent.
6. **Model limits still apply.** PFIC's fixed circuit computes parity features
   that a classical parity model gets exactly and faster. STTBM's local update
   fits square-root smoothed probabilities, not NLL, and the bond dimension
   caps expressivity. MFEL collapses every qubit each step, so coherence does
   not carry memory; shot noise limits feature precision, and the feedback
   update is a heuristic eligibility trace, not an exact gradient.
7. **Baselines still win at these sizes.** On the tested tasks the classical
   parity ridge, bigram, and echo-state baselines reach equal or better
   held-out scores faster than any quantum-simulation path, CPU or GPU.

## How to maximize each advantage

- **PFIC:** its real advantage is on hardware where one fixed circuit evaluates
  each input, and on batched inference where rows run in parallel. In simulation
  the host linear solve is already small; the remaining GPU cost is the circuit
  batch, so more rows and wider inputs amortize the single launch. Its masks can
  stay sparse, which lowers parameter count without changing the circuit.
- **STTBM:** the natural GPU win is scoring and sampling at many sites with a
  small bond dimension, where one thread per state does equal work. The resident
  GPU sweep trainer wins on full fit plus scoring from 16 sites up at bond
  dimension 2. Larger bond dimensions use the row-buffer path or the CPU path.
  Keeping the local solve and SVD split on device is the next gain for medium
  sizes.
- **MFEL:** the GPU wins when shots and steps are large, because one launch runs
  every shot in parallel and states stay resident across steps. The next gains
  are to keep feedback gains and readout updates on device and to batch several
  time steps when the feedback path allows it. At small shot counts the CPU fast
  path is the right choice.
- **All three:** keep the fast CPU path as the default and fall back to the GPU
  only for large batches, so small experiments stay low-latency.
