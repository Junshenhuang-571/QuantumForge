# Trainable quantum-AI framework designs

**Status:** PFIC is implemented in `src/pfic.rs` and benchmarked in
[`docs/quantum-ai-benchmark.md`](../quantum-ai-benchmark.md). MFEL is
implemented in `src/mfel.rs` and benchmarked in
[`docs/mfel-benchmark.md`](../mfel-benchmark.md). STTBM is implemented in
`src/sttbm.rs` and benchmarked in
[`docs/sttbm-benchmark.md`](../sttbm-benchmark.md). GPU kernels for all three
and the faster CPU paths, limits, and measured crossovers are in
[`docs/quantum-ai-gpu.md`](../quantum-ai-gpu.md). SSAM remains a design note
only.

This note designs four trainable frameworks that are **not** quantum copies of
classical neural-network layers. None of them is faster than a classical
baseline yet: the speedups below are hypotheses with a measurement contract.
Every circuit in this crate is simulated on classical hardware, so a faster
run on the simulator is not evidence of quantum advantage.

A design is counted as faster only if it reaches the same held-out accuracy or
loss on the same data and hardware, with lower wall-clock training time, fewer
passes over the data, or fewer shots. Report all three; do not report a
simulated speedup as a quantum-hardware speedup.

## Shared rules for every design

1. Fix dataset, train/test split, seed, shot budget, and regularization.
2. Run a classical baseline with the same input features and tuning budget.
3. Record wall time, passes over the data, parameter count, peak memory, and
   held-out metric. Publish negative results in the same table.
4. Keep the quantum simulation cost explicit. A dense state on `n` qubits
   needs `2^n` amplitudes; a tensor-network or reservoir path needs its bond
   dimension or qubit count.

## 1. Parity-Fourier Interference Classifier (PFIC)

**What it trains.** A fixed shallow interference circuit with a parity network
(CNOT ladder) and Hadamard readout layers. Input features enter as diagonal
phases. A trainable vector `c` holds one coefficient per parity term; it shifts
those phases and sets the readout parity. The circuit topology is not trained.

**Training rule.** After a Walsh-Hadamard transform over the measured output
bits, the class score is linear in a lifted parity-feature vector. Fit `c` with
one regularized linear solve, then optionally take two Gauss-Newton steps in
phase space to absorb the finite-angle nonlinearity. There is no backprop and
no layer-by-layer gradient descent through the circuit.

**Why it is not a classical network in quantum form.** The learned object is a
sparse parity spectrum, not a stack of weight matrices and nonlinear
activations. Inference is one fixed circuit whose gates do not depend on the
label; only the phase polynomial is fitted.

**Speed hypothesis and baseline.** Training cost is one linear solve plus a
small number of refinement steps, so wall time to a target test accuracy may
be lower than SGD on random Fourier features or an MLP of similar width.
Compare against random Fourier features plus logistic regression and a small
MLP, and against a classical parity-feature ridge baseline. Report test
accuracy against wall-clock training time and number of passes over the data.
The first benchmark is in `docs/quantum-ai-benchmark.md`; the classical
parity-feature ridge baseline matches accuracy and is much faster.

**Risk.** Parity features are periodic and can underfit raw continuous inputs.
The dense simulation cost doubles with each added feature qubit.

## 2. Measurement-Feedback Echo Learner (MFEL)

**What it trains.** A fixed entangled register is driven by the input stream.
Selected qubits are measured during the run, and the classical outcomes drive
conditional rotations on other qubits through trainable feedback gains. A
linear readout maps measured features to the target. Only feedback gains and
readout weights are trainable; the quantum gates are fixed.

**Training rule.** Use online recursive least squares (or ridge updates) with
an eligibility trace over measured bit features. Each time step gives one
parameter update from one pass over the series. No parameter-shift gradients
and no backprop through the quantum state are used. It is related to the fixed
reservoir in `qrc`, with the measurement feedback made trainable.

**Why it is not a classical network in quantum form.** The learning signal is
a stream of measurement outcomes coupled back into the quantum dynamics.
Credit assignment is a closed-form linear update over measurement history, not
gradient descent on a layered model.

**Speed hypothesis and baseline.** One-pass online training with `p` feedback
and readout parameters costs `O(p^2)` per step, which can beat multi-epoch
backprop on a recurrent baseline when the series is long. Compare against an
echo-state network, a GRU, and the fixed `qrc` reservoir with ridge readout.
Report RMSE or accuracy against training wall time, memory, and shots.

**Risk.** Shot noise and feedback latency limit accuracy. Classical simulation
still costs `2^n` amplitudes per step.

**First benchmark.** `src/mfel.rs` implements the register, measurement
feedback through eligibility-trace gain updates, and an online RLS readout.
The artifact is `docs/artifacts/mfel-benchmark.json` and the report is
`docs/mfel-benchmark.md`. The classical echo-state network wins clearly on both
held-out RMSE and wall time, so the speed result is negative. The fixed `qrc`
reservoir with offline ridge readout is also worse than the train-mean
baseline on this task.

## 3. Spectrum-Shaped Associative Memory (SSAM)

**What it trains.** A few-body Pauli Hamiltonian `H(w) = sum_k w_k P_k` on `n`
qubits. Each stored pattern is associated with a target energy. Training
chooses the coupling vector `w`, whose size is the number of Hamiltonian terms,
not the number of patterns times a network width.

**Training rule.** Treat training as an inverse eigenvalue problem: adjust `w`
with a few least-squares updates so each stored product state becomes a local
ground state with a chosen gap. Each update uses eigenvector expectations from
exact diagonalization for small `n` or an MPS/DMRG solve for larger `n`. Recall
is one adiabatic or imaginary-time relaxation from a query state. There is no
circuit ansatz gradient descent.

**Why it is not a classical network in quantum form.** Stored items are energy
landscapes of a physical Hamiltonian, and recall is relaxation in that
landscape. The trained objects are spectral properties, not neuron weights.

**Speed hypothesis and baseline.** The number of trainable coefficients grows
with Hamiltonian locality rather than network width, so a small number of
eigen-solves may replace many training epochs. Compare against a Hopfield
network, a modern Hopfield model, and an RBM on recall accuracy under bit-flip
noise. Report recall accuracy against training wall time and capacity.

**Risk.** Finding a ground state or maintaining a gap can fail for dense
patterns. Exact diagonalization grows exponentially; MPS is approximate and
bond-dimension limited.

## 4. Sweep-Trained Tensor-Train Born Machine (STTBM)

**What it trains.** A matrix product state `MPS_theta` defines a distribution
`p(x) = |MPS_theta(x)|^2` over binary inputs. The trainable parameters are the
local core tensors; the bond dimension `chi` bounds capacity.

**Training rule.** Use local DMRG-style two-site sweeps. Contract the left and
right environments, solve a local linear least-squares or power problem for
the two-site tensor that reduces negative log-likelihood (or matches observed
moments), split it with SVD, and truncate back to `chi`. Canonicalization keeps
each update local. There is no gradient tape, no Adam state, and no minibatch
backprop.

**Why it is not a classical network in quantum form.** The model is a
low-entanglement tensor network with exact environment contractions and gauge
canonicalization. Training is local linear algebra followed by truncation, not
layered backprop.

**Speed hypothesis and baseline.** Each sweep costs `O(n chi^3)` deterministically
and memory is `O(n chi^2)`, so a few sweeps can be faster in wall time than
many epochs of stochastic training on a similarly sized RBM or MLP. Compare
against an RBM, a small MLP, and an n-gram model on binary tabular data. Report
held-out log-likelihood against wall-clock training time.

**Risk.** Bond dimension caps expressivity; highly entropic distributions need
large `chi` and lose the cost benefit.

**First benchmark.** `src/sttbm.rs` implements local two-site sweeps with a
regularized least-squares fit of the smoothed square-root amplitudes and SVD
truncation. The artifact is `docs/artifacts/sttbm-benchmark.json` and the
report is `docs/sttbm-benchmark.md`. The classical bigram baseline wins on both
held-out NLL and wall time, so the speed result is negative.

## GPU acceleration, faster algorithms, and limits

All three implemented frameworks have optional GPU kernels in `src/gpu_ai.rs`
(`gpu` feature): a batched state-vector kernel for PFIC, per-state MPS
contraction and sweep-training kernels for STTBM, and a shared-memory kernel
with one block per shot for MFEL that keeps shot states resident across time
steps. The CPU paths were also rewritten to avoid per-gate state clones,
per-shot circuit builds, and per-state environment recomputation. On the small
benchmarks the CPU paths became about 10x to 136x faster with the same held-out
scores. At larger sizes the GPU beats the optimized CPU: PFIC at 10 qubits over
512 rows and MFEL at 8 qubits and 64 shots. At the small benchmark sizes the
GPU is slower because launch and transfer overhead exceeds the tiny state work.
For STTBM training the first GPU sweep trainer lost to the CPU at every size
from 8 to 20 sites. Keeping the cores and targets resident on the device and
forming each local normal matrix inside the row kernel removed the large
intermediate row buffer, and `fit_gpu` now beats the CPU on full fit plus
scoring from 16 sites up (about 1.7x to 3.7x faster at 16 to 20 sites) with the
same held-out NLL. The CPU still wins at 8 and 12 sites, and the paths are
about equal at 14 sites.

The limits did not change with the GPU: state cost still grows as `2^n` (or
`shots * 2^n` for MFEL), the kernels have size caps (PFIC 11 qubits, MFEL 10
qubits, STTBM bond 32 and 22 sites, and a 256 two-site dimension for STTBM
training), PFIC's linear solve, MFEL's online updates, and STTBM's small ridge
solve and SVD split stay on the host, and the classical baselines still win on
the tested tasks. Details and measured tables are in
[`docs/quantum-ai-gpu.md`](../quantum-ai-gpu.md).

## Next implementation step

Each design maps to existing building blocks: PFIC to `resynthesis` and `qml`;
MFEL to `qrc` and `qml`; SSAM to `analytic::PauliSum` and `tensor_network`;
STTBM to `tensor_network::MPS`. PFIC, MFEL, and STTBM now have small
deterministic prototypes (`src/pfic.rs`, `src/mfel.rs`, `src/sttbm.rs`) and
baseline tables (`docs/quantum-ai-benchmark.md`, `docs/mfel-benchmark.md`,
`docs/sttbm-benchmark.md`). All measured results are negative on speed:
classical parity ridge, echo-state, and bigram baselines reach equal or better
held-out scores much faster. The next step for the remaining design is a small
prototype and a table that reports negative results, following the existing
`docs/qml-benchmark.md` format.
