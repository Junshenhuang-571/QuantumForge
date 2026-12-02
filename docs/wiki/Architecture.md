# Architecture

## Overview

QuantumForge is a Rust quantum simulation library with multiple backends:

```
┌─────────────────────────────────────────────┐
│              User API (lib.rs)              │
├──────────┬──────────┬───────────┬───────────┤
│ StateVec │ Circuit  │  MPS/DMRG │  QEC      │
├──────────┴──────────┴───────────┴───────────┤
│           Tensor Network Engine             │
│  (tensor_network.rs: MPS, TEBD, Lanczos)    │
├─────────────────────────────────────────────┤
│         Backend Abstraction Layer           │
├──────────┬──────────┬───────────┬───────────┤
│   CPU    │   GPU    │   CUDA    │   LLVM    │
│ (default)│(cudarc)  │(native)   │(optional) │
└──────────┴──────────┴───────────┴───────────┘
```

## Core Modules

| Module | Purpose |
|--------|---------|
| `lib.rs` | Public API, Complex64, StateVector, Gate, Circuit |
| `quantum.rs` | SparseOperator, PauliSum, PauliString |
| `tensor_network.rs` | MPS, DMRG, TEBD, Lanczos (exact + sparse) |
| `algorithms.rs` | Grover, QFT, HHL, Shor, VQE, QAOA |
| `qec.rs` | Quantum error correction codes |
| `optimizer.rs` | Circuit optimization passes |
| `quantum_ir.rs` | Typed, validated compiler-facing circuit IR |
| `hardware.rs` | Hardware backend abstraction |
| `python.rs` | PyO3 Python bindings |

## Key Design Decisions

- **No arbitrary qubit caps**: CPU scales with RAM, GPU scales with VRAM
- **Exact rational arithmetic**: analytic module uses exact rationals
- **Backend-neutral**: CPU is reference; GPU/CUDA accelerate specific paths
- **MPS reconstruction**: Exact diagonalization results are converted to MPS via SVD
- **Validated circuit IR**: `quantum_ir.rs` provides an immutable typed circuit with explicit widths and checked operands. `parse_qasm_ir` preserves declared idle registers, and `QuantumIr` JSON APIs round-trip those widths and reject malformed operations. The optimizer exposes typed identity removal, adjacent inverse-pair cancellation, rotation fusion, and an explicit typed pipeline; angle fusion retains the legacy `1e-10` near-zero approximation threshold and uses global-phase equivalence for angle normalization. Most execution, parsing, and optimization paths still use the legacy `Circuit` during migration.
- **Initial compiler entry point**: `compiler::compile_qasm2` parses OpenQASM 2.0 to typed IR, validates it and runs the supported typed optimization pipeline. `quantumforge compile --input FILE` emits width-preserving IR JSON. This default API/CLI path is target-neutral; constrained topology and entangler lowering are available separately through `compiler::compile_qasm2_for_target`. Logical ASAP analysis is available separately; physical scheduling and hardware execution are not implemented.
- **Constrained target lowering API**: `target::TargetProfile` validates an undirected coupling graph and a native CX-or-CZ entangler basis. It can also constrain supported one-qubit gate families, measurement, and classical control; unsupported operations fail explicitly (including basis-decomposition-generated gates). Optional `directed_cx_edges` lists native CNOT directions. If a routed CNOT is reversed, lowering uses the equivalence `CX(a,b) = H(a) H(b) CX(b,a) H(a) H(b)` only when the reverse edge exists and H is a supported native 1Q gate; missing directions or H support produce precise lowering errors. Optional `one_qubit_basis: "rz_h"` is a bounded canonical lowering mode that rewrites existing fixed gates and Rx/Ry/Rz parameters into RZ/H gates, preserving unitary equivalence up to global phase and retaining conditional-gate semantics. The target must list both H and RZ as native families. `compiler::compile_qasm2_for_target` routes remote interactions using the existing shortest-path swap-and-restore router and decomposes CX/CZ/SWAP into that entangler basis. `InitialPlacement::Identity` preserves logical indices; `InitialPlacement::InteractionDegree` ranks logical interaction degree against physical coupling degree. `InitialPlacement::SwapCount` uses a deterministic local search of at most the physical-qubit count in improvement rounds, scoring each layout by the exact integer SWAP count predicted by the current router's unweighted shortest-path swap-and-restore cost. It is not a global optimum and does not include direction-correction, timing, or calibration costs; explicit source SWAP operations keep identity placement. Each mode reports initial/final logical-to-physical mappings. Temporary routing restores swaps, so the final mapping is currently the initial permutation. `LoweredProgram::to_json` and `from_json` preserve physical width, logical width, topology, capabilities, placement, basis, routing-swap count, direction-correction count, one-qubit-decomposition count, and both layout mappings, and validate metadata against the circuit on load. `TargetProfile::to_json` / `from_json` provide a neutral CLI configuration contract, and `quantumforge compile --target PROFILE.json` emits the lowered artifact while plain `compile` remains generic IR compilation. Omitted placement metadata preserves identity behavior. **Logical scheduling** is available through `QuantumIr::logical_schedule`, `CompiledProgram::logical_schedule`, `LoweredProgram::logical_schedule`, and `quantumforge compile --schedule`. It reports deterministic ASAP layers, operation/frontier indices, per-qubit/per-classical depths, and maximum parallelism. Conditional operations create conservative control-flow barriers; no durations, calibration, pulse timing, or hardware readiness is inferred.

## Data Flow

1. User creates a `Circuit` or `StateVector`
2. Operations are applied (gates, measurements)
3. For large systems, MPS/DMRG is used for ground states
4. Results stored in `ground_state` field for correlation computation
