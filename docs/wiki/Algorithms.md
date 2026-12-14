# Algorithms

## Implemented Algorithms

### Search & Optimization
- **Grover's Search** — O(√N) quantum search
- **QAOA** — Quantum Approximate Optimization Algorithm
- **VQE** — Variational Quantum Eigensolver

### Transforms
- **QFT** — Quantum Fourier Transform
- **QPE** — Quantum Phase Estimation

### Decision Problems
- **Deutsch-Jozsa** — determines if function is constant or balanced
- **Bernstein-Vazirani** — finds hidden string

### Linear Algebra
- **HHL** — Harrow-Hassidim-Lloyd for solving Ax=b
  - 2×2 quantum circuit
  - General NxN via Gaussian elimination (classical)
  - Quantum general (eigendecomposition + controlled rotation)

### Factoring
- **Shor's Algorithm** — quantum period finding
  - Circuit generator (`shor_period_finding(n, a) -> Result<Circuit, ShorError>`)
    - work register `f_bits = shor_residue_bits(n)` (full residue range `0..n-1`, never clamped)
    - control register `x_bits = 2 * f_bits`, plus one ancilla
    - `shor_circuit_plan(n)` reports that layout before anything is built
    - ceiling: `SHOR_CIRCUIT_MAX_QUBITS = 25` qubits, i.e. `n <= 256`; a larger
      `n`, or a base that is not a unit of `n`, returns `ShorError`
      (`QubitBudgetExceeded` / `BaseNotCoprime` / `ModulusTooSmall`) instead of
      a circuit
  - Classical period extraction (`shor_factor_quantum`) — rotates over coprime
    bases and uses overflow-safe modular arithmetic (`mul_mod` / `pow_mod`), so
    moduli past `2^32` are computed exactly
  - Real state-vector simulation (`shor_simulate`) — `shor_sim_plan(n)` reports
    the layout it will use: the work register keeps full width, the control
    register is shortened only to stay inside `SHOR_SIM_MAX_QUBITS = 22` qubits
    (128 MiB of amplitudes); neither register is clamped
  - `shor_factor(n)` — classical trial division, `O(sqrt n)`. It is a small-`n`
    baseline with no scaling claim, and QuantumForge ships **no** Pollard rho
    path: `shor_factor_large` exists only as a Python alias of `shor_factor`.

| Entry point | Real ceiling | Notes |
|---|---|---|
| `shor_factor(n)` | `n <= 2^64` (time-bound) | trial division, `O(sqrt n)` |
| `shor_factor_quantum(n)` | `n <= 2^64` | coprime-base period search, no quantum simulation |
| `shor_period_finding(n, a)` | `n <= 256` | 25-qubit circuit budget |
| `shor_simulate(n)` | `n <= 2048` | 22-qubit / 128 MiB amplitude budget |

### Variational
- **HEA** — Hardware Efficient Ansatz
- **Parameterized Circuits** — with adjoint + parameter-shift gradients

## Usage Examples

```rust
use quantumforge::algorithms::*;

// QFT
let circuit = qft_circuit(4);

// HHL (2x2)
let x = hhl_solve_quantum([[2.0, 1.0], [1.0, 2.0]], [3.0, 3.0]);

// HHL (general)
let a = vec![vec![4.0, 1.0], vec![1.0, 4.0]];
let b = vec![1.0, 2.0];
let x = hhl_solve_general(&a, &b);

// Shor
let factors = shor_factor(15); // Some((3, 5)) — trial division
let circuit = shor_period_finding(15, 2).expect("fits the qubit budget"); // 13 qubits
let period = shor_simulate(15); // Some(4) — true state-vector period finding
```
