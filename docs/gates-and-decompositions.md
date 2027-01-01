# Multi-qubit gates and compiler lowering

This is the main guide to QuantumForge's controlled and multi-qubit gate
operations, their exact decompositions, and the optimizer/compiler paths that
consume them. It combines the current gate work with links to the deeper
derivation pages and runnable examples.

## Quick reference

| Operation | Meaning | Representation and lowering |
| --- | --- | --- |
| `circuit.cnot(c, t)` / `circuit.controlled(Gate::X, c, t)` | Apply X to `t` iff quantum control `c` is 1 | Native `CircuitOp::Cnot` |
| `circuit.cz(a, b)` / `circuit.controlled(Gate::Z, a, b)` | Apply phase -1 iff both qubits are 1 | Native `CircuitOp::Cz` |
| `circuit.controlled(gate, c, t)` | Apply any supported one-qubit gate iff quantum control is 1 | A 4×4 isometry node; X and Z use native CNOT/CZ |
| `circuit.controlled_on(controls, gate, target)` | Apply the gate iff every control is 1 | One-control X/Z use CNOT/CZ; two-control X/Z use Toffoli/CCZ; other cases use isometry lowering |
| `circuit.swap(a, b)` | Exchange two qubit states | Native SWAP node; target lowering uses three native entanglers |
| `circuit.toffoli(a, b, t)` | CCX: flip `t` iff both controls are 1 | Exact 15-operation H/T/Tdg/CNOT decomposition |
| `circuit.ccz(a, b, t)` | Apply -1 iff all three qubits are 1 | H + Toffoli + H; 17 operations |
| `circuit.fredkin(c, a, b)` | Controlled SWAP: exchange `a,b` iff `c` is 1 | Two CNOTs around Toffoli; 17 operations |
| `circuit.prepare_state(amps, qubits)` | Map the all-zero input to a normalized state | One isometry node, later lowered to Ry/Rz/CNOT |
| QASM `rzz(theta) q[a],q[b]` | `exp(-i θ Z⊗Z/2)` | QuantumForge QASM extension, exactly CX–RZ–CX |
| `circuit.chiral_phase(theta, c, t)` | Apply Rz(-θ) on target iff control is 0 | Chiral phase node, lowered to two CNOTs and two Rz gates |
| `circuit.pauli_rotation(theta, factors)` | `exp(-i θ P/2)` for a Pauli string `P` | CNOT parity ladder with basis-change `H`/`Sdg` gates |
| `circuit.bogoliubov(theta, a, b)` | `exp(-i θ/2 (X_a Y_b - Y_a X_b))` | Two commuting Pauli rotations (squeezing) |
| `circuit.hopping(theta, a, b)` | `exp(-i θ/2 (X_a X_b + Y_a Y_b))` | Two commuting Pauli rotations |
| `circuit.pairing(theta, a, b)` | `exp(-i θ/2 (X_a X_b - Y_a Y_b))` | Two commuting Pauli rotations |
| QASM field-gate extensions | Same gates by name | `bogoliubov`, `hopping`, `pairing` |

Gate and circuit operations use qubit 0 as the least significant bit. Controls
are coherent quantum controls unless an API explicitly says “classical”.

## Coherent quantum control

For a one-qubit unitary `U`, `Circuit::controlled(U, c, t)` implements

```text
|0><0|_c ⊗ I_t + |1><1|_c ⊗ U_t
```

It is not the same as `if_classical_bit`: that operation branches on a recorded
measurement bit and is classical feed-forward. The coherent form preserves
superposition in the control. `controlled_on` generalizes the condition to
multiple controls, all of which must be in `|1>`.

Use the low-level helpers when a flattened gate list is required:

```rust
use quantumforge::{Circuit, Gate};

let mut circuit = Circuit::new();
circuit.controlled(Gate::H, 0, 1)?;
circuit.controlled_on(&[0, 2], Gate::X, 1)?; // Toffoli semantics
circuit.toffoli(0, 2, 1)?;
circuit.ccz(0, 1, 2)?;
circuit.fredkin(0, 1, 2)?;
# Ok::<(), quantumforge::QuantumError>(())
```

The first two methods can retain controlled operations as isometry nodes when
there is no dedicated primitive. Dense isometry storage grows exponentially
with the number of qubits. Use this API for small explicit gates, not for a
large collection of controls. Toffoli, CCZ, and Fredkin helpers append their
exact gate decompositions directly.

## Toffoli, CCZ, Fredkin, and SWAP details

- **Toffoli / CCX:** `H`, `T`, `Tdg`, and six CNOTs, 15 operations in the
  implementation's execution order. Operands must be three distinct qubits.
  The expression parser accepts `Toffoli[a,b,t]` and `CCX[a,b,t]`, and OpenQASM
  accepts `ccx` and `toffoli`; all lower to the same decomposition.
- **CCZ:** conjugate the Toffoli target by H. This has 17 operations and
  negates the amplitude of `|111>` only.
- **Fredkin / controlled-SWAP:** CNOT, Toffoli, CNOT (17 operations with the
  current Toffoli expansion). The two target wires exchange only when the
  control is 1.
- **SWAP:** the circuit model keeps SWAP as a first-class operation. A CX-only
  target lowers it to three CNOTs. A CZ-only target lowers each CNOT to H-CZ-H,
  for three CZs and six H gates total.

`toffoli_decomposition`, `ccz_decomposition`, and `fredkin_decomposition`
return `Result<Vec<CircuitOp>, QuantumError>` and reject repeated or
overlapping operands. Circuit helpers return `Result<(), QuantumError>` for
the same validation. For the mathematical checks, see
[`tests/quantum_core.rs`](../tests/quantum_core.rs) and the API documentation
for the [gate decomposition functions](https://docs.rs/quantumforge/latest/quantumforge/).

## Isometry and state preparation

`Circuit::prepare_state` stores a validated isometry node rather than forcing
the caller to write a large synthesis circuit. The input vector must have a
power-of-two length and unit norm. Lowering prepares `|0...0>` up to one
unobservable global phase. For `m` output qubits, the implemented state
preparation synthesis uses `2^(m+2) - 4m - 4` CNOTs; the representation stays
compact in source while the synthesized circuit grows exponentially. General
`n → m` isometries are supported through unitary completion and two-level
rotations, also with exponential dense storage and synthesis cost.

```rust
use quantumforge::{Circuit, Complex64};

let psi = [
    Complex64::new(0.5, 0.0),
    Complex64::new(0.0, 0.5),
    Complex64::new(0.5, 0.0),
    Complex64::new(0.5, 0.0),
];
let mut circuit = Circuit::new();
circuit.prepare_state(&psi, &[0, 1]);
```

The decomposition is `isometry::isometry_decomposition`. Target lowering
expands it before routing and native-basis validation; simulator execution can
apply the isometry directly. This is a useful compiler abstraction, not a
claim of low-depth data loading. See the [state preparation guide](wiki/State-Preparation.md)
and [`examples/state_preparation.rs`](../examples/state_preparation.rs).

## ZZ evolution and optimizer behavior

The QASM frontend accepts `rzz(theta) q[a],q[b]` as a QuantumForge extension.
It uses the convention

```text
RZZ(theta) = exp(-i theta Z⊗Z/2)
```

and expands exactly to `CX(a,b); RZ(theta) b; CX(a,b)`. Since RZZ is symmetric
in its qubits, the frontend canonicalizes the two operands to a stable order.
This lets the default typed optimizer combine adjacent terms even when their
source operands were written in reverse order. A regression test verifies the
unitary and shows two terms compiling from six operations to three.

The typed optimizer also cancels inverse gates separated by up to 64 known
disjoint unitary operations. It preserves the order of surviving gates and
does not cross measurement, noise channels, or classical conditions. Rotation
fusion and identity removal remain separate passes in the standard pipeline.
See the [optimizer roadmap](optimizer-roadmap.md) for its broader scope and
remaining work.

## Chiral phase shift

`Circuit::chiral_phase(theta, c, t)` applies Rz(-θ) to the target only when the
quantum control is `|0>`. This anti-control is deliberately different from the
controlled gates above. Its exact decomposition is
`CNOT(c,t); RZ(-theta) t; CNOT(c,t); RZ(-theta) t`.

See the detailed [Chiral Phase Shift guide](wiki/ChiralPhaseShift.md) and
[`examples/chiral_phase.rs`](../examples/chiral_phase.rs).

## Field-theoretic gates

`field_gates` defines four gates by their unitary formulas and lowers each
one exactly to `CNOT` and single-qubit gates. The tests compare every
decomposition against the generator exponential `exp(-i θ P/2)` built from
Pauli matrices, up to one global phase.

- `pauli_rotation_decomposition(theta, &[(axis, qubit), ...])` builds
  `exp(-i θ P/2)` for any Pauli string: each `X` factor is rotated into `Z`
  with `H`, each `Y` factor with `Sdg` then `H`, a CNOT ladder computes the
  parity, one `Rz(θ)` rotates it, and the ladder and basis change are undone.
- `bogoliubov_decomposition(theta, a, b)` is the two-mode squeezing gate
  `exp(-i θ/2 (X_a Y_b - Y_a X_b))`. The two generators commute, so it is two
  Pauli rotations of angles `θ` and `-θ`.
- `hopping_decomposition(theta, a, b)` is number-conserving hopping
  `exp(-i θ/2 (X_a X_b + Y_a Y_b))`; `pairing_decomposition` changes the sign
  of the `Y_a Y_b` term.

Longer Pauli strings use `pauli_rotation_decomposition` directly. `Circuit`
methods `pauli_rotation`, `bogoliubov`, `hopping`, and `pairing` append these
decompositions. The OpenQASM frontend accepts `bogoliubov`, `hopping`, and
`pairing` as extensions, for example `bogoliubov(0.4) q[0], q[1];`. Wrong
arity or repeated operands are rejected at parse time.

Because the decompositions emit only native `CNOT` and `H`/`S`/`Sdg`/`Rz`
gates, they route and lower through the existing target profile pipeline.

## Verified resynthesis passes

`resynthesis` adds two compiler passes. Each computes a compact description of
a maximal subcircuit and keeps the rewrite only when cost decreases. Cost is
compared by two-qubit gate count first, then by total gate count. A rewrite
that adds a CNOT is rejected even if it removes several single-qubit gates.

- **ZYZ single-qubit block synthesis.** A run of two or more adjacent
  single-qubit gates on one qubit is multiplied into one 2×2 unitary and
  re-expressed with at most three `Rz`/`Ry` rotations.
- **Phase-polynomial folding.** A run of CNOTs and `Rz` rotations is compiled
  into a parity polynomial over GF(2). Terms on equal parities are summed, zero
  terms are dropped, and the remaining terms are rebuilt onto a parity network,
  followed by the CNOT network that restores the run's final linear map. A pure
  CNOT run is a special case, so this pass also removes redundant CNOT
  networks.

Every rewrite preserves the unitary up to a global phase, and measurements,
channels, and classical conditions are barriers. `optimizer::optimize_quantum_ir`
runs the existing peephole passes and these resynthesis passes to a bounded
fixed point, so `quantumforge compile` and `compile_qasm2` use them by default.
The legacy `optimize_circuit` full mode (`OptimizeConfig::all()`, used by
`quantumforge optimize ... all`) applies the resynthesis passes both before
commutation, while CNOT/Rz runs are contiguous, and again after its
commute-and-cancel step.

## Verification and compiler limits

The repository has basis-state checks for Toffoli, CCZ, and Fredkin, exact
matrix/action checks for state preparation and chiral phase, and an RZZ phase
check plus optimizer equivalence test. These checks establish correctness for
the tested small circuits; they do not prove scalability or performance on
hardware.

The typed compiler currently imports OpenQASM 2.0, routes supported operations
to CX/CZ target profiles, applies bounded RZ/H single-qubit lowering, and
reports logical scheduling and structural resources. It does not compile
arbitrary unitaries into arbitrary bases, use calibration-aware costs, or
guarantee hardware execution. See the [compiler guide](quantum-compiler.md)
for supported operations and target constraints.

