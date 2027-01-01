# Quantum compiler

QuantumForge can parse OpenQASM 2.0, validate it as typed width-preserving
intermediate representation (IR), optimize it locally, and optionally lower it
to a target profile.

This compiler is a local transformation and analysis pipeline. It does not
execute programs on hardware, model calibration or pulses, discover devices,
submit jobs, or establish hardware readiness.

## Compile QASM2 to typed IR

Create a small input:

```qasm
OPENQASM 2.0;
include "qelib1.inc";
qreg q[3];
creg c[2];
h q[0];
cx q[0], q[2];
measure q[0] -> c[0];
```

Compile with the typed optimizer pipeline enabled:

```sh
quantumforge compile --input bell.qasm --output bell.ir.json
```

Preserve the parsed operations instead:

```sh
quantumforge compile --input bell.qasm --no-optimize --output bell.ir.json
```

Input can be a file or `-` for standard input; output can be a file or `-`
(the default). The JSON uses the validated circuit schema:

```json
{
  "num_qubits": 3,
  "num_classical_bits": 2,
  "operations": [
    {"type": "single", "gate": "H", "target": 0, "params": []},
    {"type": "cx", "control": 0, "target": 2},
    {"type": "measure", "target": 0, "classical_bit": 0}
  ]
}
```

Operation types are `single`, `cx`, `cz`, `swap`, `measure`, `conditional`,
and `channel`. A single-qubit operation carries a gate name and parameter
array; a conditional operation carries `classical_bit`, `value`, `gate`,
`target`, and `params`. JSON loading validates operand ranges, non-repeated
two-qubit operands, finite gate angles, exact parameter counts, and binary
classical conditions. Declared idle qubit and classical widths are preserved.

The Rust API uses `compiler::compile_qasm2` or
`compiler::compile_qasm2_with_options`; `CompiledProgram::to_json`,
`QuantumIr::to_json`, and `QuantumIr::from_json` round-trip the same validated
shape.

## Supported QASM2 path

The parser explicitly accepts `OPENQASM 2.0;`, one or more `qreg`/`creg`
register declarations, comments, shared-line statements, standard-library
includes, fixed and parameterized gates, user gate definitions, barriers,
measurements, and conditional gates in the supported gate set.

Supported operations include `id`, `x`, `y`, `z`, `h`, `s`, `sdg`, `t`,
`tdg`, `rx`, `ry`, `rz`, `rzz`, `u1`, `u2`, `u3`, `cx`, `cz`, `swap`, `ccx`,
measurements, and supported local gate definitions. Barrier is a parser no-op.
`rzz(theta) q[a], q[b]` is lowered exactly to `cx(a,b); rz(theta) b; cx(a,b)`.
This makes a common Pauli-ZZ evolution explicit for QAOA cost layers and
Hamiltonian simulation while keeping target lowering in the existing CX/CZ
pipeline. The convention is `RZZ(theta) = exp(-i theta Z⊗Z/2)`.

QuantumForge also accepts `bogoliubov(theta)`, `hopping(theta)`, and
`pairing(theta)` as two-qubit field-gate extensions. Each lowers exactly to
CNOT and single-qubit gates. See
[Field-theoretic gates](gates-and-decompositions.md#field-theoretic-gates).

The default optimization pipeline (`optimize_quantum_ir`) runs identity
removal, commute-assisted inverse cancellation, rotation fusion, then the
verified resynthesis passes: ZYZ single-qubit block synthesis and
phase-polynomial folding. Rounds repeat until the IR stops changing, up to
eight rounds. Every resynthesis rewrite lowers cost, comparing two-qubit gate
count first and total gate count second, and preserves the unitary up to a
global phase.
Reset is rejected because it requires measurement and conditional-X behavior
not represented as a valid pure-state operation. QASM 3.0 features, including
3.0 headers, gate modifiers, classical control flow, and unsupported
directives, are not admitted.

Generic typed compilation validates the resulting IR but does not translate
the circuit into an arbitrary hardware basis. Noise channels may exist in the
legacy Rust circuit model but cannot be lowered to a target profile.

## Logical schedule

Generate a deterministic device-independent ASAP analysis:

```sh
quantumforge compile --input bell.qasm --schedule --output bell.schedule.json
```

Example shape:

```json
{
  "depth": 3,
  "qubit_depth": [2, 2, 2],
  "classical_bit_depth": [1],
  "operation_layers": [0, 1, 2],
  "layers": [[0], [1], [2]],
  "frontier": [2],
  "max_parallelism": 1,
  "control_flow_barriers": 0
}
```

`depth` is the number of logical ASAP layers; `operation_layers` maps every
operation index to a zero-based layer. `qubit_depth` and
`classical_bit_depth` record the latest depth for each declared resource.
Disjoint operations may share a layer. A conditional operation is a conservative
control-flow barrier: later operations cannot move into earlier layers and
conditional operations remain serialized. Schedule values are logical indices
and counts only: no durations, pulses, calibration, or physical timing are
represented.

The lowered artifact includes the corresponding `logical_schedule` and is
validated against the lowered circuit when loaded.

## Target profile JSON

Create a neutral target profile:

```json
{
  "num_qubits": 3,
  "edges": [[0, 1], [1, 2]],
  "native_entangler": "cx",
  "directed_cx_edges": [[0, 1], [1, 2]],
  "initial_placement": "identity",
  "single_qubit_gates": ["i", "x", "y", "z", "h", "s", "sdg", "t", "tdg", "rx", "ry", "rz"],
  "supports_measurement": true,
  "supports_classical_control": true,
  "one_qubit_basis": "rz_h"
}
```

Required fields are `num_qubits`, `edges`, and `native_entangler`. The entangler
must be `"cx"` or `"cz"`. `edges` describe an undirected coupling graph. Profile
loading rejects zero-qubit targets, out-of-range or duplicate edges, directed
edges outside the CX entangler or coupling graph, duplicate capabilities, and
unsupported native entangler names.

`single_qubit_gates` is optional; omitted, it defaults to all one-qubit families
currently modeled by the target type. A present list is an allow-list:
unsupported gates fail with their operation index. Accepted names are `i`, `x`,
`y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `rx`, `ry`, and `rz`.

`supports_measurement` and `supports_classical_control` default to `true`.
Set them to `false` to reject measurements or conditional gates.

Placement values are:

- `identity`: logical qubit indices remain physical indices.
- `interaction_degree`: rank logical interactions against physical coupling
  degree.
- `swap_count`: bounded local search minimizes the exact inserted-SWAP count
  predicted by the existing unweighted shortest-path router. When the profile
  carries a fidelity snapshot, the same search minimizes expected log-error
  first and uses the SWAP count only to break ties.

### Optional fidelity snapshot

A profile may carry per-qubit and per-edge gate fidelities, supplied by the
caller as a device snapshot:

```json
{
  "num_qubits": 3,
  "edges": [[0, 1], [1, 2]],
  "native_entangler": "cx",
  "initial_placement": "swap_count",
  "one_qubit_fidelities": [0.9995, 0.9991, 0.9993],
  "entangler_fidelities": [
    { "edge": [0, 1], "fidelity": 0.992 },
    { "edge": [1, 2], "fidelity": 0.978 }
  ]
}
```

Both fields are optional and are omitted from serialized output when absent.
Fidelities are the complement of error rates and must be finite values in
`(0, 1]`; zero is rejected because it has no finite log-error.
`one_qubit_fidelities` needs exactly `num_qubits` entries; each
`entangler_fidelities` entry names a pair that must be a coupling edge, given
in either order, and no edge may appear twice. Edges absent from the list
report `1.0`, so a partial snapshot is safe. Loading rejects each violation with
its own reason. `TargetProfile::with_fidelities` is the Rust equivalent.

When a snapshot is present:

- `swap_count` placement routes interactions onto reliable edges, and prices a
  routing detour by the fidelities along the path rather than by hop count alone.
- `adaptive_optimize_for_target` multiplies the fidelity of the specific qubit or
  edge each emitted operation landed on, instead of the flat
  `one_qubit_error_rate` and `two_qubit_error_rate` assumptions, which continue
  to apply only when no snapshot exists.
- `quantumforge optimize ... --report` records the per-qubit and per-edge
  wording in `model_scope`.

The snapshot is a point-in-time model input. The compiler does not fetch it from
a device, refresh it, or model drift, crosstalk, readout error, leakage, or
correlated errors, and neither the snapshot nor the derived scores establish
hardware performance.

Placement is heuristic or explicit, not a global optimal layout. It does not
include direction correction, timing, or pulse-level scheduling. Explicit
source SWAP operations retain identity placement. The lowered artifact reports
both `logical_to_physical` and `final_logical_to_physical`; current routing
restores temporary SWAPs, so those mappings are presently the same.

Compile with a profile:

```sh
quantumforge compile --input bell.qasm --target profile.json --output bell.lowered.json
```

To load or define a profile in Rust, use `TargetProfile::to_json` and
`TargetProfile::from_json`.

## Routing and entangler lowering

The target compiler uses the existing shortest-path router for remote
interactions. Temporary routing swaps are inserted and restored around remote
gates. The SWAP count is reported as `routing_swaps`.

With CX as the native entangler:

- CZ is lowered to H-CX-H around the target.
- SWAP is lowered to three CX operations.

With CZ as the native entangler:

- CX is lowered to H-CZ-H around the target.
- SWAP is lowered to three CZ operations around H target transformations.

The lowered IR retains the target's physical width and logical-width metadata.
Every emitted entangler must belong to the selected basis and be adjacent in
the undirected coupling graph.

## Directed CX constraints

Set `directed_cx_edges` to a list of native `[control, target]` pairs. Every
pair must exist in the undirected coupling graph. A profile with directed edges
requires CX as the native entangler.

If lowering encounters a reversed native-CX pair:

1. The reverse edge must exist.
2. H must be an accepted native one-qubit gate.
3. The correction inserts
   `H(control), H(target), CX(reverse), H(control), H(target)`.

The `direction_corrections` field counts these corrections. Missing reverse
direction support or missing native H support produces an operation-indexed
target lowering error. A profile with no `directed_cx_edges` preserves
undirected compatibility.

## RZ/H basis

Set `one_qubit_basis` to `"rz_h"` to enable bounded canonical one-qubit
lowering. The profile must list both `h` and `rz` in `single_qubit_gates`.
Existing fixed gates and Rx/Ry/Rz parameters are rewritten to RZ/H operations.
Conditional one-qubit operations retain their classical condition.

This mode supports I, X, Y, Z, H, S, Sdg, T, Tdg, Rx, Ry, and Rz lowering,
with unitary equivalence up to circuit-global phase. It is not general
arbitrary-basis synthesis and does not synthesize gates outside the
implemented fixed-gate/rotation cases.

## Lowered artifact schema

`--target` writes a schema-versioned lowered JSON artifact:

```json
{
  "schema_version": 1,
  "target": {
    "physical_qubits": 3,
    "native_entangler": "cx",
    "coupling_edges": [[0, 1], [1, 2]],
    "directed_cx_edges": [[0, 1], [1, 2]],
    "initial_placement": "identity",
    "one_qubit_basis": "rz_h",
    "single_qubit_gates": ["h", "rz"],
    "supports_measurement": true,
    "supports_classical_control": true
  },
  "logical_qubits": 3,
  "logical_to_physical": [0, 1, 2],
  "final_logical_to_physical": [0, 1, 2],
  "routing_swaps": 0,
  "direction_corrections": 0,
  "one_qubit_decompositions": 1,
  "logical_schedule": {},
  "circuit": {
    "num_qubits": 3,
    "num_classical_bits": 0,
    "operations": []
  }
}
```

The loader verifies the schema version, physical/logical widths, topology,
native entangler, directions, capabilities, placement metadata, layout
permutation, logical schedule, and lowered circuit constraints. Legacy
lowered artifacts that omit capability fields remain loadable with their
historical defaults. `LoweredProgram::to_json` and `from_json` provide the Rust
round-trip API.

## Diagnostics and compatibility

Compilation exits with status 2 and prints `compilation error:` or a specific
frontend/target error for invalid input. Useful diagnostic classes include:

- unsupported or malformed OpenQASM headers
- missing or duplicate register declarations and invalid operands
- non-finite angles or malformed gate parameters
- unsupported noise channels
- logical width greater than physical target width
- disconnected routing topology
- unsupported one-qubit gate family
- unsupported or missing target measurement/classical-control support
- missing directed-CX edge or native-H correction support
- inconsistent lowered artifact metadata

The JSON loader also rejects unsupported schema versions and malformed target
or circuit metadata.

Compatibility limits:

- OpenQASM input is 2.0, not 3.0.
- Generic compile is target-neutral; it does not imply physical executability.
- Lowering supports CX/CZ entanglers and the implemented RZ/H subset.
- No general arbitrary-basis synthesis or broad gate decomposition is claimed.
- Routing is shortest-path with temporary swap-and-restore behavior.
- Placement is bounded/heuristic and does not optimize calibration or timing.
- Scheduling is logical ASAP analysis, not a pulse or device schedule.
- Hardware, vendor, calibration, readout, and job-execution support are absent.
