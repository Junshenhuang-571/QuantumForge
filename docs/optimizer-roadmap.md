# Quantum circuit optimizer: product assessment and roadmap

This note compares QuantumForge's current circuit-optimization workflow with the capabilities described in the Qiskit and pytket compiler documentation. It is intended to guide an incremental path from a useful local optimizer toward a research and professional compilation tool. It is not a claim of feature parity with either compiler.

## Current workflow

The `quantumforge optimize` command accepts a QuantumForge circuit expression or an OpenQASM 2 circuit, runs conservative or full rewrite passes, or searches verified rewrite combinations with `adaptive`. It optionally routes to a line or custom target and writes JSON or OpenQASM 2. Adaptive mode supports a logical structural objective and optional independent gate-error floor; reports identify those assumptions. Optional `--thermal` analysis simulates the optimized circuit with a declared gate-noise model and includes observable/resource comparisons in the JSON report. The library also exposes weighted logical cost estimates and checked routing for an explicitly supplied coupling map.

| Workflow capability | Current state |
| --- | --- |
| Batch circuit input and output | QuantumForge expression / OpenQASM 2 input; JSON / OpenQASM 2 output |
| Local logical rewrites | Identity removal, inverse cancellation, rotation fusion, and bounded commute-assisted cancellation across up to 64 known disjoint unitary operations |
| Adaptive rewrite search | CLI logical search plus a Rust target-aware API; the target API scores each exact-verified candidate after routing and supported native-basis lowering using resource, serial-duration, and independent gate-error assumptions |
| Basic connectivity routing | Checked shortest-path routing; CLI supports a line or user-supplied undirected JSON coupling map |
| Resource summary | Gate count, two-qubit count, logical depth, rewrite counts, and routing SWAP overhead |
| Explicit weighted logical cost | Library-level cost profile and cost model |
| Device layout search | Not exposed in the batch optimizer; current routing preserves logical indices |
| Device-native gate translation | Rust target API lowers to its supported one-qubit basis and CNOT/CZ entangler; unsupported operations return an error |
| Directed couplings and native-gate checks | Custom target JSON validates supported gates and directed CNOT edges after routing; it can reverse CNOTs with Hadamard conjugation when H is explicitly native |
| Noise-aware analysis | Optional exact density-matrix comparison under a declared T1/T2 gate model, limited to 8 qubits; schedule-aware idle noise remains a library API |
| Calibration and schedule generation | Not modeled by the batch optimizer |
| Circuit equivalence checks | Exhaustive basis-state check up to 10 qubits for supported unitary gates, chiral-phase gates, and square unitary isometries; rejects measurement, classical conditions, channels, and rectangular state-preparation isometries |
| OpenQASM 3 workflow | Not supported by this batch path |

## What established compiler workflows include

Qiskit's documented staged transpiler separates initialization, layout, routing, translation, physical optimization, and scheduling. Its target can supply operation and connectivity constraints; its preset levels balance runtime against optimization effort. Qiskit also documents that choosing a good initial layout can avoid routing and that translation and scheduling are distinct from routing. See the [transpiler stages guide](https://qiskit.qotlabs.org/docs/guides/transpiler-stages), [preset pass managers](https://qiskit.qotlabs.org/docs/api/qiskit/transpiler_preset), and [`generate_preset_pass_manager`](https://qiskit.qotlabs.org/docs/api/qiskit/qiskit.transpiler.generate_preset_pass_manager).

pytket describes compilation as transforming an equivalent circuit to satisfy architecture connectivity and user constraints such as a restricted gate set while minimizing an objective such as CX count. It also has predicates for checking that compiled circuits satisfy target requirements. See [Compilation passes](https://docs.quantinuum.com/tket/user-guide/examples/circuit_compilation/compilation_example.html) and the [TKET overview](https://docs.quantinuum.com/tket/).

These references suggest that the key product boundary is a target-aware, inspectable compilation workflow, rather than simply adding more rewrite rules.

## Prioritized product roadmap

### P0 — Make results trustworthy and easy to reproduce

1. The version 3 `--report FILE` artifact records tool version, input format, input and candidate circuit artifacts, selected mode and passes, target choice, rewrite counts, before/after resources, equivalence status, optional thermal simulation assumptions/results, operating system and architecture, legacy fingerprints, and SHA-256 digests of canonical input/output circuits. Next, add calibration-profile identifiers, richer warning details, and explicit uncertainty when sampled analyses are added. See the [reproducible experiment workflow](optimizer-experiment-workflow.md).
2. The `--verify` option exhaustively checks supported unitary action on all computational-basis states up to ten qubits. `tools/validate_optimizer_qiskit.py` and `tools/validate_optimizer_pytket.py` compare against Qiskit and pytket on the same checked-in MQT Bench corpus. Dedicated CI jobs install pinned optional dependencies and upload machine-readable evidence without making either tool a runtime dependency.
   To run it locally, install `tools/requirements-validation.txt`, build `quantumforge`, then pass the executable path to the script.
3. Publish stable CLI examples and ensure the generated API documentation builds for each release. The [docs.rs page for 0.2.9](https://docs.rs/crate/quantumforge/0.2.9) currently reports a failed build; its docs.rs feature list included `gpu`, while the repository CI notes that cudarc's build requires CUDA toolkit headers. The docs.rs feature list now excludes `gpu`; confirm the next published release builds and inspect its logs if it still fails.
4. The Qiskit and pytket CI validators run repeated comparisons on named MQT Bench public circuits and record machine details, compile-time trials, resources, input/output QASM digests, and equivalence outcomes. Pass configurations differ by tool and pytket has no topology constraint in this benchmark, so results are tool-specific evidence rather than a universal ranking. Never present an estimated logical cost or independent gate-error proxy as hardware fidelity or runtime.
5. `noise_model::ThermalGateNoiseModel` converts `T1`, `T2`, `beta*Delta`, and gate durations into per-gate and scheduled idle thermal/dephasing channels. The optimizer report can compare a small optimized circuit with and without the declared gate model. Next add per-qubit/per-gate calibration data, readout integration, and schedule provenance before treating it as a backend model.

### P1 — Compile to an explicit device target

1. A public serializable target profile now accepts topology, native entangler and supported single-qubit operations. `adaptive_optimize_for_target` evaluates native costs after lowering and accepts gate-class duration/error assumptions. Expand calibration to per-qubit/per-edge operation data and version/identify calibration snapshots.
2. Separate layout, routing, basis translation, and post-routing optimization into named passes. Preserve an explicit logical-to-physical mapping and include it in reports.
3. Extend basis translation beyond the current direction correction. The optimizer can repair reversed CNOTs with Hadamard conjugation when H is explicitly native, but other non-native gates still fail validation instead of being decomposed.
4. The target-aware API and CLI accept weighted native resource cost and serial-duration weighting, with assumptions recorded in the report. Add lexicographic objectives, scheduled duration, and calibration provenance.

### P2 — Support professional interchange and integration

1. Add OpenQASM 3 import/export with explicit handling for measurements, control flow, timing, and unsupported constructs. OpenQASM 2 output should continue to fail clearly when the circuit contains operations it cannot represent.
2. Provide a stable Rust library API and a Python-facing batch interface so teams can compose optimization with existing experiment workflows.
3. Add backend adapters only after the target model and validation contracts are stable. Device submission, account management, and calibration fetching should remain separate integrations.

## Acceptance criteria for a device-targeted compile

- Every emitted gate is in the selected target's native set and every two-qubit operation respects its directed connectivity.
- The returned mapping explains where each logical qubit lives, including the final mapping after routing.
- The output is semantically checked for the supported circuit subset, or the report names why checking was skipped.
- The report is machine-readable, deterministic when seeded, and includes input/output resource counts and compiler version.
- Benchmarks compare quality and compilation time against a named baseline on public circuits; claims include the tested subset and hardware assumptions.

## Scope and limitations

QuantumForge's checked line routing and library cost model are useful foundations, but they do not by themselves establish hardware executability or predict device performance. A generic coupling graph also does not capture directionality, native gate decompositions, calibration drift, pulse-level duration, or measurement constraints. Those require an explicit target model and validation before the tool should describe its output as device-ready.
