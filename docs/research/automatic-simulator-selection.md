# Automatic quantum simulator method selection and backend/target constraint reporting

## Scope

This report studies how established open-source quantum SDKs expose simulation methods, how (or whether) they choose one automatically, what inputs drive that choice, how circuits are classified, what happens on an unsupported request, and what provenance the result carries. Evidence is restricted to primary sources: official documentation and source files in the projects' GitHub repositories, plus one arXiv paper and its linked repository for the Maestro router. Source files were read at their `main`/`master` HEAD during this research, so line-level references describe that snapshot rather than a released version.

The projects covered are Qiskit Aer, Cirq, PennyLane, QuTiP, NVIDIA CUDA-Q, Quantinuum TKET (`pytket`), Amazon Braket's local simulator, Prism-Q (a Rust simulator with a real auto router), and Maestro (a multi-method interface with candidate-based routing). The central question — "does an established SDK automatically route a circuit across all available simulation methods using memory, accuracy, target constraints and run metadata?" — has a negative answer: the only mainstream SDK with a built-in circuit-driven router, Qiskit Aer, deliberately restricts automatic selection to exact methods and a fixed preference order, while structure-rich routing with fidelity reporting appears in the newer Rust project Prism-Q.[85][87][109]

## Per-project findings

### 1. Qiskit Aer — the mainstream example of automatic method selection

`AerSimulator` defaults to `method="automatic"`; the C++ config declares `std::string method = "automatic"` and exposes `max_memory_mb`, `seed_simulator`, `max_parallel_shots` and related run options.[120] The Python layer computes `SYSTEM_MEMORY_GB` with `psutil.virtual_memory().total` and derives `MAX_QUBITS_STATEVECTOR = int(log2(SYSTEM_MEMORY_GB * (1024**3) / 16))`.[86] `available_methods()` and the per-method basis-gate tables are public Python API, with the `"automatic"` basis gate set defined as the union of the statevector, stabilizer, density-matrix, matrix-product-state, unitary, superop and tensor-network gate sets.[2]

The router is `Controller::automatic_simulation_method` in `src/controllers/aer_controller.hpp`. Its order of decisions is explicit in source:[85]

1. If the noise model has quantum errors, `circ.num_qubits < 30`, `circ.shots > (1ULL << circ.num_qubits)`, `validate_method(Method::density_matrix, ...)` succeeds and `circ.can_sample` is true, choose `density_matrix`. The comment gives the cost model: one density-matrix shot is roughly `2**nq` slower than a statevector shot, so density matrix wins when shot count exceeds `2**n_qubits`.[85]
2. If `validate_method(Method::stabilizer, config, circ, noise_model, false)` succeeds — i.e. circuit and noise model are Clifford-compatible — choose `stabilizer`.[85]
3. Otherwise iterate a hard-coded preference list `{statevector, density_matrix, matrix_product_state, unitary, superop}` and take the first method for which `validate_method` succeeds; the source comment states "preference given by memory requirements" and notes that save instructions typically decide the method.[85]
4. If no method validates, fall back to `statevector`; the source comment says execution will fail but partial results and a user-facing error message are produced.[85]

`validate_method` is not a heuristic: it constructs the method's circuit executor and calls `executor->validate_state(config, circ, noise_model, throw_except)`, which checks supported operations and required memory against the configured maximum (a negative `max_memory_mb` disables the memory check).[85] After selection, the controller rewrites the noise model to enable superop or Kraus sampling depending on the chosen method and on whether the circuit contains statevector save operations — routing therefore changes the noise representation, not just the state container.[85]

Fail-closed behaviour is deliberate. A 0.5-era release note records that `extended_stabilizer` was removed from automatic selection because it "is not exact and may give incorrect results for certain circuits unless the user knows how to optimize its configuration parameters"; automatic selection is restricted to stabilizer, density matrix and statevector, and an over-large non-Clifford circuit raises an exception suggesting explicit `extended_stabilizer` or `matrix_product_state`.[87] A 0.14 note records a correction: stabilizer was being chosen for small noisy circuits with rotations even when density matrix was faster, so the density-matrix test was moved ahead of the stabilizer test.[88]

Provenance is returned on the `Result`: each experiment result writes `method`, `required_memory_mb`, `seed_simulator`, `success` and `status`, and the top-level result writes `max_memory_mb`, `max_gpu_memory_mb`, `parallel_experiments` (plus `parallel_shots`/`parallel_state_update` in the executor metadata and `omp_enabled` when OpenMP is active).[89][116] Save instructions add `result_types`/`result_subtypes` to the metadata, so a consumer can tell which result products were actually produced.[89] The API shape is `AerSimulator(method="automatic")`, `set_options(max_memory_mb=..., seed_simulator=...)`, `available_methods()`, 
Primitives are available as `AerSampler`/`AerEstimator`, with the same method option flowing through the backend.[2][5][118]

### 2. Cirq — explicit simulator classes, no router

Cirq offers several simulator classes but no shared entry point that selects among them.[12][90]
The guide presents pure-state and mixed-state simulation as separate choices and points to external simulators for larger workloads.[12] The common base is `SimulatorBase(dtype: type[np.complexfloating] = np.complex64, seed: cirq.RANDOM_STATE_OR_SEED_LIKE = None, split_untangled_states: bool = False)`, which parses the seed with `value.parse_random_generator(seed)` into `self._prng`.[91] `cirq.Simulator` is the dense statevector simulator with the same `dtype`/`seed` options,[121] 
`cirq.DensityMatrixSimulator(dtype=np.complex64, seed=None, ...)` is the noisy/mixed-state simulator,[92] and `cirq.CliffordSimulator(seed=None, split_untangled_states=False)` declares `is_supported_operation(op)` as `protocols.has_stabilizer_effect(op)`, which is Cirq's circuit-level Clifford classification primitive.[93]

Requested-result type is expressed by the method called (`run`, `simulate`, `simulate_moment_steps`, `sample`, `sample_expectation_values`, `compute_amplitudes_sweep`) rather than by a routing parameter; `sample_from_amplitudes` explicitly requires the caller to pass a seed and warns that a simulator's own seed is not used unless passed as that argument.[90] The base `SimulatesIntermediateState` interface passes `final_simulator_state` into `_create_simulator_trial_result`, and `SimulationTrialResult(params, measurements, final_simulator_state)` carries no method name, memory figure, truncation field or confidence value.[90][30] 
Precision is user-selectable but defaults to `np.complex64`, so the default is a documented approximation rather than a routed decision.[91]

### 3. PennyLane — capability declaration and explicit devices

PennyLane selects simulators by device name: `qml.device(name, **kwargs)` loads a device and returns an instance, and devices are written with `@qml.device` or passed as classes.[19][17] The new `Device` API requires either `preprocess` or the `setup_execution_config`/`preprocess_transforms` pair, and raises `ValueError` if both styles are implemented; a device can publish a `config_filepath` that is loaded into a `DeviceCapabilities` object at subclass creation.[94]

`DeviceCapabilities` is the most explicit backend-constraint schema in this survey: it declares `operations`, `observables`, `measurement_processes`, `qjit_compatible`, `runtime_code_generation`, `dynamic_qubit_management`, `overlapping_observables`, `non_commuting_observables`, `initial_state_prep` and `supported_mcm_methods`, with `filter(finite_shots)` removing entries conditioned on `ExecutionCondition.ANALYTIC_MODE_ONLY` or `FINITE_SHOTS_ONLY`, plus `gate_set(differentiable)`, `supports_operation` and `supports_observable` accessors.[96] `ExecutionConfig` carries `grad_on_execution`, `use_device_gradient`, `use_device_jacobian_product`, `gradient_method`, `gradient_keyword_arguments`, `device_options`, `interface`, `derivative_order`, `mcm_config`, `convert_to_numpy` and `executor_backend`, with validation in `__post_init__`.[95]

PennyLane does have automatic *differentiation*-method selection: `DefaultQubit.setup_execution_config` maps `gradient_method="best"` to `"backprop"` when `max_workers is None`, otherwise to `"adjoint"`, and sets `grad_on_execution`/`use_device_jacobian_product` accordingly.[97] This is not simulation-method routing. For the Clifford device, `DefaultClifford.preprocess` builds a compile pipeline that decomposes to the supported Clifford gate set, validates channels, measurements and observables, validates multiprocessing workers, and strips any non-`None` `gradient_method`; the device class has a `_check_clifford` option controlling the Clifford decomposition path.[98] The device classes are chosen by the caller, and no automatic state-representation switch is documented.

### 4. QuTiP — explicit dynamics solvers with integrator provenance

QuTiP exposes separate `sesolve`, `mesolve`, `mcsolve`, `brmesolve` and related functions with a shared `Solver` base.[40]
`Solver.solver_options` defaults are `{"progress_bar": "text", "progress_kwargs": {"chunk_size": 10}, "store_final_state": False, "store_states": None, "normalize_output": True, "method": "adams"}`.[40] Options are a merged dictionary of solver options and the chosen integrator's options; the guide documents `MESolver.options` and `MESolver.integrator("adams").options` as the way to discover which options apply to which `method`.[101][40] 
Typical settings documented in the guide are `atol`, `rtol`, `method` (for example `"bdf"`) and `progress_bar`.[101]

Selection of the ODE integrator is registry-based and fail-closed: `_get_integrator()` looks up `_options["method"]` in `avail_integrators()`, accepts an `Integrator` subclass, and otherwise raises `ValueError("Integrator method not supported.")`; an integrator whose `rhs_format` is `"matrix"` additionally raises `TypeError` for a non-constant RHS.[40] 
The caller picks the solver function; QuTiP does not route between `sesolve`/`mesolve`/`mcsolve` based on circuit structure.[40]

Monte Carlo adds the accuracy knobs: `mcsolve(..., seeds=None, target_tol=None, timeout=...)` accepts a single seed or a list, and the docstring states that "Seeds are saved in the result and they can be reused with `seeds=prev_result.seeds`"; `target_tol` stops early once the error on expectation values is below the tolerance, and `timeout` can cut trajectories short.[99][73] The implementation includes a no-jump trajectory probability floor so that trajectories with no jumps still return a valid result.[99] Provenance is strong for an ODE solver: `_BaseResult.__init__` copies the options and stores `solver` and `stats`, while `Solver._initialize_stats()` seeds `stats` with `method`, `init time`, `preparation time` and `run time`; `Result.__str__` prints the solver name and stats.

### 5. NVIDIA CUDA-Q — explicit targets, declared capability flags, silent noise stripping

CUDA-Q selects a simulator with `cudaq.set_target(...)` (or the `--target` CLI flag), and application-level `set_target` overrides the command line; `qpp-cpu` is documented as the default target on CPU-only systems, `nvidia` defaults to `fp32` with `fp64` opt-in, `tensornet` is exact with default double precision, and `tensornet-mps` is explicitly described as an approximate simulator bounded by its bond dimension.[26][28] Tensor-network control is exposed through environment variables such as `CUDAQ_TENSORNET_NUM_HYPER_SAMPLES`, `CUDAQ_TENSORNET_FIND_DETERMINISTIC` (which limits path-finding to one thread when `cudaq.set_random_seed()` is used), `CUDAQ_TENSORNET_SCRATCH_SIZE_PERCENTAGE`, and multi-GPU/MPI options.[28]

Target discovery is public: `cudaq.has_target`, `get_target`, `get_targets`, `set_target`, `reset_target`, `set_noise`, `unset_noise` and `set_random_seed` are listed under "Backend Configuration" in the Python API.[102][45] The compile-target schema is explicit about constraint behaviour: `CompileTarget` fields include `support_conditionals_on_measure_results`, `support_device_calls`, `support_resource_counts`, `support_explicit_measurements`, `support_observable_measurements`, `support_sample_without_measurements`, `fully_specialize`, `noise_support`, `erase_qec` and `disable_qubit_mapping`; `NoiseSupport` is an enum with `erase` (noise ops erased), `supported` (passed as-is) and `unsupported` (kernels rejected), and the default is `erase`.[103]

One important fail-open case is documented verbatim in the Python API source: `cudaq.apply_noise` is "only supported for simulation targets, so it is automatically (and silently) stripped from any programs submitted to hardware targets".[102] Results carry backend-set metadata: `SampleResult` exposes a read-only `annotations` dict, and the constructor documents `annotations={"shots": N}` as an authoritative shot count that may exceed `sum(counts.values())`; `get_total_shots()` and `register_names` are also exposed.[104] 
No automatic method router is documented — the target is chosen by the user.[26][102]

### 6. Quantinuum TKET (`pytket`) — backend constraint reporting without simulation routing

TKET is a compiler/backend abstraction rather than a simulator, and its value here is the constraint schema. `BackendInfo` carries identifying fields (`name`, `device_name`, `version`), hardware constraints (`architecture`, `gate_set`, `n_cl_reg`), feature flags (`supports_fast_feedforward`, `supports_reset`, `supports_midcircuit_measurement`), characterisation maps (`all_node_gate_errors`, `all_edge_gate_errors`, `all_readout_errors` and averaged variants), and a JSON-serialisable `misc` dict with `add_misc`/`get_misc`; `nodes` and `n_nodes` are derived from the architecture.[105]

`Backend` exposes `_supports_shots`, `_supports_counts`, `_supports_state`, `_supports_unitary`, `_supports_density_matrix`, `_supports_expectation` and `_supports_contextual_optimisation`, with matching `supports_*()` properties; it also defines `rebase_pass`, `get_compiled_circuit(s)`, `backend_info`, a result cache with `pop_result`/`empty_cache`, `process_circuit(s)` returning `ResultHandle`s and `get_result(s)` returning `BackendResult`s.[106] The official backend documentation describes `Backend` as the interface between pytket and a device or simulator.[48] 
This is compile-time capability declaration and result-type gating, not runtime automatic simulator selection.[106]

### 7. Amazon Braket local simulator — a "default" alias, not a router

`LocalSimulator(backend: str | BraketSimulator = "default", noise_model=None)` resolves a backend through registered entry points and validates the noise model against the device.[107] AWS documentation states that `"default"`, `backend="default"` and `backend="braket_sv"` are identical and instantiate the noise-free statevector simulator; a density-matrix/noise simulator requires explicitly choosing `backend="braket_dm"`.[54][58] 
`shots=0` means exact computation and sampling is unsupported at zero shots; `max_parallel` and `batch_size` are exposed as run options.[58] The `default` name is therefore an alias for a fixed method rather than automatic selection.

### 8. Prism-Q — an actual circuit-structure auto router in Rust

Prism-Q is the clearest example of full automatic method selection. Its README states that `simulate` "picks a state representation from each circuit's structure" — stabilizer tableau for Clifford, dense statevector for general circuits, and sparse/MPS/product/factored forms where the circuit allows — and that "the result names the backend that ran".[108][67] The Rust API is `simulate(&circuit).seed(42).run()`, with `.backend(BackendKind::...)`, `.noise(...)`, `.limits(...)`, `.initial_state(...)` and `.require_exact()` as builder options and `plan(query)`, `shots(n)`, `sample_counts(n)`, `marginals()`, `expectation_values(obs)` and state diagnostics as terminals.[109]

The auto-dispatch decision tree is documented with concrete predicates and thresholds: terminal-specific routes are tried first (compiled Clifford sampler, stabilizer rank, deterministic Pauli propagation, bounded tensor contraction); then independent blocks at 8+ qubits with the largest block at least 3 qubits below `n` are decomposed; Clifford circuits of 16+ qubits with a block of 2+ go to `FactoredStabilizer`; a Clifford prefix of `max(2n, 16)` gates runs on a stabilizer prefix followed by a statevector tail; circuits with no entangling gates go to `ProductState`; all-Clifford circuits go to `Stabilizer`; above the statevector cap, sparse-friendly circuits or those with at most 128 live entries go to `Sparse` and the rest to `MPS` with bond dimension 256; below the cap, partly independent qubits go to `Factored` and the rest to `Statevector`.[109] The memory cap is half of physical memory (about 29 qubits on a 16 GiB host) with `PRISM_MAX_SV_QUBITS` and sibling overrides, and the density-matrix cap defaults to `floor(cap_sv / 2)` (about 14 qubits on 16 GiB).[111][113]

Classification inputs are therefore circuit structure (Clifford-ness, entanglement presence, independent blocks, Clifford prefix length, sparse-state friendliness), width, requested terminal, shot count, noise model, detected host memory, and explicit limits/overrides; performance crossovers such as `PRISM_GPU_MIN_QUBITS=14` are static defaults with environment overrides, while capability limits such as physical memory are detected at runtime.[109][113] The project documents why: a misdetected cache geometry or device throughput is a silent slowdown no test catches, whereas a wrong static default is reproducible on every host.[109]

Failure behaviour is mostly fail-closed.
`require_exact()` resolves the route from the circuit and errors before allocating; sparse Pauli dynamics is checked again on the finished result because truncation depends on coefficients learned during propagation.[109] `marginals()` returns `BackendUnsupported` rather than fabricating uniform marginals when neither a direct route nor backend probabilities exist, and every backend decline names the backend and gate.[109][112] A documented exception: `initial_state` bypasses the tree, and the source warns that using structure-based branches with an arbitrary start state "returns a wrong answer, not an error", so `initial_state_plan` constrains the route instead.

Provenance is the richest in this survey.
Every result carries `RunMetadata` with `backend` (engine after Auto routing), `exactness` (`Exact` or `Approximate` with a fidelity lower bound), `placement` (`Host`/`Device`), `shots` (`None` for analytic results), `bond` (`peak`/`cap`, with `saturated()`) and `blocks` (per-block engines when `Decomposed`); plans additionally expose `Plan::fallbacks`, `RunMetadata::reason` for a fallback actually taken, and `would_fail` for predictable failures.[81][109] Exactness is read after the run from discarded singular values: an MPS with total discarded weight at or below `1e-24` reports `Exact` at any bond cap, otherwise `Approximate` with `1 - total` as a first-order fidelity lower bound explicitly described as "not a certificate"; the decomposed route takes the weakest exactness, product of bounds, peak bond and device-only-if-all placement.[110] 
Sparse and bounded tensor-network routes report the *route* as Approximate even if nothing was discarded, with a bound of 1.0.[81]

### 9. Maestro — candidate-list routing rather than a circuit analyzer

Maestro is a unified interface over statevector, MPS/MPO, tensor network, stabilizer, extended stabilizer, Pauli propagation and density matrix, with CPU, GPU and MPI engines.[114] Its published default is a CPU statevector and callers normally choose a method explicitly with `SimulatorConfig(simulation_type=...)`; the method guide is a decision table with caveats (stabilizer raises on non-Clifford gates, MPS is approximate once the bond truncates, extended-stabilizer sampling is approximate, exact density matrix is practical only at roughly ten qubits).[114][115] 
The paper behind it claims a predictive runtime model that automatically selects the optimal simulator from circuit structure and available hardware.[80]

The shipped C++ config implements a different, allocation-driven form of automatic selection: `optimization_candidates` is a list of `(SimulatorType, SimulationType)` pairs, `fixed_backend` disables selection, `MayRun` admits only listed candidates under automatic selection, and `ResolveCandidateBackend` probes candidates in order by allocating a register of the requested width and returns the first that can hold it, throwing `No optimization candidate can hold the register` if none can.[119] The config explicitly rejects distribution in a candidate list ("Distribution cannot be an automatic candidate") and notes that sampling reduction is opt-in "while automatic selection lacks a workload-based cost model".[119] Run options include `seed`, `max_bond_dimension`, `singular_value_threshold`, `pp_max_pauli_weight`, `pp_coefficient_threshold`, `gpu_device`, `trajectory_max_memory_mb`, `max_simulators` and `observable_error_tolerance`.[119]

## Comparison of inputs, classification, failure behaviour and provenance

| Project | Automatic routing? | Inputs the method choice consumes | Circuit classification signals | Failure behaviour | Returned provenance / metadata |
|---|---|---|---|---|---|
| Qiskit Aer | Yes, `method="automatic"` over exact methods only; fixed preference order[85] | noise model, `shots`, `num_qubits`, `can_sample`, operation set / save ops, `max_memory_mb`, device[85][120] | Clifford circuit+noise via `validate_method(stabilizer, ...)`; quantum errors + `shots > 2**nq`; operation-set validation[85] | Falls back to statevector so execution fails with a user-facing error; approximate `extended_stabilizer` excluded from auto[85][87] | `method`, `required_memory_mb`, `max_memory_mb`, `max_gpu_memory_mb`, `seed_simulator`, `parallel_*`, `result_types/subtypes`, status[89][116] |
| Cirq | No; caller picks simulator class[12] | `dtype`, `seed`, `split_untangled_states`, requested method call[91][121] | `has_stabilizer_effect(op)` for Clifford support; class choice for mixed state[93][92] | Unsupported ops rejected by chosen simulator; no cross-method fallback[93] | `SimulationTrialResult(params, measurements, final_simulator_state)`; no method/memory fields[90][30] |
| PennyLane | No for simulation; `"best"` only auto-selects the differentiation method[97] | `ExecutionConfig` fields, device options (`max_workers`, `rng`, `prng_key`, `tableau`), `finite_shots`[95][98][97] | TOML `DeviceCapabilities` gate set, measurement/observable support, shot-conditioned filters, Clifford decomposition pipeline[96][98] | `Device.__init_subclass__` rejects mixed preprocessing APIs; capability checks and compile transforms reject unsupported circuits[94][98] | DeviceCapabilities schema; no per-run method/accuracy metadata in the device API[96][94] |
| QuTiP | No; caller picks `sesolve`/`mesolve`/`mcsolve` and `options["method"]` (default `"adams"`)[40] | `method`, `atol`/`rtol`, `seeds`, `target_tol`, `timeout`, `store_states`, `progress_bar`[40][99][101] | RHS type (`Qobj`/`QobjEvo`), `issuper`, `isconstant`, integrator `rhs_format`; no circuit-level Clifford test[40] | `ValueError` on unsupported integrator, `TypeError` on matrix integrator with non-constant RHS; no silent method substitution[40] | `Result.solver`, `Result.options` copy, `stats` with `method`/timings; mcsolve seeds saved and reusable[100][40][99] |
| CUDA-Q | No; explicit `set_target`; precision/target options[26][28] | target name/options (`fp32`/`fp64`, `mgpu`), `set_random_seed`, noise model, `shots`[26][28][102] | target capability flags and `NoiseSupport` enum; no circuit analyzer[103] | Unsupported combinations rejected by config validation; `apply_noise` silently stripped on hardware targets[102][103] | `SampleResult.annotations` (backend-set metadata, authoritative `shots`), `get_total_shots`, `register_names`[104] |
| TKET (`pytket`) | No; compiler/backend abstraction[48] | `BackendInfo` and `Backend.supports_*` flags for compilation and result types[105][106] | gate set, connectivity/architecture, classical registers, mid-circuit/reset/feedforward flags, error maps[105] | Unsupported result types gated by `_supports_*`; passes compile/rebase circuits to target constraints[106] | `BackendInfo` with version, device name, gate set, architecture, error characterisation and `misc`; `ResultHandle`/`BackendResult`[105][106] |
| Braket local | No; `"default"` is an alias for `braket_sv`[54] | `backend`, `noise_model`, `shots`, `max_parallel`, `batch_size`[107][58] | noise-model support checked per device; no structural classification[107] | Noise model rejected on devices that do not support it; zero-shot sampling unsupported[58] | Device/result API; no router metadata[107][58] |
| Prism-Q | Yes, `BackendKind::Auto` with documented decision tree[109] | structure, entanglement, blocks, width, Clifford prefix, live-amplitude count, terminal type, shots, noise, memory caps, limits and env overrides[109][111][113] | Clifford-ness, independence/entanglement, sparse-friendliness (≤128 entries), bond saturation, discarded weight[109][112] | `require_exact()` errors before allocation; `BackendUnsupported` names backend and gate; arbitrary `initial_state` is a documented wrong-answer case[109][112] | `backend`, `exactness` + fidelity bound, `placement`, `shots`, `bond{peak,cap}`, `blocks`, `reason`, `fallbacks`, `would_fail`[81][109][110] |
| Maestro | Partly: candidate-list probing by allocation, not circuit analysis[119] | candidate list, `fixed_backend`, register width, `seed`, truncation/bond tolerances, memory and backend options[119][115] | capability/compatibility tables and candidate allocation success; no structural analyzer in the shipped config[119][115] | Invalid/distributed candidate rejected; no candidate fits → `No optimization candidate can hold the register`; unsupported method/backend combinations throw[119] | Resolved backend pair is fixed into the config after probing; config options record seed and truncation settings[119][115] |

## Design lessons for a local Rust simulator — factual observations only

These are observations about what the surveyed projects actually do, not recommendations.

1. **No established project performs full automatic routing across all the dimensions in the question.** Aer routes by circuit structure, noise and memory but deliberately excludes inexact methods.[85][87] Prism-Q routes by structure, memory and requested terminal and reports exactness after the run, but is a single-project Rust simulator rather than a cross-SDK convention.[109] Maestro's shipped "automatic" path probes candidate backends by allocation and explicitly notes the lack of a workload-based cost model. Cirq, PennyLane, CUDA-Q, TKET, Braket and QuTiP leave simulation-method selection to the caller.

2. **Every router keeps an explicit override.** Aer exposes `method` as an option with an `"automatic"` value; Prism-Q exposes `.backend(BackendKind::...)` beside `Auto`; Maestro keeps `fixed_backend` and a requested pair beside `optimization_candidates`. [2][108][119]

3. **The classification signals actually used are narrow and cheap to compute.** They are: Clifford compatibility (Aer's `validate_method(stabilizer, ...)`; Cirq's `has_stabilizer_effect`; Prism-Q's all-Clifford test), entanglement/independence (Prism-Q's block split and `ProductState` route), live amplitude count (Prism-Q's 128-entry sparse probe), width (Aer's `< 30` noisy-density test; Prism-Q's 8-, 12-, 16- and 18-qubit floors), shot count relative to `2**n`, requested terminal (Prism-Q's separate probability/shot/marginal/expectation routes), noise model shape, and detected memory.[85][93][109]

4. **Memory budgets are expressed as configurable caps derived from detected host memory, not as an accuracy parameter.** Aer computes `MAX_QUBITS_STATEVECTOR` from `psutil` total memory and accepts `max_memory_mb`; Prism-Q derives all caps from a `memory_budget_bytes` default of half of physical memory and exposes per-cap limits and environment overrides.[86][120][111]

5. **Accuracy is handled in two distinct ways.** Aer excludes any non-exact method from automatic selection.[87] Prism-Q admits approximate routes but reports a post-run `exactness` field with a fidelity lower bound from discarded weight, while noting the bound is first-order and not a certificate; Maestro exposes truncation thresholds and documents mirror fidelity as the user-side check.[110][81]

6. **Fail-closed and fail-open patterns coexist.** Fail-closed examples are Aer's fallback-to-statevector error path, QuTiP's `ValueError` on an unknown integrator, Prism-Q's `require_exact()` and `BackendUnsupported`, and Braket/PennyLane device capability rejection.[85][40][109] Fail-open examples are CUDA-Q silently stripping `apply_noise` on hardware targets, Cirq's default `np.complex64` precision, and Prism-Q's documented wrong-answer case for arbitrary initial states with structure-based routes.

7. **Provenance schemas converge on a small set of fields.** Aer returns method, memory figures, seed and parallelisation flags; QuTiP returns solver name, options copy and stats; CUDA-Q returns a backend-written annotations dict; Prism-Q adds placement, exactness/bound, bond peak/cap, per-block engines and the reason a fallback was taken.[89][100][104]

8. **Capability reporting is usually a compile-time contract, not a runtime result.** TKET's `BackendInfo`, PennyLane's TOML-backed `DeviceCapabilities` and CUDA-Q's `CompileTarget` flags are declared before execution and used for validation/compilation; only Prism-Q and Aer attach the resolved method to the executed result.[105][96][103]

## Sources

[2] https://github.com/Qiskit/qiskit-aer/blob/main/qiskit_aer/backends/aer_simulator.py
[5] https://quantum.cloud.ibm.com/docs/en/qiskit/simulate-with-qiskit-aer
[12] https://quantumai.google/cirq/simulate/simulation
[17] https://docs.pennylane.ai/en/stable/code/api/pennylane.devices.Device.html
[19] https://docs.pennylane.ai/en/stable/code/api/pennylane.device.html
[26] https://nvidia.github.io/cuda-quantum/latest/using/backends/sims/svsims.html
[28] https://nvidia.github.io/cuda-quantum/latest/using/backends/sims/tnsims.html
[30] https://quantumai.google/reference/python/cirq/SimulationTrialResult
[40] https://github.com/qutip/qutip/blob/master/qutip/solver/solver_base.py
[45] https://nvidia.github.io/cuda-quantum/latest/api/languages/python_api.html
[48] https://docs.quantinuum.com/tket/api-docs/backends.html
[54] https://docs.aws.amazon.com/braket/latest/developerguide/braket-send-to-local-simulator.html
[58] https://amazon-braket-sdk-python.readthedocs.io/en/stable/_apidoc/braket.devices.local_simulator.html
[67] https://docs.rs/crate/prism-q/latest/source/README.md
[73] https://qutip.readthedocs.io/en/latest/guide/dynamics/dynamics-monte.html
[80] https://arxiv.org/abs/2512.04216
[81] https://abecoull.github.io/prism-q/architecture/engine.html
[85] https://github.com/Qiskit/qiskit-aer/blob/main/src/controllers/aer_controller.hpp
[86] https://github.com/Qiskit/qiskit-aer/blob/main/qiskit_aer/backends/backend_utils.py
[87] https://github.com/Qiskit/qiskit-aer/blob/main/releasenotes/notes/0.5/automatic-method-930a74f765b9a94c.yaml
[88] https://github.com/Qiskit/qiskit-aer/blob/main/releasenotes/notes/0.14/fix_automethod_stabilizer-90963b34bd5b4439.yaml
[89] https://github.com/Qiskit/qiskit-aer/blob/main/src/framework/results/experiment_result.hpp
[90] https://github.com/quantumlib/Cirq/blob/main/cirq-core/cirq/sim/simulator.py
[91] https://github.com/quantumlib/Cirq/blob/main/cirq-core/cirq/sim/simulator_base.py
[92] https://github.com/quantumlib/Cirq/blob/main/cirq-core/cirq/sim/density_matrix_simulator.py
[93] https://github.com/quantumlib/Cirq/blob/main/cirq-core/cirq/sim/clifford/clifford_simulator.py
[94] https://github.com/PennyLaneAI/pennylane/blob/main/pennylane/devices/device_api.py
[95] https://github.com/PennyLaneAI/pennylane/blob/main/pennylane/devices/execution_config.py
[96] https://github.com/PennyLaneAI/pennylane/blob/main/pennylane/devices/capabilities.py
[97] https://github.com/PennyLaneAI/pennylane/blob/main/pennylane/devices/default_qubit.py
[98] https://github.com/PennyLaneAI/pennylane/blob/main/pennylane/devices/default_clifford.py
[99] https://github.com/qutip/qutip/blob/master/qutip/solver/mcsolve.py
[100] https://github.com/qutip/qutip/blob/master/qutip/solver/result.py
[101] https://github.com/qutip/qutip/blob/master/doc/guide/dynamics/dynamics-options.rst
[102] https://github.com/NVIDIA/cuda-quantum/blob/main/docs/sphinx/api/languages/python_api.rst
[103] https://github.com/NVIDIA/cuda-quantum/blob/main/cudaq/lib/Target/python/_target.py
[104] https://github.com/NVIDIA/cuda-quantum/blob/main/python/runtime/common/py_SampleResult.cpp
[105] https://github.com/CQCL/tket/blob/main/pytket/pytket/backends/backendinfo.py
[106] https://github.com/CQCL/tket/blob/main/pytket/pytket/backends/backend.py
[107] https://github.com/aws/amazon-braket-sdk-python/blob/main/src/braket/devices/local_simulator.py
[108] https://github.com/AbeCoull/prism-q/blob/main/README.md
[109] https://github.com/AbeCoull/prism-q/blob/main/docs/architecture/engine.md
[110] https://github.com/AbeCoull/prism-q/blob/main/docs/architecture/backends.md
[111] https://github.com/AbeCoull/prism-q/blob/main/docs/getting-started/choosing-a-backend.md
[112] https://github.com/AbeCoull/prism-q/blob/main/docs/guides/capabilities.md
[113] https://github.com/AbeCoull/prism-q/blob/main/docs/guides/performance.md
[114] https://github.com/QoroQuantum/maestro
[115] https://qoroquantum.github.io/maestro/user-guide/choosing-a-method.html
[116] https://github.com/Qiskit/qiskit-aer/blob/main/src/simulators/circuit_executor.hpp
[118] https://github.com/Qiskit/qiskit-aer/blob/main/qiskit_aer/aerprovider.py
[119] https://github.com/QoroQuantum/maestro/blob/main/Execution/SimulatorConfig.h
[120] https://github.com/Qiskit/qiskit-aer/blob/main/src/framework/config.hpp
[121] https://github.com/quantumlib/Cirq/blob/main/cirq-core/cirq/sim/state_vector_simulator.py
