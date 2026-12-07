# Test coverage

Two different questions, two different tools. Line coverage says how much of a
module is exercised; the module check says whether a module is exercised **at
all**. The second question is the expensive one: `stabilizer` had no test file
referencing it and shipped seven bugs, four of them silent wrong answers rather
than panics.

## Module coverage gate

`scripts/module_test_coverage.py` lists public modules that nothing under
`tests/`, `examples/` or `python/` mentions, and CI fails on any:

```bash
python scripts/module_test_coverage.py --fail
```

It is a proxy — a mention is not an assertion — but it catches the zero case
cheaply. Current state: **37 public modules, none at zero**, with `serialize` and
`python` reached through `Circuit::{to_json, from_json}` and the Python binding
scripts respectively (both listed explicitly in the script rather than implied).

## Line coverage

One `cargo tarpaulin --lib --tests --out Stdout --timeout 600` run on `main`
commit `64d5040`, 2026-12-07. Toolchain rustc 1.95.0-nightly
(de6d33c03 2026-01-28), Windows, debug profile, default features. `--lib
--tests` covers library unit tests and integration suites; examples and
doctests are **not** included. The 600-second timeout is mandatory rather than
cosmetic: the first attempt at the default 60-second limit failed on
`pauli_native_step_scales_to_the_surface_code`, and at 600 seconds the run
completes in about 31 minutes.

**Overall: 77.02% — 14628 of 18993 lines.**

> The worktree carried one uncommitted edit during this run (`src/bin/main.rs`,
> CLI overwrite-policy guard). `--lib --tests` does not build binary targets, so
> that file is outside the measured denominator.

> Tarpaulin reported `+0.01%` relative to its own previous baseline. Percentages
> from other commits, branches or toolchains are not directly comparable: the
> denominator moved 16952 → 17717 → 18993 lines as QML, reservoir, experiment,
> compiler and assurance code was added. Compare absolute `covered/total` too.

### Previous run (2026-11-30)

The campaign before this one ran on `main` commit `2fe6920`, 2026-11-30, with
the same command, toolchain and platform: **74.52% — 13203 of 17717 lines**,
reported by tarpaulin as `+1.04%` against *its* predecessor. Between the two
runs the crate gained 1276 instrumented lines and 1425 covered lines, a net
+2.50 percentage points. The per-module tables below are the 2026-11-30
snapshot: the 2026-12-07 run reported the aggregate only, so module counts were
not re-derived and must not be attributed to `64d5040`.

### Lowest coverage

Counts in this section and the two that follow are the 2026-11-30 snapshot
(commit `2fe6920`); see the note above.

| file | covered/total | note |
|---|---|---|
| `src/hardware.rs` | 114/234 | provider scaffolds behind feature flags |
| `src/repl/state.rs` | 1179/2207 | 2207 lines of dispatch |
| `src/bin/main.rs` | 527/965 | CLI paths only partly exercised |
| `src/mbqc.rs` | 281/513 | measurement-based QC |
| `src/qec/surface.rs` | 159/277 | long-tail decoder paths |
| `src/algorithms.rs` | 395/636 | 15 builder tests exist; many helpers remain |

`src/qec/mwpm.rs` is no longer in this table: it moved from 94/243 to
**124/131 (94.7%)** after the public-API assurance tests. The decoder is still
documented as a heuristic, not a general exact decoder.

`src/algorithms.rs` is no longer "untested": `tests/algorithms.rs` adds 15 tests,
and `tests/qft_qpe.rs` verifies the corrected QFT/QPE conventions. The remaining
uncovered lines are mostly helper branches, not the QFT/QPE defect that was
fixed in commit `a643860`.

### New QML surfaces

| file | covered/total | |
|---|---|---|
| `src/experiment.rs` | 25/25 | full provenance round-trip |
| `src/qrc.rs` | 120/131 | reservoir and ridge readout |
| `src/qml.rs` | 257/300 | kernels, PSD repair, QFIM and QNG |
| `src/noise_model.rs` | 214/245 | unchanged from the earlier campaign |
| `src/chemistry.rs` | 366/389 | unchanged from the earlier campaign |

### Highest coverage

`qec/gf2.rs` 86/86, `experiment.rs` 25/25, `simulation_plan.rs` 20/23,
`subscore.rs` 464/469 (98.9%), `qaoa_transfer.rs` 293/299 (98.0%),
`qec/codes.rs` 131/134, `noisy_optimizer.rs` 145/149, `collisional.rs` 31/32,
`mps_qaoa.rs` 213/223, `thermal.rs` 134/142, `stabilizer.rs` 116/130 (89.2%),
`qrc.rs` 120/131 (91.6%), `qml.rs` 257/300 (85.7%).

`NumericIrError::UnsupportedScalarExpression` is documented as unreachable:
`ScalarExpr` is a closed enum of thirteen variants and `lower_scalar` handles all
thirteen. Do not write a test asserting it.

Reproduce with:

```bash
cargo install cargo-tarpaulin --locked
cargo tarpaulin --lib --tests --out Stdout --timeout 600
```

The run takes roughly 30 minutes because every test binary is rebuilt with
instrumentation.
