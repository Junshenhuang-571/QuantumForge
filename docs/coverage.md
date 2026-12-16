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
cheaply. Current state: **41 public modules, none at zero**, with `serialize` and
`python` reached through `Circuit::{to_json, from_json}` and the Python binding
scripts respectively (both listed explicitly in the script rather than implied).
The four modules added since the counts were last written are `monitored_circuits`,
with `tests/monitored_circuits.rs` and now `examples/monitored_circuits.rs`.

> **The line-coverage percentages below are from commit `621e7ac` (2026-12-07) and
> are stale as of the DMPK work.** They have deliberately not been refreshed: a
> tarpaulin run takes about 40 minutes and no campaign has been run since, so any
> updated figure quoted here would be invented. What has changed on the source side
> since that run, all of it in `src/monitored_circuits.rs`, is recorded below. The
> `stabilizer` precedent this whole document exists for — seven bugs in a module with
> no test file — is the reason not to write a plausible number instead of a measured
> one.

## Line coverage

One `cargo tarpaulin --lib --tests --out Stdout --timeout 600` run on `main`
commit `621e7ac`, 2026-12-07. Toolchain rustc 1.95.0-nightly
(de6d33c03 2026-01-28), Windows, debug profile, default features. `--lib
--tests` covers library unit tests and integration suites; examples and
doctests are **not** included. The 600-second timeout is mandatory rather than
cosmetic: the first attempt at the default 60-second limit failed on
`pauli_native_step_scales_to_the_surface_code`, and at 600 seconds the run
completes in about 40 minutes.

**Overall: 87.41% — 16624 of 19018 lines**, Wilson 95% CI [86.93, 87.88].

> Denominator hygiene. Tarpaulin counts every `.rs` file it can reach, including
> files a build script wrote. An earlier campaign the same day left a scratch
> target directory (`target_verify/`) whose two generated `codegen.rs` files —
> 128 lines, zero coverage by construction — were being folded into the
> denominator. That directory was removed before this run, so the denominator
> here is source-only and 128 lines smaller than the previous report. Reproduce
> with a clean target tree, or the percentage drifts without the code changing.

> The worktree carried one uncommitted edit during this run (`src/bin/main.rs`,
> CLI overwrite-policy guard). `--lib --tests` does not build binary targets, so
> that file is outside the measured denominator.

### Previous run (2026-12-07, commit `64d5040`)

The campaign earlier the same day reported **77.02% — 14628 of 18993 lines**
(CI [76.41, 77.61]) with the identical command, toolchain and platform. Against
it this run adds **+10.39 percentage points**, 1996 covered lines and 25
instrumented lines, the denominator growth being the QASM arity validation
added in `621e7ac`. Module counts were not re-derived for that campaign and must
not be attributed to it.

### Original baseline (2026-11-30, commit `2fe6920`)

The first campaign of this series ran on `main` commit `2fe6920`, 2026-11-30,
with the same command, toolchain and platform: **74.52% — 13203 of 17717
lines**, reported by tarpaulin as `+1.04%` against *its* predecessor. The crate
has since gained 1301 instrumented lines and 3421 covered lines, a net **+12.89
percentage points**.

> Percentages from other commits, branches or toolchains are not directly
> comparable: the denominator moved 16952 → 17717 → 18993 → 19018 lines as QML,
> reservoir, experiment, compiler and assurance code was added. Compare absolute
> `covered/total` too.

### What moved between 77.02% and 87.41%

Commit `621e7ac` is test-only apart from one library file. Twelve integration
suites were added (1692 insertions): `tests/repl_matrix.rs` and
`tests/repl_deep.rs` drive the REPL command surface through the real `qf`
binary; `tests/cli_matrix.rs` and `tests/cli_device.rs` exercise the CLI option
matrix and the `--topology` device paths; `tests/api_breadth.rs`,
`tests/exact_core.rs`, `tests/linear_extra.rs`, `tests/analytic_extra.rs`,
`tests/modules_extra.rs`, `tests/qec_extra.rs`, `tests/qasm_errors.rs` and
`tests/render_extra.rs` reach public APIs that no earlier test referenced —
`ExactStateVector`, the `Ket`/`Bra`/`Operator`/`SparseOperator` family, the
symbolic analysis core, MBQC compilation, HHL and Shor entry points, rotated
surface-code search, and `Circuit::to_svg`.

One library change rides along, and it is a correctness fix rather than a
coverage device: `src/qasm.rs` now rejects a builtin gate applied to the wrong
number of qubits, and a parameterised gate given the wrong number of parameters,
with a `QasmError` instead of panicking on an out-of-range index. `rz q[0]` and
`ccx q[0], q[1]` previously aborted; both are now rejected by the parser and
covered by `tests/qasm_errors.rs`.

### Lowest coverage

Same campaign as the aggregate (`621e7ac`, 2026-12-07); counts are per file.

| file | covered/total | rate | note |
|---|---|---|---|
| `src/hardware.rs` | 170/234 | 72.7% | provider scaffolds behind feature flags |
| `src/tensor_network.rs` | 654/845 | 77.4% | MPS/DMRG long tail, VRAM introspection |
| `src/qasm.rs` | 444/568 | 78.2% | grammar errors and IR validation branches |
| `src/gradients.rs` | 149/188 | 79.3% | finite-difference helpers |
| `src/algorithms.rs` | 508/636 | 79.9% | 15 builder tests exist; many helpers remain |
| `src/repl/state.rs` | 1838/2207 | 83.3% | 2207 lines of command dispatch |
| `src/analytic.rs` | 1434/1704 | 84.2% | simplifier and assumption branches |

`src/qec/mwpm.rs` and `src/mbqc.rs` left this table: they moved to **125/131
(95.4%)** and **480/513 (93.6%)** once the public-API suites reached the
decoder and the MBQC compiler. The decoder is still documented as a heuristic,
not a general exact decoder.

`src/algorithms.rs` is no longer "untested": `tests/algorithms.rs` adds 15 tests,
`tests/qft_qpe.rs` verifies the corrected QFT/QPE conventions, and
`tests/api_breadth.rs` now drives the Shor and HHL entry points. The remaining
uncovered lines are mostly helper branches, not the QFT/QPE defect that was
fixed in commit `a643860`.

### Highest coverage

`qec/gf2.rs` 86/86, `experiment.rs` 25/25, `qec/codes.rs` 134/134,
`subscore.rs` 464/469 (98.9%), `qaoa_transfer.rs` 293/299 (98.0%),
`noisy_optimizer.rs` 145/149 (97.3%), `collisional.rs` 31/32 (96.9%),
`mps_qaoa.rs` 216/223 (96.9%), `qec/mwpm.rs` 125/131 (95.4%),
`thermal.rs` 134/142 (94.4%), `mbqc.rs` 480/513 (93.6%), `qec/surface.rs`
258/277 (93.1%), `chemistry.rs` 414/447 (92.6%), `qrc.rs` 204/222 (91.9%),
`stabilizer.rs` 116/130 (89.2%).

`NumericIrError::UnsupportedScalarExpression` is documented as unreachable:
`ScalarExpr` is a closed enum of thirteen variants and `lower_scalar` handles all
thirteen. Do not write a test asserting it.

### What changed on the source side since `621e7ac`

Not measured — listed so the next campaign knows what moved and can size the run.
All of it is in `src/monitored_circuits.rs`, `tests/monitored_circuits.rs` and
`examples/monitored_circuits.rs`.

- `improved_long_time_pdf_z1_z2` gained a normalization fix and a test that
  integrates it over the ordered chamber, which is where the previous
  normalization error was visible.
- `FokkerPlanck2D`'s D₂ drift sign was corrected; `GapFokkerPlanck` was added as
  a derived one-coordinate closure; and a cross-check test now evolves both and
  compares their mean gaps. That test is the reason the D₂ sign error was found
  at all, so it should show as covering a line range that previously passed with
  a wrong value.
- `improved_pair_normalization` replaced `improved_pair_validity`, which claimed
  to report a normalization bound and did not.

Two of those are correctness fixes in code the previous campaign counted as
covered, which is the case `stabilizer` is quoted for at the top of this file:
line coverage was high and the answers were wrong.

Reproduce with:

```bash
cargo install cargo-tarpaulin --locked
cargo tarpaulin --lib --tests --out Stdout --timeout 600
```

The run takes roughly 40 minutes because every test binary is rebuilt with
instrumentation.
