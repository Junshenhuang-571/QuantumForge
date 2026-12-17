# Roadmap

Focus: a local, reproducible quantum-ML and open-quantum-system toolkit whose
claims are backed by tests, not by adjectives.

This roadmap states what is next and how each item is known to be finished. It
is not a catalogue of every module — `docs/README.md` indexes the
documentation, and `CHANGELOG.md` records what has shipped. The previous
three-month version listed the 0.2.10 wheel, the QNG optimizer and the NARMA
benchmark as future work; all three have shipped, so it has been rewritten
rather than extended.

## Now: land the monitored-circuits research line

The DMPK / monitored-circuit module is the crate's most thoroughly verified
physics, and it is the reason the 0.3.x series exists.

- **Release 0.3.1.** `Cargo.toml` already declares it; the published crate is
  0.3.0. `MeanFieldDensity`, `short_time_level_density`, `short_time_support`,
  `uniform_ansatz_support` and `improved_pair_normalization` are public and
  tested but unpublished.
- **Keep the verification claims honest.** Every density equation in the module
  is checked against at least one analytically independent prediction, and each
  doc comment labels which steps are derivations and which are approximations.
  A claim whose only support is the solver's own output is not a claim.
- **Plot capability in the example, not a separate binary.**
  `examples/monitored_circuits.rs` prints the semicircle-to-square crossover as
  an ASCII profile, because a table of floats hides exactly the thing the
  crossover is about.

Evidence of completion: the released version's numbers regenerate from one
command, and `cargo run --example monitored_circuits` shows the crossover
without further explanation.

## Next: make the physics reachable

The module is verified but its entry points are thin, and an equation nobody
can run is not a result.

- ~~**REPL access to the crossover.**~~ Done: `density [n=N] [s=S]` holds the
  solve in the session, with `sweep` and `support` sub-commands reading it, and
  the profile rendered on one shared axis. `qf` had commands for entropy, VQE,
  thermal states and QEC but none for the density of states; that gap is closed.
- **A REPL command for the gap Fokker-Planck solver.** The same live-state
  treatment applied to `GapFokkerPlanck`, which currently runs only in the
  example. The pattern is established and this is the next instance of it.
- **Refresh `docs/coverage.md`.** The line-coverage record predates 0.3.1 and
  is the page the README cites.
- **A named outside contribution.** `docs/good-first-issues.md` lists six
  issues; none has a non-maintainer author yet.

Evidence of completion: one merged PR authored outside the maintainer, or a
documented mentor/student pairing.

## Then: interoperability, on the seam the project already has

- **The QC-Devs integral adapter (issue #7).** Other integral providers can
  plug in through `ElectronIntegrals::from_arrays`; the library-specific
  adapter remains open and is the smallest ecosystem-facing seam in the crate.

Evidence of completion: the adapter lands with a test that round-trips one
molecule's integrals from a non-library provider.

## Explicitly out of scope

- Hardware submission and provider integrations.
- GPU verification: `gpu` needs the CUDA toolkit to build and neither feature
  is CI-covered. No untested kernel ships.
- New model families (QCBM, quantum GANs) before the existing ones are
  reachable.
- First-principles chemistry beyond the bounded H/He slice.
- Fluctuation theory for the mean-field density (the paper's Eqs. 139-141),
  which needs the 2D correlation function and is a research project rather than
  an afternoon.