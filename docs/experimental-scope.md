# Experimental scope

The supported simulator surface is the Rust library, CLI REPL, Python bindings,
algorithms, noise models, chemistry slice, QEC utilities and QML research layer.

The following are **not** part of that surface:

- `hardware::ibm`, `hardware::ionq`, `hardware::rigetti` — provider scaffolds.
  Their trait methods return `UnsupportedOperation`; there is no device
  discovery, credential handling or job submission. Under feature flags they
  are also reachable through `quantumforge::experimental::hardware::*`, which
  exists to make the support status explicit.
- The `gpu` feature — not compiled in CI because `cudarc` needs a local CUDA
  installation. Treat results from it as unverified unless the environment is
  documented.

None of these should be cited as platform capability. The roadmap in
[`roadmap.md`](roadmap.md) explicitly excludes them.
