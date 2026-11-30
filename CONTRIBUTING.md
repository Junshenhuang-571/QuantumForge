# Contributing to QuantumForge

Thank you for your interest in contributing!

## Development Setup

```bash
git clone https://github.com/Junshenhuang-571/QuantumForge.git
cd QuantumForge
cargo build
cargo test
```

For a guided first-run walkthrough, see [docs/getting-started.md](docs/getting-started.md).

New contributors should start with [`docs/good-first-issues.md`](docs/good-first-issues.md).
Comment on the issue you choose so two people do not do the same work. The
[QC-Devs integration proposal](docs/qcdevs-integration-proposal.md) describes
the ecosystem project we most want outside help with.

## Honest verification rules

- Do not claim a result without a command that reproduces it.
- Record negative results in the artifact or CHANGELOG; do not delete them.
- Public items need doc comments because the crate uses `#![deny(missing_docs)]`.
- A new public module must be referenced by a test or example; the
  `module-coverage` CI job enforces this.
- Keep claims bounded: this is a classical simulator, not a hardware backend
  or a general AI framework.

## Local workflow

```bash
cargo fmt --all
cargo clippy --all-targets -- -D warnings
cargo test --workspace --lib --tests
cargo bench
```

## Benchmarking and performance validation

Use benchmarks for meaningful performance-sensitive work:

```bash
cargo bench --bench core
cargo run --example gpu_bench --features gpu
```

If you are changing numerical algorithms, tensor-network routines, or backend kernels, include benchmark evidence alongside the code change.

## Guidelines

- All code must pass `cargo fmt`, `cargo clippy -- -D warnings`, and `cargo test`
- Add tests for new functionality
- Update documentation for public API changes
- Keep commits focused and atomic
- Follow the [API stability policy](API_STABILITY.md) for public API changes
- Use the repository issue forms to report bugs or propose features
- Update `CHANGELOG.md` for user-visible changes

## Pull Request Process

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Run `cargo test` and `cargo clippy -- -D warnings`
5. Submit a PR with a clear description

## Code of Conduct

Be respectful and constructive. We follow the [Rust Code of Conduct](https://www.rust-lang.org/policies/code-of-conduct).

## Hardware-Specific Testing

- GPU features: `cargo test --features gpu` (NVIDIA) or `--features cuda`
- macOS: Metal support is planned; contributions welcome
- AMD/Intel GPUs: ROCm/HIP and oneAPI contributions welcome

CI runs on Linux, Windows, and macOS. GPU tests run locally only (no GPU in CI).
