# Installation

QuantumForge has two supported entry points: the Rust crate and the Python wheel.

## Python

Use Python 3.8 or newer. A prebuilt wheel for Windows x86_64 is in `dist/`:

```sh
python -m pip install dist/quantumforge-0.2.10-cp38-abi3-win_amd64.whl
python -c "import quantumforge as qf; print(len(qf.__all__))"
```

The local version is 0.2.10. A PyPI release is not yet verified; do not assume
`pip install quantumforge` gives this version. To build a wheel from source:

```sh
cargo install maturin
maturin build --release --out dist --manifest-path Cargo.toml
```

To build a source distribution:

```sh
maturin sdist --out dist
```

## Rust

Published crate (`quantumforge` on crates.io):

```toml
[dependencies]
quantumforge = "0.3.2"
```

Building from a source checkout:

```sh
cargo install --path .
```

The CLI binary is `qf`. Run `qf` for the REPL and `qf --help` for batch commands.

## Verification

After installing the wheel, run the packaged checks from a directory that does
not contain the source `python/` folder:

```sh
python test_exports.py
python test_api.py
python smoke_test.py
```

See `docs/qml-benchmark.md` for a reproducible end-to-end experiment.
