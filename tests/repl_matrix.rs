//! Coverage matrix for the interactive REPL.
//!
//! `tests/repl.rs` locks in the semantics of individual commands. This file is
//! the complementary breadth sweep: every dispatch arm in `src/repl/state.rs`
//! is driven at least once, plus the validation / usage branches that only fire
//! on malformed input. Each `#[test]` pipes one command script through the real
//! `qf` binary so the live-state plumbing is exercised exactly as a user would
//! hit it.

use std::io::Write;
use std::process::{Command, Stdio};

fn run_qf(lines: &[&str]) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qf"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn qf");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for line in lines {
            writeln!(stdin, "{line}").expect("write stdin");
        }
    }
    let output = child.wait_with_output().expect("wait qf");
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    combined.push_str(&String::from_utf8_lossy(&output.stderr));
    assert!(
        !combined.contains("panicked at"),
        "REPL panicked on script:\n{combined}"
    );
    combined
}

/// Circuit construction, execution and the pure-state inspection commands.
#[test]
fn pure_state_command_matrix() {
    let out = run_qf(&[
        "help",
        "qubits 3",
        "add H[0]",
        "add CNOT[0,1]",
        "add Rx[0.5,2]",
        "add CZ[1,2]",
        "add SWAP[0,2]",
        "add Measure[0,0]",
        "circuit",
        "draw",
        "layers",
        "census",
        "run",
        "state",
        "probs",
        "shots 64 42",
        "shots-noise 64 42",
        "expect X 0",
        "expect Y 1",
        "expect Z 2",
        "expz 0",
        "bloch 0",
        "bloch 1",
        "purity",
        "entropy",
        "ptrace 0,1",
        "mix",
        "state",
        "probs",
        "qubits 2",
        "clear",
        "circuit",
        "quit",
    ]);
    assert!(!out.is_empty(), "REPL produced no output");
    assert!(!out.contains("panicked at"), "REPL panicked:\n{out}");
}

/// Density-matrix commands: noise channels, thermal states, partial traces.
#[test]
fn density_and_channel_matrix() {
    let out = run_qf(&[
        "qubits 2",
        "add Ry[Pi/2,0]",
        "add H[1]",
        "noisy",
        "state",
        "probs",
        "purity",
        "entropy",
        "ptrace 0",
        "ptrace 1",
        "channel dep 0 0.1",
        "channel ad 0 0.2",
        "channel pd 0 0.3",
        "channel th 0 0.2 1.0",
        "thermal",
        "thermal tfim",
        "thermal tfim 2.0",
        "run",
        "noisy",
        "bloch 0",
        "mix",
        "qubits 1",
        "channel dep 0 0.05",
        "quit",
    ]);
    assert!(out.contains("purity"), "density inspection:\n{out}");
}

/// Algorithmic command family: gradients, VQE, QML, QTM, MBQC, annealing,
/// QAOA transfer, TEBD/DMRG tensor networks and QEC codes. Sizes are kept
/// deliberately small so the instrumented build stays fast.
#[test]
fn algorithm_command_matrix() {
    let out = run_qf(&[
        "qubits 4",
        "add H[0]",
        "add Ry[0.3,1]",
        "run",
        "gradient X 0",
        "gradient X 0 shift",
        "gradient Y 0 adjoint",
        "gradient Z 0 backprop",
        "gradient Z 0 fd",
        "vqe tfim",
        "vqe h2",
        "vqe-subscore budget=200 shots=16",
        "train regression {0,1, 1,0} nfeat=1 epochs=2 lr=0.1",
        "train classify {0,1, 1,0} nfeat=1 epochs=2 lr=0.1",
        "qnn",
        "qnn {0.0,1.0, 1.0,0.5}",
        "qtm counter",
        "qtm scan",
        "qtm erase",
        "mbqc",
        "mbqc edges=0-1,1-2 qubits=3",
        "anneal ising",
        "anneal tfim",
        "anneal heisenberg",
        "anneal xxz",
        "anneal hubbard",
        "qaoa-transfer donor=4 acceptor=4 p=2 iters=5 layers=1 sweeps=1",
        "qaoa-angles donor",
        "qaoa-angles transferred",
        "qaoa-angles optimized",
        "qaoa-layers",
        "qaoa-layer 1",
        "gas 4",
        "tebd 4",
        "tebd-correl 1",
        "tebd-correl-all",
        "tebd-sites",
        "dmrg 4",
        "dmrg-correl 1",
        "qec-code bitflip",
        "qec-code phaseflip",
        "qec-code shor",
        "qec-code steane",
        "qec-code surface",
        "qec-encode bitflip",
        "qec-syndrome",
        "qec-recover 0",
        "cuda",
        "gpu",
        "quit",
    ]);
    assert!(out.contains("qubits=4"), "live state kept:\n{out}");
}

/// Symbolic-math commands plus the validation arms of the argument parsers.
#[test]
fn symbolic_and_validation_branches() {
    let out = run_qf(&[
        "eval 2 + 3*Pi",
        "eval 1/2",
        "simplify (x + x)",
        "diff x*x",
        "diff sin(x)",
        "pauli X",
        "pauli 2*Y",
        "pauli I+Z",
        "assume x",
        "simplify sqrt(x^2)",
        // --- malformed input: each of these must be rejected, not crash ---
        "qubits 0",
        "qubits 99",
        "qubits notanumber",
        "add",
        "add NOTAGATE[0]",
        "add H[99]",
        "channel",
        "channel bogus 0 0.1",
        "channel dep 0",
        "expect",
        "expect W 0",
        "expect X 99",
        "gradient",
        "gradient Q 0",
        "shots",
        "shots 10",
        "bloch",
        "bloch 99",
        "ptrace",
        "ptrace 99",
        "eval",
        "eval 1 +",
        "simplify",
        "diff",
        "pauli",
        "assume",
        "vqe",
        "train",
        "qec-code bogus",
        "qec-encode bogus",
        "qec-recover",
        "mbqc bogus=1",
        "anneal bogus",
        "qaoa-angles bogus",
        "qaoa-layer 99",
        "tebd-correl 99",
        "dmrg-correl 99",
        "unknown-command",
        "quit",
    ]);
    assert!(out.contains("usage"), "usage hints missing:\n{out}");
}
