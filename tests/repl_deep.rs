//! Deep REPL coverage: parameter-variant sweeps for every documented command.
//!
//! Each test drives the real `qf` binary through stdin, mirroring `tests/repl.rs`,
//! and only pins "typed input is accepted without panic" plus a few structural
//! expectations. The goal is behavioural breadth over the whole dispatch table.

use std::io::Write;
use std::process::{Command, Stdio};

fn run_qf(lines: &[&str]) -> String {
    let mut child = Command::new(env!("CARGO_BIN_EXE_qf"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn qf repl");
    {
        let stdin = child.stdin.as_mut().expect("stdin");
        for line in lines {
            writeln!(stdin, "{line}").expect("write repl line");
        }
    }
    let out = child.wait_with_output().expect("repl output");
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    text.push_str(&String::from_utf8_lossy(&out.stderr));
    assert!(!text.contains("panicked at"), "REPL panicked:\n{text}");
    text
}

fn run_session(lines: &[String]) {
    let refs: Vec<&str> = lines.iter().map(String::as_str).collect();
    let out = run_qf(&refs);
    assert!(!out.trim().is_empty(), "REPL produced no output");
}

/// Every gate form the REPL `add` parser accepts, on a 4-qubit register.
#[test]
fn add_gate_variants() {
    let mut lines = vec![
        "qubits 4".to_string(),
        "add X[0]".into(),
        "add Y[1]".into(),
        "add Z[2]".into(),
        "add H[3]".into(),
        "add S[0]".into(),
        "add Sdg[0]".into(),
        "add S†[0]".into(),
        "add T[1]".into(),
        "add Tdg[1]".into(),
        "add T†[1]".into(),
        "add Rx[0.5,0]".into(),
        "add Ry[0.5,1]".into(),
        "add Rz[0.5,2]".into(),
        "add Rx[-0.25,3]".into(),
        "add CNOT[0,1]".into(),
        "add CZ[1,2]".into(),
        "add SWAP[2,3]".into(),
        "add Measure[0,0]".into(),
        "circuit".into(),
        "draw".into(),
        "layers".into(),
        "census".into(),
        "run".into(),
        "state".into(),
        "probs".into(),
        "quit".into(),
    ];
    lines.shrink_to_fit();
    run_session(&lines);
}

/// Measurement / sampling knobs, including repeated `run` and noise paths.
#[test]
fn sampling_and_noise_variants() {
    run_session(&[
        "qubits 3".into(),
        "add H[0]".into(),
        "add CNOT[0,1]".into(),
        "add CNOT[1,2]".into(),
        "run".into(),
        "shots 64 7".into(),
        "shots 1 0".into(),
        "shots 512 42".into(),
        "noisy".into(),
        "shots-noise 64 7".into(),
        "shots-noise 32 0".into(),
        "state".into(),
        "probs".into(),
        "mix".into(),
        "ptrace 0".into(),
        "ptrace 0,2".into(),
        "ptrace 0,1,2".into(),
        "purity".into(),
        "entropy".into(),
        "quit".into(),
    ]);
}

/// Observatory commands across axes and every qubit index.
#[test]
fn observables_and_bloch_variants() {
    let mut lines = vec![
        "qubits 4".to_string(),
        "add H[0]".into(),
        "add Rx[1.1,2]".into(),
    ];
    for axis in ["X", "Y", "Z"] {
        for q in 0..4 {
            lines.push(format!("expect {axis} {q}"));
            lines.push(format!("gradient {axis} {q}"));
        }
    }
    for q in 0..4 {
        lines.push(format!("bloch {q}"));
    }
    lines.push("expz".into());
    lines.push("expz 0".into());
    lines.push("quit".into());
    run_session(&lines);
}

/// Noise-channel constructors: all four kinds, with and without beta.
#[test]
fn channel_variants() {
    let mut lines = vec![
        "qubits 2".to_string(),
        "add H[0]".into(),
        "run".into(),
        "noisy".into(),
    ];
    for kind in ["dep", "ad", "pd", "th"] {
        lines.push(format!("channel {kind} 0.1 0.2"));
        lines.push(format!("channel {kind} 0.3 0.05 0.7"));
        lines.push("state".into());
        lines.push("purity".into());
        lines.push("entropy".into());
    }
    for ham in ["tfim", "zz", "heisenberg", "xxz"] {
        lines.push(format!("thermal {ham}"));
        lines.push(format!("thermal {ham} 0.5"));
    }
    lines.push("thermal".into());
    lines.push("quit".into());
    run_session(&lines);
}

/// Variational and training commands.
#[test]
fn variational_variants() {
    run_session(&[
        "qubits 3".into(),
        "add Ry[0.3,0]".into(),
        "add CNOT[0,1]".into(),
        "add Ry[0.7,1]".into(),
        "vqe tfim".into(),
        "vqe zz".into(),
        "vqe heisenberg".into(),
        "vqe-subscore".into(),
        "train regression".into(),
        "train classify".into(),
        "qnn".into(),
        "qnn data".into(),
        "gradient Z 0".into(),
        "quit".into(),
    ]);
}

/// QTM machine variants and cell expansions.
#[test]
fn qtm_variants() {
    run_session(&[
        "qtm".into(),
        "qtm counter".into(),
        "qtm counter 2".into(),
        "qtm counter 3".into(),
        "qtm scan".into(),
        "qtm scan 2".into(),
        "qtm erase".into(),
        "qtm erase 3".into(),
        "quit".into(),
    ]);
}

/// MBQC pattern specifications.
#[test]
fn mbqc_variants() {
    run_session(&[
        "mbqc".into(),
        "mbqc qubits=6".into(),
        "mbqc qubits=8 edges=0-1,1-2,2-3".into(),
        "mbqc pattern=H".into(),
        "mbqc qubits=6 pattern=cnot".into(),
        "quit".into(),
    ]);
}

/// Annealing Hamiltonians.
#[test]
fn anneal_variants() {
    let mut lines = vec!["qubits 3".to_string()];
    for name in [
        "zz",
        "tfim",
        "heisenberg",
        "heisenberg2d",
        "ising",
        "ising2d",
        "ising3d",
        "xxz",
        "hubbard",
    ] {
        lines.push(format!("anneal {name}"));
    }
    lines.push("anneal".into());
    lines.push("anneal bogus".into());
    lines.push("quit".into());
    run_session(&lines);
}

/// QAOA transfer sweeps: families, layer counts and angle read-outs.
#[test]
fn qaoa_transfer_variants() {
    let mut lines = vec!["qaoa-transfer".to_string()];
    lines.push("qaoa-angles".into());
    lines.push("qaoa-angles donor".into());
    lines.push("qaoa-angles transferred".into());
    lines.push("qaoa-angles optimized".into());
    lines.push("qaoa-layers".into());
    lines.push("qaoa-layer 1".into());
    lines.push("qaoa-layer 2".into());
    lines.push("quit".into());
    run_session(&lines);
}

/// GAS and tensor-network engines with hyper-parameter variants.
#[test]
fn gas_and_tensor_network_variants() {
    run_session(&[
        "gas".into(),
        "gas qubits=4".into(),
        "gas qubits=4 edges=0-1:1.0 edges=1-2:0.5".into(),
        "gas qubits=4 edges=0-1:1.0 edges=2-3:0.5".into(),
        "gas qubits=13 edges=0-1:1.0".into(),
        "tebd 4".into(),
        "tebd 4 dt=0.05 tol=1e-6 max-bond=16 steps=3".into(),
        "tebd 6 steps=2".into(),
        "tebd-correl".into(),
        "tebd-correl 1".into(),
        "tebd-correl-all".into(),
        "tebd-sites".into(),
        "dmrg 4".into(),
        "dmrg 4 bond=8 tol=1e-7 sweeps=2".into(),
        "dmrg 6 sweeps=1".into(),
        "dmrg-correl".into(),
        "dmrg-correl 2".into(),
        "quit".into(),
    ]);
}

/// QEC codes: every code family through encode / syndrome / recover.
#[test]
fn qec_variants() {
    let mut lines = Vec::new();
    for code in ["bitflip", "phaseflip", "shor", "steane", "surface"] {
        lines.push(format!("qec-code {code}"));
        lines.push(format!("qec-encode {code}"));
        lines.push(format!("qec-encode {code} 1"));
        lines.push("qec-syndrome".into());
    }
    lines.push("qec-code".into());
    lines.push("qec-code surface n=7 d=3".into());
    lines.push("qec-encode".into());
    lines.push("qec-recover".into());
    lines.push("qec-recover 0".into());
    lines.push("qec-recover 1".into());
    lines.push("quit".into());
    run_session(&lines);
}

/// Accelerator probing and symbolic helpers.
#[test]
fn accelerator_and_symbolic_variants() {
    run_session(&[
        "cuda".into(),
        "cuda 0".into(),
        "cuda 1".into(),
        "gpu".into(),
        "eval 1+2".into(),
        "eval sqrt(16)".into(),
        "eval 2^10".into(),
        "simplify x+x".into(),
        "simplify (a+b)*2".into(),
        "diff x^3 x".into(),
        "diff sin(x) x".into(),
        "pauli X*Z".into(),
        "pauli XX+ZZ".into(),
        "assume x>0".into(),
        "assume x>0; eval sqrt(x^2)".into(),
        "quit".into(),
    ]);
}
