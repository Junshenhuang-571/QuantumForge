//! Device-target (`--topology`) coverage for the `main` binary.
//!
//! `read_coupling_map`, `normalize_native_gate` and `correct_cnot_directions`
//! only run when `optimize` is given a topology JSON file, so the happy path and
//! every documented validation error are exercised here.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn binary() -> &'static str {
    env!("CARGO_BIN_EXE_main")
}

fn run(args: &[&str]) -> (String, String, i32) {
    let output = Command::new(binary())
        .args(args)
        .output()
        .expect("spawns the quantumforge binary");
    (
        String::from_utf8_lossy(&output.stdout).into_owned(),
        String::from_utf8_lossy(&output.stderr).into_owned(),
        output.status.code().unwrap_or(-1),
    )
}

fn scratch_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("qf_cli_device_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

const QASM: &str = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\nh q[0];\ncx q[0],q[1];\nrz(0.5) q[2];\ncx q[2],q[1];\nmeasure q -> c;\n";

fn write_inputs(dir: &Path, topology: &str) -> (String, String) {
    let topology_path = dir.join("device.json");
    let qasm_path = dir.join("circuit.qasm");
    fs::write(&topology_path, topology).expect("write topology");
    fs::write(&qasm_path, QASM).expect("write qasm");
    (
        topology_path.to_string_lossy().into_owned(),
        qasm_path.to_string_lossy().into_owned(),
    )
}

#[test]
fn topology_round_trip_with_directed_cnots() {
    let dir = scratch_dir("ok");
    let (topology, qasm) = write_inputs(
        &dir,
        r#"{"num_qubits": 3, "edges": [[0, 1], [1, 2]], "native_gates": ["h", "rz", "cx", "measure"], "directed_cx_edges": [[0, 1], [2, 1]]}"#,
    );
    let (stdout, stderr, code) = run(&[
        "optimize",
        "3",
        "all",
        "--topology",
        &topology,
        "--input",
        &qasm,
    ]);
    assert_eq!(code, 0, "optimize with topology failed: {stderr}");
    assert!(!stdout.trim().is_empty());
}

#[test]
fn topology_aliases_cover_every_native_gate() {
    let dir = scratch_dir("aliases");
    let (topology, qasm) = write_inputs(
        &dir,
        r#"{"num_qubits": 3, "edges": [[0, 1], [1, 2]], "native_gates": ["IDGate", "X", "Y", "Z", "H", "Sdg", "Tdg", "rx", "ry", "rz", "cx", "cz", "swap", "measure", "conditional"]}"#,
    );
    let (stdout, stderr, code) = run(&[
        "optimize",
        "3",
        "conservative",
        "--topology",
        &topology,
        "--input",
        &qasm,
    ]);
    assert_eq!(code, 0, "alias topology rejected: {stderr}");
    assert!(!stdout.trim().is_empty());
}

#[test]
fn topology_with_verify_and_compare() {
    let dir = scratch_dir("verify");
    let (topology, _qasm) = write_inputs(
        &dir,
        r#"{"num_qubits": 3, "edges": [[0, 1], [1, 2]], "native_gates": ["h", "rz", "cx", "measure"], "directed_cx_edges": [[0, 1], [1, 2]]}"#,
    );
    let report = dir.join("report.json").to_string_lossy().into_owned();
    let unitary_path = dir.join("unitary.qasm");
    fs::write(
        &unitary_path,
        "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\nh q[0];\ncx q[0],q[1];\nrz(0.5) q[2];\ncx q[2],q[1];\n",
    )
    .expect("write unitary qasm");
    let qasm = unitary_path.to_string_lossy().into_owned();
    let (_, stderr, code) = run(&[
        "optimize",
        "3",
        "all",
        "--topology",
        &topology,
        "--input",
        &qasm,
        "--verify",
        "--compare",
        "--report",
        &report,
    ]);
    assert_eq!(code, 0, "verify/compare with topology failed: {stderr}");
}

#[test]
fn topology_rejects_malformed_documents() {
    let cases: &[(&str, &str, &str)] = &[
        ("no_qubits", r#"{"edges": [[0, 1]]}"#, "num_qubits"),
        ("no_edges", r#"{"num_qubits": 3}"#, "edges"),
        (
            "edge_out_of_range",
            r#"{"num_qubits": 3, "edges": [[0, 7]]}"#,
            "outside",
        ),
        (
            "self_loop",
            r#"{"num_qubits": 3, "edges": [[1, 1]]}"#,
            "itself",
        ),
        (
            "duplicate_edge",
            r#"{"num_qubits": 3, "edges": [[0, 1], [1, 0]]}"#,
            "duplicate",
        ),
        (
            "unknown_gate",
            r#"{"num_qubits": 3, "edges": [[0, 1]], "native_gates": ["frobnicate"]}"#,
            "unsupported native gate",
        ),
        (
            "duplicate_gate",
            r#"{"num_qubits": 3, "edges": [[0, 1]], "native_gates": ["h", "H"]}"#,
            "duplicate native gate",
        ),
        (
            "directed_absent",
            r#"{"num_qubits": 3, "edges": [[0, 1]], "native_gates": ["cx"], "directed_cx_edges": [[0, 2]]}"#,
            "absent from 'edges'",
        ),
        (
            "directed_without_cx",
            r#"{"num_qubits": 3, "edges": [[0, 1]], "native_gates": ["h"], "directed_cx_edges": [[0, 1]]}"#,
            "omits 'cx'",
        ),
        ("not_json", "not json at all", "invalid topology JSON"),
    ];
    for (tag, document, needle) in cases {
        let dir = scratch_dir(tag);
        let (topology, qasm) = write_inputs(&dir, document);
        let (_, stderr, code) = run(&[
            "optimize",
            "3",
            "all",
            "--topology",
            &topology,
            "--input",
            &qasm,
        ]);
        assert_ne!(code, 0, "topology case {tag} unexpectedly succeeded");
        assert!(
            stderr.contains(needle),
            "topology case {tag}: stderr {stderr:?} lacks {needle:?}"
        );
    }
}

#[test]
fn topology_qubit_count_must_match_command() {
    let dir = scratch_dir("mismatch");
    let (topology, qasm) = write_inputs(&dir, r#"{"num_qubits": 4, "edges": [[0, 1]]}"#);
    let (_, stderr, code) = run(&[
        "optimize",
        "3",
        "all",
        "--topology",
        &topology,
        "--input",
        &qasm,
    ]);
    assert_ne!(code, 0);
    assert!(stderr.contains("topology declares"), "stderr: {stderr}");
}
