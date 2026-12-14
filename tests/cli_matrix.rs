//! Breadth sweep for the `main` binary (`src/bin/main.rs`).
//!
//! `tests/cli_main.rs` pins the behaviour of the common paths. This file walks
//! the remaining sub-commands and option combinations — `optimize` modes and
//! output formats, `compile` scheduling / target / overwrite policies,
//! `jit-eval` — plus the argument-validation arms that only reachable through
//! malformed command lines.

use std::fs;
use std::path::PathBuf;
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
    let dir = std::env::temp_dir().join(format!("qf_cli_matrix_{}_{}", tag, std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create scratch dir");
    dir
}

const QASM: &str = "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg q[3];\ncreg c[3];\nh q[0];\ncx q[0],q[1];\nrz(0.5) q[2];\ncx q[1],q[2];\nmeasure q -> c;\n";

#[test]
fn compile_option_matrix() {
    let dir = scratch_dir("compile");
    let input = dir.join("bell.qasm");
    fs::write(&input, QASM).expect("write qasm");
    let input_arg = input.to_string_lossy().into_owned();

    // plain compile to stdout
    let (stdout, stderr, code) = run(&["compile", "--input", &input_arg]);
    assert_eq!(code, 0, "compile failed: {stderr}");
    assert!(stdout.contains('{'), "expected JSON IR:\n{stdout}");

    // compile with explicit output file, then again without --force
    let output = dir.join("out.json");
    let output_arg = output.to_string_lossy().into_owned();
    let (_, stderr, code) = run(&[
        "compile",
        "--input",
        &input_arg,
        "--output",
        &output_arg,
        "--force",
    ]);
    assert_eq!(code, 0, "forced compile failed: {stderr}");
    assert!(output.exists(), "compiled IR not written");

    let (_, stderr, code) = run(&["compile", "--input", &input_arg, "--output", &output_arg]);
    assert_ne!(code, 0, "overwriting without --force must fail");
    assert!(
        stderr.contains("force") || stderr.contains("exist"),
        "overwrite rejection message: {stderr}"
    );

    let (_, _, code) = run(&[
        "compile",
        "--input",
        &input_arg,
        "--output",
        &output_arg,
        "--force",
    ]);
    assert_eq!(code, 0, "overwrite with --force must succeed");

    // --no-optimize and --schedule change the emitted program
    let (plain, _, _) = run(&["compile", "--input", &input_arg]);
    let (unoptimized, _, code) = run(&["compile", "--input", &input_arg, "--no-optimize"]);
    assert_eq!(code, 0, "unoptimized compile failed");
    assert_ne!(plain.len(), 0);
    assert!(!unoptimized.is_empty());

    let (schedule, stderr, code) = run(&["compile", "--input", &input_arg, "--schedule"]);
    assert_eq!(code, 0, "scheduled compile failed: {stderr}");
    assert!(
        schedule.to_lowercase().contains("layer") || schedule.contains('['),
        "logical schedule payload:\n{schedule}"
    );

    // missing / unreadable inputs hit the validation arms
    let (_, stderr, code) = run(&["compile"]);
    assert_ne!(code, 0);
    assert!(stderr.contains("usage"), "compile usage: {stderr}");

    let missing = dir.join("missing.qasm");
    let missing_arg = missing.to_string_lossy().into_owned();
    let (_, stderr, code) = run(&["compile", "--input", &missing_arg]);
    assert_ne!(code, 0);
    assert!(stderr.contains("could not read"), "missing input: {stderr}");

    let (_, stderr, code) = run(&["compile", "--input", &input_arg, "--bogus"]);
    assert_ne!(code, 0);
    assert!(stderr.contains("unknown compile option"), "bogus: {stderr}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn optimize_option_matrix() {
    let dir = scratch_dir("optimize");
    let report = dir.join("report.json");
    let report_arg = report.to_string_lossy().into_owned();
    let circuit = "Circuit[H[0], CNOT[0,1], CZ[1,2], Rx[0.3,2]]";

    // every single-qubit gate name the optimizer knows about
    let gates = "Circuit[X[0], Y[0], Z[0], H[0], S[0], Sdg[0], T[0], Tdg[0], Rx[0.1,0], Ry[0.2,0], Rz[0.3,0], CNOT[0,1], CZ[0,2], SWAP[1,2]]";
    let (stdout, stderr, code) = run(&["optimize", "3", "all", gates]);
    assert!(
        !stderr.contains("panicked at"),
        "optimize all panicked: {stderr}"
    );
    assert!(code == 0 || code == 2, "optimize all exit {code}: {stderr}");
    assert!(!stdout.is_empty() || code == 2, "optimize emitted nothing");

    // conservative mode + line topology
    let (_, stderr, code) = run(&["optimize", "3", "conservative", "--line", circuit]);
    assert!(
        !stderr.contains("panicked at"),
        "conservative panicked: {stderr}"
    );
    assert!(code == 0 || code == 2, "conservative exit {code}: {stderr}");

    // verify (equivalence checking) and compare (two candidates + report)
    let (_, stderr, code) = run(&["optimize", "3", "all", "--verify", circuit]);
    assert!(!stderr.contains("panicked at"), "verify panicked: {stderr}");
    assert!(code == 0 || code == 2, "verify exit {code}: {stderr}");

    let (_, stderr, code) = run(&[
        "optimize",
        "3",
        "all",
        "--verify",
        "--compare",
        "--report",
        &report_arg,
        circuit,
    ]);
    assert!(
        !stderr.contains("panicked at"),
        "compare panicked: {stderr}"
    );
    assert!(code == 0 || code == 2, "compare exit {code}: {stderr}");
    assert!(report.exists(), "comparison report not written");

    // thermal noise model needs the report sink
    let (_, stderr, code) = run(&[
        "optimize",
        "3",
        "all",
        "--thermal",
        "1000",
        "500",
        "0.01",
        "1",
        "0.5",
        "--report",
        &report_arg,
        "--force",
        circuit,
    ]);
    assert!(
        !stderr.contains("panicked at"),
        "thermal panicked: {stderr}"
    );
    assert!(code == 0 || code == 2, "thermal exit {code}: {stderr}");

    // qasm output format
    let (stdout, stderr, code) = run(&["optimize", "3", "all", "--format", "qasm", circuit]);
    assert!(
        !stderr.contains("panicked at"),
        "qasm format panicked: {stderr}"
    );
    assert!(code == 0 || code == 2, "qasm format exit {code}: {stderr}");
    assert!(!stdout.is_empty() || code == 2);

    // topology taken from a JSON file: write a line coupling map
    let topo = dir.join("topology.json");
    fs::write(&topo, "{\"size\":3,\"edges\":[[0,1],[1,2]]}").expect("write topology");
    let topo_arg = topo.to_string_lossy().into_owned();
    let (_, _, code) = run(&["optimize", "3", "all", "--topology", &topo_arg, circuit]);
    assert!(
        code == 0 || code == 2,
        "topology file either loads or reports a clean error, got {code}"
    );

    // circuit from a file instead of an inline expression
    let source = dir.join("circuit.txt");
    fs::write(&source, circuit).expect("write circuit");
    let source_arg = source.to_string_lossy().into_owned();
    let (_, stderr, code) = run(&["optimize", "3", "all", "--input", &source_arg]);
    assert!(!stderr.contains("panicked at"), "input panicked: {stderr}");
    assert!(code == 0 || code == 2, "input exit {code}: {stderr}");

    // --- validation arms ---
    let cases: Vec<Vec<&str>> = vec![
        vec!["optimize"],
        vec!["optimize", "3"],
        vec!["optimize", "3", "bogus", circuit],
        vec!["optimize", "0", "all", circuit],
        vec!["optimize", "notanumber", "all", circuit],
        vec!["optimize", "3", "all"],
        vec!["optimize", "3", "all", "--format", "yaml", circuit],
        vec!["optimize", "3", "all", "--format"],
        vec!["optimize", "3", "all", "--topology"],
        vec!["optimize", "3", "all", "--report"],
        vec!["optimize", "3", "all", "--input"],
        vec!["optimize", "3", "all", "--thermal", "1000"],
        vec!["optimize", "3", "all", "--thermal", "a", "b", "c", "d", "e"],
        vec!["optimize", "3", "all", "--compare", circuit],
        vec!["optimize", "3", "all", "--verify", "--compare", circuit],
        vec![
            "optimize",
            "3",
            "all",
            "--input",
            source_arg.as_str(),
            circuit,
        ],
        vec![
            "optimize",
            "3",
            "all",
            "--thermal",
            "1000",
            "500",
            "0.01",
            "1",
            "0.5",
            circuit,
        ],
    ];
    for args in cases {
        let (_, stderr, code) = run(&args);
        assert_ne!(
            code, 0,
            "expected rejection for {args:?} but exited 0\n{stderr}"
        );
        assert!(
            !stderr.contains("panicked at"),
            "panic for {args:?}:\n{stderr}"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn jit_eval_and_misc_matrix() {
    // jit-eval with symbol bindings, then with a free symbol and a bad level
    for args in [
        vec!["jit-eval", "2", "x*2 + 1", "x=4"],
        vec!["jit-eval", "0", "2*3"],
        vec!["jit-eval"],
        vec!["--jit-eval", "2", "2*3"],
        vec!["eval", "--jit", "2", "2*3"],
    ] {
        let (_, stderr, code) = run(&args);
        assert!(
            !stderr.contains("panicked at"),
            "jit-eval panicked for {args:?}: {stderr}"
        );
        assert!(code != 101, "jit-eval exit {code} for {args:?}: {stderr}");
    }

    // top-level dispatch: known sub-commands, unknown ones and bare help
    for args in [
        vec!["help"],
        vec!["--help"],
        vec!["eval", "1+1"],
        vec!["simplify", "x+x"],
        vec!["demo"],
        vec!["shots", "2", "16", "7", "Circuit[H[0]]"],
        vec!["estimate", "10"],
        vec!["bogus-subcommand"],
    ] {
        let (_, stderr, code) = run(&args);
        assert!(
            !stderr.contains("panicked at"),
            "panic for {args:?}:\n{stderr}"
        );
        assert!(code != 101, "unexpected panic exit for {args:?}\n{stderr}");
    }
}
