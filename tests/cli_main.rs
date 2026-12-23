//! Tests for the `main` binary (`src/bin/main.rs`), which had no test at all.
//!
//! `src/bin/main.rs` is 553 lines and sat at 0/259 covered lines. Driving it as
//! a subprocess is the only way to test a binary, so this file does that via
//! `CARGO_BIN_EXE_main`. It found two problems on the first run:
//!
//! - `shots` printed `": 200"` for a circuit with no `Measure` operations — one
//!   empty bitstring carrying every shot, because `Circuit::run_shots` reports
//!   whatever classical bits the circuit writes and the CLI added none.
//! - `demo` printed a hard-coded `QuantumForge 0.1` banner on a 0.2.9 crate.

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

#[test]
fn help_lists_the_subcommands() {
    let (stdout, _, code) = run(&["help"]);
    assert_eq!(code, 0);
    for subcommand in ["demo", "eval", "simplify", "shots", "estimate", "compile"] {
        assert!(stdout.contains(subcommand), "help omits `{subcommand}`");
    }
    assert!(
        stdout.contains("Measure"),
        "help should document the mapping"
    );
    assert!(
        stdout.contains("--target-profile"),
        "help should expose target-aware adaptive compilation"
    );
}

#[test]
fn compile_cli_emits_optimized_typed_ir_with_declared_widths() {
    let input_path = std::env::temp_dir().join(format!(
        "quantumforge-compile-cli-{}.qasm",
        std::process::id()
    ));
    std::fs::write(
        &input_path,
        "OPENQASM 2.0;\nqreg q[3];\ncreg c[2];\nh q[0];\nh q[0];\nmeasure q[0] -> c[0];",
    )
    .expect("writes QASM input");
    let output = Command::new(binary())
        .args(["compile", "--input", input_path.to_str().unwrap()])
        .output()
        .expect("runs compiler CLI");
    let _ = std::fs::remove_file(&input_path);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("compiler emits valid JSON");
    assert_eq!(document["num_qubits"], 3);
    assert_eq!(document["num_classical_bits"], 2);
    assert_eq!(document["operations"].as_array().unwrap().len(), 1);
    assert_eq!(document["operations"][0]["type"], "measure");
}

#[test]
fn compile_cli_emits_device_independent_logical_schedule() {
    let input_path = temp_path("schedule-input.qasm");
    std::fs::write(
        &input_path,
        "OPENQASM 2.0;\nqreg q[3];\nh q[0];\nh q[1];\ncx q[0],q[2];",
    )
    .unwrap();

    let (stdout, stderr, code) = run(&[
        "compile",
        "--input",
        input_path.to_str().unwrap(),
        "--schedule",
    ]);
    let _ = std::fs::remove_file(&input_path);
    assert_eq!(code, 0, "stderr: {stderr}");
    let schedule: serde_json::Value =
        serde_json::from_str(&stdout).expect("compile --schedule emits JSON");
    assert_eq!(schedule["depth"], 2);
    assert_eq!(schedule["qubit_depth"], serde_json::json!([2, 1, 2]));
    assert_eq!(schedule["max_parallelism"], 2);
    assert_eq!(schedule["layers"], serde_json::json!([[0, 1], [2]]));
}

#[test]
fn compile_cli_accepts_target_profile_and_emits_lowered_artifact() {
    let input_path = temp_path("target-input.qasm");
    let profile_path = temp_path("target-profile.json");
    let output_path = temp_path("target-output.json");
    std::fs::write(
        &input_path,
        "OPENQASM 2.0;\nqreg q[3];\nh q[0];\ncz q[0],q[2];",
    )
    .expect("writes QASM input");
    std::fs::write(
        &profile_path,
        r#"{"num_qubits":3,"edges":[[0,1],[1,2]],"native_entangler":"cx"}"#,
    )
    .expect("writes target profile");

    let output = Command::new(binary())
        .args([
            "compile",
            "--input",
            input_path.to_str().unwrap(),
            "--target",
            profile_path.to_str().unwrap(),
            "--output",
            output_path.to_str().unwrap(),
        ])
        .output()
        .expect("runs target-aware compiler CLI");
    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&profile_path);

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let document: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&output_path).expect("writes lowered artifact"))
            .expect("lowered artifact is valid JSON");
    let _ = std::fs::remove_file(&output_path);
    assert_eq!(document["schema_version"], 1);
    assert_eq!(document["logical_qubits"], 3);
    assert_eq!(document["target"]["physical_qubits"], 3);
    assert_eq!(document["target"]["native_entangler"], "cx");
    assert_eq!(
        document["target"]["coupling_edges"]
            .as_array()
            .unwrap()
            .len(),
        2
    );
}

#[test]
fn compile_cli_applies_directed_cnot_correction() {
    let input_path = temp_path("directed-cnot-input.qasm");
    let profile_path = temp_path("directed-cnot-profile.json");
    std::fs::write(&input_path, "OPENQASM 2.0;\nqreg q[2];\ncx q[0],q[1];").unwrap();
    std::fs::write(
        &profile_path,
        r#"{"num_qubits":2,"edges":[[0,1]],"native_entangler":"cx","directed_cx_edges":[[1,0]]}"#,
    )
    .unwrap();

    let (stdout, stderr, code) = run(&[
        "compile",
        "--input",
        input_path.to_str().unwrap(),
        "--target",
        profile_path.to_str().unwrap(),
    ]);
    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&profile_path);

    assert_eq!(code, 0, "stderr: {stderr}");
    let document: serde_json::Value =
        serde_json::from_str(&stdout).expect("directed compile emits JSON");
    assert_eq!(document["direction_corrections"], 1);
    assert_eq!(
        document["target"]["directed_cx_edges"],
        serde_json::json!([[1, 0]])
    );
}

#[test]
fn compile_cli_applies_rz_h_one_qubit_basis() {
    let input_path = temp_path("rz-h-input.qasm");
    let profile_path = temp_path("rz-h-profile.json");
    std::fs::write(&input_path, "OPENQASM 2.0;\nqreg q[1];\nx q[0];").unwrap();
    std::fs::write(
        &profile_path,
        r#"{"num_qubits":1,"edges":[],"native_entangler":"cx","single_qubit_gates":["h","rz"],"one_qubit_basis":"rz_h"}"#,
    )
    .unwrap();

    let (stdout, stderr, code) = run(&[
        "compile",
        "--input",
        input_path.to_str().unwrap(),
        "--target",
        profile_path.to_str().unwrap(),
    ]);
    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&profile_path);

    assert_eq!(code, 0, "stderr: {stderr}");
    let document: serde_json::Value =
        serde_json::from_str(&stdout).expect("RZ/H compile emits JSON");
    assert_eq!(document["target"]["one_qubit_basis"], "rz_h");
    assert_eq!(document["one_qubit_decompositions"], 1);
}

#[test]
fn compile_cli_rejects_incompatible_target_profile_gate_family() {
    let input_path = temp_path("target-gate-input.qasm");
    let profile_path = temp_path("target-gate-profile.json");
    std::fs::write(&input_path, "OPENQASM 2.0;\nqreg q[1];\nh q[0];").unwrap();
    std::fs::write(
        &profile_path,
        r#"{"num_qubits":1,"edges":[],"native_entangler":"cx","single_qubit_gates":["x"]}"#,
    )
    .unwrap();

    let (_, stderr, code) = run(&[
        "compile",
        "--input",
        input_path.to_str().unwrap(),
        "--target",
        profile_path.to_str().unwrap(),
    ]);
    let _ = std::fs::remove_file(&input_path);
    let _ = std::fs::remove_file(&profile_path);

    assert_eq!(code, 2);
    assert!(stderr.contains("unsupported by target"), "got: {stderr}");
}

#[test]
fn estimate_reports_dense_memory_lower_bounds_and_budget_fit() {
    let (stdout, stderr, code) = run(&["estimate", "10", "1"]);
    assert_eq!(code, 0, "{stderr}");
    let estimate: serde_json::Value = serde_json::from_str(&stdout).expect("valid JSON output");
    assert_eq!(estimate["qubits"], 10);
    assert_eq!(estimate["state_vector_bytes"], 16_384);
    assert_eq!(estimate["density_matrix_bytes"], 16_777_216);
    assert_eq!(estimate["state_vector_fits_budget"], true);
    assert_eq!(estimate["density_matrix_fits_budget"], false);
    assert!(
        estimate["estimate_scope"]
            .as_str()
            .unwrap()
            .contains("lower bound")
    );
}

#[test]
fn estimate_rejects_zero_qubits_and_overflowing_budgets() {
    let (_, stderr, code) = run(&["estimate", "0"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("greater than zero"));

    let (_, stderr, code) = run(&["estimate", "2", &u128::MAX.to_string()]);
    assert_eq!(code, 2);
    assert!(stderr.contains("too large"));
}

#[test]
fn optimize_report_contains_reproducible_artifact_digests() {
    let report_path = std::env::temp_dir().join(format!(
        "quantumforge-report-digest-{}.json",
        std::process::id()
    ));
    let output = Command::new(binary())
        .args([
            "optimize",
            "1",
            "all",
            "--verify",
            "--compare",
            "--report",
            report_path.to_str().unwrap(),
            "Circuit[H[0],H[0]]",
        ])
        .output()
        .expect("runs optimizer with report output");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&report_path).expect("report file exists"))
            .expect("report is valid JSON");
    let _ = std::fs::remove_file(&report_path);
    assert_eq!(report["schema_version"], 3);
    assert_eq!(report["artifact_digests"]["algorithm"], "sha256");
    for key in ["normalized_input", "optimized_output"] {
        let digest = report["artifact_digests"][key]
            .as_str()
            .expect("digest is a string");
        assert!(digest.starts_with("sha256:"));
        assert_eq!(digest.len(), "sha256:".len() + 64);
    }
    assert!(report["runtime_environment"]["operating_system"].is_string());
    assert!(report["runtime_environment"]["architecture"].is_string());
    assert!(report["candidate_comparison"]["selected"]["artifact_digest"].is_string());
    assert!(report["candidate_comparison"]["alternate"]["artifact_digest"].is_string());
}

#[test]
fn adaptive_optimize_accepts_target_profile_and_reports_native_result() {
    let target_path = temp_path("adaptive-target.json");
    let report_path = temp_path("adaptive-target-report.json");
    std::fs::write(
        &target_path,
        r#"{"num_qubits":3,"edges":[[0,1],[1,2]],"native_entangler":"cx"}"#,
    )
    .unwrap();

    let output = Command::new(binary())
        .args([
            "optimize",
            "3",
            "adaptive",
            "--target-profile",
            target_path.to_str().unwrap(),
            "--gate-error",
            "0.001",
            "0.01",
            "--gate-duration",
            "0.02",
            "0.2",
            "--duration-model",
            "dependency",
            "--duration-weight",
            "1",
            "--min-success",
            "0.99",
            "--report",
            report_path.to_str().unwrap(),
            "Circuit[CNOT[0,2],CNOT[0,2]]",
        ])
        .output()
        .expect("runs target-aware adaptive optimizer");
    let _ = std::fs::remove_file(&target_path);

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lowered: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("emits lowered program JSON");
    assert_eq!(lowered["schema_version"], 1);
    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&report_path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&report_path);
    assert_eq!(report["schema_version"], 4);
    assert_eq!(report["optimization_mode"], "adaptive_target");
    assert_eq!(report["calibration_assumptions"]["duration_weight"], 1.0);
    assert_eq!(
        report["calibration_assumptions"]["duration_model"],
        "qubit_dependency"
    );
    assert_eq!(report["native_resources"]["selected"]["two_qubit_gates"], 0);
    assert_eq!(
        report["equivalence"]["status"],
        "all scored candidates passed exhaustive logical unitary equivalence"
    );
    assert!(report["artifacts"]["lowered_program"].is_object());
}

#[test]
fn no_arguments_runs_the_demo() {
    let (stdout, _, code) = run(&[]);
    assert_eq!(code, 0);
    assert!(
        stdout.contains(concat!("QuantumForge ", env!("CARGO_PKG_VERSION"))),
        "demo banner should carry the crate version, got:\n{stdout}"
    );
    assert!(stdout.contains("Bell state"));
}

#[test]
fn eval_prints_the_value() {
    let (stdout, _, code) = run(&["eval", "2+3*4"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("14"), "got: {stdout}");
}

#[test]
fn eval_reports_unbound_symbols_instead_of_panicking() {
    let (stdout, stderr, code) = run(&["eval", "x+1"]);
    assert_eq!(code, 2, "an evaluation error should exit 2");
    assert!(stdout.is_empty());
    assert!(
        stderr.contains('x'),
        "stderr should name the symbol: {stderr}"
    );
}

#[test]
fn eval_rejects_a_zero_denominator() {
    let (_, stderr, code) = run(&["eval", "1/0"]);
    assert_eq!(code, 2);
    assert!(!stderr.is_empty());
}

#[test]
fn simplify_prints_the_simplified_expression() {
    let (stdout, _, code) = run(&["simplify", "x+x+2+3"]);
    assert_eq!(code, 0);
    assert!(stdout.contains('x'), "got: {stdout}");
    assert!(stdout.contains('5'), "got: {stdout}");
}

#[test]
fn shots_samples_every_qubit_when_the_circuit_measures_none() {
    let (stdout, stderr, code) = run(&["shots", "2", "200", "7", "Circuit[H[0],CNOT[0,1]]"]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("shots: 200"), "got: {stdout}");
    assert!(
        stdout.contains("seed 7"),
        "seed should be recorded: {stdout}"
    );
    assert!(
        stdout.contains("95% Wilson CI"),
        "uncertainty should be shown: {stdout}"
    );
    // A Bell state: both qubits must appear, in both outcomes, and nothing else.
    let mut outcomes: Vec<&str> = stdout
        .lines()
        .skip(1)
        .filter_map(|line| line.split(':').next())
        .filter(|bits| !bits.is_empty())
        .collect();
    outcomes.sort_unstable();
    assert_eq!(outcomes, vec!["00", "11"], "got: {stdout}");
}

#[test]
fn shots_uses_the_circuits_own_measurement_mapping() {
    let (stdout, stderr, code) = run(&[
        "shots",
        "2",
        "200",
        "7",
        "Circuit[H[0],CNOT[0,1],Measure[0,0],Measure[1,1]]",
    ]);
    assert_eq!(code, 0, "stderr: {stderr}");
    assert!(stdout.contains("11:"), "got: {stdout}");
}

#[test]
fn shots_rejects_an_out_of_range_qubit() {
    let (_, stderr, code) = run(&["shots", "2", "200", "7", "Circuit[H[9]]"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("out of range"), "got: {stderr}");
}

#[test]
fn shots_requires_the_expected_arguments() {
    let (_, stderr, code) = run(&["shots", "2", "200"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("usage"), "got: {stderr}");
}

#[test]
fn unknown_command_is_rejected() {
    let (stdout, stderr, code) = run(&["frobnicate"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("unknown command"), "got: {stderr}");
    assert!(
        stdout.contains("Usage"),
        "it should print the usage: {stdout}"
    );
}

fn temp_path(name: &str) -> std::path::PathBuf {
    std::env::temp_dir().join(format!("quantumforge-cli-{}-{name}", std::process::id()))
}

#[test]
fn optimize_rejects_invalid_mode_and_zero_qubits() {
    let (_, stderr, code) = run(&["optimize", "2", "fast", "Circuit[H[0]]"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("mode must be"), "got: {stderr}");

    let (_, stderr, code) = run(&["optimize", "0", "all", "Circuit[H[0]]"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("positive integer"), "got: {stderr}");
}

#[test]
fn adaptive_optimizer_cli_emits_circuit_and_auditable_report() {
    let report_path = temp_path("adaptive-report.json");
    let output = Command::new(binary())
        .args([
            "optimize",
            "2",
            "adaptive",
            "--gate-error",
            "0.001",
            "0.01",
            "--min-success",
            "0.95",
            "--report",
            report_path.to_str().unwrap(),
            "Circuit[H[0],H[0],CNOT[0,1]]",
        ])
        .output()
        .expect("runs adaptive optimizer CLI");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let circuit: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(circuit["operations"].as_array().unwrap().len(), 1);
    assert!(String::from_utf8_lossy(&output.stderr).contains("Adaptive search:"));

    let report: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&report_path).expect("report exists")).unwrap();
    let _ = std::fs::remove_file(report_path);
    assert_eq!(report["optimization_mode"], "adaptive");
    assert_eq!(
        report["passes"]["strategy"],
        "enumerate_verified_rewrite_combinations"
    );
    assert_eq!(
        report["adaptive_search"]["objective"],
        "default_structural_cost_model"
    );
    assert!(
        report["adaptive_search"]["verified_candidates"]
            .as_u64()
            .unwrap()
            >= 2
    );
    assert_eq!(
        report["adaptive_search"]["error_model"]["kind"],
        "independent_per_gate_error_assumption"
    );
}

#[test]
fn adaptive_optimizer_cli_rejects_measurement_and_bad_threshold_options() {
    let (_, stderr, code) = run(&[
        "optimize",
        "1",
        "adaptive",
        "--gate-error",
        "0.01",
        "0.02",
        "--min-success",
        "0.99",
        "Circuit[H[0], Measure[0,0]]",
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("adaptive optimization failed"), "{stderr}");

    let (_, stderr, code) = run(&[
        "optimize",
        "1",
        "adaptive",
        "--min-success",
        "0.99",
        "Circuit[H[0]]",
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("requires --gate-error"), "{stderr}");
}

#[test]
fn optimize_rejects_conflicting_inputs_and_topologies() {
    let input = temp_path("input.qasm");
    std::fs::write(&input, "OPENQASM 2.0;\nqreg q[2];\nh q[0];\n").unwrap();
    let (_, stderr, code) = run(&[
        "optimize",
        "2",
        "all",
        "--input",
        input.to_str().unwrap(),
        "Circuit[H[0]]",
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("not both"), "got: {stderr}");

    let topology = temp_path("topology.json");
    std::fs::write(&topology, "{}").unwrap();
    let (_, stderr, code) = run(&[
        "optimize",
        "2",
        "all",
        "--line",
        "--topology",
        topology.to_str().unwrap(),
        "Circuit[H[0]]",
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("not both"), "got: {stderr}");
    let _ = std::fs::remove_file(&input);
    let _ = std::fs::remove_file(&topology);
}

#[test]
fn optimize_rejects_an_invalid_output_format() {
    let (_, stderr, code) = run(&["optimize", "2", "all", "--format", "yaml", "Circuit[H[0]]"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("output format must be"), "got: {stderr}");
}

#[test]
fn optimize_rejects_a_directed_edge_absent_from_the_coupling_map() {
    let topology = temp_path("bad-target.json");
    std::fs::write(
        &topology,
        r#"{"num_qubits":2,"edges":[[0,1]],"native_gates":["x","h","cx"],"directed_cx_edges":[[0,2]]}"#,
    )
    .unwrap();
    let (_, stderr, code) = run(&[
        "optimize",
        "2",
        "all",
        "--topology",
        topology.to_str().unwrap(),
        "Circuit[H[0]]",
    ]);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("invalid for a 2-qubit target"),
        "got: {stderr}"
    );
    let _ = std::fs::remove_file(&topology);
}

#[test]
fn optimize_rejects_a_report_path_that_overwrites_the_input() {
    let input = temp_path("same.qasm");
    std::fs::write(&input, "OPENQASM 2.0;\nqreg q[2];\nh q[0];\n").unwrap();
    let (_, stderr, code) = run(&[
        "optimize",
        "2",
        "all",
        "--input",
        input.to_str().unwrap(),
        "--report",
        input.to_str().unwrap(),
    ]);
    assert_eq!(code, 2);
    assert!(
        stderr.contains("resolves to the input file"),
        "got: {stderr}"
    );
    let _ = std::fs::remove_file(&input);
}

#[test]
fn thermal_analysis_rejects_large_and_measured_circuits() {
    let report = temp_path("thermal-report.json");
    let (_, stderr, code) = run(&[
        "optimize",
        "9",
        "all",
        "--report",
        report.to_str().unwrap(),
        "--thermal",
        "30",
        "20",
        "1",
        "0.02",
        "0.2",
        "Circuit[H[0]]",
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("limited to 8 qubits"), "got: {stderr}");

    let (_, stderr, code) = run(&[
        "optimize",
        "2",
        "all",
        "--report",
        report.to_str().unwrap(),
        "--thermal",
        "30",
        "20",
        "1",
        "0.02",
        "0.2",
        "Circuit[H[0],Measure[0,0]]",
    ]);
    assert_eq!(code, 2);
    assert!(stderr.contains("without measurements"), "got: {stderr}");
    let _ = std::fs::remove_file(&report);
}

#[test]
fn estimate_rejects_a_zero_memory_budget() {
    let (_, stderr, code) = run(&["estimate", "4", "0"]);
    assert_eq!(code, 2);
    assert!(stderr.contains("positive integer"), "got: {stderr}");
}
