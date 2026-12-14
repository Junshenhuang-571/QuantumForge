//! Parser-side coverage for `src/qasm.rs`.
//!
//! The happy path is pinned by `tests/qasm.rs`; this file drives the remaining
//! grammar productions (comments, `gate` definitions, `reset`, `barrier`,
//! multi-register addressing) and the diagnostics the parser raises.

use quantumforge::qasm::{QasmIrError, parse_qasm, parse_qasm_ir};

#[test]
fn accepts_full_grammar_surface() {
    let source = r#"
        OPENQASM 2.0;
        include "qelib1.inc";
        // line comment
        /* block comment */
        qreg q[4];
        qreg anc[2];
        creg c[4];
        h q[0]; cx q[0], q[1];
        cz q[1], anc[0]; swap q[2], q[3];
        u1(0.1) q[0]; u2(0.1, 0.2) q[1]; u3(0.1, 0.2, 0.3) anc[1];
        id q[2];
        sdg q[0]; tdg q[1]; s q[2]; t q[3];
        ccx q[0], q[1], q[2];
        barrier q;
        measure q[0] -> c[0];
        measure q -> c;
    "#;
    let circuit = parse_qasm(source).expect("full grammar parses");
    assert!(!circuit.operations.is_empty());
    parse_qasm_ir(source).expect("full grammar parses into IR");
}

#[test]
fn accepts_user_defined_gates() {
    let source = r#"
        OPENQASM 2.0;
        qreg q[2];
        gate bell a, b {
            h a;
            cx a, b;
        }
        bell q[0], q[1];
    "#;
    parse_qasm(source).expect("user gate definition expands");
}

#[test]
fn rejects_malformed_programs() {
    let cases: &[(&str, &str)] = &[
        (
            "unknown_gate",
            "OPENQASM 2.0;\nqreg q[1];\nfrobnicate q[0];\n",
        ),
        ("undeclared_register", "OPENQASM 2.0;\nh q[0];\n"),
        ("index_out_of_range", "OPENQASM 2.0;\nqreg q[2];\nh q[5];\n"),
        (
            "measure_undeclared_creg",
            "OPENQASM 2.0;\nqreg q[1];\nmeasure q[0] -> c[0];\n",
        ),
        ("missing_parameter", "OPENQASM 2.0;\nqreg q[1];\nrx q[0];\n"),
        (
            "wrong_arity",
            "OPENQASM 2.0;\nqreg q[3];\nccx q[0], q[1];\n",
        ),
        (
            "non_numeric_parameter",
            "OPENQASM 2.0;\nqreg q[1];\nrz(abc) q[0];\n",
        ),
        (
            "reset_needs_shot_mode",
            "OPENQASM 2.0;\nqreg q[1];\nreset q[0];\n",
        ),
        ("nonsense_statement", "OPENQASM 2.0;\nhello world;\n"),
        (
            "unterminated_gate",
            "OPENQASM 2.0;\nqreg q[1];\ngate foo a { h a;\n",
        ),
        (
            "unterminated_block_comment",
            "OPENQASM 2.0;\nqreg q[1];\n/* oops\n",
        ),
    ];
    for (tag, source) in cases {
        let result = parse_qasm(source);
        assert!(result.is_err(), "case {tag} unexpectedly parsed");
        let error = result.expect_err("error");
        assert!(!error.message.is_empty(), "case {tag} has empty message");
        assert!(error.line <= source.lines().count().max(1) + 1);
    }
}

#[test]
fn ir_errors_are_classified() {
    let parse_failure = parse_qasm_ir("OPENQASM 2.0;\nqreg q[1];\nfrobnicate q[0];\n")
        .expect_err("unknown gate must fail");
    assert!(matches!(parse_failure, QasmIrError::Parse(_)));
    assert!(!format!("{parse_failure}").is_empty());
}
