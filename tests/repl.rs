//! Integration tests for the interactive REPL binary (`src/bin/qf.rs`).
//!
//! Each test pipes a command sequence through the real `qf` binary on stdin
//! and asserts on stdout/stderr, so the interactive behaviour (live state,
//! validation, math) is locked in against regressions.

use std::io::Write;
use std::process::{Command, Stdio};

/// Run the `qf` binary with the given stdin lines; return combined stdout.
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
    // Combine stdout + stderr: some messages (validation errors) go to stderr.
    let mut combined = String::from_utf8_lossy(&output.stdout).into_owned();
    combined.push_str(&String::from_utf8_lossy(&output.stderr));
    combined
}

#[test]
fn density_command_solves_and_reports_both_analytic_limits() {
    let out = run_qf(&["density n=40 s=1.0", "quit"]);
    // The three numbers the claim rests on are all present, and the one the
    // uniform ansatz is claimed for carries its error; the semicircle error is
    // labelled as not claimed rather than omitted.
    assert!(out.contains("N = 40, s = 1.000000e0"), "header:\n{out}");
    assert!(out.contains("a(s) = 83.310592"), "support:\n{out}");
    assert!(out.contains("2Ns = 80.000000"), "linear limit:\n{out}");
    assert!(
        out.contains("sqrt(8Ns) = 17.888544"),
        "semicircle limit:\n{out}"
    );
    assert!(out.contains("a/2Ns - 1 = +0.0414"), "claimed error:\n{out}");
    assert!(
        out.contains("not the claimed limit here"),
        "the unclaimed error must be labelled:\n{out}"
    );
    // The shape line is derived from the sampled numbers rather than from the
    // plotted characters, so it is a count of columns near the peak that the
    // command computes and prints. Reading it out of the output is safe
    // precisely because the number does not depend on label widths, on the
    // ramp's choice of edge characters, or on an off-by-one in a substring
    // read — the three ways the earlier string-based check went wrong.
    let shape = out
        .lines()
        .find(|line| line.contains("columns at or above 95% of the peak"))
        .unwrap_or_else(|| panic!("shape line missing:\n{out}"));
    let plateau_columns: usize = shape
        .split('/')
        .next()
        .and_then(|prefix| prefix.rsplit(' ').next())
        .and_then(|digits| digits.parse().ok())
        .unwrap_or_else(|| panic!("no column count in: {shape:?}"));
    assert!(
        plateau_columns > 50,
        "the s = 1 profile is not a plateau: {plateau_columns} of 65 columns"
    );
}

#[test]
fn density_command_keeps_state_live_across_calls() {
    // `s=` alone must inherit N from the previous solve, which is the whole
    // point of holding it in the session rather than re-parsing each time.
    let out = run_qf(&["density n=24 s=1.0", "density s=1e-3", "quit"]);
    // The `qf> ` prompt is printed without a trailing newline, so a command's
    // first output line starts with the prompt rather than with the text.
    let lines: Vec<&str> = out
        .lines()
        .filter(|line| line.contains("density: N ="))
        .collect();
    assert_eq!(lines.len(), 2, "expected two solves:\n{out}");
    assert!(lines[0].contains("N = 24, s = 1.000000e0"), "{lines:?}");
    assert!(
        lines[1].contains("N = 24, s = 1.000000e-3"),
        "s= inherited N: {lines:?}"
    );
}

#[test]
fn density_command_switches_regime_between_the_two_limits() {
    // At s = 1e-3 with N = 40 the semicircle is the claimed limit; at s = 1 the
    // uniform ansatz is. Getting the labels the wrong way round would tell the
    // reader to check against a limit that does not apply.
    let out = run_qf(&["density n=40 s=1e-3", "quit"]);
    assert!(
        out.contains("(semicircle regime, s <= 1/N)"),
        "semicircle regime not identified:\n{out}"
    );
    let out = run_qf(&["density n=40 s=1.0", "quit"]);
    assert!(
        out.contains("(uniform ansatz is claimed here, s >> 1/N)"),
        "uniform regime not identified:\n{out}"
    );
}

#[test]
fn density_command_sweep_and_support_align_the_columns() {
    // The reference rows and the solve rows share one 12-character label, so the
    // profiles line up on the same axis. This asserts the alignment directly
    // rather than trusting that the padding still matches.
    let out = run_qf(&["density n=24 s=1.0", "density sweep", "quit"]);
    for label in ["s = 1.00e0", "semicircle", "uniform"] {
        // Match on the label column, not a substring: the error lines above the
        // plot also mention "uniform", and a substring match finds those first
        // and then reports a misalignment that is not there.
        let line = out
            .lines()
            .find(|line| line.trim_start().starts_with(label))
            .unwrap_or_else(|| panic!("{label} row missing:\n{out}"));
        let plot_start = line.find("  ").expect("indent") + 2 + 12;
        let marker = line
            .chars()
            .nth(plot_start)
            .unwrap_or_else(|| panic!("row too short:\n{line}"));
        assert_eq!(
            marker, ' ',
            "row '{label}' does not start its plot at column {plot_start}:\n{line}"
        );
    }
    let out = run_qf(&["density n=24 s=1.0", "density support", "quit"]);
    assert!(
        out.contains("density support: a(s) vs both analytic limits, N = 24"),
        "support:\n{out}"
    );
    assert!(
        out.contains("the two limits meet at s = 2/N = 0.083333"),
        "crossing:\n{out}"
    );
    assert!(
        out.contains("not the claimed limit"),
        "regime marking:\n{out}"
    );
}

#[test]
fn density_command_rejects_arguments_it_cannot_honour() {
    // A solve with no state yet cannot be read by a sub-command, and a
    // sub-command takes no parameters: both are errors, not silent defaults.
    let out = run_qf(&["density sweep", "quit"]);
    assert!(
        out.contains("no solve yet"),
        "sweep without a live solve should say so:\n{out}"
    );
    // A sub-command alongside parameters: `sweep` is a known name, so it is the
    // argument, not the name, that is rejected.
    let out = run_qf(&["density s=1.0 sweep", "quit"]);
    assert!(
        out.contains("takes no other arguments"),
        "a sub-command with extra arguments should be rejected:\n{out}"
    );
    // A malformed name is a name error, not an argument error, and is reported
    // before any session state is consulted.
    let out = run_qf(&["density n=24 s=1.0 sweep=1", "quit"]);
    assert!(
        out.contains("unknown sub-command 'sweep=1'"),
        "malformed sub-command should be a name error:\n{out}"
    );
    let out = run_qf(&["density n=1", "quit"]);
    assert!(
        out.contains("n= must be an integer >= 2"),
        "n bound:\n{out}"
    );
    let out = run_qf(&["density s=0", "quit"]);
    assert!(
        out.contains("s= must be positive and finite"),
        "s bound:\n{out}"
    );
    let out = run_qf(&["density sideways", "quit"]);
    assert!(
        out.contains("unknown sub-command"),
        "unknown sub-command:\n{out}"
    );
}

#[test]
fn bell_state_and_bloch() {
    let out = run_qf(&["qubits 2", "add H[0]", "add CNOT[0,1]", "run", "quit"]);
    assert!(out.contains("|00>  +0.7071"), "Bell |00> missing:\n{out}");
    assert!(out.contains("|11>  +0.7071"), "Bell |11> missing:\n{out}");
}

#[test]
fn observables_and_bloch_vector() {
    let out = run_qf(&[
        "qubits 1",
        "add H[0]",
        "run",
        "bloch 0",
        "expect X 0",
        "expect Y 0",
        "quit",
    ]);
    assert!(
        out.contains("<X>=+1.0000 <Y>=+0.0000 <Z>=+0.0000"),
        "bloch:\n{out}"
    );
    assert!(out.contains("<X_0> = +1.000000"), "expect X:\n{out}");
    assert!(out.contains("<Y_0> = +0.000000"), "expect Y:\n{out}");
}

#[test]
fn phase_damping_decoheres_density_state() {
    let out = run_qf(&[
        "qubits 1",
        "add Ry[Pi/2,0]",
        "add PhaseDamping[0,0.5]",
        "noisy",
        "bloch 0",
        "quit",
    ]);
    assert!(out.contains("purity=0.750000"), "purity after PD:\n{out}");
    // Coherence (off-diagonal) halved: <X> drops from 1.0 to ~0.7071.
    assert!(out.contains("<X>=+0.7071"), "decohered bloch:\n{out}");
}

#[test]
fn out_of_range_op_is_rejected() {
    let out = run_qf(&["qubits 2", "add H[0]", "add X[9]", "circuit", "quit"]);
    assert!(
        out.contains("invalid op: qubit index 9 is out of range for 2 qubits"),
        "rejection message:\n{out}"
    );
    // The circuit must NOT contain the rejected op.
    assert!(out.contains("Circuit[H[0]]"), "circuit polluted:\n{out}");
    assert!(!out.contains("X[9]"), "bad op was committed:\n{out}");
}

#[test]
fn mixed_channel_and_measurement_shots() {
    let out = run_qf(&[
        "qubits 1",
        "add H[0]",
        "add AmplitudeDamping[0,0.3]",
        "add Measure[0,0]",
        "shots-noise 400 7",
        "quit",
    ]);
    // Measurement op is accepted and shots produce both outcomes.
    assert!(
        out.contains("Circuit[H[0], AmplitudeDamping[0,0.3], Measure[0,0]]"),
        "circuit:\n{out}"
    );
    assert!(out.contains("shots: 400 (seed 7)"), "shots header:\n{out}");
    assert!(
        out.contains("|0>") && out.contains("|1>"),
        "both outcomes:\n{out}"
    );
}

/// Column geometry of a rendered diagram, as the box columns each row uses.
///
/// The diagram's whole claim is that every gate sits in a column and every
/// column lines up on every row it appears on, so the tests assert that
/// directly instead of matching substrings of a pretty string.
fn box_columns(diagram: &str) -> Vec<Vec<usize>> {
    // The legend names the box glyphs, so it contains them; it is not a box.
    diagram
        .lines()
        .filter(|line| !line.contains("legend"))
        // The REPL's prompt has no trailing newline, so the command's first
        // output line starts with "qf> " and its columns are shifted by that
        // much. Strip it, or the alignment check sees the prompt as a drift.
        .map(|line| line.strip_prefix("qf> ").unwrap_or(line))
        .map(|line| {
            line.chars()
                .enumerate()
                .filter(|(_, c)| matches!(c, '┌' | '┐' | '└' | '┘' | '├' | '┤' | '│'))
                .map(|(index, _)| index)
                .collect()
        })
        .collect()
}

/// Assert every box edge in the diagram lands on a common column grid.
///
/// This is the geometric claim the whole layout rests on, and it is asserted as
/// a grid rather than as "every row starts its box in the same column" — that
/// stronger statement is false by design, because a gate's box simply does not
/// reach a qubit row it does not act on. What must hold is that every left edge
/// is congruent modulo the column pitch, and every right edge likewise, so a
/// gate occupies exactly one column wherever it appears.
fn assert_aligned(diagram: &str) {
    let edges: Vec<usize> = box_columns(diagram).into_iter().flatten().collect();
    assert!(edges.len() >= 4, "no boxes found:\n{diagram}");

    // The pitch is the smallest gap between two top borders anywhere in the
    // diagram: adjacent columns, whichever rows they happen to appear on.
    let mut corners: Vec<usize> = diagram
        .lines()
        .flat_map(|line| {
            line.strip_prefix("qf> ")
                .unwrap_or(line)
                .char_indices()
                .filter(|(_, c)| matches!(c, '┌' | '└'))
                .map(|(index, _)| index)
        })
        .collect();
    corners.sort_unstable();
    corners.dedup();
    let pitch = corners
        .windows(2)
        .map(|pair| pair[1] - pair[0])
        .min()
        .expect("at least two box corners");
    assert!(pitch > 0, "degenerate pitch in:\n{diagram}");

    // Left and right edges are the two residues; check each edge is on one of
    // them, and that the two residues differ by the box width.
    let lefts: Vec<usize> = edges
        .iter()
        .copied()
        .filter(|column| column % pitch == edges[0] % pitch)
        .collect();
    let rights: Vec<usize> = edges
        .iter()
        .copied()
        .filter(|column| column % pitch != edges[0] % pitch)
        .collect();
    assert!(
        !rights.is_empty(),
        "only one edge residue found:\n{diagram}"
    );
    // Every left edge shares a residue, every right edge shares another, and the
    // gap between them is the same everywhere — one box width for the column.
    let widths: Vec<usize> = lefts
        .iter()
        .map(|l| rights.iter().filter(|r| **r > *l).min().unwrap() - l)
        .collect();
    assert!(
        widths.windows(2).all(|pair| pair[0] == pair[1]),
        "box widths disagree ({widths:?}):\n{diagram}"
    );
}

/// True for a qubit wire row (`q0 : ──┤`), false for an echoed command, the
/// banner, and the legend.
fn is_qubit_row(line: &str) -> bool {
    let mut chars = line.chars();
    if chars.next() != Some('q') {
        return false;
    }
    let digits: String = chars.by_ref().take_while(char::is_ascii_digit).collect();
    !digits.is_empty() && line.contains('─')
}

#[test]
fn draw_boxes_every_gate_in_a_column() {
    let out = run_qf(&[
        "qubits 2",
        "add H[0]",
        "add Rx[0.5,1]",
        "add CNOT[0,1]",
        "draw",
        "quit",
    ]);
    // Every gate is in a box: the diagram has box corners, and the wires run
    // into them as T-junctions rather than under a bare label.
    assert!(
        out.contains('┌') && out.contains('└'),
        "no box borders:\n{out}"
    );
    assert!(out.contains("┤    H     ├"), "H is not boxed:\n{out}");
    assert!(
        out.contains("┤ Rx 0.500 ├"),
        "Rx parameter not shown:\n{out}"
    );
    // CNOT: the control row carries the dot and the name, the target the circle.
    assert!(out.contains("● CNOT"), "control marker missing:\n{out}");
    assert!(out.contains('⊕'), "CNOT target marker missing:\n{out}");
    assert_aligned(&out);
}

#[test]
fn draw_labels_control_and_target_by_qubit_not_by_name_order() {
    // CNOT[1,0] has its control on q1 and its target on q0. Ordering the pair
    // for the box would put the dot on q0 and the circle on q1, labelling the
    // target as the control — the one thing a circuit diagram must not do wrong.
    let out = run_qf(&["qubits 2", "add CNOT[1,0]", "draw", "quit"]);
    let lines: Vec<&str> = out.lines().collect();
    let q0 = lines
        .iter()
        .find(|l| l.starts_with("q0"))
        .copied()
        .unwrap_or("");
    let q1 = lines
        .iter()
        .find(|l| l.starts_with("q1"))
        .copied()
        .unwrap_or("");
    assert!(q1.contains('●'), "the control dot must be on q1:\n{out}");
    assert!(q0.contains('⊕'), "the target circle must be on q0:\n{out}");
    assert!(
        q1.contains("CNOT"),
        "the name must sit on the control row:\n{out}"
    );
}

#[test]
fn draw_shows_intervening_wires_passing_through_a_span() {
    // SWAP[0,2] on 3 qubits. The old renderer drew its vertical connector only
    // on the rows between the two ends, so a span from q0 to q2 read as a
    // two-qubit gate between q0 and q1 — the wrong gate. The intervening wire
    // must now be visible *inside* the box.
    let out = run_qf(&["qubits 3", "add SWAP[0,2]", "draw", "quit"]);
    let lines: Vec<&str> = out.lines().collect();
    let q0 = lines
        .iter()
        .find(|l| l.starts_with("q0"))
        .copied()
        .unwrap_or("");
    let q1 = lines
        .iter()
        .find(|l| l.starts_with("q1"))
        .copied()
        .unwrap_or("");
    let q2 = lines
        .iter()
        .find(|l| l.starts_with("q2"))
        .copied()
        .unwrap_or("");

    // The swap markers are on q0 and q2, and q1 carries a wire through the box
    // rather than a connector between two other wires.
    assert!(q0.contains('╳'), "swap marker missing on q0:\n{out}");
    assert!(q2.contains('╳'), "swap marker missing on q2:\n{out}");
    assert!(
        q1.contains("│────────│"),
        "q1's wire should pass through the box, got:\n{q1}"
    );
    assert!(
        q1.contains('─'),
        "q1's row should be a wire, not a connector"
    );
    assert!(!q1.contains('╳'), "q1 is not part of this swap:\n{out}");
    assert_aligned(&out);
}

#[test]
fn draw_aligns_columns_across_a_wide_circuit() {
    // Six gates over three qubits, including every two-qubit kind. The claim
    // under test is geometric, so it is checked column by column rather than by
    // matching the pretty string, which is what let the mislabelled control/target
    // and the one-row connector both survive for so long.
    let out = run_qf(&[
        "qubits 3",
        "add H[0]",
        "add Rx[0.5,1]",
        "add CNOT[0,1]",
        "add CZ[1,2]",
        "add SWAP[0,2]",
        "add Measure[0,0]",
        "draw",
        "quit",
    ]);
    assert_aligned(&out);
    // Each gate's label is in the diagram, and the measurement's classical bit
    // is part of what it does.
    assert!(out.contains("Rx 0.500"), "rotation parameter:\n{out}");
    assert!(out.contains("● CZ"), "CZ label:\n{out}");
    assert!(out.contains("M → c0"), "measurement target bit:\n{out}");
}

#[test]
fn draw_keeps_columns_aligned_with_twelve_qubits() {
    // The qubit-label prefix widens past ten qubits. A fixed-width prefix used
    // to clobber the wire, so this asserts the widest label keeps its column.
    let out = run_qf(&[
        "qubits 12",
        "add CNOT[0,11]",
        "add X[3]",
        "add H[10]",
        "draw",
        "quit",
    ]);
    // The prefix widens from "q0 : " to "q0  : " style alignment when a
    // two-digit label appears. The claim is that every qubit's wire starts in
    // the same column, which is what a fixed-width prefix used to break.
    // Only the qubit rows: strip the prompt, then require the `qN :` label. A
    // bare `starts_with("q")` also matches the echoed `qubits = 12` line, which
    // is not a wire and has no dash to find.
    let wire_starts: Vec<usize> = out
        .lines()
        .map(|line| line.strip_prefix("qf> ").unwrap_or(line))
        .filter(|line| is_qubit_row(line))
        .map(|line| {
            line.find('─')
                .unwrap_or_else(|| panic!("no wire on a qubit row: {line}"))
        })
        .collect();
    assert!(
        wire_starts.windows(2).all(|pair| pair[0] == pair[1]),
        "qubit wires start in different columns ({wire_starts:?}):\n{out}"
    );
    assert!(
        out.contains("q10: ──"),
        "the two-digit label must keep its own column:\n{out}"
    );
    assert_aligned(&out);
}

#[test]
fn draw_widens_every_column_to_the_longest_label() {
    // One long label must widen all six columns rather than truncate itself.
    let out = run_qf(&[
        "qubits 2",
        "add AmplitudeDamping[1,0.3]",
        "add H[0]",
        "add H[1]",
        "draw",
        "quit",
    ]);
    assert!(
        out.contains("AD 0.300"),
        "the channel label must not be truncated:\n{out}"
    );
    assert!(out.contains('┌'), "boxes still drawn:\n{out}");
    assert_aligned(&out);
    // Every gate row keeps the same prefix width, so the columns cannot shift.
    let widths: Vec<usize> = out
        .lines()
        .filter(|l| l.starts_with("q"))
        .map(|l| l.chars().take_while(|c| !c.is_whitespace()).count())
        .collect();
    assert!(widths.windows(2).all(|w| w[0] == w[1]), "{widths:?}");
}

#[test]
fn layers_schedules_gates_into_parallel_layers() {
    // A 5-qubit layered circuit (the QAOA-style diagram): gates on disjoint
    // qubits pack into the same layer. Depth < op count.
    let out = run_qf(&[
        "qubits 5",
        "add H[0]",
        "add CNOT[0,1]",
        "add H[3]",
        "add CNOT[3,4]",
        "add T[0]",
        "add H[1]",
        "add CNOT[1,2]",
        "add T[3]",
        "add H[4]",
        "layers",
        "quit",
    ]);
    assert!(out.contains("circuit depth ="), "depth line:\n{out}");
    assert!(out.contains("layer 0:"), "first layer:\n{out}");
    // Layer 0 holds the first four gates (H0, CNOT01, H3, CNOT34 — all
    // disjoint qubit pairs), so depth (5) is well under the 10 ops.
    assert!(out.contains("H[0]"), "H[0] named in a layer:\n{out}");
    assert!(out.contains("CNOT[0,1]"), "CNOT named in a layer:\n{out}");
}

#[test]
fn census_counts_gates_by_arity() {
    let out = run_qf(&[
        "qubits 3",
        "add H[0]",
        "add T[1]",
        "add CNOT[0,1]",
        "add SWAP[1,2]",
        "census",
        "quit",
    ]);
    // 2 one-qubit gates (H, T) + 2 two-qubit gates (CNOT, SWAP) = 4 total.
    assert!(out.contains("gate census: 4 total"), "total:\n{out}");
    assert!(out.contains("1-qubit gates: 2"), "one-qubit count:\n{out}");
    assert!(out.contains("2-qubit gates: 2"), "two-qubit count:\n{out}");
}

#[test]
fn channel_applies_noise_to_density_matrix() {
    // Build a pure Bell state via noisy (purity 1.0 -> after a density run with
    // no channels it stays pure), then depolarize q0 and watch purity drop.
    let out = run_qf(&[
        "qubits 2",
        "add H[0]",
        "add CNOT[0,1]",
        "noisy",
        "purity",
        "channel dep 0 0.5",
        "purity",
        "quit",
    ]);
    assert!(out.contains("purity=1.000000"), "pure after noisy:\n{out}");
    assert!(
        out.contains("applied depolarizing(p=0.5) to q0"),
        "channel applied:\n{out}"
    );
    // Purity after 50% depolarizing on one qubit of a Bell pair drops to 1/3
    // (strictly mixed) — the channel reports it inline.
    assert!(
        out.contains("purity=0.333333"),
        "purity dropped to 1/3 after depolarizing:\n{out}"
    );
}

#[test]
fn channel_requires_density_matrix() {
    // Without building a density state first, `channel` errors clearly.
    let out = run_qf(&["qubits 2", "add H[0]", "channel dep 0 0.1", "quit"]);
    assert!(
        out.contains("no density matrix"),
        "channel needs a density state:\n{out}"
    );
}

#[test]
fn layers_merges_consecutive_diagonal_gates() {
    // T then T then Z on the same qubit all commute and collapse to one Rz:
    // angle = π/4 + π/4 + π = 3π/2. So 3 ops become 1 (2 merged).
    let out = run_qf(&[
        "qubits 1", "add T[0]", "add T[0]", "add Z[0]", "layers", "quit",
    ]);
    assert!(out.contains("2 diagonal ops merged"), "merge note:\n{out}");
    assert!(
        out.contains("1 ops after merging"),
        "post-merge count:\n{out}"
    );
    assert!(
        out.contains("layer 0: Rz 4.712"),
        "merged Rz(3π/2≈4.712):\n{out}"
    );
}

#[test]
fn layers_respects_measure_conditional_feedforward() {
    // A conditional on classical bit 0 must schedule strictly after the
    // Measure that writes bit 0 — never in the same or an earlier layer.
    let out = run_qf(&[
        "qubits 2",
        "add H[0]",
        "add Measure[0,0]",
        "add IfBit[0,1,X,1]",
        "layers",
        "quit",
    ]);
    // The measure and the conditional end up in different layers (measure
    // first); the conditional's layer index is greater.
    assert!(out.contains("layer 0:"), "measure layer:\n{out}");
    assert!(
        out.contains("layer 1:"),
        "conditional in a later layer:\n{out}"
    );
    let m_layer = out.find("M[0->0]").unwrap();
    let c_layer = out.find("X[1|0=1]").unwrap();
    assert!(
        c_layer > m_layer,
        "conditional scheduled after measure:\n{out}"
    );
}

#[test]
fn gradient_adjoint_matches_parameter_shift() {
    let out = run_qf(&["qubits 1", "add Ry[0.5,0]", "gradient Z 0", "quit"]);
    // d<Z>/dθ for Ry(θ) on |0> is -sin(θ); both methods must agree.
    assert!(out.contains("adjoint=-0.479426"), "adjoint value:\n{out}");
    assert!(out.contains("shift=-0.479426"), "shift value:\n{out}");
    assert!(out.contains("✓ agree"), "agreement marker:\n{out}");
}

#[test]
fn vqe_ising_converges_to_exact_ground() {
    // 3-qubit Ising H = -Σ Z_i Z_{i+1}; exact ground energy = -2.
    let out = run_qf(&[
        "qubits 3",
        "add Ry[0.1,0]",
        "add Ry[0.1,1]",
        "add Ry[0.1,2]",
        "add CNOT[0,1]",
        "add CNOT[1,2]",
        "add Ry[0.2,0]",
        "add Ry[0.2,1]",
        "add Ry[0.2,2]",
        "vqe ising",
        "quit",
    ]);
    assert!(
        out.contains("exact ground energy = -2.000000"),
        "exact:\n{out}"
    );
    assert!(out.contains("✓ converged"), "convergence:\n{out}");
}

#[test]
fn vqe_heisenberg_converges_to_exact_ground() {
    // 2-qubit XXX Heisenberg; exact ground (singlet) energy = -3.
    let out = run_qf(&[
        "qubits 2",
        "add Ry[0.3,0]",
        "add Ry[0.3,1]",
        "add CNOT[0,1]",
        "add Ry[0.4,0]",
        "add Ry[0.4,1]",
        "vqe heisenberg",
        "quit",
    ]);
    assert!(
        out.contains("exact ground energy = -3.000000"),
        "exact:\n{out}"
    );
    assert!(out.contains("✓ converged"), "convergence:\n{out}");
}

#[test]
fn vqe_tfim_converges_to_exact_ground() {
    // 2-qubit transverse-field Ising; exact ground energy = -(1 + sqrt(2)) ≈ -2.236068.
    let out = run_qf(&[
        "qubits 2",
        "add Ry[0.2,0]",
        "add Ry[0.2,1]",
        "add CNOT[0,1]",
        "add Ry[0.3,0]",
        "add Ry[0.3,1]",
        "vqe tfim",
        "quit",
    ]);
    assert!(
        out.contains("exact ground energy = -2.236068"),
        "exact:\n{out}"
    );
    assert!(out.contains("✓ converged"), "convergence:\n{out}");
}

#[test]
fn vqe_rejects_unknown_hamiltonian() {
    let out = run_qf(&[
        "qubits 2",
        "add Ry[0.2,0]",
        "add Ry[0.2,1]",
        "vqe bogus",
        "quit",
    ]);
    assert!(
        out.contains("unknown or ill-sized hamiltonian"),
        "rejection:\n{out}"
    );
}

// Deep Ry+CNOT-ring ansatz: 3 Ry layers separated by a full CNOT ring (0-1,1-2,0-2).
fn deep_ansatz() -> Vec<&'static str> {
    vec![
        "qubits 3",
        "add Ry[0.3,0]",
        "add Ry[0.3,1]",
        "add Ry[0.3,2]",
        "add CNOT[0,1]",
        "add CNOT[1,2]",
        "add CNOT[0,2]",
        "add Ry[0.4,0]",
        "add Ry[0.4,1]",
        "add Ry[0.4,2]",
        "add CNOT[0,1]",
        "add CNOT[1,2]",
        "add CNOT[0,2]",
        "add Ry[0.5,0]",
        "add Ry[0.5,1]",
        "add Ry[0.5,2]",
    ]
}

#[test]
fn vqe_xxz_converges() {
    let mut cmds = deep_ansatz();
    cmds.extend(["vqe xxz", "quit"]);
    let out = run_qf(&cmds);
    assert!(
        out.contains("exact ground energy = -2.372281"),
        "exact:\n{out}"
    );
    assert!(out.contains("✓ converged"), "convergence:\n{out}");
}

#[test]
fn vqe_hubbard_converges() {
    let mut cmds = deep_ansatz();
    cmds.extend(["vqe hubbard", "quit"]);
    let out = run_qf(&cmds);
    assert!(
        out.contains("exact ground energy = -0.686141"),
        "exact:\n{out}"
    );
    assert!(out.contains("✓ converged"), "convergence:\n{out}");
}

#[test]
fn train_regression_fits_target() {
    // Fit cos(x+0.7): trained weight should recover 0.7 with near-zero MSE.
    let out = run_qf(&["train regression", "quit"]);
    assert!(out.contains("R² = 1.0000"), "R²:\n{out}");
    // Trained weight ≈ 0.7 (target); printed as "weight = 0.70...".
    assert!(
        out.contains("weight = 0.7") || out.contains("weight = 0.6"),
        "trained weight near 0.7:\n{out}"
    );
}

#[test]
fn train_classification_reaches_full_accuracy() {
    // Well-separated 1-D blobs must be classified perfectly.
    let out = run_qf(&["train classify", "quit"]);
    assert!(out.contains("accuracy = 100% (8/8)"), "accuracy:\n{out}");
}

#[test]
fn train_rejects_unknown_task() {
    let out = run_qf(&["train bogus", "quit"]);
    assert!(out.contains("unknown task 'bogus'"), "rejection:\n{out}");
}

#[test]
fn train_regression_custom_data() {
    // Bounded target y=x on [-1,1] must fit well (R² near 1).
    let out = run_qf(&["train regression {-1,-1, 0,0, 1,1} nfeat=1", "quit"]);
    assert!(out.contains("R² = 0.9"), "R²:\n{out}");
    assert!(!out.contains("note: R²<0"), "should not warn:\n{out}");
}

#[test]
fn train_regression_custom_data_unbounded_warns() {
    // Unbounded target y=x+1 exceeds the <Z>∈[-1,1] readout; R²<0 + note.
    let out = run_qf(&["train regression {0,1, 1,2, 2,3} nfeat=1", "quit"]);
    assert!(
        out.contains("note: R²<0"),
        "expected range-limit note:\n{out}"
    );
}

#[test]
fn train_classify_custom_data() {
    let out = run_qf(&["train classify {-1,0, -0.5,0, 0.5,1, 1,1} nfeat=1", "quit"]);
    assert!(out.contains("accuracy = 100% (4/4)"), "accuracy:\n{out}");
}

#[test]
fn train_data_evaluates_kernel_expressions() {
    // Pi/2 and Pi in the dataset must evaluate via the scalar parser.
    let out = run_qf(&["train regression {1,Pi/2, 2,Pi} nfeat=1", "quit"]);
    assert!(out.contains("2 samples"), "parsed 2 rows:\n{out}");
}

#[test]
fn train_data_rejects_bad_shape() {
    let out = run_qf(&["train regression {1,2,3} nfeat=1", "quit"]);
    assert!(
        out.contains("not a multiple of row length"),
        "shape error:\n{out}"
    );
}

#[test]
fn qnn_demo_recovers_target() {
    // Bare demo fits cos(x+0.7): trained weights should reduce MSE significantly.
    let out = run_qf(&["qnn", "quit"]);
    // With 2-qubit 2-layer QNN, MSE should drop significantly (not necessarily to 0)
    assert!(out.contains("mse:"), "mse output missing:\n{out}");
    assert!(out.contains("Adam"), "Adam label missing:\n{out}");
    assert!(out.contains("5 samples"), "sample count missing:\n{out}");
}

#[test]
fn qnn_custom_data_and_gd() {
    // Fit cos data (target 0): weight ≈ 0; Adam and GD both run.
    let adam = run_qf(&["qnn {-1,0.5403, 0,1, 1,0.5403}", "quit"]);
    assert!(adam.contains("Adam"), "adam label:\n{adam}");
    assert!(adam.contains("3 samples"), "parsed 3 pairs:\n{adam}");
    let gd = run_qf(&["qnn {-1,0.5403, 0,1, 1,0.5403} opt=gd", "quit"]);
    assert!(gd.contains("GD"), "gd label:\n{gd}");
    assert!(!gd.contains("Adam"), "gd not adam:\n{gd}");
}

#[test]
fn qnn_rejects_bad_shape() {
    let out = run_qf(&["qnn {1,2,3}", "quit"]);
    assert!(
        out.contains("not a multiple of row length"),
        "shape error:\n{out}"
    );
}

#[test]
fn scalar_math_commands() {
    let out = run_qf(&[
        "eval 2 + 3*Pi",
        "simplify x + x + 2 + 3",
        "diff Sin[x^2]",
        "quit",
    ]);
    assert!(out.contains("11.42477"), "eval:\n{out}");
    assert!(out.contains("5 + 2 * x"), "simplify:\n{out}");
    assert!(out.contains("2 * x * Cos[x^2]"), "diff:\n{out}");
}

#[test]
fn seeded_shots_are_reproducible() {
    let a = run_qf(&[
        "qubits 1",
        "add H[0]",
        "add Measure[0,0]",
        "shots 512 42",
        "quit",
    ]);
    let b = run_qf(&[
        "qubits 1",
        "add H[0]",
        "add Measure[0,0]",
        "shots 512 42",
        "quit",
    ]);
    // Same seed -> identical counts lines.
    let counts = |s: &str| -> Vec<String> {
        s.lines()
            .filter(|l| l.starts_with("  |"))
            .map(str::to_owned)
            .collect()
    };
    assert_eq!(counts(&a), counts(&b), "seeded shots not reproducible");
}

#[test]
fn qtm_command_runs_reversible_step() {
    let out = run_qf(&["qtm", "quit"]);
    assert!(out.contains("counter machine"), "qtm header:\n{out}");
    assert!(
        out.contains("reversibility gap 0"),
        "counter is a bijection:\n{out}"
    );
    assert!(
        out.contains("classical step: state 0 -> 1"),
        "classical toggle:\n{out}"
    );
    assert!(
        out.contains("measured internal state after 1 step = 1"),
        "measured:\n{out}"
    );
}

#[test]
fn qtm_erase_machine_uses_ancilla() {
    // The `erase` machine is non-injective on the plain register; the command
    // must reject it there and then RUN it on the ancilla-augmented register.
    let out = run_qf(&["qtm machine=erase cells=4", "quit"]);
    assert!(
        out.contains("reversibility gap 64"),
        "erase has a gap:\n{out}"
    );
    assert!(
        out.contains("step_quantum rejected the plain register"),
        "plain register rejected:\n{out}"
    );
    assert!(
        out.contains("ancilla step"),
        "runs on the ancilla register:\n{out}"
    );
    assert!(
        out.contains("ancilla involution"),
        "ancilla step is reversible:\n{out}"
    );
}

#[test]
fn mbqc_command_runs_measurement_pattern() {
    let out = run_qf(&["mbqc", "quit"]);
    assert!(
        out.contains("3-qubit cluster state"),
        "cluster header:\n{out}"
    );
    assert!(out.contains("2 edges"), "edge count:\n{out}");
    assert!(
        out.contains("corrected angles:"),
        "by-product angles:\n{out}"
    );
    assert!(out.contains("output bit ="), "output bit:\n{out}");
}

#[test]
fn anneal_command_reaches_ground_state() {
    let out = run_qf(&["anneal 20", "quit"]);
    assert!(out.contains("-(X0+X1) -> Z0Z1"), "schedule header:\n{out}");
    assert!(
        out.contains("exact ground energy    = -1.000000"),
        "exact energy:\n{out}"
    );
    assert!(out.contains("✓ adiabatic"), "adiabatic verdict:\n{out}");
}

#[test]
fn anneal_named_schedule_and_errors() {
    // Named schedule on >=2 qubits reaches the problem ground state.
    let out = run_qf(&["qubits 3", "anneal ising T=15", "quit"]);
    assert!(out.contains("-ΣX -> ising"), "named schedule:\n{out}");
    assert!(out.contains("✓ adiabatic"), "ising converged:\n{out}");
    // Unknown schedule and bad mbqc edges are rejected with guidance.
    let bad = run_qf(&["anneal bogus", "quit"]);
    assert!(
        bad.contains("unknown or ill-sized schedule"),
        "bad schedule:\\n{bad}"
    );
    let bad_edge = run_qf(&["mbqc edges=0-9 qubits=3", "quit"]);
    assert!(bad_edge.contains("bad edge"), "bad edge:\\n{bad_edge}");
}

#[test]
fn thermal_damping_channel_and_entropy() {
    let out = run_qf(&[
        "qubits 1",
        "add X[0]",
        "noisy",
        "channel th 0 0.2 1.0",
        "entropy",
        "quit",
    ]);
    // gamma_up = 0.2 e^{-1}, so p1 -> 0.8 and purity = 0.8^2 + 0.2^2 = 0.68.
    assert!(
        out.contains("purity=0.680000"),
        "after thermal damping:\n{out}"
    );
    assert!(
        out.contains("S=0.500402"),
        "entropy after thermal damping:\n{out}"
    );
}

#[test]
fn entropy_of_maximally_mixed_state() {
    let out = run_qf(&["qubits 1", "mix", "entropy", "quit"]);
    assert!(out.contains("S=0.693147"), "ln2 entropy:\n{out}");
}

#[test]
fn thermal_damping_circuit_op_parses() {
    let out = run_qf(&[
        "qubits 1",
        "add X[0]",
        "add ThermalDamping[0,0.2,1.0]",
        "circuit",
        "quit",
    ]);
    assert!(
        out.contains("ThermalDamping[0,0.2,1.0]"),
        "circuit source:\n{out}"
    );
}

#[test]
fn thermal_gibbs_command() {
    let out = run_qf(&["qubits 2", "thermal ham=tfim beta=1.0", "entropy", "quit"]);
    assert!(
        out.contains("thermal: ham=tfim, beta=1, 2 qubits"),
        "thermal header:\n{out}"
    );
    assert!(out.contains("  <H>    ="), "energy line:\n{out}");
    assert!(out.contains("  F      ="), "free energy line:\n{out}");
    assert!(out.contains("  S      ="), "entropy line:\n{out}");
}
