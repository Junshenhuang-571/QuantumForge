//! ASCII circuit renderer: boxed gates on shared-rail qubit wires.
//!
//! The layout is a character grid with one row per *rail* rather than one row
//! per qubit, which is what lets a two-qubit gate span any pair of wires
//! without touching the wires in between:
//!
//! ```text
//!        ┌───────────┐                    ┌───────────┐
//!  q0  : ─┤ H        ├─────────────•──────┤ SWAP      ├──╳──
//!        └───────────┘             │      │           │  │
//!  q1  : ───────────[Rx 0.500]─────⊕──────┤  ───────  ├──╳──
//!        ┌───────────┐             │      └───────────┘  │
//!  q2  : ─┤ ...      ├─────────────•────────────────────╳──
//!        └───────────┘
//! ```
//!
//! Rails are `0 .. 2*qubits`: even rails are qubit wires, odd rails are the gap
//! between two wires, and rails `0` and `2*qubits` are the outer margins. A
//! one-qubit gate draws its top border on the rail above its wire and its
//! bottom border on the rail below, so its box is three rails tall but only its
//! own wire row carries a gate label. A two-qubit gate draws borders on the
//! rails outside the wires it spans, its name on the first wire and its target
//! marker on the last, and every rail in between carries the box's side walls —
//! which is what makes a span across `q0 .. q2` show `q1`'s wire passing
//! *through* the gate instead of a connector that only reaches one row.
//!
//! Every gate column is the same width, and that width is computed from the
//! widest label in the circuit rather than fixed, so no label is ever truncated
//! and no column ever runs into its neighbour.

use crate::{CircuitOp, Gate};

/// Wires are drawn with two dashes of clearance on either side of a box, so a
/// box never touches its neighbour and the wire reads as continuous.
const LEAD: usize = 2;
/// Dashes to leave after the last box, so the wire visibly continues.
const TAIL: usize = 2;
/// Inside a box, one space of padding on each side of the content.
const INNER_PAD: usize = 1;

/// One content line of a gate, positioned inside a box.
struct Content {
    /// The rail row the text sits on.
    rail: usize,
    /// The text itself.
    text: String,
}

/// A box to stamp into the grid: borders plus the content lines it holds.
struct Box {
    /// First rail of the box body (exclusive of the top border).
    top: usize,
    /// Last rail of the box body (exclusive of the bottom border).
    bottom: usize,
    /// Columns the box occupies, inclusive on both ends.
    left: usize,
    right: usize,
    content: Vec<Content>,
}

impl Box {
    /// True if `rail` is one of this box's body rails, i.e. the rails that get
    /// the side walls `│` rather than a horizontal border.
    fn spans(&self, rail: usize) -> bool {
        (self.top..=self.bottom).contains(&rail)
    }
}

/// A writable character grid. Missing cells read as spaces, so writing outside
/// a row's current extent is safe and needs no pre-fill.
struct Grid {
    rows: Vec<Vec<char>>,
}

impl Grid {
    fn new(rails: usize) -> Self {
        Self {
            rows: vec![Vec::new(); rails],
        }
    }

    /// Width of the widest row, used to pad every row to the same length so the
    /// diagram's right edge is flush.
    fn width(&self) -> usize {
        self.rows.iter().map(Vec::len).max().unwrap_or(0)
    }

    fn set(&mut self, rail: usize, column: usize, ch: char) {
        let row = &mut self.rows[rail];
        if row.len() <= column {
            row.resize(column + 1, ' ');
        }
        row[column] = ch;
    }

    /// Fill `columns` inclusive of `from` with `ch`, leaving anything already
    /// written alone where `ch` is not the fill character.
    fn fill(&mut self, rail: usize, from: usize, columns: usize, ch: char) {
        for column in from..from + columns {
            self.set(rail, column, ch);
        }
    }

    fn into_lines(self) -> Vec<String> {
        let width = self.width();
        self.rows
            .into_iter()
            .map(|row| {
                let mut line: String = row.into_iter().collect();
                // Trim the trailing spaces the grid accumulated, but keep the
                // border rows' internal structure: only the far right is dead.
                while line.len() < width {
                    line.push(' ');
                }
                line.trim_end().to_owned()
            })
            .collect()
    }
}

/// The rail that qubit `q`'s wire sits on.
fn wire_rail(q: usize) -> usize {
    2 * q + 1
}

/// The rail above qubit `q`'s wire, where a one-qubit gate's top border goes.
fn rail_above(q: usize) -> usize {
    wire_rail(q) - 1
}

/// The rail below qubit `q`'s wire, where a one-qubit gate's bottom border goes.
fn rail_below(q: usize) -> usize {
    wire_rail(q) + 1
}

/// Content lines for every gate kind, in layout order.
///
/// The first qubit a gate touches carries the gate's name, the last carries the
/// marker that shows the role it plays on that wire, and a two-qubit gate puts
/// the pair it acts on in the rails between. Returning content rather than
/// drawing directly keeps the box geometry in one place and the wording in
/// another.
fn gate_content(op: &CircuitOp) -> Vec<Content> {
    match op {
        CircuitOp::SingleQubit { gate, target } => {
            vec![Content {
                rail: wire_rail(*target),
                text: gate_label(gate),
            }]
        }
        CircuitOp::Channel { channel, target } => vec![Content {
            rail: wire_rail(*target),
            text: channel_label(channel),
        }],
        // Markers are placed by the qubit they belong to, never by the order the
        // two qubits appear in the gate's name. `Cnot[1, 0]` has its control on
        // q1 and its target on q0, and ordering the pair for the *box* would
        // silently put the dot on q0 and the circle on q1 — labelling the target
        // as the control, which is the one thing a circuit diagram must not do
        // wrong. The box geometry uses `op_span`, which does order; the content
        // must not.
        CircuitOp::Cnot { control, target } => vec![
            Content {
                rail: wire_rail(*control),
                text: "● CNOT".to_owned(),
            },
            Content {
                rail: wire_rail(*target),
                text: "⊕".to_owned(),
            },
        ],
        CircuitOp::Cz { first, second } => {
            let other = if *first == *second {
                None
            } else {
                Some(*second)
            };
            let mut content = vec![Content {
                rail: wire_rail(*first),
                text: "● CZ".to_owned(),
            }];
            if let Some(qubit) = other {
                content.push(Content {
                    rail: wire_rail(qubit),
                    text: "●".to_owned(),
                });
            }
            content
        }
        // One content line per rail. A first draft put the gate name and the
        // `on |0>` condition on the *same* rail, and they overwrote each other
        // into `○ on |0>500` — which reads as a gate neither written nor drawn.
        // The condition is a property of the gate rather than of the wire, so it
        // goes in the legend where every row of the diagram already points.
        CircuitOp::ChiralPhase {
            theta,
            control,
            target,
        } => vec![
            Content {
                rail: wire_rail(*control),
                text: format!("○ CPS {theta:.3}"),
            },
            Content {
                rail: wire_rail(*target),
                text: "◌".to_owned(),
            },
        ],
        CircuitOp::Swap { first, second } => {
            let other = if *first == *second {
                None
            } else {
                Some(*second)
            };
            let mut content = vec![Content {
                rail: wire_rail(*first),
                text: "╳ SWAP".to_owned(),
            }];
            if let Some(qubit) = other {
                content.push(Content {
                    rail: wire_rail(qubit),
                    text: "╳".to_owned(),
                });
            }
            content
        }
        // One line per wire the isometry spans, so the box covers every rail it
        // acts on. The label names the gate and its width, not the matrix.
        CircuitOp::Isometry { iso, qubits } => qubits
            .iter()
            .enumerate()
            .map(|(t, &q)| Content {
                rail: wire_rail(q),
                text: if t == 0 {
                    format!("ISO {}q", iso.output_qubits())
                } else {
                    "│".to_owned()
                },
            })
            .collect(),
        CircuitOp::Measure {
            target,
            classical_bit,
        } => vec![Content {
            rail: wire_rail(*target),
            // The classical bit is part of what the gate does, so it belongs in
            // the box rather than in a footnote.
            text: format!("M → c{classical_bit}"),
        }],
        CircuitOp::ConditionalSingleQubit {
            gate,
            target,
            classical_bit,
            value,
        } => vec![Content {
            rail: wire_rail(*target),
            // The value the bit must hold is part of the condition, so leaving
            // it out would describe a conditional that is not the one applied.
            text: format!("{} if c{classical_bit}={value}", gate_label(gate)),
        }],
    }
}

/// The qubits an operation acts on, as an inclusive range for the box it needs.
fn op_span(op: &CircuitOp) -> (usize, usize) {
    match op {
        CircuitOp::SingleQubit { target, .. }
        | CircuitOp::Channel { target, .. }
        | CircuitOp::Measure { target, .. } => (*target, *target),
        CircuitOp::ConditionalSingleQubit { target, .. } => (*target, *target),
        CircuitOp::Cnot { control, target } => ordered(*control, *target),
        CircuitOp::Cz { first, second } => ordered(*first, *second),
        CircuitOp::Swap { first, second } => ordered(*first, *second),
        CircuitOp::ChiralPhase {
            control, target, ..
        } => ordered(*control, *target),
        CircuitOp::Isometry { qubits, .. } => {
            let lo = qubits.iter().copied().min().unwrap_or(0);
            let hi = qubits.iter().copied().max().unwrap_or(0);
            (lo, hi)
        }
    }
}

fn ordered(a: usize, b: usize) -> (usize, usize) {
    if a <= b { (a, b) } else { (b, a) }
}

/// A gate's box label: the name for parameterless gates, and the name with its
/// angle to three places for the rotations, since an angle is what the gate
/// actually is.
pub fn gate_label(gate: &Gate) -> String {
    match gate {
        Gate::I => "I".to_owned(),
        Gate::X => "X".to_owned(),
        Gate::Y => "Y".to_owned(),
        Gate::Z => "Z".to_owned(),
        Gate::H => "H".to_owned(),
        Gate::S => "S".to_owned(),
        Gate::Sdg => "S†".to_owned(),
        Gate::T => "T".to_owned(),
        Gate::Tdg => "T†".to_owned(),
        Gate::Rx(t) => format!("Rx {t:.3}"),
        Gate::Ry(t) => format!("Ry {t:.3}"),
        Gate::Rz(t) => format!("Rz {t:.3}"),
    }
}

/// A noise channel's box label, with its rate to three places so two channels
/// of the same kind are distinguishable at a glance.
pub fn channel_label(channel: &crate::NoiseChannel) -> String {
    match channel {
        crate::NoiseChannel::Depolarizing { probability } => {
            format!("Dep {probability:.3}")
        }
        crate::NoiseChannel::AmplitudeDamping { gamma } => format!("AD {gamma:.3}"),
        crate::NoiseChannel::PhaseDamping { gamma } => format!("PD {gamma:.3}"),
        crate::NoiseChannel::ThermalDamping {
            gamma_down,
            beta_delta,
        } => format!("TD {gamma_down:.3}@{beta_delta:.2}"),
    }
}

/// Render a circuit as boxed gates on shared qubit rails.
///
/// The width of a gate column is the widest content line in the circuit plus
/// its padding, so nothing is truncated and columns never collide. An empty
/// circuit renders as bare wires, because that is what it is.
pub fn render(qubits: usize, ops: &[CircuitOp]) -> String {
    // Total rails: one above each wire, one for each wire, one below the last.
    let rails = 2 * qubits + 1;
    let mut grid = Grid::new(rails);

    // The qubit-label prefix is shared by every rail so the columns line up,
    // and its width is computed from the longest label ("q10 : " for 11 qubits)
    // rather than fixed at 3, which is what used to clobber the wires.
    let label_width = (0..qubits)
        .map(|q| format!("q{q}").len())
        .max()
        .unwrap_or(1);
    let prefix = label_width + 2; // "qN" + ':' + ' '
    let body_start = prefix + LEAD;

    // Column width from the widest content line, so a long label widens every
    // column rather than being cut off.
    let widest = ops
        .iter()
        .flat_map(gate_content)
        .map(|content| content.text.chars().count())
        .max()
        .unwrap_or(0);
    let inner = widest + 2 * INNER_PAD;
    let pitch = inner + 2 + LEAD; // box borders, content, and the wire on both sides

    // Bare wires first: every wire rail is continuous dashes across the whole
    // diagram, and gates overwrite the parts they occupy.
    for q in 0..qubits {
        let rail = wire_rail(q);
        let label = format!("{:<label_width$}: ", format!("q{q}"));
        for (column, ch) in label.chars().enumerate() {
            grid.set(rail, column, ch);
        }
        // The dash fill starts at the label's own length: prefix is derived from
        // label_width, and a fixed offset here would overwrite the label's last
        // character and read as a shorter prefix than it is.
        // Fill the wire to the full width now; boxes replace their span later.
        let total = body_start + ops.len().saturating_sub(1) * pitch + inner + 2 + TAIL;
        grid.fill(
            rail,
            label.chars().count(),
            total - label.chars().count(),
            '─',
        );
    }

    for (column_index, op) in ops.iter().enumerate() {
        let left = body_start + column_index * pitch;
        let right = left + inner + 1;
        let (low, high) = op_span(op);
        let content = gate_content(op);

        // A gate's box covers the rails strictly outside the wires it spans, so
        // a one-qubit gate borrows the rail above and the rail below, and a
        // two-qubit gate reaches out to the margins on both sides.
        let boxed = Box {
            top: rail_above(low),
            bottom: rail_below(high),
            left,
            right,
            content,
        };

        // Horizontal borders on the rails above and below the whole span.
        let (mut i, total) = (boxed.left, inner + 2);
        while i < boxed.left + total {
            grid.set(boxed.top, i, '─');
            grid.set(boxed.bottom, i, '─');
            i += 1;
        }
        grid.set(boxed.top, boxed.left, '┌');
        grid.set(boxed.top, boxed.right, '┐');
        grid.set(boxed.bottom, boxed.left, '└');
        grid.set(boxed.bottom, boxed.right, '┘');

        // Side walls on every body rail. On a rail the gate acts on the wall is
        // a T-junction — `┤` on the left, `├` on the right — because the wire
        // runs through it; on every other rail it is a plain `│`, including the
        // wire rows that pass through a multi-qubit span.
        for rail in boxed.top + 1..boxed.bottom {
            if !boxed.spans(rail) {
                continue;
            }
            let own_wire = boxed.content.iter().any(|entry| entry.rail == rail);
            grid.set(rail, boxed.left, if own_wire { '┤' } else { '│' });
            grid.set(rail, boxed.right, if own_wire { '├' } else { '│' });
        }

        // Clear each content rail's interior before writing the label into it.
        // The wire fill put dashes across every wire row, and a box that does
        // not remove them leaves the wire showing *through* the gate — which
        // reads as a wire and not as a gate interior. The rails that are meant
        // to show a wire passing through are the ones a multi-qubit gate does
        // not act on, and they are left alone.
        for entry in &boxed.content {
            for column in boxed.left + 1..boxed.right {
                grid.set(entry.rail, column, ' ');
            }
        }
        for entry in &boxed.content {
            let text_width = entry.text.chars().count();
            let pad = (inner - text_width) / 2;
            for (offset, ch) in entry.text.chars().enumerate() {
                let column = boxed.left + 1 + pad + offset;
                // Content goes in the box interior, which is exclusive of the
                // side walls, so a label wider than the interior is a bug in
                // the width calculation rather than something to truncate.
                debug_assert!(
                    column < boxed.right,
                    "gate content overflows its box: {}",
                    entry.text
                );
                grid.set(entry.rail, column, ch);
            }
        }
    }

    let mut lines = grid.into_lines();
    // Legend, on its own rails beneath the diagram so it cannot collide with a
    // wire. Glyphs only for the things a reader cannot infer.
    let pad = " ".repeat(prefix);
    lines.push(format!(
        "{pad}legend  ─ wire  ┌┐└┘ box  │ box side  ● control  ⊕ CNOT target  ╳ swap  M measure"
    ));
    lines.push(format!(
        "{pad}        ○ CPS is a phase rotation on the target, gated on the control being |0>"
    ));
    lines.join("\n")
}
