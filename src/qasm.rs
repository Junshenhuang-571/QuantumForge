//! QASM 2.0 parser — the standard quantum assembly interchange format.
//!
//! Parses OpenQASM 2.0 into a [`Circuit`], letting users import circuits from
//! Qiskit, IBM Quantum, and every other QASM-compatible tool.
//!
//! Supported:
//! - `OPENQASM 2.0;` header
//! - `qreg name[size];` / `creg name[size];` declarations
//! - Single-qubit gates: `x`, `y`, `z`, `h`, `s`, `sdg`, `t`, `tdg`, `rx`, `ry`, `rz`, `u1`, `u2`, `u3`, `id`
//! - Two-qubit gates: `cx`, `cz`, `swap`
//! - QuantumForge `rzz(theta)` extension, expanded to CX-RZ-CX
//! - QuantumForge field-gate extensions: `bogoliubov(theta) a,b`,
//!   `hopping(theta) a,b`, and `pairing(theta) a,b` (lowered to their exact
//!   CNOT/Rz/H/S/Sdg decompositions)
//! - Three-qubit gates: `ccx` (Toffoli)
//! - `measure q[i] -> c[j];`
//! - `barrier q;`
//! - `reset q[i];`
//! - Gate definitions via `gate name(params) qargs { ... }`
//! - `include "qelib1.inc";` (skipped — standard library)
//! - Comments (`//` and `/* */`)
//!
//! Not supported (QASM 3.0 features): `gate` modifiers, `ctrl`, `pow`,
//! `gphase`, classical control flow, `if` statements.

use crate::quantum_ir::{IrValidationError, QuantumIr};
use crate::{Circuit, Gate};
use std::collections::HashMap;
use std::error::Error;
use std::fmt;

/// Error returned when a QASM 2.0 program fails to parse.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QasmError {
    /// Line number at which the error was detected.
    pub line: usize,
    /// Human-readable description of the error.
    pub message: String,
}

impl QasmError {
    fn new(line: usize, message: impl Into<String>) -> Self {
        Self {
            line,
            message: message.into(),
        }
    }
}

impl fmt::Display for QasmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "QASM error at line {}: {}", self.line, self.message)
    }
}

impl Error for QasmError {}

/// Parse a QASM 2.0 program into a [`Circuit`].
///
/// # Example
///
/// ```
/// use quantumforge::qasm::parse_qasm;
///
/// let qasm = r#"
/// OPENQASM 2.0;
/// include "qelib1.inc";
/// qreg q[2];
/// creg c[2];
/// h q[0];
/// cx q[0], q[1];
/// measure q[0] -> c[0];
/// "#;
///
/// let circuit = parse_qasm(qasm).unwrap();
/// assert_eq!(circuit.operations().len(), 3);
/// ```
pub fn parse_qasm(source: &str) -> Result<Circuit, QasmError> {
    let mut parser = QasmParser::new(source);
    parser.parse()
}

/// Parse QASM 2.0 directly into a validated typed IR, preserving declared
/// qubit and classical-register widths, including idle bits.
pub fn parse_qasm_ir(source: &str) -> Result<QuantumIr, QasmIrError> {
    let mut parser = QasmParser::new(source);
    let circuit = parser.parse().map_err(QasmIrError::Parse)?;
    QuantumIr::from_circuit(&circuit, parser.qubit_count, parser.cbit_count)
        .map_err(QasmIrError::Validation)
}

/// Failure while parsing QASM directly into the typed quantum IR.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum QasmIrError {
    /// The source text is not supported or is syntactically invalid QASM.
    Parse(QasmError),
    /// Parsed operations do not satisfy the quantum IR's validation rules.
    Validation(IrValidationError),
}

impl fmt::Display for QasmIrError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parse(error) => error.fmt(f),
            Self::Validation(error) => write!(f, "invalid QASM circuit: {error}"),
        }
    }
}

impl Error for QasmIrError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Parse(error) => Some(error),
            Self::Validation(error) => Some(error),
        }
    }
}

struct QasmParser<'a> {
    lines: Vec<&'a str>,
    /// Statements split off a shared physical line, processed before the rest.
    pending: std::collections::VecDeque<String>,
    position: usize,
    circuit: Circuit,
    /// Maps qubit register name -> (start_index, size)
    qregs: HashMap<String, (usize, usize)>,
    /// Maps classical register name -> (start_index, size)
    cregs: HashMap<String, (usize, usize)>,
    /// Total qubits allocated so far
    qubit_count: usize,
    /// Total classical bits allocated so far
    cbit_count: usize,
    /// User-defined gates: name -> (params, body)
    gate_defs: HashMap<String, GateDef>,
}

/// Returns true if `c` character can delimit a gate name from its arguments.
fn is_gate_delimiter(c: char) -> bool {
    c == '(' || c == ' ' || c == '['
}

/// A QuantumForge field-gate extension accepted by the QASM frontend.
///
/// Spellings are matched after removing underscores and folding ASCII case,
/// so `bogoliubov`, `Bogoliubov`, and `BOGOLIUBOV` reach the same gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FieldGateFamily {
    Bogoliubov,
    Hopping,
    Pairing,
}

impl FieldGateFamily {
    fn from_name(name: &str) -> Option<Self> {
        let normalized: String = name
            .chars()
            .filter(|character| *character != '_')
            .map(|character| character.to_ascii_lowercase())
            .collect();
        match normalized.as_str() {
            "bogoliubov" => Some(Self::Bogoliubov),
            "hopping" => Some(Self::Hopping),
            "pairing" => Some(Self::Pairing),
            _ => None,
        }
    }
}

/// Parameter and qubit contract for a parameterized gate name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ParameterizedGateSpec {
    params: usize,
    qubits: usize,
    distinct: bool,
    family: Option<FieldGateFamily>,
}

/// Resolve every parameterized gate family, built-in or field-gate extension,
/// in one place so parameter count, qubit arity, and distinctness checks cannot
/// drift apart between parsing and dispatch.
fn parameterized_gate_spec(name: &str) -> Option<ParameterizedGateSpec> {
    if let Some(family) = FieldGateFamily::from_name(name) {
        return Some(ParameterizedGateSpec {
            params: 1,
            qubits: 2,
            distinct: true,
            family: Some(family),
        });
    }
    let (params, qubits, distinct) = match name {
        "rx" | "Rx" | "ry" | "Ry" | "rz" | "Rz" | "u1" | "U1" => (1, 1, false),
        "u2" | "U2" => (2, 1, false),
        "u3" | "U3" => (3, 1, false),
        "rzz" | "RZZ" => (1, 2, true),
        _ => return None,
    };
    Some(ParameterizedGateSpec {
        params,
        qubits,
        distinct,
        family: None,
    })
}

/// Returns true if `name` is a parameterized gate (takes numeric arguments).
fn is_parameterized_gate(name: &str) -> bool {
    parameterized_gate_spec(name).is_some()
}

#[derive(Clone)]
struct GateDef {
    params: Vec<String>,
    qargs: Vec<String>,
    body: Vec<(String, Vec<String>, Vec<String>)>, // (gate_name, param_names, qarg_names)
}

impl<'a> QasmParser<'a> {
    fn new(source: &'a str) -> Self {
        Self {
            lines: source.lines().collect(),
            pending: std::collections::VecDeque::new(),
            position: 0,
            circuit: Circuit::new(),
            qregs: HashMap::new(),
            cregs: HashMap::new(),
            qubit_count: 0,
            cbit_count: 0,
            gate_defs: HashMap::new(),
        }
    }

    fn parse(&mut self) -> Result<Circuit, QasmError> {
        let mut header_seen = false;

        while !self.pending.is_empty() || self.position < self.lines.len() {
            let held;
            let raw: &str = match self.pending.pop_front() {
                Some(next) => {
                    held = next;
                    held.as_str()
                }
                None => {
                    let line = self.lines[self.position].trim();
                    self.position += 1;
                    line
                }
            };

            // Skip empty lines and comments
            if raw.is_empty() || raw.starts_with("//") {
                continue;
            }

            // Skip block comments (single-line)
            if raw.starts_with("/*") && raw.ends_with("*/") {
                continue;
            }

            if raw.starts_with("OPENQASM") {
                let header = raw
                    .split("//")
                    .next()
                    .unwrap_or(raw)
                    .split("/*")
                    .next()
                    .unwrap_or(raw)
                    .trim();
                let version_tokens = header
                    .strip_suffix(';')
                    .map(|body| body.split_whitespace().collect::<Vec<_>>());
                if version_tokens.as_deref() != Some(&["OPENQASM", "2.0"]) {
                    let message = if header.starts_with("OPENQASM 3") {
                        "QASM 3.0 is not supported; use QASM 2.0"
                    } else {
                        "unsupported or malformed OpenQASM header; expected OPENQASM 2.0;"
                    };
                    return Err(QasmError::new(self.position, message));
                }
                if header_seen {
                    return Err(QasmError::new(
                        self.position,
                        "duplicate OPENQASM version header",
                    ));
                }
                header_seen = true;
                continue;
            }

            // Include statement (skip standard library)
            if raw.starts_with("include") {
                continue;
            }

            if !header_seen {
                return Err(QasmError::new(self.position, "missing OPENQASM 2.0 header"));
            }

            // The OpenQASM grammar makes `;` a statement terminator, not a line
            // terminator, so several statements may share a physical line. Only
            // the first used to be parsed and the rest were silently discarded —
            // `h q[0]; cx q[0],q[1]; x q[1];` optimized as a single H gate and
            // still reported success. Lines containing braces belong to a `gate`
            // definition, which consumes the following lines itself and must be
            // left intact.
            let line: &str = if raw.contains('{') || raw.contains('}') {
                raw
            } else {
                let segments: Vec<&str> = raw
                    .split(';')
                    .map(str::trim)
                    .filter(|segment| !segment.is_empty())
                    .collect();
                if segments.len() > 1 {
                    for segment in &segments[1..] {
                        self.pending.push_back((*segment).to_string());
                    }
                }
                segments.first().copied().unwrap_or("")
            };
            if line.is_empty() || line.starts_with("//") {
                continue;
            }

            // Qubit register declaration
            if line.starts_with("qreg") {
                self.parse_qreg(line)?;
                continue;
            }

            // Classical register declaration
            if line.starts_with("creg") {
                self.parse_creg(line)?;
                continue;
            }

            // Gate definition
            if line.starts_with("gate") {
                self.parse_gate_def(line)?;
                continue;
            }

            // Barrier
            if line.starts_with("barrier") {
                self.parse_barrier(line)?;
                continue;
            }

            // Reset
            if line.starts_with("reset") {
                self.parse_reset(line)?;
                continue;
            }

            // Measure
            if line.starts_with("measure") {
                self.parse_measure(line)?;
                continue;
            }

            // Gate application (possibly with parameters)
            self.parse_gate_application(line)?;
        }

        Ok(std::mem::take(&mut self.circuit))
    }

    fn parse_qreg(&mut self, line: &str) -> Result<(), QasmError> {
        // qreg name[size];
        let line = line.trim_end_matches(';').trim();
        let rest = line
            .strip_prefix("qreg")
            .ok_or_else(|| QasmError::new(self.position, "invalid qreg declaration"))?;

        let (name, size) = parse_reg_decl(rest)
            .ok_or_else(|| QasmError::new(self.position, "invalid qreg declaration"))?;

        let start = self.qubit_count;
        self.qregs.insert(name, (start, size));
        self.qubit_count += size;
        Ok(())
    }

    fn parse_creg(&mut self, line: &str) -> Result<(), QasmError> {
        // creg name[size];
        let line = line.trim_end_matches(';').trim();
        let rest = line
            .strip_prefix("creg")
            .ok_or_else(|| QasmError::new(self.position, "invalid creg declaration"))?;

        let (name, size) = parse_reg_decl(rest)
            .ok_or_else(|| QasmError::new(self.position, "invalid creg declaration"))?;

        self.cregs.insert(name, (self.cbit_count, size));
        self.cbit_count += size;
        Ok(())
    }

    fn parse_gate_def(&mut self, first_line: &str) -> Result<(), QasmError> {
        // Gate definitions can span multiple lines:
        // gate name(params) qargs {
        //     stmt1;
        //     stmt2;
        // }
        // We need to collect lines until we find the closing '}'

        // Use owned String for header since we may need to concatenate
        let mut header = first_line.trim().to_string();
        let mut body_lines = Vec::new();

        // Check if opening brace is on first line
        if let Some(brace_start) = header.find('{') {
            // Header and possibly some body on first line
            let header_part = header[..brace_start].to_string();
            let body_part = header[brace_start + 1..].to_string();
            header = header_part;
            if !body_part.trim().is_empty() {
                body_lines.push(body_part);
            }
        } else {
            // Opening brace is on a subsequent line - consume lines until we find '{'
            while self.position < self.lines.len() {
                let next_line = self.lines[self.position].trim();
                self.position += 1;
                if next_line.is_empty() || next_line.starts_with("//") {
                    continue;
                }
                if let Some(brace_start) = next_line.find('{') {
                    // Found opening brace
                    let header_part = &next_line[..brace_start];
                    header = format!("{header} {header_part}");
                    let body_part = &next_line[brace_start + 1..];
                    if !body_part.trim().is_empty() {
                        body_lines.push(body_part.to_string());
                    }
                    break;
                } else {
                    // Continuation of header
                    header = format!("{header} {next_line}");
                }
            }
        }

        // Now consume body lines until closing '}'
        let mut brace_count = 0;
        while self.position < self.lines.len() {
            let next_line = self.lines[self.position];
            self.position += 1;
            let trimmed = next_line.trim();
            if trimmed.is_empty() || trimmed.starts_with("//") {
                continue;
            }
            // Count braces
            for ch in trimmed.chars() {
                if ch == '{' {
                    brace_count += 1;
                } else if ch == '}' {
                    if brace_count == 0 {
                        // Found the closing brace - include everything before it
                        let before_brace = &trimmed[..trimmed.find('}').unwrap()];
                        if !before_brace.trim().is_empty() {
                            body_lines.push(before_brace.to_string());
                        }
                        // Process the body
                        return self.parse_gate_def_body(&header, body_lines);
                    } else {
                        brace_count -= 1;
                    }
                }
            }
            body_lines.push(trimmed.to_string());
        }

        Err(QasmError::new(
            self.position,
            "unclosed gate definition (missing '}')",
        ))
    }

    fn parse_gate_def_body(
        &mut self,
        header: &str,
        body_lines: Vec<String>,
    ) -> Result<(), QasmError> {
        // Parse header: name(params) qargs
        // Header format: "gate name(params) qargs" or "gate name qargs"
        let header = header.trim();
        let header = header.strip_prefix("gate ").unwrap_or(header).trim();
        let name_end = header
            .find('(')
            .unwrap_or(header.find(' ').unwrap_or(header.len()));
        let name = header[..name_end].trim().to_string();

        // Parse params
        let mut params = Vec::new();
        if let Some(paren_start) = header.find('(') {
            let paren_end = header.find(')').ok_or_else(|| {
                QasmError::new(self.position, "unclosed parenthesis in gate definition")
            })?;
            let params_str = &header[paren_start + 1..paren_end];
            for p in params_str.split(',') {
                let p = p.trim();
                if !p.is_empty() {
                    params.push(p.to_string());
                }
            }
        }

        // Parse qargs
        // After params, the rest are qargs (e.g., "a, b" or "a b")
        let qargs_source = if let Some(_paren_start) = header.find('(') {
            let paren_end = header.find(')').ok_or_else(|| {
                QasmError::new(self.position, "unclosed parenthesis in gate definition")
            })?;
            &header[paren_end + 1..]
        } else {
            &header[name_end..]
        };
        let mut qargs = Vec::new();
        for q in qargs_source.replace(',', " ").split_whitespace() {
            if !q.is_empty() {
                qargs.push(q.to_string());
            }
        }

        // Parse body — gate qargs are formal parameters, not real qubit registers.
        let body_str = body_lines.join(" ");
        let mut body = Vec::new();
        for stmt in body_str.split(';') {
            let stmt = stmt.trim();
            if stmt.is_empty() {
                continue;
            }
            let gate_name = stmt
                .split(|c: char| is_gate_delimiter(c))
                .next()
                .unwrap_or("")
                .to_string();
            // Extract params if present
            let mut body_params: Vec<String> = Vec::new();
            let qargs_str = if let Some(paren_start) = stmt.find('(') {
                let paren_end = stmt.find(')').ok_or_else(|| {
                    QasmError::new(self.position, "unclosed parenthesis in gate body")
                })?;
                let params_str = &stmt[paren_start + 1..paren_end];
                for p in params_str.split(',') {
                    let p = p.trim();
                    if !p.is_empty() {
                        body_params.push(p.to_string());
                    }
                }
                &stmt[paren_end + 1..]
            } else {
                &stmt[gate_name.len()..]
            };
            let gate_qargs: Vec<String> = qargs_str
                .split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            body.push((gate_name, body_params, gate_qargs));
        }

        self.gate_defs.insert(
            name,
            GateDef {
                params,
                qargs,
                body,
            },
        );
        Ok(())
    }

    fn parse_barrier(&mut self, line: &str) -> Result<(), QasmError> {
        // barrier q;  or  barrier q[0], q[1];
        let line = line.trim_end_matches(';').trim();
        let rest = line
            .strip_prefix("barrier")
            .ok_or_else(|| QasmError::new(self.position, "invalid barrier"))?;
        // Barriers are no-ops in our simulation
        let _ = rest.trim();
        Ok(())
    }

    fn parse_reset(&mut self, _line: &str) -> Result<(), QasmError> {
        // reset has no well-defined semantics in a pure-state simulator:
        // it means "measure qubit in Z, then apply X if result is 1", which
        // collapses the state and requires a classical register + RNG.
        // Map to measure+conditional-X would need shot execution; instead we
        // error explicitly so the caller knows reset is not supported in
        // unitary simulation mode.
        Err(QasmError::new(
            self.position,
            "reset is not supported in pure-state simulation (requires measure+conditional-X; use shot execution mode)",
        ))
    }

    fn parse_measure(&mut self, line: &str) -> Result<(), QasmError> {
        // measure q[i] -> c[j];
        let line = line.trim_end_matches(';').trim();
        let rest = line
            .strip_prefix("measure")
            .ok_or_else(|| QasmError::new(self.position, "invalid measure"))?;

        let parts: Vec<&str> = rest.split("->").collect();
        if parts.len() != 2 {
            return Err(QasmError::new(
                self.position,
                "measure requires 'q[i] -> c[j]'",
            ));
        }

        let qref = parts[0].trim();
        let cref = parts[1].trim();

        let qidx = self.resolve_qubit(qref)?;
        let cidx = self.resolve_cbit(cref)?;

        self.circuit.measure(qidx, cidx);
        Ok(())
    }

    fn parse_gate_application(&mut self, line: &str) -> Result<(), QasmError> {
        let line = line.trim_end_matches(';').trim();

        // Check if it's a user-defined gate
        let gate_name = line
            .split(|c: char| is_gate_delimiter(c))
            .next()
            .unwrap_or("")
            .to_string();

        if self.gate_defs.contains_key(&gate_name) {
            self.apply_user_gate(line, &gate_name)?;
        } else if is_parameterized_gate(&gate_name) {
            self.parse_gate_call_with_params(line)?;
        } else {
            self.apply_builtin_gate(line)?;
        }
        Ok(())
    }

    fn apply_user_gate(&mut self, line: &str, name: &str) -> Result<(), QasmError> {
        let def = self.gate_defs.get(name).unwrap().clone();

        // Parse qargs only (don't apply — user gates are expanded inline)
        let (_gate_name, gate_qargs): (String, Vec<String>) = self.parse_gate_call(line)?;

        if gate_qargs.len() != def.qargs.len() {
            return Err(QasmError::new(
                self.position,
                format!(
                    "gate '{name}' expects {} qargs, got {}",
                    def.qargs.len(),
                    gate_qargs.len()
                ),
            ));
        }

        // Map user gate qargs to actual qubit indices
        let mut arg_map: HashMap<String, usize> = HashMap::new();
        for (i, qarg_name) in def.qargs.iter().enumerate() {
            let qref: &str = match gate_qargs.get(i) {
                Some(s) => s.as_str(),
                None => return Err(QasmError::new(self.position, "missing gate argument")),
            };
            let actual_idx = self.resolve_qubit(qref)?;
            arg_map.insert(qarg_name.clone(), actual_idx);
        }

        // Parse call-site params (if any) for this user gate instance.
        let (_call_name, _call_qargs) = self.parse_gate_call(line)?;
        // Extract numeric params from the call line.
        let mut call_params: Vec<f64> = Vec::new();
        if let Some(paren_start) = line.find('(')
            && let Some(paren_end) = line.find(')')
        {
            let params_str = &line[paren_start + 1..paren_end];
            for p in params_str.split(',') {
                let p = p.trim();
                if !p.is_empty()
                    && let Ok(v) = p.parse::<f64>()
                {
                    call_params.push(v);
                }
            }
        }
        // Map formal param names to values.
        let mut param_map: std::collections::HashMap<String, f64> =
            std::collections::HashMap::new();
        for (i, pname) in def.params.iter().enumerate() {
            if let Some(v) = call_params.get(i) {
                param_map.insert(pname.clone(), *v);
            }
        }

        // Expand body
        for (body_gate, body_params, body_qargs) in &def.body {
            let resolved: Vec<usize> = body_qargs
                .iter()
                .map(|qa| *arg_map.get(qa).unwrap_or(&0))
                .collect();
            // Resolve body params.
            let mut resolved_params: Vec<f64> = Vec::new();
            for bp in body_params {
                if let Some(v) = param_map.get(bp) {
                    resolved_params.push(*v);
                } else if let Ok(v) = bp.parse::<f64>() {
                    resolved_params.push(v);
                } else {
                    resolved_params.push(0.0);
                }
            }
            if is_parameterized_gate(body_gate) {
                self.apply_parameterized_gate(body_gate, &resolved_params, &resolved)?;
            } else {
                self.apply_builtin_gate_on_qubits(body_gate, &resolved)?;
            }
        }

        Ok(())
    }

    fn apply_builtin_gate(&mut self, line: &str) -> Result<(), QasmError> {
        let (gate_name, qargs) = self.parse_gate_call(line)?;
        let indices: Vec<usize> = qargs
            .iter()
            .map(|q| self.resolve_qubit(q))
            .collect::<Result<Vec<_>, _>>()?;
        self.apply_builtin_gate_on_qubits(&gate_name, &indices)
    }

    fn apply_builtin_gate_on_qubits(
        &mut self,
        gate_name: &str,
        indices: &[usize],
    ) -> Result<(), QasmError> {
        let required_qubits = match gate_name {
            "x" | "X" | "y" | "Y" | "z" | "Z" | "h" | "H" | "s" | "S" | "sdg" | "Sdg" | "t"
            | "T" | "tdg" | "Tdg" | "id" | "I" | "Identity" => 1,
            "cx" | "CX" | "cnot" | "CNOT" | "cz" | "CZ" | "swap" | "SWAP" => 2,
            "ccx" | "CCX" | "toffoli" => 3,
            _ => {
                return Err(QasmError::new(
                    self.position,
                    format!("unknown gate '{gate_name}'"),
                ));
            }
        };
        if indices.len() != required_qubits {
            return Err(QasmError::new(
                self.position,
                format!(
                    "gate '{gate_name}' expects {required_qubits} qubit argument(s) but got {}",
                    indices.len()
                ),
            ));
        }
        match gate_name {
            // Single-qubit gates
            "x" | "X" => {
                self.circuit.push(Gate::X, indices[0]);
            }
            "y" | "Y" => {
                self.circuit.push(Gate::Y, indices[0]);
            }
            "z" | "Z" => {
                self.circuit.push(Gate::Z, indices[0]);
            }
            "h" | "H" => {
                self.circuit.push(Gate::H, indices[0]);
            }
            "s" | "S" => {
                self.circuit.push(Gate::S, indices[0]);
            }
            "sdg" | "Sdg" => {
                self.circuit.push(Gate::Sdg, indices[0]);
            }
            "t" | "T" => {
                self.circuit.push(Gate::T, indices[0]);
            }
            "tdg" | "Tdg" => {
                self.circuit.push(Gate::Tdg, indices[0]);
            }
            "id" | "I" | "Identity" => {
                self.circuit.push(Gate::I, indices[0]);
            }
            // Two-qubit gates
            "cx" | "CX" | "cnot" | "CNOT" => {
                self.circuit.cnot(indices[0], indices[1]);
            }
            "cz" | "CZ" => {
                self.circuit.cz(indices[0], indices[1]);
            }
            "swap" | "SWAP" => {
                self.circuit.swap(indices[0], indices[1]);
            }
            // Three-qubit gates
            "ccx" | "CCX" | "toffoli" => {
                // Decompose Toffoli (CCNOT) into CNOTs + T/Tdg + H gates.
                // Standard decomposition: 6 CNOTs + 8 T/Tdg + 2 H.
                let (a, b, c) = (indices[0], indices[1], indices[2]);
                self.circuit.push(Gate::H, c);
                self.circuit.cnot(b, c);
                self.circuit.push(Gate::Tdg, c);
                self.circuit.cnot(a, c);
                self.circuit.push(Gate::T, c);
                self.circuit.cnot(b, c);
                self.circuit.push(Gate::Tdg, c);
                self.circuit.cnot(a, c);
                self.circuit.push(Gate::T, b);
                self.circuit.push(Gate::T, c);
                self.circuit.cnot(a, b);
                self.circuit.push(Gate::H, c);
                self.circuit.push(Gate::T, a);
                self.circuit.push(Gate::Tdg, b);
                self.circuit.cnot(a, b);
            }
            _ => unreachable!("builtin gate names are validated before dispatch"),
        }
        Ok(())
    }

    fn parse_gate_call(&mut self, line: &str) -> Result<(String, Vec<String>), QasmError> {
        // Parse: gate_name qarg1, qarg2, ...
        // or:    gate_name(param) qarg1, qarg2, ...
        let line = line.trim();

        // Extract gate name
        let name_end = line
            .find(|c: char| is_gate_delimiter(c))
            .unwrap_or(line.len());
        let name = line[..name_end].to_string();

        // Extract qargs (after the closing paren if params exist)
        let qargs_str = if let Some(_paren_start) = line.find('(') {
            let paren_end = line.find(')').ok_or_else(|| {
                QasmError::new(self.position, "unclosed parenthesis in gate call")
            })?;
            &line[paren_end + 1..]
        } else {
            &line[name_end..]
        };

        let qargs: Vec<String> = qargs_str
            .split(',')
            .map(|s| s.trim().trim_end_matches(';').trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        Ok((name, qargs))
    }

    fn parse_gate_call_with_params(
        &mut self,
        line: &str,
    ) -> Result<(Vec<String>, Vec<f64>), QasmError> {
        // Parse: gate_name(param1, param2, ...) qarg1, qarg2, ...
        let line = line.trim();

        let name_end = line
            .find(|c: char| is_gate_delimiter(c))
            .unwrap_or(line.len());
        let name = line[..name_end].to_string();

        // Extract params
        let mut params = Vec::new();
        if let Some(paren_start) = line.find('(') {
            let paren_end = line.find(')').ok_or_else(|| {
                QasmError::new(self.position, "unclosed parenthesis in gate call")
            })?;
            let params_str = &line[paren_start + 1..paren_end];
            for p in params_str.split(',') {
                let p = p.trim();
                if !p.is_empty() {
                    // Try to parse as f64, or evaluate simple expressions
                    let val = eval_qasm_expr(p).ok_or_else(|| {
                        QasmError::new(self.position, format!("invalid parameter '{p}'"))
                    })?;
                    params.push(val);
                }
            }
        }

        // Extract qargs
        let qargs_str = if let Some(paren_end) = line.find(')') {
            &line[paren_end + 1..]
        } else {
            &line[name_end..]
        };

        let qargs: Vec<String> = qargs_str
            .split(',')
            .map(|s| s.trim().trim_end_matches(';').trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();

        // Now apply the gate with parameters
        let indices: Vec<usize> = qargs
            .iter()
            .map(|q| self.resolve_qubit(q))
            .collect::<Result<Vec<_>, _>>()?;

        self.apply_parameterized_gate(&name, &params, &indices)?;

        Ok((qargs, params))
    }

    fn apply_parameterized_gate(
        &mut self,
        name: &str,
        params: &[f64],
        indices: &[usize],
    ) -> Result<(), QasmError> {
        let Some(spec) = parameterized_gate_spec(name) else {
            // Non-parameterized gate — just apply it.
            return self.apply_builtin_gate_on_qubits(name, indices);
        };
        if params.len() != spec.params {
            return Err(QasmError::new(
                self.position,
                format!(
                    "gate '{name}' expects {} parameter(s) but got {}",
                    spec.params,
                    params.len()
                ),
            ));
        }
        if indices.len() != spec.qubits {
            return Err(QasmError::new(
                self.position,
                format!(
                    "gate '{name}' expects {} qubit argument(s) but got {}",
                    spec.qubits,
                    indices.len()
                ),
            ));
        }
        if spec.distinct {
            let mut seen = std::collections::HashSet::with_capacity(indices.len());
            if let Some(repeated) = indices.iter().copied().find(|qubit| !seen.insert(*qubit)) {
                return Err(QasmError::new(
                    self.position,
                    format!(
                        "gate '{name}' requires distinct qubit arguments; qubit {repeated} is repeated"
                    ),
                ));
            }
        }
        if let Some(family) = spec.family {
            let operations = match family {
                FieldGateFamily::Bogoliubov => {
                    crate::field_gates::bogoliubov_decomposition(params[0], indices[0], indices[1])
                }
                FieldGateFamily::Hopping => {
                    crate::field_gates::hopping_decomposition(params[0], indices[0], indices[1])
                }
                FieldGateFamily::Pairing => {
                    crate::field_gates::pairing_decomposition(params[0], indices[0], indices[1])
                }
            }
            .map_err(|error| QasmError::new(self.position, error.to_string()))?;
            self.circuit.operations.extend(operations);
            return Ok(());
        }
        match name {
            "rx" | "Rx" => {
                self.circuit.push(Gate::Rx(params[0]), indices[0]);
            }
            "ry" | "Ry" => {
                self.circuit.push(Gate::Ry(params[0]), indices[0]);
            }
            "rz" | "Rz" => {
                self.circuit.push(Gate::Rz(params[0]), indices[0]);
            }
            "rzz" | "RZZ" => {
                // RZZ(theta) = exp(-i theta Z⊗Z/2) = CX · RZ(theta) · CX.
                // Circuit operations are applied in source order, so the
                // rightmost CX is emitted first. Canonicalizing the symmetric
                // operands gives the optimizer a stable orientation when
                // neighboring RZZ terms use opposite source order.
                let (control, target) = if indices[0] < indices[1] {
                    (indices[0], indices[1])
                } else {
                    (indices[1], indices[0])
                };
                self.circuit.cnot(control, target);
                self.circuit.push(Gate::Rz(params[0]), target);
                self.circuit.cnot(control, target);
            }
            "u1" | "U1" => {
                // u1(lambda) = Rz(lambda) up to global phase
                self.circuit.push(Gate::Rz(params[0]), indices[0]);
            }
            "u2" | "U2" => {
                // Qiskit U2(phi, lambda) = Rz(phi) Ry(pi/2) Rz(lambda) as a
                // matrix, so apply Rz(lambda) first.
                self.circuit.push(Gate::Rz(params[1]), indices[0]);
                self.circuit
                    .push(Gate::Ry(std::f64::consts::FRAC_PI_2), indices[0]);
                self.circuit.push(Gate::Rz(params[0]), indices[0]);
            }
            "u3" | "U3" => {
                // Qiskit U3(theta, phi, lambda) = Rz(phi) Ry(theta) Rz(lambda)
                // as a matrix, so apply Rz(lambda) first.
                self.circuit.push(Gate::Rz(params[2]), indices[0]);
                self.circuit.push(Gate::Ry(params[0]), indices[0]);
                self.circuit.push(Gate::Rz(params[1]), indices[0]);
            }
            _ => unreachable!("parameterised gate names are matched above"),
        }
        Ok(())
    }

    fn resolve_qubit(&self, qref: &str) -> Result<usize, QasmError> {
        // qref can be: q, q[0], q[1], etc.
        if let Some(bracket_start) = qref.find('[') {
            let reg_name = qref[..bracket_start].trim();
            let bracket_end = qref.find(']').ok_or_else(|| {
                QasmError::new(self.position, format!("invalid qubit reference '{qref}'"))
            })?;
            let idx_str = &qref[bracket_start + 1..bracket_end];
            let idx: usize = idx_str.trim().parse().map_err(|_| {
                QasmError::new(self.position, format!("invalid qubit index '{idx_str}'"))
            })?;

            let (start, size) = self.qregs.get(reg_name).ok_or_else(|| {
                QasmError::new(
                    self.position,
                    format!("unknown qubit register '{reg_name}'"),
                )
            })?;

            if idx >= *size {
                return Err(QasmError::new(
                    self.position,
                    format!(
                        "qubit index {idx} out of range for register '{reg_name}' (size {size})"
                    ),
                ));
            }

            Ok(start + idx)
        } else {
            // Whole register reference — return first qubit
            let (start, _size) = self.qregs.get(qref).ok_or_else(|| {
                QasmError::new(self.position, format!("unknown qubit register '{qref}'"))
            })?;
            Ok(*start)
        }
    }

    fn resolve_cbit(&self, cref: &str) -> Result<usize, QasmError> {
        if let Some(bracket_start) = cref.find('[') {
            let reg_name = cref[..bracket_start].trim();
            let bracket_end = cref.find(']').ok_or_else(|| {
                QasmError::new(
                    self.position,
                    format!("invalid classical bit reference '{cref}'"),
                )
            })?;
            let idx_str = &cref[bracket_start + 1..bracket_end];
            let idx: usize = idx_str.trim().parse().map_err(|_| {
                QasmError::new(
                    self.position,
                    format!("invalid classical bit index '{idx_str}'"),
                )
            })?;

            let (start, size) = self.cregs.get(reg_name).ok_or_else(|| {
                QasmError::new(
                    self.position,
                    format!("unknown classical register '{reg_name}'"),
                )
            })?;

            if idx >= *size {
                return Err(QasmError::new(
                    self.position,
                    format!(
                        "classical bit index {idx} out of range for register '{reg_name}' (size {size})"
                    ),
                ));
            }

            Ok(start + idx)
        } else {
            let (start, _size) = self.cregs.get(cref).ok_or_else(|| {
                QasmError::new(
                    self.position,
                    format!("unknown classical register '{cref}'"),
                )
            })?;
            Ok(*start)
        }
    }
}

/// Parse a register declaration like `q[2]` or `q[10]`.
fn parse_reg_decl(s: &str) -> Option<(String, usize)> {
    let s = s.trim();
    let bracket_start = s.find('[')?;
    let bracket_end = s.find(']')?;
    let name = s[..bracket_start].trim().to_string();
    let size_str = s[bracket_start + 1..bracket_end].trim();
    let size: usize = size_str.parse().ok()?;
    Some((name, size))
}

/// Evaluate a simple QASM numeric expression (supports +, -, *, /, pi, e, numbers).
fn eval_qasm_expr(s: &str) -> Option<f64> {
    let s = s.trim();
    if s.is_empty() {
        return None;
    }

    // Handle pi and e
    let s = s.replace("pi", &std::f64::consts::PI.to_string());
    let s = s.replace("e", &std::f64::consts::E.to_string());

    // Simple expression evaluator
    eval_simple(&s)
}

/// Very simple expression evaluator for QASM parameters.
/// Supports: numbers, +, -, *, /, parentheses, unary minus.
fn eval_simple(s: &str) -> Option<f64> {
    let tokens = tokenize_expr(s)?;
    let mut pos = 0;
    let result = parse_expr(&tokens, &mut pos)?;
    if pos != tokens.len() {
        return None;
    }
    Some(result)
}

#[derive(Debug, Clone, PartialEq)]
enum ExprToken {
    Number(f64),
    Plus,
    Minus,
    Star,
    Slash,
    LParen,
    RParen,
}

fn tokenize_expr(s: &str) -> Option<Vec<ExprToken>> {
    let mut tokens = Vec::new();
    let mut chars = s.chars().peekable();

    while let Some(&c) = chars.peek() {
        match c {
            ' ' | '\t' => {
                chars.next();
            }
            '+' => {
                tokens.push(ExprToken::Plus);
                chars.next();
            }
            '-' => {
                tokens.push(ExprToken::Minus);
                chars.next();
            }
            '*' => {
                tokens.push(ExprToken::Star);
                chars.next();
            }
            '/' => {
                tokens.push(ExprToken::Slash);
                chars.next();
            }
            '(' => {
                tokens.push(ExprToken::LParen);
                chars.next();
            }
            ')' => {
                tokens.push(ExprToken::RParen);
                chars.next();
            }
            c if c.is_ascii_digit() || c == '.' => {
                let mut num_str = String::new();
                while let Some(&c) = chars.peek() {
                    if c.is_ascii_digit() || c == '.' {
                        num_str.push(c);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let num: f64 = num_str.parse().ok()?;
                tokens.push(ExprToken::Number(num));
            }
            _ => return None,
        }
    }

    Some(tokens)
}

fn parse_expr(tokens: &[ExprToken], pos: &mut usize) -> Option<f64> {
    let mut left = parse_term(tokens, pos)?;
    while *pos < tokens.len() {
        match &tokens[*pos] {
            ExprToken::Plus => {
                *pos += 1;
                let right = parse_term(tokens, pos)?;
                left += right;
            }
            ExprToken::Minus => {
                *pos += 1;
                let right = parse_term(tokens, pos)?;
                left -= right;
            }
            _ => break,
        }
    }
    Some(left)
}

fn parse_term(tokens: &[ExprToken], pos: &mut usize) -> Option<f64> {
    let mut left = parse_factor(tokens, pos)?;
    while *pos < tokens.len() {
        match &tokens[*pos] {
            ExprToken::Star => {
                *pos += 1;
                let right = parse_factor(tokens, pos)?;
                left *= right;
            }
            ExprToken::Slash => {
                *pos += 1;
                let right = parse_factor(tokens, pos)?;
                if right == 0.0 {
                    return None;
                }
                left /= right;
            }
            _ => break,
        }
    }
    Some(left)
}

fn parse_factor(tokens: &[ExprToken], pos: &mut usize) -> Option<f64> {
    if *pos >= tokens.len() {
        return None;
    }
    match &tokens[*pos] {
        ExprToken::Number(n) => {
            *pos += 1;
            Some(*n)
        }
        ExprToken::Minus => {
            *pos += 1;
            let val = parse_factor(tokens, pos)?;
            Some(-val)
        }
        ExprToken::Plus => {
            *pos += 1;
            parse_factor(tokens, pos)
        }
        ExprToken::LParen => {
            *pos += 1;
            let val = parse_expr(tokens, pos)?;
            if *pos >= tokens.len() || tokens[*pos] != ExprToken::RParen {
                return None;
            }
            *pos += 1;
            Some(val)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_simple_bell() {
        let qasm = r#"
OPENQASM 2.0;
include "qelib1.inc";
qreg q[2];
creg c[2];
h q[0];
cx q[0], q[1];
measure q[0] -> c[0];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        assert_eq!(circuit.operations().len(), 3);
    }

    #[test]
    fn parse_single_qubit_gates() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[1];
x q[0];
y q[0];
z q[0];
h q[0];
s q[0];
sdg q[0];
t q[0];
tdg q[0];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        assert_eq!(circuit.operations().len(), 8);
    }

    #[test]
    fn parse_parameterized_gates() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[1];
rx(3.14159) q[0];
ry(1.5708) q[0];
rz(0.7854) q[0];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        assert_eq!(circuit.operations().len(), 3);
    }

    #[test]
    fn parse_u_gates() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[1];
u1(0.5) q[0];
u2(0.3, 0.7) q[0];
u3(0.1, 0.2, 0.3) q[0];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        // u1 -> 1 op, u2 -> 3 ops, u3 -> 3 ops
        assert_eq!(circuit.operations().len(), 7);
    }

    #[test]
    fn parse_toffoli() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[3];
ccx q[0], q[1], q[2];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        // Toffoli decomposes to 6 CNOTs + 7 T/Tdg + 2 H = 15 ops
        assert_eq!(circuit.operations().len(), 15);
    }

    #[test]
    fn parse_multiple_registers() {
        let qasm = r#"
OPENQASM 2.0;
qreg a[2];
qreg b[2];
cx a[0], b[1];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        assert_eq!(circuit.operations().len(), 1);
    }

    #[test]
    fn parse_gate_definition() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[2];
gate mygate a, b {
    h a;
    cx a, b;
}
mygate q[0], q[1];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        assert_eq!(circuit.operations().len(), 2);
    }

    #[test]
    fn parse_barrier_and_reset() {
        // reset is not supported in pure-state simulation
        let qasm = r#"
OPENQASM 2.0;
qreg q[2];
h q[0];
barrier q;
reset q[0];
cx q[0], q[1];
"#;
        assert!(parse_qasm(qasm).is_err());
    }

    #[test]
    fn reject_qasm3() {
        let qasm = "OPENQASM 3.0;\nqreg q[1];\nh q[0];";
        let error = parse_qasm(qasm).unwrap_err();
        assert_eq!(error.line, 1);
        assert_eq!(error.message, "QASM 3.0 is not supported; use QASM 2.0");
    }

    #[test]
    fn reject_unsupported_or_malformed_qasm_headers() {
        for header in ["OPENQASM 2.1;", "OPENQASM 4.0;", "OPENQASM 2.0"] {
            let error = parse_qasm(&format!("{header}\nqreg q[1];"))
                .expect_err("only a terminated QASM 2.0 header is supported");
            assert_eq!(error.line, 1, "{header}");
            assert_eq!(
                error.message, "unsupported or malformed OpenQASM header; expected OPENQASM 2.0;",
                "{header}"
            );
        }
    }

    #[test]
    fn accept_qasm2_header_with_whitespace_and_trailing_comment() {
        let qasm = "OPENQASM   2.0 ; // QASM 2.0\nqreg q[1];\nh q[0];";
        assert_eq!(parse_qasm(qasm).unwrap().operations().len(), 1);
    }

    #[test]
    fn reject_duplicate_qasm_headers() {
        let qasm = "OPENQASM 2.0;\nOPENQASM 2.0;\nqreg q[1];";
        let error = parse_qasm(qasm).unwrap_err();
        assert_eq!(error.line, 2);
        assert_eq!(error.message, "duplicate OPENQASM version header");
    }

    #[test]
    fn parse_qasm_ir_preserves_declared_idle_register_bits() {
        let qasm = "OPENQASM 2.0;\nqreg q[4];\ncreg c[3];\nh q[0];\nmeasure q[0] -> c[0];";
        let ir = parse_qasm_ir(qasm).expect("valid QASM IR");
        assert_eq!(ir.num_qubits(), 4);
        assert_eq!(ir.num_classical_bits(), 3);
        assert_eq!(ir.operations().len(), 2);
    }

    #[test]
    fn parse_qasm_ir_rejects_widths_beyond_ir_limits() {
        let qasm = format!(
            "OPENQASM 2.0;\nqreg q[1];\ncreg c[{}];",
            crate::quantum_ir::MAX_CLASSICAL_BITS + 1
        );
        assert!(matches!(
            parse_qasm_ir(&qasm),
            Err(QasmIrError::Validation(
                IrValidationError::ClassicalWidthOutOfRange { .. }
            ))
        ));
    }

    #[test]
    fn reject_missing_header() {
        let qasm = r#"
qreg q[1];
h q[0];
"#;
        assert!(parse_qasm(qasm).is_err());
    }

    #[test]
    fn reject_unknown_gate() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[1];
foo q[0];
"#;
        assert!(parse_qasm(qasm).is_err());
    }

    #[test]
    fn reject_out_of_range() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[1];
h q[5];
"#;
        assert!(parse_qasm(qasm).is_err());
    }

    #[test]
    fn eval_pi_expression() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[1];
rx(pi/2) q[0];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        assert_eq!(circuit.operations().len(), 1);
    }

    #[test]
    fn eval_complex_expression() {
        let qasm = r#"
OPENQASM 2.0;
qreg q[1];
ry(2*pi/3) q[0];
"#;
        let circuit = parse_qasm(qasm).unwrap();
        assert_eq!(circuit.operations().len(), 1);
    }

    #[test]
    fn rzz_lowers_to_exact_cnot_rz_cnot_evolution() {
        use crate::{Complex64, StateVector};

        let theta = std::f64::consts::PI / 3.0;
        let qasm = format!("OPENQASM 2.0;\nqreg q[2];\nrzz({theta}) q[0], q[1];");
        let circuit = parse_qasm(&qasm).unwrap();
        assert_eq!(circuit.operations().len(), 3);

        // RZZ(theta) = exp(-i theta ZZ/2). Prepare |++> to test both
        // eigenvalue sectors and their relative phase in one assertion.
        let mut input = StateVector::zero(2).unwrap();
        input.apply(Gate::H, 0).unwrap();
        input.apply(Gate::H, 1).unwrap();
        let actual = circuit.run(input).unwrap();
        let positive = Complex64::new(0.5 * (theta / 2.0).cos(), -0.5 * (theta / 2.0).sin());
        let negative = Complex64::new(0.5 * (theta / 2.0).cos(), 0.5 * (theta / 2.0).sin());
        for (index, expected) in [positive, negative, negative, positive].iter().enumerate() {
            let observed = actual.amplitudes()[index];
            assert!((observed.re - expected.re).abs() < 1e-12);
            assert!((observed.im - expected.im).abs() < 1e-12);
        }
    }

    #[test]
    fn rzz_rejects_repeated_or_missing_operands() {
        for qasm in [
            "OPENQASM 2.0;\nqreg q[1];\nrzz(pi/2) q[0];",
            "OPENQASM 2.0;\nqreg q[1];\nrzz(pi/2) q[0], q[0];",
        ] {
            assert!(parse_qasm(qasm).is_err(), "accepted invalid QASM: {qasm}");
        }
    }
}
