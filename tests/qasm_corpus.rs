//! Parse-corpus tests for the `OpenQASM` 3 reader.
//
// the qe-compiler test files (bell-v0, teleport, measure, ...) are not vendored
// here, so the corpus is a set of hand-written snippets that exercise the
// supported grammar directly -- including physical-qubit operands (`$0`),
// scalar `bit` declarations, and the builtin `U(theta,phi,lambda)` gate, the
// three constructs real qe-compiler/Qiskit output uses that a stdgates.inc-only
// reader would previously reject.

use everett::{Circuit, Gate1, StateVectorBackend};

fn parse_ok(src: &str) -> Circuit {
    Circuit::from_qasm(src).unwrap_or_else(|e| panic!("expected parse to succeed: {e}\n{src}"))
}

#[test]
fn bell() {
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit[2] c;

h q[0];
cx q[0], q[1];
c[0] = measure q[0];
c[1] = measure q[1];
"#,
    );
    assert_eq!(c.num_qubits(), 2);
    assert_eq!(c.num_classical(), 2);
    assert_eq!(c.len(), 4);
}

#[test]
fn rotations_with_pi_expressions() {
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
rx(pi/2) q[0];
ry(-pi/4) q[0];
rz(2*pi) q[0];
p(pi) q[0];
"#,
    );
    assert_eq!(c.len(), 4);
}

#[test]
fn arrow_and_assignment_measure_forms() {
    let arrow = parse_ok("OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nmeasure q[0] -> c[0];\n");
    let assign = parse_ok("OPENQASM 3.0;\nqubit[1] q;\nbit[1] c;\nc[0] = measure q[0];\n");
    assert_eq!(arrow.len(), 1);
    assert_eq!(assign.len(), 1);
}

#[test]
fn ctrl_modifier_and_multi_control() {
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[3] q;
ctrl @ x q[0], q[1];
ctrl(2) @ x q[0], q[1], q[2];
"#,
    );
    assert_eq!(c.len(), 2);
}

#[test]
fn gate_definitions_are_skipped() {
    // a circuit that defines a custom gate before using stdgates primitives.
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
gate mygate q { h q; }
qubit[1] q;
h q[0];
"#,
    );
    assert_eq!(c.len(), 1);
}

#[test]
fn classical_control_if() {
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
bit[1] c;
c[0] = measure q[0];
if (c[0] == 1) x q[0];
"#,
    );
    assert_eq!(c.len(), 2);
}

#[test]
fn line_and_block_comments() {
    let c = parse_ok(
        r#"OPENQASM 3.0;
// a line comment
include "stdgates.inc";
qubit[1] q; /* trailing block comment */
/* multi
   line
   comment */
h q[0];
"#,
    );
    assert_eq!(c.len(), 1);
}

#[test]
fn version_line_is_optional() {
    let c = parse_ok("qubit[1] q;\nh q[0];\n");
    assert_eq!(c.len(), 1);
}

#[test]
fn physical_qubits_need_no_declaration() {
    // no `qubit[n] q;` line at all: the register size is inferred from the
    // highest `$n` referenced.
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
bit[2] c;
h $0;
cx $0, $1;
c[0] = measure $0;
c[1] = measure $1;
"#,
    );
    assert_eq!(c.num_qubits(), 2);
    assert_eq!(c.len(), 4);
}

#[test]
fn physical_qubits_mixed_with_declared_register() {
    // a declared register and `$n` operands referring to the same flat index
    // space, as a post-transpilation dump might mix them.
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
h $0;
cx q[0], q[1];
"#,
    );
    assert_eq!(c.num_qubits(), 2);
}

#[test]
fn scalar_bit_declarations() {
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[2] q;
bit c0;
bit c1;
h q[0];
cx q[0], q[1];
c0 = measure q[0];
c1 = measure q[1];
"#,
    );
    assert_eq!(c.num_classical(), 2);
    assert_eq!(c.len(), 4);
}

#[test]
fn scalar_bit_in_arrow_measure_and_if() {
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
bit c0;
measure q[0] -> c0;
if (c0 == 1) x q[0];
"#,
    );
    assert_eq!(c.len(), 2);
}

#[test]
fn builtin_u_gate_parses_and_matches_direct_construction() {
    let src = r#"OPENQASM 3.0;
include "stdgates.inc";
qubit[1] q;
U(1.5707963267948966, 0.0, 3.141592653589793) q[0];
"#;
    let parsed = parse_ok(src);

    let mut direct = Circuit::new(1);
    direct.gate1(
        Gate1::u(std::f64::consts::FRAC_PI_2, 0.0, std::f64::consts::PI),
        0,
    );

    let s1 = StateVectorBackend::run(&parsed).unwrap().state().clone();
    let s2 = StateVectorBackend::run(&direct).unwrap().state().clone();
    assert!(s1.fidelity(&s2) > 1.0 - 1e-10);
}

#[test]
fn lowercase_u_and_u3_aliases_accepted() {
    for name in ["u", "u3"] {
        let src = format!(
            "OPENQASM 3.0;\ninclude \"stdgates.inc\";\nqubit[1] q;\n{name}(0.1, 0.2, 0.3) q[0];\n"
        );
        let c = parse_ok(&src);
        assert_eq!(c.len(), 1);
    }
}

#[test]
fn qe_compiler_style_hardware_circuit() {
    // physical qubits, scalar bits, and the builtin U gate together, matching
    // the shape of real post-transpilation qe-compiler/Qiskit hardware output.
    let c = parse_ok(
        r#"OPENQASM 3.0;
include "stdgates.inc";
bit c0;
bit c1;
U(1.5707963267948966, 0.0, 3.141592653589793) $0;
cx $0, $1;
c0 = measure $0;
c1 = measure $1;
"#,
    );
    assert_eq!(c.num_qubits(), 2);
    assert_eq!(c.num_classical(), 2);
    assert_eq!(c.len(), 4);

    // U(pi/2, 0, pi) q[0] is H up to global phase, so this is a Bell pair:
    // classical bits should always agree.
    for seed in 0..8 {
        let exec = StateVectorBackend::run_seeded(&c, seed).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(exec.classical()[0], exec.classical()[1]);
    }
}

#[test]
fn alternate_register_names_accepted() {
    // the emitter always uses q/c, but the parser must accept any identifier.
    let c = parse_ok(
        r"OPENQASM 3.0;
qubit[2] qreg;
bit[2] creg;
h qreg[0];
cx qreg[0], qreg[1];
creg[0] = measure qreg[0];
",
    );
    assert_eq!(c.num_qubits(), 2);
    assert_eq!(c.len(), 3);
}
