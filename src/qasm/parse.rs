//! Hand-rolled recursive-descent `OpenQASM` 3.0 parser (minimal subset).

use crate::circuit::Circuit;
use crate::op::Op;
use crate::qasm::gates::{lookup_gate_1q, lookup_gate_2q};
use crate::qubit::{ClassicalBit, QubitId};
use crate::{Error, Result};

#[derive(Clone, PartialEq, Debug)]
enum Tok<'s> {
    Ident(&'s str),
    Int(usize),
    Float(f64),
    Str(&'s str),
    // keywords
    KwOpenQasm,
    KwInclude,
    KwQubit,
    KwBit,
    KwMeasure,
    KwIf,
    KwGate,
    KwCtrl,
    KwPi,
    KwTau,
    // symbols
    Semi,
    LParen,
    RParen,
    LBrack,
    RBrack,
    LBrace,
    RBrace,
    Comma,
    Eq,
    EqEq,
    Arrow,
    Slash,
    Star,
    Plus,
    Minus,
    At,
    Dollar,
    Eof,
}

struct Lexer<'s> {
    src: &'s str,
    pos: usize,
    line: usize,
    col: usize,
}

impl<'s> Lexer<'s> {
    fn new(src: &'s str) -> Self {
        Self {
            src,
            pos: 0,
            line: 1,
            col: 1,
        }
    }

    fn remaining(&self) -> &'s str {
        &self.src[self.pos..]
    }

    fn advance(&mut self, n: usize) {
        let chunk = &self.src[self.pos..self.pos + n];
        for ch in chunk.chars() {
            if ch == '\n' {
                self.line += 1;
                self.col = 1;
            } else {
                self.col += 1;
            }
        }
        self.pos += n;
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            let rem = self.remaining();
            // whitespace
            let ws = rem.len() - rem.trim_start().len();
            if ws > 0 {
                self.advance(ws);
                continue;
            }
            let rem = self.remaining();
            // line comment
            if rem.starts_with("//") {
                let end = rem.find('\n').map_or(rem.len(), |i| i + 1);
                self.advance(end);
                continue;
            }
            // block comment
            if rem.starts_with("/*") {
                let end = rem.find("*/").map_or(rem.len(), |i| i + 2);
                self.advance(end);
                continue;
            }
            break;
        }
    }

    fn next_token(&mut self) -> (Tok<'s>, usize, usize) {
        self.skip_ws_and_comments();
        let line = self.line;
        let col = self.col;
        let rem = self.remaining();

        if rem.is_empty() {
            return (Tok::Eof, line, col);
        }

        let ch = rem.chars().next().unwrap();

        // string literal
        if ch == '"' {
            let inner_start = self.pos + 1;
            let inner = &rem[1..];
            let end = inner.find('"').unwrap_or(inner.len());
            let s = &self.src[inner_start..inner_start + end];
            self.advance(end + 2);
            return (Tok::Str(s), line, col);
        }

        // two-character symbols first
        if rem.starts_with("==") {
            self.advance(2);
            return (Tok::EqEq, line, col);
        }
        if rem.starts_with("->") {
            self.advance(2);
            return (Tok::Arrow, line, col);
        }

        // single-character symbols
        let single = match ch {
            ';' => Some(Tok::Semi),
            '(' => Some(Tok::LParen),
            ')' => Some(Tok::RParen),
            '[' => Some(Tok::LBrack),
            ']' => Some(Tok::RBrack),
            '{' => Some(Tok::LBrace),
            '}' => Some(Tok::RBrace),
            ',' => Some(Tok::Comma),
            '=' => Some(Tok::Eq),
            '/' => Some(Tok::Slash),
            '*' => Some(Tok::Star),
            '+' => Some(Tok::Plus),
            '-' => Some(Tok::Minus),
            '@' => Some(Tok::At),
            '$' => Some(Tok::Dollar),
            _ => None,
        };
        if let Some(tok) = single {
            self.advance(1);
            return (tok, line, col);
        }

        // number (float or int)
        if ch.is_ascii_digit() {
            let s = Self::scan_number(rem);
            let tok = if s.contains('.') || s.contains('e') || s.contains('E') {
                Tok::Float(s.parse().unwrap_or(0.0))
            } else {
                s.parse::<usize>()
                    .map_or(Tok::Float(s.parse().unwrap_or(0.0)), Tok::Int)
            };
            self.advance(s.len());
            return (tok, line, col);
        }

        // identifier or keyword
        if ch.is_ascii_alphabetic() || ch == '_' {
            let end = rem
                .char_indices()
                .find(|(_, c)| !c.is_ascii_alphanumeric() && *c != '_')
                .map_or(rem.len(), |(i, _)| i);
            let word = &rem[..end];
            self.advance(end);
            let tok = match word {
                "OPENQASM" => Tok::KwOpenQasm,
                "include" => Tok::KwInclude,
                "qubit" => Tok::KwQubit,
                "bit" => Tok::KwBit,
                "measure" => Tok::KwMeasure,
                "if" => Tok::KwIf,
                "gate" => Tok::KwGate,
                "ctrl" => Tok::KwCtrl,
                "pi" => Tok::KwPi,
                "tau" => Tok::KwTau,
                _ => Tok::Ident(word),
            };
            return (tok, line, col);
        }

        // unrecognised: skip one byte
        self.advance(1);
        (Tok::Ident("?"), line, col)
    }

    fn scan_number(s: &str) -> &str {
        let bytes = s.as_bytes();
        let mut i = 0;
        while i < bytes.len() && bytes[i].is_ascii_digit() {
            i += 1;
        }
        if i < bytes.len() && bytes[i] == b'.' {
            i += 1;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
            i += 1;
            if i < bytes.len() && (bytes[i] == b'+' || bytes[i] == b'-') {
                i += 1;
            }
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
        }
        &s[..i]
    }
}

// parser over the lexer token stream. array-register operands accept any
// register identifier without tracking its name (all registers share one flat
// index space); scalar `bit` declarations are the exception, since a bare
// reference like `c0` carries no explicit index and so needs a name -> index
// lookup (`scalar_bits`, populated as each scalar declaration is parsed).
struct Parser<'s> {
    lex: Lexer<'s>,
    peek: Option<(Tok<'s>, usize, usize)>,
    scalar_bits: std::collections::HashMap<&'s str, usize>,
    next_classical_bit: usize,
    // highest `$n` physical-qubit index referenced; physical qubits need no
    // declaration, so the qubit count is inferred from usage when present.
    max_physical_qubit: Option<usize>,
}

impl<'s> Parser<'s> {
    fn new(src: &'s str) -> Self {
        Self {
            lex: Lexer::new(src),
            peek: None,
            scalar_bits: std::collections::HashMap::new(),
            next_classical_bit: 0,
            max_physical_qubit: None,
        }
    }

    fn peek_tok(&mut self) -> &Tok<'s> {
        if self.peek.is_none() {
            self.peek = Some(self.lex.next_token());
        }
        &self.peek.as_ref().unwrap().0
    }

    fn peek_line_col(&mut self) -> (usize, usize) {
        if self.peek.is_none() {
            self.peek = Some(self.lex.next_token());
        }
        let (_, l, c) = self.peek.as_ref().unwrap();
        (*l, *c)
    }

    fn consume(&mut self) -> (Tok<'s>, usize, usize) {
        self.peek.take().unwrap_or_else(|| self.lex.next_token())
    }

    fn err(&mut self, msg: &str) -> Error {
        let (line, col) = self.peek_line_col();
        Error::Qasm {
            line,
            col,
            message: msg.to_string(),
        }
    }

    fn expect_semi(&mut self) -> Result<()> {
        if *self.peek_tok() == Tok::Semi {
            self.consume();
            Ok(())
        } else {
            Err(self.err("expected ';'"))
        }
    }

    // skip a gate body { ... } by counting braces.
    fn skip_brace_block(&mut self) -> Result<()> {
        // consume '{'
        match self.consume().0 {
            Tok::LBrace => {}
            _ => return Err(self.err("expected '{' for gate body")),
        }
        let mut depth = 1usize;
        loop {
            match self.consume().0 {
                Tok::LBrace => depth += 1,
                Tok::RBrace => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                }
                Tok::Eof => return Err(self.err("unexpected EOF in gate body")),
                _ => {}
            }
        }
        Ok(())
    }

    pub fn parse_program(&mut self) -> Result<Circuit> {
        let mut num_qubits = 0usize;
        let mut ops: Vec<Op> = Vec::new();

        // optional version line
        if *self.peek_tok() == Tok::KwOpenQasm {
            self.consume();
            // consume version spec (e.g. "3.0" or "3")
            match self.peek_tok() {
                Tok::Int(_) | Tok::Float(_) => {
                    self.consume();
                }
                _ => {}
            }
            self.expect_semi()?;
        }

        // optional include line
        if *self.peek_tok() == Tok::KwInclude {
            self.consume();
            self.consume(); // string
            self.expect_semi()?;
        }

        // declarations, gate definitions, and statements may interleave in any
        // order after the header, so handle them all in one loop.
        loop {
            match self.peek_tok() {
                Tok::Eof => break,
                Tok::KwQubit => num_qubits = self.parse_qubit_decl()?,
                Tok::KwBit => self.parse_bit_decl()?,
                Tok::KwGate => {
                    // skip gate definition: consume up to '{', then the body.
                    self.consume(); // 'gate'
                    while !matches!(self.peek_tok(), Tok::LBrace | Tok::Eof) {
                        self.consume();
                    }
                    self.skip_brace_block()?;
                }
                _ => {
                    if let Some(op) = self.parse_statement()? {
                        ops.push(op);
                    }
                }
            }
        }

        // physical qubits ($n) need no declaration, so fold their usage into
        // the qubit count inferred from any explicit `qubit[n]` declaration.
        let num_qubits = num_qubits.max(self.max_physical_qubit.map_or(0, |m| m + 1));
        let mut c = Circuit::with_classical(num_qubits, self.next_classical_bit);
        for op in ops {
            c.push_op(op);
        }
        Ok(c)
    }

    fn parse_qubit_decl(&mut self) -> Result<usize> {
        self.consume(); // 'qubit'
        self.expect_lbrack()?;
        let n = self.parse_int()?;
        self.expect_rbrack()?;
        // register name, accepted and discarded
        if !matches!(self.consume().0, Tok::Ident(_)) {
            return Err(self.err("expected qubit register name"));
        }
        self.expect_semi()?;
        Ok(n)
    }

    // `bit[n] name;` (array) or `bit name;` (scalar: exactly one classical
    // bit, referenced later by bare name rather than `name[i]`).
    fn parse_bit_decl(&mut self) -> Result<()> {
        self.consume(); // 'bit'
        if *self.peek_tok() == Tok::LBrack {
            self.consume(); // '['
            let n = self.parse_int()?;
            self.expect_rbrack()?;
            if !matches!(self.consume().0, Tok::Ident(_)) {
                return Err(self.err("expected classical register name"));
            }
            self.expect_semi()?;
            self.next_classical_bit += n;
        } else {
            let Tok::Ident(name) = self.consume().0 else {
                return Err(self.err("expected classical bit name"));
            };
            self.expect_semi()?;
            self.scalar_bits.insert(name, self.next_classical_bit);
            self.next_classical_bit += 1;
        }
        Ok(())
    }

    fn expect_lbrack(&mut self) -> Result<()> {
        match self.peek_tok() {
            Tok::LBrack => {
                self.consume();
                Ok(())
            }
            _ => Err(self.err("expected '['")),
        }
    }

    fn expect_rbrack(&mut self) -> Result<()> {
        match self.peek_tok() {
            Tok::RBrack => {
                self.consume();
                Ok(())
            }
            _ => Err(self.err("expected ']'")),
        }
    }

    fn parse_int(&mut self) -> Result<usize> {
        match self.consume().0 {
            Tok::Int(n) => Ok(n),
            _ => Err(self.err("expected integer")),
        }
    }

    /// Parse one statement; returns `None` for skippable constructs (reset,
    /// barrier, empty).
    fn parse_statement(&mut self) -> Result<Option<Op>> {
        match self.peek_tok() {
            Tok::Semi => {
                self.consume();
                Ok(None)
            }
            Tok::KwMeasure => {
                let op = self.parse_measure_stmt()?;
                Ok(Some(op))
            }
            Tok::KwIf => {
                let op = self.parse_if()?;
                Ok(Some(op))
            }
            Tok::KwCtrl => {
                let op = self.parse_gate_call()?;
                Ok(Some(op))
            }
            Tok::Ident(name) => {
                // check for: classical_bit[i] = measure q[j];
                // or gate call
                // or known-skippable gates like 'reset', 'barrier'
                let name = *name;
                if name == "reset" || name == "barrier" {
                    // skip until ';'
                    loop {
                        match self.consume().0 {
                            Tok::Semi | Tok::Eof => break,
                            _ => {}
                        }
                    }
                    return Ok(None);
                }
                // is this a classical assignment: <reg>[i] = measure ...
                // we peek to see if it's <ident>[...] =
                // we handle this by trying to detect the pattern
                // look ahead: consume ident, then peek
                self.consume(); // consume the ident
                // clone the peeked token so this arm can freely borrow `self`
                // again below (a guard referencing `self.scalar_bits` can't
                // run while `self.peek_tok()`'s `&mut self` borrow is live).
                let next = self.peek_tok().clone();
                match next {
                    Tok::LBrack => {
                        // could be c[i] = measure q[j];
                        self.consume(); // '['
                        let idx = self.parse_int()?;
                        self.expect_rbrack()?;
                        match self.peek_tok() {
                            Tok::Eq => {
                                self.consume(); // '='
                                match self.peek_tok() {
                                    Tok::KwMeasure => {
                                        let op = self.parse_measure_assign(idx)?;
                                        Ok(Some(op))
                                    }
                                    _ => Err(self.err("expected 'measure' after '='")),
                                }
                            }
                            _ => Err(self.err("unexpected token after register index")),
                        }
                    }
                    Tok::LParen | Tok::Ident(_) | Tok::Dollar | Tok::Semi | Tok::Comma => {
                        // gate call: name already consumed, reconstruct
                        let op = self.parse_gate_call_after_name(name)?;
                        Ok(Some(op))
                    }
                    // scalar_name = measure ...  (no brackets: a declared scalar bit)
                    Tok::Eq if self.scalar_bits.contains_key(name) => {
                        let idx = self.scalar_bits[name];
                        self.consume(); // '='
                        match self.peek_tok() {
                            Tok::KwMeasure => {
                                let op = self.parse_measure_assign(idx)?;
                                Ok(Some(op))
                            }
                            _ => Err(self.err("expected 'measure' after '='")),
                        }
                    }
                    _ => Err(self.err("unexpected token in statement")),
                }
            }
            _ => {
                // skip unknown token
                self.consume();
                Ok(None)
            }
        }
    }

    // parse: measure q[j]; (standalone measure, arrow form)
    fn parse_measure_stmt(&mut self) -> Result<Op> {
        self.consume(); // 'measure'
        let qubit = self.parse_qubit_index()?;
        // optional -> c[i]
        match self.peek_tok() {
            Tok::Arrow => {
                self.consume();
                let into = self.parse_cbit_index()?;
                self.expect_semi()?;
                Ok(Op::Measure {
                    qubit: QubitId(qubit),
                    into: ClassicalBit(into),
                })
            }
            Tok::Semi => {
                self.consume();
                // measure without storing: not representable, skip
                Err(Error::Qasm {
                    line: 0,
                    col: 0,
                    message: "bare 'measure' without destination is not supported".into(),
                })
            }
            _ => Err(self.err("expected '->' or ';' after measure operand")),
        }
    }

    // parse the RHS of c[i] = measure q[j];  (ident and '[i]' already consumed)
    fn parse_measure_assign(&mut self, into: usize) -> Result<Op> {
        self.consume(); // 'measure'
        let qubit = self.parse_qubit_index()?;
        self.expect_semi()?;
        Ok(Op::Measure {
            qubit: QubitId(qubit),
            into: ClassicalBit(into),
        })
    }

    fn parse_if(&mut self) -> Result<Op> {
        self.consume(); // 'if'
        match self.consume().0 {
            Tok::LParen => {}
            _ => return Err(self.err("expected '(' after 'if'")),
        }
        let bit = self.parse_cbit_index()?;
        // == 1
        match self.consume().0 {
            Tok::EqEq => {}
            _ => return Err(self.err("expected '==' in if condition")),
        }
        match self.consume().0 {
            Tok::Int(1) => {}
            _ => {
                return Err(Error::Qasm {
                    line: 0,
                    col: 0,
                    message: "only 'if (c[i] == 1)' is supported".into(),
                });
            }
        }
        match self.consume().0 {
            Tok::RParen => {}
            _ => return Err(self.err("expected ')' to close if condition")),
        }
        // inner statement
        let inner = self
            .parse_statement()?
            .ok_or_else(|| self.err("expected statement in if body"))?;
        Ok(Op::IfClassic {
            bit: ClassicalBit(bit),
            then: Box::new(inner),
        })
    }

    fn parse_gate_call(&mut self) -> Result<Op> {
        // caller left 'ctrl' in the stream
        self.consume(); // 'ctrl'
        let n_controls = if *self.peek_tok() == Tok::LParen {
            self.consume(); // '('
            let n = self.parse_int()?;
            match self.consume().0 {
                Tok::RParen => {}
                _ => return Err(self.err("expected ')'")),
            }
            n
        } else {
            1
        };
        match self.consume().0 {
            Tok::At => {}
            _ => return Err(self.err("expected '@' after ctrl")),
        }
        // gate name
        let Tok::Ident(name) = self.consume().0 else {
            return Err(self.err("expected gate name after 'ctrl @'"));
        };
        let args = self.parse_arg_list()?;
        let operands = self.parse_operand_list()?;
        self.expect_semi()?;

        if operands.len() < n_controls + 1 {
            return Err(self.err("not enough operands for ctrl gate"));
        }
        let controls: Vec<QubitId> = operands[..n_controls].iter().map(|&i| QubitId(i)).collect();
        let target = operands[n_controls];
        let gate = lookup_gate_1q(name, &args).map_err(|e| {
            if let Error::Qasm { message, .. } = e {
                let (l, c) = self.peek_line_col();
                Error::Qasm {
                    line: l,
                    col: c,
                    message,
                }
            } else {
                e
            }
        })?;
        Ok(Op::Controlled {
            controls,
            gate,
            target: QubitId(target),
        })
    }

    // gate call when the gate name has already been consumed from the stream.
    fn parse_gate_call_after_name(&mut self, name: &str) -> Result<Op> {
        let args = self.parse_arg_list()?;
        let operands = self.parse_operand_list()?;
        self.expect_semi()?;

        match operands.len() {
            1 => {
                let gate = lookup_gate_1q(name, &args).map_err(|e| {
                    if let Error::Qasm { message, .. } = e {
                        let (l, c) = self.peek_line_col();
                        Error::Qasm {
                            line: l,
                            col: c,
                            message,
                        }
                    } else {
                        e
                    }
                })?;
                Ok(Op::Apply1 {
                    gate,
                    target: QubitId(operands[0]),
                })
            }
            2 if args.is_empty() => {
                let gate = lookup_gate_2q(name).map_err(|e| {
                    if let Error::Qasm { message, .. } = e {
                        let (l, c) = self.peek_line_col();
                        Error::Qasm {
                            line: l,
                            col: c,
                            message,
                        }
                    } else {
                        e
                    }
                })?;
                Ok(Op::Apply2 {
                    gate,
                    a: QubitId(operands[0]),
                    b: QubitId(operands[1]),
                })
            }
            _ => Err(self.err("unexpected gate arity")),
        }
    }

    fn parse_arg_list(&mut self) -> Result<Vec<f64>> {
        if *self.peek_tok() != Tok::LParen {
            return Ok(vec![]);
        }
        self.consume(); // '('
        let mut args = vec![];
        loop {
            match self.peek_tok() {
                Tok::RParen => {
                    self.consume();
                    break;
                }
                Tok::Comma => {
                    self.consume();
                }
                _ => {
                    args.push(self.parse_expr()?);
                }
            }
        }
        Ok(args)
    }

    fn parse_operand_list(&mut self) -> Result<Vec<usize>> {
        let mut out = vec![];
        loop {
            match self.peek_tok() {
                Tok::Ident(_) | Tok::Dollar => {
                    let idx = self.parse_qubit_operand()?;
                    out.push(idx);
                }
                Tok::Comma => {
                    self.consume();
                }
                _ => break,
            }
        }
        Ok(out)
    }

    fn parse_index(&mut self) -> Result<usize> {
        self.expect_lbrack()?;
        let i = self.parse_int()?;
        self.expect_rbrack()?;
        Ok(i)
    }

    // a qubit operand: either `$n` (a physical qubit; needs no declaration,
    // so its use alone establishes the register is at least n+1 qubits wide)
    // or `ident[i]` (an index into a declared register).
    fn parse_qubit_operand(&mut self) -> Result<usize> {
        if *self.peek_tok() == Tok::Dollar {
            self.consume(); // '$'
            let n = self.parse_int()?;
            self.max_physical_qubit = Some(self.max_physical_qubit.map_or(n, |m| m.max(n)));
            Ok(n)
        } else {
            match self.peek_tok() {
                Tok::Ident(_) => {
                    self.consume();
                }
                _ => return Err(self.err("expected a qubit operand ('$n' or a register name)")),
            }
            self.parse_index()
        }
    }

    // kept as a separate name at call sites for readability; measure's qubit
    // operand uses the same grammar as any other qubit operand.
    fn parse_qubit_index(&mut self) -> Result<usize> {
        self.parse_qubit_operand()
    }

    // a classical-bit operand: either a declared scalar bit, referenced by
    // bare name (`c0`), or `ident[i]` (an index into a declared register).
    fn parse_cbit_index(&mut self) -> Result<usize> {
        let Tok::Ident(name) = self.consume().0 else {
            return Err(self.err("expected classical register name"));
        };
        if *self.peek_tok() == Tok::LBrack {
            self.parse_index()
        } else if let Some(&idx) = self.scalar_bits.get(name) {
            Ok(idx)
        } else {
            Err(self.err("expected '[' after classical register name, or a declared scalar bit"))
        }
    }

    /// Minimal expression parser for angle arguments.
    /// Handles: float/int literals, pi, tau, unary -, binary * / + -.
    fn parse_expr(&mut self) -> Result<f64> {
        self.parse_additive()
    }

    fn parse_additive(&mut self) -> Result<f64> {
        let mut lhs = self.parse_multiplicative()?;
        loop {
            match self.peek_tok() {
                Tok::Plus => {
                    self.consume();
                    lhs += self.parse_multiplicative()?;
                }
                Tok::Minus => {
                    self.consume();
                    lhs -= self.parse_multiplicative()?;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self) -> Result<f64> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek_tok() {
                Tok::Star => {
                    self.consume();
                    lhs *= self.parse_unary()?;
                }
                Tok::Slash => {
                    self.consume();
                    let rhs = self.parse_unary()?;
                    if rhs == 0.0 {
                        return Err(self.err("division by zero in angle expression"));
                    }
                    lhs /= rhs;
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<f64> {
        if *self.peek_tok() == Tok::Minus {
            self.consume();
            return Ok(-self.parse_primary()?);
        }
        if *self.peek_tok() == Tok::Plus {
            self.consume();
        }
        self.parse_primary()
    }

    fn parse_primary(&mut self) -> Result<f64> {
        match self.consume().0 {
            Tok::Float(f) => Ok(f),
            Tok::Int(n) => Ok(n as f64),
            Tok::KwPi => Ok(std::f64::consts::PI),
            Tok::KwTau => Ok(std::f64::consts::TAU),
            Tok::LParen => {
                let v = self.parse_expr()?;
                match self.consume().0 {
                    Tok::RParen => Ok(v),
                    _ => Err(self.err("expected ')'")),
                }
            }
            _ => Err(self.err("expected numeric expression")),
        }
    }
}

/// Parses an `OpenQASM` 3.0 source string into a [`Circuit`].
///
/// # Errors
///
/// Returns [`Error::Qasm`] on any parse error.
pub fn parse(src: &str) -> Result<Circuit> {
    let mut p = Parser::new(src);
    p.parse_program()
}
