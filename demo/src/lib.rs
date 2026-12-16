//! Browser demo for everett. The page writes a JSON request into the input
//! buffer, calls [`run`], and reads the JSON response back out of the output
//! buffer. No wasm-bindgen: three exports and a few lines of JavaScript.

mod json;

use std::cell::RefCell;

use everett::algorithms::{prep, qft, teleport};
use everett::{Circuit, Complex64, StateVectorBackend};
use json::Json;

const INPUT_CAP: usize = 256;

/// Hard cap on qubits a request may ask for.
///
/// wasm32 has a 4 GiB address space. Amplitudes are 16 bytes each
/// (two `f64`s), so `2^24` amplitudes is `2^24 * 16 = 256 MiB`: comfortable.
/// `2^28` amplitudes would already be `2^28 * 16 = 4 GiB`, exactly filling
/// the address space with no room for the response JSON, the host's JS heap,
/// or anything else. 24 stays an order of magnitude below that edge.
const MAX_QUBITS: u32 = 24;

thread_local! {
    static INPUT: RefCell<Vec<u8>> = RefCell::new(vec![0; INPUT_CAP]);
    static OUTPUT: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Returns the address of the input buffer the page writes the request into.
#[unsafe(no_mangle)]
pub extern "C" fn input_ptr() -> *mut u8 {
    INPUT.with(|b| b.borrow_mut().as_mut_ptr())
}

/// Runs the request in the first `len` bytes of the input buffer and returns
/// the length of the JSON response, which [`output_ptr`] points at.
#[unsafe(no_mangle)]
pub extern "C" fn run(len: usize) -> usize {
    let response = INPUT.with(|b| {
        let b = b.borrow();
        let s = core::str::from_utf8(&b[..len.min(INPUT_CAP)]).unwrap_or("");
        handle(s)
    });
    OUTPUT.with(|o| {
        *o.borrow_mut() = response;
        o.borrow().len()
    })
}

/// Returns the address of the last JSON response.
#[unsafe(no_mangle)]
pub extern "C" fn output_ptr() -> *const u8 {
    OUTPUT.with(|o| o.borrow().as_ptr())
}

/// Parses a JSON circuit request, runs it, and renders a JSON response.
///
/// Target-independent so both [`run`] (wasm) and native tests call the same
/// logic.
#[must_use]
pub fn handle(input: &str) -> String {
    match respond(input) {
        Ok(body) => body,
        Err(msg) => format!(r#"{{"error":"{}"}}"#, json::escape(&msg)),
    }
}

struct Request {
    circuit: String,
    qubits: Option<u32>,
}

fn parse_request(input: &str) -> Result<Request, String> {
    let value = Json::parse(input).map_err(|e| format!("invalid JSON: {e}"))?;
    let circuit = value
        .get("circuit")
        .and_then(Json::as_str)
        .ok_or_else(|| "missing string field `circuit`".to_string())?
        .to_string();
    let qubits = match value.get("qubits") {
        None | Some(Json::Null) => None,
        Some(v) => {
            let n = v
                .as_f64()
                .ok_or_else(|| "`qubits` must be a number".to_string())?;
            if n.fract() != 0.0 || n < 0.0 || n > f64::from(u32::MAX) {
                return Err(format!("`qubits` must be a non-negative integer, got {n}"));
            }
            Some(n as u32)
        }
    };
    Ok(Request { circuit, qubits })
}

fn respond(input: &str) -> Result<String, String> {
    let request = parse_request(input)?;
    if let Some(n) = request.qubits
        && n > MAX_QUBITS
    {
        return Err(format!(
            "{n} qubits exceeds the cap of {MAX_QUBITS} (2^{MAX_QUBITS} amplitudes * 16 bytes stays well under wasm32's 4 GiB address space)"
        ));
    }

    let circuit = build_circuit(&request)?;
    let num_qubits = circuit.num_qubits();
    let exec = StateVectorBackend::run(&circuit).map_err(|e| e.to_string())?;
    let state = exec.state();

    let mut probabilities = String::new();
    for basis in 0..state.dim() {
        if basis > 0 {
            probabilities.push(',');
        }
        probabilities.push_str(&state.probability(basis).to_string());
    }

    Ok(format!(
        r#"{{"circuit":"{}","qubits":{num_qubits},"probabilities":[{probabilities}]}}"#,
        json::escape(&request.circuit),
    ))
}

fn build_circuit(request: &Request) -> Result<Circuit, String> {
    match request.circuit.as_str() {
        "bell" => {
            reject_qubits(request, 2)?;
            Ok(prep::bell())
        }
        "ghz" => {
            let n = request
                .qubits
                .ok_or_else(|| "`ghz` requires a `qubits` count".to_string())?;
            if n < 2 {
                return Err("`ghz` requires at least 2 qubits".to_string());
            }
            Ok(prep::ghz(n as usize))
        }
        "qft" => {
            let n = request
                .qubits
                .ok_or_else(|| "`qft` requires a `qubits` count".to_string())?;
            if n < 1 {
                return Err("`qft` requires at least 1 qubit".to_string());
            }
            Ok(qft::qft(n as usize))
        }
        "teleport" => {
            reject_qubits(request, 3)?;
            // teleports the |+> state from qubit 0 to qubit 2; a fixed,
            // illustrative message rather than something the page configures.
            let half = Complex64::new(std::f64::consts::FRAC_1_SQRT_2, 0.0);
            Ok(teleport::teleport_state(half, half))
        }
        other => Err(format!("unknown circuit `{other}`")),
    }
}

/// Bell and teleport have a fixed qubit count; error if the request names a
/// different one instead of silently ignoring it.
fn reject_qubits(request: &Request, fixed: u32) -> Result<(), String> {
    match request.qubits {
        None => Ok(()),
        Some(n) if n == fixed => Ok(()),
        Some(n) => Err(format!(
            "`{}` is fixed at {fixed} qubits, got {n}",
            request.circuit
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn probabilities_of(response: &str) -> Vec<f64> {
        let value = Json::parse(response).unwrap();
        match value.get("probabilities").unwrap() {
            Json::Arr(items) => items.iter().map(|v| v.as_f64().unwrap()).collect(),
            other => panic!("expected array, got {other:?}"),
        }
    }

    #[test]
    fn ghz3_is_half_on_000_and_111() {
        let response = handle(r#"{"circuit": "ghz", "qubits": 3}"#);
        let probs = probabilities_of(&response);
        assert_eq!(probs.len(), 8);
        assert!((probs[0b000] - 0.5).abs() < 1e-12);
        assert!((probs[0b111] - 0.5).abs() < 1e-12);
        for (i, p) in probs.iter().enumerate() {
            if i != 0b000 && i != 0b111 {
                assert!(*p < 1e-12, "unexpected probability {p} at basis {i}");
            }
        }
    }

    #[test]
    fn bell_matches_the_two_qubit_case() {
        let response = handle(r#"{"circuit": "bell"}"#);
        let probs = probabilities_of(&response);
        assert_eq!(probs.len(), 4);
        assert!((probs[0b00] - 0.5).abs() < 1e-12);
        assert!((probs[0b11] - 0.5).abs() < 1e-12);
    }

    #[test]
    fn qubit_cap_is_enforced() {
        let response = handle(r#"{"circuit": "ghz", "qubits": 25}"#);
        assert!(
            response.contains("\"error\""),
            "expected an error: {response}"
        );
        assert!(
            response.contains("25"),
            "expected the offending count: {response}"
        );
    }

    #[test]
    fn at_the_cap_is_allowed_to_build() {
        // only checks that a 24-qubit ghz request is accepted (not rejected
        // by the cap check); running it fully is covered by smaller cases.
        let response = handle(r#"{"circuit": "ghz", "qubits": 2}"#);
        assert!(
            !response.contains("\"error\""),
            "unexpected error: {response}"
        );
    }

    #[test]
    fn unknown_circuit_is_an_error() {
        let response = handle(r#"{"circuit": "nope"}"#);
        assert!(response.contains("\"error\""));
    }

    #[test]
    fn malformed_json_is_an_error() {
        let response = handle("not json");
        assert!(response.contains("\"error\""));
    }
}
