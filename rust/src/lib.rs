use pyo3::prelude::*;

pub mod dp;
pub mod seed;
pub mod seq;

#[pyfunction]
fn core_version() -> &'static str {
    env!("CARGO_PKG_VERSION")
}

#[pyfunction]
fn encode_seq(seq_str: &str) -> Vec<i8> {
    seq::encode_seq_bytes(seq_str.as_bytes())
}

#[pyfunction]
fn decode_seq(encoded: Vec<i8>) -> String {
    seq::decode_seq_bytes(&encoded)
}

#[pyfunction]
fn compress_homopolymers(encoded: Vec<i8>) -> (Vec<i8>, Vec<i32>) {
    seq::compress_homopolymers(&encoded)
}

#[pyfunction]
fn reverse_complement(seq_str: &str) -> String {
    seq::reverse_complement(seq_str)
}

#[pyfunction]
fn booth_canonicalize(seq_str: &str) -> String {
    seq::booth_canonicalize(seq_str)
}

#[pyfunction]
fn is_periodic_seq(encoded: Vec<i8>) -> (bool, usize) {
    seq::is_periodic_seq(&encoded)
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(core_version, m)?)?;
    m.add_function(wrap_pyfunction!(encode_seq, m)?)?;
    m.add_function(wrap_pyfunction!(decode_seq, m)?)?;
    m.add_function(wrap_pyfunction!(compress_homopolymers, m)?)?;
    m.add_function(wrap_pyfunction!(reverse_complement, m)?)?;
    m.add_function(wrap_pyfunction!(booth_canonicalize, m)?)?;
    m.add_function(wrap_pyfunction!(is_periodic_seq, m)?)?;
    Ok(())
}
