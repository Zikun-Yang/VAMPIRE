use pyo3::prelude::*;

pub mod dp;
pub mod scan;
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

#[pyfunction]
#[pyo3(signature = (seq_str, k, max_dist))]
fn compressed_distance_array(seq_str: &str, k: usize, max_dist: usize) -> Vec<f32> {
    let encoded = seq::encode_seq_bytes(seq_str.as_bytes());
    let (comp_seq, _) = seq::compress_homopolymers(&encoded);
    let conf = seed::largest_confident_period(k, 0.1).min(max_dist.max(1));
    let raw = seed::calculate_recurrence_distance(&comp_seq, k, conf);
    raw.into_iter()
        .map(|d| if d > 0 { d as f32 } else { f32::NAN })
        .collect()
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PyScanHit {
    chrom: String,
    start: usize,
    end: usize,
    period: usize,
    copy_number: f64,
    consensus_size: usize,
    percent_matches: i32,
    percent_indels: i32,
    score: i32,
    nt_counts: [i32; 4],
    entropy: f64,
    motif: String,
    sequence: String,
    cigar: String,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PyScanStats {
    n_raw_trs: usize,
    n_polished_trs: usize,
    smoothness_histograms: Vec<(usize, Vec<u64>)>,
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    sequences,
    ksizes,
    max_period = 1000,
    rolling_win_size = 5,
    min_smoothness = 60,
    seq_win_size = 5000000,
    seq_ovlp_size = 100000,
    match_score = 2,
    mismatch_penalty = 7,
    gap_open_penalty = 7,
    gap_extend_penalty = 7,
    min_score = 50,
    min_copy = 1.5,
    secondary = 1.0,
    skip_cigar = false,
    threads = 8,
    collect_stats = true
))]
fn scan_sequences(
    py: Python<'_>,
    sequences: Vec<(String, String)>,
    ksizes: Vec<usize>,
    max_period: usize,
    rolling_win_size: usize,
    min_smoothness: i32,
    seq_win_size: usize,
    seq_ovlp_size: usize,
    match_score: i32,
    mismatch_penalty: i32,
    gap_open_penalty: i32,
    gap_extend_penalty: i32,
    min_score: i32,
    min_copy: f64,
    secondary: f64,
    skip_cigar: bool,
    threads: usize,
    collect_stats: bool,
) -> (Vec<PyScanHit>, PyScanStats) {
    let cfg = scan::ScanConfig {
        ksizes,
        max_period,
        rolling_win_size,
        min_smoothness,
        seq_win_size,
        seq_ovlp_size,
        scoring: dp::ScoringParams {
            match_score,
            mismatch_penalty,
            gap_open_penalty,
            gap_extend_penalty,
            homopolymer_alpha: 0.5,
            homopolymer_min_scale: 0.5,
        },
        min_score,
        min_copy,
        secondary,
        skip_cigar,
        threads,
        collect_stats,
    };

    let (hits, stats) = py.allow_threads(move || scan::scan_sequences_rs(&sequences, &cfg));
    let py_hits = hits
        .into_iter()
        .map(|h| PyScanHit {
            chrom: h.chrom,
            start: h.start,
            end: h.end,
            period: h.period,
            copy_number: h.copy_number,
            consensus_size: h.consensus_size,
            percent_matches: h.percent_matches,
            percent_indels: h.percent_indels,
            score: h.score,
            nt_counts: h.nt_counts,
            entropy: h.entropy,
            motif: h.motif,
            sequence: h.sequence,
            cigar: h.cigar,
        })
        .collect();
    let py_stats = PyScanStats {
        n_raw_trs: stats.n_raw_trs,
        n_polished_trs: stats.n_polished_trs,
        smoothness_histograms: stats.smoothness_histograms,
    };
    (py_hits, py_stats)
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
    m.add_function(wrap_pyfunction!(compressed_distance_array, m)?)?;
    m.add_function(wrap_pyfunction!(scan_sequences, m)?)?;
    m.add_class::<PyScanHit>()?;
    m.add_class::<PyScanStats>()?;
    Ok(())
}
