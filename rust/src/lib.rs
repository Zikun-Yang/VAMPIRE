use std::collections::HashMap;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

pub mod anno;
pub mod cuda;
pub mod dbg;
pub mod dp;
pub mod scan;
pub mod seed;
pub mod seq;
pub mod sim;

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
    min_smoothness = 50,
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
    collect_stats = true,
    gpu = false,
    gpu_strict = false
))]
fn scan_sequences(
    py: Python<'_>,
    sequences: Vec<(String, String)>,
    ksizes: Vec<usize>,
    max_period: usize,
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
    gpu: bool,
    gpu_strict: bool,
) -> PyResult<(Vec<PyScanHit>, PyScanStats)> {
    if match_score <= 0
        || mismatch_penalty < 0
        || gap_open_penalty < 0
        || gap_extend_penalty < 0
    {
        return Err(PyValueError::new_err(
            "match_score must be > 0 and mismatch/gap penalties must be >= 0",
        ));
    }
    let cfg = scan::ScanConfig {
        ksizes,
        max_period,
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
        gpu,
        gpu_strict,
    };

    let (hits, stats) = py
        .allow_threads(move || scan::scan_sequences_rs_checked(&sequences, &cfg))
        .map_err(PyRuntimeError::new_err)?;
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
    Ok((py_hits, py_stats))
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
pub struct PyAnnoMotif {
    pub id: usize,
    pub motif: String,
    pub copy_number: f64,
    pub label: String,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
pub struct PyAnnoDist {
    pub target: usize,
    pub query: usize,
    pub distance: usize,
    pub is_rc: bool,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
pub struct PyAnnoRow {
    pub chrom: String,
    pub length: usize,
    pub start: usize,
    pub end: usize,
    pub motif: String,
    pub orientation: String,
    pub sequence: String,
    pub score: i32,
    pub cigar: String,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
pub struct PyAnnoConciseRow {
    pub chrom: String,
    pub length: usize,
    pub start: usize,
    pub end: usize,
    pub motif: String,
    pub orientation: String,
    pub copy_number: f64,
    pub score: i32,
    pub cigar: String,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
pub struct PyAnnoResult {
    pub motifs: Vec<PyAnnoMotif>,
    pub distances: Vec<PyAnnoDist>,
    pub annotations: Vec<PyAnnoRow>,
    pub concise: Vec<PyAnnoConciseRow>,
    pub auto_ksize: usize,
}

#[pyfunction]
fn cyclic_edit_distance(a: &str, b: &str) -> (usize, usize) {
    anno::cyclic_edit_distance(a, b)
}

#[pyfunction]
fn phase_difference(a: &str, b: &str) -> usize {
    anno::phase_difference(a, b)
}

#[pyfunction]
fn cuda_info() -> HashMap<String, String> {
    match cuda::cuda_info() {
        Ok(info) => info.to_map(),
        Err(err) => {
            let mut m = HashMap::new();
            m.insert("available".to_string(), "false".to_string());
            m.insert("error".to_string(), err);
            m
        }
    }
}

#[pyfunction]
#[pyo3(signature = (motifs, threads = 1, gpu = false, gpu_strict = false))]
fn compute_motif_distances(
    py: Python<'_>,
    motifs: Vec<(String, f64)>,
    threads: usize,
    gpu: bool,
    gpu_strict: bool,
) -> PyResult<Vec<PyAnnoDist>> {
    let inputs: Vec<anno::AnnoMotif> = motifs
        .into_iter()
        .enumerate()
        .map(|(id, (motif, copy_number))| anno::AnnoMotif {
            id,
            motif,
            copy_number,
            label: "UNKNOWN".to_string(),
        })
        .collect();
    let backend = if gpu {
        match cuda::try_get_backend(gpu_strict) {
            Ok(b) => Some(b),
            Err(e) if gpu_strict => return Err(PyRuntimeError::new_err(e)),
            Err(_) => None,
        }
    } else {
        None
    };
    let dists = py
        .allow_threads(move || {
            anno::compute_motif_distances_rs_with_gpu(
                &inputs,
                threads,
                backend.as_deref(),
                gpu_strict,
            )
        })
        .map_err(PyRuntimeError::new_err)?;
    Ok(dists
        .into_iter()
        .map(|d| PyAnnoDist {
            target: d.target,
            query: d.query,
            distance: d.distance,
            is_rc: d.is_rc,
        })
        .collect())
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    sequences,
    ref_motifs,
    ksize = 9,
    motifnum = 100,
    kratio = 0.0,
    kmin = 1,
    lmin = None,
    lmax = None,
    seq_win_size = 5000,
    seq_ovlp_size = 1000,
    auto = true,
    no_denovo = false,
    force = false,
    reverse = false,
    annotation_min_similarity = 0.6,
    finding_min_similarity = 0.5,
    match_score = 2,
    mismatch_penalty = 4,
    gap_open_penalty = 7,
    gap_extend_penalty = 4,
    threads = 4,
    gpu = false,
    gpu_strict = false
))]
fn anno_sequences(
    py: Python<'_>,
    sequences: Vec<(String, String)>,
    ref_motifs: Vec<(String, String)>,
    ksize: usize,
    motifnum: usize,
    kratio: f64,
    kmin: usize,
    lmin: Option<usize>,
    lmax: Option<usize>,
    seq_win_size: usize,
    seq_ovlp_size: usize,
    auto: bool,
    no_denovo: bool,
    force: bool,
    reverse: bool,
    annotation_min_similarity: f64,
    finding_min_similarity: f64,
    match_score: i32,
    mismatch_penalty: i32,
    gap_open_penalty: i32,
    gap_extend_penalty: i32,
    threads: usize,
    gpu: bool,
    gpu_strict: bool,
) -> PyResult<PyAnnoResult> {
    if match_score <= 0
        || mismatch_penalty < 0
        || gap_open_penalty < 0
        || gap_extend_penalty < 0
    {
        return Err(PyValueError::new_err(
            "match_score must be > 0 and mismatch/gap penalties must be >= 0",
        ));
    }
    let cfg = anno::AnnoConfig {
        ksize,
        motifnum,
        kratio,
        kmin,
        lmin,
        lmax,
        seq_win_size,
        seq_ovlp_size,
        auto,
        no_denovo,
        force,
        reverse,
        annotation_min_similarity,
        finding_min_similarity,
        scoring: dp::ScoringParams {
            match_score,
            mismatch_penalty,
            gap_open_penalty,
            gap_extend_penalty,
            homopolymer_alpha: 0.5,
            homopolymer_min_scale: 0.5,
        },
        threads,
        gpu,
        gpu_strict,
    };

    let res = py
        .allow_threads(move || anno::anno_sequences_rs_checked(&sequences, &ref_motifs, &cfg))
        .map_err(PyRuntimeError::new_err)?;
    Ok(PyAnnoResult {
        motifs: res
            .motifs
            .into_iter()
            .map(|m| PyAnnoMotif {
                id: m.id,
                motif: m.motif,
                copy_number: m.copy_number,
                label: m.label,
            })
            .collect(),
        distances: res
            .distances
            .into_iter()
            .map(|d| PyAnnoDist {
                target: d.target,
                query: d.query,
                distance: d.distance,
                is_rc: d.is_rc,
            })
            .collect(),
        annotations: res
            .annotations
            .into_iter()
            .map(|r| PyAnnoRow {
                chrom: r.chrom,
                length: r.length,
                start: r.start,
                end: r.end,
                motif: r.motif,
                orientation: r.orientation,
                sequence: r.sequence,
                score: r.score,
                cigar: r.cigar,
            })
            .collect(),
        concise: res
            .concise
            .into_iter()
            .map(|c| PyAnnoConciseRow {
                chrom: c.chrom,
                length: c.length,
                start: c.start,
                end: c.end,
                motif: c.motif,
                orientation: c.orientation,
                copy_number: c.copy_number,
                score: c.score,
                cigar: c.cigar,
            })
            .collect(),
        auto_ksize: res.auto_ksize,
    })
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PySimCopy {
    start: usize,
    end: usize,
    motif_id: usize,
    ref_motif: String,
    orientation: String,
    sequence: String,
    cigar: String,
    n_sub: usize,
    n_ins: usize,
    n_del: usize,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PySimBlock {
    start: usize,
    end: usize,
    motif_id: usize,
    motif: String,
    orientation: String,
    copy_number: f64,
    ref_length: usize,
    actual_length: usize,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PySimStats {
    total_length: usize,
    tr_length: usize,
    n_copies: usize,
    n_empty_copies: usize,
    n_ref_bases: usize,
    n_decisions: usize,
    n_sub: usize,
    n_ts: usize,
    n_tv: usize,
    n_ins_bases: usize,
    n_del_bases: usize,
    n_ins_events: usize,
    n_del_events: usize,
}

impl From<sim::SimStats> for PySimStats {
    fn from(s: sim::SimStats) -> Self {
        Self {
            total_length: s.total_length,
            tr_length: s.tr_length,
            n_copies: s.n_copies,
            n_empty_copies: s.n_empty_copies,
            n_ref_bases: s.n_ref_bases,
            n_decisions: s.n_decisions,
            n_sub: s.n_sub,
            n_ts: s.n_ts,
            n_tv: s.n_tv,
            n_ins_bases: s.n_ins_bases,
            n_del_bases: s.n_del_bases,
            n_ins_events: s.n_ins_events,
            n_del_events: s.n_del_events,
        }
    }
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PySimSequence {
    chrom: String,
    sequence: String,
    tr_start: usize,
    tr_end: usize,
    blocks: Vec<PySimBlock>,
    copies: Vec<PySimCopy>,
    stats: PySimStats,
}

#[pyclass(get_all)]
#[derive(Clone, Debug)]
struct PySimResult {
    sequences: Vec<PySimSequence>,
    stats: PySimStats,
}

#[allow(clippy::too_many_arguments)]
fn build_sim_config(
    motifs: Vec<String>,
    length: Option<usize>,
    copy_number: Option<f64>,
    mode: &str,
    weights: Option<Vec<f64>>,
    blocks: Option<usize>,
    min_block_copies: usize,
    pattern: Option<Vec<(usize, bool, f64)>>,
    sub_rate: f64,
    ins_rate: f64,
    del_rate: f64,
    indel_ext_prob: f64,
    max_indel_len: Option<usize>,
    ts_tv: f64,
    keep_nonempty_copy: bool,
    revcomp_prob: f64,
    num_seqs: usize,
    length_sd: f64,
    copy_sd: f64,
    flank_left: usize,
    flank_right: usize,
    flank_gc: f64,
    seed: u64,
    name_prefix: String,
    threads: usize,
    collect_copies: bool,
) -> PyResult<sim::SimConfig> {
    let parsed_mode = sim::LayoutMode::parse(mode).map_err(PyValueError::new_err)?;
    let n_motifs = motifs.len();
    let weights_vec = weights.unwrap_or_else(|| vec![1.0; n_motifs]);
    let pattern_vec = pattern
        .unwrap_or_default()
        .into_iter()
        .map(|(motif_id, is_rc, copies)| sim::PatternItem {
            motif_id,
            is_rc,
            copies,
        })
        .collect();

    Ok(sim::SimConfig {
        motifs,
        length,
        copy_number,
        mode: parsed_mode,
        weights: weights_vec,
        blocks,
        min_block_copies,
        pattern: pattern_vec,
        sub_rate,
        ins_rate,
        del_rate,
        indel_ext_prob,
        max_indel_len,
        ts_tv,
        keep_nonempty_copy,
        revcomp_prob,
        num_seqs,
        length_sd,
        copy_sd,
        flank_left,
        flank_right,
        flank_gc,
        seed,
        name_prefix,
        threads,
        collect_copies,
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    motifs,
    length = None,
    copy_number = None,
    mode = "block",
    weights = None,
    blocks = None,
    min_block_copies = 2,
    pattern = None,
    sub_rate = 0.0,
    ins_rate = 0.0,
    del_rate = 0.0,
    indel_ext_prob = 0.0,
    max_indel_len = None,
    ts_tv = 0.5,
    keep_nonempty_copy = false,
    revcomp_prob = 0.0,
    num_seqs = 1,
    length_sd = 0.0,
    copy_sd = 0.0,
    flank_left = 0,
    flank_right = 0,
    flank_gc = 0.5,
    seed = 42,
    name_prefix = "sim",
    threads = 1,
    collect_copies = true,
))]
fn simulate_tr(
    py: Python<'_>,
    motifs: Vec<String>,
    length: Option<usize>,
    copy_number: Option<f64>,
    mode: &str,
    weights: Option<Vec<f64>>,
    blocks: Option<usize>,
    min_block_copies: usize,
    pattern: Option<Vec<(usize, bool, f64)>>,
    sub_rate: f64,
    ins_rate: f64,
    del_rate: f64,
    indel_ext_prob: f64,
    max_indel_len: Option<usize>,
    ts_tv: f64,
    keep_nonempty_copy: bool,
    revcomp_prob: f64,
    num_seqs: usize,
    length_sd: f64,
    copy_sd: f64,
    flank_left: usize,
    flank_right: usize,
    flank_gc: f64,
    seed: u64,
    name_prefix: &str,
    threads: usize,
    collect_copies: bool,
) -> PyResult<PySimResult> {
    let cfg = build_sim_config(
        motifs,
        length,
        copy_number,
        mode,
        weights,
        blocks,
        min_block_copies,
        pattern,
        sub_rate,
        ins_rate,
        del_rate,
        indel_ext_prob,
        max_indel_len,
        ts_tv,
        keep_nonempty_copy,
        revcomp_prob,
        num_seqs,
        length_sd,
        copy_sd,
        flank_left,
        flank_right,
        flank_gc,
        seed,
        name_prefix.to_string(),
        threads,
        collect_copies,
    )?;

    let res = py
        .allow_threads(move || sim::simulate_tr_rs(&cfg))
        .map_err(PyValueError::new_err)?;

    Ok(PySimResult {
        sequences: res
            .sequences
            .into_iter()
            .map(|s| PySimSequence {
                chrom: s.chrom,
                sequence: s.sequence,
                tr_start: s.tr_start,
                tr_end: s.tr_end,
                blocks: s
                    .blocks
                    .into_iter()
                    .map(|b| PySimBlock {
                        start: b.start,
                        end: b.end,
                        motif_id: b.motif_id,
                        motif: b.motif,
                        orientation: b.orientation,
                        copy_number: b.copy_number,
                        ref_length: b.ref_length,
                        actual_length: b.actual_length,
                    })
                    .collect(),
                copies: s
                    .copies
                    .into_iter()
                    .map(|c| PySimCopy {
                        start: c.start,
                        end: c.end,
                        motif_id: c.motif_id,
                        ref_motif: c.ref_motif,
                        orientation: c.orientation,
                        sequence: c.sequence,
                        cigar: c.cigar,
                        n_sub: c.n_sub,
                        n_ins: c.n_ins,
                        n_del: c.n_del,
                    })
                    .collect(),
                stats: s.stats.into(),
            })
            .collect(),
        stats: res.stats.into(),
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    prefix,
    motifs,
    length = None,
    copy_number = None,
    mode = "block",
    weights = None,
    blocks = None,
    min_block_copies = 2,
    pattern = None,
    sub_rate = 0.0,
    ins_rate = 0.0,
    del_rate = 0.0,
    indel_ext_prob = 0.0,
    max_indel_len = None,
    ts_tv = 0.5,
    keep_nonempty_copy = false,
    revcomp_prob = 0.0,
    num_seqs = 1,
    length_sd = 0.0,
    copy_sd = 0.0,
    flank_left = 0,
    flank_right = 0,
    flank_gc = 0.5,
    seed = 42,
    name_prefix = "sim",
    threads = 1,
    one_based = false,
    skip_anno = false,
))]
fn simulate_tr_to_files(
    py: Python<'_>,
    prefix: &str,
    motifs: Vec<String>,
    length: Option<usize>,
    copy_number: Option<f64>,
    mode: &str,
    weights: Option<Vec<f64>>,
    blocks: Option<usize>,
    min_block_copies: usize,
    pattern: Option<Vec<(usize, bool, f64)>>,
    sub_rate: f64,
    ins_rate: f64,
    del_rate: f64,
    indel_ext_prob: f64,
    max_indel_len: Option<usize>,
    ts_tv: f64,
    keep_nonempty_copy: bool,
    revcomp_prob: f64,
    num_seqs: usize,
    length_sd: f64,
    copy_sd: f64,
    flank_left: usize,
    flank_right: usize,
    flank_gc: f64,
    seed: u64,
    name_prefix: &str,
    threads: usize,
    one_based: bool,
    skip_anno: bool,
) -> PyResult<PySimStats> {
    let cfg = build_sim_config(
        motifs,
        length,
        copy_number,
        mode,
        weights,
        blocks,
        min_block_copies,
        pattern,
        sub_rate,
        ins_rate,
        del_rate,
        indel_ext_prob,
        max_indel_len,
        ts_tv,
        keep_nonempty_copy,
        revcomp_prob,
        num_seqs,
        length_sd,
        copy_sd,
        flank_left,
        flank_right,
        flank_gc,
        seed,
        name_prefix.to_string(),
        threads,
        !skip_anno,
    )?;
    let prefix_owned = prefix.to_string();

    let stats = py
        .allow_threads(move || sim::simulate_tr_to_files_rs(&cfg, &prefix_owned, one_based, skip_anno))
        .map_err(PyValueError::new_err)?;

    Ok(stats.into())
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
    m.add_function(wrap_pyfunction!(anno_sequences, m)?)?;
    m.add_function(wrap_pyfunction!(cyclic_edit_distance, m)?)?;
    m.add_function(wrap_pyfunction!(phase_difference, m)?)?;
    m.add_function(wrap_pyfunction!(compute_motif_distances, m)?)?;
    m.add_function(wrap_pyfunction!(cuda_info, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_tr, m)?)?;
    m.add_function(wrap_pyfunction!(simulate_tr_to_files, m)?)?;
    m.add_class::<PyScanHit>()?;
    m.add_class::<PyScanStats>()?;
    m.add_class::<PyAnnoMotif>()?;
    m.add_class::<PyAnnoDist>()?;
    m.add_class::<PyAnnoRow>()?;
    m.add_class::<PyAnnoConciseRow>()?;
    m.add_class::<PyAnnoResult>()?;
    m.add_class::<PySimCopy>()?;
    m.add_class::<PySimBlock>()?;
    m.add_class::<PySimStats>()?;
    m.add_class::<PySimSequence>()?;
    m.add_class::<PySimResult>()?;
    Ok(())
}
