//! High-performance, statistically unbiased tandem repeat sequence simulator.
//!
//! Features:
//! - Zero-dependency deterministic PRNG (`SplitMix64` + `Xoshiro256**`) with
//!   thread-count-independent per-sequence stream derivation.
//! - Exact single-pass O(L) reference-position evolution supporting independent
//!   substitution, insertion, and deletion event rates, Ts/Tv bias, shifted-
//!   geometric multi-base indels (`indel_ext_prob` + optional `max_indel_len`),
//!   cross-copy within-block deletions (zero short-motif truncation bias), and
//!   VAMPIRE-native extended CIGAR (`=`, `X`, `I`, `D`).
//! - Five multi-motif structural layout modes: `block`, `ordered`,
//!   `interleaved`, `hor`, and `pattern`.
//! - Flanking non-repetitive DNA with configurable GC content, reverse-complement
//!   orientation probability, population multi-sequence generation with optional
//!   length/copy-number standard deviation, and direct buffered file output.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use rayon::prelude::*;

use crate::seq::reverse_complement;

// ---------------------------------------------------------------------------
// Deterministic zero-dependency PRNG: SplitMix64 + Xoshiro256**
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct SplitMix64(u64);

impl SplitMix64 {
    #[inline]
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

#[derive(Clone, Debug)]
pub struct Rng {
    s: [u64; 4],
    spare_normal: Option<f64>,
}

impl Rng {
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = SplitMix64::new(seed);
        let mut s = [sm.next_u64(), sm.next_u64(), sm.next_u64(), sm.next_u64()];
        if s == [0, 0, 0, 0] {
            s[0] = 0x9e37_79b9_7f4a_7c15;
        }
        Self {
            s,
            spare_normal: None,
        }
    }

    /// Derive a statistically independent RNG stream for sequence `seq_idx`.
    /// Completely independent of thread count and free from `seed + i` collisions.
    pub fn for_sequence(seed: u64, seq_idx: usize) -> Self {
        let idx = seq_idx as u64;
        let mut sm = SplitMix64::new(seed ^ idx.wrapping_mul(0x9e37_79b9_7f4a_7c15));
        let mixed = sm.next_u64() ^ idx.wrapping_add(1).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        Self::from_seed(mixed)
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let result = self.s[1].wrapping_mul(5).rotate_left(7).wrapping_mul(9);
        let t = self.s[1] << 17;
        self.s[2] ^= self.s[0];
        self.s[3] ^= self.s[1];
        self.s[1] ^= self.s[2];
        self.s[0] ^= self.s[3];
        self.s[2] ^= t;
        self.s[3] = self.s[3].rotate_left(45);
        result
    }

    /// Uniform float in `[0.0, 1.0)` with 53 bits of precision.
    #[inline]
    pub fn next_f64(&mut self) -> f64 {
        const SCALE: f64 = 1.0 / ((1u64 << 53) as f64);
        ((self.next_u64() >> 11) as f64) * SCALE
    }

    /// Unbiased integer in `[0, upper)`.
    #[inline]
    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        if upper <= 1 {
            return 0;
        }
        let u = upper as u64;
        let zone = u64::MAX - (u64::MAX % u);
        loop {
            let v = self.next_u64();
            if v < zone {
                return (v % u) as usize;
            }
        }
    }

    /// Standard normal `N(0, 1)` via Box-Muller transform.
    pub fn next_normal(&mut self) -> f64 {
        if let Some(z) = self.spare_normal.take() {
            return z;
        }
        let u1 = (1.0 - self.next_f64()).max(f64::MIN_POSITIVE);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f64::consts::PI * u2;
        self.spare_normal = Some(r * theta.sin());
        r * theta.cos()
    }

    /// Gamma(alpha, 1.0) using Marsaglia & Tsang's method (alpha > 0).
    pub fn next_gamma(&mut self, alpha: f64) -> f64 {
        debug_assert!(alpha > 0.0);
        if alpha < 1.0 {
            let u = (1.0 - self.next_f64()).max(f64::MIN_POSITIVE);
            return self.next_gamma(alpha + 1.0) * u.powf(1.0 / alpha);
        }
        let d = alpha - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = self.next_normal();
            let v_root = 1.0 + c * x;
            if v_root <= 0.0 {
                continue;
            }
            let v = v_root * v_root * v_root;
            let u = self.next_f64();
            let x2 = x * x;
            if u < 1.0 - 0.0331 * x2 * x2 {
                return d * v;
            }
            if u.max(f64::MIN_POSITIVE).ln() < 0.5 * x2 + d * (1.0 - v + v.ln()) {
                return d * v;
            }
        }
    }

    /// Shifted geometric length `L >= 1` with `P(L = k) = (1 - p_ext) * p_ext^(k - 1)`.
    #[inline]
    pub fn sample_shifted_geometric(&mut self, p_ext: f64, max_len: Option<usize>) -> usize {
        if p_ext <= 0.0 || max_len == Some(1) {
            return 1;
        }
        // u_prime is strictly in (0.0, 1.0]
        let u_prime = 1.0 - self.next_f64();
        let raw = 1usize + (u_prime.ln() / p_ext.ln()).floor().max(0.0) as usize;
        let cap = max_len.unwrap_or(1_000_000);
        raw.min(cap).max(1)
    }

    /// Sample an index from a normalized cumulative distribution slice.
    #[inline]
    pub fn sample_cdf(&mut self, cdf: &[f64]) -> usize {
        let u = self.next_f64();
        for (i, &c) in cdf.iter().enumerate() {
            if u < c {
                return i;
            }
        }
        cdf.len().saturating_sub(1)
    }

    /// Fisher-Yates shuffle.
    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range_usize(i + 1);
            slice.swap(i, j);
        }
    }
}

// ---------------------------------------------------------------------------
// Base utilities & CIGAR builder
// ---------------------------------------------------------------------------

const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];

#[inline]
fn base_to_idx(b: u8) -> u8 {
    match b {
        b'A' => 0,
        b'C' => 1,
        b'G' => 2,
        b'T' => 3,
        _ => unreachable!("validated ACGT base expected"),
    }
}

/// Substitute `b` with a strictly different base according to literal Ts/Tv ratio.
/// `ts_tv = 0.5` gives uniform 1/3 each (1 transition vs 2 transversions);
/// `ts_tv = 2.0` gives human-like 2/3 transitions and 1/3 transversions.
/// Returns `(new_base, is_transition)`.
#[inline]
fn substitute_base(b: u8, ts_tv: f64, rng: &mut Rng) -> (u8, bool) {
    let idx = base_to_idx(b);
    let p_ts = ts_tv / (ts_tv + 1.0);
    let u = rng.next_f64();
    if u < p_ts {
        // A(0)<->G(2), C(1)<->T(3)
        (BASES[(idx ^ 2) as usize], true)
    } else if u < p_ts + 0.5 * (1.0 - p_ts) {
        (BASES[(idx ^ 1) as usize], false)
    } else {
        (BASES[(idx ^ 3) as usize], false)
    }
}

#[inline]
fn random_uniform_base(rng: &mut Rng) -> u8 {
    BASES[(rng.next_u64() & 3) as usize]
}

#[inline]
fn random_gc_base(gc: f64, rng: &mut Rng) -> u8 {
    let u = rng.next_f64();
    if u < gc * 0.5 {
        b'C'
    } else if u < gc {
        b'G'
    } else if u < gc + (1.0 - gc) * 0.5 {
        b'A'
    } else {
        b'T'
    }
}

fn generate_flank(len: usize, gc: f64, rng: &mut Rng) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        out.push(random_gc_base(gc, rng));
    }
    out
}

struct CigarBuilder {
    buf: String,
    last_op: Option<u8>,
    run_len: usize,
}

impl CigarBuilder {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: String::with_capacity(cap),
            last_op: None,
            run_len: 0,
        }
    }

    #[inline]
    fn push_n(&mut self, op: u8, n: usize) {
        if n == 0 {
            return;
        }
        match self.last_op {
            Some(prev) if prev == op => {
                self.run_len += n;
            }
            Some(prev) => {
                use std::fmt::Write;
                let _ = write!(self.buf, "{}{}", self.run_len, prev as char);
                self.last_op = Some(op);
                self.run_len = n;
            }
            None => {
                self.last_op = Some(op);
                self.run_len = n;
            }
        }
    }

    #[inline]
    fn push(&mut self, op: u8) {
        self.push_n(op, 1);
    }

    fn finish(mut self) -> String {
        if let Some(prev) = self.last_op {
            use std::fmt::Write;
            let _ = write!(self.buf, "{}{}", self.run_len, prev as char);
        }
        self.buf
    }
}

// ---------------------------------------------------------------------------
// Public configuration & result types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutMode {
    Block,
    Ordered,
    Interleaved,
    Hor,
    Pattern,
}

impl LayoutMode {
    pub fn parse(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "block" => Ok(Self::Block),
            "ordered" => Ok(Self::Ordered),
            "interleaved" => Ok(Self::Interleaved),
            "hor" => Ok(Self::Hor),
            "pattern" => Ok(Self::Pattern),
            other => Err(format!(
                "Invalid layout mode '{}'; expected one of: block, ordered, interleaved, hor, pattern",
                other
            )),
        }
    }
}

#[derive(Clone, Debug)]
pub struct PatternItem {
    pub motif_id: usize,
    pub is_rc: bool,
    pub copies: f64,
}

#[derive(Clone, Debug)]
pub struct SimConfig {
    pub motifs: Vec<String>,
    pub length: Option<usize>,
    pub copy_number: Option<f64>,
    pub mode: LayoutMode,
    pub weights: Vec<f64>,
    pub blocks: Option<usize>,
    pub min_block_copies: usize,
    pub pattern: Vec<PatternItem>,
    pub sub_rate: f64,
    pub ins_rate: f64,
    pub del_rate: f64,
    pub indel_ext_prob: f64,
    pub max_indel_len: Option<usize>,
    pub ts_tv: f64,
    pub keep_nonempty_copy: bool,
    pub revcomp_prob: f64,
    pub num_seqs: usize,
    pub length_sd: f64,
    pub copy_sd: f64,
    pub flank_left: usize,
    pub flank_right: usize,
    pub flank_gc: f64,
    pub seed: u64,
    pub name_prefix: String,
    pub threads: usize,
    pub collect_copies: bool,
}

impl SimConfig {
    pub fn validate(&self) -> Result<(), String> {
        if self.motifs.is_empty() {
            return Err("motifs must not be empty".to_string());
        }
        for (i, m) in self.motifs.iter().enumerate() {
            if m.is_empty() {
                return Err(format!("motif at index {} must not be empty", i));
            }
            if !m.bytes().all(|b| matches!(b, b'A' | b'C' | b'G' | b'T')) {
                return Err(format!(
                    "motif '{}' contains invalid characters (only A, C, G, T are allowed)",
                    m
                ));
            }
        }
        if self.weights.len() != self.motifs.len() {
            return Err(format!(
                "weights length ({}) must equal motifs length ({})",
                self.weights.len(),
                self.motifs.len()
            ));
        }
        for (i, &w) in self.weights.iter().enumerate() {
            if !w.is_finite() || w <= 0.0 {
                return Err(format!("weight at index {} must be finite and > 0 (got {})", i, w));
            }
        }

        match self.mode {
            LayoutMode::Pattern => {
                if self.length.is_some() || self.copy_number.is_some() {
                    return Err("pattern mode cannot be combined with length or copy_number".to_string());
                }
                if self.pattern.is_empty() {
                    return Err("pattern mode requires a non-empty pattern".to_string());
                }
                for (i, item) in self.pattern.iter().enumerate() {
                    if item.motif_id >= self.motifs.len() {
                        return Err(format!(
                            "pattern item {} references motif index {}, but only {} motifs were given",
                            i,
                            item.motif_id,
                            self.motifs.len()
                        ));
                    }
                    if !item.copies.is_finite() || item.copies <= 0.0 {
                        return Err(format!(
                            "pattern item {} copies must be finite and > 0 (got {})",
                            i, item.copies
                        ));
                    }
                }
            }
            _ => match (self.length, self.copy_number) {
                (Some(l), None) => {
                    if l == 0 {
                        return Err("length must be > 0".to_string());
                    }
                }
                (None, Some(c)) => {
                    if !c.is_finite() || c <= 0.0 {
                        return Err(format!("copy_number must be finite and > 0 (got {})", c));
                    }
                }
                (Some(_), Some(_)) => {
                    return Err("length and copy_number are mutually exclusive".to_string());
                }
                (None, None) => {
                    return Err("either length or copy_number must be specified".to_string());
                }
            },
        }

        if let Some(b) = self.blocks {
            if b == 0 {
                return Err("blocks must be >= 1".to_string());
            }
        }
        if self.min_block_copies == 0 {
            return Err("min_block_copies must be >= 1".to_string());
        }

        for (name, val) in [
            ("sub_rate", self.sub_rate),
            ("ins_rate", self.ins_rate),
            ("del_rate", self.del_rate),
            ("revcomp_prob", self.revcomp_prob),
            ("flank_gc", self.flank_gc),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(format!("{} must be in [0, 1] (got {})", name, val));
            }
        }
        if self.sub_rate + self.del_rate > 1.0 + 1e-12 {
            return Err(format!(
                "sub_rate + del_rate must be <= 1.0 (got {} + {} = {})",
                self.sub_rate,
                self.del_rate,
                self.sub_rate + self.del_rate
            ));
        }
        if self.length.is_some()
            && self.del_rate >= 1.0 - 1e-12
            && self.ins_rate <= 0.0
            && !self.keep_nonempty_copy
        {
            return Err(
                "del_rate == 1.0 with ins_rate == 0.0 cannot reach a target length unless keep_nonempty_copy is enabled"
                    .to_string(),
            );
        }
        if !self.indel_ext_prob.is_finite() || !(0.0..0.95).contains(&self.indel_ext_prob) {
            return Err(format!(
                "indel_ext_prob must be in [0, 0.95) (got {})",
                self.indel_ext_prob
            ));
        }
        if let Some(cap) = self.max_indel_len {
            if cap == 0 {
                return Err("max_indel_len must be >= 1".to_string());
            }
        }
        if !self.ts_tv.is_finite() || self.ts_tv <= 0.0 {
            return Err(format!("ts_tv must be finite and > 0 (got {})", self.ts_tv));
        }
        if self.num_seqs == 0 {
            return Err("num_seqs must be >= 1".to_string());
        }
        if !self.length_sd.is_finite() || self.length_sd < 0.0 {
            return Err(format!("length_sd must be >= 0 (got {})", self.length_sd));
        }
        if !self.copy_sd.is_finite() || self.copy_sd < 0.0 {
            return Err(format!("copy_sd must be >= 0 (got {})", self.copy_sd));
        }
        if self.threads == 0 {
            return Err("threads must be >= 1".to_string());
        }
        if self.name_prefix.is_empty() {
            return Err("name_prefix must not be empty".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct SimCopy {
    pub start: usize,
    pub end: usize,
    pub motif_id: usize,
    pub ref_motif: String,
    pub orientation: String,
    pub sequence: String,
    pub cigar: String,
    pub n_sub: usize,
    pub n_ins: usize,
    pub n_del: usize,
}

#[derive(Clone, Debug)]
pub struct SimBlock {
    pub start: usize,
    pub end: usize,
    pub motif_id: usize,
    pub motif: String,
    pub orientation: String,
    pub copy_number: f64,
    pub ref_length: usize,
    pub actual_length: usize,
}

#[derive(Clone, Debug, Default)]
pub struct SimStats {
    pub total_length: usize,
    pub tr_length: usize,
    pub n_copies: usize,
    pub n_empty_copies: usize,
    pub n_ref_bases: usize,
    pub n_decisions: usize,
    pub n_sub: usize,
    pub n_ts: usize,
    pub n_tv: usize,
    pub n_ins_bases: usize,
    pub n_del_bases: usize,
    pub n_ins_events: usize,
    pub n_del_events: usize,
}

impl SimStats {
    pub fn add_assign(&mut self, other: &SimStats) {
        self.total_length += other.total_length;
        self.tr_length += other.tr_length;
        self.n_copies += other.n_copies;
        self.n_empty_copies += other.n_empty_copies;
        self.n_ref_bases += other.n_ref_bases;
        self.n_decisions += other.n_decisions;
        self.n_sub += other.n_sub;
        self.n_ts += other.n_ts;
        self.n_tv += other.n_tv;
        self.n_ins_bases += other.n_ins_bases;
        self.n_del_bases += other.n_del_bases;
        self.n_ins_events += other.n_ins_events;
        self.n_del_events += other.n_del_events;
    }
}

#[derive(Clone, Debug)]
pub struct SimSequence {
    pub chrom: String,
    pub sequence: String,
    pub tr_start: usize,
    pub tr_end: usize,
    pub blocks: Vec<SimBlock>,
    pub copies: Vec<SimCopy>,
    pub stats: SimStats,
}

#[derive(Clone, Debug)]
pub struct SimResult {
    pub sequences: Vec<SimSequence>,
    pub stats: SimStats,
}

// ---------------------------------------------------------------------------
// Single-copy evolution engine (exact renewal process + O(m) CIGAR)
// ---------------------------------------------------------------------------

struct CopyOutcome {
    emitted: Vec<u8>,
    cigar: String,
    consumed_ref: usize,
    n_sub: usize,
    n_ins: usize,
    n_del: usize,
}

#[allow(clippy::too_many_arguments)]
fn evolve_copy(
    template: &[u8],
    cfg: &SimConfig,
    rng: &mut Rng,
    pending_del: &mut usize,
    max_emit: Option<usize>,
    stats: &mut SimStats,
) -> CopyOutcome {
    let m = template.len();
    let mut emitted = Vec::with_capacity(m + 4);
    let mut cigar = CigarBuilder::with_capacity(m.min(64) + 8);
    let mut consumed_ref = 0usize;
    let mut n_sub = 0usize;
    let mut n_ins = 0usize;
    let mut n_del = 0usize;

    let del_rate = cfg.del_rate;
    let sub_del_cut = del_rate + cfg.sub_rate;
    let ins_rate = cfg.ins_rate;
    let p_ext = cfg.indel_ext_prob;
    let max_indel = cfg.max_indel_len;
    let ts_tv = cfg.ts_tv;
    let keep_nonempty = cfg.keep_nonempty_copy;

    for (j, &ref_base) in template.iter().enumerate() {
        if let Some(cap) = max_emit {
            if emitted.len() >= cap {
                break;
            }
        }

        // Continue any active cross-copy deletion run within the same block
        if *pending_del > 0 {
            if keep_nonempty && emitted.is_empty() && j + 1 == m {
                // Must keep at least 1 bp in this copy; abort pending deletion.
                *pending_del = 0;
            } else {
                cigar.push(b'D');
                consumed_ref += 1;
                n_del += 1;
                stats.n_del_bases += 1;
                *pending_del -= 1;
                continue;
            }
        }

        // Active decision step
        stats.n_decisions += 1;

        // 1) Independent insertion event BEFORE resolving reference base j.
        // In length-capped mode, avoid letting a pre-j==0 insertion consume the
        // entire remaining emission budget (which would emit a 0-ref-base phantom copy).
        if ins_rate > 0.0 && rng.next_f64() < ins_rate {
            let mut ins_len = rng.sample_shifted_geometric(p_ext, max_indel);
            if let Some(cap) = max_emit {
                let mut rem = cap.saturating_sub(emitted.len());
                if consumed_ref == 0 && emitted.is_empty() {
                    rem = rem.saturating_sub(1);
                }
                ins_len = ins_len.min(rem);
            }
            if ins_len > 0 {
                for _ in 0..ins_len {
                    emitted.push(random_uniform_base(rng));
                }
                cigar.push_n(b'I', ins_len);
                n_ins += ins_len;
                stats.n_ins_bases += ins_len;
                stats.n_ins_events += 1;
            }
            if let Some(cap) = max_emit {
                if emitted.len() >= cap {
                    break;
                }
            }
        }

        // 2) Reference base fate: mutually exclusive Del / Sub / Match
        let u = rng.next_f64();
        if del_rate > 0.0 && u < del_rate {
            let remaining_in_copy = m - j;
            let can_delete = !keep_nonempty || !emitted.is_empty() || remaining_in_copy > 1;
            if can_delete {
                let mut del_len = rng.sample_shifted_geometric(p_ext, max_indel);
                if keep_nonempty {
                    let max_del_here = if emitted.is_empty() {
                        remaining_in_copy - 1
                    } else {
                        remaining_in_copy
                    };
                    del_len = del_len.min(max_del_here);
                }
                stats.n_del_events += 1;
                cigar.push(b'D');
                consumed_ref += 1;
                n_del += 1;
                stats.n_del_bases += 1;
                *pending_del = del_len.saturating_sub(1);
                continue;
            }
            // If keep_nonempty blocked deletion on the last base of an empty copy,
            // fall through to exact match so the copy stays non-empty.
            emitted.push(ref_base);
            cigar.push(b'=');
            consumed_ref += 1;
        } else if cfg.sub_rate > 0.0 && u < sub_del_cut {
            let (new_base, is_ts) = substitute_base(ref_base, ts_tv, rng);
            emitted.push(new_base);
            cigar.push(b'X');
            consumed_ref += 1;
            n_sub += 1;
            stats.n_sub += 1;
            if is_ts {
                stats.n_ts += 1;
            } else {
                stats.n_tv += 1;
            }
        } else {
            emitted.push(ref_base);
            cigar.push(b'=');
            consumed_ref += 1;
        }
    }

    stats.n_ref_bases += consumed_ref;
    CopyOutcome {
        emitted,
        cigar: cigar.finish(),
        consumed_ref,
        n_sub,
        n_ins,
        n_del,
    }
}

// ---------------------------------------------------------------------------
// Layout & block planning helpers
// ---------------------------------------------------------------------------

struct BlockSpec {
    motif_id: usize,
    is_rc: bool,
    /// Target in copies (when in copy-number or pattern mode) or target length in bp (when in length mode).
    target_copies: Option<f64>,
    target_len: Option<usize>,
}

fn normalized_cdf(weights: &[f64]) -> Vec<f64> {
    let total: f64 = weights.iter().sum();
    let mut cdf = Vec::with_capacity(weights.len());
    let mut acc = 0.0;
    for &w in weights {
        acc += w / total;
        cdf.push(acc);
    }
    if let Some(last) = cdf.last_mut() {
        *last = 1.0;
    }
    cdf
}

/// Draw a Dirichlet sample from positive `alphas` via Marsaglia-Tsang Gamma.
fn sample_dirichlet(alphas: &[f64], rng: &mut Rng) -> Vec<f64> {
    let mut g: Vec<f64> = alphas.iter().map(|&a| rng.next_gamma(a.max(1e-6))).collect();
    let sum: f64 = g.iter().sum();
    if sum <= 0.0 || !sum.is_finite() {
        let uniform = 1.0 / (alphas.len().max(1) as f64);
        return vec![uniform; alphas.len()];
    }
    for v in &mut g {
        *v /= sum;
    }
    g
}

/// Arrange `motif_ids` (length >= 1, containing >= 2 distinct values when possible)
/// so no two adjacent elements are equal whenever mathematically possible.
fn arrange_no_adjacent_same(ids: &mut Vec<usize>, rng: &mut Rng) {
    if ids.len() <= 1 {
        return;
    }
    // Check if there are at least 2 distinct IDs
    let first = ids[0];
    if ids.iter().all(|&x| x == first) {
        return;
    }

    // Try randomized shuffles first (fast and uniform for small/moderate counts)
    for _ in 0..32 {
        rng.shuffle(ids);
        if ids.windows(2).all(|w| w[0] != w[1]) {
            return;
        }
    }

    // Deterministic greedy construction (most-frequent-first with random tie break)
    let max_id = *ids.iter().max().unwrap_or(&0);
    let mut counts = vec![0usize; max_id + 1];
    for &id in ids.iter() {
        counts[id] += 1;
    }
    let total = ids.len();
    let mut result = Vec::with_capacity(total);
    let mut prev: Option<usize> = None;
    for _ in 0..total {
        // Pick the ID != prev with maximum remaining count (break ties randomly)
        let mut best_count = 0usize;
        let mut candidates = Vec::new();
        for (id, &cnt) in counts.iter().enumerate() {
            if cnt == 0 || Some(id) == prev {
                continue;
            }
            if cnt > best_count {
                best_count = cnt;
                candidates.clear();
                candidates.push(id);
            } else if cnt == best_count {
                candidates.push(id);
            }
        }
        let chosen = if candidates.is_empty() {
            // Unavoidable adjacency (majority element > ceil(n/2))
            counts
                .iter()
                .enumerate()
                .filter(|(_, &c)| c > 0)
                .max_by_key(|(_, &c)| c)
                .map(|(id, _)| id)
                .unwrap()
        } else {
            candidates[rng.gen_range_usize(candidates.len())]
        };
        counts[chosen] -= 1;
        result.push(chosen);
        prev = Some(chosen);
    }
    *ids = result;
}

/// Sample `n_blocks` motif IDs covering all `k` motifs (when `n_blocks >= k`)
/// while respecting the pigeonhole bound `count[m] <= ceil(n_blocks / 2)` for `k >= 2`,
/// guaranteeing a valid arrangement with zero adjacent identical blocks.
fn sample_block_motifs(
    k: usize,
    n_blocks: usize,
    weights: &[f64],
    rng: &mut Rng,
) -> Vec<usize> {
    let mut block_motifs = Vec::with_capacity(n_blocks);
    let mut counts = vec![0usize; k];
    for i in 0..n_blocks.min(k) {
        block_motifs.push(i);
        counts[i] += 1;
    }
    let max_per_motif = if k >= 2 { (n_blocks + 1) / 2 } else { n_blocks };
    while block_motifs.len() < n_blocks {
        let mut eligible_weights = Vec::with_capacity(k);
        let mut eligible_ids = Vec::with_capacity(k);
        for (i, &w) in weights.iter().enumerate() {
            if counts[i] < max_per_motif {
                eligible_ids.push(i);
                eligible_weights.push(w);
            }
        }
        let cdf = normalized_cdf(&eligible_weights);
        let chosen = eligible_ids[rng.sample_cdf(&cdf)];
        block_motifs.push(chosen);
        counts[chosen] += 1;
    }
    arrange_no_adjacent_same(&mut block_motifs, rng);
    block_motifs
}

fn plan_block_specs_for_copies(
    cfg: &SimConfig,
    total_copies: f64,
    rng: &mut Rng,
) -> Vec<BlockSpec> {
    let k = cfg.motifs.len();
    if k == 1 && cfg.mode != LayoutMode::Pattern {
        let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
        return vec![BlockSpec {
            motif_id: 0,
            is_rc,
            target_copies: Some(total_copies),
            target_len: None,
        }];
    }

    match cfg.mode {
        LayoutMode::Pattern => cfg
            .pattern
            .iter()
            .map(|p| BlockSpec {
                motif_id: p.motif_id,
                is_rc: p.is_rc,
                target_copies: Some(p.copies),
                target_len: None,
            })
            .collect(),

        LayoutMode::Ordered => {
            let total_w: f64 = cfg.weights.iter().sum();
            let int_total = total_copies.floor() as usize;
            let frac_tail = total_copies - (int_total as f64);

            // Largest-remainder allocation of integer copies
            let raw: Vec<f64> = cfg
                .weights
                .iter()
                .map(|&w| (w / total_w) * (int_total as f64))
                .collect();
            let mut alloc: Vec<usize> = raw.iter().map(|&x| x.floor() as usize).collect();
            let mut rem = int_total.saturating_sub(alloc.iter().sum::<usize>());
            let mut order: Vec<usize> = (0..k).collect();
            order.sort_by(|&a, &b| {
                let fa = raw[a] - (alloc[a] as f64);
                let fb = raw[b] - (alloc[b] as f64);
                fb.partial_cmp(&fa).unwrap_or(std::cmp::Ordering::Equal)
            });
            for idx in order {
                if rem == 0 {
                    break;
                }
                alloc[idx] += 1;
                rem -= 1;
            }

            let mut specs = Vec::with_capacity(k);
            for (i, &c) in alloc.iter().enumerate() {
                let extra = if i + 1 == k { frac_tail } else { 0.0 };
                let copies = (c as f64) + extra;
                if copies > 0.0 {
                    let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
                    specs.push(BlockSpec {
                        motif_id: i,
                        is_rc,
                        target_copies: Some(copies),
                        target_len: None,
                    });
                }
            }
            specs
        }

        LayoutMode::Block => {
            let int_total = total_copies.floor() as usize;
            let frac_tail = total_copies - (int_total as f64);
            let min_c = cfg.min_block_copies;

            let n_blocks = match cfg.blocks {
                Some(b) => b.min(int_total.max(1)),
                None => {
                    let max_feasible = (int_total / min_c).max(1);
                    let lo = k.min(max_feasible);
                    let hi = (2 * k).min(max_feasible).max(lo);
                    if hi > lo {
                        lo + rng.gen_range_usize(hi - lo + 1)
                    } else {
                        lo
                    }
                }
            };

            let block_motifs = sample_block_motifs(k, n_blocks, &cfg.weights, rng);

            // Count occurrences per motif so Dirichlet alpha sum per motif is exact
            let mut motif_counts = vec![0usize; k];
            for &mid in &block_motifs {
                motif_counts[mid] += 1;
            }
            let total_w: f64 = cfg.weights.iter().sum();
            let conc = (n_blocks as f64).max(2.0);
            let alphas: Vec<f64> = block_motifs
                .iter()
                .map(|&mid| {
                    let w_norm = cfg.weights[mid] / total_w;
                    conc * w_norm / (motif_counts[mid] as f64)
                })
                .collect();
            let props = sample_dirichlet(&alphas, rng);

            let effective_min = if n_blocks * min_c <= int_total {
                min_c
            } else if n_blocks <= int_total {
                1
            } else {
                0
            };
            let surplus = int_total.saturating_sub(n_blocks * effective_min);
            let mut alloc = vec![effective_min; n_blocks];
            let mut rem = surplus;
            for i in 0..n_blocks {
                let add = if i + 1 == n_blocks {
                    rem
                } else {
                    ((props[i] * (surplus as f64)).floor() as usize).min(rem)
                };
                alloc[i] += add;
                rem = rem.saturating_sub(add);
            }

            let mut specs = Vec::with_capacity(n_blocks);
            for (i, (&mid, &c)) in block_motifs.iter().zip(alloc.iter()).enumerate() {
                let extra = if i + 1 == n_blocks { frac_tail } else { 0.0 };
                let copies = (c as f64) + extra;
                if copies > 0.0 {
                    let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
                    specs.push(BlockSpec {
                        motif_id: mid,
                        is_rc,
                        target_copies: Some(copies),
                        target_len: None,
                    });
                }
            }
            specs
        }

        LayoutMode::Hor | LayoutMode::Interleaved => unreachable!("handled directly"),
    }
}

fn plan_block_specs_for_length(
    cfg: &SimConfig,
    target_length: usize,
    rng: &mut Rng,
) -> Vec<BlockSpec> {
    let k = cfg.motifs.len();
    if k == 1 {
        let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
        return vec![BlockSpec {
            motif_id: 0,
            is_rc,
            target_copies: None,
            target_len: Some(target_length),
        }];
    }

    match cfg.mode {
        LayoutMode::Ordered => {
            let total_w: f64 = cfg.weights.iter().sum();
            let mut specs = Vec::with_capacity(k);
            let mut assigned = 0usize;
            for i in 0..k {
                let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
                let len_i = if i + 1 == k {
                    target_length.saturating_sub(assigned)
                } else {
                    let raw = ((cfg.weights[i] / total_w) * (target_length as f64)).round() as usize;
                    raw.min(target_length.saturating_sub(assigned))
                };
                assigned += len_i;
                if len_i > 0 {
                    specs.push(BlockSpec {
                        motif_id: i,
                        is_rc,
                        target_copies: None,
                        target_len: Some(len_i),
                    });
                }
            }
            specs
        }

        LayoutMode::Block => {
            let min_c = cfg.min_block_copies;
            let avg_motif_len: f64 =
                cfg.motifs.iter().map(|m| m.len() as f64).sum::<f64>() / (k as f64);
            let min_block_bp = ((min_c as f64) * avg_motif_len).ceil().max(1.0) as usize;
            let max_feasible = (target_length / min_block_bp).max(1);

            let n_blocks = match cfg.blocks {
                Some(b) => b.min(target_length.max(1)),
                None => {
                    let lo = k.min(max_feasible);
                    let hi = (2 * k).min(max_feasible).max(lo);
                    if hi > lo {
                        lo + rng.gen_range_usize(hi - lo + 1)
                    } else {
                        lo
                    }
                }
            };

            let block_motifs = sample_block_motifs(k, n_blocks, &cfg.weights, rng);

            let mut motif_counts = vec![0usize; k];
            for &mid in &block_motifs {
                motif_counts[mid] += 1;
            }
            let total_w: f64 = cfg.weights.iter().sum();
            let conc = (n_blocks as f64).max(2.0);
            let alphas: Vec<f64> = block_motifs
                .iter()
                .map(|&mid| {
                    let w_norm = cfg.weights[mid] / total_w;
                    conc * w_norm / (motif_counts[mid] as f64)
                })
                .collect();
            let props = sample_dirichlet(&alphas, rng);

            // Reserve minimum bp per block when budget permits so no motif is dropped
            let mins: Vec<usize> = block_motifs
                .iter()
                .map(|&mid| cfg.motifs[mid].len() * min_c)
                .collect();
            let sum_mins: usize = mins.iter().sum();
            let base_alloc: Vec<usize> = if sum_mins <= target_length {
                mins
            } else {
                let single_mins: Vec<usize> =
                    block_motifs.iter().map(|&mid| cfg.motifs[mid].len()).collect();
                if single_mins.iter().sum::<usize>() <= target_length {
                    single_mins
                } else {
                    vec![0usize; n_blocks]
                }
            };
            let surplus = target_length.saturating_sub(base_alloc.iter().sum::<usize>());
            let mut alloc = base_alloc;
            let mut rem = surplus;
            for i in 0..n_blocks {
                let add = if i + 1 == n_blocks {
                    rem
                } else {
                    ((props[i] * (surplus as f64)).floor() as usize).min(rem)
                };
                alloc[i] += add;
                rem = rem.saturating_sub(add);
            }

            let mut specs: Vec<BlockSpec> = Vec::with_capacity(n_blocks);
            for (&mid, &len_i) in block_motifs.iter().zip(alloc.iter()) {
                if len_i > 0 {
                    if let Some(last) = specs.last_mut() {
                        if last.motif_id == mid {
                            if let Some(prev_len) = last.target_len.as_mut() {
                                *prev_len += len_i;
                                continue;
                            }
                        }
                    }
                    let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
                    specs.push(BlockSpec {
                        motif_id: mid,
                        is_rc,
                        target_copies: None,
                        target_len: Some(len_i),
                    });
                }
            }
            specs
        }

        LayoutMode::Hor | LayoutMode::Interleaved | LayoutMode::Pattern => {
            unreachable!("handled directly")
        }
    }
}

// ---------------------------------------------------------------------------
// Single-sequence simulation
// ---------------------------------------------------------------------------

fn simulate_one_sequence(
    cfg: &SimConfig,
    motifs_rc: &[String],
    seq_idx: usize,
) -> SimSequence {
    let mut rng = Rng::for_sequence(cfg.seed, seq_idx);
    let chrom = if cfg.num_seqs == 1 {
        cfg.name_prefix.clone()
    } else {
        format!("{}_{}", cfg.name_prefix, seq_idx + 1)
    };

    // Determine target length / copy number for this sequence (supporting SD for population mode)
    let seq_target_length = cfg.length.map(|l| {
        if cfg.length_sd > 0.0 && cfg.num_seqs > 1 {
            ((l as f64) + cfg.length_sd * rng.next_normal())
                .round()
                .max(1.0) as usize
        } else {
            l
        }
    });
    let seq_target_copies = cfg.copy_number.map(|c| {
        if cfg.copy_sd > 0.0 && cfg.num_seqs > 1 {
            (c + cfg.copy_sd * rng.next_normal()).max(1.0)
        } else {
            c
        }
    });

    let mut seq_bytes = Vec::with_capacity(
        cfg.flank_left
            + cfg.flank_right
            + seq_target_length.unwrap_or(1024),
    );
    if cfg.flank_left > 0 {
        seq_bytes.extend_from_slice(&generate_flank(cfg.flank_left, cfg.flank_gc, &mut rng));
    }
    let tr_start = seq_bytes.len();

    let mut copies = Vec::new();
    let mut blocks = Vec::new();
    let mut stats = SimStats::default();

    // Helper closure to emit a copy and record metadata
    let push_copy = |outcome: CopyOutcome,
                     motif_id: usize,
                     is_rc: bool,
                     seq_bytes: &mut Vec<u8>,
                     copies: &mut Vec<SimCopy>,
                     stats: &mut SimStats| {
        if outcome.emitted.is_empty() {
            stats.n_empty_copies += 1;
            return;
        }
        let start = seq_bytes.len();
        let emitted_str = if cfg.collect_copies {
            // Safety: emitted contains only ASCII 'A', 'C', 'G', 'T'.
            unsafe { String::from_utf8_unchecked(outcome.emitted.clone()) }
        } else {
            String::new()
        };
        seq_bytes.extend_from_slice(&outcome.emitted);
        let end = seq_bytes.len();
        stats.n_copies += 1;
        if cfg.collect_copies {
            copies.push(SimCopy {
                start,
                end,
                motif_id,
                ref_motif: cfg.motifs[motif_id].clone(),
                orientation: if is_rc { "-".to_string() } else { "+".to_string() },
                sequence: emitted_str,
                cigar: outcome.cigar,
                n_sub: outcome.n_sub,
                n_ins: outcome.n_ins,
                n_del: outcome.n_del,
            });
        }
    };

    match cfg.mode {
        LayoutMode::Hor => {
            let k = cfg.motifs.len();
            let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
            // Reverse complement of (M0 M1 ... M_{k-1}) is (rc(M_{k-1}) ... rc(M1) rc(M0))
            let order: Vec<usize> = if is_rc {
                (0..k).rev().collect()
            } else {
                (0..k).collect()
            };
            let mut pending_del = 0usize;
            let mut step = 0usize;

            if let Some(target_len) = seq_target_length {
                let mut tr_emitted = 0usize;
                let max_iters = target_len.saturating_mul(1000).max(1_000_000);
                let mut iters = 0usize;
                while tr_emitted < target_len && iters < max_iters {
                    iters += 1;
                    let mid = order[step % k];
                    step += 1;
                    let tmpl = if is_rc {
                        motifs_rc[mid].as_bytes()
                    } else {
                        cfg.motifs[mid].as_bytes()
                    };
                    let b_start = seq_bytes.len();
                    let rem = target_len - tr_emitted;
                    let outcome = evolve_copy(
                        tmpl,
                        cfg,
                        &mut rng,
                        &mut pending_del,
                        Some(rem),
                        &mut stats,
                    );
                    let emitted_len = outcome.emitted.len();
                    let consumed_ref = outcome.consumed_ref;
                    push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    tr_emitted += emitted_len;
                    if emitted_len > 0 || consumed_ref > 0 {
                        append_or_merge_block(
                            &mut blocks,
                            b_start,
                            seq_bytes.len(),
                            mid,
                            &cfg.motifs[mid],
                            is_rc,
                            consumed_ref,
                        );
                    }
                }
            } else {
                let total_copies = seq_target_copies.unwrap();
                let full_copies = total_copies.floor() as usize;
                let frac = total_copies - (full_copies as f64);
                for _ in 0..full_copies {
                    let mid = order[step % k];
                    step += 1;
                    let tmpl = if is_rc {
                        motifs_rc[mid].as_bytes()
                    } else {
                        cfg.motifs[mid].as_bytes()
                    };
                    let b_start = seq_bytes.len();
                    let outcome =
                        evolve_copy(tmpl, cfg, &mut rng, &mut pending_del, None, &mut stats);
                    let emitted_len = outcome.emitted.len();
                    let consumed_ref = outcome.consumed_ref;
                    push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    if emitted_len > 0 || consumed_ref > 0 {
                        append_or_merge_block(
                            &mut blocks,
                            b_start,
                            seq_bytes.len(),
                            mid,
                            &cfg.motifs[mid],
                            is_rc,
                            consumed_ref,
                        );
                    }
                }
                if frac > 1e-9 {
                    let mid = order[step % k];
                    let tmpl_full = if is_rc {
                        motifs_rc[mid].as_bytes()
                    } else {
                        cfg.motifs[mid].as_bytes()
                    };
                    let partial_len = ((frac * (tmpl_full.len() as f64)).round() as usize)
                        .clamp(1, tmpl_full.len());
                    let b_start = seq_bytes.len();
                    let outcome = evolve_copy(
                        &tmpl_full[..partial_len],
                        cfg,
                        &mut rng,
                        &mut pending_del,
                        None,
                        &mut stats,
                    );
                    let emitted_len = outcome.emitted.len();
                    let consumed_ref = outcome.consumed_ref;
                    push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    if emitted_len > 0 || consumed_ref > 0 {
                        append_or_merge_block(
                            &mut blocks,
                            b_start,
                            seq_bytes.len(),
                            mid,
                            &cfg.motifs[mid],
                            is_rc,
                            consumed_ref,
                        );
                    }
                }
            }
        }

        LayoutMode::Interleaved => {
            let cdf = normalized_cdf(&cfg.weights);
            let mut pending_del = 0usize;

            if let Some(target_len) = seq_target_length {
                let mut tr_emitted = 0usize;
                let max_iters = target_len.saturating_mul(1000).max(1_000_000);
                let mut iters = 0usize;
                while tr_emitted < target_len && iters < max_iters {
                    iters += 1;
                    let mid = rng.sample_cdf(&cdf);
                    let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
                    let tmpl = if is_rc {
                        motifs_rc[mid].as_bytes()
                    } else {
                        cfg.motifs[mid].as_bytes()
                    };
                    let b_start = seq_bytes.len();
                    let rem = target_len - tr_emitted;
                    let outcome = evolve_copy(
                        tmpl,
                        cfg,
                        &mut rng,
                        &mut pending_del,
                        Some(rem),
                        &mut stats,
                    );
                    let emitted_len = outcome.emitted.len();
                    let consumed_ref = outcome.consumed_ref;
                    push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    tr_emitted += emitted_len;
                    if emitted_len > 0 || consumed_ref > 0 {
                        append_or_merge_block(
                            &mut blocks,
                            b_start,
                            seq_bytes.len(),
                            mid,
                            &cfg.motifs[mid],
                            is_rc,
                            consumed_ref,
                        );
                    }
                }
            } else {
                let total_copies = seq_target_copies.unwrap();
                let full_copies = total_copies.floor() as usize;
                let frac = total_copies - (full_copies as f64);
                for _ in 0..full_copies {
                    let mid = rng.sample_cdf(&cdf);
                    let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
                    let tmpl = if is_rc {
                        motifs_rc[mid].as_bytes()
                    } else {
                        cfg.motifs[mid].as_bytes()
                    };
                    let b_start = seq_bytes.len();
                    let outcome =
                        evolve_copy(tmpl, cfg, &mut rng, &mut pending_del, None, &mut stats);
                    let emitted_len = outcome.emitted.len();
                    let consumed_ref = outcome.consumed_ref;
                    push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    if emitted_len > 0 || consumed_ref > 0 {
                        append_or_merge_block(
                            &mut blocks,
                            b_start,
                            seq_bytes.len(),
                            mid,
                            &cfg.motifs[mid],
                            is_rc,
                            consumed_ref,
                        );
                    }
                }
                if frac > 1e-9 {
                    let mid = rng.sample_cdf(&cdf);
                    let is_rc = cfg.revcomp_prob > 0.0 && rng.next_f64() < cfg.revcomp_prob;
                    let tmpl_full = if is_rc {
                        motifs_rc[mid].as_bytes()
                    } else {
                        cfg.motifs[mid].as_bytes()
                    };
                    let partial_len = ((frac * (tmpl_full.len() as f64)).round() as usize)
                        .clamp(1, tmpl_full.len());
                    let b_start = seq_bytes.len();
                    let outcome = evolve_copy(
                        &tmpl_full[..partial_len],
                        cfg,
                        &mut rng,
                        &mut pending_del,
                        None,
                        &mut stats,
                    );
                    let emitted_len = outcome.emitted.len();
                    let consumed_ref = outcome.consumed_ref;
                    push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    if emitted_len > 0 || consumed_ref > 0 {
                        append_or_merge_block(
                            &mut blocks,
                            b_start,
                            seq_bytes.len(),
                            mid,
                            &cfg.motifs[mid],
                            is_rc,
                            consumed_ref,
                        );
                    }
                }
            }
        }

        LayoutMode::Block | LayoutMode::Ordered | LayoutMode::Pattern => {
            let specs = if let Some(target_len) = seq_target_length {
                plan_block_specs_for_length(cfg, target_len, &mut rng)
            } else {
                plan_block_specs_for_copies(cfg, seq_target_copies.unwrap_or(0.0), &mut rng)
            };

            let n_specs = specs.len();
            let mut tr_emitted_total = 0usize;

            for (bi, spec) in specs.into_iter().enumerate() {
                let mid = spec.motif_id;
                let is_rc = spec.is_rc;
                let tmpl = if is_rc {
                    motifs_rc[mid].as_bytes()
                } else {
                    cfg.motifs[mid].as_bytes()
                };
                let m = tmpl.len();
                let b_start = seq_bytes.len();
                let mut block_ref_len = 0usize;
                let mut pending_del = 0usize;

                if let Some(total_target_len) = seq_target_length {
                    if tr_emitted_total >= total_target_len {
                        break;
                    }
                    let is_last_block = bi + 1 == n_specs;
                    if is_last_block {
                        // Stream until exact total_target_len is reached
                        let max_iters = total_target_len.saturating_mul(1000).max(1_000_000);
                        let mut iters = 0usize;
                        while tr_emitted_total < total_target_len && iters < max_iters {
                            iters += 1;
                            let rem = total_target_len - tr_emitted_total;
                            let outcome = evolve_copy(
                                tmpl,
                                cfg,
                                &mut rng,
                                &mut pending_del,
                                Some(rem),
                                &mut stats,
                            );
                            let emitted_len = outcome.emitted.len();
                            block_ref_len += outcome.consumed_ref;
                            push_copy(
                                outcome,
                                mid,
                                is_rc,
                                &mut seq_bytes,
                                &mut copies,
                                &mut stats,
                            );
                            tr_emitted_total += emitted_len;
                        }
                    } else {
                        // Non-final block: align to integer motif copies (no mid-motif cut!)
                        let block_target_len = spec.target_len.unwrap_or(0);
                        let rem_budget = total_target_len - tr_emitted_total;
                        let target_for_block = block_target_len.min(rem_budget);
                        let mut block_emitted = 0usize;
                        let max_iters = target_for_block.saturating_mul(1000).max(100_000);
                        let mut iters = 0usize;
                        while block_emitted < target_for_block
                            && tr_emitted_total < total_target_len
                            && iters < max_iters
                        {
                            iters += 1;
                            // Stop before starting a copy that would overshoot more than half a motif,
                            // unless this block hasn't emitted any base yet.
                            let rem_block = target_for_block - block_emitted;
                            if block_emitted > 0 && rem_block * 2 < m {
                                break;
                            }
                            let rem_total = total_target_len - tr_emitted_total;
                            let outcome = evolve_copy(
                                tmpl,
                                cfg,
                                &mut rng,
                                &mut pending_del,
                                Some(rem_total),
                                &mut stats,
                            );
                            let emitted_len = outcome.emitted.len();
                            block_ref_len += outcome.consumed_ref;
                            push_copy(
                                outcome,
                                mid,
                                is_rc,
                                &mut seq_bytes,
                                &mut copies,
                                &mut stats,
                            );
                            block_emitted += emitted_len;
                            tr_emitted_total += emitted_len;
                        }
                    }
                } else {
                    // Copy-number or pattern mode
                    let target_c = spec.target_copies.unwrap_or(0.0);
                    let full_copies = target_c.floor() as usize;
                    let frac = target_c - (full_copies as f64);
                    for _ in 0..full_copies {
                        let outcome =
                            evolve_copy(tmpl, cfg, &mut rng, &mut pending_del, None, &mut stats);
                        block_ref_len += outcome.consumed_ref;
                        push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    }
                    if frac > 1e-9 {
                        let partial_len =
                            ((frac * (m as f64)).round() as usize).clamp(1, m);
                        let outcome = evolve_copy(
                            &tmpl[..partial_len],
                            cfg,
                            &mut rng,
                            &mut pending_del,
                            None,
                            &mut stats,
                        );
                        block_ref_len += outcome.consumed_ref;
                        push_copy(outcome, mid, is_rc, &mut seq_bytes, &mut copies, &mut stats);
                    }
                }

                let b_end = seq_bytes.len();
                if b_end > b_start {
                    blocks.push(SimBlock {
                        start: b_start,
                        end: b_end,
                        motif_id: mid,
                        motif: cfg.motifs[mid].clone(),
                        orientation: if is_rc { "-".to_string() } else { "+".to_string() },
                        copy_number: (block_ref_len as f64) / (m as f64),
                        ref_length: block_ref_len,
                        actual_length: b_end - b_start,
                    });
                }
            }
        }
    }

    let tr_end = seq_bytes.len();
    if cfg.flank_right > 0 {
        seq_bytes.extend_from_slice(&generate_flank(cfg.flank_right, cfg.flank_gc, &mut rng));
    }

    stats.tr_length = tr_end - tr_start;
    stats.total_length = seq_bytes.len();

    // Safety: all bytes pushed are ASCII 'A', 'C', 'G', 'T'.
    let sequence = unsafe { String::from_utf8_unchecked(seq_bytes) };

    SimSequence {
        chrom,
        sequence,
        tr_start,
        tr_end,
        blocks,
        copies,
        stats,
    }
}

fn append_or_merge_block(
    blocks: &mut Vec<SimBlock>,
    start: usize,
    end: usize,
    motif_id: usize,
    motif: &str,
    is_rc: bool,
    consumed_ref: usize,
) {
    let orient = if is_rc { "-" } else { "+" };
    let m = motif.len() as f64;
    if let Some(last) = blocks.last_mut() {
        if last.motif_id == motif_id && last.orientation == orient && last.end == start {
            last.end = end;
            last.ref_length += consumed_ref;
            last.actual_length = last.end - last.start;
            last.copy_number = (last.ref_length as f64) / m;
            return;
        }
    }
    blocks.push(SimBlock {
        start,
        end,
        motif_id,
        motif: motif.to_string(),
        orientation: orient.to_string(),
        copy_number: (consumed_ref as f64) / m,
        ref_length: consumed_ref,
        actual_length: end - start,
    });
}

// ---------------------------------------------------------------------------
// Public entry points (in-memory & direct buffered file export)
// ---------------------------------------------------------------------------

pub fn simulate_tr_rs(cfg: &SimConfig) -> Result<SimResult, String> {
    cfg.validate()?;
    let motifs_rc: Vec<String> = cfg.motifs.iter().map(|m| reverse_complement(m)).collect();

    let sequences: Vec<SimSequence> = if cfg.threads > 1 && cfg.num_seqs > 1 {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(cfg.threads)
            .build()
            .map_err(|e| format!("Failed to build Rayon thread pool: {}", e))?;
        pool.install(|| {
            (0..cfg.num_seqs)
                .into_par_iter()
                .map(|i| simulate_one_sequence(cfg, &motifs_rc, i))
                .collect()
        })
    } else {
        (0..cfg.num_seqs)
            .map(|i| simulate_one_sequence(cfg, &motifs_rc, i))
            .collect()
    };

    let mut total_stats = SimStats::default();
    for s in &sequences {
        total_stats.add_assign(&s.stats);
    }
    Ok(SimResult {
        sequences,
        stats: total_stats,
    })
}

/// Simulate and stream directly to `<prefix>.fa`, `<prefix>.anno.tsv`,
/// `<prefix>.anno_woMut.tsv`, and `<prefix>.bed` via buffered Rust I/O.
pub fn simulate_tr_to_files_rs(
    cfg: &SimConfig,
    prefix: &str,
    one_based: bool,
    skip_anno: bool,
) -> Result<SimStats, String> {
    let mut run_cfg = cfg.clone();
    run_cfg.collect_copies = !skip_anno;
    let res = simulate_tr_rs(&run_cfg)?;

    let prefix_path = Path::new(prefix);
    if let Some(parent) = prefix_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create output directory {:?}: {}", parent, e))?;
        }
    }

    // 1. FASTA (60 bp wrapped)
    let fa_path = format!("{}.fa", prefix);
    let mut fa = BufWriter::with_capacity(
        256 * 1024,
        File::create(&fa_path)
            .map_err(|e| format!("Failed to create {}: {}", fa_path, e))?,
    );
    for seq in &res.sequences {
        writeln!(fa, ">{}", seq.chrom)
            .map_err(|e| format!("Failed writing {}: {}", fa_path, e))?;
        let bytes = seq.sequence.as_bytes();
        for chunk in bytes.chunks(60) {
            fa.write_all(chunk)
                .map_err(|e| format!("Failed writing {}: {}", fa_path, e))?;
            fa.write_all(b"\n")
                .map_err(|e| format!("Failed writing {}: {}", fa_path, e))?;
        }
    }
    fa.flush()
        .map_err(|e| format!("Failed flushing {}: {}", fa_path, e))?;

    if !skip_anno {
        let start_offset = usize::from(one_based);

        // 2. Per-copy ground truth: <prefix>.anno.tsv
        let anno_path = format!("{}.anno.tsv", prefix);
        let mut anno = BufWriter::with_capacity(
            512 * 1024,
            File::create(&anno_path)
                .map_err(|e| format!("Failed to create {}: {}", anno_path, e))?,
        );
        writeln!(
            anno,
            "chrom\tstart\tend\tmotif_id\tref_motif\torientation\tsequence\tcigar\tn_sub\tn_ins\tn_del"
        )
        .map_err(|e| format!("Failed writing {}: {}", anno_path, e))?;
        for seq in &res.sequences {
            for c in &seq.copies {
                writeln!(
                    anno,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                    seq.chrom,
                    c.start + start_offset,
                    c.end,
                    c.motif_id,
                    c.ref_motif,
                    c.orientation,
                    c.sequence,
                    c.cigar,
                    c.n_sub,
                    c.n_ins,
                    c.n_del
                )
                .map_err(|e| format!("Failed writing {}: {}", anno_path, e))?;
            }
        }
        anno.flush()
            .map_err(|e| format!("Failed flushing {}: {}", anno_path, e))?;

        // 3. Per-block ground truth: <prefix>.anno_woMut.tsv
        let womut_path = format!("{}.anno_woMut.tsv", prefix);
        let mut womut = BufWriter::with_capacity(
            128 * 1024,
            File::create(&womut_path)
                .map_err(|e| format!("Failed to create {}: {}", womut_path, e))?,
        );
        writeln!(
            womut,
            "chrom\tstart\tend\tmotif_id\tmotif\torientation\tcopyNumber\tref_length\tactual_length"
        )
        .map_err(|e| format!("Failed writing {}: {}", womut_path, e))?;
        for seq in &res.sequences {
            for b in &seq.blocks {
                let out_start = if b.actual_length > 0 {
                    b.start + start_offset
                } else {
                    b.start
                };
                writeln!(
                    womut,
                    "{}\t{}\t{}\t{}\t{}\t{}\t{:.6}\t{}\t{}",
                    seq.chrom,
                    out_start,
                    b.end,
                    b.motif_id,
                    b.motif,
                    b.orientation,
                    b.copy_number,
                    b.ref_length,
                    b.actual_length
                )
                .map_err(|e| format!("Failed writing {}: {}", womut_path, e))?;
            }
        }
        womut
            .flush()
            .map_err(|e| format!("Failed flushing {}: {}", womut_path, e))?;

        // 4. BED6 TR locus file (always 0-based half-open per BED specification)
        let bed_path = format!("{}.bed", prefix);
        let mut bed = BufWriter::with_capacity(
            64 * 1024,
            File::create(&bed_path)
                .map_err(|e| format!("Failed to create {}: {}", bed_path, e))?,
        );
        for seq in &res.sequences {
            if seq.tr_end <= seq.tr_start {
                continue;
            }
            let total_copies: f64 = seq.blocks.iter().map(|b| b.copy_number).sum();
            let score = (total_copies.round() as usize).min(1000);
            let strand = if seq.blocks.iter().all(|b| b.orientation == "-") {
                "-"
            } else {
                "+"
            };
            let label = if cfg.motifs.len() == 1 {
                cfg.motifs[0].clone()
            } else {
                cfg.motifs.join(",")
            };
            writeln!(
                bed,
                "{}\t{}\t{}\t{}\t{}\t{}",
                seq.chrom, seq.tr_start, seq.tr_end, label, score, strand
            )
            .map_err(|e| format!("Failed writing {}: {}", bed_path, e))?;
        }
        bed.flush()
            .map_err(|e| format!("Failed flushing {}: {}", bed_path, e))?;
    }

    Ok(res.stats)
}

// ---------------------------------------------------------------------------
// Rust unit & statistical tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn base_cfg(motifs: Vec<&str>) -> SimConfig {
        let n = motifs.len();
        SimConfig {
            motifs: motifs.into_iter().map(String::from).collect(),
            length: Some(1000),
            copy_number: None,
            mode: LayoutMode::Block,
            weights: vec![1.0; n],
            blocks: None,
            min_block_copies: 2,
            pattern: vec![],
            sub_rate: 0.0,
            ins_rate: 0.0,
            del_rate: 0.0,
            indel_ext_prob: 0.0,
            max_indel_len: None,
            ts_tv: 0.5,
            keep_nonempty_copy: false,
            revcomp_prob: 0.0,
            num_seqs: 1,
            length_sd: 0.0,
            copy_sd: 0.0,
            flank_left: 0,
            flank_right: 0,
            flank_gc: 0.5,
            seed: 42,
            name_prefix: "sim".to_string(),
            threads: 1,
            collect_copies: true,
        }
    }

    fn parse_cigar_counts(cigar: &str) -> (usize, usize, usize, usize) {
        let mut eq = 0usize;
        let mut x = 0usize;
        let mut ins = 0usize;
        let mut del = 0usize;
        let mut num = 0usize;
        for b in cigar.bytes() {
            if b.is_ascii_digit() {
                num = num * 10 + (b - b'0') as usize;
            } else {
                match b {
                    b'=' => eq += num,
                    b'X' => x += num,
                    b'I' => ins += num,
                    b'D' => del += num,
                    other => panic!("unexpected CIGAR op: {}", other as char),
                }
                num = 0;
            }
        }
        (eq, x, ins, del)
    }

    #[test]
    fn test_exact_length_and_cigar_invariants() {
        let mut cfg = base_cfg(vec!["ACGTAC"]);
        cfg.length = Some(10_000);
        cfg.sub_rate = 0.05;
        cfg.ins_rate = 0.02;
        cfg.del_rate = 0.02;
        cfg.indel_ext_prob = 0.5;
        cfg.flank_left = 100;
        cfg.flank_right = 150;

        let res = simulate_tr_rs(&cfg).unwrap();
        let seq = &res.sequences[0];
        assert_eq!(seq.tr_start, 100);
        assert_eq!(seq.tr_end, 10_100);
        assert_eq!(seq.sequence.len(), 10_250);

        for c in &seq.copies {
            assert_eq!(&seq.sequence[c.start..c.end], c.sequence.as_str());
            let (eq, x, ins, del) = parse_cigar_counts(&c.cigar);
            assert_eq!(eq + x + ins, c.sequence.len());
            assert_eq!(x, c.n_sub);
            assert_eq!(ins, c.n_ins);
            assert_eq!(del, c.n_del);
            assert!(eq + x + del <= c.ref_motif.len());
        }
    }

    #[test]
    fn test_renewal_rates_and_geometric_indel_lengths() {
        let mut cfg = base_cfg(vec!["ACGTACGTACGT"]);
        cfg.length = None;
        cfg.copy_number = Some(50_000.0); // 600,000 reference bases
        cfg.sub_rate = 0.04;
        cfg.ins_rate = 0.01;
        cfg.del_rate = 0.01;
        cfg.indel_ext_prob = 0.5; // mean = 2.0
        cfg.ts_tv = 2.0; // literal Ts / Tv = 2.0 => Ts fraction = 2/3
        cfg.collect_copies = false;

        let res = simulate_tr_rs(&cfg).unwrap();
        let st = &res.stats;
        let mu = 1.0 / (1.0 - cfg.indel_ext_prob);
        let denom = 1.0 + cfg.del_rate * (mu - 1.0);
        let exp_sub = cfg.sub_rate / denom;
        let exp_ins = cfg.ins_rate * mu / denom;
        let exp_del = cfg.del_rate * mu / denom;

        let obs_sub = st.n_sub as f64 / st.n_ref_bases as f64;
        let obs_ins = st.n_ins_bases as f64 / st.n_ref_bases as f64;
        let obs_del = st.n_del_bases as f64 / st.n_ref_bases as f64;
        let mean_ins_len = st.n_ins_bases as f64 / st.n_ins_events as f64;
        let mean_del_len = st.n_del_bases as f64 / st.n_del_events as f64;
        let obs_ts_frac = st.n_ts as f64 / st.n_sub as f64;

        assert!((obs_sub - exp_sub).abs() < 0.002, "obs_sub={} exp={}", obs_sub, exp_sub);
        assert!((obs_ins - exp_ins).abs() < 0.002, "obs_ins={} exp={}", obs_ins, exp_ins);
        assert!((obs_del - exp_del).abs() < 0.002, "obs_del={} exp={}", obs_del, exp_del);
        assert!((mean_ins_len - 2.0).abs() < 0.08, "mean_ins_len={}", mean_ins_len);
        assert!((mean_del_len - 2.0).abs() < 0.08, "mean_del_len={}", mean_del_len);
        assert!((obs_ts_frac - (2.0 / 3.0)).abs() < 0.02, "obs_ts_frac={}", obs_ts_frac);
    }

    #[test]
    fn test_homopolymer_1bp_unbiased_deletions() {
        let mut cfg = base_cfg(vec!["A"]);
        cfg.length = None;
        cfg.copy_number = Some(100_000.0);
        cfg.ins_rate = 0.05;
        cfg.del_rate = 0.05;
        cfg.indel_ext_prob = 0.5;
        cfg.collect_copies = false;

        let res = simulate_tr_rs(&cfg).unwrap();
        let st = &res.stats;
        // Length must stay balanced (~100,000) and mean del len ~2.0 even for 1bp motif!
        assert!(
            (st.tr_length as f64 - 100_000.0).abs() < 2000.0,
            "1bp homopolymer drifted: len={}",
            st.tr_length
        );
        let mean_del_len = st.n_del_bases as f64 / st.n_del_events as f64;
        assert!(
            (mean_del_len - 2.0).abs() < 0.1,
            "1bp mean_del_len={}",
            mean_del_len
        );
    }

    #[test]
    fn test_thread_determinism() {
        let mut cfg = base_cfg(vec!["GGC", "GGT", "GGA"]);
        cfg.length = Some(2000);
        cfg.sub_rate = 0.04;
        cfg.ins_rate = 0.01;
        cfg.del_rate = 0.01;
        cfg.num_seqs = 16;
        cfg.threads = 1;
        let r1 = simulate_tr_rs(&cfg).unwrap();

        cfg.threads = 4;
        let r4 = simulate_tr_rs(&cfg).unwrap();

        assert_eq!(r1.sequences.len(), r4.sequences.len());
        for (a, b) in r1.sequences.iter().zip(r4.sequences.iter()) {
            assert_eq!(a.chrom, b.chrom);
            assert_eq!(a.sequence, b.sequence);
            assert_eq!(a.copies.len(), b.copies.len());
        }
    }
}
