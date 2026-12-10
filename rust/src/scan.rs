//! VAMPIRE v2 complete in-memory parallel genome scan pipeline.
//! Zero intermediate TSVs: Rayon window seeding -> contig stitching ->
//! two-phase consensus-first refinement -> X-drop border extension ->
//! linear-space checkpointed alignment -> contig NMS & secondary reporting.

use std::cmp::{Ordering, Reverse};
use std::collections::{HashMap, VecDeque};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use rayon::ThreadPoolBuilder;
use rayon::prelude::*;

use crate::cuda::NUM_GPU_LANES;
use crate::dp::{
    adaptive_band_width, compute_alignment_metrics, compute_copy_number_from_ops,
    compute_nt_composition_and_entropy, cyclic_dp_align_checkpointed_banded,
    cyclic_dp_forward_2row, extend_border_xdrop, extend_border_xdrop_resume,
    extend_border_xdrop_rev, ops_to_cigar, patch_contained_ops, refine_motif_cyclic_opts,
    slice_alignment_ops_no_cigar, slice_ops_seq_range, splice_overlapping_ops,
    split_copy1_and_tail_score, trim_negative_flanks_from_ops, AlignmentResult,
    ExtendPrefixOutcome, ExtendResult, ExtendSuspendedState, ScoringParams,
};
use crate::seed::{
    merge_compatible_regions, reset_stage1_prof, scan_window_batch_with_stats_gpu,
    scan_window_batch_with_stats_profiled_gpu, scan_window_candidates_with_stats_gpu,
    scan_window_candidates_with_stats_profiled_gpu, RawRegion, S1_PROF_GAPPED_NS,
    S1_PROF_HARM_NS, S1_PROF_RECUR_NS,
};
use crate::seq::{
    booth_canonicalize, decode_seq_bytes, encode_seq_bytes, is_periodic_seq, reverse_complement,
};

static ADV_PROF_ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static ADV_PROF_SMALL_P_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADV_PROF_CPU_P3_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADV_PROF_FIN_P3_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static ADV_PROF_REFILL_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[inline]
fn adv_prof_time<R>(counter: &std::sync::atomic::AtomicU64, f: impl FnOnce() -> R) -> R {
    if ADV_PROF_ENABLED.load(std::sync::atomic::Ordering::Relaxed) {
        let t0 = Instant::now();
        let r = f();
        counter.fetch_add(
            t0.elapsed().as_nanos() as u64,
            std::sync::atomic::Ordering::Relaxed,
        );
        r
    } else {
        f()
    }
}

#[derive(Clone, Debug)]
pub struct ScanConfig {
    pub ksizes: Vec<usize>,
    pub max_period: usize,
    pub rolling_win_size: usize,
    pub min_smoothness: i32,
    pub seq_win_size: usize,
    pub seq_ovlp_size: usize,
    pub scoring: ScoringParams,
    pub min_score: i32,
    pub min_copy: f64,
    pub secondary: f64,
    pub skip_cigar: bool,
    pub threads: usize,
    pub collect_stats: bool,
    pub gpu: bool,
    pub gpu_strict: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct ScanHit {
    pub chrom: String,
    pub start: usize, // 1-based inclusive
    pub end: usize,   // 1-based inclusive
    pub period: usize,
    pub copy_number: f64,
    pub consensus_size: usize,
    pub percent_matches: i32,
    pub percent_indels: i32,
    pub score: i32,
    pub nt_counts: [i32; 4], // A, C, G, T percentages summing to 100
    pub entropy: f64,
    pub motif: String,
    pub sequence: String,
    pub cigar: String,
}

#[derive(Clone, Debug, Default)]
pub struct ScanStats {
    pub n_raw_trs: usize,
    pub n_polished_trs: usize,
    pub smoothness_histograms: Vec<(usize, Vec<u64>)>,
}

#[derive(Clone, Debug)]
struct LocusCluster {
    contig_idx: usize,
    start: usize, // 0-based inclusive
    end: usize,   // 0-based inclusive
    periods: Vec<usize>,
}

#[derive(Clone, Debug)]
struct InternalHit {
    contig_idx: usize,
    start: usize, // 0-based inclusive
    end: usize,   // 0-based inclusive
    period: usize,
    copy_number: f64,
    consensus_size: usize,
    percent_matches: i32,
    percent_indels: i32,
    score: i32,
    tail_score: i32,
    nt_counts: [i32; 4],
    entropy: f64,
    has_higher_order_structure: bool,
    motif: String,
    sequence: String,
    cigar: String,
}

fn same_period_bucket(a: usize, b: usize) -> bool {
    let min_p = a.min(b);
    if min_p < 10 {
        a == b
    } else if min_p < 20 {
        a.abs_diff(b) <= 1
    } else {
        a.abs_diff(b) <= (min_p / 15).max(1)
    }
}

/// Group overlapping merged regions that cover roughly the same locus (`>= 50%` of both spans,
/// or compatible periods) without letting a long macro-span bridge multiple short arrays into
/// one fused cluster.
fn group_overlapping_clusters(contig_idx: usize, mut rgns: Vec<RawRegion>) -> Vec<LocusCluster> {
    if rgns.is_empty() {
        return Vec::new();
    }
    rgns.sort_by_key(|r| (r.start, r.end));

    // Bucket ±indel periods and preserve top 6 global buckets plus stratified per-ksize
    // top-1 rescues so short fundamental periods are not crowded out by composite lags.
    struct Accum {
        start: usize,
        end: usize,
        items: Vec<(usize, usize, usize, i32)>, // (ksize, period, support_len, smoothness)
        unique_periods: Vec<usize>,
    }

    let mut groups: Vec<Accum> = Vec::new();
    let mut active: Vec<usize> = Vec::new();
    for r in rgns {
        let r_len = r.end - r.start + 1;
        active.retain(|&gi| groups[gi].end >= r.start);
        let mut assigned = false;
        for &gi in active.iter().rev() {
            let g = &mut groups[gi];
            let ov = overlap_len(g.start, g.end, r.start, r.end);
            let g_len = g.end - g.start + 1;
            let same_locus = ov * 2 >= g_len.max(r_len);
            let compatible_period = g
                .unique_periods
                .iter()
                .any(|&gp| gp.abs_diff(r.period) <= (gp.min(r.period) / 5).max(2));
            if same_locus || (ov > 0 && compatible_period) {
                g.end = g.end.max(r.end);
                g.items.push((r.ksize, r.period, r.support_len, r.smoothness));
                if !g.unique_periods.contains(&r.period) {
                    g.unique_periods.push(r.period);
                }
                assigned = true;
                break;
            }
        }
        if !assigned {
            let idx = groups.len();
            groups.push(Accum {
                start: r.start,
                end: r.end,
                items: vec![(r.ksize, r.period, r.support_len, r.smoothness)],
                unique_periods: vec![r.period],
            });
            active.push(idx);
        }
    }

    groups
        .into_iter()
        .map(|g| {
            // Sum support across all k-mer scales per exact integer period, and also track
            // per-ksize support so divergent fundamental periods found at small k are preserved.
            let mut per_period: HashMap<usize, (usize, i32)> = HashMap::new();
            let mut per_ksize: HashMap<usize, HashMap<usize, (usize, i32)>> = HashMap::new();
            for (k, p, sup, sm) in g.items {
                if p == 0 {
                    continue;
                }
                let entry = per_period.entry(p).or_insert((0, 0));
                entry.0 += sup;
                entry.1 = entry.1.max(sm);

                let k_entry = per_ksize
                    .entry(k)
                    .or_default()
                    .entry(p)
                    .or_insert((0, 0));
                k_entry.0 += sup;
                k_entry.1 = k_entry.1.max(sm);
            }
            let mut ranked: Vec<(usize, usize, i32)> = per_period
                .into_iter()
                .map(|(p, (sup, sm))| (p, sup, sm))
                .collect();
            ranked.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });

            // Collapse ±indel jitters into the highest-support representative period per bucket.
            let mut dedup_buckets: Vec<(usize, usize, i32)> = Vec::new();
            for (p, sup, sm) in ranked {
                if let Some(bucket) = dedup_buckets
                    .iter_mut()
                    .find(|b| same_period_bucket(b.0, p))
                {
                    bucket.1 += sup;
                    bucket.2 = bucket.2.max(sm);
                } else {
                    dedup_buckets.push((p, sup, sm));
                }
            }
            dedup_buckets.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });

            let mut periods: Vec<usize> =
                dedup_buckets.iter().take(6).map(|&(p, _, _)| p).collect();
            let top_bucket_sup = dedup_buckets.first().map(|x| x.1).unwrap_or(0);

            // Stratified per-ksize top-1 rescue without hardcoding period lengths.
            let mut ks: Vec<usize> = per_ksize.keys().copied().collect();
            ks.sort_unstable();
            let mut rescues: Vec<(usize, usize, i32)> = Vec::new();
            for k in ks {
                if let Some(k_map) = per_ksize.get(&k) {
                    let mut k_ranked: Vec<(usize, usize, i32)> = k_map
                        .iter()
                        .map(|(&p, &(sup, sm))| (p, sup, sm))
                        .collect();
                    k_ranked.sort_by(|a, b| {
                        b.1.cmp(&a.1)
                            .then_with(|| b.2.cmp(&a.2))
                            .then_with(|| a.0.cmp(&b.0))
                    });
                    if let Some(&(p_k, sup_k, sm_k)) = k_ranked.first() {
                        if sup_k >= 20 && sup_k.saturating_mul(20) >= top_bucket_sup {
                            rescues.push((p_k, sup_k, sm_k));
                        }
                    }
                }
            }
            rescues.sort_by(|a, b| {
                b.1.cmp(&a.1)
                    .then_with(|| b.2.cmp(&a.2))
                    .then_with(|| a.0.cmp(&b.0))
            });
            for (p_k, _, _) in rescues {
                if !periods.iter().any(|&sp| same_period_bucket(sp, p_k)) {
                    periods.push(p_k);
                }
            }

            LocusCluster {
                contig_idx,
                start: g.start,
                end: g.end,
                periods,
            }
        })
        .collect()
}

/// Expand candidate period list with sub-harmonics (p/2, p/3) and, when secondary < 1.0,
/// harmonic multiples (2*p, 3*p) so competing/secondary readings are evaluated directly.
fn build_candidate_periods(
    base_periods: &[usize],
    cluster_span: usize,
    cfg: &ScanConfig,
) -> Vec<(usize, bool)> {
    // Pair of (period, allow_period_folding)
    let mut cands: Vec<(usize, bool)> = Vec::new();
    let allow_fold = cfg.secondary >= 1.0;

    let mut push_unique = |p: usize, fold: bool| {
        if p == 0 || p > cfg.max_period {
            return;
        }
        if !cands.iter().any(|&(ep, ef)| ep == p && ef == fold) {
            cands.push((p, fold));
        }
    };

    for &p in base_periods {
        push_unique(p, allow_fold);
    }

    // Probe sub-harmonics for top 2 periods (in case seeding latched onto dimer/trimer).
    for &p in base_periods.iter().take(2) {
        if p >= 2 && p % 2 == 0 {
            push_unique(p / 2, true);
        }
        if p >= 3 && p % 3 == 0 {
            push_unique(p / 3, true);
        }
    }

    // Probe harmonic multiples when secondary < 1.0 so score-based harmonics can be emitted.
    if cfg.secondary < 1.0 {
        for &p in base_periods.iter().take(2) {
            if 2 * p <= cfg.max_period && cluster_span >= 3 * p {
                push_unique(2 * p, false);
            }
            if 3 * p <= cfg.max_period && cluster_span >= 4 * p {
                push_unique(3 * p, false);
            }
        }
    } else {
        // Test short fundamental candidates (p <= 40) before composite/long lags while keeping
        // relative support order within each group, so high-identity short arrays prune composite work.
        let mut short_cands: Vec<(usize, bool)> = Vec::with_capacity(cands.len());
        let mut long_cands: Vec<(usize, bool)> = Vec::with_capacity(cands.len());
        for cand in cands.drain(..) {
            if cand.0 <= 40 {
                short_cands.push(cand);
            } else {
                long_cands.push(cand);
            }
        }
        cands.extend(short_cands);
        cands.extend(long_cands);
    }

    cands
}

/// Encode the 6-mer starting at `pos` into a 12-bit integer `[0..4096)`,
/// returning `None` if out of bounds or containing ambiguous (`!(0..=3)`) bases.
#[inline]
fn kmer6_code(encoded: &[i8], pos: usize) -> Option<usize> {
    let slice = encoded.get(pos..pos + 6)?;
    let mut code = 0usize;
    for &b in slice {
        if !(0..=3).contains(&b) {
            return None;
        }
        code = (code << 2) | (b as usize);
    }
    Some(code)
}

/// O(p + req_tail) sliding-window 6-mer spatial-coverage pre-filter for long-period
/// candidates with short seed spans. Rejects isolated interspersed homologous boxes
/// (e.g. Alu/LINE fragments sharing 30-80 bp separated by a non-repetitive spacer)
/// before entering consensus refinement or X-drop alignment.
fn has_tandem_lag_continuity(
    encoded: &[i8],
    span_start: usize,
    span_end_excl: usize,
    p: usize,
    req_tail: usize,
) -> bool {
    let n = encoded.len();
    let delta = (p / 12).clamp(10, 32);
    let w_start = span_start
        .saturating_sub(req_tail)
        .max(p.saturating_sub(delta));
    let w_end = (span_end_excl + req_tail).min(n);
    if w_end <= w_start + 6 {
        return false;
    }

    let n_total_bins = (w_end - w_start) / 20;
    if n_total_bins < 4 {
        return true;
    }
    let mut bin_hits = vec![0u16; n_total_bins];
    let mut counts = [0u16; 4096];
    let mut cur_l = w_start.saturating_sub(p + delta);
    let mut cur_r = cur_l;

    let i_end = w_end.saturating_sub(5);
    for i in w_start..i_end {
        let target_l = i.saturating_sub(p + delta);
        let target_r = (i + delta + 1)
            .saturating_sub(p)
            .min(i.saturating_sub(6))
            .min(n.saturating_sub(5));

        while cur_r < target_r {
            if let Some(code) = kmer6_code(encoded, cur_r) {
                counts[code] = counts[code].saturating_add(1);
            }
            cur_r += 1;
        }
        let clamp_l = target_l.min(cur_r);
        while cur_l < clamp_l {
            if let Some(code) = kmer6_code(encoded, cur_l) {
                counts[code] = counts[code].saturating_sub(1);
            }
            cur_l += 1;
        }

        if let Some(code) = kmer6_code(encoded, i) {
            if counts[code] > 0 {
                let bin_idx = (i - w_start) / 20;
                if bin_idx < n_total_bins {
                    bin_hits[bin_idx] = bin_hits[bin_idx].saturating_add(1);
                }
            }
        }
    }

    let win_bins = (req_tail / 20).max(4).min(n_total_bins);
    let q = (win_bins / 3).max(2).min(win_bins / 2);
    let mut active = 0usize;
    for &h in &bin_hits[..win_bins] {
        if h >= 2 {
            active += 1;
        }
    }
    let mut left_active = 0usize;
    for &h in &bin_hits[..q] {
        if h >= 2 {
            left_active += 1;
        }
    }
    let mut right_active = 0usize;
    for &h in &bin_hits[(win_bins - q)..win_bins] {
        if h >= 2 {
            right_active += 1;
        }
    }
    if active * 10 >= win_bins * 3 && left_active >= 1 && right_active >= 1 {
        return true;
    }
    for b in win_bins..n_total_bins {
        let b0 = b - win_bins + 1;
        if bin_hits[b] >= 2 {
            active += 1;
            right_active += 1;
        }
        if bin_hits[b0 - 1] >= 2 {
            active -= 1;
            left_active -= 1;
        }
        if bin_hits[b0 + q - 1] >= 2 {
            left_active += 1;
        }
        if bin_hits[b0 + win_bins - q - 1] >= 2 {
            right_active -= 1;
        }
        if active * 10 >= win_bins * 3 && left_active >= 1 && right_active >= 1 {
            return true;
        }
    }
    false
}

/// Compute scale-invariant X-drop and stagnation thresholds directly from user scoring parameters.
#[inline]
fn compute_xdrop_params(m: usize, scoring: &ScoringParams) -> (i32, usize) {
    let ms = scoring.match_score.max(1) as f64;
    let mm = scoring.mismatch_penalty.max(1) as f64;
    let ge = scoring.gap_extend_penalty.max(1) as f64;

    // Random 4-base DNA background expected drop per bp, capped by gap_extend.
    let sub_drop = 0.75 * mm - 0.25 * ms;
    let d_null = sub_drop.min(ge).max(0.5 * ms).max(1.0);

    // Physical non-repetitive penetration cap [50, 125] bp -> strictly scale-invariant x_drop.
    let l_stop = ((m as f64) / 3.0).clamp(50.0, 125.0);
    let x_drop_f = (l_stop * d_null).max(ms);
    let x_drop = x_drop_f.round() as i32;

    // Zero-drift diffusion escape length at break-even identity q* = mm_eff / (ms + mm_eff):
    // computed from base physical penetration scale x_drop_base = 50 * d_null so long motifs
    // stay scale-invariant without quadratically blowing up by (125/50)^2 = 6.25x.
    let x_drop_base_f = (50.0 * d_null).max(ms);
    let mm_eff = mm.min(ge);
    let sigma2 = (ms * mm_eff).max(1.0);
    let t_diff_base = ((x_drop_base_f * x_drop_base_f) / sigma2).round() as usize;
    let max_stagnant = t_diff_base.max(m.saturating_mul(3)).clamp(400, 8_000);
    (x_drop, max_stagnant)
}

/// Separate failed-bisection budget from successful tiling budget so megabase-scale
/// clusters with multiple sub-blocks can tile without letting composite periods burn Stage 4.
#[inline]
fn period_iter_limits(cluster_span: usize) -> (usize, usize) {
    if cluster_span <= 50_000 {
        (6, 6)
    } else {
        let max_total_iters = (6 + cluster_span.div_ceil(50_000)).min(24); // 8..=24 smooth ramp
        let max_fail_iters = (6 + cluster_span / 2_000_000).min(10); // 6..=10
        (max_total_iters, max_fail_iters)
    }
}

#[inline]
fn can_pop_period_span(total_iters: usize, n_hits: usize, cluster_span: usize) -> bool {
    if n_hits == 0 {
        total_iters < 6
    } else {
        let (max_total_iters, _) = period_iter_limits(cluster_span);
        total_iters < max_total_iters
    }
}

/// Pop the largest uncovered subspan first (tie-breaking deterministically by smallest `start`)
/// so deep bisections of one failing flank never starve larger uncovered blocks at the bottom
/// of a LIFO queue. Preserves bit-identical exploration order between CPU and GPU paths.
#[inline]
fn pop_largest_span(queue: &mut Vec<(usize, usize)>) -> Option<(usize, usize)> {
    if queue.is_empty() {
        return None;
    }
    let mut best_idx = 0usize;
    let mut best_key = (
        queue[0].1.saturating_sub(queue[0].0),
        Reverse(queue[0].0),
    );
    for (idx, &(s, e)) in queue.iter().enumerate().skip(1) {
        let key = (e.saturating_sub(s), Reverse(s));
        if key > best_key {
            best_key = key;
            best_idx = idx;
        }
    }
    Some(queue.swap_remove(best_idx))
}

#[allow(clippy::too_many_arguments)]
fn apply_period_span_outcome(
    s: usize,
    e: usize,
    min_uncovered: usize,
    cluster_span: usize,
    total_iters: usize,
    fail_iters: &mut usize,
    queue: &mut Vec<(usize, usize)>,
    hits: &mut Vec<InternalHit>,
    hit: Option<InternalHit>,
) {
    let (_, max_fail_iters) = period_iter_limits(cluster_span);
    let eff_min_uncovered = if total_iters >= 6 && cluster_span > 50_000 {
        min_uncovered.max(2_000)
    } else {
        min_uncovered
    };
    if let Some(h) = hit {
        let h_start = h.start;
        let h_end_excl = h.end + 1;
        hits.push(h);
        if h_end_excl <= s || h_start >= e {
            *fail_iters += 1;
        } else {
            let left_end = h_start.min(e);
            if left_end > s && left_end < e && (left_end - s) >= eff_min_uncovered {
                queue.push((s, left_end));
            }
            let right_start = h_end_excl.max(s);
            if right_start > s && right_start < e && (e - right_start) >= eff_min_uncovered {
                queue.push((right_start, e));
            }
        }
    } else {
        *fail_iters += 1;
        let allow_bisect = *fail_iters < max_fail_iters
            && (e - s) >= 2 * eff_min_uncovered
            && (*fail_iters <= 6 || (e - s) >= 4_000);
        if allow_bisect {
            let mid = s + (e - s) / 2;
            queue.push((s, mid));
            queue.push((mid, e));
        }
    }
}

#[inline]
fn clipped_union_len(intervals: &mut Vec<(usize, usize)>, c_start: usize, c_end: usize) -> usize {
    if intervals.is_empty() || c_start > c_end {
        return 0;
    }
    intervals.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut total = 0usize;
    let (mut cur_s, mut cur_e) = (intervals[0].0.max(c_start), intervals[0].1.min(c_end));
    for &(s0, e0) in intervals.iter().skip(1) {
        let s = s0.max(c_start);
        let e = e0.min(c_end);
        if s > e {
            continue;
        }
        if s > cur_e + 1 {
            if cur_e >= cur_s {
                total += cur_e - cur_s + 1;
            }
            cur_s = s;
            cur_e = e;
        } else {
            cur_e = cur_e.max(e);
        }
    }
    if cur_e >= cur_s {
        total += cur_e - cur_s + 1;
    }
    total
}

fn uncovered_gaps_in_span(
    cs: usize,
    ce: usize,
    mut covered: Vec<(usize, usize)>,
    min_gap: usize,
) -> Vec<(usize, usize)> {
    if cs >= ce || ce - cs < min_gap {
        return Vec::new();
    }
    if covered.is_empty() {
        return vec![(cs, ce)];
    }
    covered.sort_unstable_by_key(|&(s, e)| (s, e));
    let mut gaps: Vec<(usize, usize)> = Vec::new();
    let mut cur = cs;
    for (s0, e0) in covered {
        let s = s0.max(cs);
        let e_excl = e0.saturating_add(1).min(ce);
        if s >= ce || e_excl <= cs || s >= e_excl {
            continue;
        }
        if s > cur && (s - cur) >= min_gap {
            gaps.push((cur, s));
        }
        if e_excl > cur {
            cur = e_excl;
        }
        if cur >= ce {
            break;
        }
    }
    if ce > cur && (ce - cur) >= min_gap {
        gaps.push((cur, ce));
    }
    gaps
}

/// Test whether a finished hit exhibits statistically significant higher-order periodicity
/// at copy lags `k in 2..=4` vs adjacent-copy lag `1` using a paired McNemar autocorrelation
/// test over up to 5 stratified blocks of consecutive full copies (deletion `D` acts as a 5th symbol).
/// Uniform single-monomer arrays return `false` (`z <= 3.5`), enabling O(1) pre-Phase-0 pruning of
/// `2x..=4x` harmonics, while biological multi-monomer HORs return `true` (`z >> 3.5`).
fn detect_higher_order_structure(final_seq: &[i8], ops: &[u8], m: usize) -> bool {
    const K_MAX: usize = 4;
    const N_BLOCKS: usize = 5;
    if m == 0 || ops.is_empty() {
        return false;
    }
    let total_mcols = ops.iter().filter(|&&op| op != b'I').count();
    let n_copies = total_mcols / m;
    if n_copies < 6 {
        return true;
    }

    let pairs_per_blk = 16usize.min(n_copies - K_MAX);
    let blk_copies = pairs_per_blk + K_MAX;
    let max_start = n_copies - blk_copies;
    let nb = N_BLOCKS.min(max_start + 1);
    let mut starts: Vec<usize> = Vec::with_capacity(nb);
    if max_start == 0 {
        starts.push(0);
    } else {
        for b in 0..nb {
            let st = (((b * 2 + 1) * (max_start + 1)) / (2 * nb)).min(max_start);
            if starts.last() != Some(&st) {
                starts.push(st);
            }
        }
    }

    let mut needed_copies: Vec<usize> = Vec::with_capacity(starts.len() * blk_copies);
    for &st in &starts {
        for ci in st..(st + blk_copies) {
            needed_copies.push(ci);
        }
    }
    needed_copies.sort_unstable();
    needed_copies.dedup();
    let n_needed = needed_copies.len();
    let mut buf = vec![5u8; n_needed * m];

    let mut seq_i = 0usize;
    let mut c = 0usize;
    let mut j = 0usize;
    let mut need_ptr = 0usize;
    for &op in ops {
        if op == b'I' {
            seq_i += 1;
            continue;
        }
        while need_ptr < n_needed && needed_copies[need_ptr] < c {
            need_ptr += 1;
        }
        if need_ptr >= n_needed {
            break;
        }
        if needed_copies[need_ptr] == c {
            let val = if op == b'D' {
                4u8
            } else if seq_i < final_seq.len() && (0..=3).contains(&final_seq[seq_i]) {
                final_seq[seq_i] as u8
            } else {
                5u8
            };
            buf[need_ptr * m + j] = val;
        }
        if op != b'D' {
            seq_i += 1;
        }
        j += 1;
        if j == m {
            j = 0;
            c += 1;
        }
    }

    for k in 2..=K_MAX {
        let mut tot10: i64 = 0;
        let mut tot01: i64 = 0;
        for &st in &starts {
            let Ok(base_slot) = needed_copies.binary_search(&st) else {
                continue;
            };
            let mut b10: i64 = 0;
            let mut b01: i64 = 0;
            for off in 0..pairs_per_blk {
                let a = &buf[(base_slot + off) * m..(base_slot + off + 1) * m];
                let b1 = &buf[(base_slot + off + 1) * m..(base_slot + off + 2) * m];
                let bk = &buf[(base_slot + off + k) * m..(base_slot + off + k + 1) * m];
                for col in 0..m {
                    let va = a[col];
                    let v1 = b1[col];
                    let vk = bk[col];
                    if va >= 5 || v1 >= 5 || vk >= 5 {
                        continue;
                    }
                    let eq1 = va == v1;
                    let eqk = va == vk;
                    if eqk && !eq1 {
                        b10 += 1;
                    } else if eq1 && !eqk {
                        b01 += 1;
                    }
                }
            }
            let b_diff = b10 - b01;
            let b_sum = b10 + b01;
            if b_diff >= 8 && b_diff * b_diff > 16 * b_sum {
                return true;
            }
            tot10 += b10;
            tot01 += b01;
        }
        let diff = tot10 - tot01;
        let sum = tot10 + tot01;
        if diff > 0 && 4 * diff * diff > 49 * sum {
            return true;
        }
    }
    false
}

/// Admissible upper-bound + higher-order structure pruning for super-harmonics (2x..=4x of `h.period`):
/// if `h` lacks higher-order structure (uniform monomer array), prune immediately; otherwise
/// prune only when the 100%-identity ceiling `M * (h_len - p)` cannot beat `h.tail_score`.
#[inline]
fn is_super_harmonic_dominated(p: usize, h: &InternalHit, match_score: i32) -> bool {
    let is_super = (2..=4).any(|k| {
        let hp = k * h.period;
        p.abs_diff(hp) <= (hp / 30).max(2)
    });
    if !is_super {
        return false;
    }
    if !h.has_higher_order_structure && h.percent_matches >= 85 {
        return true;
    }
    let h_len = h.end.saturating_sub(h.start) + 1;
    let ms = match_score.max(1) as i64;
    let t_upper = ms.saturating_mul(h_len.saturating_sub(p) as i64);
    t_upper <= (h.tail_score as i64)
}

#[inline]
fn is_harmonic_dominated_by(p: usize, h: &InternalHit, match_score: i32) -> bool {
    if h.percent_matches < 85 {
        return false;
    }
    if p > 40 && p.abs_diff(h.period) <= 2 {
        return true;
    }
    if is_super_harmonic_dominated(p, h, match_score) {
        return true;
    }
    (h.period <= 100 || h.percent_matches >= 88)
        && (2..=4).any(|k| {
            let kp = k * p;
            h.period.abs_diff(kp) <= (h.period / 30).max(2)
        })
}

/// Skip Phase 2/3 when Phase 1 already folded candidate `orig_p` down to an earlier
/// period `folded_m` whose hit covers >= 90% of `[span_start, span_end_excl)`.
#[inline]
fn is_folded_period_already_covered(
    orig_p: usize,
    folded_m: usize,
    span_start: usize,
    span_end_excl: usize,
    known_hits: &[InternalHit],
    prev_cluster_hits: &[InternalHit],
    secondary: f64,
) -> bool {
    if secondary < 1.0
        || folded_m >= orig_p
        || orig_p.abs_diff(folded_m) <= (orig_p / 10).max(2)
    {
        return false;
    }
    let span_len = span_end_excl.saturating_sub(span_start);
    if span_len == 0 {
        return false;
    }
    let span_end = span_end_excl - 1;
    let m_tol = (folded_m / 10).max(2);
    known_hits
        .iter()
        .chain(prev_cluster_hits.iter())
        .any(|h| {
            h.period.abs_diff(folded_m) <= m_tol
                && periods_spec_conflict(h.period, orig_p, secondary)
                && overlap_len(h.start, h.end, span_start, span_end) * 10 >= span_len * 9
        })
}

#[allow(clippy::too_many_arguments)]
fn initial_period_queue(
    cluster_start: usize,
    cluster_end: usize,
    cluster_end_excl: usize,
    cluster_span: usize,
    p: usize,
    failed_periods: &[usize],
    known_hits: &[InternalHit],
    cluster_hits: &[InternalHit],
    enclosing_idx: Option<usize>,
    tested_in_hit: &[(usize, usize)],
    secondary: f64,
    match_score: i32,
) -> Vec<(usize, usize)> {
    if p > 60
        && failed_periods
            .iter()
            .any(|&fp| fp.abs_diff(p) <= (fp / 25).max(2))
    {
        return Vec::new();
    }
    let p_tol = (p / 10).max(2);
    let min_gap = (4 * p).max(2_000);
    let mut same_p_ivs: Vec<(usize, usize)> = Vec::new();
    let mut short_dom_ivs: Vec<(usize, usize)> = Vec::new();
    let mut harm_dom_ivs: Vec<(usize, usize)> = Vec::new();
    for h in known_hits.iter().chain(cluster_hits.iter()) {
        if h.end < cluster_start || h.start > cluster_end {
            continue;
        }
        let s = h.start.max(cluster_start);
        let e = h.end.min(cluster_end);
        if h.period.abs_diff(p) <= p_tol {
            same_p_ivs.push((s, e));
        }
        if secondary >= 1.0 && h.percent_matches >= 82 && h.period <= 40 && p > 4 * h.period {
            short_dom_ivs.push((s, e));
        }
        if secondary >= 1.0 && is_harmonic_dominated_by(p, h, match_score) {
            harm_dom_ivs.push((s, e));
        }
    }
    let mut restrict_ivs: Vec<(usize, usize)> = Vec::new();
    let mut restricted = false;
    if !same_p_ivs.is_empty()
        && clipped_union_len(&mut same_p_ivs, cluster_start, cluster_end) * 5 >= cluster_span * 4
    {
        restricted = true;
        restrict_ivs.extend_from_slice(&same_p_ivs);
    }
    if secondary >= 1.0 {
        let dominated_harmonic = known_hits.iter().chain(cluster_hits.iter()).any(|h| {
            overlap_len(h.start, h.end, cluster_start, cluster_end) * 10 >= cluster_span * 9
                && is_harmonic_dominated_by(p, h, match_score)
        });
        if dominated_harmonic {
            restricted = true;
            restrict_ivs.extend_from_slice(&harm_dom_ivs);
        }
        if !short_dom_ivs.is_empty()
            && clipped_union_len(&mut short_dom_ivs, cluster_start, cluster_end) * 10
                >= cluster_span * 9
        {
            restricted = true;
            restrict_ivs.extend_from_slice(&short_dom_ivs);
        }
        if let Some(eidx) = enclosing_idx {
            if tested_in_hit
                .iter()
                .any(|&(hidx, tp)| hidx == eidx && tp.abs_diff(p) <= p_tol)
            {
                let eh = &known_hits[eidx];
                let max_flank = eh
                    .start
                    .saturating_sub(cluster_start)
                    .max(cluster_end_excl.saturating_sub(eh.end.saturating_add(1)));
                if max_flank < min_gap {
                    return Vec::new();
                }
            }
        }
    }
    if restricted {
        uncovered_gaps_in_span(cluster_start, cluster_end_excl, restrict_ivs, min_gap)
    } else {
        vec![(cluster_start, cluster_end_excl)]
    }
}

fn cluster_is_already_solved(
    cluster: &LocusCluster,
    shard_hits: &[InternalHit],
    match_score: i32,
) -> bool {
    let Some(&p0) = cluster.periods.first() else {
        return false;
    };
    let c_len = cluster.end.saturating_sub(cluster.start) + 1;
    let c_end_excl = cluster.end.saturating_add(1);
    let min_gap = (4 * p0).max(2_000);
    shard_hits.iter().any(|h| {
        if h.percent_matches < 85
            || overlap_len(h.start, h.end, cluster.start, cluster.end) * 5 < c_len * 4
        {
            return false;
        }
        let max_flank = h
            .start
            .saturating_sub(cluster.start)
            .max(c_end_excl.saturating_sub(h.end.saturating_add(1)));
        if max_flank >= min_gap {
            return false;
        }
        let same_p = p0.abs_diff(h.period) <= (p0 / 10).max(2);
        let harm_of_h = is_super_harmonic_dominated(p0, h, match_score);
        let sub_of_h = (2..=4).any(|k| {
            let kp = k * p0;
            h.period.abs_diff(kp) <= (h.period / 30).max(2)
        });
        same_p || harm_of_h || sub_of_h
    })
}

fn align_unbanded_phase3(
    raw_seq: &[i8],
    final_motif: &[i8],
    cfg: &ScanConfig,
    gpu_giant: Option<&crate::cuda::CudaBackend>,
) -> Result<AlignmentResult, String> {
    let m_final = final_motif.len();
    if let (Some(backend), true) = (
        gpu_giant,
        raw_seq.len() >= 131_072 && m_final <= crate::cuda::MAX_GPU_MOTIF_LEN,
    ) {
        match backend.checkpoint_align_giant_hybrid(raw_seq, final_motif, &cfg.scoring, None) {
            Ok(res) => Ok(res),
            Err(e) if cfg.gpu_strict => Err(e),
            Err(e) => {
                eprintln!(
                    "[vampire-gpu] warning: GPU unbanded fallback alignment failed ({e}), falling back to CPU"
                );
                Ok(crate::dp::cyclic_dp_align_checkpointed(
                    raw_seq,
                    final_motif,
                    &cfg.scoring,
                    512,
                ))
            }
        }
    } else {
        Ok(crate::dp::cyclic_dp_align_checkpointed(
            raw_seq,
            final_motif,
            &cfg.scoring,
            512,
        ))
    }
}

#[allow(clippy::too_many_arguments)]
fn trim_and_verify_phase3_alignment(
    encoded: &[i8],
    raw_start: usize,
    raw_end: usize,
    final_motif: &[i8],
    final_bw: Option<usize>,
    fwd_ext: ExtendResult,
    bwd_ext: ExtendResult,
    aln: AlignmentResult,
    cfg: &ScanConfig,
    gpu_giant: Option<&crate::cuda::CudaBackend>,
) -> Result<(usize, usize, AlignmentResult), String> {
    let m_final = final_motif.len();
    let trim_one = |mut a: AlignmentResult| -> (usize, usize, AlignmentResult) {
        let mut s = raw_start;
        let mut e = raw_end;
        let raw_seq = &encoded[raw_start..raw_end];
        let (tl, tr) = trim_negative_flanks_from_ops(raw_seq, &a.ops, &cfg.scoring);
        if (tl > 0 || tr < raw_seq.len()) && tr > tl && (tr - tl) >= m_final {
            e = s + tr;
            s += tl;
            a = slice_alignment_ops_no_cigar(raw_seq, &a, tl, tr, m_final, &cfg.scoring);
        }
        (s, e, a)
    };

    let (mut ext_start, mut ext_end, mut aln) = trim_one(aln);

    let overlap_anchor = fwd_ext.anchor_score.max(bwd_ext.anchor_score).max(0);
    let phase2_lb = if fwd_ext.peak_score > crate::dp::NEG_INF / 2
        && bwd_ext.peak_score > crate::dp::NEG_INF / 2
    {
        fwd_ext
            .peak_score
            .saturating_add(bwd_ext.peak_score)
            .saturating_sub(overlap_anchor)
    } else {
        0
    };
    if final_bw.is_some()
        && phase2_lb >= cfg.min_score
        && (aln.score < phase2_lb / 2 || aln.score < cfg.min_score)
    {
        let raw_seq = &encoded[raw_start..raw_end];
        let exact_raw = align_unbanded_phase3(raw_seq, final_motif, cfg, gpu_giant)?;
        let (ex_s, ex_e, exact_aln) = trim_one(exact_raw);
        if exact_aln.score > aln.score
            || (exact_aln.score == aln.score && exact_aln.pct_matches > aln.pct_matches)
        {
            ext_start = ex_s;
            ext_end = ex_e;
            aln = exact_aln;
        }
    }
    Ok((ext_start, ext_end, aln))
}

/// Compute `(core_start, core_end)` and deduplicated seed offsets inside `core_slice`
/// for a candidate span `[span_start, span_end_excl)` of period `p`.
#[inline]
fn compute_seed_core_and_offsets(
    span_start: usize,
    span_end_excl: usize,
    p: usize,
) -> Option<(usize, usize, [usize; 6], usize)> {
    if span_start >= span_end_excl || p == 0 {
        return None;
    }
    let span = span_end_excl - span_start;
    let pad_start = span_start.saturating_sub(p);
    let pad_end = span_end_excl;
    if pad_end - pad_start < p {
        return None;
    }
    let core_cap = (12 * p).max(1200).min(pad_end - pad_start);
    let core_start = if pad_end - pad_start > core_cap {
        let center = span_start + span / 2;
        let half = core_cap / 2;
        let s = center.saturating_sub(half).max(pad_start);
        s.min(pad_end - core_cap)
    } else {
        pad_start
    };
    let core_end = (core_start + core_cap).min(pad_end);
    if core_end - core_start < p {
        return None;
    }

    let mut seed_offsets: [usize; 6] = [0; 6];
    let mut n_seeds = 0usize;
    let max_off = (core_end - core_start) - p;
    let span_start_off = span_start.saturating_sub(core_start).min(max_off);
    let max_cands = if span < 2 * p { 2 } else { 6 };
    let candidates_off = [
        max_off / 2,
        span_start_off,
        max_off / 4,
        (max_off * 3) / 4,
        (span_end_excl.saturating_sub(p)).saturating_sub(core_start).min(max_off),
        1.min(max_off),
    ];
    for &off in &candidates_off {
        if !seed_offsets[..n_seeds].contains(&off) {
            seed_offsets[n_seeds] = off;
            n_seeds += 1;
            if n_seeds >= max_cands {
                break;
            }
        }
    }
    Some((core_start, core_end, seed_offsets, n_seeds))
}

/// Annotate a contiguous `(span_start, span_end_excl)` span for a single candidate
/// period `p`, using two-phase consensus-first refinement, X-drop border extension
/// anchored at the winning seed locus, and Kadane flank trimming.
#[allow(clippy::too_many_arguments)]
fn annotate_span_for_period(
    contig_idx: usize,
    span_start: usize,
    span_end_excl: usize,
    p: usize,
    allow_fold: bool,
    encoded: &[i8],
    cfg: &ScanConfig,
    known_hits: &[InternalHit],
    prev_cluster_hits: &[InternalHit],
) -> Option<InternalHit> {
    annotate_span_for_period_checked(
        contig_idx,
        span_start,
        span_end_excl,
        p,
        allow_fold,
        encoded,
        cfg,
        known_hits,
        prev_cluster_hits,
        None,
    )
    .unwrap_or(None)
}

#[allow(clippy::too_many_arguments)]
fn annotate_span_for_period_checked(
    contig_idx: usize,
    span_start: usize,
    span_end_excl: usize,
    p: usize,
    allow_fold: bool,
    encoded: &[i8],
    cfg: &ScanConfig,
    known_hits: &[InternalHit],
    prev_cluster_hits: &[InternalHit],
    gpu_giant: Option<&crate::cuda::CudaBackend>,
) -> Result<Option<InternalHit>, String> {
    let n_contig = encoded.len();
    if span_start >= span_end_excl || span_end_excl > n_contig || p == 0 {
        return Ok(None);
    }
    let span = span_end_excl - span_start;
    let pad_start = span_start.saturating_sub(p);
    let pad_end = span_end_excl;
    if pad_end - pad_start < p {
        return Ok(None);
    }

    let req_tail = ((cfg.min_copy - 1.0).max(0.25) * (p as f64)).floor() as usize;
    if p > 120
        && req_tail >= 80
        && span < 2 * p
        && !has_tandem_lag_continuity(encoded, span_start, span_end_excl, p, req_tail)
    {
        return Ok(None);
    }

    let relaxed = ScoringParams::relaxed_refine();
    let fold = (cfg.secondary >= 1.0) && allow_fold;
    let min_tail_score = (cfg.min_score / 4).max(1).min(12);

    // Bounded core slice for fast seed scoring & consensus refinement.
    let Some((core_start, core_end, seed_offsets, n_seeds)) =
        compute_seed_core_and_offsets(span_start, span_end_excl, p)
    else {
        return Ok(None);
    };
    let core_slice = &encoded[core_start..core_end];

    let seed_bw = adaptive_band_width(p);
    let lazy_strict_thresh = 0.8 * (cfg.scoring.match_score as f64);
    let self_strict_bonus = cfg.scoring.match_score * (p as i32);
    let self_relaxed_bonus = relaxed.match_score * (p as i32);
    let mut best_off = seed_offsets[0];
    let mut best_seed: &[i8] = &core_slice[best_off..best_off + p];
    let mut best_norm_score = f64::NEG_INFINITY;
    let mut best_relaxed_norm = f64::NEG_INFINITY;
    for &off in &seed_offsets[..n_seeds] {
        let cand = &core_slice[off..off + p];
        let loc_s = off.saturating_sub(p);
        let loc_e = (off + 2 * p).min(core_slice.len());
        let loc_slice = &core_slice[loc_s..loc_e];
        let tail_len = loc_slice.len().saturating_sub(p);
        let (strict_s, relax_s) = if tail_len > 0 {
            let strict_raw =
                cyclic_dp_forward_2row(loc_slice, cand, &cfg.scoring, seed_bw).score;
            let ss = (strict_raw - self_strict_bonus) as f64 / (tail_len as f64);
            let rs = if ss < lazy_strict_thresh {
                let relax_raw =
                    cyclic_dp_forward_2row(loc_slice, cand, &relaxed, seed_bw).score;
                (relax_raw - self_relaxed_bonus) as f64 / (tail_len as f64)
            } else {
                ss
            };
            (ss, rs)
        } else {
            (0.0, 0.0)
        };
        if strict_s > best_norm_score + 1e-9
            || ((strict_s - best_norm_score).abs() <= 1e-9 && relax_s > best_relaxed_norm)
        {
            best_norm_score = strict_s;
            best_relaxed_norm = relax_s;
            best_off = off;
            best_seed = cand;
        }
    }
    if best_norm_score < 0.0 && best_relaxed_norm < 0.55 {
        return Ok(None);
    }

    // Phase 1: refine consensus locally around `best_off` (up to ~5*p) so a chained
    // cluster containing adjacent/inverted blocks cannot contaminate the local consensus.
    let seed_pos = core_start + best_off;
    let raw_ls = seed_pos.saturating_sub(2 * p).max(pad_start);
    let raw_le = (seed_pos + 3 * p).min(pad_end);
    let (local_start, local_end) = if raw_le > raw_ls && raw_le - raw_ls >= p {
        (raw_ls, raw_le)
    } else {
        (core_start, core_end)
    };
    let local_slice = &encoded[local_start..local_end];

    let seed_cand: Vec<i8> = if fold {
        let (is_per, per) = is_periodic_seq(best_seed);
        if is_per && per > 0 {
            best_seed[..per].to_vec()
        } else {
            best_seed.to_vec()
        }
    } else {
        best_seed.to_vec()
    };

    // Fast path: if `seed_cand` already scores >= 85% of the theoretical maximum over
    // the repeated tail of a 3*p neighborhood around `seed_pos`, keep it directly
    // (subtracting the trivial self-match on copy 1 when `seed_cand.len() == p`).
    let short_start = seed_pos.saturating_sub(p).max(pad_start);
    let short_end = (seed_pos + 2 * p).min(pad_end);
    let short_slice = if short_end > short_start && short_end - short_start >= p {
        &encoded[short_start..short_end]
    } else {
        local_slice
    };
    let s_short_seed = cyclic_dp_forward_2row(
        short_slice,
        &seed_cand,
        &cfg.scoring,
        adaptive_band_width(seed_cand.len()),
    )
    .score;
    let fast_path_ok = if seed_cand.len() == p {
        let short_tail = short_slice.len().saturating_sub(p);
        short_tail >= (p / 2).max(1)
            && ((s_short_seed - self_strict_bonus) as f64)
                >= 0.85 * (cfg.scoring.match_score as f64) * (short_tail as f64)
    } else {
        let max_short = (cfg.scoring.match_score as f64) * (short_slice.len() as f64);
        max_short > 0.0 && (s_short_seed as f64) >= 0.85 * max_short
    };

    let mut final_motif = if fast_path_ok {
        seed_cand
    } else {
        let relaxed_motif = refine_motif_cyclic_opts(local_slice, best_seed, &relaxed, 2, fold);
        let strict_motif = if !relaxed_motif.is_empty() {
            refine_motif_cyclic_opts(local_slice, &relaxed_motif, &cfg.scoring, 1, fold)
        } else {
            Vec::new()
        };

        let short_is_local = std::ptr::eq(short_slice.as_ptr(), local_slice.as_ptr())
            && short_slice.len() == local_slice.len();
        let s_seed = if short_is_local {
            s_short_seed
        } else {
            cyclic_dp_forward_2row(
                local_slice,
                &seed_cand,
                &cfg.scoring,
                adaptive_band_width(seed_cand.len()),
            )
            .score
        };
        let s_rel = if relaxed_motif.is_empty() {
            i32::MIN
        } else if relaxed_motif == seed_cand {
            s_seed
        } else {
            cyclic_dp_forward_2row(
                local_slice,
                &relaxed_motif,
                &cfg.scoring,
                adaptive_band_width(relaxed_motif.len()),
            )
            .score
        };
        let s_strict = if strict_motif.is_empty() {
            i32::MIN
        } else if strict_motif == relaxed_motif {
            s_rel
        } else if strict_motif == seed_cand {
            s_seed
        } else {
            cyclic_dp_forward_2row(
                local_slice,
                &strict_motif,
                &cfg.scoring,
                adaptive_band_width(strict_motif.len()),
            )
            .score
        };

        let (chosen_score, chosen_motif) =
            if !strict_motif.is_empty() && s_strict >= s_rel && s_strict >= s_seed {
                (s_strict, strict_motif)
            } else if !relaxed_motif.is_empty() && s_rel >= s_seed {
                (s_rel, relaxed_motif)
            } else {
                (s_seed, seed_cand)
            };
        if chosen_score <= 0 {
            return Ok(None);
        }
        chosen_motif
    };

    let m = final_motif.len();
    if m == 0 || m > cfg.max_period {
        return Ok(None);
    }
    if is_folded_period_already_covered(
        p,
        m,
        span_start,
        span_end_excl,
        known_hits,
        prev_cluster_hits,
        cfg.secondary,
    ) {
        return Ok(None);
    }

    let band_w = adaptive_band_width(m);
    let (x_drop, max_stagnant) = compute_xdrop_params(m, &cfg.scoring);

    // Phase 2a: Forward (rightward) X-drop extension anchored right at the winning seed locus.
    let r_anchor_start = (core_start + best_off).min(span_end_excl.saturating_sub(1));
    let r_slice = &encoded[r_anchor_start..n_contig];
    let r_anchor_end = (2 * m)
        .min(span_end_excl - r_anchor_start)
        .min(120)
        .clamp(1, r_slice.len());

    let max_anchor = (2 * m).min(120);
    let can_parallel_ext = gpu_giant.is_some()
        && r_anchor_end == max_anchor
        && r_slice.len() >= 32_768
        && (r_anchor_start + r_anchor_end) >= 32_768
        && (r_anchor_start + r_anchor_end) <= n_contig;
    let (fwd_ext, l_anchor_end_pos, bwd_ext) = if can_parallel_ext {
        let l_anchor_end_pos = r_anchor_start + r_anchor_end;
        let rev_motif: Vec<i8> = final_motif.iter().copied().rev().collect();
        let (f_ext, b_ext) = std::thread::scope(|s| {
            let h_bwd = s.spawn(|| {
                extend_border_xdrop_rev(
                    encoded,
                    l_anchor_end_pos,
                    &rev_motif,
                    r_anchor_end,
                    &cfg.scoring,
                    x_drop,
                    max_stagnant,
                    band_w,
                )
            });
            let f_ext = extend_border_xdrop(
                r_slice,
                &final_motif,
                r_anchor_end,
                &cfg.scoring,
                x_drop,
                max_stagnant,
                band_w,
            );
            let b_ext = h_bwd.join().unwrap();
            (f_ext, b_ext)
        });
        (f_ext, l_anchor_end_pos, b_ext)
    } else {
        let fwd_ext = extend_border_xdrop(
            r_slice,
            &final_motif,
            r_anchor_end,
            &cfg.scoring,
            x_drop,
            max_stagnant,
            band_w,
        );
        let ext_end_tmp = (r_anchor_start + fwd_ext.extend_len).min(n_contig);
        if ext_end_tmp <= r_anchor_start {
            return Ok(None);
        }
        // Phase 2b: Backward (leftward) zero-allocation X-drop extension.
        let rev_motif: Vec<i8> = final_motif.iter().copied().rev().collect();
        let l_anchor_len = (2 * m)
            .min(ext_end_tmp.saturating_sub(r_anchor_start))
            .min(120)
            .clamp(1, ext_end_tmp);
        let l_anchor_end_pos = (r_anchor_start + l_anchor_len).min(ext_end_tmp);
        let bwd_ext = extend_border_xdrop_rev(
            encoded,
            l_anchor_end_pos,
            &rev_motif,
            l_anchor_len,
            &cfg.scoring,
            x_drop,
            max_stagnant,
            band_w,
        );
        (fwd_ext, l_anchor_end_pos, bwd_ext)
    };
    let ext_end = (r_anchor_start + fwd_ext.extend_len).min(n_contig);
    if ext_end <= r_anchor_start {
        return Ok(None);
    }
    let ext_start = l_anchor_end_pos.saturating_sub(bwd_ext.extend_len);

    if ext_start >= ext_end || ext_end - ext_start < m {
        return Ok(None);
    }
    let ext_len = ext_end - ext_start;
    let min_ext_len = ((cfg.min_copy * 0.85) * (m as f64)).floor() as usize;
    if ext_len < min_ext_len.max(m) {
        return Ok(None);
    }
    if cfg.secondary >= 1.0 {
        let upper_bound_score = fwd_ext.peak_score.saturating_add(bwd_ext.peak_score);
        let dominated_before_p3 = known_hits.iter().any(|h| {
            h.start <= ext_start.saturating_add(20)
                && h.end.saturating_add(20) >= ext_end.saturating_sub(1)
                && h.tail_score > upper_bound_score
        });
        if dominated_before_p3 {
            return Ok(None);
        }
    }

    // Optional post-extension polish when extension uncovered much more sequence than local_slice.
    if ext_len > 2 * local_slice.len() {
        let polish_cap = (10 * m).max(1000).min(ext_len);
        let ps = ext_start + (ext_len - polish_cap) / 2;
        let polish_slice = &encoded[ps..ps + polish_cap];
        let repolished =
            refine_motif_cyclic_opts(polish_slice, &final_motif, &cfg.scoring, 1, fold);
        if !repolished.is_empty() && repolished.len() <= cfg.max_period {
            let eval_len = ext_len.min(4000);
            let es = ext_start + (ext_len - eval_len) / 2;
            let eval_slice = &encoded[es..es + eval_len];
            let s_old =
                cyclic_dp_forward_2row(eval_slice, &final_motif, &cfg.scoring, band_w).score;
            let bw_new = adaptive_band_width(repolished.len());
            let s_new =
                cyclic_dp_forward_2row(eval_slice, &repolished, &cfg.scoring, bw_new).score;
            if s_new > s_old {
                final_motif = repolished;
            }
        }
    }

    let m_final = final_motif.len();
    if m_final == 0 || m_final > cfg.max_period {
        return Ok(None);
    }

    // Phase 3: Linear-space banded checkpointed alignment + Kadane edge trimming + O(N) ops slicing
    // + Phase 2 -> Phase 3 band-approximation lower-bound consistency check.
    let raw_start = ext_start;
    let raw_end = ext_end;
    let raw_seq = &encoded[raw_start..raw_end];
    if raw_seq.len() < m_final {
        return Ok(None);
    }
    let final_bw = adaptive_band_width(m_final);
    let aln_banded = if let (Some(backend), true) = (
        gpu_giant,
        raw_seq.len() >= 131_072 && m_final <= crate::cuda::MAX_GPU_MOTIF_LEN,
    ) {
        match backend.checkpoint_align_giant_hybrid(
            raw_seq,
            &final_motif,
            &cfg.scoring,
            final_bw,
        ) {
            Ok(res) => res,
            Err(e) if cfg.gpu_strict => return Err(e),
            Err(e) => {
                eprintln!(
                    "[vampire-gpu] warning: GPU giant alignment failed ({e}), falling back to CPU"
                );
                cyclic_dp_align_checkpointed_banded(
                    raw_seq,
                    &final_motif,
                    &cfg.scoring,
                    512,
                    final_bw,
                )
            }
        }
    } else {
        cyclic_dp_align_checkpointed_banded(
            raw_seq,
            &final_motif,
            &cfg.scoring,
            512,
            final_bw,
        )
    };
    let (ext_start, ext_end, aln) = trim_and_verify_phase3_alignment(
        encoded,
        raw_start,
        raw_end,
        &final_motif,
        final_bw,
        fwd_ext,
        bwd_ext,
        aln_banded,
        cfg,
        gpu_giant,
    )?;
    let final_seq = &encoded[ext_start..ext_end];
    if aln.score < cfg.min_score || aln.copy_number < cfg.min_copy || aln.pct_matches < 60 {
        return Ok(None);
    }
    let (_, tail_score) =
        split_copy1_and_tail_score(final_seq, &aln.ops, m_final, &cfg.scoring);
    if tail_score < min_tail_score {
        return Ok(None);
    }
    if aln.copy_number < 2.0 {
        let excess_score = aln.score - cfg.scoring.match_score * (m_final as i32);
        let min_excess = (cfg.min_score / 2).max(1);
        if excess_score < min_excess {
            return Ok(None);
        }
    }

    let rotated_motif: Vec<i8> = if aln.start_j > 0 && aln.start_j < m_final {
        let mut r = Vec::with_capacity(m_final);
        r.extend_from_slice(&final_motif[aln.start_j..]);
        r.extend_from_slice(&final_motif[..aln.start_j]);
        r
    } else {
        final_motif
    };
    let motif_str = booth_canonicalize(&decode_seq_bytes(&rotated_motif));
    let seq_str = decode_seq_bytes(final_seq);
    let (nt_counts, entropy) = compute_nt_composition_and_entropy(final_seq);
    let has_higher_order_structure = if aln.pct_matches >= 85 {
        detect_higher_order_structure(final_seq, &aln.ops, m_final)
    } else {
        true
    };
    let cigar = if cfg.skip_cigar {
        ".".to_string()
    } else if aln.cigar.is_empty() {
        ops_to_cigar(&aln.ops, m_final)
    } else {
        aln.cigar
    };

    Ok(Some(InternalHit {
        contig_idx,
        start: ext_start,
        end: ext_end - 1,
        period: m_final,
        copy_number: aln.copy_number,
        consensus_size: m_final,
        percent_matches: aln.pct_matches,
        percent_indels: aln.pct_indels,
        score: aln.score,
        tail_score,
        nt_counts,
        entropy,
        has_higher_order_structure,
        motif: motif_str,
        sequence: seq_str,
        cigar,
    }))
}

struct ClusterShard {
    contig_idx: usize,
    clusters: Vec<LocusCluster>,
}

/// Annotate one LocusCluster against its contig slice using bounded uncovered-subspan probing
/// so adjacent/inverted same-period blocks inside a chained cluster are all recovered,
/// skipping periods already covered cleanly by `known_hits` or already tested inside an
/// enclosing high-identity hit in the same shard.
fn annotate_cluster_with_known(
    cluster: &LocusCluster,
    encoded: &[i8],
    cfg: &ScanConfig,
    known_hits: &[InternalHit],
    tested_in_hit: &mut Vec<(usize, usize)>,
) -> Vec<InternalHit> {
    annotate_cluster_with_known_checked(cluster, encoded, cfg, known_hits, tested_in_hit, None)
        .unwrap_or_default()
}

fn annotate_cluster_with_known_checked(
    cluster: &LocusCluster,
    encoded: &[i8],
    cfg: &ScanConfig,
    known_hits: &[InternalHit],
    tested_in_hit: &mut Vec<(usize, usize)>,
    gpu_giant: Option<&crate::cuda::CudaBackend>,
) -> Result<Vec<InternalHit>, String> {
    let n_contig = encoded.len();
    if n_contig == 0 || cluster.start >= n_contig || cluster.start > cluster.end {
        return Ok(Vec::new());
    }
    let cluster_end_excl = (cluster.end + 1).min(n_contig);
    let cluster_span = cluster_end_excl - cluster.start;
    let cand_periods = build_candidate_periods(&cluster.periods, cluster_span, cfg);
    if cand_periods.is_empty() {
        return Ok(Vec::new());
    }

    let enclosing_idx = if cfg.secondary >= 1.0 {
        known_hits.iter().position(|h| {
            h.percent_matches >= 85
                && overlap_len(h.start, h.end, cluster.start, cluster.end) * 5 >= cluster_span * 4
        })
    } else {
        None
    };

    let mut hits: Vec<InternalHit> = Vec::new();
    let mut failed_periods: Vec<usize> = Vec::new();
    for &(p, allow_fold) in &cand_periods {
        let mut queue = initial_period_queue(
            cluster.start,
            cluster.end,
            cluster_end_excl,
            cluster_span,
            p,
            &failed_periods,
            known_hits,
            &hits,
            enclosing_idx,
            tested_in_hit,
            cfg.secondary,
            cfg.scoring.match_score,
        );
        if queue.is_empty() {
            continue;
        }
        if cfg.secondary >= 1.0 {
            if let Some(eidx) = enclosing_idx {
                tested_in_hit.push((eidx, p));
            }
        }

        let min_uncovered = p.max(40);
        let mut iters = 0usize;
        let mut fail_iters = 0usize;
        let hits_before = hits.len();
        while let Some((s, e)) = pop_largest_span(&mut queue) {
            if !can_pop_period_span(iters, hits.len() - hits_before, cluster_span) || e <= s {
                continue;
            }
            iters += 1;
            let res = annotate_span_for_period_checked(
                cluster.contig_idx,
                s,
                e,
                p,
                allow_fold,
                encoded,
                cfg,
                known_hits,
                &hits[..hits_before],
                gpu_giant,
            )?;
            apply_period_span_outcome(
                s,
                e,
                min_uncovered,
                cluster_span,
                iters,
                &mut fail_iters,
                &mut queue,
                &mut hits,
                res,
            );
        }
        if hits.len() == hits_before && p > 60 {
            failed_periods.push(p);
        }
    }

    Ok(hits)
}

/// Annotate all clusters in a connected genomic shard largest-first, skipping tiny
/// engulfed sub-clusters that cannot compete with an already-solved enclosing locus.
fn annotate_shard(shard: &ClusterShard, encoded: &[i8], cfg: &ScanConfig) -> Vec<InternalHit> {
    annotate_shard_with_gpu(shard, encoded, cfg, None).unwrap_or_default()
}

fn annotate_shard_with_gpu(
    shard: &ClusterShard,
    encoded: &[i8],
    cfg: &ScanConfig,
    gpu_giant: Option<&crate::cuda::CudaBackend>,
) -> Result<Vec<InternalHit>, String> {
    let mut sorted = shard.clusters.clone();
    sorted.sort_by_key(|c| (Reverse(c.end.saturating_sub(c.start)), c.start));

    let mut shard_hits: Vec<InternalHit> = Vec::new();
    let mut tested_in_hit: Vec<(usize, usize)> = Vec::new();
    for cluster in &sorted {
        let c_len = cluster.end.saturating_sub(cluster.start) + 1;
        if cfg.secondary >= 1.0 {
            let engulfed = shard_hits.iter().any(|h| {
                cluster.start >= h.start
                    && cluster.end <= h.end
                    && c_len <= h.period
                    && h.tail_score > 2 * (c_len as i32) * cfg.scoring.match_score
            });
            if engulfed {
                continue;
            }
            if cluster_is_already_solved(cluster, &shard_hits, cfg.scoring.match_score) {
                continue;
            }
        }
        let chits = annotate_cluster_with_known_checked(
            cluster,
            encoded,
            cfg,
            &shard_hits,
            &mut tested_in_hit,
            gpu_giant,
        )?;
        shard_hits.extend(chits);
    }
    Ok(shard_hits)
}

#[allow(dead_code)]
fn annotate_cluster(
    cluster: &LocusCluster,
    encoded: &[i8],
    cfg: &ScanConfig,
) -> Vec<InternalHit> {
    let mut tested = Vec::new();
    annotate_cluster_with_known(cluster, encoded, cfg, &[], &mut tested)
}

#[derive(Clone, Debug)]
enum Phase0Role {
    Single(usize),
    Prefetch {
        owner_p_idx: usize,
        target_p_idx: usize,
    },
}

#[derive(Clone, Debug)]
struct Phase0Item {
    runner_idx: usize,
    slot_idx: usize,
    role: Phase0Role,
    seq_idx: usize,
    win_start: usize,
    win_len: usize,
    core_rel_start: usize,
    core_len: usize,
    period: usize,
    seed_bw: usize,
    n_seeds: usize,
    fold: bool,
    seed_offsets: [usize; 6],
}

#[derive(Clone, Debug)]
enum Phase1Item {
    Phase1 {
        runner_idx: usize,
        slot_idx: usize,
        p_idx: usize,
        seq_idx: usize,
        local_start: usize,
        local_len: usize,
        short_is_local: bool,
        s_short_seed: i32,
        best_seed: Vec<i8>,
        seed_cand: Vec<i8>,
        fold: bool,
    },
    PostPolish {
        runner_idx: usize,
        slot_idx: usize,
        p_idx: usize,
        seq_idx: usize,
        polish_start: usize,
        polish_len: usize,
        eval_start: usize,
        eval_len: usize,
        init_motif: Vec<i8>,
        init_band_w: usize,
        fold: bool,
        max_period: usize,
    },
}

impl Phase1Item {
    fn runner_slot_pidx(&self) -> (usize, usize, usize) {
        match self {
            Phase1Item::Phase1 {
                runner_idx,
                slot_idx,
                p_idx,
                ..
            }
            | Phase1Item::PostPolish {
                runner_idx,
                slot_idx,
                p_idx,
                ..
            } => (*runner_idx, *slot_idx, *p_idx),
        }
    }
}

#[derive(Clone, Debug)]
enum ExtRole {
    Fwd,
    Bwd,
}

#[derive(Clone, Debug)]
struct ExtItem {
    runner_idx: usize,
    slot_idx: usize,
    p_idx: usize,
    role: ExtRole,
    seq_idx: usize,
    slice_start: usize,
    slice_len: usize,
    anchor_end: usize,
    motif: Vec<i8>,
    band_half_width: usize,
    reverse_seq: bool,
    x_drop: i32,
    max_stagnant: usize,
}

#[derive(Clone, Debug)]
struct ExtResumeItem {
    runner_idx: usize,
    slot_idx: usize,
    p_idx: usize,
    role: ExtRole,
    seq_idx: usize,
    slice_start: usize,
    slice_len: usize,
    anchor_end: usize,
    motif: Vec<i8>,
    band_half_width: usize,
    reverse_seq: bool,
    x_drop: i32,
    max_stagnant: usize,
    state: ExtendSuspendedState,
}

#[derive(Clone, Debug)]
struct Phase3Item {
    runner_idx: usize,
    slot_idx: usize,
    p_idx: usize,
    seq_idx: usize,
    start: usize,
    len: usize,
    motif: Vec<i8>,
    band_half_width: usize,
}

#[derive(Default)]
struct WaveBatchQueues {
    phase0: Vec<Phase0Item>,
    phase1: Vec<Phase1Item>,
    ext_short: Vec<ExtItem>,
    ext_long: Vec<ExtResumeItem>,
    p3_short: Vec<Phase3Item>,
    p3_long: Vec<Phase3Item>,
}

enum GpuDelivery {
    Phase0(crate::cuda::Phase0GpuResult),
    Phase0Prefetch {
        target_p_idx: usize,
        res: crate::cuda::Phase0GpuResult,
    },
    Phase1(Option<Vec<i8>>),
    PostPolish(Vec<i8>),
    Ext { role: ExtRole, res: ExtendResult },
    Phase3 { raw: crate::cuda::CheckpointRawGpuResult },
}

const PRE_SCREEN_WINDOW: usize = 12;
const MAX_CONCURRENT_PERIODS: usize = 8;

#[inline]
fn period_uses_gpu(p: usize, _span: usize, min_gpu_period: usize) -> bool {
    p <= crate::cuda::MAX_GPU_MOTIF_LEN && p >= min_gpu_period
}

const MAX_SEED_OFFSETS: usize = 6;
const MAX_SHORT_SPEC_PER_SHARD: usize = 96;
const SAT_SPEC_GAP_BP: usize = 4_096;
const MAX_SAT_SPEC_PER_SHARD: usize = 16;

#[inline]
fn is_sat_cluster(len: usize, periods: &[usize]) -> bool {
    len >= 16_384 || (len >= 4_096 && periods.iter().copied().max().unwrap_or(0) >= 170)
}

#[inline]
fn cluster_safety_radius(len: usize, is_sat: bool) -> usize {
    if is_sat {
        len.clamp(SAT_SPEC_GAP_BP, 16_384)
    } else {
        len.clamp(128, 2_048)
    }
}

#[inline]
fn intervals_overlap(intervals: &[(usize, usize)], s: usize, e: usize) -> bool {
    let pos = intervals.partition_point(|&(_, ie)| ie < s);
    pos < intervals.len() && intervals[pos].0 <= e
}

#[inline]
fn insert_merged_interval(intervals: &mut Vec<(usize, usize)>, s: usize, e: usize) {
    let mut ns = s;
    let mut ne = e;
    let ins = intervals.partition_point(|&(_, ie)| ie.saturating_add(1) < ns);
    let mut merge_end = ins;
    while merge_end < intervals.len() && intervals[merge_end].0 <= ne.saturating_add(1) {
        ns = ns.min(intervals[merge_end].0);
        ne = ne.max(intervals[merge_end].1);
        merge_end += 1;
    }
    intervals.splice(ins..merge_end, std::iter::once((ns, ne)));
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SpanWaitPhase {
    Init,
    AfterPhase0,
    AfterPhase1,
    AfterExtendBoth,
    AfterExtendFwd,
    AfterExtendBwd,
    AfterPostPolish,
    AfterPhase3,
    DoneFailed,
    DoneHit,
}

enum SpanStepOutcome {
    Finished,
    Waiting(usize),
}

struct SpanState {
    span_start: usize,
    span_end_excl: usize,
    p: usize,
    fold: bool,
    min_tail_score: i32,
    pad_start: usize,
    pad_end: usize,
    core_start: usize,
    core_end: usize,
    seed_offsets: [usize; MAX_SEED_OFFSETS],
    n_seeds: usize,
    phase0_res: Option<crate::cuda::Phase0GpuResult>,
    best_off: usize,
    local_len: usize,
    phase1_res: Option<Option<Vec<i8>>>,
    final_motif: Vec<i8>,
    post_polish_res: Option<Vec<i8>>,
    band_w: usize,
    x_drop: i32,
    max_stagnant: usize,
    r_anchor_start: usize,
    fwd_ext: Option<ExtendResult>,
    bwd_ext: Option<ExtendResult>,
    l_anchor_end_pos: usize,
    ext_start: usize,
    ext_end: usize,
    phase3_raw: Option<crate::cuda::CheckpointRawGpuResult>,
    phase3_aln: Option<AlignmentResult>,
    result_hit: Option<InternalHit>,
    phase: SpanWaitPhase,
}

struct PeriodState {
    p: usize,
    allow_fold: bool,
    min_uncovered: usize,
    cluster_span: usize,
    queue: Vec<(usize, usize)>,
    iters: usize,
    fail_iters: usize,
    cur_period_idx: usize,
    active_span_bounds: Option<(usize, usize)>,
    period_hits: Vec<InternalHit>,
}

enum PeriodSlotState {
    Pending,
    Active,
    Done {
        p: usize,
        init_queue: Vec<(usize, usize)>,
        hits: Vec<InternalHit>,
    },
    Committed,
}

struct PeriodSlot {
    p_idx: usize,
    waiting: bool,
    pending_ops: usize,
    init_queue: Vec<(usize, usize)>,
    period: PeriodState,
    cur_span: Option<SpanState>,
}

struct ClusterState {
    cluster: LocusCluster,
    cluster_end_excl: usize,
    cluster_span: usize,
    cand_periods: Vec<(usize, bool)>,
    next_period_commit: usize,
    period_slot_state: Vec<PeriodSlotState>,
    p0_prefetch: Vec<Option<crate::cuda::Phase0GpuResult>>,
    p0_prefetch_started: Vec<bool>,
    enclosing_idx: Option<usize>,
    cluster_hits: Vec<InternalHit>,
    failed_periods: Vec<usize>,
}

struct ActiveCluster {
    slot_idx: usize,
    speculative: bool,
    launch_hits_len: usize,
    cluster: ClusterState,
    active_periods: Vec<PeriodSlot>,
}

enum ClusterSlotState {
    Pending,
    Active,
    SpeculativeDone {
        hits: Vec<InternalHit>,
        speculative: bool,
        launch_hits_len: usize,
    },
    Committed,
}

struct ShardRunner {
    runner_idx: usize,
    contig_idx: usize,
    clusters: Vec<LocusCluster>,
    cluster_meta: Vec<(bool, usize)>,
    slot_state: Vec<ClusterSlotState>,
    next_commit_idx: usize,
    shard_hits: Vec<InternalHit>,
    hit_intervals: Vec<(usize, usize)>,
    min_hit_start: usize,
    max_hit_end: usize,
    tested_in_hit: Vec<(usize, usize)>,
    committed_tested_len: usize,
    active_clusters: Vec<ActiveCluster>,
    refill_dirty: bool,
    refill_blocked_commit: usize,
    spec_replays: usize,
    finished: bool,
}

fn record_period_span_outcome(per: &mut PeriodState, hit: Option<InternalHit>) {
    let Some((s, e)) = per.active_span_bounds.take() else {
        return;
    };
    apply_period_span_outcome(
        s,
        e,
        per.min_uncovered,
        per.cluster_span,
        per.iters,
        &mut per.fail_iters,
        &mut per.queue,
        &mut per.period_hits,
        hit,
    );
}

fn period_initial_queue(
    c: &ClusterState,
    p: usize,
    known_hits: &[InternalHit],
    tested_in_hit: &[(usize, usize)],
    secondary: f64,
    match_score: i32,
) -> Vec<(usize, usize)> {
    initial_period_queue(
        c.cluster.start,
        c.cluster.end,
        c.cluster_end_excl,
        c.cluster_span,
        p,
        &c.failed_periods,
        known_hits,
        &c.cluster_hits,
        c.enclosing_idx,
        tested_in_hit,
        secondary,
        match_score,
    )
}

#[inline]
fn periods_spec_conflict(pj: usize, pk: usize, secondary: f64) -> bool {
    let p_tol = (pk / 10).max(2);
    if pj.abs_diff(pk) <= p_tol {
        return true;
    }
    if pk > 60 && pj > 60 && pj.abs_diff(pk) <= (pj / 25).max(2) {
        return true;
    }
    if secondary >= 1.0 {
        if pk > 40 && pk.abs_diff(pj) <= 2 {
            return true;
        }
        if pj <= 40 && pk > 4 * pj {
            return true;
        }
        if (2..=4).any(|mul| {
            let hp = mul * pj;
            pk.abs_diff(hp) <= (hp / 30).max(2)
        }) {
            return true;
        }
        if (2..=4).any(|mul| {
            let hp = mul * pk;
            pj.abs_diff(hp) <= (hp / 30).max(2)
        }) {
            return true;
        }
    }
    false
}

impl ActiveCluster {
    fn has_ready_work(&self) -> bool {
        self.active_periods.is_empty() || self.active_periods.iter().any(|ps| !ps.waiting)
    }

    fn try_commit_periods_in_order(
        &mut self,
        known_hits: &[InternalHit],
        tested_in_hit: &mut Vec<(usize, usize)>,
        secondary: f64,
        match_score: i32,
    ) {
        let len = self.cluster.cand_periods.len();
        while self.cluster.next_period_commit < len {
            let k = self.cluster.next_period_commit;
            match &self.cluster.period_slot_state[k] {
                PeriodSlotState::Pending => {
                    let (p, _) = self.cluster.cand_periods[k];
                    let expected_q = period_initial_queue(
                        &self.cluster,
                        p,
                        known_hits,
                        tested_in_hit,
                        secondary,
                        match_score,
                    );
                    if expected_q.is_empty() {
                        self.cluster.period_slot_state[k] = PeriodSlotState::Committed;
                        self.cluster.next_period_commit += 1;
                    } else {
                        break;
                    }
                }
                PeriodSlotState::Active => break,
                PeriodSlotState::Done { .. } => {
                    let prev = std::mem::replace(
                        &mut self.cluster.period_slot_state[k],
                        PeriodSlotState::Committed,
                    );
                    let PeriodSlotState::Done {
                        p,
                        init_queue,
                        mut hits,
                    } = prev
                    else {
                        unreachable!()
                    };
                    let expected_q = period_initial_queue(
                        &self.cluster,
                        p,
                        known_hits,
                        tested_in_hit,
                        secondary,
                        match_score,
                    );
                    if !expected_q.is_empty() && expected_q != init_queue {
                        self.cluster.period_slot_state[k] = PeriodSlotState::Pending;
                        break;
                    }
                    if !expected_q.is_empty() {
                        if secondary >= 1.0 {
                            if let Some(eidx) = self.cluster.enclosing_idx {
                                tested_in_hit.push((eidx, p));
                            }
                        }
                        if hits.is_empty() && p > 60 {
                            self.cluster.failed_periods.push(p);
                        } else {
                            self.cluster.cluster_hits.append(&mut hits);
                        }
                    }
                    self.cluster.next_period_commit += 1;
                }
                PeriodSlotState::Committed => {
                    self.cluster.next_period_commit += 1;
                }
            }
        }
    }

    fn refill_periods(
        &mut self,
        known_hits: &[InternalHit],
        tested_in_hit: &mut Vec<(usize, usize)>,
        secondary: f64,
        match_score: i32,
        min_gpu_period: usize,
    ) {
        self.try_commit_periods_in_order(known_hits, tested_in_hit, secondary, match_score);
        let len = self.cluster.cand_periods.len();
        while self.cluster.next_period_commit < len
            && matches!(
                self.cluster.period_slot_state[self.cluster.next_period_commit],
                PeriodSlotState::Pending
            )
        {
            let k = self.cluster.next_period_commit;
            let (p, allow_fold) = self.cluster.cand_periods[k];
            let init_queue = period_initial_queue(
                &self.cluster,
                p,
                known_hits,
                tested_in_hit,
                secondary,
                match_score,
            );
            if init_queue.is_empty() {
                self.cluster.period_slot_state[k] = PeriodSlotState::Committed;
                self.cluster.next_period_commit += 1;
                continue;
            }
            self.cluster.period_slot_state[k] = PeriodSlotState::Active;
            self.active_periods.push(PeriodSlot {
                p_idx: k,
                waiting: false,
                pending_ops: 0,
                init_queue: init_queue.clone(),
                period: PeriodState {
                    p,
                    allow_fold,
                    min_uncovered: p.max(40),
                    cluster_span: self.cluster.cluster_span,
                    queue: init_queue,
                    iters: 0,
                    fail_iters: 0,
                    cur_period_idx: k,
                    active_span_bounds: None,
                    period_hits: Vec::new(),
                },
                cur_span: None,
            });
            break;
        }
        if self.cluster.next_period_commit >= len || self.active_periods.len() >= MAX_CONCURRENT_PERIODS {
            return;
        }
        let k_start = self.cluster.next_period_commit + 1;
        let k_end = (self.cluster.next_period_commit + 16).min(len);
        for k in k_start..k_end {
            if self.active_periods.len() >= MAX_CONCURRENT_PERIODS {
                break;
            }
            if !matches!(self.cluster.period_slot_state[k], PeriodSlotState::Pending) {
                continue;
            }
            let (pk, allow_fold_k) = self.cluster.cand_periods[k];
            if !period_uses_gpu(pk, self.cluster.cluster_span, min_gpu_period) {
                continue;
            }
            let init_queue = period_initial_queue(
                &self.cluster,
                pk,
                known_hits,
                tested_in_hit,
                secondary,
                match_score,
            );
            if init_queue.is_empty() {
                continue;
            }
            let mut conflict = false;
            for j in self.cluster.next_period_commit..k {
                if matches!(self.cluster.period_slot_state[j], PeriodSlotState::Committed) {
                    continue;
                }
                let (pj, _) = self.cluster.cand_periods[j];
                if periods_spec_conflict(pj, pk, secondary) {
                    conflict = true;
                    break;
                }
            }
            if conflict {
                continue;
            }
            self.cluster.period_slot_state[k] = PeriodSlotState::Active;
            self.active_periods.push(PeriodSlot {
                p_idx: k,
                waiting: false,
                pending_ops: 0,
                init_queue: init_queue.clone(),
                period: PeriodState {
                    p: pk,
                    allow_fold: allow_fold_k,
                    min_uncovered: pk.max(40),
                    cluster_span: self.cluster.cluster_span,
                    queue: init_queue,
                    iters: 0,
                    fail_iters: 0,
                    cur_period_idx: k,
                    active_span_bounds: None,
                    period_hits: Vec::new(),
                },
                cur_span: None,
            });
        }
    }

    /// Returns `true` if this active cluster finished completely, `false` if waiting on GPU queue.
    #[allow(clippy::too_many_arguments)]
    fn advance_cluster(
        &mut self,
        runner_idx: usize,
        contig_idx: usize,
        encoded: &[i8],
        cfg: &ScanConfig,
        known_hits: &[InternalHit],
        tested_in_hit: &mut Vec<(usize, usize)>,
        q: &mut WaveBatchQueues,
        min_gpu_period: usize,
    ) -> bool {
        let slot_idx = self.slot_idx;
        loop {
            self.refill_periods(
                known_hits,
                tested_in_hit,
                cfg.secondary,
                cfg.scoring.match_score,
                min_gpu_period,
            );
            if self.cluster.next_period_commit >= self.cluster.cand_periods.len()
                && self.active_periods.is_empty()
            {
                return true;
            }
            let mut made_progress = false;
            let mut i = 0usize;
            while i < self.active_periods.len() {
                if self.active_periods[i].waiting {
                    i += 1;
                    continue;
                }
                let p_idx = self.active_periods[i].p_idx;
                if p_idx > self.cluster.next_period_commit {
                    let expected_q = period_initial_queue(
                        &self.cluster,
                        self.active_periods[i].period.p,
                        known_hits,
                        tested_in_hit,
                        cfg.secondary,
                        cfg.scoring.match_score,
                    );
                    if expected_q.is_empty() || expected_q != self.active_periods[i].init_queue {
                        let ps = self.active_periods.swap_remove(i);
                        if expected_q.is_empty() {
                            self.cluster.period_slot_state[ps.p_idx] = PeriodSlotState::Done {
                                p: ps.period.p,
                                init_queue: expected_q,
                                hits: Vec::new(),
                            };
                        } else {
                            self.cluster.period_slot_state[ps.p_idx] = PeriodSlotState::Pending;
                        }
                        made_progress = true;
                        continue;
                    }
                }
                let mut ps = self.active_periods.swap_remove(i);
                let mut period_finished = false;
                loop {
                    if let Some(mut sp) = ps.cur_span.take() {
                        match sp.step_or_emit(
                            runner_idx,
                            slot_idx,
                            ps.p_idx,
                            contig_idx,
                            encoded,
                            cfg,
                            known_hits,
                            &self.cluster.cluster_hits,
                            q,
                        ) {
                            SpanStepOutcome::Finished => {
                                let hit = sp.result_hit.take();
                                record_period_span_outcome(&mut ps.period, hit);
                                continue;
                            }
                            SpanStepOutcome::Waiting(n_ops) => {
                                ps.pending_ops = n_ops;
                                ps.waiting = n_ops > 0;
                                ps.cur_span = Some(sp);
                                break;
                            }
                        }
                    }

                    if let Some((s, e)) = pop_largest_span(&mut ps.period.queue) {
                        if !can_pop_period_span(
                            ps.period.iters,
                            ps.period.period_hits.len(),
                            ps.period.cluster_span,
                        ) || e <= s
                        {
                            continue;
                        }
                        if !period_uses_gpu(ps.period.p, e - s, min_gpu_period) {
                            ps.period.iters += 1;
                            ps.period.active_span_bounds = Some((s, e));
                            let hit = adv_prof_time(&ADV_PROF_SMALL_P_NS, || {
                                annotate_span_for_period(
                                    contig_idx,
                                    s,
                                    e,
                                    ps.period.p,
                                    ps.period.allow_fold,
                                    encoded,
                                    cfg,
                                    known_hits,
                                    &self.cluster.cluster_hits,
                                )
                            });
                            record_period_span_outcome(&mut ps.period, hit);
                            continue;
                        }
                        let is_full_cluster_span = ps.period.iters == 0
                            && s == self.cluster.cluster.start
                            && e == self.cluster.cluster_end_excl;
                        if is_full_cluster_span {
                            if let Some(cached) =
                                self.cluster.p0_prefetch[ps.period.cur_period_idx].take()
                            {
                                ps.period.iters += 1;
                                if let Some(mut sp) = SpanState::try_init(
                                    s,
                                    e,
                                    ps.period.p,
                                    ps.period.allow_fold,
                                    encoded,
                                    cfg,
                                ) {
                                    sp.phase0_res = Some(cached);
                                    sp.phase = SpanWaitPhase::AfterPhase0;
                                    ps.period.active_span_bounds = Some((s, e));
                                    ps.cur_span = Some(sp);
                                    continue;
                                } else {
                                    ps.period.active_span_bounds = Some((s, e));
                                    record_period_span_outcome(&mut ps.period, None);
                                    continue;
                                }
                            }
                            if let Some(mut sp0) = SpanState::try_init(
                                s,
                                e,
                                ps.period.p,
                                ps.period.allow_fold,
                                encoded,
                                cfg,
                            ) {
                                let k0 = ps.period.cur_period_idx;
                                let c = &mut self.cluster;
                                c.p0_prefetch_started[k0] = true;
                                ps.period.iters += 1;
                                ps.period.active_span_bounds = Some((s, e));
                                sp0.phase = SpanWaitPhase::AfterPhase0;
                                q.phase0.push(sp0.to_phase0_item(
                                    runner_idx,
                                    slot_idx,
                                    contig_idx,
                                    Phase0Role::Single(k0),
                                ));
                                ps.cur_span = Some(sp0);
                                let mut emitted = 1usize;
                                if k0 == c.next_period_commit {
                                    let end_k = (k0 + PRE_SCREEN_WINDOW).min(c.cand_periods.len());
                                    for k in (k0 + 1)..end_k {
                                        let (pk, fold_k) = c.cand_periods[k];
                                        if !period_uses_gpu(pk, c.cluster_span, min_gpu_period)
                                            || c.p0_prefetch_started[k]
                                            || c.p0_prefetch[k].is_some()
                                            || !matches!(
                                                c.period_slot_state[k],
                                                PeriodSlotState::Pending
                                            )
                                        {
                                            continue;
                                        }
                                        let qk = period_initial_queue(
                                            c,
                                            pk,
                                            known_hits,
                                            &[],
                                            cfg.secondary,
                                            cfg.scoring.match_score,
                                        );
                                        if qk.len() != 1
                                            || qk[0] != (c.cluster.start, c.cluster_end_excl)
                                        {
                                            continue;
                                        }
                                        if let Some(sp_k) = SpanState::try_init(
                                            c.cluster.start,
                                            c.cluster_end_excl,
                                            pk,
                                            fold_k,
                                            encoded,
                                            cfg,
                                        ) {
                                            c.p0_prefetch_started[k] = true;
                                            q.phase0.push(sp_k.to_phase0_item(
                                                runner_idx,
                                                slot_idx,
                                                contig_idx,
                                                Phase0Role::Prefetch {
                                                    owner_p_idx: k0,
                                                    target_p_idx: k,
                                                },
                                            ));
                                            emitted += 1;
                                        }
                                    }
                                }
                                ps.pending_ops = emitted;
                                ps.waiting = true;
                                break;
                            } else {
                                ps.period.iters += 1;
                                ps.period.active_span_bounds = Some((s, e));
                                record_period_span_outcome(&mut ps.period, None);
                                continue;
                            }
                        }
                        ps.period.iters += 1;
                        if let Some(sp) =
                            SpanState::try_init(s, e, ps.period.p, ps.period.allow_fold, encoded, cfg)
                        {
                            ps.period.active_span_bounds = Some((s, e));
                            ps.cur_span = Some(sp);
                            continue;
                        } else {
                            ps.period.active_span_bounds = Some((s, e));
                            record_period_span_outcome(&mut ps.period, None);
                            continue;
                        }
                    } else {
                        period_finished = true;
                        break;
                    }
                }
                if period_finished {
                    self.cluster.period_slot_state[ps.p_idx] = PeriodSlotState::Done {
                        p: ps.period.p,
                        init_queue: ps.init_queue,
                        hits: ps.period.period_hits,
                    };
                    made_progress = true;
                } else {
                    self.active_periods.push(ps);
                    let last = self.active_periods.len() - 1;
                    self.active_periods.swap(i, last);
                    i += 1;
                }
            }
            if !made_progress {
                return false;
            }
        }
    }
}

impl ShardRunner {
    fn new(runner_idx: usize, shard: &ClusterShard) -> Self {
        let mut sorted = shard.clusters.clone();
        sorted.sort_by_key(|c| (Reverse(c.end.saturating_sub(c.start)), c.start));
        let k = sorted.len();
        let cluster_meta: Vec<(bool, usize)> = sorted
            .iter()
            .map(|c| {
                let len = c.end.saturating_sub(c.start) + 1;
                let is_sat = is_sat_cluster(len, &c.periods);
                (is_sat, cluster_safety_radius(len, is_sat))
            })
            .collect();
        Self {
            runner_idx,
            contig_idx: shard.contig_idx,
            clusters: sorted,
            cluster_meta,
            slot_state: (0..k).map(|_| ClusterSlotState::Pending).collect(),
            next_commit_idx: 0,
            shard_hits: Vec::new(),
            hit_intervals: Vec::new(),
            min_hit_start: usize::MAX,
            max_hit_end: 0,
            tested_in_hit: Vec::new(),
            committed_tested_len: 0,
            active_clusters: Vec::new(),
            refill_dirty: true,
            refill_blocked_commit: usize::MAX,
            spec_replays: 0,
            finished: k == 0,
        }
    }

    fn has_ready_cluster(&self) -> bool {
        self.active_clusters.iter().any(|ac| ac.has_ready_work())
    }

    fn apply_delivery(&mut self, slot_idx: usize, p_idx: usize, delivery: GpuDelivery) {
        let Some(ac) = self.active_clusters.iter_mut().find(|ac| ac.slot_idx == slot_idx) else {
            return;
        };
        if let GpuDelivery::Phase0Prefetch { target_p_idx, res } = delivery {
            if target_p_idx < ac.cluster.p0_prefetch.len() {
                ac.cluster.p0_prefetch[target_p_idx] = Some(res);
            }
            if let Some(ps) = ac.active_periods.iter_mut().find(|ps| ps.p_idx == p_idx) {
                if ps.pending_ops > 0 {
                    ps.pending_ops -= 1;
                }
                if ps.pending_ops == 0 {
                    ps.waiting = false;
                }
            }
            return;
        }
        let Some(ps) = ac.active_periods.iter_mut().find(|ps| ps.p_idx == p_idx) else {
            return;
        };
        match delivery {
            GpuDelivery::Phase0Prefetch { .. } => unreachable!(),
            GpuDelivery::Phase0(res) => {
                if let Some(ref mut sp) = ps.cur_span {
                    sp.phase0_res = Some(res);
                }
            }
            GpuDelivery::Phase1(res) => {
                if let Some(ref mut sp) = ps.cur_span {
                    sp.phase1_res = Some(res);
                }
            }
            GpuDelivery::PostPolish(motif) => {
                if let Some(ref mut sp) = ps.cur_span {
                    sp.post_polish_res = Some(motif);
                }
            }
            GpuDelivery::Ext { role, res } => {
                if let Some(ref mut sp) = ps.cur_span {
                    match role {
                        ExtRole::Fwd => sp.fwd_ext = Some(res),
                        ExtRole::Bwd => sp.bwd_ext = Some(res),
                    }
                }
            }
            GpuDelivery::Phase3 { raw } => {
                if let Some(ref mut sp) = ps.cur_span {
                    sp.phase3_raw = Some(raw);
                }
            }
        }
        if ps.pending_ops > 0 {
            ps.pending_ops -= 1;
        }
        if ps.pending_ops == 0 {
            ps.waiting = false;
        }
    }

    fn try_commit_in_order(&mut self) {
        while self.next_commit_idx < self.clusters.len() {
            let i = self.next_commit_idx;
            if !matches!(self.slot_state[i], ClusterSlotState::SpeculativeDone { .. }) {
                break;
            }
            let prev = std::mem::replace(&mut self.slot_state[i], ClusterSlotState::Pending);
            let ClusterSlotState::SpeculativeDone {
                hits,
                speculative,
                launch_hits_len,
            } = prev
            else {
                unreachable!()
            };
            const COMMIT_CONFLICT_MARGIN: usize = 64;
            let conflict = if speculative && !self.hit_intervals.is_empty() {
                let _ = launch_hits_len;
                let c = &self.clusters[i];
                let c_s = c.start.saturating_sub(COMMIT_CONFLICT_MARGIN);
                let c_e = c.end.saturating_add(COMMIT_CONFLICT_MARGIN);
                let c_hit = c_e >= self.min_hit_start
                    && c_s <= self.max_hit_end
                    && intervals_overlap(&self.hit_intervals, c_s, c_e);
                c_hit
                    || hits.iter().any(|my_h| {
                        let hs = my_h.start.saturating_sub(COMMIT_CONFLICT_MARGIN);
                        let he = my_h.end.saturating_add(COMMIT_CONFLICT_MARGIN);
                        he >= self.min_hit_start
                            && hs <= self.max_hit_end
                            && intervals_overlap(&self.hit_intervals, hs, he)
                    })
            } else {
                false
            };
            if conflict {
                self.spec_replays += 1;
                self.refill_dirty = true;
                // Keep slot_state[i] as Pending so it re-runs cleanly as next_commit_idx.
                break;
            }
            for h in &hits {
                self.min_hit_start = self.min_hit_start.min(h.start);
                self.max_hit_end = self.max_hit_end.max(h.end);
                insert_merged_interval(&mut self.hit_intervals, h.start, h.end);
            }
            self.shard_hits.extend(hits);
            self.slot_state[i] = ClusterSlotState::Committed;
            self.committed_tested_len = self.tested_in_hit.len();
            self.next_commit_idx += 1;
            self.refill_dirty = true;
        }
    }

    fn try_start_cluster(
        &self,
        slot_idx: usize,
        encoded: &[i8],
        cfg: &ScanConfig,
        speculative: bool,
    ) -> Option<ActiveCluster> {
        let cluster = &self.clusters[slot_idx];
        let n_contig = encoded.len();
        if n_contig == 0 || cluster.start >= n_contig || cluster.start > cluster.end {
            return None;
        }
        let c_len = cluster.end.saturating_sub(cluster.start) + 1;
        if cfg.secondary >= 1.0 && !speculative {
            let engulfed = self.shard_hits.iter().any(|h| {
                cluster.start >= h.start
                    && cluster.end <= h.end
                    && c_len <= h.period
                    && h.tail_score > 2 * (c_len as i32) * cfg.scoring.match_score
            });
            if engulfed {
                return None;
            }
            if cluster_is_already_solved(cluster, &self.shard_hits, cfg.scoring.match_score) {
                return None;
            }
        }
        let cluster_end_excl = (cluster.end + 1).min(n_contig);
        let cluster_span = cluster_end_excl - cluster.start;
        let cand_periods = build_candidate_periods(&cluster.periods, cluster_span, cfg);
        if cand_periods.is_empty() {
            return None;
        }
        let enclosing_idx = if cfg.secondary >= 1.0 && !speculative {
            self.shard_hits.iter().position(|h| {
                h.percent_matches >= 85
                    && overlap_len(h.start, h.end, cluster.start, cluster.end) * 5
                        >= cluster_span * 4
            })
        } else {
            None
        };
        let n_p = cand_periods.len();
        Some(ActiveCluster {
            slot_idx,
            speculative,
            launch_hits_len: self.shard_hits.len(),
            cluster: ClusterState {
                cluster: cluster.clone(),
                cluster_end_excl,
                cluster_span,
                period_slot_state: (0..n_p).map(|_| PeriodSlotState::Pending).collect(),
                p0_prefetch: vec![None; n_p],
                p0_prefetch_started: vec![false; n_p],
                cand_periods,
                next_period_commit: 0,
                enclosing_idx,
                cluster_hits: Vec::new(),
                failed_periods: Vec::new(),
            },
            active_periods: Vec::new(),
        })
    }

    fn refill_active(&mut self, encoded: &[i8], cfg: &ScanConfig) {
        if !self.refill_dirty && !self.active_clusters.is_empty() {
            return;
        }
        let head_pending = self.next_commit_idx < self.clusters.len()
            && matches!(self.slot_state[self.next_commit_idx], ClusterSlotState::Pending);
        if !head_pending
            && !self.active_clusters.is_empty()
            && (self.active_clusters.len() >= 48
                || self.refill_blocked_commit == self.next_commit_idx)
        {
            self.refill_dirty = false;
            return;
        }
        adv_prof_time(&ADV_PROF_REFILL_NS, || self.refill_active_inner(encoded, cfg));
    }

    fn refill_active_inner(&mut self, encoded: &[i8], cfg: &ScanConfig) {
        self.refill_dirty = false;
        self.refill_blocked_commit = usize::MAX;
        let mut started_any = false;

        while self.next_commit_idx < self.clusters.len()
            && matches!(self.slot_state[self.next_commit_idx], ClusterSlotState::Pending)
        {
            let i = self.next_commit_idx;
            if let Some(ac) = self.try_start_cluster(i, encoded, cfg, false) {
                self.slot_state[i] = ClusterSlotState::Active;
                self.active_clusters.push(ac);
                started_any = true;
                break;
            } else {
                self.slot_state[i] = ClusterSlotState::Committed;
                self.next_commit_idx += 1;
                started_any = true;
            }
        }

        if self.next_commit_idx >= self.clusters.len() {
            return;
        }
        let spec_cap = MAX_SHORT_SPEC_PER_SHARD;
        if self.active_clusters.len() >= spec_cap {
            return;
        }

        let mut sat_active: usize = self
            .active_clusters
            .iter()
            .filter(|ac| ac.speculative && self.cluster_meta[ac.slot_idx].0)
            .count();

        let scan_end = (self.next_commit_idx + 256).min(self.clusters.len());
        // Sorted, disjoint merged intervals (each expanded by its own radius) for O(log K) conflict checks.
        let mut earlier_intervals: Vec<(usize, usize)> = Vec::new();
        for j in self.next_commit_idx..scan_end {
            let c_j = &self.clusters[j];
            let (c_j_is_sat, r_j) = self.cluster_meta[j];
            let s_exp = c_j.start.saturating_sub(r_j);
            let e_exp = c_j.end.saturating_add(r_j);
            if j > self.next_commit_idx
                && self.active_clusters.len() < spec_cap
                && matches!(self.slot_state[j], ClusterSlotState::Pending)
            {
                if !(c_j_is_sat && sat_active >= MAX_SAT_SPEC_PER_SHARD) {
                    let hit_r = if c_j_is_sat { 512 } else { 64 };
                    let h_s = c_j.start.saturating_sub(hit_r);
                    let h_e = c_j.end.saturating_add(hit_r);
                    let hit_conflict = !self.hit_intervals.is_empty()
                        && h_e >= self.min_hit_start
                        && h_s <= self.max_hit_end
                        && intervals_overlap(&self.hit_intervals, h_s, h_e);
                    if !hit_conflict && !intervals_overlap(&earlier_intervals, s_exp, e_exp) {
                        if let Some(ac) = self.try_start_cluster(j, encoded, cfg, true) {
                            self.slot_state[j] = ClusterSlotState::Active;
                            self.active_clusters.push(ac);
                            started_any = true;
                            if c_j_is_sat {
                                sat_active += 1;
                            }
                            if self.active_clusters.len() >= spec_cap {
                                break;
                            }
                        } else {
                            self.slot_state[j] = ClusterSlotState::SpeculativeDone {
                                hits: Vec::new(),
                                speculative: true,
                                launch_hits_len: self.shard_hits.len(),
                            };
                            started_any = true;
                        }
                    }
                }
            }
            match &self.slot_state[j] {
                ClusterSlotState::Active => {
                    insert_merged_interval(&mut earlier_intervals, s_exp, e_exp);
                }
                ClusterSlotState::Pending => {
                    insert_merged_interval(
                        &mut earlier_intervals,
                        c_j.start.saturating_sub(64),
                        c_j.end.saturating_add(64),
                    );
                }
                ClusterSlotState::SpeculativeDone { hits, .. } => {
                    for h in hits {
                        insert_merged_interval(
                            &mut earlier_intervals,
                            h.start.saturating_sub(64),
                            h.end.saturating_add(64),
                        );
                    }
                }
                ClusterSlotState::Committed => {}
            }
        }
        if !started_any
            && !self.active_clusters.is_empty()
            && sat_active < MAX_SAT_SPEC_PER_SHARD
            && self.active_clusters.len() < spec_cap
            && !matches!(self.slot_state[self.next_commit_idx], ClusterSlotState::Pending)
        {
            self.refill_blocked_commit = self.next_commit_idx;
        }
    }

    fn advance(
        &mut self,
        encoded: &[i8],
        cfg: &ScanConfig,
        q: &mut WaveBatchQueues,
        min_gpu_period: usize,
    ) {
        if self.finished {
            return;
        }
        loop {
            self.try_commit_in_order();
            let prev_commit = self.next_commit_idx;
            self.refill_active(encoded, cfg);
            if self.next_commit_idx != prev_commit {
                continue;
            }
            if self.next_commit_idx >= self.clusters.len() {
                self.finished = true;
                return;
            }
            let mut any_finished = false;
            let mut i = 0usize;
            while i < self.active_clusters.len() {
                if !self.active_clusters[i].has_ready_work() {
                    i += 1;
                    continue;
                }
                let mut dummy_tested = Vec::new();
                let mut ac = self.active_clusters.swap_remove(i);
                let done = if !ac.speculative {
                    ac.advance_cluster(
                        self.runner_idx,
                        self.contig_idx,
                        encoded,
                        cfg,
                        &self.shard_hits,
                        &mut self.tested_in_hit,
                        q,
                        min_gpu_period,
                    )
                } else {
                    ac.advance_cluster(
                        self.runner_idx,
                        self.contig_idx,
                        encoded,
                        cfg,
                        &[],
                        &mut dummy_tested,
                        q,
                        min_gpu_period,
                    )
                };
                if done {
                    self.slot_state[ac.slot_idx] = ClusterSlotState::SpeculativeDone {
                        hits: ac.cluster.cluster_hits,
                        speculative: ac.speculative,
                        launch_hits_len: ac.launch_hits_len,
                    };
                    any_finished = true;
                } else {
                    self.active_clusters.push(ac);
                    let last = self.active_clusters.len() - 1;
                    self.active_clusters.swap(i, last);
                    i += 1;
                }
            }
            if !any_finished {
                if self.active_clusters.is_empty() {
                    self.refill_dirty = true;
                }
                return;
            }
            self.refill_dirty = true;
            self.try_commit_in_order();
            self.refill_active(encoded, cfg);
            if self.next_commit_idx >= self.clusters.len() {
                self.finished = true;
                return;
            }
        }
    }
}

impl SpanState {
    fn try_init(
        span_start: usize,
        span_end_excl: usize,
        p: usize,
        allow_fold: bool,
        encoded: &[i8],
        cfg: &ScanConfig,
    ) -> Option<Self> {
        let n_contig = encoded.len();
        if span_start >= span_end_excl || span_end_excl > n_contig || p == 0 {
            return None;
        }
        let span = span_end_excl - span_start;
        let pad_start = span_start.saturating_sub(p);
        let pad_end = span_end_excl;
        if pad_end - pad_start < p {
            return None;
        }
        let req_tail = ((cfg.min_copy - 1.0).max(0.25) * (p as f64)).floor() as usize;
        if p > 120
            && req_tail >= 80
            && span < 2 * p
            && !has_tandem_lag_continuity(encoded, span_start, span_end_excl, p, req_tail)
        {
            return None;
        }
        let (core_start, core_end, seed_offsets, n_seeds) =
            compute_seed_core_and_offsets(span_start, span_end_excl, p)?;

        Some(Self {
            span_start,
            span_end_excl,
            p,
            fold: (cfg.secondary >= 1.0) && allow_fold,
            min_tail_score: (cfg.min_score / 4).max(1).min(12),
            pad_start,
            pad_end,
            core_start,
            core_end,
            seed_offsets,
            n_seeds,
            phase0_res: None,
            best_off: seed_offsets[0],
            local_len: 0,
            phase1_res: None,
            final_motif: Vec::new(),
            post_polish_res: None,
            band_w: 0,
            x_drop: 0,
            max_stagnant: 0,
            r_anchor_start: 0,
            fwd_ext: None,
            bwd_ext: None,
            l_anchor_end_pos: 0,
            ext_start: 0,
            ext_end: 0,
            phase3_raw: None,
            phase3_aln: None,
            result_hit: None,
            phase: SpanWaitPhase::Init,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn emit_extend_fwd(
        &mut self,
        runner_idx: usize,
        slot_idx: usize,
        p_idx: usize,
        contig_idx: usize,
        encoded: &[i8],
        cfg: &ScanConfig,
        known_hits: &[InternalHit],
        prev_cluster_hits: &[InternalHit],
        q: &mut WaveBatchQueues,
    ) -> SpanStepOutcome {
        let m = self.final_motif.len();
        if m == 0 || m > cfg.max_period {
            self.result_hit = None;
            self.phase = SpanWaitPhase::DoneFailed;
            return SpanStepOutcome::Finished;
        }
        if is_folded_period_already_covered(
            self.p,
            m,
            self.span_start,
            self.span_end_excl,
            known_hits,
            prev_cluster_hits,
            cfg.secondary,
        ) {
            self.result_hit = None;
            self.phase = SpanWaitPhase::DoneFailed;
            return SpanStepOutcome::Finished;
        }

        let band_w = adaptive_band_width(m);
        let (x_drop, max_stagnant) = compute_xdrop_params(m, &cfg.scoring);
        let n_contig = encoded.len();
        let r_anchor_start =
            (self.core_start + self.best_off).min(self.span_end_excl.saturating_sub(1));
        let r_slice_len = n_contig - r_anchor_start;
        let r_anchor_end = (2 * m)
            .min(self.span_end_excl - r_anchor_start)
            .min(120)
            .clamp(1, r_slice_len);

        self.band_w = band_w.unwrap_or(0);
        self.x_drop = x_drop;
        self.max_stagnant = max_stagnant;
        self.r_anchor_start = r_anchor_start;

        if m <= crate::cuda::MAX_GPU_MOTIF_LEN && r_slice_len > 512 {
            let max_anchor = (2 * m).min(120);
            let can_parallel_bwd = r_anchor_end == max_anchor
                && (r_anchor_start + r_anchor_end) > 512
                && (r_anchor_start + r_anchor_end) <= n_contig;
            q.ext_short.push(ExtItem {
                runner_idx,
                slot_idx,
                p_idx,
                role: ExtRole::Fwd,
                seq_idx: contig_idx,
                slice_start: r_anchor_start,
                slice_len: r_slice_len,
                anchor_end: r_anchor_end,
                motif: self.final_motif.clone(),
                band_half_width: self.band_w,
                reverse_seq: false,
                x_drop,
                max_stagnant,
            });
            if can_parallel_bwd {
                let l_anchor_end_pos = r_anchor_start + r_anchor_end;
                self.l_anchor_end_pos = l_anchor_end_pos;
                let rev_motif: Vec<i8> = self.final_motif.iter().copied().rev().collect();
                q.ext_short.push(ExtItem {
                    runner_idx,
                    slot_idx,
                    p_idx,
                    role: ExtRole::Bwd,
                    seq_idx: contig_idx,
                    slice_start: 0,
                    slice_len: l_anchor_end_pos,
                    anchor_end: r_anchor_end,
                    motif: rev_motif,
                    band_half_width: self.band_w,
                    reverse_seq: true,
                    x_drop,
                    max_stagnant,
                });
                self.phase = SpanWaitPhase::AfterExtendBoth;
                SpanStepOutcome::Waiting(2)
            } else {
                self.phase = SpanWaitPhase::AfterExtendFwd;
                SpanStepOutcome::Waiting(1)
            }
        } else {
            self.fwd_ext = Some(extend_border_xdrop(
                &encoded[r_anchor_start..n_contig],
                &self.final_motif,
                r_anchor_end,
                &cfg.scoring,
                x_drop,
                max_stagnant,
                band_w,
            ));
            self.phase = SpanWaitPhase::AfterExtendFwd;
            self.step_or_emit(
                runner_idx,
                slot_idx,
                p_idx,
                contig_idx,
                encoded,
                cfg,
                known_hits,
                prev_cluster_hits,
                q,
            )
        }
    }

    fn emit_phase3(
        &mut self,
        runner_idx: usize,
        slot_idx: usize,
        p_idx: usize,
        contig_idx: usize,
        encoded: &[i8],
        cfg: &ScanConfig,
        q: &mut WaveBatchQueues,
    ) -> SpanStepOutcome {
        let m_final = self.final_motif.len();
        let ext_len = self.ext_end.saturating_sub(self.ext_start);
        if m_final == 0 || m_final > cfg.max_period || ext_len < m_final {
            self.phase = SpanWaitPhase::DoneFailed;
            return SpanStepOutcome::Finished;
        }
        let final_bw = adaptive_band_width(m_final);
        if ((ext_len >= 160 && m_final >= 16) || ext_len >= 512)
            && ext_len <= 262_144
            && m_final <= crate::cuda::MAX_GPU_MOTIF_LEN
        {
            let item = Phase3Item {
                runner_idx,
                slot_idx,
                p_idx,
                seq_idx: contig_idx,
                start: self.ext_start,
                len: ext_len,
                motif: self.final_motif.clone(),
                band_half_width: final_bw.unwrap_or(0),
            };
            if ext_len < 8192 {
                q.p3_short.push(item);
            } else {
                q.p3_long.push(item);
            }
            self.phase = SpanWaitPhase::AfterPhase3;
            return SpanStepOutcome::Waiting(1);
        }
        let final_seq = &encoded[self.ext_start..self.ext_end];
        self.phase3_aln = Some(adv_prof_time(&ADV_PROF_CPU_P3_NS, || {
            cyclic_dp_align_checkpointed_banded(
                final_seq,
                &self.final_motif,
                &cfg.scoring,
                512,
                final_bw,
            )
        }));
        self.phase = SpanWaitPhase::AfterPhase3;
        self.finalize_phase3(contig_idx, encoded, cfg)
    }

    fn finalize_phase3(
        &mut self,
        contig_idx: usize,
        encoded: &[i8],
        cfg: &ScanConfig,
    ) -> SpanStepOutcome {
        adv_prof_time(&ADV_PROF_FIN_P3_NS, || {
            self.finalize_phase3_inner(contig_idx, encoded, cfg)
        })
    }

    fn finalize_phase3_inner(
        &mut self,
        contig_idx: usize,
        encoded: &[i8],
        cfg: &ScanConfig,
    ) -> SpanStepOutcome {
        let m_final = self.final_motif.len();
        let raw_start = self.ext_start;
        let raw_end = self.ext_end;
        let final_bw = adaptive_band_width(m_final);
        let aln_banded = if let Some(a) = self.phase3_aln.take() {
            a
        } else {
            let raw = self.phase3_raw.take().unwrap();
            crate::cuda::decode_checkpoint_raw_no_cigar(
                &raw,
                &encoded[raw_start..raw_end],
                &self.final_motif,
                &cfg.scoring,
                final_bw,
            )
        };
        let (ext_start, ext_end, aln) = match trim_and_verify_phase3_alignment(
            encoded,
            raw_start,
            raw_end,
            &self.final_motif,
            final_bw,
            self.fwd_ext.unwrap(),
            self.bwd_ext.unwrap(),
            aln_banded,
            cfg,
            None,
        ) {
            Ok(v) => v,
            Err(_) => {
                self.result_hit = None;
                self.phase = SpanWaitPhase::DoneFailed;
                return SpanStepOutcome::Finished;
            }
        };
        let final_seq = &encoded[ext_start..ext_end];
        if aln.score < cfg.min_score || aln.copy_number < cfg.min_copy || aln.pct_matches < 60 {
            self.result_hit = None;
            self.phase = SpanWaitPhase::DoneFailed;
            return SpanStepOutcome::Finished;
        }
        let (_, tail_score) =
            split_copy1_and_tail_score(final_seq, &aln.ops, m_final, &cfg.scoring);
        if tail_score < self.min_tail_score {
            self.result_hit = None;
            self.phase = SpanWaitPhase::DoneFailed;
            return SpanStepOutcome::Finished;
        }
        if aln.copy_number < 2.0 {
            let excess_score = aln.score - cfg.scoring.match_score * (m_final as i32);
            let min_excess = (cfg.min_score / 2).max(1);
            if excess_score < min_excess {
                self.result_hit = None;
                self.phase = SpanWaitPhase::DoneFailed;
                return SpanStepOutcome::Finished;
            }
        }
        let rotated_motif: Vec<i8> = if aln.start_j > 0 && aln.start_j < m_final {
            let mut r = Vec::with_capacity(m_final);
            r.extend_from_slice(&self.final_motif[aln.start_j..]);
            r.extend_from_slice(&self.final_motif[..aln.start_j]);
            r
        } else {
            self.final_motif.clone()
        };
        let motif_str = booth_canonicalize(&decode_seq_bytes(&rotated_motif));
        let seq_str = decode_seq_bytes(final_seq);
        let (nt_counts, entropy) = compute_nt_composition_and_entropy(final_seq);
        let has_higher_order_structure = if aln.pct_matches >= 85 {
            detect_higher_order_structure(final_seq, &aln.ops, m_final)
        } else {
            true
        };
        let cigar = if cfg.skip_cigar {
            ".".to_string()
        } else if aln.cigar.is_empty() {
            ops_to_cigar(&aln.ops, m_final)
        } else {
            aln.cigar
        };
        self.result_hit = Some(InternalHit {
            contig_idx,
            start: ext_start,
            end: ext_end - 1,
            period: m_final,
            copy_number: aln.copy_number,
            consensus_size: m_final,
            percent_matches: aln.pct_matches,
            percent_indels: aln.pct_indels,
            score: aln.score,
            tail_score,
            nt_counts,
            entropy,
            has_higher_order_structure,
            motif: motif_str,
            sequence: seq_str,
            cigar,
        });
        self.phase = SpanWaitPhase::DoneHit;
        SpanStepOutcome::Finished
    }

    #[inline]
    fn to_phase0_item(
        &self,
        runner_idx: usize,
        slot_idx: usize,
        contig_idx: usize,
        role: Phase0Role,
    ) -> Phase0Item {
        let p = self.p;
        let win_start = self.core_start.saturating_sub(2 * p).max(self.pad_start);
        let win_end = (self.core_end + 2 * p).min(self.pad_end);
        Phase0Item {
            runner_idx,
            slot_idx,
            role,
            seq_idx: contig_idx,
            win_start,
            win_len: win_end - win_start,
            core_rel_start: self.core_start - win_start,
            core_len: self.core_end - self.core_start,
            period: p,
            seed_bw: adaptive_band_width(p).unwrap_or(0),
            n_seeds: self.n_seeds,
            fold: self.fold,
            seed_offsets: self.seed_offsets,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn step_or_emit(
        &mut self,
        runner_idx: usize,
        slot_idx: usize,
        p_idx: usize,
        contig_idx: usize,
        encoded: &[i8],
        cfg: &ScanConfig,
        known_hits: &[InternalHit],
        prev_cluster_hits: &[InternalHit],
        q: &mut WaveBatchQueues,
    ) -> SpanStepOutcome {
        let p = self.p;

        match self.phase {
            SpanWaitPhase::Init => {
                q.phase0.push(self.to_phase0_item(
                    runner_idx,
                    slot_idx,
                    contig_idx,
                    Phase0Role::Single(p_idx),
                ));
                self.phase = SpanWaitPhase::AfterPhase0;
                SpanStepOutcome::Waiting(1)
            }
            SpanWaitPhase::AfterPhase0 => {
                let r = self.phase0_res.take().unwrap();
                if r.status == 0 {
                    self.result_hit = None;
                    self.phase = SpanWaitPhase::DoneFailed;
                    return SpanStepOutcome::Finished;
                }
                self.best_off = r.best_off;
                let seed_pos = self.core_start + r.best_off;
                let raw_ls = seed_pos.saturating_sub(2 * p).max(self.pad_start);
                let raw_le = (seed_pos + 3 * p).min(self.pad_end);
                let (local_start, local_end) = if raw_le > raw_ls && raw_le - raw_ls >= p {
                    (raw_ls, raw_le)
                } else {
                    (self.core_start, self.core_end)
                };
                let raw_ss = seed_pos.saturating_sub(p).max(self.pad_start);
                let raw_se = (seed_pos + 2 * p).min(self.pad_end);
                let (short_start, short_end) = if raw_se > raw_ss && raw_se - raw_ss >= p {
                    (raw_ss, raw_se)
                } else {
                    (local_start, local_end)
                };
                let local_len = local_end - local_start;
                self.local_len = local_len;

                let core_slice = &encoded[self.core_start..self.core_end];
                let best_seed = core_slice[r.best_off..r.best_off + p].to_vec();
                let cand_len = r.seed_cand_len.clamp(1, p);
                let seed_cand = best_seed[..cand_len].to_vec();

                if r.status == 2 {
                    self.final_motif = seed_cand;
                    self.emit_extend_fwd(
                        runner_idx,
                        slot_idx,
                        p_idx,
                        contig_idx,
                        encoded,
                        cfg,
                        known_hits,
                        prev_cluster_hits,
                        q,
                    )
                } else {
                    q.phase1.push(Phase1Item::Phase1 {
                        runner_idx,
                        slot_idx,
                        p_idx,
                        seq_idx: contig_idx,
                        local_start,
                        local_len,
                        short_is_local: short_start == local_start && short_end == local_end,
                        s_short_seed: r.s_short_seed,
                        best_seed,
                        seed_cand,
                        fold: self.fold,
                    });
                    self.phase = SpanWaitPhase::AfterPhase1;
                    SpanStepOutcome::Waiting(1)
                }
            }
            SpanWaitPhase::AfterPhase1 => {
                if let Some(chosen_motif) = self.phase1_res.take().unwrap() {
                    self.final_motif = chosen_motif;
                    self.emit_extend_fwd(
                        runner_idx,
                        slot_idx,
                        p_idx,
                        contig_idx,
                        encoded,
                        cfg,
                        known_hits,
                        prev_cluster_hits,
                        q,
                    )
                } else {
                    self.result_hit = None;
                    self.phase = SpanWaitPhase::DoneFailed;
                    SpanStepOutcome::Finished
                }
            }
            SpanWaitPhase::AfterExtendBoth => {
                let fwd_ext = self.fwd_ext.unwrap();
                let n_contig = encoded.len();
                let ext_end = (self.r_anchor_start + fwd_ext.extend_len).min(n_contig);
                if ext_end <= self.r_anchor_start {
                    self.result_hit = None;
                    self.phase = SpanWaitPhase::DoneFailed;
                    return SpanStepOutcome::Finished;
                }
                self.ext_end = ext_end;
                self.phase = SpanWaitPhase::AfterExtendBwd;
                self.step_or_emit(
                    runner_idx,
                    slot_idx,
                    p_idx,
                    contig_idx,
                    encoded,
                    cfg,
                    known_hits,
                    prev_cluster_hits,
                    q,
                )
            }
            SpanWaitPhase::AfterExtendFwd => {
                let fwd_ext = self.fwd_ext.unwrap();
                let n_contig = encoded.len();
                let ext_end = (self.r_anchor_start + fwd_ext.extend_len).min(n_contig);
                if ext_end <= self.r_anchor_start {
                    self.result_hit = None;
                    self.phase = SpanWaitPhase::DoneFailed;
                    return SpanStepOutcome::Finished;
                }
                self.ext_end = ext_end;
                let m = self.final_motif.len();
                let rev_motif: Vec<i8> = self.final_motif.iter().copied().rev().collect();
                let l_anchor_len = (2 * m)
                    .min(ext_end.saturating_sub(self.r_anchor_start))
                    .min(120)
                    .clamp(1, ext_end);
                let l_anchor_end_pos = (self.r_anchor_start + l_anchor_len).min(ext_end);
                self.l_anchor_end_pos = l_anchor_end_pos;

                if m <= crate::cuda::MAX_GPU_MOTIF_LEN && l_anchor_end_pos > 512 {
                    q.ext_short.push(ExtItem {
                        runner_idx,
                        slot_idx,
                        p_idx,
                        role: ExtRole::Bwd,
                        seq_idx: contig_idx,
                        slice_start: 0,
                        slice_len: l_anchor_end_pos,
                        anchor_end: l_anchor_len,
                        motif: rev_motif,
                        band_half_width: self.band_w,
                        reverse_seq: true,
                        x_drop: self.x_drop,
                        max_stagnant: self.max_stagnant,
                    });
                    self.phase = SpanWaitPhase::AfterExtendBwd;
                    SpanStepOutcome::Waiting(1)
                } else {
                    let band_w = (self.band_w > 0).then_some(self.band_w);
                    self.bwd_ext = Some(extend_border_xdrop_rev(
                        encoded,
                        l_anchor_end_pos,
                        &rev_motif,
                        l_anchor_len,
                        &cfg.scoring,
                        self.x_drop,
                        self.max_stagnant,
                        band_w,
                    ));
                    self.phase = SpanWaitPhase::AfterExtendBwd;
                    self.step_or_emit(
                        runner_idx,
                        slot_idx,
                        p_idx,
                        contig_idx,
                        encoded,
                        cfg,
                        known_hits,
                        prev_cluster_hits,
                        q,
                    )
                }
            }
            SpanWaitPhase::AfterExtendBwd => {
                let fwd_ext = self.fwd_ext.unwrap();
                let bwd_ext = self.bwd_ext.unwrap();
                let m = self.final_motif.len();
                let ext_end = self.ext_end;
                let ext_start = self.l_anchor_end_pos.saturating_sub(bwd_ext.extend_len);
                if ext_start >= ext_end || ext_end - ext_start < m {
                    self.result_hit = None;
                    self.phase = SpanWaitPhase::DoneFailed;
                    return SpanStepOutcome::Finished;
                }
                let ext_len = ext_end - ext_start;
                let min_ext_len = ((cfg.min_copy * 0.85) * (m as f64)).floor() as usize;
                if ext_len < min_ext_len.max(m) {
                    self.result_hit = None;
                    self.phase = SpanWaitPhase::DoneFailed;
                    return SpanStepOutcome::Finished;
                }
                if cfg.secondary >= 1.0 {
                    let upper_bound_score = fwd_ext.peak_score.saturating_add(bwd_ext.peak_score);
                    let dominated_before_p3 = known_hits.iter().any(|h| {
                        h.start <= ext_start.saturating_add(20)
                            && h.end.saturating_add(20) >= ext_end.saturating_sub(1)
                            && h.tail_score > upper_bound_score
                    });
                    if dominated_before_p3 {
                        self.result_hit = None;
                        self.phase = SpanWaitPhase::DoneFailed;
                        return SpanStepOutcome::Finished;
                    }
                }
                self.ext_start = ext_start;
                if ext_len > 2 * self.local_len {
                    let polish_cap = (10 * m).max(1000).min(ext_len);
                    let ps = ext_start + (ext_len - polish_cap) / 2;
                    let eval_len = ext_len.min(4000);
                    let es = ext_start + (ext_len - eval_len) / 2;
                    q.phase1.push(Phase1Item::PostPolish {
                        runner_idx,
                        slot_idx,
                        p_idx,
                        seq_idx: contig_idx,
                        polish_start: ps,
                        polish_len: polish_cap,
                        eval_start: es,
                        eval_len,
                        init_motif: self.final_motif.clone(),
                        init_band_w: self.band_w,
                        fold: self.fold,
                        max_period: cfg.max_period,
                    });
                    self.phase = SpanWaitPhase::AfterPostPolish;
                    SpanStepOutcome::Waiting(1)
                } else {
                    self.emit_phase3(runner_idx, slot_idx, p_idx, contig_idx, encoded, cfg, q)
                }
            }
            SpanWaitPhase::AfterPostPolish => {
                self.final_motif = self.post_polish_res.take().unwrap();
                self.emit_phase3(runner_idx, slot_idx, p_idx, contig_idx, encoded, cfg, q)
            }
            SpanWaitPhase::AfterPhase3 => self.finalize_phase3(contig_idx, encoded, cfg),
            SpanWaitPhase::DoneFailed | SpanWaitPhase::DoneHit => SpanStepOutcome::Finished,
        }
    }
}

fn pack_unique_motifs<'a, I: Iterator<Item = &'a [i8]>>(iter: I) -> (Vec<&'a [i8]>, Vec<usize>) {
    let mut uniq: crate::cuda::FxHashMap<&'a [i8], usize> = crate::cuda::FxHashMap::default();
    let mut motifs: Vec<&'a [i8]> = Vec::new();
    let mut mapping: Vec<usize> = Vec::new();
    for m in iter {
        let idx = *uniq.entry(m).or_insert_with(|| {
            let id = motifs.len();
            motifs.push(m);
            id
        });
        mapping.push(idx);
    }
    (motifs, mapping)
}

fn run_phase0_cpu(
    it: &Phase0Item,
    encoded_refs: &[&[i8]],
    strict_params: &ScoringParams,
    relaxed_params: &ScoringParams,
) -> crate::cuda::Phase0GpuResult {
    let p = it.period;
    let win = &encoded_refs[it.seq_idx][it.win_start..it.win_start + it.win_len];
    let core = &win[it.core_rel_start..it.core_rel_start + it.core_len];
    let seed_bw = (it.seed_bw > 0).then_some(it.seed_bw);
    let lazy_thresh = 0.8 * (strict_params.match_score as f64);
    let self_strict = strict_params.match_score * (p as i32);
    let self_rel = relaxed_params.match_score * (p as i32);

    let mut best_off = it.seed_offsets[0];
    let mut best_ss = f64::NEG_INFINITY;
    let mut best_rs = f64::NEG_INFINITY;
    let mut best_strict_raw = None;
    for si in 0..it.n_seeds {
        let off = it.seed_offsets[si];
        let loc_s = off.saturating_sub(p);
        let loc_e = (off + 2 * p).min(it.core_len);
        let tail_len = loc_e.saturating_sub(loc_s).saturating_sub(p);
        let mut strict_raw_opt = None;
        let (ss, rs) = if tail_len > 0 {
            let cand = &core[off..off + p];
            let loc_slice = &core[loc_s..loc_e];
            let raw_s = cyclic_dp_forward_2row(loc_slice, cand, strict_params, seed_bw).score;
            strict_raw_opt = Some(raw_s);
            let ss_val = (raw_s - self_strict) as f64 / (tail_len as f64);
            let rs_val = if ss_val < lazy_thresh {
                let raw_r = cyclic_dp_forward_2row(loc_slice, cand, relaxed_params, seed_bw).score;
                (raw_r - self_rel) as f64 / (tail_len as f64)
            } else {
                ss_val
            };
            (ss_val, rs_val)
        } else {
            (0.0, 0.0)
        };
        if ss > best_ss + 1e-9 || ((ss - best_ss).abs() <= 1e-9 && rs > best_rs) {
            best_ss = ss;
            best_rs = rs;
            best_off = off;
            best_strict_raw = strict_raw_opt;
        }
    }
    if best_ss < 0.0 && best_rs < 0.55 {
        return crate::cuda::Phase0GpuResult {
            status: 0,
            best_off,
            s_short_seed: 0,
            seed_cand_len: p,
        };
    }

    let seed_pos = it.core_rel_start + best_off;
    let raw_ls = seed_pos.saturating_sub(2 * p);
    let raw_le = (seed_pos + 3 * p).min(it.win_len);
    let (ls, le) = if raw_le > raw_ls && raw_le - raw_ls >= p {
        (raw_ls, raw_le)
    } else {
        (it.core_rel_start, it.core_rel_start + it.core_len)
    };
    let raw_ss = seed_pos.saturating_sub(p);
    let raw_se = (seed_pos + 2 * p).min(it.win_len);
    let (ss_s, ss_e) = if raw_se > raw_ss && raw_se - raw_ss >= p {
        (raw_ss, raw_se)
    } else {
        (ls, le)
    };
    let best_cand = &core[best_off..best_off + p];
    let cand_len = if it.fold {
        let (per, pl) = is_periodic_seq(best_cand);
        if per && pl > 0 { pl } else { p }
    } else {
        p
    };
    let sw_s = it.core_rel_start + best_off.saturating_sub(p);
    let sw_e = it.core_rel_start + (best_off + 2 * p).min(it.core_len);
    let s_short_seed = if let (true, Some(raw)) =
        (cand_len == p && ss_s == sw_s && ss_e == sw_e, best_strict_raw)
    {
        raw
    } else {
        cyclic_dp_forward_2row(
            &win[ss_s..ss_e],
            &best_cand[..cand_len],
            strict_params,
            adaptive_band_width(cand_len),
        )
        .score
    };
    let short_len = ss_e - ss_s;
    let fast_path_ok = if cand_len == p {
        let stail = short_len.saturating_sub(p);
        stail >= (p / 2).max(1)
            && ((s_short_seed - self_strict) as f64)
                >= 0.85 * (strict_params.match_score as f64) * (stail as f64)
    } else {
        let max_s = (strict_params.match_score as f64) * (short_len as f64);
        max_s > 0.0 && (s_short_seed as f64) >= 0.85 * max_s
    };
    crate::cuda::Phase0GpuResult {
        status: if fast_path_ok { 2 } else { 1 },
        best_off,
        s_short_seed,
        seed_cand_len: cand_len,
    }
}

fn dispatch_phase0_queue(
    items: &[Phase0Item],
    encoded_refs: &[&[i8]],
    strict_params: &ScoringParams,
    relaxed_params: &ScoringParams,
    backend: &crate::cuda::CudaBackend,
    cpu_pool: &rayon::ThreadPool,
    min_gpu_n: usize,
) -> Result<(Vec<crate::cuda::Phase0GpuResult>, usize), String> {
    if items.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let mut gpu_elig_idx: Vec<usize> = Vec::with_capacity(items.len());
    let mut cpu_only_idx: Vec<usize> = Vec::new();
    for (i, it) in items.iter().enumerate() {
        if it.period <= crate::cuda::MAX_GPU_MOTIF_LEN {
            gpu_elig_idx.push(i);
        } else {
            cpu_only_idx.push(i);
        }
    }
    if gpu_elig_idx.len() < min_gpu_n {
        let out: Vec<crate::cuda::Phase0GpuResult> = if items.len() >= 4 {
            cpu_pool.install(|| {
                items
                    .par_iter()
                    .map(|it| run_phase0_cpu(it, encoded_refs, strict_params, relaxed_params))
                    .collect()
            })
        } else {
            items
                .iter()
                .map(|it| run_phase0_cpu(it, encoded_refs, strict_params, relaxed_params))
                .collect()
        };
        return Ok((out, 0));
    }

    let tasks: Vec<crate::cuda::Phase0GpuTask> = gpu_elig_idx
        .iter()
        .map(|&i| {
            let it = &items[i];
            crate::cuda::Phase0GpuTask {
                seq_idx: it.seq_idx,
                win_start: it.win_start,
                win_len: it.win_len,
                core_rel_start: it.core_rel_start,
                core_len: it.core_len,
                period: it.period,
                seed_bw: it.seed_bw,
                n_seeds: it.n_seeds,
                fold: it.fold,
                seed_offsets: it.seed_offsets,
            }
        })
        .collect();
    let gpu_res =
        backend.phase0_seed_screen_batch(encoded_refs, &tasks, strict_params, relaxed_params)?;
    let mut out = vec![crate::cuda::Phase0GpuResult::default(); items.len()];
    let gpu_cnt = gpu_elig_idx.len();
    for (&i, r) in gpu_elig_idx.iter().zip(gpu_res.into_iter()) {
        out[i] = r;
    }
    if cpu_only_idx.len() >= 4 {
        let c_res: Vec<(usize, crate::cuda::Phase0GpuResult)> = cpu_pool.install(|| {
            cpu_only_idx
                .par_iter()
                .map(|&i| (i, run_phase0_cpu(&items[i], encoded_refs, strict_params, relaxed_params)))
                .collect()
        });
        for (i, r) in c_res {
            out[i] = r;
        }
    } else {
        for i in cpu_only_idx {
            out[i] = run_phase0_cpu(&items[i], encoded_refs, strict_params, relaxed_params);
        }
    }
    Ok((out, gpu_cnt))
}

enum Phase1Outcome {
    Phase1(Option<Vec<i8>>),
    PostPolish(Vec<i8>),
}

fn pick_phase1_candidate(
    seed_cand: Vec<i8>,
    relaxed_motif: Vec<i8>,
    strict_motif: Vec<i8>,
    s_seed: i32,
    s_rel_opt: Option<i32>,
    s_strict_opt: Option<i32>,
) -> Option<Vec<i8>> {
    let s_rel = if relaxed_motif.is_empty() {
        i32::MIN
    } else if relaxed_motif == seed_cand {
        s_seed
    } else {
        s_rel_opt.unwrap()
    };
    let s_strict = if strict_motif.is_empty() {
        i32::MIN
    } else if strict_motif == relaxed_motif {
        s_rel
    } else if strict_motif == seed_cand {
        s_seed
    } else {
        s_strict_opt.unwrap()
    };
    let (chosen_score, chosen_motif) =
        if !strict_motif.is_empty() && s_strict >= s_rel && s_strict >= s_seed {
            (s_strict, strict_motif)
        } else if !relaxed_motif.is_empty() && s_rel >= s_seed {
            (s_rel, relaxed_motif)
        } else {
            (s_seed, seed_cand)
        };
    if chosen_score <= 0 {
        None
    } else {
        Some(chosen_motif)
    }
}

fn dispatch_phase1_queue(
    items: &[Phase1Item],
    encoded_refs: &[&[i8]],
    strict_params: &ScoringParams,
    relaxed_params: &ScoringParams,
    backend: &crate::cuda::CudaBackend,
    cpu_pool: &rayon::ThreadPool,
    min_gpu_n: usize,
) -> Result<(Vec<Phase1Outcome>, usize), String> {
    if items.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let run_cpu_one = |it: &Phase1Item| -> Phase1Outcome {
        match it {
            Phase1Item::Phase1 {
                seq_idx,
                local_start,
                local_len,
                short_is_local,
                s_short_seed,
                best_seed,
                seed_cand,
                fold,
                ..
            } => {
                let loc = &encoded_refs[*seq_idx][*local_start..*local_start + *local_len];
                let relaxed_motif = refine_motif_cyclic_opts(loc, best_seed, relaxed_params, 2, *fold);
                let strict_motif = if !relaxed_motif.is_empty() {
                    refine_motif_cyclic_opts(loc, &relaxed_motif, strict_params, 1, *fold)
                } else {
                    Vec::new()
                };
                let s_seed = if *short_is_local {
                    *s_short_seed
                } else {
                    cyclic_dp_forward_2row(loc, seed_cand, strict_params, adaptive_band_width(seed_cand.len())).score
                };
                let s_rel_opt = (!relaxed_motif.is_empty() && relaxed_motif != *seed_cand).then(|| {
                    cyclic_dp_forward_2row(
                        loc,
                        &relaxed_motif,
                        strict_params,
                        adaptive_band_width(relaxed_motif.len()),
                    )
                    .score
                });
                let s_strict_opt = (!strict_motif.is_empty()
                    && strict_motif != relaxed_motif
                    && strict_motif != *seed_cand)
                    .then(|| {
                        cyclic_dp_forward_2row(
                            loc,
                            &strict_motif,
                            strict_params,
                            adaptive_band_width(strict_motif.len()),
                        )
                        .score
                    });
                Phase1Outcome::Phase1(pick_phase1_candidate(
                    seed_cand.clone(),
                    relaxed_motif,
                    strict_motif,
                    s_seed,
                    s_rel_opt,
                    s_strict_opt,
                ))
            }
            Phase1Item::PostPolish {
                seq_idx,
                polish_start,
                polish_len,
                eval_start,
                eval_len,
                init_motif,
                init_band_w,
                fold,
                max_period,
                ..
            } => {
                let pol = &encoded_refs[*seq_idx][*polish_start..*polish_start + *polish_len];
                let repol = refine_motif_cyclic_opts(pol, init_motif, strict_params, 1, *fold);
                if !repol.is_empty() && repol.len() <= *max_period && repol != *init_motif {
                    let ev = &encoded_refs[*seq_idx][*eval_start..*eval_start + *eval_len];
                    let s_old = cyclic_dp_forward_2row(
                        ev,
                        init_motif,
                        strict_params,
                        (*init_band_w > 0).then_some(*init_band_w),
                    )
                    .score;
                    let s_new = cyclic_dp_forward_2row(
                        ev,
                        &repol,
                        strict_params,
                        adaptive_band_width(repol.len()),
                    )
                    .score;
                    if s_new > s_old {
                        return Phase1Outcome::PostPolish(repol);
                    }
                }
                Phase1Outcome::PostPolish(init_motif.clone())
            }
        }
    };

    if items.len() < min_gpu_n {
        let out = if items.len() >= 4 {
            cpu_pool.install(|| items.par_iter().map(run_cpu_one).collect())
        } else {
            items.iter().map(run_cpu_one).collect()
        };
        return Ok((out, 0));
    }

    // Staged device-resident motif refinement: Stage 1 (Phase1 2x relaxed / PostPolish 1x strict)
    // followed immediately by Stage 2 (Phase1 1x strict) while keeping d_seqs resident on GPU.
    let staged_tasks: Vec<crate::cuda::StagedRefineGpuTask> = items
        .iter()
        .map(|it| match it {
            Phase1Item::Phase1 {
                seq_idx,
                local_start,
                local_len,
                best_seed,
                fold,
                ..
            } => crate::cuda::StagedRefineGpuTask {
                seq_idx: *seq_idx,
                start: *local_start,
                len: *local_len,
                init_motif: best_seed.clone(),
                iters: 2,
                fold_periodicity: *fold,
                is_relaxed: true,
                strict_followup: true,
            },
            Phase1Item::PostPolish {
                seq_idx,
                polish_start,
                polish_len,
                init_motif,
                fold,
                ..
            } => crate::cuda::StagedRefineGpuTask {
                seq_idx: *seq_idx,
                start: *polish_start,
                len: *polish_len,
                init_motif: init_motif.clone(),
                iters: 1,
                fold_periodicity: *fold,
                is_relaxed: false,
                strict_followup: false,
            },
        })
        .collect();
    let staged_res = backend.refine_motif_cyclic_batch_staged(
        encoded_refs,
        &staged_tasks,
        strict_params,
        relaxed_params,
    )?;
    let mut step1_res: Vec<Vec<i8>> = Vec::with_capacity(items.len());
    let mut strict_motifs: Vec<Vec<i8>> = Vec::with_capacity(items.len());
    for o in staged_res {
        step1_res.push(o.stage1_motif);
        strict_motifs.push(o.stage2_motif);
    }

    // Step 3: One combined strict forward DP evaluation batch for all surviving candidate motifs.
    struct FwdSpec<'a> {
        seq_idx: usize,
        start: usize,
        len: usize,
        motif: &'a [i8],
        band_half_width: usize,
    }
    let mut fwd_specs: Vec<FwdSpec<'_>> = Vec::with_capacity(items.len() * 3);
    // Store per-item indices into `fwd_specs`: [slot0, slot1, slot2]
    let mut eval_slots: Vec<[Option<usize>; 3]> = vec![[None; 3]; items.len()];
    for (i, it) in items.iter().enumerate() {
        match it {
            Phase1Item::Phase1 {
                seq_idx,
                local_start,
                local_len,
                short_is_local,
                seed_cand,
                ..
            } => {
                if !*short_is_local {
                    eval_slots[i][0] = Some(fwd_specs.len());
                    fwd_specs.push(FwdSpec {
                        seq_idx: *seq_idx,
                        start: *local_start,
                        len: *local_len,
                        motif: seed_cand.as_slice(),
                        band_half_width: adaptive_band_width(seed_cand.len()).unwrap_or(0),
                    });
                }
                let rel = &step1_res[i];
                if !rel.is_empty() && rel.as_slice() != seed_cand.as_slice() {
                    eval_slots[i][1] = Some(fwd_specs.len());
                    fwd_specs.push(FwdSpec {
                        seq_idx: *seq_idx,
                        start: *local_start,
                        len: *local_len,
                        motif: rel.as_slice(),
                        band_half_width: adaptive_band_width(rel.len()).unwrap_or(0),
                    });
                }
                let st = &strict_motifs[i];
                if !st.is_empty()
                    && st.as_slice() != rel.as_slice()
                    && st.as_slice() != seed_cand.as_slice()
                {
                    eval_slots[i][2] = Some(fwd_specs.len());
                    fwd_specs.push(FwdSpec {
                        seq_idx: *seq_idx,
                        start: *local_start,
                        len: *local_len,
                        motif: st.as_slice(),
                        band_half_width: adaptive_band_width(st.len()).unwrap_or(0),
                    });
                }
            }
            Phase1Item::PostPolish {
                seq_idx,
                eval_start,
                eval_len,
                init_motif,
                init_band_w,
                max_period,
                ..
            } => {
                let repol = &step1_res[i];
                if !repol.is_empty()
                    && repol.len() <= *max_period
                    && repol.as_slice() != init_motif.as_slice()
                {
                    eval_slots[i][0] = Some(fwd_specs.len());
                    fwd_specs.push(FwdSpec {
                        seq_idx: *seq_idx,
                        start: *eval_start,
                        len: *eval_len,
                        motif: init_motif.as_slice(),
                        band_half_width: *init_band_w,
                    });
                    eval_slots[i][1] = Some(fwd_specs.len());
                    fwd_specs.push(FwdSpec {
                        seq_idx: *seq_idx,
                        start: *eval_start,
                        len: *eval_len,
                        motif: repol.as_slice(),
                        band_half_width: adaptive_band_width(repol.len()).unwrap_or(0),
                    });
                }
            }
        }
    }

    let mut fwd_scores = vec![0i32; fwd_specs.len()];
    if !fwd_specs.is_empty() {
        let mut gpu_idx = Vec::with_capacity(fwd_specs.len());
        let mut cpu_idx = Vec::new();
        for (k, sp) in fwd_specs.iter().enumerate() {
            if sp.motif.len() <= crate::cuda::MAX_GPU_MOTIF_LEN {
                gpu_idx.push(k);
            } else {
                cpu_idx.push(k);
            }
        }
        if !gpu_idx.is_empty() {
            let (motifs, m_idxs) = pack_unique_motifs(gpu_idx.iter().map(|&k| fwd_specs[k].motif));
            let fwd_tasks: Vec<crate::cuda::ForwardGpuTask> = gpu_idx
                .iter()
                .enumerate()
                .map(|(j, &k)| {
                    let sp = &fwd_specs[k];
                    crate::cuda::ForwardGpuTask {
                        seq_idx: sp.seq_idx,
                        start: sp.start,
                        len: sp.len,
                        motif_idx: m_idxs[j],
                        band_half_width: sp.band_half_width,
                        reverse_seq: false,
                        is_relaxed: false,
                    }
                })
                .collect();
            let g_res = backend.forward_2row_batch_mixed(
                encoded_refs,
                &motifs,
                &fwd_tasks,
                strict_params,
                relaxed_params,
            )?;
            for (&k, r) in gpu_idx.iter().zip(g_res.into_iter()) {
                fwd_scores[k] = r.score;
            }
        }
        for k in cpu_idx {
            let sp = &fwd_specs[k];
            let bw = (sp.band_half_width > 0).then_some(sp.band_half_width);
            fwd_scores[k] = cyclic_dp_forward_2row(
                &encoded_refs[sp.seq_idx][sp.start..sp.start + sp.len],
                sp.motif,
                strict_params,
                bw,
            )
            .score;
        }
    }

    let mut out = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        let slots = eval_slots[i];
        match it {
            Phase1Item::Phase1 {
                short_is_local,
                s_short_seed,
                seed_cand,
                ..
            } => {
                let s_seed = if *short_is_local {
                    *s_short_seed
                } else {
                    fwd_scores[slots[0].unwrap()]
                };
                let s_rel_opt = slots[1].map(|k| fwd_scores[k]);
                let s_strict_opt = slots[2].map(|k| fwd_scores[k]);
                let rel = std::mem::take(&mut step1_res[i]);
                let st = std::mem::take(&mut strict_motifs[i]);
                out.push(Phase1Outcome::Phase1(pick_phase1_candidate(
                    seed_cand.clone(),
                    rel,
                    st,
                    s_seed,
                    s_rel_opt,
                    s_strict_opt,
                )));
            }
            Phase1Item::PostPolish { init_motif, .. } => {
                let repol = std::mem::take(&mut step1_res[i]);
                if let (Some(k_old), Some(k_new)) = (slots[0], slots[1]) {
                    if fwd_scores[k_new] > fwd_scores[k_old] {
                        out.push(Phase1Outcome::PostPolish(repol));
                        continue;
                    }
                }
                out.push(Phase1Outcome::PostPolish(init_motif.clone()));
            }
        }
    }
    Ok((out, items.len()))
}

fn dispatch_ext_short_queue(
    items: &[ExtItem],
    encoded_refs: &[&[i8]],
    params: &ScoringParams,
    backend: &crate::cuda::CudaBackend,
    cpu_pool: &rayon::ThreadPool,
    min_gpu_n: usize,
) -> Result<(Vec<ExtendPrefixOutcome>, usize), String> {
    if items.is_empty() {
        return Ok((Vec::new(), 0));
    }
    if items.len() < min_gpu_n {
        let run_one = |it: &ExtItem| -> ExtendPrefixOutcome {
            let bw = (it.band_half_width > 0).then_some(it.band_half_width);
            let res = if it.reverse_seq {
                extend_border_xdrop_rev(
                    encoded_refs[it.seq_idx],
                    it.slice_start + it.slice_len,
                    &it.motif,
                    it.anchor_end.min(it.slice_len),
                    params,
                    it.x_drop,
                    it.max_stagnant,
                    bw,
                )
            } else {
                extend_border_xdrop(
                    &encoded_refs[it.seq_idx][it.slice_start..it.slice_start + it.slice_len],
                    &it.motif,
                    it.anchor_end.min(it.slice_len),
                    params,
                    it.x_drop,
                    it.max_stagnant,
                    bw,
                )
            };
            ExtendPrefixOutcome::Done(res)
        };
        let out = if items.len() >= 4 {
            cpu_pool.install(|| items.par_iter().map(run_one).collect())
        } else {
            items.iter().map(run_one).collect()
        };
        return Ok((out, 0));
    }
    let (motifs, m_idxs) = pack_unique_motifs(items.iter().map(|it| it.motif.as_slice()));
    let owned_motifs: Vec<Vec<i8>> = motifs.into_iter().map(|m| m.to_vec()).collect();
    let motif_refs: Vec<&[i8]> = owned_motifs.iter().map(|m| m.as_slice()).collect();
    let tasks: Vec<crate::cuda::ExtendGpuTask> = items
        .iter()
        .enumerate()
        .map(|(i, it)| crate::cuda::ExtendGpuTask {
            seq_idx: it.seq_idx,
            slice_start: it.slice_start,
            slice_len: it.slice_len,
            anchor_end: it.anchor_end,
            motif_idx: m_idxs[i],
            band_half_width: it.band_half_width,
            reverse_seq: it.reverse_seq,
            x_drop: it.x_drop,
            max_stagnant: it.max_stagnant,
        })
        .collect();
    let res = backend.extend_border_xdrop_wave0_batch(encoded_refs, &motif_refs, &tasks, params)?;
    Ok((res, items.len()))
}

enum ExtLongStepOutcome {
    Done(usize, usize, usize, ExtRole, ExtendResult),
    Suspended(ExtResumeItem),
}

fn dispatch_ext_long_queue(
    items: Vec<ExtResumeItem>,
    encoded_refs: &[&[i8]],
    params: &ScoringParams,
    backend: &crate::cuda::CudaBackend,
    cpu_pool: &rayon::ThreadPool,
    min_gpu_n: usize,
) -> Result<(Vec<ExtLongStepOutcome>, usize), String> {
    if items.is_empty() {
        return Ok((Vec::new(), 0));
    }
    if items.len() < min_gpu_n {
        let run_one = |it: ExtResumeItem| -> ExtLongStepOutcome {
            let bw = (it.band_half_width > 0).then_some(it.band_half_width);
            let s = it.state;
            let res = extend_border_xdrop_resume(
                &encoded_refs[it.seq_idx][it.slice_start..it.slice_start + it.slice_len],
                it.reverse_seq,
                &it.motif,
                it.anchor_end.min(it.slice_len),
                params,
                it.x_drop,
                it.max_stagnant,
                bw,
                s.start_row,
                s.prev_m,
                s.prev_i,
                s.prev_d,
                s.cur_s,
                s.min_s,
                s.row_best_j,
                s.locked,
                s.anchor_score,
                s.peak_score,
                s.peak_pos,
                s.min_after,
                s.run_len,
                s.prev_b,
                s.band_peak_s,
                s.unlocked_rows,
            );
            ExtLongStepOutcome::Done(it.runner_idx, it.slot_idx, it.p_idx, it.role, res)
        };
        let out = if items.len() >= 2 {
            cpu_pool.install(|| items.into_par_iter().map(run_one).collect())
        } else {
            items.into_iter().map(run_one).collect()
        };
        return Ok((out, 0));
    }
    let (motifs, m_idxs) = pack_unique_motifs(items.iter().map(|it| it.motif.as_slice()));
    let owned_motifs: Vec<Vec<i8>> = motifs.into_iter().map(|m| m.to_vec()).collect();
    let motif_refs: Vec<&[i8]> = owned_motifs.iter().map(|m| m.as_slice()).collect();
    let mut kept = Vec::with_capacity(items.len());
    let mut tasks: Vec<crate::cuda::ExtendResumeGpuTask> = Vec::with_capacity(items.len());
    for (i, it) in items.into_iter().enumerate() {
        tasks.push(crate::cuda::ExtendResumeGpuTask {
            seq_idx: it.seq_idx,
            slice_start: it.slice_start,
            slice_len: it.slice_len,
            anchor_end: it.anchor_end,
            motif_idx: m_idxs[i],
            band_half_width: it.band_half_width,
            reverse_seq: it.reverse_seq,
            x_drop: it.x_drop,
            max_stagnant: it.max_stagnant,
            state: it.state,
        });
        kept.push((
            it.runner_idx,
            it.slot_idx,
            it.p_idx,
            it.role,
            it.seq_idx,
            it.slice_start,
            it.slice_len,
            it.anchor_end,
            it.motif,
            it.band_half_width,
            it.reverse_seq,
            it.x_drop,
            it.max_stagnant,
        ));
    }
    let res = backend.extend_border_xdrop_resume_step_batch(
        encoded_refs,
        &motif_refs,
        &tasks,
        params,
    )?;
    let gpu_cnt = kept.len();
    let out = kept
        .into_iter()
        .zip(res.into_iter())
        .map(|(k, r)| match r {
            ExtendPrefixOutcome::Done(ex) => ExtLongStepOutcome::Done(k.0, k.1, k.2, k.3, ex),
            ExtendPrefixOutcome::Suspended(state) => ExtLongStepOutcome::Suspended(ExtResumeItem {
                runner_idx: k.0,
                slot_idx: k.1,
                p_idx: k.2,
                role: k.3,
                seq_idx: k.4,
                slice_start: k.5,
                slice_len: k.6,
                anchor_end: k.7,
                motif: k.8,
                band_half_width: k.9,
                reverse_seq: k.10,
                x_drop: k.11,
                max_stagnant: k.12,
                state,
            }),
        })
        .collect();
    Ok((out, gpu_cnt))
}

fn dispatch_phase3_queue_raw(
    items: &[Phase3Item],
    encoded_refs: &[&[i8]],
    params: &ScoringParams,
    backend: &crate::cuda::CudaBackend,
    min_gpu_n: usize,
    lane_idx: usize,
) -> Result<(Vec<crate::cuda::CheckpointRawGpuResult>, usize), String> {
    if items.is_empty() {
        return Ok((Vec::new(), 0));
    }
    let mut gpu_elig_idx: Vec<usize> = Vec::with_capacity(items.len());
    for (i, it) in items.iter().enumerate() {
        if it.len <= 262_144 && it.motif.len() <= crate::cuda::MAX_GPU_MOTIF_LEN {
            gpu_elig_idx.push(i);
        }
    }
    if gpu_elig_idx.len() < min_gpu_n {
        let mut out = vec![crate::cuda::CheckpointRawGpuResult::default(); items.len()];
        for r in &mut out {
            r.overflow = true;
        }
        return Ok((out, 0));
    }
    let (motifs, m_idxs) =
        pack_unique_motifs(gpu_elig_idx.iter().map(|&i| items[i].motif.as_slice()));
    let tasks: Vec<crate::cuda::CheckpointGpuTask> = gpu_elig_idx
        .iter()
        .enumerate()
        .map(|(k, &i)| {
            let it = &items[i];
            crate::cuda::CheckpointGpuTask {
                seq_idx: it.seq_idx,
                start: it.start,
                len: it.len,
                motif_idx: m_idxs[k],
                band_half_width: it.band_half_width,
            }
        })
        .collect();
    let gpu_res = backend.checkpoint_align_batch_raw_on_lane(
        encoded_refs,
        &motifs,
        &tasks,
        params,
        lane_idx,
    )?;
    let mut out = vec![crate::cuda::CheckpointRawGpuResult::default(); items.len()];
    for r in &mut out {
        r.overflow = true;
    }
    let gpu_cnt = gpu_elig_idx.len();
    for (&i, res) in gpu_elig_idx.iter().zip(gpu_res.into_iter()) {
        out[i] = res;
    }
    Ok((out, gpu_cnt))
}

#[derive(Default)]
struct WavefrontProf {
    gpu_shards: usize,
    cpu_stolen_shards: usize,
    giant_wall_ms: f64,
    rounds: usize,
    spec_replays: usize,
    tail_cpu_shards: usize,
    tail_wall_ms: f64,
    cpu_adv_ms: f64,
    p0_cnt: usize,
    p0_gpu_cnt: usize,
    p0_rounds: usize,
    p0_ms: f64,
    p1_cnt: usize,
    p1_gpu_cnt: usize,
    p1_rounds: usize,
    p1_ms: f64,
    ext_s_cnt: usize,
    ext_s_gpu_cnt: usize,
    ext_s_rounds: usize,
    ext_s_ms: f64,
    ext_l_cnt: usize,
    ext_l_gpu_cnt: usize,
    ext_l_rounds: usize,
    ext_l_ms: f64,
    ext_l_promoted: usize,
    p3_s_cnt: usize,
    p3_s_gpu_cnt: usize,
    p3_s_rounds: usize,
    p3_s_ms: f64,
    p3_l_cnt: usize,
    p3_l_gpu_cnt: usize,
    p3_l_rounds: usize,
    p3_l_ms: f64,
}

fn finish_runner_tail(
    r: &mut ShardRunner,
    encoded: &[i8],
    cfg: &ScanConfig,
) -> Result<(), String> {
    r.active_clusters.clear();
    r.try_commit_in_order();
    r.tested_in_hit.truncate(r.committed_tested_len);
    let k = r.clusters.len();
    let mut idx = r.next_commit_idx;
    while idx < k {
        let committed_ok = if matches!(r.slot_state[idx], ClusterSlotState::SpeculativeDone { .. }) {
            let prev = std::mem::replace(&mut r.slot_state[idx], ClusterSlotState::Pending);
            let ClusterSlotState::SpeculativeDone {
                hits,
                speculative,
                launch_hits_len,
            } = prev
            else {
                unreachable!()
            };
            const COMMIT_CONFLICT_MARGIN: usize = 64;
            let conflict = if speculative && !r.hit_intervals.is_empty() {
                let _ = launch_hits_len;
                let c = &r.clusters[idx];
                let c_s = c.start.saturating_sub(COMMIT_CONFLICT_MARGIN);
                let c_e = c.end.saturating_add(COMMIT_CONFLICT_MARGIN);
                let c_hit = c_e >= r.min_hit_start
                    && c_s <= r.max_hit_end
                    && intervals_overlap(&r.hit_intervals, c_s, c_e);
                c_hit
                    || hits.iter().any(|my_h| {
                        let hs = my_h.start.saturating_sub(COMMIT_CONFLICT_MARGIN);
                        let he = my_h.end.saturating_add(COMMIT_CONFLICT_MARGIN);
                        he >= r.min_hit_start
                            && hs <= r.max_hit_end
                            && intervals_overlap(&r.hit_intervals, hs, he)
                    })
            } else {
                false
            };
            if conflict {
                r.spec_replays += 1;
                false
            } else {
                for h in &hits {
                    r.min_hit_start = r.min_hit_start.min(h.start);
                    r.max_hit_end = r.max_hit_end.max(h.end);
                    insert_merged_interval(&mut r.hit_intervals, h.start, h.end);
                }
                r.shard_hits.extend(hits);
                r.slot_state[idx] = ClusterSlotState::Committed;
                true
            }
        } else {
            matches!(r.slot_state[idx], ClusterSlotState::Committed)
        };
        if !committed_ok {
            let cluster = &r.clusters[idx];
            let c_len = cluster.end.saturating_sub(cluster.start) + 1;
            let mut skip = false;
            if cfg.secondary >= 1.0 && !r.shard_hits.is_empty() {
                if r.shard_hits.iter().any(|h| {
                    cluster.start >= h.start
                        && cluster.end <= h.end
                        && c_len <= h.period
                        && h.tail_score > 2 * (c_len as i32) * cfg.scoring.match_score
                }) || cluster_is_already_solved(
                    cluster,
                    &r.shard_hits,
                    cfg.scoring.match_score,
                ) {
                    skip = true;
                }
            }
            if !skip {
                let chits = annotate_cluster_with_known_checked(
                    cluster,
                    encoded,
                    cfg,
                    &r.shard_hits,
                    &mut r.tested_in_hit,
                    None,
                )?;
                for h in &chits {
                    r.min_hit_start = r.min_hit_start.min(h.start);
                    r.max_hit_end = r.max_hit_end.max(h.end);
                    insert_merged_interval(&mut r.hit_intervals, h.start, h.end);
                }
                r.shard_hits.extend(chits);
            }
            r.slot_state[idx] = ClusterSlotState::Committed;
        }
        idx += 1;
        r.next_commit_idx = idx;
    }
    r.finished = true;
    Ok(())
}

struct SharedWorkDeque {
    items: Vec<(usize, u64)>,
    cursor: Mutex<(usize, usize)>,
}

impl SharedWorkDeque {
    fn new(items: Vec<(usize, u64)>) -> Self {
        let n = items.len();
        Self {
            items,
            cursor: Mutex::new((0, n)),
        }
    }

    fn len(&self) -> usize {
        self.items.len()
    }

    fn gpu_eligible_count(&self) -> usize {
        self.items.partition_point(|&(_, w)| w > 0)
    }

    fn has_gpu_eligible(&self, allow_zero_weight: bool) -> bool {
        let g = self.cursor.lock().unwrap();
        g.0 < g.1 && (self.items[g.0].1 > 0 || allow_zero_weight)
    }

    fn pop_front_gpu(&self, allow_zero_weight: bool) -> Option<usize> {
        let mut g = self.cursor.lock().unwrap();
        if g.0 < g.1 {
            let (idx, w) = self.items[g.0];
            if w > 0 || allow_zero_weight {
                g.0 += 1;
                return Some(idx);
            }
        }
        None
    }

    fn pop_back_cpu(&self) -> Option<usize> {
        let mut g = self.cursor.lock().unwrap();
        if g.0 < g.1 {
            g.1 -= 1;
            return Some(self.items[g.1].0);
        }
        None
    }
}

/// Race-free 6-queue unified dynamic CPU+GPU work-stealing scheduler with heterogeneous deque,
/// computational-intensity L1 fast path, strict topological phase-coalesced megabatch dispatch,
/// Wave-0 short/long extend split, short/long Phase-3 split, and unified giant+wave worker pool.
#[allow(clippy::too_many_arguments)]
fn run_wavefront_shards(
    work_deque: &SharedWorkDeque,
    shards: &[ClusterShard],
    giant_shard_ids: &[usize],
    encoded_contigs: &[Vec<i8>],
    encoded_refs: &[&[i8]],
    cfg: &ScanConfig,
    backend: &crate::cuda::CudaBackend,
    num_workers: usize,
    allow_zero_weight: bool,
    allow_cpu_steal: bool,
    min_wave_shards: usize,
) -> Result<(Vec<(usize, Vec<InternalHit>)>, WavefrontProf), String> {
    if work_deque.len() == 0 && giant_shard_ids.is_empty() {
        return Ok((Vec::new(), WavefrontProf::default()));
    }

    let test_mode = min_wave_shards <= 16;
    let min_gpu_period: usize = 16;
    let sm_count = backend.sm_count();

    let p0_min: usize = if test_mode { 1 } else { 4 };
    let p1_min: usize = if test_mode { 1 } else { 4 };
    let ext_s_min: usize = 1;
    let ext_l_min: usize = std::env::var("VAMPIRE_GPU_MIN_EXT_LONG_BATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if test_mode { 1 } else { 4 })
        .max(1);
    let p3_s_min: usize = std::env::var("VAMPIRE_GPU_MIN_P3_BATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(if test_mode { 1 } else { 8 })
        .max(1);
    let p3_l_min: usize = std::env::var("VAMPIRE_GPU_MIN_P3_LONG_BATCH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(1)
        .max(1);

    let p0_trig: usize = if test_mode { 128 } else { (sm_count * 12).clamp(256, 2048) };
    let p1_trig: usize = if test_mode { 128 } else { (sm_count * 6).clamp(192, 1024) };
    let ext_s_trig: usize =
        (if test_mode { 128 } else { (sm_count * 8).clamp(256, 1536) }).max(ext_s_min);
    let ext_l_trig: usize =
        (if test_mode { 128 } else { (sm_count * 8).clamp(256, 1024) }).max(ext_l_min);
    let p3_s_trig: usize =
        (if test_mode { 128 } else { (sm_count * 6).clamp(192, 1024) }).max(p3_s_min);
    let p3_l_trig: usize =
        (if test_mode { 128 } else { (sm_count * 4).clamp(128, 512) }).max(p3_l_min);

    let gpu_elig_cnt = if allow_zero_weight {
        work_deque.len()
    } else {
        work_deque.gpu_eligible_count()
    };
    let max_gpu_share = ((gpu_elig_cnt * 70) / 100).max(1);
    let slot_cap = if allow_zero_weight {
        4096usize.min(work_deque.len()).max(1)
    } else if allow_cpu_steal {
        max_gpu_share.clamp(32, 768).min(gpu_elig_cnt.max(1))
    } else {
        gpu_elig_cnt.clamp(1, 768)
    };
    let num_workers = num_workers.max(1);
    let num_feeders = if allow_cpu_steal && num_workers >= 6 {
        ((num_workers + 2) / 4).clamp(3, 4)
    } else {
        num_workers
    };
    let total_wave_threads = 2 + num_workers;
    let tail_runner_cut = if test_mode {
        0
    } else {
        total_wave_threads.clamp(4, 8).min(gpu_elig_cnt / 20)
    };
    let gpu_min_live = (slot_cap / 4).clamp(24, 160);

    struct SchedState {
        free_slots: Vec<usize>,
        slot_orig_idx: Vec<usize>,
        slot_rank: Vec<usize>,
        next_gpu_rank: usize,
        slot_stolen_to_cpu: Vec<bool>,
        active_tail_steals: usize,
        ready_q: VecDeque<ShardRunner>,
        slots: Vec<Option<ShardRunner>>,
        runner_in_flight: Vec<bool>,
        pending_deliveries: Vec<Vec<(usize, usize, GpuDelivery)>>,
        giant_q: VecDeque<usize>,
        active_giants: usize,
        giant_start: Option<Instant>,
        gpu_spawn_exhausted: bool,
        live_runners: usize,
        busy_advancers: usize,
        gpu_busy: [bool; NUM_GPU_LANES],
        tail_mode: bool,
        tail_start: Option<Instant>,
        queues: WaveBatchQueues,
        out_hits: Vec<(usize, Vec<InternalHit>)>,
        abort_err: Option<String>,
        prof: WavefrontProf,
    }
    struct SharedSched {
        state: Mutex<SchedState>,
        cv_cpu: Condvar,
        cv_gpu: [Condvar; NUM_GPU_LANES],
        abort_flag: std::sync::atomic::AtomicBool,
    }

    let refill_locked = |st: &mut SchedState| {
        if st.gpu_spawn_exhausted {
            return;
        }
        let allow_zw = allow_zero_weight || st.tail_mode;
        while let Some(slot) = st.free_slots.pop() {
            let Some(orig_idx) = work_deque.pop_front_gpu(allow_zw) else {
                st.free_slots.push(slot);
                st.gpu_spawn_exhausted = true;
                break;
            };
            st.prof.gpu_shards += 1;
            let runner = ShardRunner::new(slot, &shards[orig_idx]);
            st.slot_orig_idx[slot] = orig_idx;
            st.slot_rank[slot] = st.next_gpu_rank;
            st.next_gpu_rank += 1;
            st.slot_stolen_to_cpu[slot] = false;
            st.live_runners += 1;
            if runner.finished {
                st.out_hits.push((orig_idx, runner.shard_hits));
                st.live_runners -= 1;
                st.runner_in_flight[slot] = false;
                st.free_slots.push(slot);
            } else {
                st.runner_in_flight[slot] = true;
                st.ready_q.push_back(runner);
            }
        }
        if !st.gpu_spawn_exhausted && !work_deque.has_gpu_eligible(allow_zw) {
            st.gpu_spawn_exhausted = true;
        }
    };

    let enter_tail_mode = |st: &mut SchedState| {
        st.tail_mode = true;
        if st.tail_start.is_none() {
            st.tail_start = Some(Instant::now());
        }
        st.queues.phase0.clear();
        st.queues.phase1.clear();
        st.queues.ext_short.clear();
        st.queues.ext_long.clear();
        st.queues.p3_short.clear();
        st.queues.p3_long.clear();
        for pd in &mut st.pending_deliveries {
            pd.clear();
        }
        let mut tail_runners: Vec<(usize, ShardRunner)> = Vec::new();
        for si in 0..st.slots.len() {
            if let Some(r) = st.slots[si].take() {
                st.runner_in_flight[si] = true;
                tail_runners.push((st.slot_rank[si], r));
            }
        }
        tail_runners.sort_unstable_by_key(|&(rank, _)| rank);
        for (_, r) in tail_runners {
            st.ready_q.push_back(r);
        }
        st.prof.tail_cpu_shards += st.ready_q.len();
    };

    let deliver_one = |st: &mut SchedState,
                       ridx: usize,
                       slot_idx: usize,
                       p_idx: usize,
                       deliv: GpuDelivery| {
        if st.tail_mode || st.slot_stolen_to_cpu[ridx] {
            return;
        }
        if let Some(ref mut r) = st.slots[ridx] {
            r.apply_delivery(slot_idx, p_idx, deliv);
            if r.has_ready_cluster() {
                let ready_r = st.slots[ridx].take().unwrap();
                st.runner_in_flight[ridx] = true;
                st.ready_q.push_back(ready_r);
            }
        } else {
            st.pending_deliveries[ridx].push((slot_idx, p_idx, deliv));
        }
    };

    #[derive(Clone, Copy)]
    enum QueueKind {
        Phase0,
        Phase1,
        ExtShort,
        P3Short,
        ExtLong,
        P3Long,
    }

    enum DispatchBatch {
        Phase0(Vec<Phase0Item>, usize),
        Phase1(Vec<Phase1Item>, usize),
        ExtShort(Vec<ExtItem>, usize),
        ExtLong(Vec<ExtResumeItem>, usize),
        P3Short(Vec<Phase3Item>, usize),
        P3Long(Vec<Phase3Item>, usize),
    }

    #[inline]
    fn take_capped<T>(v: &mut Vec<T>, cap: usize) -> Vec<T> {
        if v.len() <= cap {
            std::mem::take(v)
        } else {
            let at = v.len() - cap;
            v.split_off(at)
        }
    }

    let take_queue = |q: &mut WaveBatchQueues, kind: QueueKind, min_gpu: usize| -> DispatchBatch {
        match kind {
            QueueKind::Phase0 => DispatchBatch::Phase0(take_capped(&mut q.phase0, 8192), min_gpu),
            QueueKind::Phase1 => DispatchBatch::Phase1(take_capped(&mut q.phase1, 2048), min_gpu),
            QueueKind::ExtShort => {
                DispatchBatch::ExtShort(take_capped(&mut q.ext_short, 4096), min_gpu)
            }
            QueueKind::ExtLong => {
                DispatchBatch::ExtLong(take_capped(&mut q.ext_long, 1024), min_gpu)
            }
            QueueKind::P3Short => {
                DispatchBatch::P3Short(take_capped(&mut q.p3_short, 2048), min_gpu)
            }
            QueueKind::P3Long => DispatchBatch::P3Long(take_capped(&mut q.p3_long, 512), min_gpu),
        }
    };

    #[inline]
    fn lane_queues_empty(q: &WaveBatchQueues, lane: usize) -> bool {
        match lane {
            0 => q.phase0.is_empty() && q.p3_short.is_empty(),
            1 => q.phase1.is_empty() && q.ext_short.is_empty(),
            2 => q.ext_long.is_empty(),
            3 => q.p3_long.is_empty(),
            _ => true,
        }
    }

    #[inline]
    fn all_queues_empty(q: &WaveBatchQueues) -> bool {
        (0..NUM_GPU_LANES).all(|l| lane_queues_empty(q, l))
    }

    #[inline]
    fn any_gpu_busy(st: &SchedState) -> bool {
        st.gpu_busy.iter().any(|&b| b)
    }

    #[inline]
    fn any_other_gpu_busy(st: &SchedState, lane: usize) -> bool {
        st.gpu_busy
            .iter()
            .enumerate()
            .any(|(i, &b)| i != lane && b)
    }

    let pick_lane_hot_or_overlap =
        |st: &SchedState, lane: usize| -> Option<(QueueKind, usize)> {
            let q = &st.queues;
            let live = st.live_runners.max(1);
            let ready_empty = st.ready_q.is_empty();
            match lane {
                0 | 1 => {
                    let candidates = if lane == 0 {
                        [
                            (QueueKind::Phase0, q.phase0.len(), p0_trig, p0_min),
                            (QueueKind::P3Short, q.p3_short.len(), p3_s_trig, p3_s_min),
                        ]
                    } else {
                        [
                            (QueueKind::Phase1, q.phase1.len(), p1_trig, p1_min),
                            (QueueKind::ExtShort, q.ext_short.len(), ext_s_trig, ext_s_min),
                        ]
                    };
                    let mut best_hot: Option<(usize, QueueKind, usize)> = None;
                    for &(kind, len, trig, min_q) in &candidates {
                        if len >= trig {
                            let sat = (len * 1024) / trig.max(1);
                            if best_hot.map_or(true, |(bs, _, _)| sat > bs) {
                                best_hot = Some((sat, kind, min_q));
                            }
                        }
                    }
                    if let Some((_, k, m)) = best_hot {
                        return Some((k, m));
                    }
                    let mut best_ov: Option<(usize, QueueKind, usize)> = None;
                    for &(kind, len, trig, min_q) in &candidates {
                        if test_mode {
                            if ready_empty && len >= 16 {
                                let sat = (len * 1024) / 16;
                                if best_ov.map_or(true, |(bs, _, _)| sat > bs) {
                                    best_ov = Some((sat, kind, min_q));
                                }
                            }
                        } else {
                            let min_ready = if ready_empty {
                                (trig / 2).min((live * 3) / 2).max(128)
                            } else {
                                (trig / 2).min(live * 2).max(192)
                            };
                            if len >= min_ready.max(1) {
                                let sat = (len * 1024) / min_ready.max(1);
                                if best_ov.map_or(true, |(bs, _, _)| sat > bs) {
                                    best_ov = Some((sat, kind, min_q));
                                }
                            }
                        }
                    }
                    best_ov.map(|(_, k, m)| (k, m))
                }
                2 => {
                    let len = q.ext_long.len();
                    if len >= ext_l_trig {
                        Some((QueueKind::ExtLong, ext_l_min))
                    } else if !test_mode {
                        let dyn_ext_l = ext_l_trig.min((live * 3) / 4).max(48);
                        (len >= dyn_ext_l).then_some((QueueKind::ExtLong, 1))
                    } else {
                        None
                    }
                }
                3 => {
                    let len = q.p3_long.len();
                    if len >= p3_l_trig {
                        Some((QueueKind::P3Long, p3_l_min))
                    } else if !test_mode {
                        let dyn_p3_l = p3_l_trig.min(live / 2).max(32);
                        (len >= dyn_p3_l).then_some((QueueKind::P3Long, 1))
                    } else {
                        None
                    }
                }
                _ => None,
            }
        };

    let pick_lane_idle = |q: &WaveBatchQueues, lane: usize| -> Option<(QueueKind, usize)> {
        match lane {
            0 => match (q.phase0.len(), q.p3_short.len()) {
                (0, 0) => None,
                (a, b) if a >= b => {
                    Some((QueueKind::Phase0, if test_mode || a >= 16 { 1 } else { usize::MAX }))
                }
                (_, b) => {
                    Some((QueueKind::P3Short, if test_mode || b >= 16 { 1 } else { usize::MAX }))
                }
            },
            1 => match (q.phase1.len(), q.ext_short.len()) {
                (0, 0) => None,
                (a, b) if a >= b => {
                    Some((QueueKind::Phase1, if test_mode || a >= 16 { 1 } else { usize::MAX }))
                }
                _ => Some((QueueKind::ExtShort, 1)),
            },
            2 => {
                let len = q.ext_long.len();
                (len > 0).then(|| (QueueKind::ExtLong, if test_mode || len >= 4 { 1 } else { usize::MAX }))
            }
            3 => (!q.p3_long.is_empty()).then_some((QueueKind::P3Long, 1)),
            _ => None,
        }
    };

    let pick_lane_peer_busy = |st: &SchedState, lane: usize| -> Option<(QueueKind, usize)> {
        let q = &st.queues;
        let live = st.live_runners.max(1);
        match lane {
            0 | 1 => {
                let other_t1_busy = st.gpu_busy[1 - lane];
                let floor = if other_t1_busy {
                    if test_mode { 16 } else { 48 }
                } else if test_mode {
                    8
                } else {
                    16
                };
                if lane == 0 {
                    match (q.phase0.len(), q.p3_short.len()) {
                        (a, b) if a < floor && b < floor => None,
                        (a, b) if a >= b => Some((QueueKind::Phase0, 1)),
                        _ => Some((QueueKind::P3Short, 1)),
                    }
                } else {
                    match (q.phase1.len(), q.ext_short.len()) {
                        (a, b) if a < floor && b < floor => None,
                        (a, b) if a >= b => Some((QueueKind::Phase1, 1)),
                        _ => Some((QueueKind::ExtShort, 1)),
                    }
                }
            }
            2 => {
                let floor = if test_mode {
                    16
                } else {
                    (live / 2).clamp(96, 192)
                };
                (q.ext_long.len() >= floor).then_some((QueueKind::ExtLong, 1))
            }
            3 => {
                let floor = if test_mode {
                    8
                } else {
                    (live / 5).clamp(32, 96)
                };
                (q.p3_long.len() >= floor).then_some((QueueKind::P3Long, 1))
            }
            _ => None,
        }
    };

    let should_wake_gpu_lane = |st: &SchedState, lane: usize| -> bool {
        !st.tail_mode
            && !st.gpu_busy[lane]
            && (pick_lane_hot_or_overlap(st, lane).is_some()
                || (st.ready_q.is_empty()
                    && st.busy_advancers == 0
                    && ((any_other_gpu_busy(st, lane) && pick_lane_peer_busy(st, lane).is_some())
                        || (!any_gpu_busy(st)
                            && (!lane_queues_empty(&st.queues, lane)
                                || (lane == 0 && all_queues_empty(&st.queues)))))))
    };

    let mut init_state = SchedState {
        free_slots: (0..slot_cap).rev().collect(),
        slot_orig_idx: vec![0usize; slot_cap],
        slot_rank: vec![0usize; slot_cap],
        next_gpu_rank: 0,
        slot_stolen_to_cpu: vec![false; slot_cap],
        active_tail_steals: 0,
        ready_q: VecDeque::with_capacity(slot_cap),
        slots: (0..slot_cap).map(|_| None).collect(),
        runner_in_flight: vec![false; slot_cap],
        pending_deliveries: (0..slot_cap).map(|_| Vec::new()).collect(),
        giant_q: giant_shard_ids.iter().copied().collect(),
        active_giants: giant_shard_ids.len(),
        giant_start: (!giant_shard_ids.is_empty()).then(Instant::now),
        gpu_spawn_exhausted: false,
        live_runners: 0,
        busy_advancers: 0,
        gpu_busy: [false; NUM_GPU_LANES],
        tail_mode: false,
        tail_start: None,
        queues: WaveBatchQueues::default(),
        out_hits: Vec::with_capacity(work_deque.len() + giant_shard_ids.len()),
        abort_err: None,
        prof: WavefrontProf::default(),
    };
    refill_locked(&mut init_state);

    let shared = SharedSched {
        state: Mutex::new(init_state),
        cv_cpu: Condvar::new(),
        cv_gpu: std::array::from_fn(|_| Condvar::new()),
        abort_flag: std::sync::atomic::AtomicBool::new(false),
    };
    let fallback_pool = ThreadPoolBuilder::new()
        .num_threads((num_workers / 2).clamp(4, 8))
        .build()
        .expect("failed to build wavefront fallback Rayon pool");
    let relaxed_params = ScoringParams::relaxed_refine();
    let handle_gpu_err = |st: &mut SchedState, e: String| -> bool {
        if cfg.gpu_strict {
            st.abort_err = Some(e);
            shared.abort_flag.store(true, std::sync::atomic::Ordering::Relaxed);
            shared.cv_cpu.notify_all();
            for cv in &shared.cv_gpu {
                cv.notify_all();
            }
            true
        } else {
            eprintln!(
                "[vampire-gpu] warning: GPU scan DP failed ({e}), falling back remaining shards to CPU"
            );
            enter_tail_mode(st);
            refill_locked(st);
            shared.cv_cpu.notify_all();
            for cv in &shared.cv_gpu {
                cv.notify_all();
            }
            true
        }
    };

    let relaxed_params_ref = &relaxed_params;
    let scoring_ref = &cfg.scoring;
    let wake_all_gpus = || {
        for cv in &shared.cv_gpu {
            cv.notify_all();
        }
    };
    let wake_ready_gpus = |st: &SchedState| {
        for l in 0..NUM_GPU_LANES {
            if should_wake_gpu_lane(st, l) {
                shared.cv_gpu[l].notify_one();
            }
        }
    };
    let run_gpu_lane = |lane: usize| loop {
        let next_batch: Option<DispatchBatch> = {
            let mut st = shared.state.lock().unwrap();
            loop {
                if st.abort_err.is_some()
                    || st.tail_mode
                    || (st.live_runners == 0 && st.gpu_spawn_exhausted)
                {
                    shared.cv_cpu.notify_all();
                    wake_all_gpus();
                    break None;
                }
                if let Some((kind, min_q)) = pick_lane_hot_or_overlap(&st, lane) {
                    st.gpu_busy[lane] = true;
                    if !st.gpu_spawn_exhausted && allow_cpu_steal {
                        shared.cv_cpu.notify_all();
                    }
                    break Some(take_queue(&mut st.queues, kind, min_q));
                }
                if st.busy_advancers == 0 && st.ready_q.is_empty() {
                    if !any_gpu_busy(&st) {
                        if all_queues_empty(&st.queues) {
                            refill_locked(&mut st);
                            if !st.ready_q.is_empty() {
                                shared.cv_cpu.notify_all();
                                st = shared.cv_gpu[lane].wait(st).unwrap();
                                continue;
                            }
                            if st.live_runners == 0 && st.gpu_spawn_exhausted {
                                shared.cv_cpu.notify_all();
                                wake_all_gpus();
                                break None;
                            }
                            if lane == 0 {
                                let mut diag = Vec::new();
                                for (ri, opt_r) in st.slots.iter().enumerate() {
                                    if let Some(r) = opt_r {
                                        let ac_info: Vec<String> = r.active_clusters.iter().map(|ac| {
                                            let ps_info: Vec<String> = ac.active_periods.iter().map(|ps| {
                                                format!("p{}(w={},ops={},q={},sp={:?})",
                                                    ps.p_idx, ps.waiting, ps.pending_ops, ps.period.queue.len(),
                                                    ps.cur_span.as_ref().map(|s| &s.phase))
                                            }).collect();
                                            format!("s{}(npc={}/{},ap=[{}])", ac.slot_idx, ac.cluster.next_period_commit, ac.cluster.cand_periods.len(), ps_info.join(","))
                                        }).collect();
                                        diag.push(format!("r{ri}(fin={},ac=[{}],pend={})", r.runner_idx, ac_info.join(";"), st.pending_deliveries[ri].len()));
                                    }
                                }
                                st.abort_err = Some(format!(
                                    "Wavefront scheduler stalled with empty queues and active runners: live={}, busy_adv={}, gpu_busy={:?}, exh={}, tail={}, diag={:?}",
                                    st.live_runners, st.busy_advancers, st.gpu_busy, st.gpu_spawn_exhausted, st.tail_mode, diag
                                ));
                                shared.abort_flag.store(true, std::sync::atomic::Ordering::Relaxed);
                                shared.cv_cpu.notify_all();
                                wake_all_gpus();
                                break None;
                            } else {
                                shared.cv_gpu[0].notify_all();
                                st = shared.cv_gpu[lane].wait(st).unwrap();
                                continue;
                            }
                        }
                        if st.gpu_spawn_exhausted
                            && st.live_runners <= tail_runner_cut
                            && st.queues.ext_long.len() < 16
                            && st.queues.p3_long.len() < 8
                        {
                            enter_tail_mode(&mut st);
                            shared.cv_cpu.notify_all();
                            wake_all_gpus();
                            break None;
                        }
                        if let Some((kind, min_gpu)) = pick_lane_idle(&st.queues, lane) {
                            st.gpu_busy[lane] = true;
                            if !st.gpu_spawn_exhausted && allow_cpu_steal {
                                shared.cv_cpu.notify_all();
                            }
                            break Some(take_queue(&mut st.queues, kind, min_gpu));
                        } else {
                            for k in 0..NUM_GPU_LANES {
                                if k != lane && !lane_queues_empty(&st.queues, k) {
                                    shared.cv_gpu[k].notify_one();
                                }
                            }
                        }
                    } else if let Some((kind, min_gpu)) = pick_lane_peer_busy(&st, lane) {
                        st.gpu_busy[lane] = true;
                        if !st.gpu_spawn_exhausted && allow_cpu_steal {
                            shared.cv_cpu.notify_all();
                        }
                        break Some(take_queue(&mut st.queues, kind, min_gpu));
                    }
                }
                st = shared.cv_gpu[lane].wait(st).unwrap();
            }
        };

        let Some(batch) = next_batch else {
            break;
        };

        match batch {
            DispatchBatch::Phase0(items, min_gpu) => {
                let t0 = Instant::now();
                let res = dispatch_phase0_queue(
                    &items,
                    encoded_refs,
                    scoring_ref,
                    relaxed_params_ref,
                    backend,
                    &fallback_pool,
                    min_gpu,
                );
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                let mut st = shared.state.lock().unwrap();
                st.gpu_busy[lane] = false;
                st.prof.rounds += 1;
                st.prof.p0_rounds += 1;
                st.prof.p0_cnt += items.len();
                st.prof.p0_ms += dt;
                match res {
                    Ok((p0_results, gpu_cnt)) => {
                        st.prof.p0_gpu_cnt += gpu_cnt;
                        for (it, p0r) in items.into_iter().zip(p0_results.into_iter()) {
                            let (owner_p_idx, deliv) = match it.role {
                                Phase0Role::Single(p_idx) => (p_idx, GpuDelivery::Phase0(p0r)),
                                Phase0Role::Prefetch {
                                    owner_p_idx,
                                    target_p_idx,
                                } => (
                                    owner_p_idx,
                                    GpuDelivery::Phase0Prefetch {
                                        target_p_idx,
                                        res: p0r,
                                    },
                                ),
                            };
                            deliver_one(&mut st, it.runner_idx, it.slot_idx, owner_p_idx, deliv);
                        }
                        refill_locked(&mut st);
                        shared.cv_cpu.notify_all();
                        if st.live_runners == 0 && st.gpu_spawn_exhausted {
                            wake_all_gpus();
                        } else {
                            wake_ready_gpus(&st);
                        }
                    }
                    Err(e) => {
                        if handle_gpu_err(&mut st, e) {
                            break;
                        }
                    }
                }
            }
            DispatchBatch::Phase1(items, min_gpu) => {
                let t0 = Instant::now();
                let res = dispatch_phase1_queue(
                    &items,
                    encoded_refs,
                    scoring_ref,
                    relaxed_params_ref,
                    backend,
                    &fallback_pool,
                    min_gpu,
                );
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                let mut st = shared.state.lock().unwrap();
                st.gpu_busy[lane] = false;
                st.prof.rounds += 1;
                st.prof.p1_rounds += 1;
                st.prof.p1_cnt += items.len();
                st.prof.p1_ms += dt;
                match res {
                    Ok((outcomes, gpu_cnt)) => {
                        st.prof.p1_gpu_cnt += gpu_cnt;
                        for (it, outcome) in items.into_iter().zip(outcomes.into_iter()) {
                            let (ridx, sidx, p_idx) = it.runner_slot_pidx();
                            let deliv = match outcome {
                                Phase1Outcome::Phase1(m) => GpuDelivery::Phase1(m),
                                Phase1Outcome::PostPolish(m) => GpuDelivery::PostPolish(m),
                            };
                            deliver_one(&mut st, ridx, sidx, p_idx, deliv);
                        }
                        refill_locked(&mut st);
                        shared.cv_cpu.notify_all();
                        if st.live_runners == 0 && st.gpu_spawn_exhausted {
                            wake_all_gpus();
                        } else {
                            wake_ready_gpus(&st);
                        }
                    }
                    Err(e) => {
                        if handle_gpu_err(&mut st, e) {
                            break;
                        }
                    }
                }
            }
            DispatchBatch::ExtShort(items, min_gpu) => {
                let t0 = Instant::now();
                let res = dispatch_ext_short_queue(
                    &items,
                    encoded_refs,
                    scoring_ref,
                    backend,
                    &fallback_pool,
                    min_gpu,
                );
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                let mut st = shared.state.lock().unwrap();
                st.gpu_busy[lane] = false;
                st.prof.rounds += 1;
                st.prof.ext_s_rounds += 1;
                st.prof.ext_s_cnt += items.len();
                st.prof.ext_s_ms += dt;
                match res {
                    Ok((outcomes, gpu_cnt)) => {
                        st.prof.ext_s_gpu_cnt += gpu_cnt;
                        for (it, outcome) in items.into_iter().zip(outcomes.into_iter()) {
                            match outcome {
                                ExtendPrefixOutcome::Done(ex) => {
                                    deliver_one(
                                        &mut st,
                                        it.runner_idx,
                                        it.slot_idx,
                                        it.p_idx,
                                        GpuDelivery::Ext {
                                            role: it.role,
                                            res: ex,
                                        },
                                    );
                                }
                                ExtendPrefixOutcome::Suspended(state) => {
                                    if !st.tail_mode && !st.slot_stolen_to_cpu[it.runner_idx] {
                                        st.queues.ext_long.push(ExtResumeItem {
                                            runner_idx: it.runner_idx,
                                            slot_idx: it.slot_idx,
                                            p_idx: it.p_idx,
                                            role: it.role,
                                            seq_idx: it.seq_idx,
                                            slice_start: it.slice_start,
                                            slice_len: it.slice_len,
                                            anchor_end: it.anchor_end,
                                            motif: it.motif,
                                            band_half_width: it.band_half_width,
                                            reverse_seq: it.reverse_seq,
                                            x_drop: it.x_drop,
                                            max_stagnant: it.max_stagnant,
                                            state,
                                        });
                                        st.prof.ext_l_promoted += 1;
                                    }
                                }
                            }
                        }
                        refill_locked(&mut st);
                        shared.cv_cpu.notify_all();
                        if st.live_runners == 0 && st.gpu_spawn_exhausted {
                            wake_all_gpus();
                        } else {
                            wake_ready_gpus(&st);
                        }
                    }
                    Err(e) => {
                        if handle_gpu_err(&mut st, e) {
                            break;
                        }
                    }
                }
            }
            DispatchBatch::P3Short(items, min_gpu) => {
                let t0 = Instant::now();
                let res = dispatch_phase3_queue_raw(
                    &items,
                    encoded_refs,
                    scoring_ref,
                    backend,
                    min_gpu,
                    0,
                );
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                let mut st = shared.state.lock().unwrap();
                st.gpu_busy[lane] = false;
                st.prof.rounds += 1;
                st.prof.p3_s_rounds += 1;
                st.prof.p3_s_cnt += items.len();
                st.prof.p3_s_ms += dt;
                match res {
                    Ok((raws, gpu_cnt)) => {
                        st.prof.p3_s_gpu_cnt += gpu_cnt;
                        for (it, raw) in items.into_iter().zip(raws.into_iter()) {
                            deliver_one(
                                &mut st,
                                it.runner_idx,
                                it.slot_idx,
                                it.p_idx,
                                GpuDelivery::Phase3 { raw },
                            );
                        }
                        refill_locked(&mut st);
                        shared.cv_cpu.notify_all();
                        if st.live_runners == 0 && st.gpu_spawn_exhausted {
                            wake_all_gpus();
                        } else {
                            wake_ready_gpus(&st);
                        }
                    }
                    Err(e) => {
                        if handle_gpu_err(&mut st, e) {
                            break;
                        }
                    }
                }
            }
            DispatchBatch::ExtLong(items, min_gpu) => {
                let n_items = items.len();
                let t0 = Instant::now();
                let res = dispatch_ext_long_queue(
                    items,
                    encoded_refs,
                    scoring_ref,
                    backend,
                    &fallback_pool,
                    min_gpu,
                );
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                let mut st = shared.state.lock().unwrap();
                st.gpu_busy[lane] = false;
                st.prof.rounds += 1;
                st.prof.ext_l_rounds += 1;
                st.prof.ext_l_cnt += n_items;
                st.prof.ext_l_ms += dt;
                match res {
                    Ok((outcomes, gpu_cnt)) => {
                        st.prof.ext_l_gpu_cnt += gpu_cnt;
                        for oc in outcomes {
                            match oc {
                                ExtLongStepOutcome::Done(
                                    runner_idx,
                                    slot_idx,
                                    p_idx,
                                    role,
                                    ex,
                                ) => {
                                    deliver_one(
                                        &mut st,
                                        runner_idx,
                                        slot_idx,
                                        p_idx,
                                        GpuDelivery::Ext { role, res: ex },
                                    );
                                }
                                ExtLongStepOutcome::Suspended(item) => {
                                    if !st.tail_mode && !st.slot_stolen_to_cpu[item.runner_idx] {
                                        st.queues.ext_long.push(item);
                                    }
                                }
                            }
                        }
                        refill_locked(&mut st);
                        shared.cv_cpu.notify_all();
                        if st.live_runners == 0 && st.gpu_spawn_exhausted {
                            wake_all_gpus();
                        } else {
                            wake_ready_gpus(&st);
                        }
                    }
                    Err(e) => {
                        if handle_gpu_err(&mut st, e) {
                            break;
                        }
                    }
                }
            }
            DispatchBatch::P3Long(items, min_gpu) => {
                let t0 = Instant::now();
                let res = dispatch_phase3_queue_raw(
                    &items,
                    encoded_refs,
                    scoring_ref,
                    backend,
                    min_gpu,
                    3,
                );
                let dt = t0.elapsed().as_secs_f64() * 1000.0;
                let mut st = shared.state.lock().unwrap();
                st.gpu_busy[lane] = false;
                st.prof.rounds += 1;
                st.prof.p3_l_rounds += 1;
                st.prof.p3_l_cnt += items.len();
                st.prof.p3_l_ms += dt;
                match res {
                    Ok((raws, gpu_cnt)) => {
                        st.prof.p3_l_gpu_cnt += gpu_cnt;
                        for (it, raw) in items.into_iter().zip(raws.into_iter()) {
                            deliver_one(
                                &mut st,
                                it.runner_idx,
                                it.slot_idx,
                                it.p_idx,
                                GpuDelivery::Phase3 { raw },
                            );
                        }
                        refill_locked(&mut st);
                        shared.cv_cpu.notify_all();
                        if st.live_runners == 0 && st.gpu_spawn_exhausted {
                            wake_all_gpus();
                        } else {
                            wake_ready_gpus(&st);
                        }
                    }
                    Err(e) => {
                        if handle_gpu_err(&mut st, e) {
                            break;
                        }
                    }
                }
            }
        }
    };

    std::thread::scope(|scope| {
        let shared = &shared;
        let refill_locked = &refill_locked;
        let wake_all_gpus = &wake_all_gpus;
        let wake_ready_gpus = &wake_ready_gpus;
        let run_gpu_lane_ref = &run_gpu_lane;
        for worker_id in 0..num_workers {
            let is_feeder = worker_id < num_feeders;
            scope.spawn(move || {
                loop {
                    enum WorkerWork {
                        Giant(usize),
                        AdvanceBatch(Vec<ShardRunner>),
                        Tail(ShardRunner),
                        StealCpu(usize),
                        StolenSlot(ShardRunner),
                    }
                    let work = {
                        let mut st = shared.state.lock().unwrap();
                        loop {
                            if st.abort_err.is_some() {
                                break None;
                            }
                            if is_feeder {
                                if (!allow_cpu_steal
                                    || (st.live_runners == 0 && st.gpu_spawn_exhausted))
                                    && !st.giant_q.is_empty()
                                {
                                    let gidx = st.giant_q.pop_front().unwrap();
                                    break Some(WorkerWork::Giant(gidx));
                                }
                                refill_locked(&mut st);
                                if !st.ready_q.is_empty() {
                                    st.busy_advancers += 1;
                                    if st.tail_mode {
                                        let runner = st.ready_q.pop_front().unwrap();
                                        break Some(WorkerWork::Tail(runner));
                                    } else {
                                        let n_pop = if st.ready_q.len() >= 64 {
                                            4
                                        } else if st.ready_q.len() >= 16 {
                                            2
                                        } else {
                                            1
                                        };
                                        let mut batch = Vec::with_capacity(n_pop);
                                        for _ in 0..n_pop {
                                            if let Some(r) = st.ready_q.pop_front() {
                                                batch.push(r);
                                            }
                                        }
                                        break Some(WorkerWork::AdvanceBatch(batch));
                                    }
                                }
                                if allow_cpu_steal && st.gpu_spawn_exhausted {
                                    if let Some(orig_idx) = work_deque.pop_back_cpu() {
                                        break Some(WorkerWork::StealCpu(orig_idx));
                                    }
                                }
                            } else {
                                if let Some(gidx) = st.giant_q.pop_front() {
                                    break Some(WorkerWork::Giant(gidx));
                                }
                                if !st.tail_mode && allow_cpu_steal && st.ready_q.len() < 8 {
                                    if let Some(orig_idx) = work_deque.pop_back_cpu() {
                                        break Some(WorkerWork::StealCpu(orig_idx));
                                    } else if !st.gpu_spawn_exhausted {
                                        st.gpu_spawn_exhausted = true;
                                        wake_all_gpus();
                                    }
                                }
                                if !st.tail_mode
                                    && allow_cpu_steal
                                    && st.gpu_spawn_exhausted
                                    && st.ready_q.len() < 8
                                {
                                    let above_floor = st.live_runners > gpu_min_live;
                                    let gpu_starved_non_sat = st.live_runners > tail_runner_cut
                                        && st.queues.ext_long.len() < 4
                                        && st.queues.p3_long.len() < 2
                                        && st.queues.phase0.len() < 96
                                        && st.queues.phase1.len() < 64;
                                    let victim = if above_floor || gpu_starved_non_sat {
                                        (0..st.slots.len())
                                            .filter(|&si| {
                                                if st.slot_stolen_to_cpu[si] {
                                                    return false;
                                                }
                                                let Some(r) = st.slots[si].as_ref() else {
                                                    return false;
                                                };
                                                above_floor
                                                    || r.next_commit_idx >= r.cluster_meta.len()
                                                    || !r.cluster_meta[r.next_commit_idx].0
                                            })
                                            .max_by_key(|&si| st.slot_rank[si])
                                    } else {
                                        None
                                    };
                                    if let Some(si) = victim {
                                        let runner = st.slots[si].take().unwrap();
                                        st.slot_stolen_to_cpu[si] = true;
                                        st.runner_in_flight[si] = true;
                                        st.pending_deliveries[si].clear();
                                        st.queues.phase0.retain(|it| it.runner_idx != si);
                                        st.queues.phase1.retain(|it| it.runner_slot_pidx().0 != si);
                                        st.queues.ext_short.retain(|it| it.runner_idx != si);
                                        st.queues.ext_long.retain(|it| it.runner_idx != si);
                                        st.queues.p3_short.retain(|it| it.runner_idx != si);
                                        st.queues.p3_long.retain(|it| it.runner_idx != si);
                                        st.live_runners -= 1;
                                        st.active_tail_steals += 1;
                                        if st.live_runners == 0 && st.gpu_spawn_exhausted {
                                            wake_all_gpus();
                                        } else {
                                            wake_ready_gpus(&st);
                                        }
                                        break Some(WorkerWork::StolenSlot(runner));
                                    }
                                }
                                if st.ready_q.is_empty() {
                                    refill_locked(&mut st);
                                }
                                if !st.ready_q.is_empty() {
                                    st.busy_advancers += 1;
                                    if st.tail_mode {
                                        let runner = st.ready_q.pop_front().unwrap();
                                        break Some(WorkerWork::Tail(runner));
                                    } else {
                                        let n_pop = if st.ready_q.len() >= 64 {
                                            4
                                        } else if st.ready_q.len() >= 16 {
                                            2
                                        } else {
                                            1
                                        };
                                        let mut batch = Vec::with_capacity(n_pop);
                                        for _ in 0..n_pop {
                                            if let Some(r) = st.ready_q.pop_front() {
                                                batch.push(r);
                                            }
                                        }
                                        break Some(WorkerWork::AdvanceBatch(batch));
                                    }
                                }
                            }
                            if st.live_runners == 0 && st.gpu_spawn_exhausted {
                                wake_all_gpus();
                                if st.active_giants == 0 && st.active_tail_steals == 0 {
                                    break None;
                                }
                            }
                            st = shared.cv_cpu.wait(st).unwrap();
                        }
                    };
                    let Some(item) = work else {
                        break;
                    };

                    match item {
                        WorkerWork::Giant(gidx) => {
                            let res = annotate_shard_with_gpu(
                                &shards[gidx],
                                &encoded_contigs[shards[gidx].contig_idx],
                                cfg,
                                Some(backend),
                            );
                            let mut st = shared.state.lock().unwrap();
                            match res {
                                Ok(hits) => {
                                    st.out_hits.push((gidx, hits));
                                    st.active_giants -= 1;
                                    if st.active_giants == 0 {
                                        st.prof.giant_wall_ms = st
                                            .giant_start
                                            .map_or(0.0, |t0| t0.elapsed().as_secs_f64() * 1000.0);
                                    }
                                    refill_locked(&mut st);
                                    if !st.ready_q.is_empty() {
                                        shared.cv_cpu.notify_all();
                                    }
                                    if st.live_runners == 0 && st.gpu_spawn_exhausted {
                                        wake_all_gpus();
                                        if st.active_giants == 0 && st.active_tail_steals == 0 {
                                            shared.cv_cpu.notify_all();
                                        }
                                    } else {
                                        wake_ready_gpus(&st);
                                    }
                                }
                                Err(e) => {
                                    st.active_giants -= 1;
                                    if st.abort_err.is_none() {
                                        st.abort_err = Some(e);
                                        shared.abort_flag.store(
                                            true,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                    shared.cv_cpu.notify_all();
                                    wake_all_gpus();
                                    break;
                                }
                            }
                        }
                        WorkerWork::StealCpu(orig_idx) => {
                            let sh = &shards[orig_idx];
                            let hits = annotate_shard(sh, &encoded_contigs[sh.contig_idx], cfg);
                            let mut st = shared.state.lock().unwrap();
                            st.out_hits.push((orig_idx, hits));
                            st.prof.cpu_stolen_shards += 1;
                            if !st.ready_q.is_empty() {
                                shared.cv_cpu.notify_all();
                            }
                            if st.live_runners == 0 && st.gpu_spawn_exhausted {
                                wake_all_gpus();
                                if st.active_giants == 0 && st.active_tail_steals == 0 {
                                    shared.cv_cpu.notify_all();
                                }
                            } else {
                                wake_ready_gpus(&st);
                            }
                        }
                        WorkerWork::AdvanceBatch(mut batch) => {
                            let t_adv = Instant::now();
                            let mut local_q = WaveBatchQueues::default();
                            for runner in &mut batch {
                                runner.advance(
                                    &encoded_contigs[runner.contig_idx],
                                    cfg,
                                    &mut local_q,
                                    min_gpu_period,
                                );
                            }
                            let adv_ms = t_adv.elapsed().as_secs_f64() * 1000.0;

                            let mut st = shared.state.lock().unwrap();
                            st.busy_advancers -= 1;
                            st.prof.cpu_adv_ms += adv_ms;
                            if !st.tail_mode {
                                st.queues.phase0.extend(local_q.phase0);
                                st.queues.phase1.extend(local_q.phase1);
                                st.queues.ext_short.extend(local_q.ext_short);
                                st.queues.ext_long.extend(local_q.ext_long);
                                st.queues.p3_short.extend(local_q.p3_short);
                                st.queues.p3_long.extend(local_q.p3_long);
                            }
                            for mut runner in batch {
                                let slot = runner.runner_idx;
                                if !st.pending_deliveries[slot].is_empty() {
                                    let pends = std::mem::take(&mut st.pending_deliveries[slot]);
                                    for (sidx, pidx, d) in pends {
                                        runner.apply_delivery(sidx, pidx, d);
                                    }
                                }
                                if runner.finished {
                                    let orig = st.slot_orig_idx[slot];
                                    st.out_hits.push((orig, runner.shard_hits));
                                    st.prof.spec_replays += runner.spec_replays;
                                    st.live_runners -= 1;
                                    st.runner_in_flight[slot] = false;
                                    st.free_slots.push(slot);
                                } else if st.tail_mode {
                                    st.ready_q.push_back(runner);
                                } else if runner.has_ready_cluster() {
                                    st.ready_q.push_back(runner);
                                } else {
                                    st.slots[slot] = Some(runner);
                                    st.runner_in_flight[slot] = false;
                                }
                            }
                            refill_locked(&mut st);
                            if st.ready_q.len() > 1 {
                                shared.cv_cpu.notify_all();
                            } else if !st.ready_q.is_empty() {
                                shared.cv_cpu.notify_one();
                            }
                            let all_done = st.live_runners == 0 && st.gpu_spawn_exhausted;
                            if all_done {
                                wake_all_gpus();
                                if st.active_giants == 0 && st.active_tail_steals == 0 {
                                    shared.cv_cpu.notify_all();
                                }
                            } else {
                                wake_ready_gpus(&st);
                            }
                        }
                        WorkerWork::Tail(mut runner) => {
                            let cidx = runner.contig_idx;
                            let res = finish_runner_tail(
                                &mut runner,
                                &encoded_contigs[cidx],
                                cfg,
                            );
                            let mut st = shared.state.lock().unwrap();
                            st.busy_advancers -= 1;
                            match res {
                                Ok(()) => {
                                    let slot = runner.runner_idx;
                                    let orig = st.slot_orig_idx[slot];
                                    st.out_hits.push((orig, runner.shard_hits));
                                    st.prof.spec_replays += runner.spec_replays;
                                    st.live_runners -= 1;
                                    st.runner_in_flight[slot] = false;
                                    st.free_slots.push(slot);
                                    refill_locked(&mut st);
                                    if !st.ready_q.is_empty() {
                                        shared.cv_cpu.notify_one();
                                    }
                                    if st.live_runners == 0 && st.gpu_spawn_exhausted {
                                        wake_all_gpus();
                                        if st.active_giants == 0 && st.active_tail_steals == 0 {
                                            shared.cv_cpu.notify_all();
                                        }
                                    }
                                }
                                Err(e) => {
                                    if st.abort_err.is_none() {
                                        st.abort_err = Some(e);
                                        shared.abort_flag.store(
                                            true,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                    shared.cv_cpu.notify_all();
                                    wake_all_gpus();
                                    break;
                                }
                            }
                        }
                        WorkerWork::StolenSlot(mut runner) => {
                            let cidx = runner.contig_idx;
                            let res = finish_runner_tail(
                                &mut runner,
                                &encoded_contigs[cidx],
                                cfg,
                            );
                            let mut st = shared.state.lock().unwrap();
                            st.active_tail_steals -= 1;
                            match res {
                                Ok(()) => {
                                    let slot = runner.runner_idx;
                                    let orig = st.slot_orig_idx[slot];
                                    st.out_hits.push((orig, runner.shard_hits));
                                    st.prof.spec_replays += runner.spec_replays;
                                    st.prof.gpu_shards = st.prof.gpu_shards.saturating_sub(1);
                                    st.prof.cpu_stolen_shards += 1;
                                    st.runner_in_flight[slot] = false;
                                    st.pending_deliveries[slot].clear();
                                    if st.live_runners == 0 && st.gpu_spawn_exhausted {
                                        wake_all_gpus();
                                        if st.active_giants == 0 && st.active_tail_steals == 0 {
                                            shared.cv_cpu.notify_all();
                                        }
                                    } else {
                                        if !st.ready_q.is_empty() {
                                            shared.cv_cpu.notify_one();
                                        }
                                        wake_ready_gpus(&st);
                                    }
                                }
                                Err(e) => {
                                    if st.abort_err.is_none() {
                                        st.abort_err = Some(e);
                                        shared.abort_flag.store(
                                            true,
                                            std::sync::atomic::Ordering::Relaxed,
                                        );
                                    }
                                    shared.cv_cpu.notify_all();
                                    wake_all_gpus();
                                    break;
                                }
                            }
                        }
                    }
                }
            });
        }

        for lane in 1..NUM_GPU_LANES {
            scope.spawn(move || run_gpu_lane_ref(lane));
        }
        run_gpu_lane_ref(0);
    });

    let mut st = shared.state.into_inner().unwrap();
    if let Some(e) = st.abort_err {
        return Err(e);
    }
    if let Some(t0) = st.tail_start {
        st.prof.tail_wall_ms = t0.elapsed().as_secs_f64() * 1000.0;
    }
    Ok((st.out_hits, st.prof))
}

/// Heterogeneous concurrent Stage 4 engine: shards with giant individual clusters (`max_cluster_len
/// >= 250 kb`, sorted descending) run in parallel on dedicated CPU+GPU hybrid Pass-2 threads
/// simultaneously while a double-ended CPU+GPU work-stealing deque routes high-period satellite
/// shards from the head to the 8-queue GPU wavefront scheduler and pure-STR / light shards from the
/// tail directly to CPU stealer threads.
fn annotate_shards_gpu(
    shards: &[ClusterShard],
    encoded_contigs: &[Vec<i8>],
    cfg: &ScanConfig,
    backend: &crate::cuda::CudaBackend,
    pool: &rayon::ThreadPool,
) -> Result<Vec<InternalHit>, String> {
    let prof = std::env::var("VAMPIRE_CUDA_PROFILE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);
    ADV_PROF_ENABLED.store(prof, std::sync::atomic::Ordering::Relaxed);
    if prof {
        ADV_PROF_SMALL_P_NS.store(0, std::sync::atomic::Ordering::Relaxed);
        ADV_PROF_CPU_P3_NS.store(0, std::sync::atomic::Ordering::Relaxed);
        ADV_PROF_FIN_P3_NS.store(0, std::sync::atomic::Ordering::Relaxed);
        ADV_PROF_REFILL_NS.store(0, std::sync::atomic::Ordering::Relaxed);
    }
    let min_wave_shards: usize = std::env::var("VAMPIRE_GPU_MIN_WAVE_SHARDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(64);
    let t_total_start = std::time::Instant::now();
    let encoded_refs: Vec<&[i8]> = encoded_contigs.iter().map(|v| v.as_slice()).collect();

    let mut cpu_giant_indices: Vec<(usize, usize)> = Vec::new();
    let mut gpu_wave_items: Vec<(usize, u64, usize)> = Vec::new();
    for (i, sh) in shards.iter().enumerate() {
        if sh.clusters.is_empty() {
            continue;
        }
        let max_cluster_len = sh
            .clusters
            .iter()
            .map(|c| c.end.saturating_sub(c.start) + 1)
            .max()
            .unwrap_or(0);
        if max_cluster_len >= 250_000 {
            cpu_giant_indices.push((i, max_cluster_len));
        } else {
            let raw_gpu_weight: u64 = sh
                .clusters
                .iter()
                .map(|c| {
                    let len = (c.end.saturating_sub(c.start) + 1) as u64;
                    let max_p = c.periods.iter().copied().max().unwrap_or(0) as u64;
                    if max_p >= 16 && len >= 48 {
                        len.saturating_mul(max_p.min(1024))
                    } else {
                        0
                    }
                })
                .sum();
            let gpu_weight = if raw_gpu_weight >= 100_000 {
                raw_gpu_weight
            } else {
                0
            };
            let bp_sum: usize = sh
                .clusters
                .iter()
                .map(|c| c.end.saturating_sub(c.start) + 1)
                .sum();
            gpu_wave_items.push((i, gpu_weight, bp_sum));
        }
    }
    if gpu_wave_items.len() < min_wave_shards {
        let raw_res: Result<Vec<Vec<InternalHit>>, String> = pool.install(|| {
            shards
                .par_iter()
                .map(|sh| {
                    let is_giant = sh
                        .clusters
                        .iter()
                        .any(|c| c.end.saturating_sub(c.start) + 1 >= 250_000);
                    annotate_shard_with_gpu(
                        sh,
                        &encoded_contigs[sh.contig_idx],
                        cfg,
                        if is_giant { Some(backend) } else { None },
                    )
                })
                .collect()
        });
        let raw_hits: Vec<InternalHit> = raw_res?.into_iter().flatten().collect();
        if prof {
            let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
            eprintln!(
                "[vampire-cuda-scan-prof] shards={} wave_shards={} min_wave_shards={} fast_cpu_bypass=1 total={:.1}ms",
                shards.len(),
                gpu_wave_items.len(),
                min_wave_shards,
                total_ms
            );
        }
        return Ok(raw_hits);
    }
    cpu_giant_indices.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    gpu_wave_items
        .sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.2.cmp(&a.2)).then_with(|| a.0.cmp(&b.0)));
    let cpu_giant_ids: Vec<usize> = cpu_giant_indices.into_iter().map(|(i, _)| i).collect();
    let wave_shard_cnt = gpu_wave_items.len();
    let deque_items: Vec<(usize, u64)> = gpu_wave_items
        .into_iter()
        .map(|(idx, weight, _)| (idx, weight))
        .collect();
    let work_deque = SharedWorkDeque::new(deque_items);

    let mut shard_results: Vec<Vec<InternalHit>> = vec![Vec::new(); shards.len()];
    let giant_cpu_ms: f64;
    let giant_shards = cpu_giant_ids.len();
    let wave_prof: WavefrontProf;
    let test_mode = min_wave_shards <= 16;
    let total_threads = cfg.threads.max(1);

    let compute_wave_split = |wave_budget: usize| -> (usize, bool, bool) {
        let num_workers = wave_budget.saturating_sub(2).max(1);
        let allow_zero_weight = test_mode || wave_budget <= 4;
        let allow_cpu_steal = !test_mode && wave_budget > 4;
        (num_workers, allow_zero_weight, allow_cpu_steal)
    };

    if wave_shard_cnt == 0 {
        let t_g = std::time::Instant::now();
        let gres: Result<Vec<(usize, Vec<InternalHit>)>, String> = pool.install(|| {
            cpu_giant_ids
                .par_iter()
                .map(|&idx| {
                    let hits = annotate_shard_with_gpu(
                        &shards[idx],
                        &encoded_contigs[shards[idx].contig_idx],
                        cfg,
                        Some(backend),
                    )?;
                    Ok((idx, hits))
                })
                .collect()
        });
        giant_cpu_ms = t_g.elapsed().as_secs_f64() * 1000.0;
        for (orig, hits) in gres? {
            shard_results[orig] = hits;
        }
        wave_prof = WavefrontProf::default();
    } else {
        let (num_workers, allow_zero_weight, allow_cpu_steal) = compute_wave_split(total_threads);
        let (w_out, wp) = run_wavefront_shards(
            &work_deque,
            shards,
            &cpu_giant_ids,
            encoded_contigs,
            &encoded_refs,
            cfg,
            backend,
            num_workers,
            allow_zero_weight,
            allow_cpu_steal,
            min_wave_shards,
        )?;
        for (orig, hits) in w_out {
            shard_results[orig] = hits;
        }
        giant_cpu_ms = wp.giant_wall_ms;
        wave_prof = wp;
    }

    if prof {
        let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
        let adv_small_p_ms =
            (ADV_PROF_SMALL_P_NS.load(std::sync::atomic::Ordering::Relaxed) as f64) / 1_000_000.0;
        let adv_cpu_p3_ms =
            (ADV_PROF_CPU_P3_NS.load(std::sync::atomic::Ordering::Relaxed) as f64) / 1_000_000.0;
        let adv_fin_p3_ms =
            (ADV_PROF_FIN_P3_NS.load(std::sync::atomic::Ordering::Relaxed) as f64) / 1_000_000.0;
        let adv_refill_ms =
            (ADV_PROF_REFILL_NS.load(std::sync::atomic::Ordering::Relaxed) as f64) / 1_000_000.0;
        eprintln!(
            "[vampire-cuda-scan-prof] shards={} wave_shards={} gpu_shards={} cpu_stolen_shards={} giant_shards={} giant_cpu_ms={:.1}ms rounds={} spec_replays={} tail_cpu_shards={} tail_wall_ms={:.1}ms total={:.1}ms | cpu_adv={:.1}ms | p0={}/{}@{}r ({:.1}ms) p1={}/{}@{}r ({:.1}ms) ext_s={}/{}@{}r ({:.1}ms) ext_l={}/{}@{}r prom={} ({:.1}ms) p3_s={}/{}@{}r ({:.1}ms) p3_l={}/{}@{}r ({:.1}ms) | adv_prof: small_p={:.1}ms cpu_p3={:.1}ms fin_p3={:.1}ms refill={:.1}ms",
            shards.len(),
            wave_shard_cnt,
            wave_prof.gpu_shards,
            wave_prof.cpu_stolen_shards,
            giant_shards,
            giant_cpu_ms,
            wave_prof.rounds,
            wave_prof.spec_replays,
            wave_prof.tail_cpu_shards,
            wave_prof.tail_wall_ms,
            total_ms,
            wave_prof.cpu_adv_ms,
            wave_prof.p0_gpu_cnt,
            wave_prof.p0_cnt,
            wave_prof.p0_rounds,
            wave_prof.p0_ms,
            wave_prof.p1_gpu_cnt,
            wave_prof.p1_cnt,
            wave_prof.p1_rounds,
            wave_prof.p1_ms,
            wave_prof.ext_s_gpu_cnt,
            wave_prof.ext_s_cnt,
            wave_prof.ext_s_rounds,
            wave_prof.ext_s_ms,
            wave_prof.ext_l_gpu_cnt,
            wave_prof.ext_l_cnt,
            wave_prof.ext_l_rounds,
            wave_prof.ext_l_promoted,
            wave_prof.ext_l_ms,
            wave_prof.p3_s_gpu_cnt,
            wave_prof.p3_s_cnt,
            wave_prof.p3_s_rounds,
            wave_prof.p3_s_ms,
            wave_prof.p3_l_gpu_cnt,
            wave_prof.p3_l_cnt,
            wave_prof.p3_l_rounds,
            wave_prof.p3_l_ms,
            adv_small_p_ms,
            adv_cpu_p3_ms,
            adv_fin_p3_ms,
            adv_refill_ms,
        );
    }

    let mut raw_hits = Vec::new();
    for hits in shard_results {
        raw_hits.extend(hits);
    }
    Ok(raw_hits)
}

#[inline]
fn overlap_len(a_start: usize, a_end: usize, b_start: usize, b_end: usize) -> usize {
    let s = a_start.max(b_start);
    let e = a_end.min(b_end);
    if e >= s {
        e - s + 1
    } else {
        0
    }
}

/// Returns true when `ov > 0` represents a minor boundary-tail overlap between two
/// distinct adjacent calls rather than competing annotations of the same locus:
/// - `ov <= max(p_left, p_right)`: single-period boundary overlap (always eligible when margins pass `min_score`).
/// - `max(p_left, p_right) < ov <= p_left + p_right`: two-sided boundary overshoot (each call
///   overshooting the shared boundary by <= 1 repeat unit), allowed only when the overlap is
///   a minor fraction (`<= 25%`) of both calls (`ov * 4 <= min(len_left, len_right)`).
#[inline]
fn is_boundary_overlap_compatible(
    ov: usize,
    p_left: usize,
    p_right: usize,
    len_left: usize,
    len_right: usize,
    max_ov_cap: usize,
) -> bool {
    if ov == 0 {
        return false;
    }
    let max_p = p_left.max(p_right);
    if ov <= max_p {
        return true;
    }
    let min_len = len_left.min(len_right);
    let sum_p = p_left.saturating_add(p_right);
    if ov <= sum_p && ov.saturating_mul(4) <= min_len {
        return true;
    }
    ov <= max_ov_cap && ov.saturating_mul(10) <= min_len
}

/// Solve same-period deduplication, exact O(m log m) 1D WIS DP, and optional secondary
/// emission within one connected overlap component.
fn solve_nms_component(
    mut comp_raw: Vec<InternalHit>,
    secondary: f64,
    min_score: i32,
    boundary_ov_cap: usize,
) -> Vec<InternalHit> {
    if comp_raw.is_empty() {
        return comp_raw;
    }

    // 1. Deduplicate identical/near-identical same-period hits from nearby clusters
    //    whose X-drop extensions walked into the same underlying array.
    comp_raw.sort_by(|a, b| {
        b.tail_score
            .cmp(&a.tail_score)
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.period.cmp(&b.period))
            .then_with(|| a.start.cmp(&b.start))
    });
    let mut comp: Vec<InternalHit> = Vec::with_capacity(comp_raw.len());
    for h in comp_raw {
        let len_h = h.end - h.start + 1;
        let dominated_same_p = comp.iter().any(|k| {
            let p_tol = (k.period.min(h.period) / 10).max(2);
            if k.period.abs_diff(h.period) > p_tol {
                return false;
            }
            let ov = overlap_len(k.start, k.end, h.start, h.end);
            let len_k = k.end - k.start + 1;
            ov * 2 >= len_h.min(len_k)
        });
        if !dominated_same_p {
            comp.push(h);
        }
    }

    // 2. Exact O(m log m) 1D WIS DP sorted by `end`.
    comp.sort_by(|a, b| {
        a.end
            .cmp(&b.end)
            .then_with(|| a.start.cmp(&b.start))
            .then_with(|| b.tail_score.cmp(&a.tail_score))
            .then_with(|| a.period.cmp(&b.period))
    });

    let m = comp.len();
    let max_p_in_comp = comp.iter().map(|h| h.period).max().unwrap_or(0);
    let mut dp_val: Vec<(i64, i64, i64)> = Vec::with_capacity(m);
    let mut dp_prev: Vec<Option<usize>> = vec![None; m];
    let mut prefix_best_val: Vec<(i64, i64, i64)> = Vec::with_capacity(m);
    let mut prefix_best_idx: Vec<usize> = Vec::with_capacity(m);

    for i in 0..m {
        let base = (
            comp[i].tail_score.max(1) as i64,
            comp[i].score as i64,
            -(comp[i].period as i64),
        );
        let mut best_val = base;
        let mut best_p: Option<usize> = None;
        let len_i = comp[i].end - comp[i].start + 1;

        let split = comp[..i].partition_point(|h| h.end < comp[i].start);
        if split > 0 {
            let pv = prefix_best_val[split - 1];
            let cand = (pv.0 + base.0, pv.1 + base.1, pv.2 + base.2);
            if cand > best_val {
                best_val = cand;
                best_p = Some(prefix_best_idx[split - 1]);
            }
        }

        // Case A (independent boundary-touching TRs): allow single-sided (`<= max_p`),
        // minor two-sided (`<= p_left + p_right` and <= 25% of both calls), or transition-tail
        // (`<= boundary_ov_cap` and <= 10% of both calls) boundary overlap when both non-overlapping
        // flanks remain valid alignments (`>= min_score`), crediting only the non-overlapping
        // marginal weight of `comp[i]` to prevent double-counting.
        let max_ov_for_i = max_p_in_comp
            .saturating_mul(2)
            .max((len_i / 10).min(boundary_ov_cap));
        let upper = comp[..i]
            .partition_point(|h| h.end < comp[i].start.saturating_add(max_ov_for_i));
        for j in split..upper {
            if comp[j].start >= comp[i].start {
                continue;
            }
            if let Some(pj) = dp_prev[j] {
                if comp[pj].end >= comp[i].start {
                    continue;
                }
            }
            let ov = overlap_len(comp[j].start, comp[j].end, comp[i].start, comp[i].end);
            let len_j = comp[j].end - comp[j].start + 1;
            if !is_boundary_overlap_compatible(
                ov,
                comp[j].period,
                comp[i].period,
                len_j,
                len_i,
                boundary_ov_cap,
            ) {
                continue;
            }
            let left_marg_len = comp[i].start - comp[j].start;
            let right_marg_len = comp[i].end.saturating_sub(comp[j].end);
            if left_marg_len == 0 || right_marg_len == 0 {
                continue;
            }
            let left_marg_score = ((comp[j].score as i64) * (left_marg_len as i64)) / (len_j as i64);
            let right_marg_score =
                ((comp[i].score as i64) * (right_marg_len as i64)) / (len_i as i64);
            if left_marg_score < (min_score as i64) || right_marg_score < (min_score as i64) {
                continue;
            }
            let right_marg_tail =
                (((comp[i].tail_score.max(1) as i64) * (right_marg_len as i64)) / (len_i as i64))
                    .max(1);
            let cand = (
                dp_val[j].0 + right_marg_tail,
                dp_val[j].1 + right_marg_score,
                dp_val[j].2 - (comp[i].period as i64),
            );
            if cand > best_val {
                best_val = cand;
                best_p = Some(j);
            }
        }

        dp_val.push(best_val);
        dp_prev[i] = best_p;
        if i == 0 || best_val > prefix_best_val[i - 1] {
            prefix_best_val.push(best_val);
            prefix_best_idx.push(i);
        } else {
            prefix_best_val.push(prefix_best_val[i - 1]);
            prefix_best_idx.push(prefix_best_idx[i - 1]);
        }
    }

    let mut best_end_idx = 0usize;
    for i in 1..m {
        if dp_val[i] > dp_val[best_end_idx] {
            best_end_idx = i;
        }
    }

    let mut chosen = vec![false; m];
    let mut cur = Some(best_end_idx);
    while let Some(c) = cur {
        chosen[c] = true;
        cur = dp_prev[c];
    }

    let mut comp_primaries: Vec<InternalHit> = Vec::new();
    let mut comp_kept: Vec<InternalHit> = Vec::new();
    for (i, h) in comp.iter().enumerate() {
        if chosen[i] {
            comp_primaries.push(h.clone());
            comp_kept.push(h.clone());
        }
    }

    if secondary < 1.0 {
        let mut rest: Vec<InternalHit> = comp
            .into_iter()
            .enumerate()
            .filter_map(|(i, h)| if !chosen[i] { Some(h) } else { None })
            .collect();
        rest.sort_by(|a, b| b.score.cmp(&a.score).then_with(|| a.period.cmp(&b.period)));
        for h in rest {
            let len_h = h.end - h.start + 1;
            let mut overlapping_primaries: Vec<&InternalHit> = Vec::new();
            for pri in &comp_primaries {
                let ov = overlap_len(pri.start, pri.end, h.start, h.end);
                if ov > 0
                    && !is_boundary_overlap_compatible(
                        ov,
                        pri.period,
                        h.period,
                        pri.end - pri.start + 1,
                        len_h,
                        boundary_ov_cap,
                    )
                {
                    overlapping_primaries.push(pri);
                }
            }
            if overlapping_primaries.len() == 1 {
                let pri = overlapping_primaries[0];
                let ratio_floor = (secondary * (pri.score as f64)).ceil() as i32;
                let same_period_kept = comp_kept.iter().any(|k| {
                    let ov = overlap_len(k.start, k.end, h.start, h.end);
                    k.period == h.period
                        && ov > 0
                        && !is_boundary_overlap_compatible(
                            ov,
                            k.period,
                            h.period,
                            k.end - k.start + 1,
                            len_h,
                            boundary_ov_cap,
                        )
                });
                if h.score >= ratio_floor && !same_period_kept {
                    comp_kept.push(h);
                }
            }
        }
    }

    comp_kept
}

/// Returns true when two motifs have compatible periods (`<= max_ed`) and a cyclic
/// edit distance within `max_ed` on strictly the same strand (not reverse-complement).
#[inline]
fn is_same_strand_compatible_motif(
    a_motif: &str,
    a_period: usize,
    b_motif: &str,
    b_period: usize,
    m_score: usize,
    mx_sum: usize,
) -> bool {
    let max_p = a_period.max(b_period);
    let max_ed = (m_score * max_p) / mx_sum;
    if a_period.abs_diff(b_period) > max_ed {
        return false;
    }
    let Some(ed_fwd) =
        cyclic_edit_distance_within(a_motif.as_bytes(), b_motif.as_bytes(), max_ed)
    else {
        return false;
    };
    let rc_motif = reverse_complement(b_motif);
    if let Some(ed_rc) =
        cyclic_edit_distance_within(a_motif.as_bytes(), rc_motif.as_bytes(), ed_fwd)
    {
        return ed_fwd == 0 && ed_rc == 0;
    }
    true
}

/// Reunify overlapping same-strand extensions of the same tandem repeat array before WIS NMS
/// so partial extensions whose mutual overlap exceeds WIS's minor-boundary-overlap cap are
/// optimally spliced instead of one being suppressed by mutual exclusion.
fn reunify_overlapping_same_strand_hits_component(
    mut comp: Vec<InternalHit>,
    encoded_contig: &[i8],
    cfg: &ScanConfig,
) -> Vec<InternalHit> {
    if comp.len() < 2 || cfg.scoring.match_score <= 0 || cfg.scoring.mismatch_penalty < 0 {
        return comp;
    }

    let scoring = &cfg.scoring;
    let m_score = scoring.match_score as usize;
    let x_pen = scoring.mismatch_penalty as usize;
    let mx_sum = m_score + x_pen;

    comp.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| b.end.cmp(&a.end))
            .then_with(|| b.tail_score.cmp(&a.tail_score))
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.period.cmp(&b.period))
            .then_with(|| a.motif.cmp(&b.motif))
    });

    struct ReunifyChain {
        items: Vec<InternalHit>,
        anchor_idx: usize,
        start: usize,
        end: usize,
        total_score: i32,
        max_item_score: i32,
        ops: Option<Vec<u8>>,
    }

    let materialize = |ch: ReunifyChain| -> Vec<InternalHit> {
        if ch.items.len() == 1 {
            return ch.items;
        }
        let anchor = &ch.items[ch.anchor_idx];
        let anchor_p = anchor.period;
        let anchor_motif = anchor.motif.clone();

        if cfg.skip_cigar {
            let start = ch.start;
            let end = ch.end;
            let final_seq = &encoded_contig[start..=end];
            let total_len = (end - start + 1) as f64;
            let mut sum_m = 0.0f64;
            let mut sum_i = 0.0f64;
            let mut weight_sum = 0.0f64;
            for h in &ch.items {
                let l = (h.end - h.start + 1) as f64;
                sum_m += (h.percent_matches as f64) * l;
                sum_i += (h.percent_indels as f64) * l;
                weight_sum += l;
            }
            let pm = if weight_sum > 0.0 {
                (sum_m / weight_sum).round() as i32
            } else {
                0
            };
            let pi = if weight_sum > 0.0 {
                (sum_i / weight_sum).round() as i32
            } else {
                0
            };
            let cn = (((total_len / (anchor_p.max(1) as f64)) * 10.0).round()) / 10.0;
            if pm < 60
                || cn < cfg.min_copy
                || ch.total_score < cfg.min_score
                || ch.total_score <= ch.max_item_score
            {
                return ch.items;
            }
            let has_hor = ch.items.iter().any(|h| h.has_higher_order_structure);
            let seq_str = decode_seq_bytes(final_seq);
            let (nt_counts, entropy) = compute_nt_composition_and_entropy(final_seq);
            return vec![InternalHit {
                contig_idx: ch.items[0].contig_idx,
                start,
                end,
                period: anchor_p,
                copy_number: cn,
                consensus_size: anchor_p,
                percent_matches: pm,
                percent_indels: pi,
                score: ch.total_score,
                tail_score: ch.total_score,
                nt_counts,
                entropy,
                has_higher_order_structure: has_hor,
                motif: anchor_motif,
                sequence: seq_str,
                cigar: ".".to_string(),
            }];
        }

        let mut ops = match ch.ops {
            Some(o) if !o.is_empty() => o,
            _ => return ch.items,
        };
        let mut start = ch.start;
        let mut end = ch.end;
        let raw_seq = &encoded_contig[start..=end];
        let (tl, tr) = trim_negative_flanks_from_ops(raw_seq, &ops, scoring);
        if (tl > 0 || tr < raw_seq.len()) && tr > tl && (tr - tl) >= anchor_p {
            ops = slice_ops_seq_range(&ops, tl, tr);
            start += tl;
            end = start + (tr - tl) - 1;
        }
        let final_seq = &encoded_contig[start..=end];
        let (copy1, tail_score) =
            split_copy1_and_tail_score(final_seq, &ops, anchor_p, scoring);
        let final_score = copy1.saturating_add(tail_score);
        let cn = compute_copy_number_from_ops(&ops, anchor_p);
        let (pm, pi) = compute_alignment_metrics(&ops, final_seq.len());
        if pm < 60
            || cn < cfg.min_copy
            || final_score < cfg.min_score
            || final_score <= ch.max_item_score
            || tail_score < 1
        {
            return ch.items;
        }
        let has_hor = ch.items.iter().any(|h| h.has_higher_order_structure);
        let cigar = ops_to_cigar(&ops, anchor_p);
        let seq_str = decode_seq_bytes(final_seq);
        let (nt_counts, entropy) = compute_nt_composition_and_entropy(final_seq);

        vec![InternalHit {
            contig_idx: ch.items[0].contig_idx,
            start,
            end,
            period: anchor_p,
            copy_number: cn,
            consensus_size: anchor_p,
            percent_matches: pm,
            percent_indels: pi,
            score: final_score,
            tail_score: tail_score.max(1),
            nt_counts,
            entropy,
            has_higher_order_structure: has_hor,
            motif: anchor_motif,
            sequence: seq_str,
            cigar,
        }]
    };

    let mut finished: Vec<InternalHit> = Vec::with_capacity(comp.len());
    let mut active: Vec<ReunifyChain> = Vec::new();
    let mut h_ops_buf: Vec<u8> = Vec::new();

    for h in comp {
        let mut idx = 0usize;
        while idx < active.len() {
            if active[idx].end < h.start {
                let ch = active.remove(idx);
                finished.extend(materialize(ch));
            } else {
                idx += 1;
            }
        }

        let mut best_attach: Option<(usize, i32, (i32, Reverse<usize>), Vec<u8>)> = None;
        let mut h_ops_parsed = false;

        for (cidx, ch) in active.iter_mut().enumerate() {
            if h.start <= ch.start || h.start > ch.end || h.end <= ch.end {
                continue;
            }
            let anchor = &ch.items[ch.anchor_idx];
            if !is_same_strand_compatible_motif(
                &anchor.motif,
                anchor.period,
                &h.motif,
                h.period,
                m_score,
                mx_sum,
            ) {
                continue;
            }

            let ch_tie = (ch.total_score, Reverse(ch.start));
            if cfg.skip_cigar {
                let ov = ch.end - h.start + 1;
                let len_ch = ch.end - ch.start + 1;
                let len_h = h.end - h.start + 1;
                let left_marg =
                    ((ch.total_score as i64) * ((h.start - ch.start) as i64)) / (len_ch as i64);
                let right_marg = ((h.score as i64) * ((len_h - ov) as i64)) / (len_h as i64);
                if left_marg < (cfg.min_score as i64) || right_marg < (cfg.min_score as i64) {
                    continue;
                }
                let spliced_score = ch.total_score.saturating_add(right_marg as i32);
                if spliced_score <= ch.total_score.max(h.score) {
                    continue;
                }
                let better = match &best_attach {
                    None => true,
                    Some((_, bs, btie, _)) => {
                        spliced_score > *bs || (spliced_score == *bs && ch_tie > *btie)
                    }
                };
                if better {
                    best_attach = Some((cidx, spliced_score, ch_tie, Vec::new()));
                }
            } else {
                if ch.ops.is_none() {
                    let mut parsed = Vec::new();
                    parse_cigar_ops_skip_prefix(&ch.items[0].cigar, 0, &mut parsed);
                    ch.ops = Some(parsed);
                }
                if !h_ops_parsed {
                    h_ops_buf.clear();
                    parse_cigar_ops_skip_prefix(&h.cigar, 0, &mut h_ops_buf);
                    h_ops_parsed = true;
                }
                let ch_ops = ch.ops.as_deref().unwrap_or(&[]);
                let lead_a = h.start - ch.start;
                let ov = ch.end - h.start + 1;
                let Some((spliced_score, _best_k, a_cut, b_cut)) = splice_overlapping_ops(
                    &encoded_contig[ch.start..=ch.end],
                    ch_ops,
                    &encoded_contig[h.start..=h.end],
                    &h_ops_buf,
                    lead_a,
                    ov,
                    scoring,
                ) else {
                    continue;
                };
                if spliced_score <= ch.total_score.max(h.score) {
                    continue;
                }
                let better = match &best_attach {
                    None => true,
                    Some((_, bs, btie, _)) => {
                        spliced_score > *bs || (spliced_score == *bs && ch_tie > *btie)
                    }
                };
                if better {
                    let mut spliced_ops =
                        Vec::with_capacity(a_cut + h_ops_buf.len().saturating_sub(b_cut));
                    spliced_ops.extend_from_slice(&ch_ops[..a_cut]);
                    spliced_ops.extend_from_slice(&h_ops_buf[b_cut..]);
                    best_attach = Some((cidx, spliced_score, ch_tie, spliced_ops));
                }
            }
        }

        if let Some((cidx, spliced_score, _, spliced_ops)) = best_attach {
            let ch = &mut active[cidx];
            let anchor = &ch.items[ch.anchor_idx];
            if h.score > anchor.score
                || (h.score == anchor.score && h.tail_score > anchor.tail_score)
            {
                ch.anchor_idx = ch.items.len();
            }
            ch.end = h.end;
            ch.total_score = spliced_score;
            ch.max_item_score = ch.max_item_score.max(h.score);
            if !cfg.skip_cigar {
                ch.ops = Some(spliced_ops);
            }
            ch.items.push(h);
        } else {
            let start = h.start;
            let end = h.end;
            let score = h.score;
            active.push(ReunifyChain {
                items: vec![h],
                anchor_idx: 0,
                start,
                end,
                total_score: score,
                max_item_score: score,
                ops: None,
            });
        }
    }

    for ch in active {
        finished.extend(materialize(ch));
    }

    // Post-pass: patch contained higher-scoring same-strand alignments inside wider same-strand
    // alignments (e.g., high-identity core sub-array covered by a broader array with valid flanks)
    // using exact O(L) Kadane optimal ops patching, O(1)-gated by `inner > outer` superiority.
    if finished.len() >= 2 {
        finished.sort_by(|a, b| {
            (b.end.saturating_sub(b.start))
                .cmp(&(a.end.saturating_sub(a.start)))
                .then_with(|| a.start.cmp(&b.start))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.period.cmp(&b.period))
                .then_with(|| a.motif.cmp(&b.motif))
        });
        let mut consumed = vec![false; finished.len()];
        let mut a_ops_buf: Vec<u8> = Vec::new();
        let mut b_ops_buf: Vec<u8> = Vec::new();
        for outer_idx in 0..finished.len() {
            if consumed[outer_idx] {
                continue;
            }
            // Pick highest-scoring eligible contained hit before touching CIGAR/DP replay.
            let mut candidates: Vec<usize> = (0..finished.len())
                .filter(|&inner_idx| {
                    if inner_idx == outer_idx || consumed[inner_idx] {
                        return false;
                    }
                    let outer = &finished[outer_idx];
                    let inner = &finished[inner_idx];
                    if outer.start > inner.start
                        || inner.end > outer.end
                        || (outer.start == inner.start && outer.end == inner.end)
                    {
                        return false;
                    }
                    let has_flank = inner.start.saturating_sub(outer.start) >= inner.period
                        || outer.end.saturating_sub(inner.end) >= inner.period;
                    if !has_flank {
                        return false;
                    }
                    if !(inner.score > outer.score || inner.tail_score > outer.tail_score) {
                        return false;
                    }
                    let max_p = outer.period.max(inner.period);
                    let max_ed = (m_score * max_p) / mx_sum;
                    outer.period.abs_diff(inner.period) <= max_ed
                })
                .collect();
            if candidates.is_empty() {
                continue;
            }
            candidates.sort_by(|&ia, &ib| {
                let ha = &finished[ia];
                let hb = &finished[ib];
                hb.score
                    .cmp(&ha.score)
                    .then_with(|| hb.tail_score.cmp(&ha.tail_score))
                    .then_with(|| ha.start.cmp(&hb.start))
                    .then_with(|| ha.end.cmp(&hb.end))
            });

            for inner_idx in candidates {
                if consumed[inner_idx] {
                    continue;
                }
                let outer = &finished[outer_idx];
                let inner = &finished[inner_idx];
                if !is_same_strand_compatible_motif(
                    &outer.motif,
                    outer.period,
                    &inner.motif,
                    inner.period,
                    m_score,
                    mx_sum,
                ) {
                    continue;
                }
                let max_orig_score = outer.score.max(inner.score);
                let anchor_p = inner.period;
                let anchor_motif = inner.motif.clone();

                let patched_hit = if cfg.skip_cigar {
                    let outer_len = outer.end - outer.start + 1;
                    let left_len = inner.start - outer.start;
                    let right_len = outer.end - inner.end;
                    let left_marg = ((outer.score as i64) * (left_len as i64)) / (outer_len as i64);
                    let right_marg = ((outer.score as i64) * (right_len as i64)) / (outer_len as i64);
                    let final_score =
                        inner.score.saturating_add(left_marg.saturating_add(right_marg) as i32);
                    let total_len = outer_len as f64;
                    let cn = (((total_len / (anchor_p.max(1) as f64)) * 10.0).round()) / 10.0;
                    let pm = outer.percent_matches.max(inner.percent_matches);
                    let pi = inner.percent_indels;
                    if pm < 60
                        || cn < cfg.min_copy
                        || final_score < cfg.min_score
                        || final_score <= max_orig_score
                    {
                        None
                    } else {
                        Some(InternalHit {
                            contig_idx: outer.contig_idx,
                            start: outer.start,
                            end: outer.end,
                            period: anchor_p,
                            copy_number: cn,
                            consensus_size: anchor_p,
                            percent_matches: pm,
                            percent_indels: pi,
                            score: final_score,
                            tail_score: final_score,
                            nt_counts: outer.nt_counts,
                            entropy: outer.entropy,
                            has_higher_order_structure: outer.has_higher_order_structure
                                || inner.has_higher_order_structure,
                            motif: anchor_motif,
                            sequence: outer.sequence.clone(),
                            cigar: ".".to_string(),
                        })
                    }
                } else {
                    a_ops_buf.clear();
                    b_ops_buf.clear();
                    parse_cigar_ops_skip_prefix(&outer.cigar, 0, &mut a_ops_buf);
                    parse_cigar_ops_skip_prefix(&inner.cigar, 0, &mut b_ops_buf);
                    let lead_a = inner.start - outer.start;
                    let Some((_patched_sc, a_l, b_l, b_r, a_r)) = patch_contained_ops(
                        &encoded_contig[outer.start..=outer.end],
                        &a_ops_buf,
                        &encoded_contig[inner.start..=inner.end],
                        &b_ops_buf,
                        lead_a,
                        scoring,
                    ) else {
                        continue;
                    };
                    let mut ops = Vec::with_capacity(
                        a_l + b_r.saturating_sub(b_l) + a_ops_buf.len().saturating_sub(a_r),
                    );
                    ops.extend_from_slice(&a_ops_buf[..a_l]);
                    ops.extend_from_slice(&b_ops_buf[b_l..b_r]);
                    ops.extend_from_slice(&a_ops_buf[a_r..]);
                    let mut start = outer.start;
                    let mut end = outer.end;
                    let raw_seq = &encoded_contig[start..=end];
                    let (tl, tr) = trim_negative_flanks_from_ops(raw_seq, &ops, scoring);
                    if (tl > 0 || tr < raw_seq.len()) && tr > tl && (tr - tl) >= anchor_p {
                        ops = slice_ops_seq_range(&ops, tl, tr);
                        start += tl;
                        end = start + (tr - tl) - 1;
                    }
                    let final_seq = &encoded_contig[start..=end];
                    let (copy1, tail_score) =
                        split_copy1_and_tail_score(final_seq, &ops, anchor_p, scoring);
                    let final_score = copy1.saturating_add(tail_score);
                    let cn = compute_copy_number_from_ops(&ops, anchor_p);
                    let (pm, pi) = compute_alignment_metrics(&ops, final_seq.len());
                    if pm < 60
                        || cn < cfg.min_copy
                        || final_score < cfg.min_score
                        || final_score <= max_orig_score
                        || tail_score < 1
                    {
                        None
                    } else {
                        let cigar = ops_to_cigar(&ops, anchor_p);
                        let seq_str = decode_seq_bytes(final_seq);
                        let (nt_counts, entropy) = compute_nt_composition_and_entropy(final_seq);
                        Some(InternalHit {
                            contig_idx: outer.contig_idx,
                            start,
                            end,
                            period: anchor_p,
                            copy_number: cn,
                            consensus_size: anchor_p,
                            percent_matches: pm,
                            percent_indels: pi,
                            score: final_score,
                            tail_score: tail_score.max(1),
                            nt_counts,
                            entropy,
                            has_higher_order_structure: outer.has_higher_order_structure
                                || inner.has_higher_order_structure,
                            motif: anchor_motif,
                            sequence: seq_str,
                            cigar,
                        })
                    }
                };

                if let Some(patched) = patched_hit {
                    finished[outer_idx] = patched;
                    consumed[inner_idx] = true;
                    break;
                }
            }
        }
        if consumed.iter().any(|&c| c) {
            let mut keep_idx = 0usize;
            finished.retain(|_| {
                let k = !consumed[keep_idx];
                keep_idx += 1;
                k
            });
        }
    }

    finished
}

/// Partition contig hits into disjoint overlap components and reunify overlapping
/// same-strand fragments of the same tandem repeat array before NMS WIS selection.
fn reunify_overlapping_same_strand_hits(
    mut hits: Vec<InternalHit>,
    encoded_contig: &[i8],
    cfg: &ScanConfig,
) -> Vec<InternalHit> {
    if hits.len() < 2 || cfg.scoring.match_score <= 0 || cfg.scoring.mismatch_penalty < 0 {
        return hits;
    }

    hits.sort_by_key(|h| (h.start, h.end));
    let mut comps: Vec<Vec<InternalHit>> = Vec::new();
    let mut cur: Vec<InternalHit> = Vec::new();
    let mut comp_max_end = 0usize;
    for h in hits {
        if cur.is_empty() {
            comp_max_end = h.end;
            cur.push(h);
        } else if h.start <= comp_max_end {
            comp_max_end = comp_max_end.max(h.end);
            cur.push(h);
        } else {
            comps.push(std::mem::take(&mut cur));
            comp_max_end = h.end;
            cur.push(h);
        }
    }
    if !cur.is_empty() {
        comps.push(cur);
    }

    let mut out: Vec<InternalHit> = if comps.len() >= 8 {
        comps
            .into_par_iter()
            .flat_map(|c| reunify_overlapping_same_strand_hits_component(c, encoded_contig, cfg))
            .collect()
    } else {
        comps
            .into_iter()
            .flat_map(|c| reunify_overlapping_same_strand_hits_component(c, encoded_contig, cfg))
            .collect()
    };

    out.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.period.cmp(&b.period))
    });
    out
}

/// Contig-level Non-Maximum Suppression & `--secondary` resolution.
/// Partitions into disjoint connected overlap components first, then solves each component
/// in parallel via `solve_nms_component` (`tail_score` weighted O(m log m) exact 1D WIS DP).
fn nms_contig_hits(
    mut hits: Vec<InternalHit>,
    secondary: f64,
    min_score: i32,
    boundary_ov_cap: usize,
) -> Vec<InternalHit> {
    if hits.is_empty() {
        return hits;
    }

    hits.sort_by_key(|h| (h.start, h.end));
    let mut comps: Vec<Vec<InternalHit>> = Vec::new();
    let mut cur: Vec<InternalHit> = Vec::new();
    let mut comp_max_end = 0usize;
    for h in hits {
        if cur.is_empty() {
            comp_max_end = h.end;
            cur.push(h);
        } else if h.start <= comp_max_end {
            comp_max_end = comp_max_end.max(h.end);
            cur.push(h);
        } else {
            comps.push(std::mem::take(&mut cur));
            comp_max_end = h.end;
            cur.push(h);
        }
    }
    if !cur.is_empty() {
        comps.push(cur);
    }

    let mut kept: Vec<InternalHit> = if comps.len() >= 8 {
        comps
            .into_par_iter()
            .flat_map(|c| solve_nms_component(c, secondary, min_score, boundary_ov_cap))
            .collect()
    } else {
        comps
            .into_iter()
            .flat_map(|c| solve_nms_component(c, secondary, min_score, boundary_ov_cap))
            .collect()
    };

    kept.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.period.cmp(&b.period))
    });
    kept
}

#[inline]
fn base_bucket(b: u8) -> usize {
    match b {
        b'A' | b'a' => 0,
        b'C' | b'c' => 1,
        b'G' | b'g' => 2,
        b'T' | b't' => 3,
        _ => 4,
    }
}

/// Exact k-bounded banded Levenshtein edit distance using tight diagonal slack bounds
/// and per-row remaining-indel lower-bound early exit.
fn bounded_edit_distance(
    a: &[u8],
    b: &[u8],
    max_k: usize,
    row_buf: &mut Vec<usize>,
) -> Option<usize> {
    let m = a.len();
    let n = b.len();
    let d_end = (n as isize) - (m as isize);
    let abs_d = d_end.unsigned_abs();
    if abs_d > max_k {
        return None;
    }
    if m == 0 {
        return Some(n);
    }
    if n == 0 {
        return Some(m);
    }

    let inf = max_k + 1;
    let slack = ((max_k - abs_d) / 2) as isize;
    let off_min = 0isize.min(d_end) - slack;
    let off_max = 0isize.max(d_end) + slack;

    if row_buf.len() < n + 1 {
        row_buf.resize(n + 1, inf);
    }
    let j_hi_0 = (off_max.min(n as isize)).max(0) as usize;
    for j in 0..=j_hi_0 {
        row_buf[j] = j;
    }
    if j_hi_0 < n {
        row_buf[j_hi_0 + 1] = inf;
    }

    let mut prev_j_lo = 0usize;
    let mut prev_j_hi = j_hi_0;

    for i in 1..=m {
        let j_lo = ((i as isize + off_min).max(0) as usize).min(n);
        let j_hi = ((i as isize + off_max).min(n as isize).max(0)) as usize;
        if j_hi < j_lo {
            return None;
        }
        let mut prev_diag = if j_lo > 0 && j_lo - 1 >= prev_j_lo && j_lo - 1 <= prev_j_hi {
            row_buf[j_lo - 1]
        } else {
            inf
        };
        if j_hi > prev_j_hi {
            row_buf[j_hi] = inf;
        }

        let ai = a[i - 1];
        let mut row_min_lb = inf;
        let rem_i = (m - i) as isize;

        for j in j_lo..=j_hi {
            let up = if j <= prev_j_hi && j >= prev_j_lo {
                row_buf[j]
            } else {
                inf
            };
            let left = if j > j_lo { row_buf[j - 1] } else { inf };
            let diag = prev_diag;
            prev_diag = up;

            let val = if j == 0 {
                i.min(inf)
            } else {
                let sub = if ai == b[j - 1] {
                    diag
                } else {
                    diag.saturating_add(1)
                };
                sub.min(up.saturating_add(1))
                    .min(left.saturating_add(1))
                    .min(inf)
            };
            row_buf[j] = val;
            let rem_indel = ((n as isize - j as isize) - rem_i).unsigned_abs();
            let total_lb = val.saturating_add(rem_indel);
            if total_lb < row_min_lb {
                row_min_lb = total_lb;
            }
        }
        if row_min_lb > max_k {
            return None;
        }
        prev_j_lo = j_lo;
        prev_j_hi = j_hi;
    }

    let ans = row_buf[n];
    if ans <= max_k {
        Some(ans)
    } else {
        None
    }
}

/// Exact k-bounded cyclic edit distance `min_{r} ed(a, rot(b, r))`.
/// Uses O(n) base-count lower bound and 8-mer shift voting to evaluate the best
/// phase first (tightening `best` immediately on matches) while still guaranteeing
/// exactness across all rotations up to `max_k`.
fn cyclic_edit_distance_within(a: &[u8], b: &[u8], max_k: usize) -> Option<usize> {
    let (s1, s2) = if a.len() <= b.len() {
        (a, b)
    } else {
        (b, a)
    };
    let m = s1.len();
    let n = s2.len();
    if n - m > max_k {
        return None;
    }
    if m == 0 {
        return Some(n);
    }

    let mut c1 = [0usize; 5];
    let mut c2 = [0usize; 5];
    for &x in s1 {
        c1[base_bucket(x)] += 1;
    }
    for &x in s2 {
        c2[base_bucket(x)] += 1;
    }
    let mut pos_lb = 0usize;
    let mut neg_lb = 0usize;
    for k in 0..5 {
        if c1[k] > c2[k] {
            pos_lb += c1[k] - c2[k];
        } else {
            neg_lb += c2[k] - c1[k];
        }
    }
    if pos_lb.max(neg_lb) > max_k {
        return None;
    }

    let mut bb = Vec::with_capacity(2 * n);
    bb.extend_from_slice(s2);
    bb.extend_from_slice(s2);

    let mut order: Vec<usize> = (0..n).collect();
    if m >= 16 {
        let mut votes = vec![0u16; n];
        let klen = 8usize;
        let step = ((m - klen) / 16).max(1);
        let mut a_pos = 0usize;
        let mut probes = 0usize;
        while a_pos + klen <= m && probes < 16 {
            let needle = &s1[a_pos..a_pos + klen];
            for bb_pos in 0..n {
                if &bb[bb_pos..bb_pos + klen] == needle {
                    let r = (bb_pos + n - (a_pos % n)) % n;
                    votes[r] = votes[r].saturating_add(1);
                }
            }
            a_pos += step;
            probes += 1;
        }
        order.sort_by(|&r1, &r2| votes[r2].cmp(&votes[r1]).then_with(|| r1.cmp(&r2)));
    }

    let mut best: Option<usize> = None;
    let mut row_buf = Vec::new();
    for r in order {
        let cur_cap = match best {
            Some(0) => return Some(0),
            Some(b_val) => b_val - 1,
            None => max_k,
        };
        if let Some(d) = bounded_edit_distance(s1, &bb[r..r + n], cur_cap, &mut row_buf) {
            best = Some(d);
            if d == 0 {
                return Some(0);
            }
        }
    }
    best
}

/// Parse CIGAR ops (`=`, `X`, `I`, `D`, `M`), ignoring `/` delimiters and skipping
/// the first `skip_seq_bases` sequence-consuming ops (along with any preceding `D` ops).
fn parse_cigar_ops_skip_prefix(cigar: &str, skip_seq_bases: usize, out_ops: &mut Vec<u8>) {
    let mut skipped = 0usize;
    let mut count = 0usize;
    for b in cigar.bytes() {
        if b == b'/' {
            count = 0;
            continue;
        }
        if b.is_ascii_digit() {
            count = count * 10 + ((b - b'0') as usize);
            continue;
        }
        let n = count.max(1);
        count = 0;
        let op = if b == b'M' { b'=' } else { b };
        let consumes_seq = matches!(op, b'=' | b'X' | b'I');
        if skipped < skip_seq_bases {
            if consumes_seq {
                let rem_skip = skip_seq_bases - skipped;
                if n <= rem_skip {
                    skipped += n;
                } else {
                    skipped = skip_seq_bases;
                    out_ops.extend(std::iter::repeat_n(op, n - rem_skip));
                }
            }
        } else {
            out_ops.extend(std::iter::repeat_n(op, n));
        }
    }
}

#[allow(dead_code)]
fn trim_cigar_prefix_seq_bases(cigar: &str, skip_seq_bases: usize, m: usize) -> String {
    let mut ops = Vec::new();
    parse_cigar_ops_skip_prefix(cigar, skip_seq_bases, &mut ops);
    ops_to_cigar(&ops, m)
}

/// Stage 5 post-NMS same-strand structural stitch:
/// Reunifies same-strand arrays broken only by intra-array monomer-duplication phase jumps
/// without magic numbers:
/// 1) Gap/overlap geometry: disjoint `gap <= 2 * max_p` or WIS overlap `ov <= max_p` (`cur.end > prev.end`),
/// 2) Scoring-derived cyclic identity `q* = X / (M + X)`: `ed_fwd <= floor((1 - q*) * max_p)` and `ed_fwd < ed_rc`,
/// 3) Bridge continuity: `cyclic_dp_forward_2row(gap_seq, anchor_motif) > -x_drop` and net score gain `chain_score + gap_score + cur_score > max(chain_score, cur_score)`.
/// Each stitched chain is materialized once in O(N) sequence length.
fn stitch_same_strand_hits(
    hits: Vec<InternalHit>,
    encoded_contig: &[i8],
    cfg: &ScanConfig,
) -> Vec<InternalHit> {
    if hits.len() < 2 || cfg.scoring.match_score <= 0 || cfg.scoring.mismatch_penalty < 0 {
        return hits;
    }

    let scoring = &cfg.scoring;
    let m_score = scoring.match_score as usize;
    let x_pen = scoring.mismatch_penalty as usize;
    let mx_sum = m_score + x_pen;
    let boundary_ov_cap = compute_xdrop_params(1, scoring).1.saturating_mul(2);

    struct ActiveChain {
        items: Vec<InternalHit>,
        anchor_idx: usize,
        anchor_motif_enc: Vec<i8>,
        total_score: i32,
        end: usize,
        max_period: usize,
    }

    let mut finished: Vec<InternalHit> = Vec::with_capacity(hits.len());
    let mut active: Vec<ActiveChain> = Vec::new();

    // Materialize a chain (single pass when chain.items.len() >= 2; zero-cost move when len == 1).
    let materialize = |chain: ActiveChain| -> Vec<InternalHit> {
        if chain.items.len() == 1 {
            return chain.items;
        }
        let anchor = &chain.items[chain.anchor_idx];
        let anchor_p = anchor.period;
        let anchor_motif_str = anchor.motif.clone();
        let anchor_motif_enc = chain.anchor_motif_enc;
        let start = chain.items[0].start;
        let end = chain.end;
        let final_seq = &encoded_contig[start..=end];
        let seq_str = decode_seq_bytes(final_seq);
        let (nt_counts, entropy) = compute_nt_composition_and_entropy(final_seq);

        if cfg.skip_cigar {
            let total_len = (end - start + 1) as f64;
            let mut sum_m = 0.0f64;
            let mut sum_i = 0.0f64;
            let mut weight_sum = 0.0f64;
            for h in &chain.items {
                let l = (h.end - h.start + 1) as f64;
                sum_m += (h.percent_matches as f64) * l;
                sum_i += (h.percent_indels as f64) * l;
                weight_sum += l;
            }
            let pm = if weight_sum > 0.0 {
                (sum_m / weight_sum).round() as i32
            } else {
                0
            };
            let pi = if weight_sum > 0.0 {
                (sum_i / weight_sum).round() as i32
            } else {
                0
            };
            let cn = (((total_len / (anchor_p.max(1) as f64)) * 10.0).round()) / 10.0;
            if pm < 60 || cn < cfg.min_copy || chain.total_score < cfg.min_score {
                return chain.items;
            }
            let has_hor = chain.items.iter().any(|h| h.has_higher_order_structure);
            return vec![InternalHit {
                contig_idx: chain.items[0].contig_idx,
                start,
                end,
                period: anchor_p,
                copy_number: cn,
                consensus_size: anchor_p,
                percent_matches: pm,
                percent_indels: pi,
                score: chain.total_score,
                tail_score: chain.total_score,
                nt_counts,
                entropy,
                has_higher_order_structure: has_hor,
                motif: anchor_motif_str,
                sequence: seq_str,
                cigar: ".".to_string(),
            }];
        }

        let band_hw = adaptive_band_width(anchor_p);
        let mut combined_ops: Vec<u8> = Vec::with_capacity(final_seq.len() + 64);
        parse_cigar_ops_skip_prefix(&chain.items[0].cigar, 0, &mut combined_ops);
        let mut cur_end = chain.items[0].end;
        let mut exact_score: i32 = chain.items[0].score;
        for h in chain.items.iter().skip(1) {
            if h.start > cur_end + 1 {
                let gap_enc = &encoded_contig[cur_end + 1..h.start];
                let gap_aln = cyclic_dp_align_checkpointed_banded(
                    gap_enc,
                    &anchor_motif_enc,
                    scoring,
                    64,
                    band_hw,
                );
                exact_score = exact_score.saturating_add(gap_aln.score);
                combined_ops.extend_from_slice(&gap_aln.ops);
                parse_cigar_ops_skip_prefix(&h.cigar, 0, &mut combined_ops);
                exact_score = exact_score.saturating_add(h.score);
            } else if h.start == cur_end + 1 {
                parse_cigar_ops_skip_prefix(&h.cigar, 0, &mut combined_ops);
                exact_score = exact_score.saturating_add(h.score);
            } else {
                let ov = cur_end - h.start + 1;
                let len_h = h.end - h.start + 1;
                parse_cigar_ops_skip_prefix(&h.cigar, ov, &mut combined_ops);
                let marg_s = ((h.score as i64) * ((len_h - ov) as i64) / (len_h as i64)) as i32;
                exact_score = exact_score.saturating_add(marg_s);
            }
            cur_end = h.end;
        }

        let cn = compute_copy_number_from_ops(&combined_ops, anchor_p);
        let (pm, pi) = compute_alignment_metrics(&combined_ops, final_seq.len());
        let final_score = exact_score;
        if pm < 60 || cn < cfg.min_copy || final_score < cfg.min_score {
            return chain.items;
        }
        let cigar = ops_to_cigar(&combined_ops, anchor_p);
        let (_, tail_score) =
            split_copy1_and_tail_score(final_seq, &combined_ops, anchor_p, scoring);
        let tail_score = tail_score.max(1);

        let has_hor = chain.items.iter().any(|h| h.has_higher_order_structure);
        vec![InternalHit {
            contig_idx: chain.items[0].contig_idx,
            start,
            end,
            period: anchor_p,
            copy_number: cn,
            consensus_size: anchor_p,
            percent_matches: pm,
            percent_indels: pi,
            score: final_score,
            tail_score,
            nt_counts,
            entropy,
            has_higher_order_structure: has_hor,
            motif: anchor_motif_str,
            sequence: seq_str,
            cigar,
        }]
    };

    for h in hits {
        // Retire active chains whose window can no longer reach `h.start`.
        let mut idx = 0usize;
        while idx < active.len() {
            let max_possible_p = active[idx].max_period.max(cfg.max_period);
            if h.start > active[idx].end.saturating_add(2 * max_possible_p) {
                let ch = active.remove(idx);
                finished.extend(materialize(ch));
            } else {
                idx += 1;
            }
        }

        // Try attaching `h` to a compatible active chain.
        let mut target_chain: Option<(usize, i32)> = None;
        for (cidx, ch) in active.iter().enumerate() {
            if h.end <= ch.end {
                continue;
            }
            let anchor = &ch.items[ch.anchor_idx];
            let max_p = anchor.period.max(h.period);
            let gap_ok = if h.start > ch.end {
                (h.start - ch.end - 1) <= 2 * max_p
            } else {
                let ov = ch.end - h.start + 1;
                let len_ch = ch.end - ch.items[0].start + 1;
                let len_h = h.end - h.start + 1;
                is_boundary_overlap_compatible(
                    ov,
                    anchor.period,
                    h.period,
                    len_ch,
                    len_h,
                    boundary_ov_cap,
                )
            };
            if !gap_ok {
                continue;
            }

            let max_ed = (m_score * max_p) / mx_sum;
            let ed_fwd = match cyclic_edit_distance_within(
                anchor.motif.as_bytes(),
                h.motif.as_bytes(),
                max_ed,
            ) {
                Some(d) => d,
                None => continue,
            };
            let rc_motif = reverse_complement(&h.motif);
            // Require strictly closer orientation (`ed_fwd < ed_rc`), unless the motif itself is
            // palindromic (self-reverse-complement cyclic rotation, where forward == RC identically).
            if let Some(ed_rc) =
                cyclic_edit_distance_within(anchor.motif.as_bytes(), rc_motif.as_bytes(), ed_fwd)
            {
                let h_self_rc = ed_fwd == 0 && ed_rc == 0;
                if !h_self_rc {
                    continue;
                }
            }

            let bridge_score = if h.start > ch.end + 1 {
                let gap_enc = &encoded_contig[ch.end + 1..h.start];
                let fwd = cyclic_dp_forward_2row(
                    gap_enc,
                    &ch.anchor_motif_enc,
                    scoring,
                    adaptive_band_width(anchor.period),
                );
                let (x_drop, _) = compute_xdrop_params(max_p, scoring);
                if fwd.score <= -x_drop {
                    continue;
                }
                fwd.score
            } else if h.start == ch.end + 1 {
                0
            } else {
                // Overlapping junction (`ov <= max_p`): deduct trimmed bases from `h.score`.
                let ov = ch.end - h.start + 1;
                let len_h = h.end - h.start + 1;
                let marg_h = ((h.score as i64) * ((len_h - ov) as i64) / (len_h as i64)) as i32;
                if marg_h < cfg.min_score {
                    continue;
                }
                marg_h - h.score
            };

            let new_total = ch.total_score.saturating_add(bridge_score).saturating_add(h.score);
            if new_total <= ch.total_score.max(h.score) {
                continue;
            }
            target_chain = Some((cidx, bridge_score));
            break;
        }

        if let Some((cidx, bridge_score)) = target_chain {
            let ch = &mut active[cidx];
            let anchor = &ch.items[ch.anchor_idx];
            if h.score > anchor.score
                || (h.score == anchor.score && h.tail_score > anchor.tail_score)
            {
                ch.anchor_idx = ch.items.len();
                ch.anchor_motif_enc = encode_seq_bytes(h.motif.as_bytes());
            }
            ch.end = h.end;
            ch.max_period = ch.max_period.max(h.period);
            ch.total_score = ch.total_score.saturating_add(bridge_score).saturating_add(h.score);
            ch.items.push(h);
        } else {
            let motif_enc = encode_seq_bytes(h.motif.as_bytes());
            let end = h.end;
            let p = h.period;
            let s = h.score;
            active.push(ActiveChain {
                items: vec![h],
                anchor_idx: 0,
                anchor_motif_enc: motif_enc,
                total_score: s,
                end,
                max_period: p,
            });
        }
    }

    for ch in active {
        finished.extend(materialize(ch));
    }

    // Post-pass: patch contained higher-scoring same-strand alignments inside wider same-strand
    // alignments (e.g., high-identity core sub-array covered by a broader array with valid flanks)
    // using exact O(L) Kadane optimal ops patching, O(1)-gated by `inner > outer` superiority.
    if finished.len() >= 2 {
        finished.sort_by(|a, b| {
            (b.end.saturating_sub(b.start))
                .cmp(&(a.end.saturating_sub(a.start)))
                .then_with(|| a.start.cmp(&b.start))
                .then_with(|| b.score.cmp(&a.score))
                .then_with(|| a.period.cmp(&b.period))
                .then_with(|| a.motif.cmp(&b.motif))
        });
        let mut consumed = vec![false; finished.len()];
        let mut a_ops_buf: Vec<u8> = Vec::new();
        let mut b_ops_buf: Vec<u8> = Vec::new();
        for outer_idx in 0..finished.len() {
            if consumed[outer_idx] {
                continue;
            }
            // Pick highest-scoring eligible contained hit before touching CIGAR/DP replay.
            let mut candidates: Vec<usize> = (0..finished.len())
                .filter(|&inner_idx| {
                    if inner_idx == outer_idx || consumed[inner_idx] {
                        return false;
                    }
                    let outer = &finished[outer_idx];
                    let inner = &finished[inner_idx];
                    if outer.start > inner.start
                        || inner.end > outer.end
                        || (outer.start == inner.start && outer.end == inner.end)
                    {
                        return false;
                    }
                    let has_flank = inner.start.saturating_sub(outer.start) >= inner.period
                        || outer.end.saturating_sub(inner.end) >= inner.period;
                    if !has_flank {
                        return false;
                    }
                    if !(inner.score > outer.score || inner.tail_score > outer.tail_score) {
                        return false;
                    }
                    let max_p = outer.period.max(inner.period);
                    let max_ed = (m_score * max_p) / mx_sum;
                    outer.period.abs_diff(inner.period) <= max_ed
                })
                .collect();
            if candidates.is_empty() {
                continue;
            }
            candidates.sort_by(|&ia, &ib| {
                let ha = &finished[ia];
                let hb = &finished[ib];
                hb.score
                    .cmp(&ha.score)
                    .then_with(|| hb.tail_score.cmp(&ha.tail_score))
                    .then_with(|| ha.start.cmp(&hb.start))
                    .then_with(|| ha.end.cmp(&hb.end))
            });

            for inner_idx in candidates {
                if consumed[inner_idx] {
                    continue;
                }
                let outer = &finished[outer_idx];
                let inner = &finished[inner_idx];
                if !is_same_strand_compatible_motif(
                    &outer.motif,
                    outer.period,
                    &inner.motif,
                    inner.period,
                    m_score,
                    mx_sum,
                ) {
                    continue;
                }
                let max_orig_score = outer.score.max(inner.score);
                let anchor_p = inner.period;
                let anchor_motif = inner.motif.clone();

                let patched_hit = if cfg.skip_cigar {
                    let outer_len = outer.end - outer.start + 1;
                    let left_len = inner.start - outer.start;
                    let right_len = outer.end - inner.end;
                    let left_marg = ((outer.score as i64) * (left_len as i64)) / (outer_len as i64);
                    let right_marg = ((outer.score as i64) * (right_len as i64)) / (outer_len as i64);
                    let final_score =
                        inner.score.saturating_add(left_marg.saturating_add(right_marg) as i32);
                    let total_len = outer_len as f64;
                    let cn = (((total_len / (anchor_p.max(1) as f64)) * 10.0).round()) / 10.0;
                    let pm = outer.percent_matches.max(inner.percent_matches);
                    let pi = inner.percent_indels;
                    if pm < 60
                        || cn < cfg.min_copy
                        || final_score < cfg.min_score
                        || final_score <= max_orig_score
                    {
                        None
                    } else {
                        Some(InternalHit {
                            contig_idx: outer.contig_idx,
                            start: outer.start,
                            end: outer.end,
                            period: anchor_p,
                            copy_number: cn,
                            consensus_size: anchor_p,
                            percent_matches: pm,
                            percent_indels: pi,
                            score: final_score,
                            tail_score: final_score,
                            nt_counts: outer.nt_counts,
                            entropy: outer.entropy,
                            has_higher_order_structure: outer.has_higher_order_structure
                                || inner.has_higher_order_structure,
                            motif: anchor_motif,
                            sequence: outer.sequence.clone(),
                            cigar: ".".to_string(),
                        })
                    }
                } else {
                    a_ops_buf.clear();
                    b_ops_buf.clear();
                    parse_cigar_ops_skip_prefix(&outer.cigar, 0, &mut a_ops_buf);
                    parse_cigar_ops_skip_prefix(&inner.cigar, 0, &mut b_ops_buf);
                    let lead_a = inner.start - outer.start;
                    let Some((_patched_sc, a_l, b_l, b_r, a_r)) = patch_contained_ops(
                        &encoded_contig[outer.start..=outer.end],
                        &a_ops_buf,
                        &encoded_contig[inner.start..=inner.end],
                        &b_ops_buf,
                        lead_a,
                        scoring,
                    ) else {
                        continue;
                    };
                    let mut ops = Vec::with_capacity(
                        a_l + b_r.saturating_sub(b_l) + a_ops_buf.len().saturating_sub(a_r),
                    );
                    ops.extend_from_slice(&a_ops_buf[..a_l]);
                    ops.extend_from_slice(&b_ops_buf[b_l..b_r]);
                    ops.extend_from_slice(&a_ops_buf[a_r..]);
                    let mut start = outer.start;
                    let mut end = outer.end;
                    let raw_seq = &encoded_contig[start..=end];
                    let (tl, tr) = trim_negative_flanks_from_ops(raw_seq, &ops, scoring);
                    if (tl > 0 || tr < raw_seq.len()) && tr > tl && (tr - tl) >= anchor_p {
                        ops = slice_ops_seq_range(&ops, tl, tr);
                        start += tl;
                        end = start + (tr - tl) - 1;
                    }
                    let final_seq = &encoded_contig[start..=end];
                    let (copy1, tail_score) =
                        split_copy1_and_tail_score(final_seq, &ops, anchor_p, scoring);
                    let final_score = copy1.saturating_add(tail_score);
                    let cn = compute_copy_number_from_ops(&ops, anchor_p);
                    let (pm, pi) = compute_alignment_metrics(&ops, final_seq.len());
                    if pm < 60
                        || cn < cfg.min_copy
                        || final_score < cfg.min_score
                        || final_score <= max_orig_score
                        || tail_score < 1
                    {
                        None
                    } else {
                        let cigar = ops_to_cigar(&ops, anchor_p);
                        let seq_str = decode_seq_bytes(final_seq);
                        let (nt_counts, entropy) = compute_nt_composition_and_entropy(final_seq);
                        Some(InternalHit {
                            contig_idx: outer.contig_idx,
                            start,
                            end,
                            period: anchor_p,
                            copy_number: cn,
                            consensus_size: anchor_p,
                            percent_matches: pm,
                            percent_indels: pi,
                            score: final_score,
                            tail_score: tail_score.max(1),
                            nt_counts,
                            entropy,
                            has_higher_order_structure: outer.has_higher_order_structure
                                || inner.has_higher_order_structure,
                            motif: anchor_motif,
                            sequence: seq_str,
                            cigar,
                        })
                    }
                };

                if let Some(patched) = patched_hit {
                    finished[outer_idx] = patched;
                    consumed[inner_idx] = true;
                    break;
                }
            }
        }
        if consumed.iter().any(|&c| c) {
            let mut keep_idx = 0usize;
            finished.retain(|_| {
                let k = !consumed[keep_idx];
                keep_idx += 1;
                k
            });
        }
    }

    finished.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then_with(|| a.end.cmp(&b.end))
            .then_with(|| b.score.cmp(&a.score))
            .then_with(|| a.period.cmp(&b.period))
    });
    finished
}

/// Execute the full VAMPIRE scan v2 pipeline in memory across a batch of `(chrom, seq)` records.
pub fn scan_sequences_rs(sequences: &[(String, String)], cfg: &ScanConfig) -> (Vec<ScanHit>, ScanStats) {
    scan_sequences_rs_checked(sequences, cfg).unwrap_or_else(|e| panic!("{e}"))
}

/// Checked entry point returning `Err` cleanly when `--gpu-strict` fails.
pub fn scan_sequences_rs_checked(
    sequences: &[(String, String)],
    cfg: &ScanConfig,
) -> Result<(Vec<ScanHit>, ScanStats), String> {
    let n_contigs = sequences.len();
    let mut stats = ScanStats {
        n_raw_trs: 0,
        n_polished_trs: 0,
        smoothness_histograms: if cfg.collect_stats {
            cfg.ksizes.iter().map(|&k| (k, vec![0u64; 101])).collect()
        } else {
            Vec::new()
        },
    };
    if n_contigs == 0 {
        return Ok((Vec::new(), stats));
    }

    let gpu_backend = if cfg.gpu {
        match crate::cuda::try_get_backend(cfg.gpu_strict) {
            Ok(b) => Some(b),
            Err(e) if cfg.gpu_strict => return Err(e),
            Err(e) => {
                eprintln!("[vampire-gpu] warning: CUDA unavailable ({e}), falling back to CPU");
                None
            }
        }
    } else {
        None
    };

    let pool = ThreadPoolBuilder::new()
        .num_threads(cfg.threads.max(1))
        .build()
        .expect("failed to build Rayon pool");

    let encoded_contigs: Vec<Vec<i8>> = pool.install(|| {
        sequences
            .par_iter()
            .map(|(_, s)| encode_seq_bytes(s.as_bytes()))
            .collect()
    });

    // Build window jobs across all contigs.
    let win_size = cfg.seq_win_size.max(64);
    let ovlp = cfg.seq_ovlp_size.min(win_size - 1);
    let step = (win_size - ovlp).max(1);
    let mut win_tasks: Vec<(usize, usize, usize)> = Vec::new(); // (contig_idx, ws, we)
    for (cidx, enc) in encoded_contigs.iter().enumerate() {
        let len = enc.len();
        if len == 0 {
            continue;
        }
        let mut ws = 0usize;
        while ws < len {
            let we = (ws + win_size).min(len);
            win_tasks.push((cidx, ws, we));
            if we == len {
                break;
            }
            ws += step;
        }
    }

    let prof_stages = std::env::var("VAMPIRE_CUDA_PROFILE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false);

    if prof_stages {
        reset_stage1_prof();
    }

    // Stage 1: Parallel candidate window seeding (with optional GPU harmonic offload & super-batching).
    let t_s1 = std::time::Instant::now();
    let gpu_ref = gpu_backend.as_deref();
    let win_outputs: Vec<(usize, Vec<RawRegion>, Vec<(usize, Vec<u64>)>)> =
        if gpu_ref.is_some() && win_tasks.len() > 32 {
            let mut win_batches: Vec<Vec<(usize, usize, usize)>> = Vec::new();
            let mut cur_batch: Vec<(usize, usize, usize)> = Vec::new();
            let mut cur_bp = 0usize;
            for &wt in &win_tasks {
                let wlen = wt.2 - wt.1;
                if wlen >= 1_000_000 {
                    if !cur_batch.is_empty() {
                        win_batches.push(std::mem::take(&mut cur_batch));
                        cur_bp = 0;
                    }
                    win_batches.push(vec![wt]);
                } else {
                    if !cur_batch.is_empty()
                        && (cur_bp + wlen > 3_000_000 || cur_batch.len() >= 64)
                    {
                        win_batches.push(std::mem::take(&mut cur_batch));
                        cur_bp = 0;
                    }
                    cur_batch.push(wt);
                    cur_bp += wlen;
                }
            }
            if !cur_batch.is_empty() {
                win_batches.push(cur_batch);
            }
            let batch_res: Vec<Vec<(usize, Vec<RawRegion>, Vec<(usize, Vec<u64>)>)>> = pool
                .install(|| {
                    win_batches
                        .par_iter()
                        .map(|batch| -> Result<_, String> {
                            let slices: Vec<&[i8]> = batch
                                .iter()
                                .map(|&(cidx, ws, we)| &encoded_contigs[cidx][ws..we])
                                .collect();
                            let outs = if prof_stages {
                                scan_window_batch_with_stats_profiled_gpu(
                                    &slices,
                                    &cfg.ksizes,
                                    cfg.max_period,
                                    cfg.min_smoothness,
                                    cfg.collect_stats,
                                    gpu_ref,
                                    cfg.gpu_strict,
                                )?
                            } else {
                                scan_window_batch_with_stats_gpu(
                                    &slices,
                                    &cfg.ksizes,
                                    cfg.max_period,
                                    cfg.min_smoothness,
                                    cfg.collect_stats,
                                    gpu_ref,
                                    cfg.gpu_strict,
                                )?
                            };
                            let mut mapped = Vec::with_capacity(batch.len());
                            for (&(cidx, ws, _), (mut rgns, hists)) in batch.iter().zip(outs) {
                                for r in &mut rgns {
                                    r.start += ws;
                                    r.end += ws;
                                }
                                mapped.push((cidx, rgns, hists));
                            }
                            Ok(mapped)
                        })
                        .collect::<Result<Vec<_>, String>>()
                })?;
            batch_res.into_iter().flatten().collect()
        } else {
            pool.install(|| {
                win_tasks
                    .par_iter()
                    .map(|&(cidx, ws, we)| -> Result<_, String> {
                        let slice = &encoded_contigs[cidx][ws..we];
                        let (mut rgns, hists) = if prof_stages {
                            scan_window_candidates_with_stats_profiled_gpu(
                                slice,
                                &cfg.ksizes,
                                cfg.max_period,
                                cfg.min_smoothness,
                                cfg.collect_stats,
                                gpu_ref,
                                cfg.gpu_strict,
                            )?
                        } else {
                            scan_window_candidates_with_stats_gpu(
                                slice,
                                &cfg.ksizes,
                                cfg.max_period,
                                cfg.min_smoothness,
                                cfg.collect_stats,
                                gpu_ref,
                                cfg.gpu_strict,
                            )?
                        };
                        for r in &mut rgns {
                            r.start += ws;
                            r.end += ws;
                        }
                        Ok((cidx, rgns, hists))
                    })
                    .collect::<Result<Vec<_>, String>>()
            })?
        };
    let stage1_ms = t_s1.elapsed().as_secs_f64() * 1000.0;

    let t_s23 = std::time::Instant::now();
    // Gather per-contig raw regions & stats.
    let mut raw_by_contig: Vec<Vec<RawRegion>> = vec![Vec::new(); n_contigs];
    let mut k_to_idx: HashMap<usize, usize> = HashMap::new();
    for (idx, &(k, _)) in stats.smoothness_histograms.iter().enumerate() {
        k_to_idx.insert(k, idx);
    }

    for (cidx, rgns, hists) in win_outputs {
        raw_by_contig[cidx].extend(rgns);
        if cfg.collect_stats {
            for (k, h) in hists {
                if let Some(&idx) = k_to_idx.get(&k) {
                    let target = &mut stats.smoothness_histograms[idx].1;
                    for (bin, &cnt) in h.iter().enumerate() {
                        target[bin] += cnt;
                    }
                }
            }
        }
    }

    // Stage 2 & 3: Parallel contig-global cross-window stitching + overlapping cluster grouping +
    // shard partitioning across contigs in deterministic order.
    let contig_stage23: Vec<(usize, usize, Vec<ClusterShard>)> = pool.install(|| {
        raw_by_contig
            .into_par_iter()
            .enumerate()
            .map(|(cidx, raw)| {
                let merged = merge_compatible_regions(raw);
                let n_raw = merged.len();
                let mut c_clusters = group_overlapping_clusters(cidx, merged);
                let n_pol = c_clusters.len();
                if c_clusters.is_empty() {
                    return (n_raw, n_pol, Vec::new());
                }
                c_clusters.sort_by_key(|c| (c.start, c.end));
                let mut local_shards: Vec<ClusterShard> = Vec::new();
                let mut cur_clusters: Vec<LocusCluster> = Vec::new();
                let mut shard_start = 0usize;
                let mut shard_max_end = 0usize;
                for c in c_clusters {
                    let gap_break = !cur_clusters.is_empty() && c.start > shard_max_end + 1000;
                    let span_break = !cur_clusters.is_empty()
                        && c.start > shard_max_end
                        && c.start.saturating_sub(shard_start) >= 500_000;
                    if gap_break || span_break {
                        local_shards.push(ClusterShard {
                            contig_idx: cidx,
                            clusters: std::mem::take(&mut cur_clusters),
                        });
                        shard_start = c.start;
                        shard_max_end = c.end;
                    } else {
                        if cur_clusters.is_empty() {
                            shard_start = c.start;
                        }
                        shard_max_end = shard_max_end.max(c.end);
                    }
                    cur_clusters.push(c);
                }
                if !cur_clusters.is_empty() {
                    local_shards.push(ClusterShard {
                        contig_idx: cidx,
                        clusters: cur_clusters,
                    });
                }
                (n_raw, n_pol, local_shards)
            })
            .collect()
    });
    let mut shards: Vec<ClusterShard> = Vec::new();
    for (n_raw, n_pol, local_shards) in contig_stage23 {
        stats.n_raw_trs += n_raw;
        stats.n_polished_trs += n_pol;
        shards.extend(local_shards);
    }
    let stage23_ms = t_s23.elapsed().as_secs_f64() * 1000.0;

    // Stage 4: Cross-shard heterogeneous GPU+CPU annotation (or CPU Rayon when GPU is off).
    let t_s4 = std::time::Instant::now();
    let raw_hits: Vec<InternalHit> = if let (Some(backend), false) = (gpu_backend.as_ref(), shards.is_empty()) {
        annotate_shards_gpu(&shards, &encoded_contigs, cfg, backend, &pool)?
    } else {
        pool.install(|| {
            shards
                .par_iter()
                .flat_map_iter(|shard| annotate_shard(shard, &encoded_contigs[shard.contig_idx], cfg))
                .collect()
        })
    };
    let stage4_ms = t_s4.elapsed().as_secs_f64() * 1000.0;

    // Stage 5: Contig-level NMS + secondary resolution.
    let t_s5 = std::time::Instant::now();
    let mut hits_by_contig: Vec<Vec<InternalHit>> = vec![Vec::new(); n_contigs];
    for h in raw_hits {
        hits_by_contig[h.contig_idx].push(h);
    }

    let boundary_ov_cap = compute_xdrop_params(1, &cfg.scoring).1.saturating_mul(2);
    let nms_by_contig: Vec<Vec<InternalHit>> = pool.install(|| {
        hits_by_contig
            .into_par_iter()
            .enumerate()
            .map(|(cidx, chits)| {
                let reunified =
                    reunify_overlapping_same_strand_hits(chits, &encoded_contigs[cidx], cfg);
                let kept =
                    nms_contig_hits(reunified, cfg.secondary, cfg.min_score, boundary_ov_cap);
                stitch_same_strand_hits(kept, &encoded_contigs[cidx], cfg)
            })
            .collect()
    });
    let stage5_ms = t_s5.elapsed().as_secs_f64() * 1000.0;
    if prof_stages {
        let s1_recur_ms =
            (S1_PROF_RECUR_NS.load(std::sync::atomic::Ordering::Relaxed) as f64) / 1_000_000.0;
        let s1_harm_ms =
            (S1_PROF_HARM_NS.load(std::sync::atomic::Ordering::Relaxed) as f64) / 1_000_000.0;
        let s1_gapped_ms =
            (S1_PROF_GAPPED_NS.load(std::sync::atomic::Ordering::Relaxed) as f64) / 1_000_000.0;
        eprintln!(
            "[vampire-scan-stages] stage1_seed={:.1}ms (core: s1_recur={:.1}ms s1_harm={:.1}ms s1_gapped={:.1}ms) stage23_stitch={:.1}ms stage4_anno={:.1}ms stage5_nms={:.1}ms shards={}",
            stage1_ms,
            s1_recur_ms,
            s1_harm_ms,
            s1_gapped_ms,
            stage23_ms,
            stage4_ms,
            stage5_ms,
            shards.len()
        );
    }

    let mut out_hits: Vec<ScanHit> = Vec::new();
    for chits in nms_by_contig {
        for h in chits {
            out_hits.push(ScanHit {
                chrom: sequences[h.contig_idx].0.clone(),
                start: h.start + 1,
                end: h.end + 1,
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
            });
        }
    }

    // Sort deterministically by contig order? Contigs are already iterated in order `0..n_contigs`,
    // and each contig's `nms_contig_hits` is sorted by `(start, end, -score, period)`.
    let _ = Ordering::Equal;
    Ok((out_hits, stats))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            // SplitMix64 step avoids sparse low-seed xorshift correlations.
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 32) as u32
        }
        fn f64(&mut self) -> f64 {
            (self.next_u32() as f64) / (u32::MAX as f64 + 1.0)
        }
    }

    fn random_dna_str(len: usize, seed: u64) -> String {
        let mut rng = Rng(seed);
        let bases = [b'A', b'C', b'G', b'T'];
        let mut s = Vec::with_capacity(len);
        for _ in 0..len {
            s.push(bases[(rng.next_u32() % 4) as usize] as char);
        }
        s.into_iter().collect()
    }

    fn mutate_str(seq: &str, mr: f64, seed: u64) -> String {
        let mut rng = Rng(seed);
        let bases = ['A', 'C', 'G', 'T'];
        let mut out = String::with_capacity(seq.len());
        for ch in seq.chars() {
            let r = rng.f64();
            if r < mr * 0.7 {
                let cur = bases.iter().position(|&b| b == ch).unwrap_or(0);
                out.push(bases[(cur + 1 + (rng.next_u32() % 3) as usize) % 4]);
            } else if r < mr * 0.85 {
                out.push(bases[(rng.next_u32() % 4) as usize]);
                out.push(ch);
            } else if r >= mr {
                out.push(ch);
            }
        }
        out
    }

    fn default_cfg() -> ScanConfig {
        ScanConfig {
            ksizes: vec![17, 13, 9, 5, 3],
            max_period: 1000,
            rolling_win_size: 5,
            min_smoothness: 60,
            seq_win_size: 5_000_000,
            seq_ovlp_size: 100_000,
            scoring: ScoringParams::scan_default(),
            min_score: 50,
            min_copy: 1.5,
            secondary: 1.0,
            skip_cigar: false,
            threads: 2,
            collect_stats: true,
            gpu: false,
            gpu_strict: false,
        }
    }

    fn cov(hits: &[ScanHit], s: usize, e: usize) -> f64 {
        let mut cov_bp = vec![false; e - s + 1];
        for h in hits {
            let os = h.start.max(s);
            let oe = h.end.min(e);
            if oe >= os {
                for p in os..=oe {
                    cov_bp[p - s] = true;
                }
            }
        }
        let n_cov = cov_bp.iter().filter(|&&b| b).count();
        (n_cov as f64) / ((e - s + 1) as f64)
    }

    #[test]
    fn test_scan_low_copy_p20_and_p60() {
        let unit20 = random_dna_str(20, 77);
        let array20 = format!("{}{}", unit20, &unit20[..10]);
        let seq20 = format!(
            "{}{}{}",
            random_dna_str(200, 1),
            array20,
            random_dna_str(200, 101)
        );
        let mut cfg = default_cfg();
        cfg.min_score = 20;
        cfg.min_copy = 1.0;
        let (hits20, _) = scan_sequences_rs(&[("c1".into(), seq20)], &cfg);
        assert!(cov(&hits20, 201, 230) >= 0.85, "hits20={:?}", hits20);

        let unit60 = random_dna_str(60, 88);
        let mut raw60 = String::new();
        raw60.push_str(&unit60);
        raw60.push_str(&unit60[..48]);
        let array60 = mutate_str(&raw60, 0.05, 51);
        let seq60 = format!(
            "{}{}{}",
            random_dna_str(200, 2),
            array60,
            random_dna_str(200, 102)
        );
        let (hits60, _) = scan_sequences_rs(&[("c2".into(), seq60)], &cfg);
        let end60 = 200 + array60.len();
        assert!(cov(&hits60, 201, end60) >= 0.75, "hits60={:?}", hits60);
    }

    #[test]
    fn test_scan_high_div_long_motifs_and_nested_te() {
        let mut cfg = default_cfg();
        cfg.min_score = 20;
        cfg.min_copy = 1.0;

        let u200 = random_dna_str(200, 25);
        let arr200 = mutate_str(&u200.repeat(20), 0.15, 27);
        let seq200 = format!("{}{}{}", random_dna_str(500, 26), arr200, random_dna_str(500, 28));
        let (hits200, _) = scan_sequences_rs(&[("p200".into(), seq200)], &cfg);
        assert!(
            cov(&hits200, 501, 500 + arr200.len()) >= 0.85,
            "cov200={}",
            cov(&hits200, 501, 500 + arr200.len())
        );

        let u600 = random_dna_str(600, 29);
        let arr600 = mutate_str(&u600.repeat(15), 0.15, 31);
        let seq600 = format!("{}{}{}", random_dna_str(500, 30), arr600, random_dna_str(500, 32));
        let (hits600, _) = scan_sequences_rs(&[("p600".into(), seq600)], &cfg);
        assert!(
            cov(&hits600, 501, 500 + arr600.len()) >= 0.85,
            "cov600={}",
            cov(&hits600, 501, 500 + arr600.len())
        );

        // Nested TE: 2 kb ATTGG + 400 bp random + 2 kb ATTGG
        let seq_te = format!(
            "{}{}{}",
            "ATTGG".repeat(400),
            random_dna_str(400, 33),
            "ATTGG".repeat(400)
        );
        let (hits_te, _) = scan_sequences_rs(&[("te".into(), seq_te)], &default_cfg());
        assert!(cov(&hits_te, 2001, 2400) < 0.2, "te swallowed: {:?}", hits_te);
        assert!(cov(&hits_te, 1, 2000) >= 0.95);
        assert!(cov(&hits_te, 2401, 4400) >= 0.95);
    }

    #[test]
    fn test_scan_secondary_n_zero_tr_and_cross_window() {
        // Secondary harmonic reporting on near-dimer (ATTGGATTGA) x 40
        let unit = "ATTGGATTGA";
        let seq_sec = format!(
            "{}{}{}",
            random_dna_str(100, 15),
            unit.repeat(40),
            random_dna_str(100, 16)
        );
        let mut cfg_sec = default_cfg();
        cfg_sec.secondary = 0.8;
        let (hits_sec, _) = scan_sequences_rs(&[("sec".into(), seq_sec)], &cfg_sec);
        let periods: Vec<usize> = hits_sec.iter().map(|h| h.period).collect();
        assert!(periods.len() >= 2, "expected secondary hits, got {:?}", periods);
        let max_s = hits_sec.iter().map(|h| h.score).max().unwrap_or(0);
        for h in &hits_sec {
            assert!((h.score as f64) >= 0.8 * (max_s as f64));
        }

        // 'N' preservation in genomic sequence AND consensus-N motif
        let arr = "ATTGG".repeat(40);
        let seq_n1 = format!(
            "{}{}N{}{}",
            random_dna_str(100, 7),
            &arr[..20],
            &arr[21..],
            random_dna_str(100, 8)
        );
        let (hits_n1, _) = scan_sequences_rs(&[("n1".into(), seq_n1)], &default_cfg());
        assert!(!hits_n1.is_empty());
        assert!(hits_n1.iter().any(|h| {
            let n_rel = 120usize.checked_sub(h.start - 1);
            h.sequence.contains('N')
                && n_rel
                    .and_then(|idx| h.sequence.as_bytes().get(idx))
                    .copied()
                    == Some(b'N')
                && "ATTGGATTGG".contains(&h.motif)
        }));

        let seq_n2 = format!(
            "{}{}{}",
            random_dna_str(100, 9),
            "ATTGGATTGGN".repeat(20),
            random_dna_str(100, 10)
        );
        let (hits_n2, _) = scan_sequences_rs(&[("n2".into(), seq_n2)], &default_cfg());
        assert!(!hits_n2.is_empty());
        assert!(
            hits_n2
                .iter()
                .any(|h| h.sequence.contains('N') && h.motif.len() == 5 && "ATTGGATTGG".contains(&h.motif)),
            "hits_n2={:?}",
            hits_n2
        );

        // 0-TR safety
        let (hits_rand, stats_rand) =
            scan_sequences_rs(&[("empty".into(), random_dna_str(1000, 2))], &default_cfg());
        assert!(hits_rand.is_empty(), "false hits: {:?}", hits_rand);
        assert_eq!(stats_rand.smoothness_histograms.len(), 5);

        // Cross-window stitching
        let seq_cw = format!(
            "{}{}{}",
            random_dna_str(300, 34),
            "ACGTT".repeat(900),
            random_dna_str(300, 35)
        );
        let mut cfg_cw = default_cfg();
        cfg_cw.seq_win_size = 2000;
        cfg_cw.seq_ovlp_size = 400;
        let (hits_cw, _) = scan_sequences_rs(&[("cw".into(), seq_cw)], &cfg_cw);
        assert_eq!(hits_cw.len(), 1, "expected 1 stitched hit, got {:?}", hits_cw);
        assert!(cov(&hits_cw, 301, 4800) >= 0.99);
        assert_eq!(hits_cw[0].period, 5);

        // Chained inversion blocks: fwd1 + rc_block + fwd2 with p=67 must recall all 3 blocks
        let unit67 = random_dna_str(67, 6);
        let block67 = unit67.repeat(5);
        let rc_unit67 = crate::seq::reverse_complement(&unit67);
        let seq_inv67 = format!(
            "{}{}{}{}{}",
            random_dna_str(50, 7),
            block67,
            rc_unit67.repeat(5),
            block67,
            random_dna_str(50, 8),
        );
        let (hits_inv, _) = scan_sequences_rs(&[("inv67".into(), seq_inv67.clone())], &default_cfg());
        assert!(cov(&hits_inv, 51, 385) >= 0.95, "fwd1 missed: {:?}", hits_inv);
        assert!(cov(&hits_inv, 386, 720) >= 0.95, "rc_block missed: {:?}", hits_inv);
        assert!(cov(&hits_inv, 721, 1055) >= 0.95, "fwd2 missed: {:?}", hits_inv);

        // Same inv67 array under mild mismatch=4 (anno auto-scan scoring): exact WIS must
        // keep all three p=67 blocks instead of letting a chimeric p=134 bridge win.
        let mut cfg_mm4 = default_cfg();
        cfg_mm4.scoring.mismatch_penalty = 4;
        cfg_mm4.scoring.gap_extend_penalty = 4;
        cfg_mm4.min_score = 10;
        let (hits_inv_mm4, _) = scan_sequences_rs(&[("inv67_mm4".into(), seq_inv67)], &cfg_mm4);
        assert!(cov(&hits_inv_mm4, 51, 385) >= 0.95, "mm4 fwd1 missed: {:?}", hits_inv_mm4);
        assert!(cov(&hits_inv_mm4, 386, 720) >= 0.95, "mm4 rc_block missed: {:?}", hits_inv_mm4);
        assert!(cov(&hits_inv_mm4, 721, 1055) >= 0.95, "mm4 fwd2 missed: {:?}", hits_inv_mm4);
        assert!(hits_inv_mm4.iter().all(|h| h.period == 67), "expected pure p=67, got {:?}", hits_inv_mm4);

        let mt_seq = "CAGAGCAGACAACTAAGTGCTATCAACTAGGCGAAAGCCGCCTGAGGTGCTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGCAGTATCATTGTGCTCATCGCGTAACCCAAGCTCAGCTTGAATGACAGACTCCGCAGAGAGCTGGAACAGTATCATTGTGCTCATCGCGTAACCCAAGCTCAGCTTGAATGACAGACTCCGCAGAGAGCTGGAACAGTATCATTGTGCTCATCGCGTAACCCAAGCTCAGCTTGAATGACAGACTCCGCAGAGAGCTGGAACAGTATCATTGTGCTCATCGCGTAACCCAAGCTCAGCTTGAATGACAGACTCCGCAGAGAGCTGGAACAGTATCATTGTGCTCATCGCGTAACCCAAGCTCAGCTTGAATGACAGACTCCGCAGAGAGCTGGAATTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGTTCCAGCTCTCTGCGGAGTCTGTCATTCAAGCTGAGCTTGGGTTACGCGATGAGCACAATGATACTGATAGAATAGCCCATAAACCTCACTAGCGCGCGTGAATCATGGTCCTATAG".to_string();
        let (hits_mt, _) = scan_sequences_rs(&[("mt".into(), mt_seq)], &cfg_mm4);
        assert!(cov(&hits_mt, 51, 385) >= 0.95, "mt fwd1 missed: {:?}", hits_mt);
        assert!(cov(&hits_mt, 386, 720) >= 0.95, "mt rc_block missed: {:?}", hits_mt);
        assert!(cov(&hits_mt, 721, 1055) >= 0.95, "mt fwd2 missed: {:?}", hits_mt);
        assert!(hits_mt.iter().all(|h| h.period == 67), "expected pure p=67 on mt, got {:?}", hits_mt);
    }

    #[test]
    fn test_lag_continuity_rejects_isolated_alu_box() {
        let box40 = random_dna_str(40, 201);
        let seq_str = format!(
            "{}{}{}{}{}",
            random_dna_str(400, 202),
            box40,
            random_dna_str(560, 203), // box2 starts at 400 + 600 = 1000 -> lag p = 600
            box40,
            random_dna_str(400, 204),
        );
        let encoded = encode_seq_bytes(seq_str.as_bytes());
        assert!(
            !has_tandem_lag_continuity(&encoded, 1000, 1040, 600, 300),
            "isolated 40 bp interspersed box separated by 560 bp spacer should be rejected"
        );
    }

    #[test]
    fn test_lag_continuity_accepts_mutated_p600_low_copy() {
        let unit = random_dna_str(600, 205);
        let arr = mutate_str(&format!("{}{}", unit, &unit[..300]), 0.18, 206);
        let seq_str = format!("{}{}{}", random_dna_str(200, 207), arr, random_dna_str(200, 208));
        let encoded = encode_seq_bytes(seq_str.as_bytes());
        // Simulate a small 35 bp initial seed span inside Copy 2 (start ~ 800..835).
        assert!(
            has_tandem_lag_continuity(&encoded, 800, 835, 600, 300),
            "genuine 18%-diverged p=600 cn=1.5 repeat should pass lag continuity"
        );
    }

    #[test]
    fn test_lag_continuity_accepts_indel_p200_low_copy() {
        let unit = random_dna_str(200, 209);
        let copy1: Vec<u8> = unit.bytes().collect();
        let copy2_raw: Vec<u8> = unit[..100].bytes().collect();
        // Inject 3 small indels (total net shift ~ +3 bp) and ~12% substitutions into Copy 2.
        let mut copy2_mut = Vec::with_capacity(110);
        let bases = [b'A', b'C', b'G', b'T'];
        let mut rng = 0x1234_5678_9abc_def0u64;
        for (idx, &b) in copy2_raw.iter().enumerate() {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            if idx == 20 || idx == 55 || idx == 80 {
                copy2_mut.push(bases[(rng as usize) % 4]);
                copy2_mut.push(bases[((rng >> 4) as usize) % 4]);
                copy2_mut.push(b);
                continue;
            }
            if idx == 40 {
                continue; // 1 bp deletion
            }
            if (rng % 100) < 12 {
                let mut nb = bases[((rng >> 8) as usize) % 4];
                if nb == b {
                    nb = bases[(((rng >> 8) as usize) + 1) % 4];
                }
                copy2_mut.push(nb);
            } else {
                copy2_mut.push(b);
            }
        }
        let mut full = Vec::new();
        full.extend_from_slice(random_dna_str(200, 210).as_bytes());
        full.extend_from_slice(&copy1);
        full.extend_from_slice(&copy2_mut);
        full.extend_from_slice(random_dna_str(200, 211).as_bytes());
        let encoded = encode_seq_bytes(&full);
        assert!(
            has_tandem_lag_continuity(&encoded, 405, 435, 200, 100),
            "indel-shifted p=200 cn=1.5 repeat should pass lag continuity"
        );
    }

    #[test]
    fn test_lag_continuity_handles_n_bases_safely() {
        let mut seq_str = "N".repeat(1200);
        seq_str.replace_range(900..930, &"ACGTTGCAACGTTGCAACGTTGCAACGTTG"[..30]);
        let encoded = encode_seq_bytes(seq_str.as_bytes());
        assert!(
            !has_tandem_lag_continuity(&encoded, 900, 930, 400, 200),
            "N-rich sequence should safely return false"
        );
    }

    #[test]
    fn test_scan_p164_low_copy_flank_invariant() {
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let bases = ['A', 'C', 'G', 'T'];
        let mut unit = String::with_capacity(164);
        for _ in 0..164 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            unit.push(bases[(rng as usize) % 4]);
        }
        // Embed an internal 15 bp homopolymer inside the motif (matches k7562 structure).
        unit.replace_range(85..100, &"A".repeat(15));
        let arr = format!("{}{}", unit, &unit[..121]); // 285 bp, cn ~ 1.74
        let right_flank = random_dna_str(300, 912);
        let full_left = random_dna_str(300, 911);

        let cfg = default_cfg();
        for fl in [50usize, 51, 100, 300] {
            let lfl = &full_left[300 - fl..];
            let seq = format!("{}{}{}", lfl, arr, right_flank);
            let (hits, _) = scan_sequences_rs(&[("p164".into(), seq)], &cfg);
            let lo = fl + 1;
            let hi = fl + arr.len();
            assert!(
                cov(&hits, lo, hi) >= 0.90
                    && hits.iter().any(|h| h.period == 164 && h.start <= lo + 5 && h.end >= hi - 5),
                "p=164 cn=1.74 failed at left flank len {}: hits={:?}",
                fl,
                hits
            );
        }
    }

    #[test]
    fn test_compute_xdrop_params_scale_invariant_and_bounded() {
        let base = ScoringParams::scan_default();
        let scaled2 = ScoringParams {
            match_score: base.match_score * 2,
            mismatch_penalty: base.mismatch_penalty * 2,
            gap_open_penalty: base.gap_open_penalty * 2,
            gap_extend_penalty: base.gap_extend_penalty * 2,
            ..base
        };
        let scaled3 = ScoringParams {
            match_score: base.match_score * 3,
            mismatch_penalty: base.mismatch_penalty * 3,
            gap_open_penalty: base.gap_open_penalty * 3,
            gap_extend_penalty: base.gap_extend_penalty * 3,
            ..base
        };
        for m in [5usize, 26, 171, 684, 1877] {
            let (xd1, stag1) = compute_xdrop_params(m, &base);
            let (xd2, stag2) = compute_xdrop_params(m, &scaled2);
            let (xd3, stag3) = compute_xdrop_params(m, &scaled3);
            assert!(
                (xd2 - 2 * xd1).abs() <= 1,
                "m={}: xd1={}, xd2={}",
                m,
                xd1,
                xd2
            );
            assert!(
                (xd3 - 3 * xd1).abs() <= 2,
                "m={}: xd1={}, xd3={}",
                m,
                xd1,
                xd3
            );
            assert!(
                stag1 == stag2 && stag1 == stag3,
                "m={}: stag1={}, stag2={}, stag3={}",
                m,
                stag1,
                stag2,
                stag3
            );
            assert!((400..=8_000).contains(&stag1));
        }
        let (_, stag_p5) = compute_xdrop_params(5, &base);
        assert!(stag_p5 >= 4_000, "expected m=5 T_diff >= 4000, got {stag_p5}");

        // Cheap gap_extend caps null drop rate rather than over-penalizing via 0.75*mm - 0.25*ms.
        let cheap_gap = ScoringParams {
            match_score: 2,
            mismatch_penalty: 10,
            gap_open_penalty: 2,
            gap_extend_penalty: 2,
            ..base
        };
        let (xd_cheap, _) = compute_xdrop_params(5, &cheap_gap);
        assert_eq!(xd_cheap, 100);
    }

    #[test]
    fn test_group_overlapping_clusters_dedup_and_ksize_rescue() {
        let mut rgns = Vec::new();
        // 6 composite/jitter periods crowding k=17/13/9
        for (idx, p) in [171usize, 172, 170, 342, 341, 513, 684, 855, 293, 479]
            .into_iter()
            .enumerate()
        {
            rgns.push(RawRegion {
                start: 1000,
                end: 10000,
                ksize: 13,
                smoothness: 85,
                period: p,
                support_len: 5000 - idx * 200,
            });
        }
        // True short fundamental period p=5 detected strongly at k=5, plus p=7 weaker at k=5
        rgns.push(RawRegion {
            start: 1000,
            end: 10000,
            ksize: 5,
            smoothness: 88,
            period: 5,
            support_len: 1200,
        });
        rgns.push(RawRegion {
            start: 1000,
            end: 10000,
            ksize: 5,
            smoothness: 75,
            period: 7,
            support_len: 900,
        });
        // Weak noise at k=3 (<5% of top bucket support) should NOT be rescued
        rgns.push(RawRegion {
            start: 1000,
            end: 10000,
            ksize: 3,
            smoothness: 70,
            period: 11,
            support_len: 300,
        });

        let clusters = group_overlapping_clusters(0, rgns);
        assert_eq!(clusters.len(), 1);
        let periods = &clusters[0].periods;
        // 170/171/172 collapsed into one bucket (171), 341/342 collapsed into one (342)
        assert!(periods.contains(&171), "periods={:?}", periods);
        assert!(!periods.contains(&170) && !periods.contains(&172), "periods={:?}", periods);
        assert!(periods.contains(&342) && !periods.contains(&341), "periods={:?}", periods);
        // k=5 top period p=5 rescued despite lower total support
        assert!(periods.contains(&5), "periods={:?}", periods);
        // Distinct short periods p=5 vs p=7 remain separate buckets
        assert!(!same_period_bucket(5, 7));
        // Weak <5% noise not rescued
        assert!(!periods.contains(&11), "periods={:?}", periods);
    }

    #[test]
    fn test_scan_multi_block_te_separated_array_tiles_beyond_six_hits() {
        let mut seq = random_dna_str(400, 501);
        let unit = "ATTCC";
        let mut blocks = Vec::new();
        for b in 0..10u64 {
            let block = mutate_str(&unit.repeat(240), 0.14, 700 + b);
            let s = seq.len() + 1;
            seq.push_str(&block);
            let e = seq.len();
            blocks.push((s, e));
            seq.push_str(&random_dna_str(400, 900 + b));
        }
        let cfg = default_cfg();
        let (hits, _) = scan_sequences_rs(&[("multi10".into(), seq)], &cfg);
        let mut covered_blocks = 0usize;
        for (i, &(bs, be)) in blocks.iter().enumerate() {
            let c = cov(&hits, bs, be);
            if c >= 0.85 {
                covered_blocks += 1;
            }
            if i < 9 {
                let te_s = be + 1;
                let te_e = bs + (be - bs + 1) + 400;
                assert!(
                    cov(&hits, te_s, te_e) < 0.20,
                    "TE spacer {} swallowed: hits={:?}",
                    i,
                    hits
                );
            }
        }
        assert!(
            covered_blocks >= 9,
            "expected >=9 of 10 TE-separated blocks covered (beyond old iters>=6 cap), got {} (hits={:?})",
            covered_blocks,
            hits.iter().map(|h| (h.start, h.end, h.period)).collect::<Vec<_>>()
        );
    }

    fn mk_dummy_hit(
        start: usize,
        end: usize,
        period: usize,
        score: i32,
        tail_score: i32,
        motif: &str,
        seq: &str,
        cigar: &str,
    ) -> InternalHit {
        let enc = encode_seq_bytes(seq.as_bytes());
        let (nt_counts, entropy) = compute_nt_composition_and_entropy(&enc);
        InternalHit {
            contig_idx: 0,
            start,
            end,
            period,
            copy_number: ((end - start + 1) as f64 / period.max(1) as f64 * 10.0).round() / 10.0,
            consensus_size: period,
            percent_matches: 95,
            percent_indels: 0,
            score,
            tail_score,
            nt_counts,
            entropy,
            has_higher_order_structure: true,
            motif: motif.to_string(),
            sequence: seq.to_string(),
            cigar: cigar.to_string(),
        }
    }

    #[test]
    fn test_nms_period_overlap_keeps_independent_and_drops_nested() {
        let ov_cap = compute_xdrop_params(1, &ScoringParams::scan_default()).1 * 2;
        // Two independent TRs overlapping by 28 bp (>20 bp old magic threshold, <= max(p1=30, p2=20)=30),
        // both with large non-overlapping margins (>= min_score=50): BOTH must survive at secondary=1.0.
        let h1 = mk_dummy_hit(0, 199, 30, 400, 340, &"A".repeat(30), &"A".repeat(200), "200=");
        let h2 = mk_dummy_hit(172, 371, 20, 400, 360, &"C".repeat(20), &"C".repeat(200), "200=");
        let kept_a = nms_contig_hits(vec![h1.clone(), h2.clone()], 1.0, 50, ov_cap);
        assert_eq!(
            kept_a.len(),
            2,
            "Case A ov=28<=max(30,20) should keep both primaries at secondary=1.0, got {:?}",
            kept_a.iter().map(|h| (h.start, h.end, h.period)).collect::<Vec<_>>()
        );

        // If h3 is short enough that its right margin is < min_score=50 (e.g., only 10 bp outside h1,
        // score=300 over 38bp -> marg = 300*10/38 = 78? Wait: 10 bp outside with score=100 over 38bp -> 26 < 50),
        // it must NOT be co-kept as an independent primary.
        let h3_weak_margin =
            mk_dummy_hit(172, 209, 20, 100, 80, &"C".repeat(20), &"C".repeat(38), "38=");
        let kept_weak = nms_contig_hits(vec![h1.clone(), h3_weak_margin], 1.0, 50, ov_cap);
        assert_eq!(kept_weak.len(), 1);

        // Case B: ov = 60 > max(30, 20) at secondary=1.0 -> drop weaker, keep 1 primary.
        let h4_large_ov =
            mk_dummy_hit(140, 339, 20, 350, 310, &"C".repeat(20), &"C".repeat(200), "200=");
        let kept_b1 = nms_contig_hits(vec![h1.clone(), h4_large_ov.clone()], 1.0, 50, ov_cap);
        assert_eq!(kept_b1.len(), 1);
        // At secondary=0.5, ov > max(30, 20) hands off cleanly to secondary emitter -> 2 hits.
        let kept_b2 = nms_contig_hits(vec![h1, h4_large_ov], 0.5, 50, ov_cap);
        assert_eq!(kept_b2.len(), 2);

        // Case C: two long adjacent arrays (len=5000, p=341 and p=340) with two-sided
        // boundary overshoot ov=541 (max_p < 541 <= 341+340, 541*4 <= 5000): BOTH must survive.
        let long1 = mk_dummy_hit(
            0,
            4999,
            341,
            8000,
            7400,
            &"A".repeat(341),
            &"A".repeat(5000),
            "5000=",
        );
        let long2 = mk_dummy_hit(
            4459,
            9458,
            340,
            7900,
            7300,
            &"C".repeat(340),
            &"C".repeat(5000),
            "5000=",
        );
        let kept_c = nms_contig_hits(vec![long1, long2], 1.0, 50, ov_cap);
        assert_eq!(
            kept_c.len(),
            2,
            "Case C two-sided boundary overshoot ov=541 on 5kb calls should keep both at secondary=1.0, got {:?}",
            kept_c.iter().map(|h| (h.start, h.end, h.period)).collect::<Vec<_>>()
        );

        // Case D: short competing arrays (len=1000, p=341 and p=340) with ov=541 (541*4 > 1000):
        // must keep only 1 hit at secondary=1.0.
        let short1 = mk_dummy_hit(
            0,
            999,
            341,
            1600,
            1000,
            &"A".repeat(341),
            &"A".repeat(1000),
            "1000=",
        );
        let short2 = mk_dummy_hit(
            459,
            1458,
            340,
            1500,
            900,
            &"C".repeat(340),
            &"C".repeat(1000),
            "1000=",
        );
        let kept_d = nms_contig_hits(vec![short1, short2], 1.0, 50, ov_cap);
        assert_eq!(
            kept_d.len(),
            1,
            "Case D competing 1kb calls with ov=541 (54.1%) must keep only 1 at secondary=1.0"
        );

        // Case E: two large adjacent arrays (len=100_000, p=341 and p=342) overlapping by
        // 5,200 bp (5.2% <= 10%, <= boundary_ov_cap) across a transition tail: BOTH must survive.
        let big1 = mk_dummy_hit(
            0,
            99_999,
            341,
            150_000,
            149_000,
            &"A".repeat(341),
            &"A".repeat(100_000),
            "100000=",
        );
        let big2 = mk_dummy_hit(
            94_800,
            194_799,
            342,
            148_000,
            147_000,
            &"C".repeat(342),
            &"C".repeat(100_000),
            "100000=",
        );
        let kept_e = nms_contig_hits(vec![big1, big2], 1.0, 50, ov_cap);
        assert_eq!(
            kept_e.len(),
            2,
            "Case E transition-tail overlap ov=5200 (5.2%<=10%, <=ov_cap) on 100kb calls should keep both at secondary=1.0"
        );
    }

    #[test]
    fn test_cyclic_edit_distance_within_matches_bruteforce() {
        fn brute_cyclic_ed(a: &[u8], b: &[u8]) -> usize {
            let mut best = usize::MAX;
            let mut bb = Vec::with_capacity(b.len() * 2);
            bb.extend_from_slice(b);
            bb.extend_from_slice(b);
            for r in 0..b.len() {
                let s = &bb[r..r + b.len()];
                let mut prev: Vec<usize> = (0..=s.len()).collect();
                let mut cur = vec![0usize; s.len() + 1];
                for i in 1..=a.len() {
                    cur[0] = i;
                    for j in 1..=s.len() {
                        let cost = usize::from(a[i - 1] != s[j - 1]);
                        cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
                    }
                    std::mem::swap(&mut prev, &mut cur);
                }
                best = best.min(prev[s.len()]);
            }
            best
        }

        for seed in 1u64..12 {
            let a = random_dna_str(28, seed * 31);
            let rot = ((seed as usize) * 7) % a.len();
            let b_same = format!("{}{}", &a[rot..], &a[..rot]);
            assert_eq!(cyclic_edit_distance_within(a.as_bytes(), b_same.as_bytes(), 0), Some(0));

            let mut b_mut = mutate_str(&b_same, 0.12, seed * 97);
            if seed % 2 == 0 {
                b_mut.push('A'); // test unequal lengths too
            }
            let exact = brute_cyclic_ed(a.as_bytes(), b_mut.as_bytes());
            assert_eq!(
                cyclic_edit_distance_within(a.as_bytes(), b_mut.as_bytes(), 8),
                if exact <= 8 { Some(exact) } else { None },
                "seed={} exact={}",
                seed,
                exact
            );
        }
    }

    #[test]
    fn test_stitch_same_strand_phase_jump_and_rejects_inversion_and_te() {
        let cfg = default_cfg();
        let unit = random_dna_str(60, 4242);
        let rc_unit = reverse_complement(&unit);

        // Build contig:
        // [0..300): 5 copies of `unit`
        // [300..312): 12bp phase-jumped piece of `unit` (starts at offset 30 -> benign positive gap score)
        // [312..612): 5 copies of `unit` (same strand!)
        // [612..632): 20bp spacer
        // [632..932): 5 copies of `rc_unit` (INVERSION -> MUST NOT STITCH)
        // [932..1052): 120bp random TE spacer (gap=120bp <= 2*60, negative gap score <= -x_drop -> MUST NOT STITCH)
        // [1052..1352): 5 copies of `unit` (separated by TE -> MUST NOT STITCH)
        let mut contig = String::new();
        contig.push_str(&unit.repeat(5));
        contig.push_str(&unit[30..42]);
        contig.push_str(&unit.repeat(5));
        contig.push_str(&random_dna_str(20, 777));
        contig.push_str(&rc_unit.repeat(5));
        contig.push_str(&random_dna_str(120, 888));
        contig.push_str(&unit.repeat(5));
        let enc = encode_seq_bytes(contig.as_bytes());

        let c5 = "60=/60=/60=/60=/60=";
        let h1 = mk_dummy_hit(0, 299, 60, 600, 480, &booth_canonicalize(&unit), &contig[0..300], c5);
        let h2 = mk_dummy_hit(312, 611, 60, 600, 480, &booth_canonicalize(&unit), &contig[312..612], c5);
        let h_rc = mk_dummy_hit(
            632,
            931,
            60,
            600,
            480,
            &booth_canonicalize(&rc_unit),
            &contig[632..932],
            c5,
        );
        let h_after_te = mk_dummy_hit(
            1052,
            1351,
            60,
            600,
            480,
            &booth_canonicalize(&unit),
            &contig[1052..1352],
            c5,
        );

        let out = stitch_same_strand_hits(vec![h1, h2, h_rc, h_after_te], &enc, &cfg);
        assert_eq!(
            out.len(),
            3,
            "expected [0..611] stitched, [632..931] RC separate, [1052..1351] after TE separate; got {:?}",
            out.iter().map(|h| (h.start, h.end, h.period)).collect::<Vec<_>>()
        );
        assert_eq!((out[0].start, out[0].end), (0, 611));
        assert_eq!((out[1].start, out[1].end), (632, 931));
        assert_eq!((out[2].start, out[2].end), (1052, 1351));
        // Verify stitched CIGAR sequence bases strictly match (end - start + 1) = 612
        let mut ops = Vec::new();
        parse_cigar_ops_skip_prefix(&out[0].cigar, 0, &mut ops);
        let seq_ops = ops
            .iter()
            .filter(|&&b| matches!(b, b'=' | b'X' | b'I'))
            .count();
        assert_eq!(seq_ops, out[0].end - out[0].start + 1);
        assert_eq!(trim_cigar_prefix_seq_bases("10=/5=2I3=", 12, 10), "3=2I3=");
    }

    #[test]
    fn test_pop_largest_span_prevents_lifo_starvation() {
        // Verify largest-span-first ordering with deterministic smallest-start tie-breaking.
        let mut q = vec![(500, 1500), (100, 1100), (2000, 5000), (6000, 6200)];
        assert_eq!(pop_largest_span(&mut q), Some((2000, 5000)));
        assert_eq!(pop_largest_span(&mut q), Some((100, 1100)));
        assert_eq!(pop_largest_span(&mut q), Some((500, 1500)));
        assert_eq!(pop_largest_span(&mut q), Some((6000, 6200)));
        assert_eq!(pop_largest_span(&mut q), None);

        // Synthetic cluster reproducing HSat3 LIFO starvation:
        // [0..15kb): AATGG array
        // [15kb..15.35kb): 350bp non-repetitive break (exceeds x_drop)
        // [15.35kb..45.35kb): 30kb AATGG array (central peak -> picked first)
        // [45.35kb..63.35kb): 18kb different-period AATGGAATGGAGTGGAGTGG tail (causes p=5 to bisect right side repeatedly)
        let mut seq = String::with_capacity(64_000);
        let left_block = mutate_str(&"AATGG".repeat(3000), 0.12, 111);
        let brk = random_dna_str(350, 222);
        let mid_block = mutate_str(&"AATGG".repeat(6000), 0.12, 333);
        let right_tail = mutate_str(&"AATGGAATGGAGTGGAGTGG".repeat(900), 0.12, 444);

        let left_s = 1;
        seq.push_str(&left_block);
        let left_e = seq.len();
        seq.push_str(&brk);
        let mid_s = seq.len() + 1;
        seq.push_str(&mid_block);
        let mid_e = seq.len();
        seq.push_str(&right_tail);

        let cfg = default_cfg();
        let (hits, _) = scan_sequences_rs(&[("hsat3_starve".into(), seq)], &cfg);
        let c_left = cov(&hits, left_s, left_e);
        let c_mid = cov(&hits, mid_s, mid_e);
        assert!(
            c_left >= 0.85 && c_mid >= 0.85,
            "expected both left (15kb) and mid (30kb) AATGG blocks covered >=0.85, got c_left={:.3}, c_mid={:.3}, hits={:?}",
            c_left,
            c_mid,
            hits.iter().map(|h| (h.start, h.end, h.period)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_uncovered_gaps_and_phase3_consistency_guard() {
        // 1. Scale-invariant gap extraction inside partially covered clusters.
        assert_eq!(
            uncovered_gaps_in_span(0, 30_000, vec![(0, 23_999)], 2_000),
            vec![(24_000, 30_000)]
        );
        assert!(uncovered_gaps_in_span(0, 30_000, vec![(0, 29_500)], 2_000).is_empty());
        assert_eq!(
            uncovered_gaps_in_span(1_000, 20_000, vec![(5_000, 14_999)], 2_000),
            vec![(1_000, 5_000), (15_000, 20_000)]
        );

        // 2. General Phase 2 -> Phase 3 band-approximation consistency guard:
        // Build a synthetic 340bp dimer (M1 + M2, ~30% diverged monomers) preceded by
        // a 120bp out-of-phase M2 prefix so left-to-right banded Phase 3 initially
        // mis-locks onto M2 before encountering the +170bp phase shift into the 20kb array.
        let m1 = random_dna_str(170, 9901);
        let m2 = mutate_str(&m1, 0.30, 9902);
        let dimer = format!("{m1}{m2}");
        let mut seq = String::with_capacity(20_600);
        seq.push_str(&m2[..120]);
        let arr_start = seq.len() + 1;
        for _ in 0..60 {
            seq.push_str(&dimer);
        }
        let arr_end = seq.len();

        let cfg = default_cfg();
        let (hits, _) = scan_sequences_rs(&[("phase3_guard".into(), seq)], &cfg);
        let c340 = hits
            .iter()
            .filter(|h| h.period.abs_diff(340) <= 5)
            .map(|h| {
                let s = h.start.max(arr_start);
                let e = h.end.min(arr_end);
                if e >= s { e - s + 1 } else { 0 }
            })
            .sum::<usize>() as f64
            / ((arr_end - arr_start + 1) as f64);
        assert!(
            c340 >= 0.90,
            "expected p=340 coverage >= 0.90 despite out-of-phase prefix, got {:.3}, hits={:?}",
            c340,
            hits.iter().map(|h| (h.start, h.end, h.period, h.percent_matches, h.score)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_near_breakeven_divergent_short_tr_not_fragmented() {
        // 12 kb synthetic AATGG array alternating 1 kb segments at ~16% mutation (net +drift)
        // and ~23% mutation (slightly below break-even q* = 77.78%, stagnant run ~1 kb,
        // drawdown << x_drop = 238), flanked by 1 kb random DNA on both sides.
        let left_flank = random_dna_str(1_000, 8101);
        let right_flank = random_dna_str(1_000, 8102);
        let unit_1kb = "AATGG".repeat(200);
        let mut arr = String::with_capacity(12_000);
        for blk in 0..12u64 {
            let mut_rate = if blk % 2 == 0 { 0.16 } else { 0.23 };
            arr.push_str(&mutate_str(&unit_1kb, mut_rate, 8200 + blk));
        }
        let arr_start = left_flank.len() + 1;
        let arr_end = left_flank.len() + arr.len();
        let seq = format!("{left_flank}{arr}{right_flank}");

        let cfg = default_cfg();
        let (hits, _) = scan_sequences_rs(&[("near_breakeven_aatgg".into(), seq)], &cfg);
        let p5_hits: Vec<&ScanHit> = hits.iter().filter(|h| h.period == 5).collect();
        let p5_cov: usize = p5_hits
            .iter()
            .map(|h| {
                let s = h.start.max(arr_start);
                let e = h.end.min(arr_end);
                if e >= s { e - s + 1 } else { 0 }
            })
            .sum();
        let max_p5_span = p5_hits
            .iter()
            .map(|h| {
                let s = h.start.max(arr_start);
                let e = h.end.min(arr_end);
                if e >= s { e - s + 1 } else { 0 }
            })
            .max()
            .unwrap_or(0);
        let arr_len = arr_end - arr_start + 1;
        assert!(
            (p5_cov as f64) >= 0.95 * (arr_len as f64),
            "expected p=5 coverage >= 0.95, got {:.3}, hits={:?}",
            (p5_cov as f64) / (arr_len as f64),
            hits.iter().map(|h| (h.start, h.end, h.period, h.percent_matches)).collect::<Vec<_>>()
        );
        assert!(
            (max_p5_span as f64) >= 0.90 * (arr_len as f64),
            "expected p=5 array not fragmented (longest call >= 0.90), got {:.3}, p5_hits={:?}",
            (max_p5_span as f64) / (arr_len as f64),
            p5_hits.iter().map(|h| (h.start, h.end, h.score)).collect::<Vec<_>>()
        );
        assert!(
            cov(&hits, 1, 800) < 0.05 && cov(&hits, arr_end + 200, arr_end + 1000) < 0.05,
            "random flanks should remain unannotated"
        );
    }

    #[test]
    fn test_reunify_overlapping_same_strand_hits_optimal_splice_and_strand_safety() {
        let cfg = default_cfg();
        let unit100 = random_dna_str(100, 5150);
        let rc_unit100 = reverse_complement(&unit100);
        let contig = unit100.repeat(25);
        let enc = encode_seq_bytes(contig.as_bytes());

        // Case 1: Same-strand hits with 33.3% overlap (exceeding WIS 10% cap).
        // Hit A [0..=1499] has 1200= + 200X + 100= (score 1200);
        // Hit B [1000..=2499] has 100X + 1400= (score 2100).
        // Naive splice at A.end (k=500) scores 3200; optimal splice cuts inside [1100..=1200],
        // scoring 5000 > max(1200, 2100) and recovering the full [0..=2499] array.
        let m100 = booth_canonicalize(&unit100);
        let h_a = mk_dummy_hit(
            0,
            1499,
            100,
            1200,
            1000,
            &m100,
            &contig[0..1500],
            "1200=200X100=",
        );
        let h_b = mk_dummy_hit(
            1000,
            2499,
            100,
            2100,
            1900,
            &m100,
            &contig[1000..2500],
            "100X1400=",
        );
        let r1 = reunify_overlapping_same_strand_hits(vec![h_a.clone(), h_b], &enc, &cfg);
        assert_eq!(
            r1.len(),
            1,
            "Case 1 should reunify overlapping same-strand hits into 1, got {:?}",
            r1.iter().map(|h| (h.start, h.end, h.score)).collect::<Vec<_>>()
        );
        assert_eq!((r1[0].start, r1[0].end, r1[0].score), (0, 2499, 5000));
        assert_eq!(r1[0].sequence.len(), 2500);

        // Case 2: Overlapping opposite-strand hits (RC motifs) must NOT reunify.
        let m_rc = booth_canonicalize(&rc_unit100);
        let h_rc = mk_dummy_hit(
            1000,
            2499,
            100,
            2100,
            1900,
            &m_rc,
            &contig[1000..2500],
            "1500=",
        );
        let r2 = reunify_overlapping_same_strand_hits(vec![h_a, h_rc], &enc, &cfg);
        assert_eq!(
            r2.len(),
            2,
            "Case 2 opposite-strand overlapping hits must remain separate"
        );

        // Case 3: Overlapping monomer pair (340/343) and dimer pair (684/680) across the same
        // region must reunify within each harmonic chain without cross-merging (2 chains out).
        let base170 = random_dna_str(170, 6262);
        let m340_s = format!("{}{}", base170, mutate_str(&base170, 0.04, 6263));
        let m343_s = format!("{}{}", m340_s, "ATG");
        let m684_s = format!("{}{}{}", m340_s, mutate_str(&m340_s, 0.03, 6264), "CCAA");
        let m680_s = m684_s[..680].to_string();
        let d1 = mk_dummy_hit(
            0,
            1499,
            340,
            2500,
            1820,
            &booth_canonicalize(&m340_s),
            &contig[0..1500],
            "1500=",
        );
        let d2 = mk_dummy_hit(
            1000,
            2499,
            343,
            2400,
            1714,
            &booth_canonicalize(&m343_s),
            &contig[1000..2500],
            "1500=",
        );
        let dim1 = mk_dummy_hit(
            0,
            1499,
            684,
            2450,
            1082,
            &booth_canonicalize(&m684_s),
            &contig[0..1500],
            "1500=",
        );
        let dim2 = mk_dummy_hit(
            1000,
            2499,
            680,
            2350,
            990,
            &booth_canonicalize(&m680_s),
            &contig[1000..2500],
            "1500=",
        );
        let mut r3 = reunify_overlapping_same_strand_hits(vec![d1, d2, dim1, dim2], &enc, &cfg);
        r3.sort_by_key(|h| h.period);
        assert_eq!(
            r3.len(),
            2,
            "Case 3 should form 1 monomer chain (p~340) + 1 dimer chain (p~684), got {:?}",
            r3.iter().map(|h| (h.start, h.end, h.period, h.score)).collect::<Vec<_>>()
        );
        assert_eq!((r3[0].start, r3[0].end, r3[0].period), (0, 2499, 340));
        assert_eq!((r3[1].start, r3[1].end, r3[1].period), (0, 2499, 684));

        // Case 4: Noisy overhang whose optimal splice cannot exceed max(A.score, B.score)
        // must NOT merge.
        let clean_a = mk_dummy_hit(0, 1499, 100, 3000, 2800, &m100, &contig[0..1500], "1500=");
        let noisy_b = mk_dummy_hit(
            1000,
            1699,
            100,
            500,
            300,
            &m100,
            &contig[1000..1700],
            "500=100X100=",
        );
        let r4 = reunify_overlapping_same_strand_hits(vec![clean_a, noisy_b], &enc, &cfg);
        assert_eq!(
            r4.len(),
            2,
            "Case 4 noisy overhang without net splice score gain must not merge"
        );
    }

    #[test]
    fn test_reunify_contained_patch_and_harmonic_upper_bound_pruning() {
        let cfg = default_cfg();
        let unit100 = random_dna_str(100, 7171);
        let rc_unit100 = reverse_complement(&unit100);
        let contig = unit100.repeat(25);
        let enc = encode_seq_bytes(contig.as_bytes());
        let m100 = booth_canonicalize(&unit100);
        let m_rc = booth_canonicalize(&rc_unit100);

        // 1. Contained higher-scoring same-strand patch (chr20 W/K pattern):
        // Outer W [0..=2499] has degraded internal segment [100..=399] (300X, total score 2300)
        // plus positive right flank [1500..=2499]. Inner K [100..=1499] has 1400= (score 2800 > 2300).
        // Optimal patch replaces only the degraded segment, keeping both flanks -> score 5000.
        let mut outer = mk_dummy_hit(
            0,
            2499,
            100,
            2300,
            2100,
            &m100,
            &contig[0..2500],
            "100=300X2100=",
        );
        outer.percent_matches = 88;
        let mut inner = mk_dummy_hit(100, 1499, 100, 2800, 2600, &m100, &contig[100..1500], "1400=");
        inner.percent_matches = 100;
        let r_patch = reunify_overlapping_same_strand_hits(vec![outer.clone(), inner.clone()], &enc, &cfg);
        assert_eq!(
            r_patch.len(),
            1,
            "contained higher-scoring same-strand hit should patch outer into 1 hit, got {:?}",
            r_patch.iter().map(|h| (h.start, h.end, h.score)).collect::<Vec<_>>()
        );
        assert_eq!((r_patch[0].start, r_patch[0].end, r_patch[0].score), (0, 2499, 5000));

        // 2. Contained opposite-strand hit must NOT be patched into outer.
        let inner_rc = mk_dummy_hit(100, 1499, 100, 2800, 2600, &m_rc, &contig[100..1500], "1400=");
        let r_rc = reunify_overlapping_same_strand_hits(vec![outer, inner_rc], &enc, &cfg);
        assert_eq!(r_rc.len(), 2, "opposite-strand contained hit must remain separate");

        // 3. Outer flanks consisting purely of negative-scoring noise must be trimmed back off;
        // once trimmed to inner's exact bounds with no net gain, unimproved merge is rejected.
        let noisy_outer = mk_dummy_hit(
            0,
            1799,
            100,
            1500,
            1300,
            &m100,
            &contig[0..1800],
            "50X50=1300=100=150X150=",
        );
        let r_trim = reunify_overlapping_same_strand_hits(vec![noisy_outer, inner], &enc, &cfg);
        assert!(
            r_trim.iter().all(|h| h.end <= 1499 || h.score < 2800),
            "negative right flank [1500..=1799] must never survive into a winning merged hit: {:?}",
            r_trim.iter().map(|h| (h.start, h.end, h.score)).collect::<Vec<_>>()
        );

        // 4. Admissible super-harmonic upper bound + paired McNemar higher-order structure test.
        let mut h_pure = mk_dummy_hit(0, 199, 10, 400, 380, &"A".repeat(10), &"A".repeat(200), "200=");
        h_pure.percent_matches = 100;
        assert!(
            is_super_harmonic_dominated(20, &h_pure, 2),
            "pure 10bp array (L=200, tail=380): upper bound for p=20 is 2*(200-20)=360 <= 380 -> prune"
        );

        let mut h_chr18_mono = mk_dummy_hit(
            0,
            49_999,
            171,
            34_000,
            33_000,
            &"A".repeat(171),
            &"A".repeat(50_000),
            "50000=",
        );
        h_chr18_mono.percent_matches = 86;
        assert!(
            !is_super_harmonic_dominated(676, &h_chr18_mono, 2),
            "diverged 171bp monomer (L=50k, tail=33k): upper bound for p=676 is 98,648 > 33,000 -> do NOT prune HOR"
        );
        assert!(is_folded_period_already_covered(
            684,
            171,
            0,
            50_000,
            &[h_chr18_mono.clone()],
            &[],
            1.0,
        ));
        assert!(!is_folded_period_already_covered(
            676,
            676,
            0,
            50_000,
            &[h_chr18_mono],
            &[],
            1.0,
        ));

        // 4a. Uniformly mutated 150 bp monomer array (L = 30 kb, ~8% uniform SNPs):
        // no higher-order periodicity -> `detect_higher_order_structure` == false, so 2x is pruned O(1).
        let mono150 = random_dna_str(150, 9001);
        let mut arr_uni = String::with_capacity(30_000);
        let mut x: u64 = 0x9e37_79b9_7f4a_7c15;
        let bases = [b'A', b'C', b'G', b'T'];
        for i in 0..30_000usize {
            let b = mono150.as_bytes()[i % 150];
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            if x % 100 < 8 {
                let mut nb = bases[(x as usize) % 4];
                if nb == b {
                    nb = bases[((x as usize) + 1) % 4];
                }
                arr_uni.push(nb as char);
            } else {
                arr_uni.push(b as char);
            }
        }
        let enc_uni = encode_seq_bytes(arr_uni.as_bytes());
        let ops_uni = vec![b'='; 30_000];
        let has_hor_uni = detect_higher_order_structure(&enc_uni, &ops_uni, 150);
        assert!(
            !has_hor_uni,
            "uniformly mutated monomer array must report has_higher_order_structure = false"
        );
        let mut h_uni = mk_dummy_hit(0, 29_999, 150, 48_000, 47_700, &mono150, &arr_uni, "30000=");
        h_uni.has_higher_order_structure = has_hor_uni;
        assert!(
            is_super_harmonic_dominated(300, &h_uni, 2),
            "uniform array without HOR must O(1)-prune p=300 before Phase 0"
        );

        let mutate = |src: &str, seed_init: u64, pct: u64| -> String {
            let mut s: u64 = seed_init;
            src.bytes()
                .map(|b| {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    if s % 100 < pct {
                        let mut nb = bases[(s as usize) % 4];
                        if nb == b {
                            nb = bases[((s as usize) + 1) % 4];
                        }
                        nb as char
                    } else {
                        b as char
                    }
                })
                .collect()
        };

        // 4b. 4-monomer diverged HOR (680 bp = A+B+C+D with ~15% inter-monomer divergence + 2% noise, L = 30 kb):
        // aligned at monomer m=170 -> `detect_higher_order_structure` == true, so HOR p=680 is NOT pruned.
        let mono_a = random_dna_str(170, 4242);
        let hor_unit = format!(
            "{}{}{}{}",
            mono_a,
            mutate(&mono_a, 11111, 15),
            mutate(&mono_a, 22222, 15),
            mutate(&mono_a, 33333, 15),
        );
        let arr_hor = hor_unit.repeat(45)[..30_000].to_string();
        let arr_hor_noisy = mutate(&arr_hor, 55555, 2);
        let enc_hor = encode_seq_bytes(arr_hor_noisy.as_bytes());
        let ops_hor = vec![b'='; 30_000];
        let has_hor_4mer = detect_higher_order_structure(&enc_hor, &ops_hor, 170);
        assert!(
            has_hor_4mer,
            "4-monomer diverged HOR aligned at m=170 must report has_higher_order_structure = true"
        );
        let mut h_hor_mono = mk_dummy_hit(0, 29_999, 170, 35_000, 34_660, &mono_a, &arr_hor_noisy, "30000=");
        h_hor_mono.has_higher_order_structure = has_hor_4mer;
        assert!(
            !is_super_harmonic_dominated(680, &h_hor_mono, 2),
            "true 4-monomer diverged HOR MUST NOT be pruned before Phase 0"
        );

        // 4c. 8-monomer HOR aligned at dimer m=340 (chr18 pattern: lag 4 repeats while lag 1..3 diverge).
        let base_dimer = random_dna_str(340, 8181);
        let hor8 = format!(
            "{}{}{}{}",
            base_dimer,
            mutate(&base_dimer, 1001, 12),
            mutate(&base_dimer, 2002, 12),
            mutate(&base_dimer, 3003, 12),
        );
        let arr_hor8 = mutate(&hor8.repeat(25)[..30_600], 4004, 2);
        let enc_hor8 = encode_seq_bytes(arr_hor8.as_bytes());
        let ops_hor8 = vec![b'='; 30_600];
        assert!(
            detect_higher_order_structure(&enc_hor8, &ops_hor8, 340),
            "8-monomer HOR aligned at dimer m=340 must detect lag-4 higher-order periodicity"
        );

        // 4d. Non-stationary array: first 80% uniform 150 bp monomer, last 20% localized 2-mer HOR -> rescued by per-block test.
        let nonstat_a = random_dna_str(150, 7777);
        let nonstat_b = mutate(&nonstat_a, 8888, 18);
        let tail_hor2 = format!("{}{}", nonstat_a, nonstat_b);
        let mut nonstat_seq = mutate(&nonstat_a.repeat(160), 1212, 8); // 24,000 bp uniform
        nonstat_seq.push_str(&mutate(&tail_hor2.repeat(20), 3434, 2)); // +6,000 bp localized 2-mer HOR
        let enc_nonstat = encode_seq_bytes(nonstat_seq.as_bytes());
        let ops_nonstat = vec![b'='; nonstat_seq.len()];
        assert!(
            detect_higher_order_structure(&enc_nonstat, &ops_nonstat, 150),
            "localized 2-mer HOR in final 20% must be rescued by per-block McNemar z > 4.0"
        );
    }
}
