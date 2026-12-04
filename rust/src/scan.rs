//! VAMPIRE v2 complete in-memory parallel genome scan pipeline.
//! Zero intermediate TSVs: Rayon window seeding -> contig stitching ->
//! two-phase consensus-first refinement -> X-drop border extension ->
//! linear-space checkpointed alignment -> contig NMS & secondary reporting.

use std::cmp::{Ordering, Reverse};
use std::collections::HashMap;

use rayon::ThreadPoolBuilder;
use rayon::prelude::*;

use crate::dp::{
    ScoringParams, adaptive_band_width, compute_nt_composition_and_entropy,
    cyclic_dp_align_checkpointed_banded, cyclic_dp_forward_2row, extend_border_xdrop,
    extend_border_xdrop_rev, refine_motif_cyclic_opts, slice_alignment_ops,
    split_copy1_and_tail_score, trim_negative_flanks_from_ops,
};
use crate::seed::{
    RawRegion, merge_compatible_regions, scan_window_candidates_with_stats,
};
use crate::seq::{booth_canonicalize, decode_seq_bytes, encode_seq_bytes, is_periodic_seq};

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
    motif: String,
    sequence: String,
    cigar: String,
}

/// Group overlapping merged regions that cover roughly the same locus (`>= 50%` of both spans,
/// or compatible periods) without letting a long macro-span bridge multiple short arrays into
/// one fused cluster.
fn group_overlapping_clusters(contig_idx: usize, mut rgns: Vec<RawRegion>) -> Vec<LocusCluster> {
    if rgns.is_empty() {
        return Vec::new();
    }
    rgns.sort_by_key(|r| (r.start, r.end));

    // Preserve up to 6 top periods per cluster ordered by (support_len, smoothness).
    struct Accum {
        start: usize,
        end: usize,
        items: Vec<(usize, usize, i32)>, // (period, support_len, smoothness)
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
                g.items.push((r.period, r.support_len, r.smoothness));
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
                items: vec![(r.period, r.support_len, r.smoothness)],
                unique_periods: vec![r.period],
            });
            active.push(idx);
        }
    }

    groups
        .into_iter()
        .map(|g| {
            // Sum support across all k-mer scales per exact integer period so multi-scale
            // agreement outweighs a single noisy k-size and never discards exact p vs p±2.
            let mut per_period: HashMap<usize, (usize, i32)> = HashMap::new();
            for (p, sup, sm) in g.items {
                if p == 0 {
                    continue;
                }
                let entry = per_period.entry(p).or_insert((0, 0));
                entry.0 += sup;
                entry.1 = entry.1.max(sm);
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
            let periods: Vec<usize> = ranked.into_iter().take(6).map(|(p, _, _)| p).collect();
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

/// Key uniquely identifying a cached forward-2row seed score:
/// `(contig_idx, abs_loc_start, abs_loc_end, abs_cand_start, period_p, is_relaxed)`.
type SeedDpCache = HashMap<(usize, usize, usize, usize, usize, bool), i32>;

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
    seed_cache: Option<&SeedDpCache>,
) -> Option<InternalHit> {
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

    let relaxed = ScoringParams::relaxed_refine();
    let fold = (cfg.secondary >= 1.0) && allow_fold;
    let min_tail_score = (cfg.min_score / 4).max(1).min(12);

    // Bounded core slice for fast seed scoring & consensus refinement.
    let (core_start, core_end, seed_offsets, n_seeds) =
        compute_seed_core_and_offsets(span_start, span_end_excl, p)?;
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
            let abs_loc_s = core_start + loc_s;
            let abs_loc_e = core_start + loc_e;
            let abs_cand = core_start + off;
            let strict_raw = seed_cache
                .and_then(|c| c.get(&(contig_idx, abs_loc_s, abs_loc_e, abs_cand, p, false)).copied())
                .unwrap_or_else(|| {
                    cyclic_dp_forward_2row(loc_slice, cand, &cfg.scoring, seed_bw).score
                });
            let ss = (strict_raw - self_strict_bonus) as f64 / (tail_len as f64);
            let rs = if ss < lazy_strict_thresh {
                let relax_raw = seed_cache
                    .and_then(|c| {
                        c.get(&(contig_idx, abs_loc_s, abs_loc_e, abs_cand, p, true))
                            .copied()
                    })
                    .unwrap_or_else(|| {
                        cyclic_dp_forward_2row(loc_slice, cand, &relaxed, seed_bw).score
                    });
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
        return None;
    }

    // Phase 1: refine consensus locally around `best_off` (up to ~5*p) so a chained
    // cluster containing adjacent/inverted blocks cannot contaminate the local consensus.
    let seed_pos = core_start + best_off;
    let local_start = seed_pos.saturating_sub(2 * p).max(pad_start);
    let local_end = (seed_pos + 3 * p).min(pad_end);
    let local_slice = if local_end > local_start && local_end - local_start >= p {
        &encoded[local_start..local_end]
    } else {
        core_slice
    };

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
            return None;
        }
        chosen_motif
    };

    let m = final_motif.len();
    if m == 0 || m > cfg.max_period {
        return None;
    }

    let band_w = adaptive_band_width(m);
    let x_drop = ((m as i32) * cfg.scoring.mismatch_penalty.max(2) / 6).clamp(100, 500);
    let max_stagnant = m.clamp(80, 600);

    // Phase 2a: Forward (rightward) X-drop extension anchored right at the winning seed locus.
    let r_anchor_start = (core_start + best_off).min(span_end_excl.saturating_sub(1));
    let r_slice = &encoded[r_anchor_start..n_contig];
    let r_anchor_end = (2 * m)
        .min(span_end_excl - r_anchor_start)
        .min(120)
        .clamp(1, r_slice.len());

    let fwd_ext = extend_border_xdrop(
        r_slice,
        &final_motif,
        r_anchor_end,
        &cfg.scoring,
        x_drop,
        max_stagnant,
        band_w,
    );
    let mut ext_end = (r_anchor_start + fwd_ext.extend_len).min(n_contig);
    if ext_end <= r_anchor_start {
        return None;
    }

    // Phase 2b: Backward (leftward) zero-allocation X-drop extension.
    let rev_motif: Vec<i8> = final_motif.iter().copied().rev().collect();
    let l_anchor_len = (2 * m)
        .min(ext_end.saturating_sub(r_anchor_start))
        .min(120)
        .clamp(1, ext_end);
    let l_anchor_end_pos = (r_anchor_start + l_anchor_len).min(ext_end);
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
    let mut ext_start = l_anchor_end_pos.saturating_sub(bwd_ext.extend_len);

    if ext_start >= ext_end || ext_end - ext_start < m {
        return None;
    }
    let ext_len = ext_end - ext_start;
    let min_ext_len = ((cfg.min_copy * 0.85) * (m as f64)).floor() as usize;
    if ext_len < min_ext_len.max(m) {
        return None;
    }
    if cfg.secondary >= 1.0 {
        let upper_bound_score = fwd_ext.peak_score.saturating_add(bwd_ext.peak_score);
        let dominated_before_p3 = known_hits.iter().any(|h| {
            h.start <= ext_start.saturating_add(20)
                && h.end.saturating_add(20) >= ext_end.saturating_sub(1)
                && h.tail_score > upper_bound_score
        });
        if dominated_before_p3 {
            return None;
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
        return None;
    }

    // Phase 3: Linear-space banded checkpointed alignment + Kadane edge trimming + O(N) ops slicing.
    let mut final_seq = &encoded[ext_start..ext_end];
    if final_seq.len() < m_final {
        return None;
    }
    let final_bw = adaptive_band_width(m_final);
    let mut aln =
        cyclic_dp_align_checkpointed_banded(final_seq, &final_motif, &cfg.scoring, 512, final_bw);
    let (tl, tr) = trim_negative_flanks_from_ops(final_seq, &aln.ops, &cfg.scoring);
    if (tl > 0 || tr < final_seq.len()) && tr > tl && (tr - tl) >= m_final {
        ext_end = ext_start + tr;
        ext_start += tl;
        aln = slice_alignment_ops(final_seq, &aln, tl, tr, m_final, &cfg.scoring);
        final_seq = &encoded[ext_start..ext_end];
    }
    if aln.score < cfg.min_score || aln.copy_number < cfg.min_copy || aln.pct_matches < 60 {
        return None;
    }
    let (_, tail_score) =
        split_copy1_and_tail_score(final_seq, &aln.ops, m_final, &cfg.scoring);
    if tail_score < min_tail_score {
        return None;
    }
    if aln.copy_number < 2.0 {
        let excess_score = aln.score - cfg.scoring.match_score * (m_final as i32);
        let min_excess = (cfg.min_score / 2).max(1);
        if excess_score < min_excess {
            return None;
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
    let cigar = if cfg.skip_cigar {
        ".".to_string()
    } else {
        aln.cigar
    };

    Some(InternalHit {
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
        motif: motif_str,
        sequence: seq_str,
        cigar,
    })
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
    seed_cache: Option<&SeedDpCache>,
) -> Vec<InternalHit> {
    let n_contig = encoded.len();
    if n_contig == 0 || cluster.start >= n_contig || cluster.start > cluster.end {
        return Vec::new();
    }
    let cluster_end_excl = (cluster.end + 1).min(n_contig);
    let cluster_span = cluster_end_excl - cluster.start;
    let cand_periods = build_candidate_periods(&cluster.periods, cluster_span, cfg);
    if cand_periods.is_empty() {
        return Vec::new();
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
        if p > 60
            && failed_periods
                .iter()
                .any(|&fp| fp.abs_diff(p) <= (fp / 25).max(2))
        {
            continue;
        }
        let p_tol = (p / 10).max(2);
        let covered_same_p = known_hits.iter().chain(hits.iter()).any(|h| {
            h.period.abs_diff(p) <= p_tol
                && overlap_len(h.start, h.end, cluster.start, cluster.end) * 5 >= cluster_span * 4
        });
        if covered_same_p {
            continue;
        }
        if cfg.secondary >= 1.0 {
            let dominated_harmonic = known_hits.iter().chain(hits.iter()).any(|h| {
                h.percent_matches >= 85
                    && overlap_len(h.start, h.end, cluster.start, cluster.end) * 10
                        >= cluster_span * 9
                    && ((p > 40 && p.abs_diff(h.period) <= 2)
                        || (2..=4).any(|k| {
                            let hp = k * h.period;
                            p.abs_diff(hp) <= (hp / 30).max(2)
                        }))
            });
            if dominated_harmonic {
                continue;
            }
            if let Some(eidx) = enclosing_idx {
                if tested_in_hit
                    .iter()
                    .any(|&(hidx, tp)| hidx == eidx && tp.abs_diff(p) <= p_tol)
                {
                    continue;
                }
                tested_in_hit.push((eidx, p));
            }
        }

        let min_uncovered = p.max(40);
        let mut queue: Vec<(usize, usize)> = vec![(cluster.start, cluster_end_excl)];
        let mut iters = 0usize;
        let hits_before = hits.len();
        while let Some((s, e)) = queue.pop() {
            if iters >= 6 || e <= s {
                continue;
            }
            iters += 1;
            let res = annotate_span_for_period(
                cluster.contig_idx,
                s,
                e,
                p,
                allow_fold,
                encoded,
                cfg,
                known_hits,
                seed_cache,
            );
            if let Some(hit) = res {
                let h_start = hit.start;
                let h_end_excl = hit.end + 1;
                hits.push(hit);
                if h_start > s && (h_start - s) >= min_uncovered {
                    queue.push((s, h_start));
                }
                if h_end_excl < e && (e - h_end_excl) >= min_uncovered {
                    queue.push((h_end_excl, e));
                }
            } else if e - s >= 2 * min_uncovered {
                // If the initial center straddled an inversion/switch seam and failed DP,
                // bisect once so each half is anchored cleanly inside its own block.
                let mid = s + (e - s) / 2;
                queue.push((s, mid));
                queue.push((mid, e));
            }
        }
        if hits.len() == hits_before && p > 60 {
            failed_periods.push(p);
        }
    }

    hits
}

/// Annotate all clusters in a connected genomic shard largest-first, skipping tiny
/// engulfed sub-clusters that cannot compete with an already-solved enclosing locus.
fn annotate_shard(
    shard: &ClusterShard,
    encoded: &[i8],
    cfg: &ScanConfig,
    seed_cache: Option<&SeedDpCache>,
) -> Vec<InternalHit> {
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
            if let Some(&p0) = cluster.periods.first() {
                let already_solved = shard_hits.iter().any(|h| {
                    if h.percent_matches < 85
                        || overlap_len(h.start, h.end, cluster.start, cluster.end) * 5 < c_len * 4
                    {
                        return false;
                    }
                    let same_p = p0.abs_diff(h.period) <= (p0 / 10).max(2);
                    let harm_of_h = (2..=4).any(|k| {
                        let hp = k * h.period;
                        p0.abs_diff(hp) <= (hp / 30).max(2)
                    });
                    let sub_of_h = (2..=4).any(|k| {
                        let kp = k * p0;
                        h.period.abs_diff(kp) <= (h.period / 30).max(2)
                    });
                    same_p || harm_of_h || sub_of_h
                });
                if already_solved {
                    continue;
                }
            }
        }
        let chits = annotate_cluster_with_known(
            cluster,
            encoded,
            cfg,
            &shard_hits,
            &mut tested_in_hit,
            seed_cache,
        );
        shard_hits.extend(chits);
    }
    shard_hits
}

#[allow(dead_code)]
fn annotate_cluster(
    cluster: &LocusCluster,
    encoded: &[i8],
    cfg: &ScanConfig,
) -> Vec<InternalHit> {
    let mut tested = Vec::new();
    annotate_cluster_with_known(cluster, encoded, cfg, &[], &mut tested, None)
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

/// Solve same-period deduplication, exact O(m log m) 1D WIS DP, and optional secondary
/// emission within one connected overlap component.
fn solve_nms_component(mut comp_raw: Vec<InternalHit>, secondary: f64) -> Vec<InternalHit> {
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

        let upper = comp[..i].partition_point(|h| h.end < comp[i].start + 20);
        for j in split..upper {
            if comp[j].start >= comp[i].start {
                continue;
            }
            let ov = overlap_len(comp[j].start, comp[j].end, comp[i].start, comp[i].end);
            let len_j = comp[j].end - comp[j].start + 1;
            if ov * 4 >= len_i.min(len_j) {
                continue;
            }
            let cand = (
                dp_val[j].0 + base.0,
                dp_val[j].1 + base.1,
                dp_val[j].2 + base.2,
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
                let len_p = pri.end - pri.start + 1;
                if overlap_len(pri.start, pri.end, h.start, h.end) * 2 >= len_h.min(len_p) {
                    overlapping_primaries.push(pri);
                }
            }
            if overlapping_primaries.len() == 1 {
                let pri = overlapping_primaries[0];
                let ratio_floor = (secondary * (pri.score as f64)).ceil() as i32;
                let same_period_kept = comp_kept.iter().any(|k| {
                    k.period == h.period
                        && overlap_len(k.start, k.end, h.start, h.end) * 2
                            >= len_h.min(k.end - k.start + 1)
                });
                if h.score >= ratio_floor && !same_period_kept {
                    comp_kept.push(h);
                }
            }
        }
    }

    comp_kept
}

/// Contig-level Non-Maximum Suppression & `--secondary` resolution.
/// Partitions into disjoint connected overlap components first, then solves each component
/// in parallel via `solve_nms_component` (`tail_score` weighted O(m log m) exact 1D WIS DP).
fn nms_contig_hits(mut hits: Vec<InternalHit>, secondary: f64) -> Vec<InternalHit> {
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
            .flat_map(|c| solve_nms_component(c, secondary))
            .collect()
    } else {
        comps
            .into_iter()
            .flat_map(|c| solve_nms_component(c, secondary))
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

    // Stage 1: Parallel candidate window seeding.
    let win_outputs: Vec<(usize, Vec<RawRegion>, Vec<(usize, Vec<u64>)>)> = pool.install(|| {
        win_tasks
            .par_iter()
            .map(|&(cidx, ws, we)| {
                let slice = &encoded_contigs[cidx][ws..we];
                let (mut rgns, hists) = scan_window_candidates_with_stats(
                    slice,
                    &cfg.ksizes,
                    cfg.max_period,
                    cfg.min_smoothness,
                    cfg.collect_stats,
                );
                for r in &mut rgns {
                    r.start += ws;
                    r.end += ws;
                }
                (cidx, rgns, hists)
            })
            .collect()
    });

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

    // Stage 2 & 3: Contig-global cross-window stitching + strictly-overlapping cluster grouping,
    // partitioned into independent genomic shards separated by >1000 bp gaps.
    let mut shards: Vec<ClusterShard> = Vec::new();
    for (cidx, raw) in raw_by_contig.into_iter().enumerate() {
        let merged = merge_compatible_regions(raw);
        stats.n_raw_trs += merged.len();
        let mut c_clusters = group_overlapping_clusters(cidx, merged);
        stats.n_polished_trs += c_clusters.len();
        if c_clusters.is_empty() {
            continue;
        }
        c_clusters.sort_by_key(|c| (c.start, c.end));
        let mut cur_clusters: Vec<LocusCluster> = Vec::new();
        let mut shard_start = 0usize;
        let mut shard_max_end = 0usize;
        for c in c_clusters {
            let gap_break = !cur_clusters.is_empty() && c.start > shard_max_end + 1000;
            let span_break = !cur_clusters.is_empty()
                && c.start > shard_max_end
                && c.start.saturating_sub(shard_start) >= 500_000;
            if gap_break || span_break {
                shards.push(ClusterShard {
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
            shards.push(ClusterShard {
                contig_idx: cidx,
                clusters: cur_clusters,
            });
        }
    }

    // Optional Stage 4 pre-batch: offload seed-scoring 2-row cyclic forward DPs to GPU.
    // Pack ONLY the unique compact `(abs_loc_s..abs_loc_e)` slices rather than full contigs so
    // genome-scale scans (e.g. 150 MB+) never pay wasteful full-genome H2D PCIe transfers.
    // When `VAMPIRE_GPU_MIN_CELLS` is unset, skip the unpruned seed pre-batch cleanly so
    // `scan --gpu` avoids building massive HashMaps over candidates that `annotate_shard` prunes.
    let mut seed_cache: Option<SeedDpCache> = None;
    let seed_thresh = crate::cuda::gpu_min_cells(u64::MAX);
    if let (Some(backend), true) = (gpu_backend.as_ref(), seed_thresh < u64::MAX) {
        let mut unique_slice_map: HashMap<(usize, usize, usize), usize> = HashMap::new();
        let mut compact_slices: Vec<&[i8]> = Vec::new();
        let mut unique_keys: HashMap<(usize, usize, usize, usize, usize), usize> = HashMap::new();
        let mut motif_slices: Vec<&[i8]> = Vec::new();
        let mut gpu_tasks: Vec<crate::cuda::ForwardGpuTask> = Vec::new();
        let mut task_keys: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        let mut total_cells: u64 = 0;

        for shard in &shards {
            let contig = &encoded_contigs[shard.contig_idx];
            let n_contig = contig.len();
            for cluster in &shard.clusters {
                if n_contig == 0 || cluster.start >= n_contig || cluster.start > cluster.end {
                    continue;
                }
                let cluster_end_excl = (cluster.end + 1).min(n_contig);
                let cluster_span = cluster_end_excl - cluster.start;
                let cand_periods = build_candidate_periods(&cluster.periods, cluster_span, cfg);
                for &(p, _) in &cand_periods {
                    if p == 0 || p > crate::cuda::MAX_GPU_MOTIF_LEN {
                        continue;
                    }
                    let Some((core_start, core_end, seed_offsets, n_seeds)) =
                        compute_seed_core_and_offsets(cluster.start, cluster_end_excl, p)
                    else {
                        continue;
                    };
                    let seed_bw = adaptive_band_width(p).unwrap_or(0);
                    let core_len = core_end - core_start;
                    for &off in &seed_offsets[..n_seeds] {
                        let loc_s = off.saturating_sub(p);
                        let loc_e = (off + 2 * p).min(core_len);
                        if loc_e <= loc_s + p {
                            continue;
                        }
                        let abs_loc_s = core_start + loc_s;
                        let abs_loc_e = core_start + loc_e;
                        let abs_cand = core_start + off;
                        let key = (shard.contig_idx, abs_loc_s, abs_loc_e, abs_cand, p);
                        if !unique_keys.contains_key(&key) {
                            let s_idx = *unique_slice_map
                                .entry((shard.contig_idx, abs_loc_s, abs_loc_e))
                                .or_insert_with(|| {
                                    let idx = compact_slices.len();
                                    compact_slices.push(&contig[abs_loc_s..abs_loc_e]);
                                    idx
                                });
                            let m_idx = motif_slices.len();
                            motif_slices.push(&contig[abs_cand..abs_cand + p]);
                            unique_keys.insert(key, gpu_tasks.len());
                            task_keys.push(key);
                            total_cells = total_cells
                                .saturating_add(((abs_loc_e - abs_loc_s) as u64) * (p as u64));
                            gpu_tasks.push(crate::cuda::ForwardGpuTask {
                                seq_idx: s_idx,
                                start: 0,
                                len: abs_loc_e - abs_loc_s,
                                motif_idx: m_idx,
                                band_half_width: seed_bw,
                                reverse_seq: false,
                            });
                        }
                    }
                }
            }
        }

        if total_cells >= seed_thresh && !gpu_tasks.is_empty() {
            match backend.forward_2row_batch(&compact_slices, &motif_slices, &gpu_tasks, &cfg.scoring) {
                Ok(strict_res) => {
                    let mut map: SeedDpCache = HashMap::with_capacity(strict_res.len() * 2);
                    let lazy_strict_thresh = 0.8 * (cfg.scoring.match_score as f64);
                    let mut rel_tasks: Vec<crate::cuda::ForwardGpuTask> = Vec::new();
                    let mut rel_keys: Vec<(usize, usize, usize, usize, usize)> = Vec::new();

                    for (ti, res) in strict_res.iter().enumerate() {
                        let key = task_keys[ti];
                        let (_, abs_loc_s, abs_loc_e, _, p) = key;
                        map.insert((key.0, key.1, key.2, key.3, key.4, false), res.score);
                        let tail_len = (abs_loc_e - abs_loc_s).saturating_sub(p);
                        if tail_len > 0 {
                            let self_strict = cfg.scoring.match_score * (p as i32);
                            let ss = (res.score - self_strict) as f64 / (tail_len as f64);
                            if ss < lazy_strict_thresh {
                                rel_tasks.push(gpu_tasks[ti].clone());
                                rel_keys.push(key);
                            }
                        }
                    }

                    if !rel_tasks.is_empty() {
                        let relaxed = ScoringParams::relaxed_refine();
                        if let Ok(rel_res) = backend.forward_2row_batch(
                            &compact_slices,
                            &motif_slices,
                            &rel_tasks,
                            &relaxed,
                        ) {
                            for (ri, rres) in rel_res.iter().enumerate() {
                                let k = rel_keys[ri];
                                map.insert((k.0, k.1, k.2, k.3, k.4, true), rres.score);
                            }
                        }
                    }
                    seed_cache = Some(map);
                }
                Err(e) => {
                    if cfg.gpu_strict {
                        return Err(e);
                    }
                    eprintln!("[vampire-gpu] warning: GPU scan DP failed ({e}), falling back to CPU");
                }
            }
        }
    }

    // Stage 4: Parallel sharded largest-first annotation per genomic shard.
    let cache_ref = seed_cache.as_ref();
    let raw_hits: Vec<InternalHit> = pool.install(|| {
        shards
            .par_iter()
            .flat_map_iter(|shard| annotate_shard(shard, &encoded_contigs[shard.contig_idx], cfg, cache_ref))
            .collect()
    });

    // Stage 5: Contig-level NMS + secondary resolution.
    let mut hits_by_contig: Vec<Vec<InternalHit>> = vec![Vec::new(); n_contigs];
    for h in raw_hits {
        hits_by_contig[h.contig_idx].push(h);
    }

    let nms_by_contig: Vec<Vec<InternalHit>> = pool.install(|| {
        hits_by_contig
            .into_par_iter()
            .map(|chits| nms_contig_hits(chits, cfg.secondary))
            .collect()
    });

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
}
