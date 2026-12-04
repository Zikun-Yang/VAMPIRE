//! VAMPIRE v2 multi-scale recurrence-distance seeding with harmonic folding,
//! gapped recurrence masks for low-copy long TRs, NaN-tolerant local smoothness,
//! and indel-tolerant region chaining.

use crate::seq::compress_homopolymers;
use std::cell::RefCell;

struct ScratchLut {
    prev_pos: Vec<i32>,
    tags: Vec<u64>,
    epochs: Vec<u32>,
    cur_epoch: u32,
}

impl ScratchLut {
    fn new() -> Self {
        Self {
            prev_pos: Vec::new(),
            tags: Vec::new(),
            epochs: Vec::new(),
            cur_epoch: 0,
        }
    }

    #[inline]
    fn prepare_direct(&mut self, table_size: usize) -> u32 {
        if self.epochs.len() < table_size {
            self.prev_pos.resize(table_size, -1);
            self.epochs.resize(table_size, 0);
            self.epochs.fill(0);
            self.cur_epoch = 1;
        } else if self.cur_epoch == u32::MAX {
            self.epochs.fill(0);
            self.cur_epoch = 1;
        } else {
            self.cur_epoch += 1;
        }
        self.cur_epoch
    }

    #[inline]
    fn prepare_tagged(&mut self, table_size: usize) -> u32 {
        if self.tags.len() < table_size {
            self.tags.resize(table_size, u64::MAX);
        }
        self.prepare_direct(table_size)
    }
}

thread_local! {
    static LUT_SCRATCH: RefCell<ScratchLut> = RefCell::new(ScratchLut::new());
}

#[derive(Clone, Debug, PartialEq)]
pub struct RawRegion {
    pub start: usize, // 0-based inclusive
    pub end: usize,   // 0-based inclusive
    pub ksize: usize,
    pub smoothness: i32,
    pub period: usize,
    pub support_len: usize,
}

/// Overflow-safe upper bound on confident recurrence period for contiguous k-mer size `k`.
#[inline]
pub fn largest_confident_period(k: usize, alpha: f64) -> usize {
    if k == 0 || k > 31 {
        return 0;
    }
    let val = (4.0_f64.powi(k as i32)) * alpha;
    if !val.is_finite() || val < 1.0 {
        0
    } else if val >= (usize::MAX as f64) {
        usize::MAX
    } else {
        val.floor() as usize
    }
}

/// Overflow-safe upper bound on confident recurrence period for homopolymer-compressed k-mers
/// (adjacent bases never repeat, so alphabet cardinality is 4 * 3^(k-1)).
#[inline]
pub fn largest_confident_period_compressed(k: usize, alpha: f64) -> usize {
    if k == 0 || k > 31 {
        return 0;
    }
    let val = 4.0_f64 * (3.0_f64.powi((k - 1) as i32)) * alpha;
    if !val.is_finite() || val < 1.0 {
        0
    } else if val >= (usize::MAX as f64) {
        usize::MAX
    } else {
        val.floor() as usize
    }
}

/// Compute contiguous k-mer recurrence distance array (`0` = missing or contains 'N'/`-1`).
/// Length of returned Vec equals `encoded.len().saturating_sub(k - 1)`.
/// Uses thread-local generation-stamped LUTs for zero-allocation / zero-memset calls.
pub fn calculate_recurrence_distance(encoded: &[i8], k: usize, max_dist: usize) -> Vec<i32> {
    let n = encoded.len();
    if k == 0 || k > 31 || n < k || max_dist == 0 {
        return Vec::new();
    }
    let n_pos = n - k + 1;
    let mut distances = vec![0i32; n_pos];

    LUT_SCRATCH.with(|cell| {
        let mut lut = cell.borrow_mut();
        if k <= 8 || (k <= 10 && n_pos >= (1usize << (2 * k - 2))) {
            let table_size = 1usize << (2 * k);
            let mask = (table_size - 1) as u64;
            let epoch = lut.prepare_direct(table_size);

            let mut code: u64 = 0;
            let mut n_count: usize = 0;
            for &b in &encoded[..k] {
                if b < 0 || b > 3 {
                    n_count += 1;
                    code <<= 2;
                } else {
                    code = (code << 2) | (b as u64);
                }
            }
            code &= mask;

            for i in 0..n_pos {
                if n_count == 0 {
                    let idx = code as usize;
                    if lut.epochs[idx] == epoch {
                        let prev = lut.prev_pos[idx];
                        if prev >= 0 {
                            let dist = i - (prev as usize);
                            if dist <= max_dist {
                                distances[i] = dist as i32;
                            }
                        }
                    } else {
                        lut.epochs[idx] = epoch;
                    }
                    lut.prev_pos[idx] = i as i32;
                }
                if i + k < n {
                    let old_b = encoded[i];
                    let new_b = encoded[i + k];
                    if old_b < 0 || old_b > 3 {
                        n_count -= 1;
                    }
                    if new_b < 0 || new_b > 3 {
                        n_count += 1;
                    }
                    let nb = if (0..=3).contains(&new_b) { new_b as u64 } else { 0 };
                    code = ((code << 2) | nb) & mask;
                }
            }
        } else {
            let table_size = (n_pos.saturating_mul(4)).next_power_of_two().clamp(1024, 1 << 20);
            let mask = (table_size - 1) as u64;
            let bit_mask: u64 = if k == 31 {
                (1u64 << 62) - 1
            } else {
                (1u64 << (2 * k)) - 1
            };
            let epoch = lut.prepare_tagged(table_size);

            let mut code: u64 = 0;
            let mut n_count: usize = 0;
            for &b in &encoded[..k] {
                if b < 0 || b > 3 {
                    n_count += 1;
                    code <<= 2;
                } else {
                    code = (code << 2) | (b as u64);
                }
            }
            code &= bit_mask;

            for i in 0..n_pos {
                if n_count == 0 {
                    let h = ((code ^ (code >> 16) ^ (code >> 31)) & mask) as usize;
                    if lut.epochs[h] == epoch && lut.tags[h] == code {
                        let prev = lut.prev_pos[h];
                        if prev >= 0 {
                            let dist = i - (prev as usize);
                            if dist <= max_dist {
                                distances[i] = dist as i32;
                            }
                        }
                    } else {
                        lut.epochs[h] = epoch;
                    }
                    lut.tags[h] = code;
                    lut.prev_pos[h] = i as i32;
                }
                if i + k < n {
                    let old_b = encoded[i];
                    let new_b = encoded[i + k];
                    if old_b < 0 || old_b > 3 {
                        n_count -= 1;
                    }
                    if new_b < 0 || new_b > 3 {
                        n_count += 1;
                    }
                    let nb = if (0..=3).contains(&new_b) { new_b as u64 } else { 0 };
                    code = ((code << 2) | nb) & bit_mask;
                }
            }
        }
    });

    distances
}

/// Compute gapped-seed recurrence distance using a bitmask of `span` positions
/// (bit `span - 1 - offset` == 1 means care position).
pub fn calculate_gapped_recurrence_distance(
    encoded: &[i8],
    care_offsets: &[usize],
    span: usize,
    max_dist: usize,
) -> Vec<i32> {
    let n = encoded.len();
    let weight = care_offsets.len();
    if weight == 0 || weight > 10 || span == 0 || n < span || max_dist == 0 {
        return Vec::new();
    }
    let n_pos = n - span + 1;
    let mut distances = vec![0i32; n_pos];

    LUT_SCRATCH.with(|cell| {
        let mut lut = cell.borrow_mut();
        if weight <= 8 || n_pos >= (1usize << (2 * weight - 2)) {
            let table_size = 1usize << (2 * weight);
            let epoch = lut.prepare_direct(table_size);
            for i in 0..n_pos {
                let mut code: usize = 0;
                let mut valid = true;
                for &off in care_offsets {
                    let b = encoded[i + off];
                    if b < 0 || b > 3 {
                        valid = false;
                        break;
                    }
                    code = (code << 2) | (b as usize);
                }
                if valid {
                    if lut.epochs[code] == epoch {
                        let prev = lut.prev_pos[code];
                        if prev >= 0 {
                            let dist = i - (prev as usize);
                            if dist <= max_dist {
                                distances[i] = dist as i32;
                            }
                        }
                    } else {
                        lut.epochs[code] = epoch;
                    }
                    lut.prev_pos[code] = i as i32;
                }
            }
        } else {
            let table_size = (n_pos.saturating_mul(4)).next_power_of_two().clamp(1024, 1 << 20);
            let mask = (table_size - 1) as u64;
            let epoch = lut.prepare_tagged(table_size);
            for i in 0..n_pos {
                let mut code: u64 = 0;
                let mut valid = true;
                for &off in care_offsets {
                    let b = encoded[i + off];
                    if b < 0 || b > 3 {
                        valid = false;
                        break;
                    }
                    code = (code << 2) | (b as u64);
                }
                if valid {
                    let h = ((code ^ (code >> 7)) & mask) as usize;
                    if lut.epochs[h] == epoch && lut.tags[h] == code {
                        let prev = lut.prev_pos[h];
                        if prev >= 0 {
                            let dist = i - (prev as usize);
                            if dist <= max_dist {
                                distances[i] = dist as i32;
                            }
                        }
                    } else {
                        lut.epochs[h] = epoch;
                    }
                    lut.tags[h] = code;
                    lut.prev_pos[h] = i as i32;
                }
            }
        }
    });

    distances
}

/// Evaluate VAMPIRE harmonic-folded smoothness on a slice of positive distances.
/// Tests candidate fundamental periods `p_cand = d / c` (`c in 1..=4`) derived
/// from the window's distances, folds harmonics within `tol = max(2.0, 0.05 * p_cand)`,
/// and returns `(smoothness_0_100, best_fundamental_period, best_inliers, first_inlier_idx, last_inlier_idx)`.
#[inline]
fn eval_harmonic_window(
    dists: &[i32],
    max_period: usize,
    alpha: f64,
    min_inliers: usize,
    scratch: &mut Vec<f64>,
) -> (i32, usize, usize, usize, usize) {
    let k_hits = dists.len();
    if k_hits == 0 {
        return (0, 0, 0, 0, 0);
    }

    let mut best_inliers = 0usize;
    let mut best_has_c1 = false;
    let mut best_p = 0.0_f64;
    let mut best_smooth = 0i32;
    let mut best_lo = 0usize;
    let mut best_hi = 0usize;

    // By the pigeonhole principle, if at most 1 outlier is allowed in `k_hits`
    // (`min_inliers + 1 >= k_hits`), at least one of `dists[0..2]` must be an inlier.
    let gen_slice = if min_inliers + 1 >= k_hits && k_hits > 2 {
        &dists[..2]
    } else {
        dists
    };

    for &d_raw in gen_slice {
        let d = d_raw as f64;
        for c in 1..=4 {
            let p_cand = d / (c as f64);
            if p_cand < 1.0 || p_cand > (max_period as f64) {
                continue;
            }
            let tol = (0.05 * p_cand).max(2.0);
            scratch.clear();
            let mut c1_hits = 0usize;
            let mut cand_lo = usize::MAX;
            let mut cand_hi = 0usize;
            for (wi, &x_raw) in dists.iter().enumerate() {
                let x = x_raw as f64;
                let mut best_folded = None;
                let mut min_err = f64::MAX;
                let mut best_m = 0usize;
                for m in 1..=4 {
                    let xf = x / (m as f64);
                    let err = (xf - p_cand).abs();
                    if err <= tol && err < min_err {
                        min_err = err;
                        best_folded = Some(xf);
                        best_m = m;
                    }
                }
                if let Some(xf) = best_folded {
                    scratch.push(xf);
                    if cand_lo == usize::MAX {
                        cand_lo = wi;
                    }
                    cand_hi = wi;
                    if best_m == 1 {
                        c1_hits += 1;
                    }
                }
            }

            let inliers = scratch.len();
            if inliers < min_inliers || inliers < 3 {
                continue;
            }
            // Prevent hallucinating fake subharmonics (e.g. d/4 from [d, d, d, d]):
            // require direct fundamental hits (c=1) OR >=2 distinct observed harmonic ratios.
            let has_c1 = c1_hits >= 1;
            if !has_c1 {
                let mut mask_m = 0u8;
                for &x_raw in dists {
                    let x = x_raw as f64;
                    for m in 2..=4 {
                        if ((x / (m as f64)) - p_cand).abs() <= tol {
                            mask_m |= 1 << m;
                        }
                    }
                }
                if mask_m.count_ones() < 2 {
                    continue;
                }
            }

            for v in scratch.iter_mut() {
                *v = v.max(1.0).ln();
            }
            scratch.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mid = inliers / 2;
            let med = if inliers % 2 == 1 {
                scratch[mid]
            } else {
                0.5 * (scratch[mid - 1] + scratch[mid])
            };

            for v in scratch.iter_mut() {
                *v = (*v - med).abs();
            }
            scratch.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
            let mad = if inliers % 2 == 1 {
                scratch[mid]
            } else {
                0.5 * (scratch[mid - 1] + scratch[mid])
            };

            let robust_cv = if med > 1e-9 {
                (mad * 1.4826) / med
            } else {
                0.0
            };
            let smooth = ((alpha / (robust_cv + alpha)) * 100.0).round() as i32;

            // Rank by: (1) inliers, (2) presence of direct c=1 evidence, (3) smoothness,
            // (4) LARGER p_cand (prevents fake d/4 splitting when [d,d,d,d] ties!).
            let better = (inliers, has_c1, smooth, p_cand)
                > (best_inliers, best_has_c1, best_smooth, best_p);
            if better {
                best_inliers = inliers;
                best_has_c1 = has_c1;
                best_smooth = smooth;
                best_p = p_cand;
                best_lo = cand_lo;
                best_hi = cand_hi;
            }
        }
    }

    (
        best_smooth,
        best_p.round() as usize,
        best_inliers,
        best_lo,
        best_hi,
    )
}

/// Call and chain smooth harmonic regions from a distance array `dist`.
/// Works directly over sparse valid hit events (zero NaN-bleed across mutated gaps!).
#[allow(clippy::too_many_arguments)]
pub fn call_harmonic_regions(
    dist: &[i32],
    k_label: usize,
    space_size: f64,
    max_d: usize,
    max_period: usize,
    hit_win: usize,
    min_inliers: usize,
    alpha: f64,
    min_smoothness: i32,
) -> Vec<RawRegion> {
    let mut hits: Vec<(usize, i32)> = Vec::new();
    for (i, &d) in dist.iter().enumerate() {
        if d > 0 {
            hits.push((i, d));
        }
    }
    let hw = hit_win.max(3);
    if hits.len() < hw {
        return Vec::new();
    }

    let mut pieces: Vec<RawRegion> = Vec::new();
    let mut win_dists: Vec<i32> = Vec::with_capacity(hw);
    let mut scratch: Vec<f64> = Vec::with_capacity(hw);

    let mut cur_active: Option<RawRegion> = None;

    const LN_FACT: [f64; 13] = [
        0.0,
        0.0,
        0.6931471806,
        1.7917594692,
        3.1780538303,
        4.7874917428,
        6.5792512120,
        8.5251613611,
        10.6046029027,
        12.8018274801,
        15.1044125731,
        17.5023078459,
        19.9872144957,
    ];

    for idx in 0..=hits.len() - hw {
        let raw_span = hits[idx + hw - 1].0 - hits[idx].0 + 1;
        if raw_span > 150 {
            continue;
        }

        let mut d_min = i32::MAX;
        let mut d_max = i32::MIN;
        win_dists.clear();
        for h in &hits[idx..idx + hw] {
            let d = h.1;
            if d < d_min {
                d_min = d;
            }
            if d > d_max {
                d_max = d;
            }
            win_dists.push(d);
        }

        // O(1) uniform-distance fast path when all distances agree within 5% (>= 2 bp).
        let (smooth, period, inliers, inlier_lo, inlier_hi) = if d_min > 0
            && (d_max as usize) <= max_period
            && ((d_max - d_min) as usize) <= ((d_min as usize) / 20).max(2)
        {
            let p_est = ((d_min + d_max) / 2) as usize;
            let sm = if d_min == d_max { 100 } else { 90 };
            (sm, p_est, hw, 0usize, hw - 1)
        } else {
            eval_harmonic_window(&win_dists, max_period, alpha, min_inliers, &mut scratch)
        };
        if period == 0 || smooth <= min_smoothness {
            continue;
        }

        // Trim window endpoints to actual inlier hits so a leading/trailing outlier
        // cannot drag RawRegion bounds 50-150 bp into non-repetitive flanking DNA.
        let first_pos = hits[idx + inlier_lo].0;
        let last_pos = hits[idx + inlier_hi].0;
        let span = last_pos - first_pos + 1;

        // Guard against sparse random hits: short periods require tight hit spans;
        // long periods allow moderate sparse spans across mutated gaps.
        let max_allowed_span = if period <= 6 {
            (2 * period).max(hw + 2)
        } else if period <= 25 {
            (period / 2).max(hw + 2)
        } else {
            (period / 2).clamp(16, 150)
        };
        if span > max_allowed_span {
            continue;
        }

        let tol_est = (0.05 * (period as f64)).max(2.0);
        let max_harm = ((max_d as f64) / (period as f64)).floor().clamp(1.0, 4.0);
        let band_total = max_harm * (2.0 * tol_est + 1.0);
        let q_rand = (band_total / space_size.max(1.0)).min(0.5);
        let expected_rand = (span as f64) * q_rand;
        if span > hw + 2 {
            let m = inliers.saturating_sub(1).min(12);
            let lam = expected_rand.max(1e-12);
            let ln_p = (m as f64) * lam.ln() - LN_FACT[m];
            if lam >= (m as f64) || ln_p > -8.5 {
                continue;
            }
        }

        match &mut cur_active {
            Some(prev) => {
                let min_p = prev.period.min(period);
                let tol = ((0.06 * (min_p as f64)).floor() as usize).max(2);
                let same_period = prev.period.abs_diff(period) <= tol;
                let max_gap = (2 * k_label).max((min_p / 2).min(200));
                if same_period && first_pos <= prev.end + max_gap + 1 {
                    prev.end = prev.end.max(last_pos);
                    if smooth > prev.smoothness {
                        prev.smoothness = smooth;
                    }
                    prev.support_len += 1;
                } else {
                    pieces.push(prev.clone());
                    *prev = RawRegion {
                        start: first_pos,
                        end: last_pos,
                        ksize: k_label,
                        smoothness: smooth,
                        period,
                        support_len: hw,
                    };
                }
            }
            None => {
                cur_active = Some(RawRegion {
                    start: first_pos,
                    end: last_pos,
                    ksize: k_label,
                    smoothness: smooth,
                    period,
                    support_len: hw,
                });
            }
        }
    }
    if let Some(last) = cur_active {
        pieces.push(last);
    }

    pieces
}

/// Merge overlapping or nearby regions with the SAME period (within indel tolerance),
/// allowing chaining across brief mutated gaps without merging distinct periods together.
pub fn merge_compatible_regions(mut rgns: Vec<RawRegion>) -> Vec<RawRegion> {
    if rgns.is_empty() {
        return rgns;
    }
    rgns.sort_by_key(|r| (r.start, r.end));
    let mut merged: Vec<RawRegion> = Vec::with_capacity(rgns.len());
    for r in rgns {
        let mut merged_into = false;
        let max_chain_gap = (2 * r.period).clamp(40, 300);
        for m in merged.iter_mut().rev() {
            if m.end + max_chain_gap < r.start {
                if r.start - m.end > 600 {
                    break;
                }
                continue;
            }
            let min_p = m.period.min(r.period);
            let max_p = m.period.max(r.period);
            let overlaps = m.end >= r.start;
            let tol = if overlaps {
                ((0.10 * (min_p as f64)).floor() as usize).max(3)
            } else {
                ((0.06 * (min_p as f64)).floor() as usize).max(2)
            };
            if max_p - min_p <= tol {
                m.end = m.end.max(r.end);
                m.smoothness = m.smoothness.max(r.smoothness);
                m.support_len += r.support_len;
                merged_into = true;
                break;
            }
        }
        if !merged_into {
            merged.push(r);
        }
    }
    merged
}

/// Fast O(n) homopolymer run detector for pure 1-bp repeats of length >= `min_len`.
pub fn find_homopolymer_runs(encoded: &[i8], min_len: usize) -> Vec<RawRegion> {
    let n = encoded.len();
    let thresh = min_len.max(2);
    if n < thresh {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut run_start = 0usize;
    while run_start < n {
        let b = encoded[run_start];
        if !(0..=3).contains(&b) {
            run_start += 1;
            continue;
        }
        let mut run_end = run_start + 1;
        while run_end < n && encoded[run_end] == b {
            run_end += 1;
        }
        let run_len = run_end - run_start;
        if run_len >= thresh {
            out.push(RawRegion {
                start: run_start,
                end: run_end - 1,
                ksize: 1,
                smoothness: 100,
                period: 1,
                support_len: run_len,
            });
        }
        run_start = run_end;
    }
    out
}

/// Run VAMPIRE v2 multi-scale + harmonic + gapped-mask candidate scan on one encoded window,
/// optionally collecting per-ksize 101-bin (`0..=100`) smoothness histograms in memory.
pub fn scan_window_candidates_with_stats(
    encoded: &[i8],
    ksizes: &[usize],
    max_period: usize,
    min_smoothness: i32,
    collect_stats: bool,
) -> (Vec<RawRegion>, Vec<(usize, Vec<u64>)>) {
    if encoded.is_empty() {
        let empty_stats = if collect_stats {
            ksizes.iter().map(|&k| (k, vec![0u64; 101])).collect()
        } else {
            Vec::new()
        };
        return (Vec::new(), empty_stats);
    }
    let mut all_rgns: Vec<RawRegion> = find_homopolymer_runs(encoded, 8);
    let max_dist_cap = max_period.saturating_mul(4);
    let mut hist_out: Vec<(usize, Vec<u64>)> = Vec::new();

    // 1. Homopolymer-compressed domain (computed ONCE!)
    let (comp_seq, comp_counts) = compress_homopolymers(encoded);
    let mut comp_raw_start = Vec::with_capacity(comp_counts.len());
    let mut comp_raw_end = Vec::with_capacity(comp_counts.len());
    let mut acc: usize = 0;
    for &c in &comp_counts {
        let len = c.max(0) as usize;
        comp_raw_start.push(acc);
        acc += len;
        comp_raw_end.push(acc.saturating_sub(1));
    }

    for &k in ksizes {
        let mut hist = if collect_stats {
            vec![0u64; 101]
        } else {
            Vec::new()
        };
        let mut covered_bases: u64 = 0;

        let conf_max = largest_confident_period(k, 0.1);
        let max_d = conf_max.min(max_dist_cap);
        if max_d == 0 {
            if collect_stats {
                hist[0] = encoded.len() as u64;
                hist_out.push((k, hist));
            }
            continue;
        }
        let hit_win = if k <= 3 { 6 } else { 5 };
        let min_inliers = if k <= 3 { 5 } else { 4 };
        let raw_space = 4.0_f64.powi(k.min(15) as i32);

        // Raw domain
        let dist_raw = calculate_recurrence_distance(encoded, k, max_d);
        let raw_rgns = call_harmonic_regions(
            &dist_raw,
            k,
            raw_space,
            max_d,
            max_period,
            hit_win,
            min_inliers,
            0.1,
            min_smoothness,
        );
        if collect_stats {
            for r in &raw_rgns {
                let s = r.smoothness.clamp(0, 100) as usize;
                let span = (r.end - r.start + 1) as u64;
                let take = span.min((encoded.len() as u64).saturating_sub(covered_bases));
                hist[s] += take;
                covered_bases += take;
            }
        }
        all_rgns.extend(raw_rgns);

        let mut raw_ps: Vec<usize> = Vec::new();
        // Compressed domain (mapped back accurately to raw coordinates & raw period,
        // using true compressed k-mer cardinality 4 * 3^(k-1))
        let conf_comp = largest_confident_period_compressed(k, 0.02);
        let max_d_comp = conf_comp.min(max_dist_cap);
        if comp_seq.len() >= k && max_d_comp >= 3 {
            let comp_space = 4.0_f64 * 3.0_f64.powi((k - 1).min(15) as i32);
            let dist_comp = calculate_recurrence_distance(&comp_seq, k, max_d_comp);
            let comp_rgns = call_harmonic_regions(
                &dist_comp,
                k,
                comp_space,
                max_d_comp,
                max_period,
                hit_win,
                min_inliers,
                0.05,
                min_smoothness,
            );
            for mut r in comp_rgns {
                if r.start < comp_raw_start.len() && r.end < comp_raw_end.len() {
                    let rs = comp_raw_start[r.start];
                    let re = comp_raw_end[r.end] + k.saturating_sub(1);
                    let re_clamped = re.min(encoded.len() - 1);
                    raw_ps.clear();
                    for cp in r.start.max(r.period)..=r.end {
                        raw_ps.push(comp_raw_start[cp] - comp_raw_start[cp - r.period]);
                    }
                    let raw_p = if !raw_ps.is_empty() {
                        raw_ps.sort_unstable();
                        raw_ps[raw_ps.len() / 2]
                    } else {
                        ((re_clamped - rs + 1) * r.period) / (r.end - r.start + 1).max(1)
                    };
                    if raw_p >= 1 && raw_p <= max_period {
                        r.start = rs;
                        r.end = re_clamped;
                        r.period = raw_p;
                        if collect_stats {
                            let s = r.smoothness.clamp(0, 100) as usize;
                            let span = (r.end - r.start + 1) as u64;
                            let take = span.min((encoded.len() as u64).saturating_sub(covered_bases));
                            hist[s] += take;
                            covered_bases += take;
                        }
                        all_rgns.push(r);
                    }
                }
            }
        }
        if collect_stats {
            let rem = (encoded.len() as u64).saturating_sub(covered_bases);
            hist[0] += rem;
            hist_out.push((k, hist));
        }
    }

    // 2. Gapped recurrence masks for low-copy / high-divergence long TRs (P > 30)
    let gapped_masks: [(&[usize], usize, usize); 2] = [
        // weight-8, span-11: 11011011011
        (&[0, 1, 3, 4, 6, 7, 9, 10], 11, 8),
        // weight-8, span-12: 110111010111
        (&[0, 1, 3, 4, 5, 7, 9, 10, 11], 12, 9),
    ];
    for &(offsets, span, k_label) in &gapped_masks {
        let max_d = max_period.saturating_mul(2).min(4000);
        let dist_g = calculate_gapped_recurrence_distance(encoded, offsets, span, max_d);
        let g_space = 4.0_f64.powi(offsets.len() as i32);
        let g_rgns = call_harmonic_regions(
            &dist_g,
            k_label,
            g_space,
            max_d,
            max_period,
            5,
            4,
            0.1,
            min_smoothness,
        );
        let g_filtered: Vec<RawRegion> = g_rgns.into_iter().filter(|r| r.period > 40).collect();
        let g_merged = merge_compatible_regions(g_filtered);
        for r in g_merged {
            let min_g_span = (r.period / 8).clamp(20, 60);
            if (r.end - r.start + 1) >= min_g_span {
                all_rgns.push(r);
            }
        }
    }

    let mut merged = merge_compatible_regions(all_rgns);
    // Filter tiny isolated accidental micro-matches on long-period candidates.
    merged.retain(|r| {
        if r.period <= 50 {
            true
        } else {
            let span = r.end - r.start + 1;
            span >= (r.period / 5).min(30) && r.support_len >= 8
        }
    });
    (merged, hist_out)
}

/// Run VAMPIRE v2 multi-scale + harmonic + gapped-mask candidate scan on one encoded window.
pub fn scan_window_candidates(
    encoded: &[i8],
    ksizes: &[usize],
    max_period: usize,
    min_smoothness: i32,
) -> Vec<RawRegion> {
    scan_window_candidates_with_stats(encoded, ksizes, max_period, min_smoothness, false).0
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Rng(u64);
    impl Rng {
        fn next_u32(&mut self) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 32) as u32
        }
        fn f64(&mut self) -> f64 {
            (self.next_u32() as f64) / (u32::MAX as f64 + 1.0)
        }
    }

    fn rand_dna(len: usize, seed: u64) -> Vec<i8> {
        let mut rng = Rng(seed);
        (0..len).map(|_| (rng.next_u32() % 4) as i8).collect()
    }

    fn simulate_tr(motif: &[i8], total_len: usize, mr: f64, seed: u64) -> Vec<i8> {
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(total_len);
        let m = motif.len();
        let mut idx = 0usize;
        while out.len() < total_len {
            let b = motif[idx % m];
            idx += 1;
            let r = rng.f64();
            if r < mr * 0.7 {
                out.push(((b as u32 + 1 + (rng.next_u32() % 3)) % 4) as i8);
            } else if r < mr * 0.85 {
                out.push((rng.next_u32() % 4) as i8);
                out.push(b);
            } else if r < mr {
                // deletion
            } else {
                out.push(b);
            }
        }
        out.truncate(total_len);
        out
    }

    #[test]
    fn test_detects_low_copy_p20_cn1_5_perfect() {
        let motif = rand_dna(20, 101);
        let tr = simulate_tr(&motif, 30, 0.0, 102); // cn = 1.5
        let mut seq = rand_dna(400, 103);
        let tr_start = seq.len();
        seq.extend_from_slice(&tr);
        let tr_end = seq.len() - 1;
        seq.extend_from_slice(&rand_dna(400, 104));

        let rgns = scan_window_candidates(&seq, &[17, 13, 9, 7, 5, 3], 1000, 50);
        let hit = rgns.iter().any(|r| {
            r.start <= tr_end && r.end >= tr_start && r.period.abs_diff(20) <= 2
        });
        assert!(hit, "failed to detect P=20, cn=1.5 TR; rgns={:?}", rgns);
    }

    #[test]
    fn test_detects_high_div_long_motif_p200_cn2_5_mr15() {
        let motif = rand_dna(200, 201);
        let tr = simulate_tr(&motif, 500, 0.15, 202); // cn = 2.5, mr = 15%
        let mut seq = rand_dna(500, 203);
        let tr_start = seq.len();
        seq.extend_from_slice(&tr);
        let tr_end = seq.len() - 1;
        seq.extend_from_slice(&rand_dna(500, 204));

        let rgns = scan_window_candidates(&seq, &[17, 13, 9, 7, 5, 3], 1000, 50);
        let hit = rgns.iter().any(|r| {
            r.start <= tr_end && r.end >= tr_start && (r.period.abs_diff(200) <= 20 || r.period.abs_diff(400) <= 40)
        });
        assert!(hit, "failed to detect P=200, cn=2.5, mr=15%; rgns={:?}", rgns);
    }

    #[test]
    fn test_detects_high_div_satellite_p600_mr20() {
        let motif = rand_dna(600, 301);
        let tr = simulate_tr(&motif, 18000, 0.20, 302); // 30 copies, mr = 20%
        let mut seq = rand_dna(1000, 303);
        let tr_start = seq.len();
        seq.extend_from_slice(&tr);
        let tr_end = seq.len() - 1;
        seq.extend_from_slice(&rand_dna(1000, 304));

        let rgns = scan_window_candidates(&seq, &[17, 13, 9, 7, 5, 3], 1000, 50);
        let covered_bp: usize = rgns
            .iter()
            .filter(|r| r.start <= tr_end && r.end >= tr_start)
            .map(|r| r.end.min(tr_end) - r.start.max(tr_start) + 1)
            .sum();
        assert!(
            covered_bp >= 5000,
            "expected harmonic folding to seed large spans on P=600 mr=20%, covered={} bp, rgns={:?}",
            covered_bp,
            rgns.iter().take(10).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_indel_jittered_p50_chains_and_extends_full_array() {
        use crate::dp::{extend_border_xdrop, refine_motif_cyclic, ScoringParams};
        let motif = rand_dna(50, 401);
        let tr = simulate_tr(&motif, 2000, 0.08, 402); // indels present
        let rgns = scan_window_candidates(&tr, &[17, 13, 9, 7, 5, 3], 1000, 50);
        let best_seed = rgns
            .iter()
            .filter(|r| r.period.abs_diff(50) <= 5)
            .max_by_key(|r| r.end - r.start + 1)
            .cloned()
            .expect("expected P~50 seed");
        let seed_span = best_seed.end - best_seed.start + 1;
        assert!(
            seed_span >= 600,
            "expected substantial indel-tolerant seed span, got {}",
            seed_span
        );

        // Two-phase refine + extend_border recovers the full 2000 bp array.
        let init_m = &tr[best_seed.start..best_seed.start + best_seed.period];
        let refined = refine_motif_cyclic(&tr[best_seed.start..=best_seed.end], init_m, &ScoringParams::relaxed_refine(), 2);
        let ext_right = extend_border_xdrop(
            &tr[best_seed.start..],
            &refined,
            seed_span,
            &ScoringParams::scan_default(),
            120,
            60,
            None,
        );
        let mut left_rev: Vec<i8> = tr[..=best_seed.end].iter().copied().rev().collect();
        let ref_rev: Vec<i8> = refined.iter().copied().rev().collect();
        let ext_left = extend_border_xdrop(
            &left_rev,
            &ref_rev,
            seed_span,
            &ScoringParams::scan_default(),
            120,
            60,
            None,
        );
        let full_start = best_seed.end + 1 - ext_left.extend_len;
        let full_end = best_seed.start + ext_right.extend_len - 1;
        let total_span = full_end - full_start + 1;
        left_rev.clear();
        assert!(
            total_span >= 1950,
            "expected full 2000bp recovery after refine+extend, got {}..={} ({} bp)",
            full_start,
            full_end,
            total_span
        );
    }

    #[test]
    fn test_random_dna_low_false_survivors_after_dp() {
        use crate::dp::{
            cyclic_dp_align_checkpointed, refine_motif_cyclic, ScoringParams,
        };
        let seq = rand_dna(20_000, 888999);
        let rgns = scan_window_candidates(&seq, &[17, 13, 9, 7, 5, 3], 1000, 50);
        let strict = ScoringParams::scan_default();
        let relaxed = ScoringParams::relaxed_refine();
        let mut surviving_fp = 0usize;
        for r in &rgns {
            if r.period == 0 || r.end + 1 > seq.len() || r.end - r.start + 1 < r.period {
                continue;
            }
            let sub = &seq[r.start..=r.end];
            let init_m = &sub[..r.period];
            let refined = refine_motif_cyclic(sub, init_m, &relaxed, 2);
            if refined.is_empty() {
                continue;
            }
            let aln = cyclic_dp_align_checkpointed(sub, &refined, &strict, 8192);
            // Copy 2+ must contribute positive marginal score beyond copy 1 matching itself.
            let marginal_score = aln.score - (refined.len() as i32) * strict.match_score;
            if aln.score >= 50
                && aln.copy_number >= 1.5
                && aln.pct_matches >= 65
                && marginal_score >= 12
            {
                surviving_fp += 1;
            }
        }
        assert!(
            surviving_fp == 0 && rgns.len() < 250,
            "expected 0 surviving FP and <250 raw candidates on 20kb random DNA, got fp={} (candidates={})",
            surviving_fp,
            rgns.len()
        );
    }

    #[test]
    fn test_call_harmonic_regions_trims_leading_outlier() {
        let mut dist = vec![0i32; 300];
        dist[50] = 1; // leading outlier 90 bp upstream
        dist[140] = 164;
        dist[141] = 164;
        dist[142] = 164;
        dist[143] = 164;
        let rgns = call_harmonic_regions(&dist, 8, 65536.0, 2000, 1000, 5, 4, 0.1, 60);
        assert_eq!(rgns.len(), 1, "expected 1 region, got {:?}", rgns);
        assert_eq!(rgns[0].period, 164);
        assert_eq!(
            rgns[0].start, 140,
            "leading outlier at pos 50 must not bloat region start"
        );
        assert_eq!(rgns[0].end, 143);
    }
}
