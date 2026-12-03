//! Cyclic roll-motif dynamic programming kernels, consensus refinement,
//! X-drop border extension, linear-space checkpointed traceback, and CIGAR/metric helpers.

use crate::seq::is_periodic_seq;

const NEG_INF: i32 = -1_000_000_000;

/// Explicit scoring parameters passed directly into DP kernels (no hidden global state).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ScoringParams {
    pub match_score: i32,
    pub mismatch_penalty: i32,
    pub gap_open_penalty: i32,
    pub gap_extend_penalty: i32,
    pub homopolymer_alpha: f32,
    pub homopolymer_min_scale: f32,
}

impl ScoringParams {
    pub fn scan_default() -> Self {
        Self {
            match_score: 2,
            mismatch_penalty: 7,
            gap_open_penalty: 7,
            gap_extend_penalty: 7,
            homopolymer_alpha: 0.5,
            homopolymer_min_scale: 0.5,
        }
    }

    pub fn relaxed_refine() -> Self {
        Self {
            match_score: 2,
            mismatch_penalty: 2,
            gap_open_penalty: 3,
            gap_extend_penalty: 3,
            homopolymer_alpha: 0.5,
            homopolymer_min_scale: 0.5,
        }
    }

    pub fn anno_default() -> Self {
        Self {
            match_score: 2,
            mismatch_penalty: 4,
            gap_open_penalty: 7,
            gap_extend_penalty: 4,
            homopolymer_alpha: 0.5,
            homopolymer_min_scale: 0.5,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForwardScore {
    pub score: i32,
    pub end_j: usize,
    pub end_state: u8,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtendResult {
    pub extend_len: usize,
    pub peak_score: i32,
    pub anchor_score: i32,
    pub min_score_after_anchor: i32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AlignmentResult {
    pub score: i32,
    pub start_j: usize,
    pub ops: Vec<u8>, // b'=', b'X', b'I', b'D'
    pub cigar: String,
    pub copy_number: f64,
    pub pct_matches: i32,
    pub pct_indels: i32,
}

/// Precompute homopolymer run-length scaled gap penalties per sequence position.
#[inline]
fn compute_scaled_gaps(seq: &[i8], params: &ScoringParams) -> (Vec<i32>, Vec<i32>) {
    let n = seq.len();
    let mut go = Vec::with_capacity(n);
    let mut ge = Vec::with_capacity(n);
    if n == 0 {
        return (go, ge);
    }
    let mut run_len: i32 = 1;
    for i in 0..n {
        if i > 0 && seq[i] == seq[i - 1] && seq[i] >= 0 {
            run_len += 1;
        } else {
            run_len = 1;
        }
        let raw_scale = 1.0_f32 / (1.0_f32 + params.homopolymer_alpha * ((run_len - 1) as f32));
        let scale = raw_scale.max(params.homopolymer_min_scale);
        go.push(((params.gap_open_penalty as f32) * scale) as i32);
        ge.push(((params.gap_extend_penalty as f32) * scale) as i32);
    }
    (go, ge)
}

#[inline]
fn base_score(si: i8, mj: i8, params: &ScoringParams) -> i32 {
    // 'N' or invalid bases (< 0) never earn a match bonus.
    if si >= 0 && mj >= 0 && si == mj {
        params.match_score
    } else {
        -params.mismatch_penalty
    }
}

/// Advance one DP row (row_idx = 0..n-1 corresponding to seq[row_idx]) from prev to curr,
/// including exact cyclic D-state wrap-around relaxation.
/// Returns (row_best_score, row_best_j, row_best_state).
#[inline]
#[allow(clippy::too_many_arguments)]
fn step_dp_row(
    si: i8,
    gap_open: i32,
    gap_extend: i32,
    motif: &[i8],
    params: &ScoringParams,
    prev_m: &[i32],
    prev_i: &[i32],
    prev_d: &[i32],
    curr_m: &mut [i32],
    curr_i: &mut [i32],
    curr_d: &mut [i32],
    center_j: usize,
    band_half_width: Option<usize>,
) -> (i32, usize, u8) {
    let m = motif.len();
    let full = match band_half_width {
        None => true,
        Some(w) => 2 * w + 1 >= m,
    };

    if full {
        for j in 0..m {
            let prev_j = if j == 0 { m - 1 } else { j - 1 };
            let s = base_score(si, motif[j], params);

            let mut best_prev = prev_m[prev_j];
            if prev_i[prev_j] > best_prev {
                best_prev = prev_i[prev_j];
            }
            if prev_d[prev_j] > best_prev {
                best_prev = prev_d[prev_j];
            }
            curr_m[j] = if best_prev <= NEG_INF / 2 {
                NEG_INF
            } else {
                best_prev + s
            };

            let open_i = prev_m[j] - gap_open;
            let ext_i = prev_i[j] - gap_extend;
            curr_i[j] = open_i.max(ext_i);
        }

        // D-state pass + cyclic wrap-around relaxation (j = m-1 -> 0).
        curr_d[0] = curr_m[m - 1] - gap_open;
        for j in 1..m {
            let open_d = curr_m[j - 1] - gap_open;
            let ext_d = curr_d[j - 1] - gap_extend;
            curr_d[j] = open_d.max(ext_d);
        }
        if m > 1 {
            for _pass in 0..m {
                let mut changed = false;
                for j in 0..m {
                    let prev_j = if j == 0 { m - 1 } else { j - 1 };
                    let cand = (curr_m[prev_j] - gap_open).max(curr_d[prev_j] - gap_extend);
                    if cand > curr_d[j] {
                        curr_d[j] = cand;
                        changed = true;
                    }
                }
                if !changed {
                    break;
                }
            }
        }

        let mut best_s = NEG_INF;
        let mut best_j = 0usize;
        let mut best_st = 0u8;
        for j in 0..m {
            if curr_m[j] > best_s {
                best_s = curr_m[j];
                best_j = j;
                best_st = 0;
            }
        }
        for j in 0..m {
            if curr_i[j] > best_s {
                best_s = curr_i[j];
                best_j = j;
                best_st = 1;
            }
        }
        for j in 0..m {
            if curr_d[j] > best_s {
                best_s = curr_d[j];
                best_j = j;
                best_st = 2;
            }
        }
        (best_s, best_j, best_st)
    } else {
        let w = band_half_width.unwrap();
        let width = 2 * w + 1;
        let start_j = (center_j + m - (w % m)) % m;

        // Clear band slots cleanly in O(m) L1 cache (m <= few thousand).
        curr_m.fill(NEG_INF);
        curr_i.fill(NEG_INF);
        curr_d.fill(NEG_INF);

        for step in 0..width {
            let j = (start_j + step) % m;
            let prev_j = if j == 0 { m - 1 } else { j - 1 };
            let s = base_score(si, motif[j], params);

            let best_prev = prev_m[prev_j].max(prev_i[prev_j]).max(prev_d[prev_j]);
            curr_m[j] = if best_prev <= NEG_INF / 2 {
                NEG_INF
            } else {
                best_prev + s
            };
            curr_i[j] = (prev_m[j] - gap_open).max(prev_i[j] - gap_extend);

            if step > 0 {
                let open_d = curr_m[prev_j] - gap_open;
                let ext_d = curr_d[prev_j] - gap_extend;
                curr_d[j] = open_d.max(ext_d);
            }
        }

        let mut best_s = NEG_INF;
        let mut best_j = start_j;
        let mut best_st = 0u8;
        for step in 0..width {
            let j = (start_j + step) % m;
            if curr_m[j] > best_s {
                best_s = curr_m[j];
                best_j = j;
                best_st = 0;
            }
            if curr_i[j] > best_s {
                best_s = curr_i[j];
                best_j = j;
                best_st = 1;
            }
            if curr_d[j] > best_s {
                best_s = curr_d[j];
                best_j = j;
                best_st = 2;
            }
        }
        (best_s, best_j, best_st)
    }
}

/// Choose adaptive narrow band half-width as a function of motif length.
#[inline]
pub fn adaptive_band_width(m: usize) -> Option<usize> {
    if m <= 64 {
        None // Full matrix already fits in <1 KB L1 cache.
    } else {
        let w = ((0.15_f64 * (m as f64)).ceil() as usize + 16).max(32);
        if 2 * w + 1 >= m {
            None
        } else {
            Some(w)
        }
    }
}

/// 2-row O(m)-memory cyclic forward DP scoring.
/// Band center tracks `prev_argmax_j + 1` dynamically so arbitrary indel drift is followed!
pub fn cyclic_dp_forward_2row(
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    band_half_width: Option<usize>,
) -> ForwardScore {
    let n = seq.len();
    let m = motif.len();
    if n == 0 || m == 0 {
        return ForwardScore {
            score: 0,
            end_j: 0,
            end_state: 0,
        };
    }

    let (go, ge) = compute_scaled_gaps(seq, params);
    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    // If banded, first row needs full scan to seed the true starting phase,
    // or if `band_half_width` is used we let row 0 search full [0..m) so phase is unconstrained!
    let mut best_s = 0i32;
    let mut best_j = 0usize;
    let mut best_st = 0u8;

    for i in 0..n {
        let bw = if i == 0 { None } else { band_half_width };
        let center = (best_j + 1) % m;
        let (rs, rj, rst) = step_dp_row(
            seq[i],
            go[i],
            ge[i],
            motif,
            params,
            &prev_m,
            &prev_i,
            &prev_d,
            &mut curr_m,
            &mut curr_i,
            &mut curr_d,
            center,
            bw,
        );
        best_s = rs;
        best_j = rj;
        best_st = rst;
        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    ForwardScore {
        score: best_s,
        end_j: best_j,
        end_state: best_st,
    }
}

/// Extend a confirmed repeat region outward (from `0..seq.len()`, where `0..confirmed_end`
/// is the already-confirmed anchor) using 2-row cyclic DP with X-drop & stagnation guard.
/// Never shrinks below `confirmed_end`.
pub fn extend_border_xdrop(
    seq: &[i8],
    motif: &[i8],
    confirmed_end: usize,
    params: &ScoringParams,
    x_drop: i32,
    max_stagnant: usize,
    band_half_width: Option<usize>,
) -> ExtendResult {
    let n = seq.len();
    let m = motif.len();
    if n == 0 || m == 0 {
        return ExtendResult {
            extend_len: 0,
            peak_score: 0,
            anchor_score: 0,
            min_score_after_anchor: 0,
        };
    }
    let anchor_end = confirmed_end.min(n);

    let (go, ge) = compute_scaled_gaps(seq, params);
    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    let mut row_best_j = 0usize;
    let mut anchor_score = 0i32;
    let mut peak_score = NEG_INF;
    let mut peak_pos = anchor_end;
    let mut min_after = i32::MAX;

    for i in 0..n {
        let bw = if i == 0 { None } else { band_half_width };
        let center = (row_best_j + 1) % m;
        let (rs, rj, _) = step_dp_row(
            seq[i],
            go[i],
            ge[i],
            motif,
            params,
            &prev_m,
            &prev_i,
            &prev_d,
            &mut curr_m,
            &mut curr_i,
            &mut curr_d,
            center,
            bw,
        );
        row_best_j = rj;
        let pos_1based = i + 1;

        if pos_1based == anchor_end {
            anchor_score = rs;
            peak_score = rs;
            peak_pos = anchor_end;
            min_after = rs;
        } else if pos_1based > anchor_end {
            if rs < min_after {
                min_after = rs;
            }
            if rs > peak_score {
                peak_score = rs;
                peak_pos = pos_1based;
            } else if peak_score - rs > x_drop || (pos_1based - peak_pos) > max_stagnant {
                break;
            }
        }

        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    if anchor_end == 0 {
        // Fallback if caller passed confirmed_end == 0: track global peak.
        peak_score = peak_score.max(0);
    }
    if min_after == i32::MAX {
        min_after = anchor_score;
    }

    ExtendResult {
        extend_len: peak_pos,
        peak_score,
        anchor_score,
        min_score_after_anchor: min_after,
    }
}

/// Refine a candidate motif by running `iters` rounds of cyclic DP traceback
/// on a representative window of `seq` (typically with relaxed scoring `+2/-2/-3`),
/// preserving exact I/D traceback states, ignoring 'N' bases, recovering majority
/// insertions, and folding internal periodicity.
pub fn refine_motif_cyclic(
    seq: &[i8],
    init_motif: &[i8],
    params: &ScoringParams,
    iters: usize,
) -> Vec<i8> {
    if seq.is_empty() || init_motif.is_empty() {
        return init_motif.to_vec();
    }

    let mut motif = init_motif.to_vec();
    // Use a contiguous representative prefix up to max(4000, 20 * m) if sequence is huge.
    let sample_cap = (20 * motif.len()).max(4000);
    let sample_seq = if seq.len() > sample_cap {
        &seq[..sample_cap]
    } else {
        seq
    };
    let n = sample_seq.len();
    let (go, ge) = compute_scaled_gaps(sample_seq, params);

    for _iter in 0..iters.max(1) {
        let m = motif.len();
        if m == 0 {
            break;
        }

        let mut prev_m = vec![0i32; m];
        let mut prev_i = vec![NEG_INF; m];
        let mut prev_d = vec![NEG_INF; m];
        let mut curr_m = vec![NEG_INF; m];
        let mut curr_i = vec![NEG_INF; m];
        let mut curr_d = vec![NEG_INF; m];

        let mut trace_m = vec![0u8; n * m];
        let mut trace_i = vec![0u8; n * m];
        let mut trace_d = vec![0u8; n * m];

        let mut best_j = 0usize;
        let mut best_st = 0u8;

        for i in 0..n {
            let si = sample_seq[i];
            let gap_open = go[i];
            let gap_extend = ge[i];
            let row_off = i * m;

            for j in 0..m {
                let prev_j = if j == 0 { m - 1 } else { j - 1 };
                let s = base_score(si, motif[j], params);

                let mut bp = prev_m[prev_j];
                let mut bst = 0u8;
                if prev_i[prev_j] > bp {
                    bp = prev_i[prev_j];
                    bst = 1;
                }
                if prev_d[prev_j] > bp {
                    bp = prev_d[prev_j];
                    bst = 2;
                }
                curr_m[j] = bp + s;
                trace_m[row_off + j] = bst;

                let open_i = prev_m[j] - gap_open;
                let ext_i = prev_i[j] - gap_extend;
                if open_i > ext_i {
                    curr_i[j] = open_i;
                    trace_i[row_off + j] = 0;
                } else {
                    curr_i[j] = ext_i;
                    trace_i[row_off + j] = 1;
                }
            }

            curr_d[0] = curr_m[m - 1] - gap_open;
            trace_d[row_off] = 0;
            for j in 1..m {
                let open_d = curr_m[j - 1] - gap_open;
                let ext_d = curr_d[j - 1] - gap_extend;
                if open_d > ext_d {
                    curr_d[j] = open_d;
                    trace_d[row_off + j] = 0;
                } else {
                    curr_d[j] = ext_d;
                    trace_d[row_off + j] = 2;
                }
            }
            if m > 1 {
                for _pass in 0..m {
                    let mut changed = false;
                    for j in 0..m {
                        let prev_j = if j == 0 { m - 1 } else { j - 1 };
                        let open_d = curr_m[prev_j] - gap_open;
                        let ext_d = curr_d[prev_j] - gap_extend;
                        let (cand, st) = if open_d > ext_d {
                            (open_d, 0u8)
                        } else {
                            (ext_d, 2u8)
                        };
                        if cand > curr_d[j] {
                            curr_d[j] = cand;
                            trace_d[row_off + j] = st;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }

            if i + 1 == n {
                let mut best_s = NEG_INF;
                for j in 0..m {
                    if curr_m[j] > best_s {
                        best_s = curr_m[j];
                        best_j = j;
                        best_st = 0;
                    }
                }
                for j in 0..m {
                    if curr_i[j] > best_s {
                        best_s = curr_i[j];
                        best_j = j;
                        best_st = 1;
                    }
                }
                for j in 0..m {
                    if curr_d[j] > best_s {
                        best_s = curr_d[j];
                        best_j = j;
                        best_st = 2;
                    }
                }
            }

            std::mem::swap(&mut prev_m, &mut curr_m);
            std::mem::swap(&mut prev_i, &mut curr_i);
            std::mem::swap(&mut prev_d, &mut curr_d);
        }

        // Exact state-preserving traceback collecting base counts per column j
        // and insertion base counts right after column j.
        let mut profile = vec![[0i32; 5]; m]; // [A, C, G, T, D]
        let mut ins_counts = vec![[0i32; 4]; m]; // insertions observed while at motif column j
        let mut i = n;
        let mut j = best_j;
        let mut st = best_st;

        while i > 0 {
            let row_off = (i - 1) * m;
            if st == 0 {
                let b = sample_seq[i - 1];
                if (0..=3).contains(&b) {
                    profile[j][b as usize] += 1;
                }
                let prev_st = trace_m[row_off + j];
                i -= 1;
                j = if j == 0 { m - 1 } else { j - 1 };
                st = prev_st;
            } else if st == 1 {
                let b = sample_seq[i - 1];
                if (0..=3).contains(&b) {
                    ins_counts[j][b as usize] += 1;
                }
                let prev_st = trace_i[row_off + j];
                i -= 1;
                st = prev_st;
            } else {
                profile[j][4] += 1;
                let prev_st = trace_d[row_off + j];
                j = if j == 0 { m - 1 } else { j - 1 };
                st = prev_st;
            }
        }

        let mut next_motif = Vec::with_capacity(m + 8);
        for col in 0..m {
            let counts = profile[col];
            let mut best_base = 0usize;
            let mut best_cnt = counts[0];
            for b in 1..5 {
                if counts[b] > best_cnt {
                    best_cnt = counts[b];
                    best_base = b;
                }
            }
            if best_base < 4 && best_cnt > 0 {
                next_motif.push(best_base as i8);
            } else if best_base == 4 {
                // Majority deletion: drop column unless all counts are 0.
                let sum_acgt: i32 = counts[..4].iter().sum();
                if sum_acgt == 0 && counts[4] == 0 {
                    next_motif.push(motif[col]);
                }
            } else {
                next_motif.push(motif[col]);
            }

            // Recover consensus insertions that appear in >50% of aligned copies at `col`.
            let col_total: i32 = counts.iter().sum();
            if col_total >= 2 {
                let ins_total: i32 = ins_counts[col].iter().sum();
                if ins_total * 2 > col_total {
                    let mut best_ins = 0usize;
                    for b in 1..4 {
                        if ins_counts[col][b] > ins_counts[col][best_ins] {
                            best_ins = b;
                        }
                    }
                    next_motif.push(best_ins as i8);
                }
            }
        }

        if next_motif.is_empty() {
            break;
        }
        let (periodic, period) = is_periodic_seq(&next_motif);
        if periodic && period > 0 {
            next_motif.truncate(period);
        }
        if next_motif == motif {
            break;
        }
        motif = next_motif;
    }

    motif
}

/// Linear-space checkpointed cyclic DP alignment + exact traceback + native CIGAR & metrics.
/// Uses O(n * m / block_size + block_size * m) RAM and 0 bytes of disk!
pub fn cyclic_dp_align_checkpointed(
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    block_size: usize,
) -> AlignmentResult {
    let n = seq.len();
    let m = motif.len();
    if n == 0 || m == 0 {
        return AlignmentResult {
            score: 0,
            start_j: 0,
            ops: Vec::new(),
            cigar: String::new(),
            copy_number: 0.0,
            pct_matches: 0,
            pct_indels: 0,
        };
    }
    let bsize = block_size.max(1);
    let (go, ge) = compute_scaled_gaps(seq, params);

    // 1. Forward 2-row pass storing only checkpoints at i = 0, bsize, 2*bsize, ...
    let num_blocks = (n + bsize - 1) / bsize;
    let mut ckpt_m: Vec<Vec<i32>> = Vec::with_capacity(num_blocks);
    let mut ckpt_i: Vec<Vec<i32>> = Vec::with_capacity(num_blocks);
    let mut ckpt_d: Vec<Vec<i32>> = Vec::with_capacity(num_blocks);

    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    let mut best_s = 0i32;
    let mut best_j = 0usize;
    let mut best_st = 0u8;

    for i in 0..n {
        if i % bsize == 0 {
            ckpt_m.push(prev_m.clone());
            ckpt_i.push(prev_i.clone());
            ckpt_d.push(prev_d.clone());
        }
        let (rs, rj, rst) = step_dp_row(
            seq[i],
            go[i],
            ge[i],
            motif,
            params,
            &prev_m,
            &prev_i,
            &prev_d,
            &mut curr_m,
            &mut curr_i,
            &mut curr_d,
            0,
            None,
        );
        best_s = rs;
        best_j = rj;
        best_st = rst;
        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    // 2. Backward block-by-block recomputation + exact chained traceback.
    let mut ops_rev: Vec<u8> = Vec::with_capacity(n + n / m + 16);
    let mut cur_j = best_j;
    let mut cur_st = best_st;

    let max_blen = bsize.min(n);
    let mut trace_m = vec![0u8; max_blen * m];
    let mut trace_i = vec![0u8; max_blen * m];
    let mut trace_d = vec![0u8; max_blen * m];

    for blk in (0..num_blocks).rev() {
        let row_start = blk * bsize;
        let row_end = ((blk + 1) * bsize).min(n);
        let blen = row_end - row_start;

        prev_m.copy_from_slice(&ckpt_m[blk]);
        prev_i.copy_from_slice(&ckpt_i[blk]);
        prev_d.copy_from_slice(&ckpt_d[blk]);

        for li in 0..blen {
            let gi = row_start + li;
            let si = seq[gi];
            let gap_open = go[gi];
            let gap_extend = ge[gi];
            let off = li * m;

            for j in 0..m {
                let prev_j = if j == 0 { m - 1 } else { j - 1 };
                let s = base_score(si, motif[j], params);

                let mut bp = prev_m[prev_j];
                let mut bst = 0u8;
                if prev_i[prev_j] > bp {
                    bp = prev_i[prev_j];
                    bst = 1;
                }
                if prev_d[prev_j] > bp {
                    bp = prev_d[prev_j];
                    bst = 2;
                }
                curr_m[j] = if bp <= NEG_INF / 2 { NEG_INF } else { bp + s };
                trace_m[off + j] = bst;

                let open_i = prev_m[j] - gap_open;
                let ext_i = prev_i[j] - gap_extend;
                if open_i > ext_i {
                    curr_i[j] = open_i;
                    trace_i[off + j] = 0;
                } else {
                    curr_i[j] = ext_i;
                    trace_i[off + j] = 1;
                }
            }

            curr_d[0] = curr_m[m - 1] - gap_open;
            trace_d[off] = 0;
            for j in 1..m {
                let open_d = curr_m[j - 1] - gap_open;
                let ext_d = curr_d[j - 1] - gap_extend;
                if open_d > ext_d {
                    curr_d[j] = open_d;
                    trace_d[off + j] = 0;
                } else {
                    curr_d[j] = ext_d;
                    trace_d[off + j] = 2;
                }
            }
            if m > 1 {
                for _pass in 0..m {
                    let mut changed = false;
                    for j in 0..m {
                        let prev_j = if j == 0 { m - 1 } else { j - 1 };
                        let open_d = curr_m[prev_j] - gap_open;
                        let ext_d = curr_d[prev_j] - gap_extend;
                        let (cand, st) = if open_d > ext_d {
                            (open_d, 0u8)
                        } else {
                            (ext_d, 2u8)
                        };
                        if cand > curr_d[j] {
                            curr_d[j] = cand;
                            trace_d[off + j] = st;
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }

            std::mem::swap(&mut prev_m, &mut curr_m);
            std::mem::swap(&mut prev_i, &mut curr_i);
            std::mem::swap(&mut prev_d, &mut curr_d);
        }

        // Trace backward through this block from li = blen down to 0,
        // propagating (cur_j, cur_st) seamlessly into the previous block!
        let mut li = blen;
        while li > 0 {
            let off = (li - 1) * m;
            let gi = row_start + li - 1;
            if cur_st == 0 {
                let prev_st = trace_m[off + cur_j];
                let op = if seq[gi] >= 0 && motif[cur_j] >= 0 && seq[gi] == motif[cur_j] {
                    b'='
                } else {
                    b'X'
                };
                ops_rev.push(op);
                li -= 1;
                cur_j = if cur_j == 0 { m - 1 } else { cur_j - 1 };
                cur_st = prev_st;
            } else if cur_st == 1 {
                let prev_st = trace_i[off + cur_j];
                ops_rev.push(b'I');
                li -= 1;
                cur_st = prev_st;
            } else {
                let prev_st = trace_d[off + cur_j];
                ops_rev.push(b'D');
                cur_j = if cur_j == 0 { m - 1 } else { cur_j - 1 };
                cur_st = prev_st;
            }
        }
    }

    ops_rev.reverse();
    let start_j = (cur_j + 1) % m;
    let cigar = ops_to_cigar(&ops_rev, m);
    let copy_number = compute_copy_number_from_ops(&ops_rev, m);
    let (pct_matches, pct_indels) = compute_alignment_metrics(&ops_rev, n);

    AlignmentResult {
        score: best_s,
        start_j,
        ops: ops_rev,
        cigar,
        copy_number,
        pct_matches,
        pct_indels,
    }
}

/// Convert atomic ops (`=`, `X`, `I`, `D`) into VAMPIRE cyclic CIGAR string with `/` copy separators.
pub fn ops_to_cigar(ops: &[u8], m: usize) -> String {
    use std::fmt::Write;
    let mut cigar = String::with_capacity(ops.len() / 2 + 16);
    let mut last_op: Option<u8> = None;
    let mut cur_pos: usize = 0;
    let mut count: usize = 0;

    for &op in ops {
        match last_op {
            None => {
                last_op = Some(op);
                if op != b'I' {
                    cur_pos += 1;
                }
                count = 1;
            }
            Some(prev) if prev == op => {
                count += 1;
                if op != b'I' {
                    cur_pos += 1;
                }
            }
            Some(prev) => {
                let _ = write!(cigar, "{}{}", count, prev as char);
                last_op = Some(op);
                count = 1;
                if op != b'I' {
                    cur_pos += 1;
                }
            }
        }
        if m > 0 && cur_pos == m {
            let prev = last_op.unwrap();
            let _ = write!(cigar, "{}{}/", count, prev as char);
            last_op = None;
            cur_pos = 0;
            count = 0;
        }
    }
    if let Some(prev) = last_op {
        let _ = write!(cigar, "{}{}", count, prev as char);
    }
    cigar
}

/// Compute copy number directly from ops (identical to parsing `get_copy_number(cigar, m)`).
pub fn compute_copy_number_from_ops(ops: &[u8], m: usize) -> f64 {
    if m == 0 {
        return 0.0;
    }
    let mut complete: usize = 0;
    let mut cur_pos: usize = 0;
    for &op in ops {
        if op != b'I' {
            cur_pos += 1;
            if cur_pos == m {
                complete += 1;
                cur_pos = 0;
            }
        }
    }
    let cn = (complete as f64) + (cur_pos as f64) / (m as f64);
    (cn * 10.0).round() / 10.0
}

/// Compute integer match% and indel% matching `_stats_cigar.py:calculate_alignment_metrics`.
pub fn compute_alignment_metrics(ops: &[u8], seq_len: usize) -> (i32, i32) {
    if seq_len == 0 {
        return (0, 0);
    }
    let mut matches = 0usize;
    let mut indels = 0usize;
    for &op in ops {
        if op == b'=' {
            matches += 1;
        } else if op == b'I' || op == b'D' {
            indels += 1;
        }
    }
    let pm = ((matches as f64) / (seq_len as f64) * 100.0) as i32;
    let pi = ((indels as f64) / (seq_len as f64) * 100.0) as i32;
    (pm, pi)
}

/// Compute ACGT percentages (exact Hamilton largest-remainder rounding summing to 100)
/// and base-2 Shannon entropy rounded to 2 decimals.
pub fn compute_nt_composition_and_entropy(encoded: &[i8]) -> ([i32; 4], f64) {
    let n = encoded.len();
    if n == 0 {
        return ([0, 0, 0, 0], 0.0);
    }
    let mut counts = [0usize; 5]; // A, C, G, T, N/other
    for &b in encoded {
        if (0..=3).contains(&b) {
            counts[b as usize] += 1;
        } else {
            counts[4] += 1;
        }
    }
    let nf = n as f64;
    let mut entropy = 0.0_f64;
    for &c in &counts {
        if c > 0 {
            let p = (c as f64) / nf;
            entropy -= p * p.log2();
        }
    }

    let valid_n = counts[..4].iter().sum::<usize>();
    if valid_n == 0 {
        return ([0, 0, 0, 0], (entropy * 100.0).round() / 100.0);
    }
    let mut raw = [0.0_f64; 4];
    let mut floored = [0i32; 4];
    let mut frac = [(0usize, 0.0_f64); 4];
    let mut sum_floor = 0i32;
    for idx in 0..4 {
        raw[idx] = (counts[idx] as f64) / nf * 100.0;
        let fl = raw[idx].floor();
        floored[idx] = fl as i32;
        sum_floor += floored[idx];
        frac[idx] = (idx, raw[idx] - fl);
    }
    frac.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
    let remain = (100 - sum_floor).max(0) as usize;
    for &(idx, _) in frac.iter().take(remain.min(4)) {
        floored[idx] += 1;
    }

    (floored, (entropy * 100.0).round() / 100.0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::seq::encode_seq_bytes;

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

    fn simulate_tr(motif: &[i8], copies: usize, mr: f64, seed: u64) -> Vec<i8> {
        let mut rng = Rng(seed);
        let mut out = Vec::with_capacity(motif.len() * copies);
        for _ in 0..copies {
            for &b in motif {
                let r = rng.f64();
                if r < mr * 0.7 {
                    // SNP
                    let alt = ((b as u32 + 1 + (rng.next_u32() % 3)) % 4) as i8;
                    out.push(alt);
                } else if r < mr * 0.85 {
                    // 1-bp insertion + base
                    out.push((rng.next_u32() % 4) as i8);
                    out.push(b);
                } else if r < mr {
                    // 1-bp deletion
                } else {
                    out.push(b);
                }
            }
        }
        out
    }

    #[test]
    fn test_checkpointed_matches_full_bit_for_bit() {
        let motif = encode_seq_bytes(b"ACGTTGCATGCAATG");
        let seq = simulate_tr(&motif, 25, 0.15, 1234567);
        let params = ScoringParams::scan_default();

        let fwd = cyclic_dp_forward_2row(&seq, &motif, &params, None);
        let full = cyclic_dp_align_checkpointed(&seq, &motif, &params, seq.len() + 10);
        let ckpt = cyclic_dp_align_checkpointed(&seq, &motif, &params, 37);

        assert_eq!(fwd.score, full.score);
        assert_eq!(full.score, ckpt.score);
        assert_eq!(full.start_j, ckpt.start_j);
        assert_eq!(full.ops, ckpt.ops);
        assert_eq!(full.cigar, ckpt.cigar);
        assert_eq!(full.copy_number, ckpt.copy_number);
    }

    #[test]
    fn test_wrap_around_deletion_across_motif_boundary() {
        // Motif ends with A, starts with C: deleting both boundary bases must wrap cleanly.
        let motif = encode_seq_bytes(b"CGGTAA");
        // Sequence has "GGTA" twice (missing boundary A and C across wrap!)
        let seq = encode_seq_bytes(b"GGTAGGTA");
        let params = ScoringParams::scan_default();
        let res = cyclic_dp_align_checkpointed(&seq, &motif, &params, 3);
        // Should align 8 matches (=) and 2 deletions (A at end of copy1, C at start of copy2) -> 8*2 - 2*7? wait open+extend = 7+7=14: 16 - 14 = 2.
        assert!(res.ops.contains(&b'D'), "expected wrap deletion in {:?}", res.cigar);
        assert_eq!(res.score, 2);
    }

    #[test]
    fn test_n_base_never_rewarded_or_counted_as_deletion() {
        let motif = encode_seq_bytes(b"ACGTA");
        let seq_n = encode_seq_bytes(b"NNNNN");
        let params = ScoringParams::scan_default();
        let fwd = cyclic_dp_forward_2row(&seq_n, &motif, &params, None);
        assert_eq!(fwd.score, -5 * params.mismatch_penalty);

        // Even if motif somehow had -1, N==N must not earn match_score
        let bad_motif = vec![-1i8; 5];
        let fwd_bad = cyclic_dp_forward_2row(&seq_n, &bad_motif, &params, None);
        assert_eq!(fwd_bad.score, -5 * params.mismatch_penalty);

        // Refine ignores 'N' bases and preserves ACGT consensus
        let seq_with_n = encode_seq_bytes(b"ACGTANNNNNACGTAACGTA");
        let refined = refine_motif_cyclic(&seq_with_n, &motif, &ScoringParams::relaxed_refine(), 2);
        assert_eq!(refined, motif);
    }

    #[test]
    fn test_refine_flips_20pct_mutated_200bp_satellite_positive() {
        let mut rng = Rng(999111);
        let true_motif: Vec<i8> = (0..200).map(|_| (rng.next_u32() % 4) as i8).collect();
        let array = simulate_tr(&true_motif, 20, 0.20, 777333);

        // Extract a single mutated copy as initial unrefined seed (simulates single-copy trap!).
        let single_copy = &array[..200];
        let strict = ScoringParams::scan_default();
        let score_unrefined = cyclic_dp_forward_2row(&array, single_copy, &strict, None).score;

        let refined = refine_motif_cyclic(&array, single_copy, &ScoringParams::relaxed_refine(), 2);
        let score_refined = cyclic_dp_forward_2row(&array, &refined, &strict, None).score;

        assert!(
            score_unrefined < 0,
            "expected unrefined 20%-mutated single copy to score negative under +2/-7/-7, got {}",
            score_unrefined
        );
        assert!(
            score_refined > 1000,
            "expected refined consensus to flip strongly positive, got {} (refined len={})",
            score_refined,
            refined.len()
        );
    }

    #[test]
    fn test_extend_border_xdrop_stops_at_te_insertion() {
        let mut rng = Rng(424242);
        let motif: Vec<i8> = (0..60).map(|_| (rng.next_u32() % 4) as i8).collect();
        let tr1 = simulate_tr(&motif, 20, 0.12, 111222);
        let te: Vec<i8> = (0..400).map(|_| (rng.next_u32() % 4) as i8).collect();
        let tr2 = simulate_tr(&motif, 20, 0.12, 333444);

        let mut combined = Vec::new();
        let anchor_end = tr1.len() / 2;
        combined.extend_from_slice(&tr1);
        let tr1_len = tr1.len();
        combined.extend_from_slice(&te);
        combined.extend_from_slice(&tr2);

        let strict = ScoringParams::scan_default();
        let ext = extend_border_xdrop(&combined, &motif, anchor_end, &strict, 120, 50, None);
        assert!(
            ext.extend_len >= tr1_len - 10 && ext.extend_len <= tr1_len + 20,
            "expected X-drop to extend through tr1 (~{}) and stop before TE, got {}",
            tr1_len,
            ext.extend_len
        );
    }

    #[test]
    fn test_cigar_and_nt_composition() {
        let ops = b"===X=II=====";
        let cigar = ops_to_cigar(ops, 5);
        assert_eq!(cigar, "3=1X1=/2I5=/");
        let cn = compute_copy_number_from_ops(ops, 5);
        assert!((cn - 2.0).abs() < 1e-9);
        let enc = encode_seq_bytes(b"AAACCCGGGTTT");
        let (comp, ent) = compute_nt_composition_and_entropy(&enc);
        assert_eq!(comp.iter().sum::<i32>(), 100);
        assert_eq!(comp, [25, 25, 25, 25]);
        assert!((ent - 2.0).abs() < 1e-6);
    }
}
