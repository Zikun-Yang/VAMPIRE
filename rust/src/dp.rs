//! Cyclic roll-motif dynamic programming kernels, consensus refinement,
//! X-drop border extension, linear-space checkpointed traceback, and CIGAR/metric helpers.

use crate::seq::is_periodic_seq;

pub(crate) const NEG_INF: i32 = -1_000_000_000;
const BAND_WARMUP_ROWS: usize = 24;
const MAX_UNBANDED_LOCK_ROWS: usize = 160;
pub const ROW_UNBANDED_FLAG: u16 = 0x8000;
pub const ROW_CENTER_MASK: u16 = 0x7FFF;

/// Pure-integer scoring-scale-invariant `(lock_gain, unlock_drop)` thresholds
/// for reversible dynamic band locking (`Unlocked <-> Locked`).
#[inline]
pub fn band_lock_thresholds(params: &ScoringParams) -> (i32, i32) {
    let ms = params.match_score.max(1);
    let mm = params.mismatch_penalty.max(1);
    let ge = params.gap_extend_penalty.max(1);
    let lock_gain = 10 * ms;
    let d_null_x4 = (3 * mm - ms).min(4 * ge).max(2 * ms);
    let unlock_drop = (5 * d_null_x4).max(lock_gain);
    (lock_gain, unlock_drop)
}

#[derive(Clone, Copy, Debug)]
struct BandLockState {
    band_enabled: bool,
    locked: bool,
    cur_s: i32,
    min_s: i32,
    band_peak_s: i32,
    unlocked_rows: usize,
    lock_gain: i32,
    unlock_drop: i32,
}

impl BandLockState {
    #[inline]
    fn new(m: usize, band_half_width: Option<usize>, params: &ScoringParams) -> Self {
        let band_enabled = band_half_width.is_some_and(|w| w > 0 && 2 * w + 1 < m);
        let (lock_gain, unlock_drop) = band_lock_thresholds(params);
        Self {
            band_enabled,
            locked: !band_enabled,
            cur_s: 0,
            min_s: 0,
            band_peak_s: 0,
            unlocked_rows: 0,
            lock_gain,
            unlock_drop,
        }
    }

    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn from_resume(
        m: usize,
        band_half_width: Option<usize>,
        params: &ScoringParams,
        locked: bool,
        cur_s: i32,
        min_s: i32,
        band_peak_s: i32,
        unlocked_rows: usize,
    ) -> Self {
        let band_enabled = band_half_width.is_some_and(|w| w > 0 && 2 * w + 1 < m);
        let (lock_gain, unlock_drop) = band_lock_thresholds(params);
        Self {
            band_enabled,
            locked: if band_enabled { locked } else { true },
            cur_s,
            min_s,
            band_peak_s,
            unlocked_rows,
            lock_gain,
            unlock_drop,
        }
    }

    #[inline]
    fn before_row(&mut self, band_half_width: Option<usize>) -> Option<usize> {
        if !self.locked
            && self.band_enabled
            && self.unlocked_rows >= BAND_WARMUP_ROWS
            && (self.cur_s.saturating_sub(self.min_s) >= self.lock_gain
                || self.unlocked_rows >= MAX_UNBANDED_LOCK_ROWS)
        {
            self.locked = true;
            self.band_peak_s = self.cur_s;
        }
        if self.band_enabled && self.locked {
            band_half_width
        } else {
            None
        }
    }

    #[inline]
    fn after_row(&mut self, rs: i32) {
        self.cur_s = rs;
        if self.locked {
            if rs > self.band_peak_s {
                self.band_peak_s = rs;
            } else if self.band_enabled
                && ((self.band_peak_s as i64) - (rs as i64)) >= (self.unlock_drop as i64)
            {
                self.locked = false;
                self.min_s = rs;
                self.unlocked_rows = 0;
            }
        } else {
            self.unlocked_rows += 1;
            if rs < self.min_s {
                self.min_s = rs;
            }
        }
    }
}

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

/// Compute homopolymer-scaled `(gap_open, gap_extend)` for a single sequence position
/// given the homopolymer `run_len` ending at that position.
#[inline]
pub(crate) fn scaled_gap_at(run_len: i32, params: &ScoringParams) -> (i32, i32) {
    let raw_scale = 1.0_f32 / (1.0_f32 + params.homopolymer_alpha * ((run_len - 1) as f32));
    let scale = raw_scale.max(params.homopolymer_min_scale);
    (
        ((params.gap_open_penalty as f32) * scale) as i32,
        ((params.gap_extend_penalty as f32) * scale) as i32,
    )
}

/// Precompute homopolymer run-length scaled gap penalties per sequence position.
#[inline]
pub(crate) fn compute_scaled_gaps(seq: &[i8], params: &ScoringParams) -> (Vec<i32>, Vec<i32>) {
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
        let (o, e) = scaled_gap_at(run_len, params);
        go.push(o);
        ge.push(e);
    }
    (go, ge)
}

#[inline]
pub(crate) fn base_score(si: i8, mj: i8, params: &ScoringParams) -> i32 {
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
            if gap_extend > 0 && gap_open >= gap_extend {
                let mut wrap_val = curr_d[m - 1] - gap_extend;
                for d_cell in curr_d.iter_mut() {
                    if wrap_val > *d_cell {
                        *d_cell = wrap_val;
                        wrap_val -= gap_extend;
                    } else {
                        break;
                    }
                }
            } else {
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
        let start_j = if center_j >= w {
            center_j - w
        } else {
            center_j + m - w
        };

        // Clear band slots cleanly in O(m) L1 cache (m <= few thousand).
        curr_m.fill(NEG_INF);
        curr_i.fill(NEG_INF);
        curr_d.fill(NEG_INF);

        let mut j = start_j;
        let mut prev_j = if j == 0 { m - 1 } else { j - 1 };
        let mut best_s = NEG_INF;
        let mut best_j = start_j;
        let mut best_st = 0u8;

        for step in 0..width {
            let s = base_score(si, motif[j], params);

            let best_prev = prev_m[prev_j].max(prev_i[prev_j]).max(prev_d[prev_j]);
            let cm = if best_prev <= NEG_INF / 2 {
                NEG_INF
            } else {
                best_prev + s
            };
            let ci = (prev_m[j] - gap_open).max(prev_i[j] - gap_extend);
            let cd = if step > 0 {
                (curr_m[prev_j] - gap_open).max(curr_d[prev_j] - gap_extend)
            } else {
                NEG_INF
            };

            curr_m[j] = cm;
            curr_i[j] = ci;
            curr_d[j] = cd;

            if cm > best_s {
                best_s = cm;
                best_j = j;
                best_st = 0;
            }
            if ci > best_s {
                best_s = ci;
                best_j = j;
                best_st = 1;
            }
            if cd > best_s {
                best_s = cd;
                best_j = j;
                best_st = 2;
            }

            prev_j = j;
            j += 1;
            if j == m {
                j = 0;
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
        let w = ((0.06_f64 * (m as f64)).ceil() as usize + 16).clamp(24, 52);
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

    // Stay unbanded until row >= BAND_WARMUP_ROWS AND score rises >= 20 above its
    // prefix minimum (or MAX_UNBANDED_LOCK_ROWS is reached), so a random/divergent
    // prefix cannot prematurely lock the narrow band onto a false phase.
    let mut best_s = 0i32;
    let mut band_state = BandLockState::new(m, band_half_width, params);
    let mut best_j = 0usize;
    let mut best_st = 0u8;

    for i in 0..n {
        let bw = band_state.before_row(band_half_width);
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
        band_state.after_row(rs);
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

    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    let mut row_best_j = 0usize;
    let mut band_state = BandLockState::new(m, band_half_width, params);
    let mut anchor_score = 0i32;
    let mut peak_score = NEG_INF;
    let mut peak_pos = anchor_end;
    let mut min_after = i32::MAX;
    let mut run_len = 1i32;

    for i in 0..n {
        let si = seq[i];
        if i > 0 && si == seq[i - 1] && si >= 0 {
            run_len += 1;
        } else {
            run_len = 1;
        }
        let (go_i, ge_i) = scaled_gap_at(run_len, params);
        let bw = band_state.before_row(band_half_width);
        let center = (row_best_j + 1) % m;
        let (rs, rj, _) = step_dp_row(
            si,
            go_i,
            ge_i,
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
        band_state.after_row(rs);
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

/// Zero-allocation reverse X-drop extension directly on `&encoded[..end_pos_excl]`
/// reading backward from `end_pos_excl - 1` down toward `0`, matching `extend_border_xdrop`
/// on a reversed slice bit-for-bit without copying or chunk-doubling.
#[allow(clippy::too_many_arguments)]
pub fn extend_border_xdrop_rev(
    encoded: &[i8],
    end_pos_excl: usize,
    rev_motif: &[i8],
    confirmed_end: usize,
    params: &ScoringParams,
    x_drop: i32,
    max_stagnant: usize,
    band_half_width: Option<usize>,
) -> ExtendResult {
    let n = end_pos_excl.min(encoded.len());
    let m = rev_motif.len();
    if n == 0 || m == 0 {
        return ExtendResult {
            extend_len: 0,
            peak_score: 0,
            anchor_score: 0,
            min_score_after_anchor: 0,
        };
    }
    let anchor_end = confirmed_end.min(n);

    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    let mut row_best_j = 0usize;
    let mut band_state = BandLockState::new(m, band_half_width, params);
    let mut anchor_score = 0i32;
    let mut peak_score = NEG_INF;
    let mut peak_pos = anchor_end;
    let mut min_after = i32::MAX;
    let mut run_len = 1i32;
    let mut prev_b = -2i8;

    for i in 0..n {
        let si = encoded[n - 1 - i];
        if i > 0 && si == prev_b && si >= 0 {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_b = si;
        let (go_i, ge_i) = scaled_gap_at(run_len, params);
        let bw = band_state.before_row(band_half_width);
        let center = (row_best_j + 1) % m;
        let (rs, rj, _) = step_dp_row(
            si,
            go_i,
            ge_i,
            rev_motif,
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
        band_state.after_row(rs);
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

/// Resume X-drop extension from an arbitrary `start_row` given the exact DP row buffers
/// `(prev_m, prev_i, prev_d)` and scalar state exported by GPU Wave 0+.
#[allow(clippy::too_many_arguments)]
pub fn extend_border_xdrop_resume(
    slice: &[i8],
    reverse_seq: bool,
    motif: &[i8],
    confirmed_end: usize,
    params: &ScoringParams,
    x_drop: i32,
    max_stagnant: usize,
    band_half_width: Option<usize>,
    start_row: usize,
    mut prev_m: Vec<i32>,
    mut prev_i: Vec<i32>,
    mut prev_d: Vec<i32>,
    cur_s: i32,
    min_s: i32,
    mut row_best_j: usize,
    locked: bool,
    mut anchor_score: i32,
    mut peak_score: i32,
    mut peak_pos: usize,
    mut min_after: i32,
    mut run_len: i32,
    mut prev_b: i8,
    band_peak_s: i32,
    unlocked_rows: usize,
) -> ExtendResult {
    let n = slice.len();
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

    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];
    let mut band_state = BandLockState::from_resume(
        m,
        band_half_width,
        params,
        locked,
        cur_s,
        min_s,
        band_peak_s,
        unlocked_rows,
    );

    for i in start_row..n {
        let si = if reverse_seq { slice[n - 1 - i] } else { slice[i] };
        if i > 0 && si == prev_b && si >= 0 {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_b = si;
        let (go_i, ge_i) = scaled_gap_at(run_len, params);
        let bw = band_state.before_row(band_half_width);
        let center = (row_best_j + 1) % m;
        let (rs, rj, _) = step_dp_row(
            si,
            go_i,
            ge_i,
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
        band_state.after_row(rs);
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

/// Snapshot of in-flight X-drop DP state suspended after running `start_row` prefix rows.
#[derive(Clone, Debug)]
pub struct ExtendSuspendedState {
    pub start_row: usize,
    pub prev_m: Vec<i32>,
    pub prev_i: Vec<i32>,
    pub prev_d: Vec<i32>,
    pub cur_s: i32,
    pub min_s: i32,
    pub row_best_j: usize,
    pub locked: bool,
    pub anchor_score: i32,
    pub peak_score: i32,
    pub peak_pos: usize,
    pub min_after: i32,
    pub run_len: i32,
    pub prev_b: i8,
    pub band_peak_s: i32,
    pub unlocked_rows: usize,
}

/// Outcome of running up to `max_rows` X-drop prefix rows in L1 cache.
#[derive(Clone, Debug)]
pub enum ExtendPrefixOutcome {
    Done(ExtendResult),
    Suspended(ExtendSuspendedState),
}

/// Run X-drop extension on CPU up to `max_rows` rows. If X-drop terminates or the slice ends
/// within `max_rows`, returns `Done(ExtendResult)`; otherwise freezes exact DP rows + scalar state
/// in `Suspended(ExtendSuspendedState)` for GPU multi-wave resumption.
#[allow(clippy::too_many_arguments)]
pub fn extend_border_xdrop_prefix(
    slice: &[i8],
    reverse_seq: bool,
    motif: &[i8],
    confirmed_end: usize,
    params: &ScoringParams,
    x_drop: i32,
    max_stagnant: usize,
    band_half_width: Option<usize>,
    max_rows: usize,
) -> ExtendPrefixOutcome {
    let n = slice.len();
    let m = motif.len();
    if n == 0 || m == 0 {
        return ExtendPrefixOutcome::Done(ExtendResult {
            extend_len: 0,
            peak_score: 0,
            anchor_score: 0,
            min_score_after_anchor: 0,
        });
    }
    let anchor_end = confirmed_end.min(n);

    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    let mut row_best_j = 0usize;
    let mut band_state = BandLockState::new(m, band_half_width, params);
    let mut anchor_score = 0i32;
    let mut peak_score = NEG_INF;
    let mut peak_pos = anchor_end;
    let mut min_after = i32::MAX;
    let mut run_len = 1i32;
    let mut prev_b = -2i8;
    let mut stopped_early = false;

    let prefix_rows = n.min(max_rows);
    for i in 0..prefix_rows {
        let si = if reverse_seq { slice[n - 1 - i] } else { slice[i] };
        if i > 0 && si == prev_b && si >= 0 {
            run_len += 1;
        } else {
            run_len = 1;
        }
        prev_b = si;
        let (go_i, ge_i) = scaled_gap_at(run_len, params);
        let bw = band_state.before_row(band_half_width);
        let center = (row_best_j + 1) % m;
        let (rs, rj, _) = step_dp_row(
            si,
            go_i,
            ge_i,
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
        band_state.after_row(rs);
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
                stopped_early = true;
                break;
            }
        }

        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    if stopped_early || n <= max_rows {
        if anchor_end == 0 {
            peak_score = peak_score.max(0);
        }
        if min_after == i32::MAX {
            min_after = anchor_score;
        }
        return ExtendPrefixOutcome::Done(ExtendResult {
            extend_len: peak_pos,
            peak_score,
            anchor_score,
            min_score_after_anchor: min_after,
        });
    }

    ExtendPrefixOutcome::Suspended(ExtendSuspendedState {
        start_row: prefix_rows,
        prev_m,
        prev_i,
        prev_d,
        cur_s: band_state.cur_s,
        min_s: band_state.min_s,
        row_best_j,
        locked: band_state.locked,
        anchor_score,
        peak_score,
        peak_pos,
        min_after,
        run_len,
        prev_b,
        band_peak_s: band_state.band_peak_s,
        unlocked_rows: band_state.unlocked_rows,
    })
}

/// Refine a candidate motif by running `iters` rounds of cyclic DP traceback
/// on a representative window of `seq` (typically with relaxed scoring `+2/-2/-3`),
/// preserving exact I/D traceback states, ignoring 'N' bases, recovering majority
/// insertions, and optionally folding internal periodicity.
pub fn refine_motif_cyclic_opts(
    seq: &[i8],
    init_motif: &[i8],
    params: &ScoringParams,
    iters: usize,
    fold_periodicity: bool,
) -> Vec<i8> {
    if seq.is_empty() || init_motif.is_empty() {
        return init_motif.to_vec();
    }

    let mut motif = init_motif.to_vec();
    // Use a bounded representative window (up to 4,800 bp, preserving full 4,000 bp window for m<=200).
    let sample_cap = (20 * motif.len()).max(4000).min(4800);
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
        let bw = adaptive_band_width(m);
        let band_w_opt = bw.filter(|&w| 2 * w + 1 < m);
        let max_warmup_rows = if band_w_opt.is_some() {
            MAX_UNBANDED_LOCK_ROWS.min(n)
        } else {
            n
        };
        let max_band_rows = if band_w_opt.is_some() {
            n.saturating_sub(BAND_WARMUP_ROWS)
        } else {
            0
        };
        let band_width = band_w_opt.map(|w| 2 * w + 1).unwrap_or(0);

        let mut prev_m = vec![0i32; m];
        let mut prev_i = vec![NEG_INF; m];
        let mut prev_d = vec![NEG_INF; m];
        let mut curr_m = vec![NEG_INF; m];
        let mut curr_i = vec![NEG_INF; m];
        let mut curr_d = vec![NEG_INF; m];

        // Store full-width rows during unbanded warmup (or unbanded motifs), and compact
        // `band_width`-wide rows afterward so large motifs don't allocate O(n * m) trace buffers.
        let mut warmup_trace_m = vec![0u8; max_warmup_rows * m];
        let mut warmup_trace_i = vec![0u8; max_warmup_rows * m];
        let mut warmup_trace_d = vec![0u8; max_warmup_rows * m];
        let mut band_trace_m = vec![0u8; max_band_rows * band_width];
        let mut band_trace_i = vec![0u8; max_band_rows * band_width];
        let mut band_trace_d = vec![0u8; max_band_rows * band_width];
        let mut row_start_j = vec![0usize; n];

        let mut locked_row: usize = n;
        let mut cur_best_s = 0i32;
        let mut min_s = 0i32;
        let mut best_j = 0usize;
        let mut best_st = 0u8;

        for i in 0..n {
            let si = sample_seq[i];
            let gap_open = go[i];
            let gap_extend = ge[i];
            if band_w_opt.is_some()
                && locked_row == n
                && i >= BAND_WARMUP_ROWS
                && (cur_best_s - min_s >= 20 || i >= MAX_UNBANDED_LOCK_ROWS)
            {
                locked_row = i;
            }
            let row_bw = if i < locked_row { None } else { band_w_opt };

            if let Some(w) = row_bw {
                let width = 2 * w + 1;
                let center = if best_j + 1 >= m { 0 } else { best_j + 1 };
                let start_j = if center >= w {
                    center - w
                } else {
                    center + m - w
                };
                row_start_j[i] = start_j;
                let boff = (i - locked_row) * band_width;

                curr_m.fill(NEG_INF);
                curr_i.fill(NEG_INF);
                curr_d.fill(NEG_INF);

                let mut j = start_j;
                let mut prev_j = if j == 0 { m - 1 } else { j - 1 };
                let mut best_s = NEG_INF;
                best_j = start_j;
                best_st = 0;

                for step in 0..width {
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
                    let cm = if bp <= NEG_INF / 2 { NEG_INF } else { bp + s };
                    curr_m[j] = cm;
                    band_trace_m[boff + step] = bst;

                    let open_i = prev_m[j] - gap_open;
                    let ext_i = prev_i[j] - gap_extend;
                    let ci = if open_i > ext_i {
                        band_trace_i[boff + step] = 0;
                        open_i
                    } else {
                        band_trace_i[boff + step] = 1;
                        ext_i
                    };
                    curr_i[j] = ci;

                    let cd = if step > 0 {
                        let open_d = curr_m[prev_j] - gap_open;
                        let ext_d = curr_d[prev_j] - gap_extend;
                        if open_d > ext_d {
                            band_trace_d[boff + step] = 0;
                            open_d
                        } else {
                            band_trace_d[boff + step] = 2;
                            ext_d
                        }
                    } else {
                        NEG_INF
                    };
                    curr_d[j] = cd;

                    if cm > best_s {
                        best_s = cm;
                        best_j = j;
                        best_st = 0;
                    }
                    if ci > best_s {
                        best_s = ci;
                        best_j = j;
                        best_st = 1;
                    }
                    if cd > best_s {
                        best_s = cd;
                        best_j = j;
                        best_st = 2;
                    }

                    prev_j = j;
                    j += 1;
                    if j == m {
                        j = 0;
                    }
                }
                cur_best_s = best_s;
                if best_s < min_s {
                    min_s = best_s;
                }
            } else {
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
                    curr_m[j] = if bp <= NEG_INF / 2 { NEG_INF } else { bp + s };
                    warmup_trace_m[row_off + j] = bst;

                    let open_i = prev_m[j] - gap_open;
                    let ext_i = prev_i[j] - gap_extend;
                    if open_i > ext_i {
                        curr_i[j] = open_i;
                        warmup_trace_i[row_off + j] = 0;
                    } else {
                        curr_i[j] = ext_i;
                        warmup_trace_i[row_off + j] = 1;
                    }
                }

                curr_d[0] = curr_m[m - 1] - gap_open;
                warmup_trace_d[row_off] = 0;
                for j in 1..m {
                    let open_d = curr_m[j - 1] - gap_open;
                    let ext_d = curr_d[j - 1] - gap_extend;
                    if open_d > ext_d {
                        curr_d[j] = open_d;
                        warmup_trace_d[row_off + j] = 0;
                    } else {
                        curr_d[j] = ext_d;
                        warmup_trace_d[row_off + j] = 2;
                    }
                }
                if m > 1 {
                    if gap_extend > 0 && gap_open >= gap_extend {
                        let mut wrap_val = curr_d[m - 1] - gap_extend;
                        for j in 0..m {
                            if wrap_val > curr_d[j] {
                                curr_d[j] = wrap_val;
                                warmup_trace_d[row_off + j] = 2;
                                wrap_val -= gap_extend;
                            } else {
                                break;
                            }
                        }
                    } else {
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
                                    warmup_trace_d[row_off + j] = st;
                                    changed = true;
                                }
                            }
                            if !changed {
                                break;
                            }
                        }
                    }
                }

                let mut best_s = NEG_INF;
                for j in 0..m {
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
                cur_best_s = best_s;
                if best_s < min_s {
                    min_s = best_s;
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
            let row_idx = i - 1;
            let is_band_row = band_w_opt.is_some() && row_idx >= locked_row;
            if st == 0 {
                let b = sample_seq[row_idx];
                if (0..=3).contains(&b) {
                    profile[j][b as usize] += 1;
                }
                let prev_st = if is_band_row {
                    let step = (j + m - row_start_j[row_idx]) % m;
                    band_trace_m[(row_idx - locked_row) * band_width + step]
                } else {
                    warmup_trace_m[row_idx * m + j]
                };
                i -= 1;
                j = if j == 0 { m - 1 } else { j - 1 };
                st = prev_st;
            } else if st == 1 {
                let b = sample_seq[row_idx];
                if (0..=3).contains(&b) {
                    ins_counts[j][b as usize] += 1;
                }
                let prev_st = if is_band_row {
                    let step = (j + m - row_start_j[row_idx]) % m;
                    band_trace_i[(row_idx - locked_row) * band_width + step]
                } else {
                    warmup_trace_i[row_idx * m + j]
                };
                i -= 1;
                st = prev_st;
            } else {
                profile[j][4] += 1;
                let prev_st = if is_band_row {
                    let step = (j + m - row_start_j[row_idx]) % m;
                    band_trace_d[(row_idx - locked_row) * band_width + step]
                } else {
                    warmup_trace_d[row_idx * m + j]
                };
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
        if fold_periodicity {
            let (periodic, period) = is_periodic_seq(&next_motif);
            if periodic && period > 0 {
                next_motif.truncate(period);
            }
        }
        if next_motif == motif {
            break;
        }
        motif = next_motif;
    }

    motif
}

/// Convenience wrapper for `refine_motif_cyclic_opts` with `fold_periodicity = true`.
pub fn refine_motif_cyclic(
    seq: &[i8],
    init_motif: &[i8],
    params: &ScoringParams,
    iters: usize,
) -> Vec<i8> {
    refine_motif_cyclic_opts(seq, init_motif, params, iters, true)
}

/// Pass-1 forward checkpointed DP outputs laid out cleanly for both CPU block replay
/// and GPU `checkpoint_block_trace_kernel` hybrid offload.
pub struct CheckpointedPass1 {
    pub checkpoints: Vec<i32>, // num_blocks * 3 * m (m, i, d per block)
    pub row_centers: Vec<u16>, // len n
    pub locked_row: usize,
    pub best_score: i32,
    pub end_j: usize,
    pub end_state: u8,
}

fn cyclic_dp_pass1_with_gaps(
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    block_size: usize,
    band_half_width: Option<usize>,
) -> (CheckpointedPass1, Vec<i32>, Vec<i32>) {
    let n = seq.len();
    let m = motif.len();
    let bsize = block_size.max(1);
    let (go, ge) = compute_scaled_gaps(seq, params);
    let num_blocks = n.div_ceil(bsize);
    let mut checkpoints = vec![0i32; num_blocks * 3 * m];
    let mut row_centers = Vec::with_capacity(n);

    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    let mut best_s = 0i32;
    let eff_bw = if m >= ROW_UNBANDED_FLAG as usize {
        None
    } else {
        band_half_width
    };
    let mut band_state = BandLockState::new(m, eff_bw, params);
    let mut last_unbanded_end: usize = 0;
    let mut best_j = 0usize;
    let mut best_st = 0u8;

    for i in 0..n {
        if i % bsize == 0 {
            let blk = i / bsize;
            let off = blk * 3 * m;
            checkpoints[off..off + m].copy_from_slice(&prev_m);
            checkpoints[off + m..off + 2 * m].copy_from_slice(&prev_i);
            checkpoints[off + 2 * m..off + 3 * m].copy_from_slice(&prev_d);
        }
        let bw = band_state.before_row(eff_bw);
        let use_full = bw.is_none();
        if use_full {
            last_unbanded_end = i + 1;
        }
        let center = (best_j + 1) % m;
        row_centers.push(if use_full {
            ROW_UNBANDED_FLAG
        } else {
            center as u16
        });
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
        band_state.after_row(rs);
        best_j = rj;
        best_st = rst;
        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    (
        CheckpointedPass1 {
            checkpoints,
            row_centers,
            locked_row: last_unbanded_end,
            best_score: best_s,
            end_j: best_j,
            end_state: best_st,
        },
        go,
        ge,
    )
}

/// Public Pass-1 checkpoint + band-center computation for GPU hybrid Pass-2 alignment.
pub fn cyclic_dp_pass1_checkpoints_banded(
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    block_size: usize,
    band_half_width: Option<usize>,
) -> CheckpointedPass1 {
    if seq.is_empty() || motif.is_empty() {
        return CheckpointedPass1 {
            checkpoints: Vec::new(),
            row_centers: Vec::new(),
            locked_row: 0,
            best_score: 0,
            end_j: 0,
            end_state: 0,
        };
    }
    cyclic_dp_pass1_with_gaps(seq, motif, params, block_size, band_half_width).0
}

/// Traceback one completed block from GPU `checkpoint_block_trace_kernel` packed trace bytes
/// into `ops_rev`, matching `checkpoint_traceback_kernel` and CPU traceback bit-for-bit.
#[allow(clippy::too_many_arguments)]
pub fn traceback_block_trace_into(
    seq_blk: &[i8],
    motif: &[i8],
    centers_blk: &[u16],
    tr_blk: &[u8],
    row_stride: usize,
    is_banded_blk: bool,
    bw: usize,
    cur_j: &mut usize,
    cur_st: &mut u8,
    ops_rev: &mut Vec<u8>,
) {
    let m = motif.len();
    let mut li = seq_blk.len();
    while li > 0 {
        let row_tr = &tr_blk[(li - 1) * row_stride..];
        let tr = if is_banded_blk {
            let rc = (centers_blk[li - 1] & ROW_CENTER_MASK) as usize;
            let start_j = if rc >= bw { rc - bw } else { rc + m - bw };
            let step = (*cur_j + m - start_j) % m;
            row_tr[step]
        } else {
            row_tr[*cur_j]
        };
        if *cur_st == 0 {
            let sb = seq_blk[li - 1];
            let mb = motif[*cur_j];
            let op = if sb >= 0 && mb >= 0 && sb == mb {
                b'='
            } else {
                b'X'
            };
            ops_rev.push(op);
            li -= 1;
            *cur_j = if *cur_j == 0 { m - 1 } else { *cur_j - 1 };
            *cur_st = tr & 3;
        } else if *cur_st == 1 {
            ops_rev.push(b'I');
            li -= 1;
            *cur_st = (tr >> 2) & 1;
        } else {
            ops_rev.push(b'D');
            *cur_j = if *cur_j == 0 { m - 1 } else { *cur_j - 1 };
            *cur_st = if ((tr >> 3) & 1) != 0 { 2 } else { 0 };
        }
    }
}

/// Linear-space checkpointed cyclic DP alignment + exact traceback + native CIGAR & metrics,
/// supporting optional adaptive banding (`band_half_width`) while keeping row-by-row phase exact.
/// Uses O(n * m / block_size + block_size * m) RAM and 0 bytes of disk!
pub fn cyclic_dp_align_checkpointed_banded(
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    block_size: usize,
    band_half_width: Option<usize>,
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
    let num_blocks = n.div_ceil(bsize);
    let (pass1, go, ge) = cyclic_dp_pass1_with_gaps(seq, motif, params, bsize, band_half_width);
    let best_s = pass1.best_score;

    let mut prev_m = vec![0i32; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    // 2. Backward block-by-block recomputation + exact chained traceback.
    let mut ops_rev: Vec<u8> = Vec::with_capacity(n + n / m + 16);
    let mut cur_j = pass1.end_j;
    let mut cur_st = pass1.end_state;

    let max_blen = bsize.min(n);
    let mut trace_m = vec![0u8; max_blen * m];
    let mut trace_i = vec![0u8; max_blen * m];
    let mut trace_d = vec![0u8; max_blen * m];

    for blk in (0..num_blocks).rev() {
        let row_start = blk * bsize;
        let row_end = ((blk + 1) * bsize).min(n);
        let blen = row_end - row_start;

        let ck_off = blk * 3 * m;
        prev_m.copy_from_slice(&pass1.checkpoints[ck_off..ck_off + m]);
        prev_i.copy_from_slice(&pass1.checkpoints[ck_off + m..ck_off + 2 * m]);
        prev_d.copy_from_slice(&pass1.checkpoints[ck_off + 2 * m..ck_off + 3 * m]);

        for li in 0..blen {
            let gi = row_start + li;
            let si = seq[gi];
            let gap_open = go[gi];
            let gap_extend = ge[gi];
            let off = li * m;
            let raw_rc = pass1.row_centers[gi];
            let is_unbanded = (raw_rc & ROW_UNBANDED_FLAG) != 0;
            let row_bw = if is_unbanded { None } else { band_half_width };
            let use_full = match row_bw {
                None => true,
                Some(w) => 2 * w + 1 >= m,
            };

            if use_full {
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
                    if gap_extend > 0 && gap_open >= gap_extend {
                        let mut wrap_val = curr_d[m - 1] - gap_extend;
                        for j in 0..m {
                            if wrap_val > curr_d[j] {
                                curr_d[j] = wrap_val;
                                trace_d[off + j] = 2;
                                wrap_val -= gap_extend;
                            } else {
                                break;
                            }
                        }
                    } else {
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
                }
            } else {
                let w = row_bw.unwrap();
                let width = 2 * w + 1;
                let rc = (raw_rc & ROW_CENTER_MASK) as usize;
                let start_j = if rc >= w { rc - w } else { rc + m - w };

                curr_m.fill(NEG_INF);
                curr_i.fill(NEG_INF);
                curr_d.fill(NEG_INF);

                let mut j = start_j;
                let mut prev_j = if j == 0 { m - 1 } else { j - 1 };
                for step in 0..width {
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

                    if step > 0 {
                        let open_d = curr_m[prev_j] - gap_open;
                        let ext_d = curr_d[prev_j] - gap_extend;
                        if open_d > ext_d {
                            curr_d[j] = open_d;
                            trace_d[off + j] = 0;
                        } else {
                            curr_d[j] = ext_d;
                            trace_d[off + j] = 2;
                        }
                    }

                    prev_j = j;
                    j += 1;
                    if j == m {
                        j = 0;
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

/// Full-matrix (unbanded) linear-space checkpointed cyclic DP alignment.
pub fn cyclic_dp_align_checkpointed(
    seq: &[i8],
    motif: &[i8],
    params: &ScoringParams,
    block_size: usize,
) -> AlignmentResult {
    cyclic_dp_align_checkpointed_banded(seq, motif, params, block_size, None)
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

/// Zero-allocation streaming tracker for homopolymer-scaled gap penalties along `ops` replay.
struct StreamingGapTracker<'a> {
    seq: &'a [i8],
    params: &'a ScoringParams,
    seq_pos: usize,
    prev_run: i32,
}

impl<'a> StreamingGapTracker<'a> {
    #[inline]
    fn new(seq: &'a [i8], params: &'a ScoringParams) -> Self {
        Self {
            seq,
            params,
            seq_pos: 0,
            prev_run: 1,
        }
    }

    /// Consume the next sequence position (`b'='`, `b'X'`, or `b'I'`) and return the
    /// homopolymer-scaled `(gap_open, gap_extend)` at `row = old_pos.min(seq.len() - 1)`.
    #[inline]
    fn step_consuming(&mut self, need_gaps: bool) -> (i32, i32) {
        let n = self.seq.len();
        if self.seq_pos < n {
            if self.seq_pos > 0
                && self.seq[self.seq_pos] == self.seq[self.seq_pos - 1]
                && self.seq[self.seq_pos] >= 0
            {
                self.prev_run += 1;
            } else {
                self.prev_run = 1;
            }
            self.seq_pos += 1;
        }
        if need_gaps {
            scaled_gap_at(self.prev_run, self.params)
        } else {
            (0, 0)
        }
    }

    /// Query scaled `(gap_open, gap_extend)` for a `b'D'` op at `seq_pos.saturating_sub(1).min(n - 1)`.
    #[inline]
    fn deletion_gaps(&self) -> (i32, i32) {
        scaled_gap_at(self.prev_run, self.params)
    }
}

/// Replay `ops` against `seq` using homopolymer-scaled gap penalties and split the
/// exact alignment score into `(copy1_score, tail_score)`, where Copy 1 covers the
/// first `m` motif-advancing ops (`=`, `X`, `D`) plus any interleaved insertions.
/// `copy1_score + tail_score` equals the exact cyclic DP alignment score.
pub fn split_copy1_and_tail_score(
    seq: &[i8],
    ops: &[u8],
    m: usize,
    params: &ScoringParams,
) -> (i32, i32) {
    if seq.is_empty() || ops.is_empty() || m == 0 {
        return (0, 0);
    }
    let mut tracker = StreamingGapTracker::new(seq, params);
    let mut motif_adv: usize = 0;
    let mut prev_st: u8 = 0; // 0=M, 1=I, 2=D
    let mut copy1_score: i32 = 0;
    let mut tail_score: i32 = 0;

    for &op in ops {
        let (delta, advances_motif) = match op {
            b'=' => {
                tracker.step_consuming(false);
                prev_st = 0;
                (params.match_score, true)
            }
            b'X' => {
                tracker.step_consuming(false);
                prev_st = 0;
                (-params.mismatch_penalty, true)
            }
            b'I' => {
                let (go, ge) = tracker.step_consuming(true);
                let pen = if prev_st == 1 { ge } else { go };
                prev_st = 1;
                (-pen, false)
            }
            b'D' => {
                let (go, ge) = tracker.deletion_gaps();
                let pen = if prev_st == 2 { ge } else { go };
                prev_st = 2;
                (-pen, true)
            }
            _ => (0, false),
        };
        if motif_adv < m {
            copy1_score += delta;
        } else {
            tail_score += delta;
        }
        if advances_motif {
            motif_adv += 1;
        }
    }

    (copy1_score, tail_score)
}

/// Replay `a_ops` (covering `a_seq` of length `lead_a + ov`) and `b_ops` (covering `b_seq`
/// starting at `lead_a`, with `ov < b_seq.len()`), and find the exact splice position
/// `best_k` in `[0, ov]` maximizing the stitched alignment score
/// `score(a_ops[..a_cut]) + score(b_ops[b_cut..])`.
/// Returns `Some((best_score, best_k, a_cut, b_cut))`, or `None` if lengths/ops mismatch.
pub(crate) fn splice_overlapping_ops(
    a_seq: &[i8],
    a_ops: &[u8],
    b_seq: &[i8],
    b_ops: &[u8],
    lead_a: usize,
    ov: usize,
    params: &ScoringParams,
) -> Option<(i32, usize, usize, usize)> {
    if lead_a == 0
        || ov == 0
        || lead_a.checked_add(ov) != Some(a_seq.len())
        || ov >= b_seq.len()
        || a_ops.is_empty()
        || b_ops.is_empty()
    {
        return None;
    }

    let mut a_ov_cum = vec![i32::MIN; ov + 1];
    let mut a_ov_end_op = vec![0usize; ov + 1];
    {
        let mut tracker = StreamingGapTracker::new(a_seq, params);
        let mut prev_st: u8 = 0;
        let mut running: i32 = 0;
        let mut seq_idx: usize = 0;
        let end_a = lead_a + ov;
        for (oi, &op) in a_ops.iter().enumerate() {
            let (delta, consumes_seq) = match op {
                b'=' => {
                    tracker.step_consuming(false);
                    prev_st = 0;
                    (params.match_score, true)
                }
                b'X' => {
                    tracker.step_consuming(false);
                    prev_st = 0;
                    (-params.mismatch_penalty, true)
                }
                b'I' => {
                    let (go, ge) = tracker.step_consuming(true);
                    let pen = if prev_st == 1 { ge } else { go };
                    prev_st = 1;
                    (-pen, true)
                }
                b'D' => {
                    let (go, ge) = tracker.deletion_gaps();
                    let pen = if prev_st == 2 { ge } else { go };
                    prev_st = 2;
                    (-pen, false)
                }
                _ => (0, false),
            };
            running = running.saturating_add(delta);
            if consumes_seq {
                seq_idx += 1;
                if seq_idx >= lead_a && seq_idx <= end_a {
                    let k = seq_idx - lead_a;
                    a_ov_cum[k] = running;
                    a_ov_end_op[k] = oi + 1;
                }
            }
        }
        if seq_idx != a_seq.len() {
            return None;
        }
    }

    let mut b_ov_cum = vec![i32::MIN; ov + 1];
    let mut b_ov_end_op = vec![0usize; ov + 1];
    b_ov_cum[0] = 0;
    b_ov_end_op[0] = 0;
    let b_total_score: i32;
    {
        let mut tracker = StreamingGapTracker::new(b_seq, params);
        let mut prev_st: u8 = 0;
        let mut running: i32 = 0;
        let mut seq_idx: usize = 0;
        for (oi, &op) in b_ops.iter().enumerate() {
            let (delta, consumes_seq) = match op {
                b'=' => {
                    tracker.step_consuming(false);
                    prev_st = 0;
                    (params.match_score, true)
                }
                b'X' => {
                    tracker.step_consuming(false);
                    prev_st = 0;
                    (-params.mismatch_penalty, true)
                }
                b'I' => {
                    let (go, ge) = tracker.step_consuming(true);
                    let pen = if prev_st == 1 { ge } else { go };
                    prev_st = 1;
                    (-pen, true)
                }
                b'D' => {
                    let (go, ge) = tracker.deletion_gaps();
                    let pen = if prev_st == 2 { ge } else { go };
                    prev_st = 2;
                    (-pen, false)
                }
                _ => (0, false),
            };
            running = running.saturating_add(delta);
            if consumes_seq {
                seq_idx += 1;
            }
            if seq_idx <= ov && matches!(op, b'=' | b'X' | b'I' | b'D') {
                b_ov_cum[seq_idx] = running;
                b_ov_end_op[seq_idx] = oi + 1;
            }
        }
        if seq_idx != b_seq.len() {
            return None;
        }
        b_total_score = running;
    }

    let mut best_k = 0usize;
    let mut best_s = i32::MIN;
    for k in 0..=ov {
        let a_pre = a_ov_cum[k];
        let b_pre = b_ov_cum[k];
        if a_pre == i32::MIN || b_pre == i32::MIN {
            continue;
        }
        let b_suf = b_total_score.saturating_sub(b_pre);
        let cand = a_pre.saturating_add(b_suf);
        if cand > best_s {
            best_s = cand;
            best_k = k;
        }
    }
    if best_s == i32::MIN {
        return None;
    }

    Some((best_s, best_k, a_ov_end_op[best_k], b_ov_end_op[best_k]))
}

/// Replay `a_ops` (outer `a_seq`) and `b_ops` (contained `b_seq` starting at `lead_a`),
/// and find the exact Kadane sub-interval `[k1, k2]` in `[0, b_seq.len()]` such that
/// patching `a_ops[..a_l] ++ b_ops[b_l..b_r] ++ a_ops[a_r..]` strictly improves total score.
/// Returns `Some((patched_score, a_l, b_l, b_r, a_r))` when `best_gain > 0`.
pub(crate) fn patch_contained_ops(
    a_seq: &[i8],
    a_ops: &[u8],
    b_seq: &[i8],
    b_ops: &[u8],
    lead_a: usize,
    params: &ScoringParams,
) -> Option<(i32, usize, usize, usize, usize)> {
    let b_len = b_seq.len();
    if b_len == 0
        || a_seq.len() <= b_len
        || lead_a.checked_add(b_len).is_none_or(|e| e > a_seq.len())
        || a_ops.is_empty()
        || b_ops.is_empty()
    {
        return None;
    }

    #[inline]
    fn step_op(
        op: u8,
        tracker: &mut StreamingGapTracker<'_>,
        prev_st: &mut u8,
        params: &ScoringParams,
    ) -> (i32, bool) {
        match op {
            b'=' => {
                tracker.step_consuming(false);
                *prev_st = 0;
                (params.match_score, true)
            }
            b'X' => {
                tracker.step_consuming(false);
                *prev_st = 0;
                (-params.mismatch_penalty, true)
            }
            b'I' => {
                let (go, ge) = tracker.step_consuming(true);
                let pen = if *prev_st == 1 { ge } else { go };
                *prev_st = 1;
                (-pen, true)
            }
            b'D' => {
                let (go, ge) = tracker.deletion_gaps();
                let pen = if *prev_st == 2 { ge } else { go };
                *prev_st = 2;
                (-pen, false)
            }
            _ => (0, false),
        }
    }

    let mut a_end_cum = vec![i32::MIN; b_len + 1];
    let mut a_resume_cum = vec![i32::MIN; b_len + 1];
    let mut a_end_op = vec![0usize; b_len + 1];
    let mut a_resume_op = vec![0usize; b_len + 1];
    if lead_a == 0 {
        a_end_cum[0] = 0;
        a_resume_cum[0] = 0;
    }
    let a_total: i32;
    {
        let mut tracker = StreamingGapTracker::new(a_seq, params);
        let mut prev_st: u8 = 0;
        let mut running: i32 = 0;
        let mut seq_idx: usize = 0;
        let end_a = lead_a + b_len;
        for (oi, &op) in a_ops.iter().enumerate() {
            let (delta, consumes_seq) = step_op(op, &mut tracker, &mut prev_st, params);
            running = running.saturating_add(delta);
            if consumes_seq {
                seq_idx += 1;
                if seq_idx >= lead_a && seq_idx <= end_a {
                    let k = seq_idx - lead_a;
                    a_end_cum[k] = running;
                    a_end_op[k] = oi + 1;
                    a_resume_cum[k] = running;
                    a_resume_op[k] = oi + 1;
                }
            } else if op == b'D' && seq_idx >= lead_a && seq_idx <= end_a {
                let k = seq_idx - lead_a;
                a_resume_cum[k] = running;
                a_resume_op[k] = oi + 1;
            }
        }
        if seq_idx != a_seq.len() {
            return None;
        }
        a_total = running;
    }

    let mut b_end_cum = vec![i32::MIN; b_len + 1];
    let mut b_resume_cum = vec![i32::MIN; b_len + 1];
    let mut b_end_op = vec![0usize; b_len + 1];
    let mut b_resume_op = vec![0usize; b_len + 1];
    b_end_cum[0] = 0;
    b_resume_cum[0] = 0;
    {
        let mut tracker = StreamingGapTracker::new(b_seq, params);
        let mut prev_st: u8 = 0;
        let mut running: i32 = 0;
        let mut seq_idx: usize = 0;
        for (oi, &op) in b_ops.iter().enumerate() {
            let (delta, consumes_seq) = step_op(op, &mut tracker, &mut prev_st, params);
            running = running.saturating_add(delta);
            if consumes_seq {
                seq_idx += 1;
                if seq_idx <= b_len {
                    b_end_cum[seq_idx] = running;
                    b_end_op[seq_idx] = oi + 1;
                    b_resume_cum[seq_idx] = running;
                    b_resume_op[seq_idx] = oi + 1;
                }
            } else if op == b'D' && seq_idx <= b_len {
                b_resume_cum[seq_idx] = running;
                b_resume_op[seq_idx] = oi + 1;
            }
        }
        if seq_idx != b_len {
            return None;
        }
    }

    if a_end_cum[0] == i32::MIN || b_resume_cum[0] == i32::MIN {
        return None;
    }
    let mut min_v_start = b_resume_cum[0].saturating_sub(a_end_cum[0]);
    let mut min_k1 = 0usize;
    let mut best_gain = 0i32;
    let mut best_k1 = 0usize;
    let mut best_k2 = 0usize;

    for k in 1..=b_len {
        let a_res = a_resume_cum[k];
        let b_end = b_end_cum[k];
        if a_res != i32::MIN && b_end != i32::MIN {
            let v_end = b_end.saturating_sub(a_res);
            let gain = v_end.saturating_sub(min_v_start);
            if gain > best_gain {
                best_gain = gain;
                best_k1 = min_k1;
                best_k2 = k;
            }
        }
        let a_end = a_end_cum[k];
        let b_res = b_resume_cum[k];
        if a_end != i32::MIN && b_res != i32::MIN {
            let v_start = b_res.saturating_sub(a_end);
            if v_start < min_v_start {
                min_v_start = v_start;
                min_k1 = k;
            }
        }
    }

    if best_gain <= 0 {
        return None;
    }
    Some((
        a_total.saturating_add(best_gain),
        a_end_op[best_k1],
        b_resume_op[best_k1],
        b_end_op[best_k2],
        a_resume_op[best_k2],
    ))
}

/// Extract alignment ops covering sequence positions `[tl..tr)` (0-based), stripping any
/// leading or trailing `D` ops outside that sequence span.
pub(crate) fn slice_ops_seq_range(ops: &[u8], tl: usize, tr: usize) -> Vec<u8> {
    if tl >= tr || ops.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(tr - tl + 16);
    let mut seq_pos = 0usize;
    for &op in ops {
        if seq_pos >= tr {
            break;
        }
        let consumes_seq = op != b'D';
        if seq_pos >= tl && !(out.is_empty() && op == b'D') {
            out.push(op);
        }
        if consumes_seq {
            seq_pos += 1;
        }
    }
    while out.last() == Some(&b'D') {
        out.pop();
    }
    out
}

/// Find maximum-scoring sub-interval `(trim_start, trim_end_excl)` in `seq` (0-based)
/// along the aligned `ops` score curve using Kadane's algorithm, trimming net-negative
/// flanking overhangs accidentally included by seed/anchor boundaries.
pub fn trim_negative_flanks_from_ops(
    seq: &[i8],
    ops: &[u8],
    params: &ScoringParams,
) -> (usize, usize) {
    let n = seq.len();
    if n == 0 || ops.is_empty() {
        return (0, n);
    }
    let mut tracker = StreamingGapTracker::new(seq, params);
    let mut prev_st: u8 = 0;
    let mut running: i32 = 0;

    let mut cur_idx = 0usize;
    let mut pending_val = 0i32;
    let mut min_val = 0i32;
    let mut min_idx = 0usize;
    let mut best_gain = i32::MIN;
    let mut best_l = 0usize;
    let mut best_r = 0usize;

    #[inline]
    fn commit_kadane(
        cur_idx: usize,
        val: i32,
        min_val: &mut i32,
        min_idx: &mut usize,
        best_gain: &mut i32,
        best_l: &mut usize,
        best_r: &mut usize,
    ) {
        if cur_idx == 0 {
            *min_val = val;
            *min_idx = 0;
        } else {
            let gain = val - *min_val;
            if gain > *best_gain {
                *best_gain = gain;
                *best_l = *min_idx;
                *best_r = cur_idx;
            }
            if val < *min_val {
                *min_val = val;
                *min_idx = cur_idx;
            }
        }
    }

    for &op in ops {
        match op {
            b'=' => {
                commit_kadane(
                    cur_idx,
                    pending_val,
                    &mut min_val,
                    &mut min_idx,
                    &mut best_gain,
                    &mut best_l,
                    &mut best_r,
                );
                cur_idx += 1;
                running += params.match_score;
                tracker.step_consuming(false);
                prev_st = 0;
                pending_val = running;
            }
            b'X' => {
                commit_kadane(
                    cur_idx,
                    pending_val,
                    &mut min_val,
                    &mut min_idx,
                    &mut best_gain,
                    &mut best_l,
                    &mut best_r,
                );
                cur_idx += 1;
                running -= params.mismatch_penalty;
                tracker.step_consuming(false);
                prev_st = 0;
                pending_val = running;
            }
            b'I' => {
                commit_kadane(
                    cur_idx,
                    pending_val,
                    &mut min_val,
                    &mut min_idx,
                    &mut best_gain,
                    &mut best_l,
                    &mut best_r,
                );
                cur_idx += 1;
                let (go, ge) = tracker.step_consuming(true);
                let pen = if prev_st == 1 { ge } else { go };
                running -= pen;
                prev_st = 1;
                pending_val = running;
            }
            b'D' => {
                let (go, ge) = tracker.deletion_gaps();
                let pen = if prev_st == 2 { ge } else { go };
                running -= pen;
                prev_st = 2;
                pending_val = running;
            }
            _ => {}
        }
    }
    if cur_idx > 0 {
        commit_kadane(
            cur_idx,
            pending_val,
            &mut min_val,
            &mut min_idx,
            &mut best_gain,
            &mut best_l,
            &mut best_r,
        );
        if best_gain == i32::MIN {
            best_r = cur_idx;
        }
    }

    if best_r <= best_l {
        (0, n)
    } else {
        (best_l, best_r.min(n))
    }
}

/// Slice an existing `AlignmentResult` in O(N) onto trimmed sequence coordinates `[tl..tr]`
/// without re-running dynamic programming, preserving exact `start_j`, score, CIGAR,
/// copy number, and alignment metrics.
pub fn slice_alignment_ops(
    seq: &[i8],
    aln: &AlignmentResult,
    tl: usize,
    tr: usize,
    m: usize,
    params: &ScoringParams,
) -> AlignmentResult {
    slice_alignment_ops_with_cigar(seq, aln, tl, tr, m, params, true)
}

/// Same as `slice_alignment_ops`, optionally deferring `ops_to_cigar` until after quality filters pass.
pub fn slice_alignment_ops_no_cigar(
    seq: &[i8],
    aln: &AlignmentResult,
    tl: usize,
    tr: usize,
    m: usize,
    params: &ScoringParams,
) -> AlignmentResult {
    slice_alignment_ops_with_cigar(seq, aln, tl, tr, m, params, false)
}

fn slice_alignment_ops_with_cigar(
    seq: &[i8],
    aln: &AlignmentResult,
    tl: usize,
    tr: usize,
    m: usize,
    params: &ScoringParams,
    build_cigar: bool,
) -> AlignmentResult {
    let n = seq.len();
    let tr_clamped = tr.min(n);
    if tl >= tr_clamped || m == 0 || aln.ops.is_empty() {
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

    let mut new_ops: Vec<u8> = Vec::with_capacity(tr_clamped - tl + 16);
    let mut new_start_j: Option<usize> = None;
    let mut seq_pos: usize = 0;
    let mut motif_j: usize = aln.start_j % m;

    for &op in &aln.ops {
        if seq_pos >= tr_clamped {
            break;
        }
        let advances_motif = op != b'I';
        let consumes_seq = op != b'D';
        if seq_pos >= tl && !(new_ops.is_empty() && op == b'D') {
            if new_start_j.is_none() {
                new_start_j = Some(motif_j);
            }
            new_ops.push(op);
        }
        if advances_motif {
            motif_j = (motif_j + 1) % m;
        }
        if consumes_seq {
            seq_pos += 1;
        }
    }

    let sub_seq = &seq[tl..tr_clamped];
    let sub_len = sub_seq.len();
    let mut tracker = StreamingGapTracker::new(sub_seq, params);
    let mut prev_st: u8 = 0;
    let mut score: i32 = 0;
    for &op in &new_ops {
        match op {
            b'=' => {
                score += params.match_score;
                prev_st = 0;
                tracker.step_consuming(false);
            }
            b'X' => {
                score -= params.mismatch_penalty;
                prev_st = 0;
                tracker.step_consuming(false);
            }
            b'I' => {
                let (go_i, ge_i) = tracker.step_consuming(true);
                let pen = if prev_st == 1 { ge_i } else { go_i };
                score -= pen;
                prev_st = 1;
            }
            b'D' => {
                let (go_d, ge_d) = tracker.deletion_gaps();
                let pen = if prev_st == 2 { ge_d } else { go_d };
                score -= pen;
                prev_st = 2;
            }
            _ => {}
        }
    }

    let cigar = if build_cigar {
        ops_to_cigar(&new_ops, m)
    } else {
        String::new()
    };
    let copy_number = compute_copy_number_from_ops(&new_ops, m);
    let (pct_matches, pct_indels) = compute_alignment_metrics(&new_ops, sub_len);

    AlignmentResult {
        score,
        start_j: new_start_j.unwrap_or(0),
        ops: new_ops,
        cigar,
        copy_number,
        pct_matches,
        pct_indels,
    }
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
    let target_sum = ((valid_n as f64) / nf * 100.0).round() as i32;
    let mut remain = (target_sum - sum_floor).max(0) as usize;
    for &(idx, _) in &frac {
        if remain == 0 {
            break;
        }
        if counts[idx] > 0 {
            floored[idx] += 1;
            remain -= 1;
        }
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
    fn test_nt_composition_with_n_bases() {
        let (counts, _) = compute_nt_composition_and_entropy(&encode_seq_bytes(b"AAAAANNNNN"));
        assert_eq!(counts, [50, 0, 0, 0]);
        let (counts2, _) = compute_nt_composition_and_entropy(&encode_seq_bytes(b"ACN"));
        assert_eq!(counts2, [34, 33, 0, 0]);
        let (counts3, _) = compute_nt_composition_and_entropy(&encode_seq_bytes(b"NNNNN"));
        assert_eq!(counts3, [0, 0, 0, 0]);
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

    #[test]
    fn test_split_copy1_and_tail_score_exact_sum() {
        let motif = encode_seq_bytes(b"ACGTTGCATGCAATG");
        let seq = simulate_tr(&motif, 5, 0.20, 987654);
        let params = ScoringParams::scan_default();
        let aln = cyclic_dp_align_checkpointed(&seq, &motif, &params, 64);
        let (c1, tail) = split_copy1_and_tail_score(&seq, &aln.ops, motif.len(), &params);
        assert_eq!(c1 + tail, aln.score);
        assert!(tail > 0, "expected real 5-copy TR tail score > 0, got {}", tail);
    }

    #[test]
    fn test_trim_negative_flanks_from_ops() {
        let motif = encode_seq_bytes(b"ATTGG");
        let flank = encode_seq_bytes(b"GTATTTGTGGCTTTTCCCAA");
        let array = [motif.repeat(10), flank.clone()].concat();
        let mut combined = flank;
        combined.extend_from_slice(&array);
        let params = ScoringParams::scan_default();
        let aln = cyclic_dp_align_checkpointed(&combined, &motif, &params, 64);
        let (tl, tr) = trim_negative_flanks_from_ops(&combined, &aln.ops, &params);
        assert!(tl >= 15 && tl <= 22, "expected prefix flank trimmed near 20, got {}", tl);
        assert!(tr >= 68 && tr <= 73, "expected suffix flank trimmed near 70, got {}", tr);
    }

    #[test]
    fn test_extend_border_xdrop_rev_matches_reversed_forward() {
        let mut rng = Rng(888777);
        let motif: Vec<i8> = (0..50).map(|_| (rng.next_u32() % 4) as i8).collect();
        let flank: Vec<i8> = (0..300).map(|_| (rng.next_u32() % 4) as i8).collect();
        let tr = simulate_tr(&motif, 12, 0.10, 555666);

        let mut encoded = Vec::new();
        encoded.extend_from_slice(&flank);
        encoded.extend_from_slice(&tr);
        let anchor_len = 80;
        let end_pos_excl = encoded.len();

        let rev_motif: Vec<i8> = motif.iter().copied().rev().collect();
        let rev_slice: Vec<i8> = encoded[..end_pos_excl].iter().copied().rev().collect();
        let strict = ScoringParams::scan_default();

        let expected = extend_border_xdrop(&rev_slice, &rev_motif, anchor_len, &strict, 120, 60, None);
        let actual = extend_border_xdrop_rev(&encoded, end_pos_excl, &rev_motif, anchor_len, &strict, 120, 60, None);
        assert_eq!(actual, expected);
    }

    #[test]
    fn test_checkpointed_banded_matches_forward_banded() {
        let mut rng = Rng(121212);
        let motif: Vec<i8> = (0..200).map(|_| (rng.next_u32() % 4) as i8).collect();
        let seq = simulate_tr(&motif, 10, 0.12, 343434);
        let params = ScoringParams::scan_default();
        let bw = adaptive_band_width(motif.len());
        assert!(bw.is_some());

        let fwd = cyclic_dp_forward_2row(&seq, &motif, &params, bw);
        let ckpt = cyclic_dp_align_checkpointed_banded(&seq, &motif, &params, 128, bw);
        assert_eq!(ckpt.score, fwd.score);
        assert!(ckpt.copy_number >= 9.0);
    }

    #[test]
    fn test_slice_alignment_ops_matches_trimmed_score_and_cigar() {
        let motif = encode_seq_bytes(b"ATTGG");
        let flank = encode_seq_bytes(b"GTATTTGTGGCTTTTCCCAA");
        let array = [motif.repeat(10), flank.clone()].concat();
        let mut combined = flank;
        combined.extend_from_slice(&array);
        let params = ScoringParams::scan_default();

        let aln = cyclic_dp_align_checkpointed(&combined, &motif, &params, 64);
        let (tl, tr) = trim_negative_flanks_from_ops(&combined, &aln.ops, &params);
        let sliced = slice_alignment_ops(&combined, &aln, tl, tr, motif.len(), &params);

        let recomputed = cyclic_dp_align_checkpointed(&combined[tl..tr], &motif, &params, 64);
        assert_eq!(sliced.score, recomputed.score);
        assert_eq!(sliced.start_j, recomputed.start_j);
        assert_eq!(sliced.cigar, recomputed.cigar);
    }

    #[test]
    fn test_banded_dp_locks_mid_motif_phase() {
        let mut rng = Rng(20261204);
        let motif: Vec<i8> = (0..200).map(|_| (rng.next_u32() % 4) as i8).collect();
        let mut rotated = Vec::with_capacity(200);
        rotated.extend_from_slice(&motif[100..]);
        rotated.extend_from_slice(&motif[..100]);
        let array = simulate_tr(&rotated, 10, 0.15, 998877);
        let bw = adaptive_band_width(motif.len());
        assert!(bw.is_some());
        let params = ScoringParams::scan_default();

        let fwd = cyclic_dp_forward_2row(&array, &motif, &params, bw);
        let ckpt = cyclic_dp_align_checkpointed_banded(&array, &motif, &params, 128, bw);
        assert_eq!(ckpt.score, fwd.score);
        assert!(
            fwd.score > 1000,
            "expected banded DP to lock mid-motif phase j=100 and score >1000, got {}",
            fwd.score
        );

        let flank: Vec<i8> = (0..400).map(|_| (rng.next_u32() % 4) as i8).collect();
        let mut combined = Vec::with_capacity(flank.len() + array.len());
        combined.extend_from_slice(&flank);
        combined.extend_from_slice(&array);
        let rev_motif: Vec<i8> = motif.iter().copied().rev().collect();
        let bwd = extend_border_xdrop_rev(
            &combined,
            combined.len(),
            &rev_motif,
            200,
            &params,
            400,
            400,
            bw,
        );
        assert!(
            bwd.extend_len >= array.len() - 30 && bwd.extend_len <= array.len() + 30,
            "expected reverse X-drop to extend through full array (~{}), got {}",
            array.len(),
            bwd.extend_len
        );
    }

    #[test]
    fn test_banded_dp_recovers_after_random_prefix() {
        let mut rng = Rng(20261205);
        let prefix: Vec<i8> = (0..80).map(|_| (rng.next_u32() % 4) as i8).collect();
        let motif: Vec<i8> = (0..250).map(|_| (rng.next_u32() % 4) as i8).collect();
        let mut seq = Vec::with_capacity(prefix.len() + 2 * motif.len());
        seq.extend_from_slice(&prefix);
        seq.extend_from_slice(&motif);
        seq.extend_from_slice(&motif);

        let bw = adaptive_band_width(motif.len());
        assert!(bw.is_some());
        let params = ScoringParams::scan_default();

        let unbanded = cyclic_dp_forward_2row(&seq, &motif, &params, None);
        let banded = cyclic_dp_forward_2row(&seq, &motif, &params, bw);
        let ckpt = cyclic_dp_align_checkpointed_banded(&seq, &motif, &params, 128, bw);
        assert_eq!(banded.score, unbanded.score);
        assert_eq!(ckpt.score, unbanded.score);
    }

    #[test]
    fn test_extend_border_xdrop_resume_matches_full() {
        let mut rng = Rng(20261206);
        let motif: Vec<i8> = (0..180).map(|_| (rng.next_u32() % 4) as i8).collect();
        let mut seq = simulate_tr(&motif, 20, 0.08, 4242);
        // Inject homopolymer run and 'N' bases near a split boundary, plus random middle flank,
        // and trailing TR block so both forward and reverse traverse past split_row=300 and then drop.
        seq.splice(250..250, [0i8; 9]);
        seq[600] = 4; // N
        let flank: Vec<i8> = (0..600).map(|_| (rng.next_u32() % 4) as i8).collect();
        seq.extend_from_slice(&flank);
        let rev_motif_seed: Vec<i8> = motif.iter().copied().rev().collect();
        let tail_tr = simulate_tr(&motif, 6, 0.05, 5151);
        seq.extend_from_slice(&tail_tr);

        let params = ScoringParams::scan_default();
        let bw = adaptive_band_width(motif.len());
        let split_row = 300usize;

        for reverse_seq in [false, true] {
            let active_motif = if reverse_seq { &rev_motif_seed } else { &motif };
            for &band in &[None, bw] {
                for &anchor_end in &[0usize, 120usize] {
                    let full = if reverse_seq {
                        extend_border_xdrop_rev(
                            &seq,
                            seq.len(),
                            active_motif,
                            anchor_end,
                            &params,
                            240,
                            360,
                            band,
                        )
                    } else {
                        extend_border_xdrop(
                            &seq,
                            active_motif,
                            anchor_end,
                            &params,
                            240,
                            360,
                            band,
                        )
                    };

                    // Run prefix [0..split_row) matching early X-drop exit.
                    let n = seq.len();
                    let m = active_motif.len();
                    let mut prev_m = vec![0i32; m];
                    let mut prev_i = vec![NEG_INF; m];
                    let mut prev_d = vec![NEG_INF; m];
                    let mut curr_m = vec![NEG_INF; m];
                    let mut curr_i = vec![NEG_INF; m];
                    let mut curr_d = vec![NEG_INF; m];
                    let mut row_best_j = 0usize;
                    let mut band_state = BandLockState::new(m, band, &params);
                    let mut anchor_score = 0i32;
                    let mut peak_score = NEG_INF;
                    let mut peak_pos = anchor_end.min(n);
                    let mut min_after = i32::MAX;
                    let mut run_len = 1i32;
                    let mut prev_b = -2i8;
                    let mut stopped_early = false;
                    for i in 0..split_row {
                        let si = if reverse_seq { seq[n - 1 - i] } else { seq[i] };
                        if i > 0 && si == prev_b && si >= 0 {
                            run_len += 1;
                        } else {
                            run_len = 1;
                        }
                        prev_b = si;
                        let (go_i, ge_i) = scaled_gap_at(run_len, &params);
                        let row_bw = band_state.before_row(band);
                        let center = (row_best_j + 1) % m;
                        let (rs, rj, _) = step_dp_row(
                            si,
                            go_i,
                            ge_i,
                            active_motif,
                            &params,
                            &prev_m,
                            &prev_i,
                            &prev_d,
                            &mut curr_m,
                            &mut curr_i,
                            &mut curr_d,
                            center,
                            row_bw,
                        );
                        band_state.after_row(rs);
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
                            } else if peak_score - rs > 240 || (pos_1based - peak_pos) > 360 {
                                stopped_early = true;
                                break;
                            }
                        }
                        std::mem::swap(&mut prev_m, &mut curr_m);
                        std::mem::swap(&mut prev_i, &mut curr_i);
                        std::mem::swap(&mut prev_d, &mut curr_d);
                    }
                    assert!(
                        !stopped_early,
                        "test fixture should stay alive past split_row (rev={reverse_seq})"
                    );
                    let resumed = extend_border_xdrop_resume(
                        &seq,
                        reverse_seq,
                        active_motif,
                        anchor_end,
                        &params,
                        240,
                        360,
                        band,
                        split_row,
                        prev_m,
                        prev_i,
                        prev_d,
                        band_state.cur_s,
                        band_state.min_s,
                        row_best_j,
                        band_state.locked,
                        anchor_score,
                        peak_score,
                        peak_pos,
                        min_after,
                        run_len,
                        prev_b,
                        band_state.band_peak_s,
                        band_state.unlocked_rows,
                    );
                    assert_eq!(
                        resumed, full,
                        "resume mismatch (rev={reverse_seq}, band={band:?}, anchor={anchor_end})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_extend_border_xdrop_prefix_then_resume_matches_full() {
        let mut motif = simulate_tr(&[0, 1, 2, 3, 0, 2, 1, 3], 1, 0.0, 991);
        while motif.len() < 140 {
            motif.extend_from_slice(&[0, 0, 0, 1, 2, 3, 4 % 4, 1]);
        }
        motif.truncate(140);
        // Repeat array + homopolymer + N bases + random flank
        let mut seq = simulate_tr(&motif, 8, 0.04, 4242);
        seq.extend_from_slice(&[0; 25]);
        seq.extend_from_slice(&[-1; 5]);
        let flank = simulate_tr(&[3, 2, 1, 0, 1, 3, 2], 400, 0.45, 7777);
        seq.extend_from_slice(&flank);
        let tail_tr = simulate_tr(&motif, 8, 0.04, 8888);
        seq.extend_from_slice(&tail_tr);

        let rev_motif: Vec<i8> = motif.iter().copied().rev().collect();
        let params = ScoringParams::scan_default();
        let bw = adaptive_band_width(motif.len());

        for reverse_seq in [false, true] {
            let active_motif = if reverse_seq { &rev_motif } else { &motif };
            for &band in &[None, bw] {
                for &anchor_end in &[0usize, 120usize] {
                    let full = if reverse_seq {
                        extend_border_xdrop_rev(
                            &seq,
                            seq.len(),
                            active_motif,
                            anchor_end,
                            &params,
                            240,
                            360,
                            band,
                        )
                    } else {
                        extend_border_xdrop(
                            &seq,
                            active_motif,
                            anchor_end,
                            &params,
                            240,
                            360,
                            band,
                        )
                    };
                    // Test both early termination (max_rows > seq.len()) and mid-array suspension.
                    for &max_rows in &[320usize, 1200usize, seq.len() + 64] {
                        let got = match extend_border_xdrop_prefix(
                            &seq,
                            reverse_seq,
                            active_motif,
                            anchor_end,
                            &params,
                            240,
                            360,
                            band,
                            max_rows,
                        ) {
                            ExtendPrefixOutcome::Done(r) => r,
                            ExtendPrefixOutcome::Suspended(st) => extend_border_xdrop_resume(
                                &seq,
                                reverse_seq,
                                active_motif,
                                anchor_end,
                                &params,
                                240,
                                360,
                                band,
                                st.start_row,
                                st.prev_m,
                                st.prev_i,
                                st.prev_d,
                                st.cur_s,
                                st.min_s,
                                st.row_best_j,
                                st.locked,
                                st.anchor_score,
                                st.peak_score,
                                st.peak_pos,
                                st.min_after,
                                st.run_len,
                                st.prev_b,
                                st.band_peak_s,
                                st.unlocked_rows,
                            ),
                        };
                        assert_eq!(
                            got, full,
                            "prefix+resume mismatch (rev={reverse_seq}, band={band:?}, anchor={anchor_end}, max_rows={max_rows})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_streaming_phase3_helpers_match_reference() {
        let params = ScoringParams::scan_default();
        let mut rng = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            ((z ^ (z >> 31)) >> 32) as u32
        };

        let ref_split = |seq: &[i8], ops: &[u8], m: usize| -> (i32, i32) {
            if seq.is_empty() || ops.is_empty() || m == 0 {
                return (0, 0);
            }
            let (go, ge) = compute_scaled_gaps(seq, &params);
            let n = seq.len();
            let mut seq_pos = 0usize;
            let mut motif_adv = 0usize;
            let mut prev_st = 0u8;
            let mut c1 = 0i32;
            let mut tail = 0i32;
            for &op in ops {
                let (delta, adv) = match op {
                    b'=' => { seq_pos += 1; prev_st = 0; (params.match_score, true) }
                    b'X' => { seq_pos += 1; prev_st = 0; (-params.mismatch_penalty, true) }
                    b'I' => {
                        let row = seq_pos.min(n - 1);
                        seq_pos += 1;
                        let pen = if prev_st == 1 { ge[row] } else { go[row] };
                        prev_st = 1;
                        (-pen, false)
                    }
                    b'D' => {
                        let row = seq_pos.saturating_sub(1).min(n - 1);
                        let pen = if prev_st == 2 { ge[row] } else { go[row] };
                        prev_st = 2;
                        (-pen, true)
                    }
                    _ => (0, false),
                };
                if motif_adv < m { c1 += delta; } else { tail += delta; }
                if adv { motif_adv += 1; }
            }
            (c1, tail)
        };

        let ref_trim = |seq: &[i8], ops: &[u8]| -> (usize, usize) {
            let n = seq.len();
            if n == 0 || ops.is_empty() {
                return (0, n);
            }
            let (go, ge) = compute_scaled_gaps(seq, &params);
            let mut cum = vec![0i32];
            let mut seq_pos = 0usize;
            let mut prev_st = 0u8;
            let mut running = 0i32;
            for &op in ops {
                match op {
                    b'=' => { running += params.match_score; seq_pos += 1; prev_st = 0; cum.push(running); }
                    b'X' => { running -= params.mismatch_penalty; seq_pos += 1; prev_st = 0; cum.push(running); }
                    b'I' => {
                        let row = seq_pos.min(n - 1);
                        let pen = if prev_st == 1 { ge[row] } else { go[row] };
                        running -= pen; seq_pos += 1; prev_st = 1; cum.push(running);
                    }
                    b'D' => {
                        let row = seq_pos.saturating_sub(1).min(n - 1);
                        let pen = if prev_st == 2 { ge[row] } else { go[row] };
                        running -= pen; prev_st = 2;
                        if let Some(last) = cum.last_mut() { *last = running; }
                    }
                    _ => {}
                }
            }
            let m_len = cum.len() - 1;
            let mut min_val = cum[0];
            let mut min_idx = 0usize;
            let mut best_gain = i32::MIN;
            let mut best_l = 0usize;
            let mut best_r = m_len;
            for r in 1..=m_len {
                let gain = cum[r] - min_val;
                if gain > best_gain {
                    best_gain = gain;
                    best_l = min_idx;
                    best_r = r;
                }
                if cum[r] < min_val {
                    min_val = cum[r];
                    min_idx = r;
                }
            }
            if best_r <= best_l { (0, n) } else { (best_l, best_r.min(n)) }
        };

        for case in 0..500usize {
            let n = 1 + (next_u32() as usize % 200);
            let mut seq = Vec::with_capacity(n);
            let mut i = 0usize;
            while i < n {
                let b = match next_u32() % 7 {
                    0 => -1i8,
                    _ => (next_u32() % 4) as i8,
                };
                let rep = if (next_u32() % 5) == 0 { 1 + (next_u32() as usize % 6) } else { 1 };
                for _ in 0..rep {
                    if seq.len() < n {
                        seq.push(b);
                    }
                }
                i += rep;
            }
            let mut ops = Vec::new();
            // Inject leading deletions on even cases and only-deletion edge cases.
            if case % 50 == 0 {
                ops.extend_from_slice(&[b'D', b'D']);
            } else if case % 2 == 0 {
                ops.push(b'D');
            }
            if case % 50 != 0 {
                let mut consumed = 0usize;
                while consumed < n {
                    let r = next_u32() % 20;
                    if r < 11 {
                        ops.push(b'=');
                        consumed += 1;
                    } else if r < 15 {
                        ops.push(b'X');
                        consumed += 1;
                    } else if r < 17 {
                        ops.push(b'I');
                        consumed += 1;
                    } else {
                        ops.push(b'D');
                        if next_u32() % 3 == 0 {
                            ops.push(b'D');
                        }
                    }
                }
                if case % 3 == 0 {
                    ops.extend_from_slice(&[b'D', b'D']);
                }
            }
            let m = 1 + (next_u32() as usize % 30);
            assert_eq!(
                split_copy1_and_tail_score(&seq, &ops, m, &params),
                ref_split(&seq, &ops, m),
                "split mismatch on case {case}"
            );
            assert_eq!(
                trim_negative_flanks_from_ops(&seq, &ops, &params),
                ref_trim(&seq, &ops),
                "trim mismatch on case {case}"
            );
            let full_aln = AlignmentResult {
                score: 0,
                start_j: (next_u32() as usize) % m,
                ops: ops.clone(),
                cigar: String::new(),
                copy_number: 1.0,
                pct_matches: 100,
                pct_indels: 0,
            };
            let tl = (next_u32() as usize) % n;
            let tr = tl + 1 + ((next_u32() as usize) % (n - tl));
            let sliced = slice_alignment_ops_no_cigar(&seq, &full_aln, tl, tr, m, &params);
            let sub = &seq[tl..tr];
            let expected_s = ref_split(sub, &sliced.ops, usize::MAX);
            assert_eq!(
                sliced.score,
                expected_s.0 + expected_s.1,
                "slice score mismatch on case {case}"
            );
        }
    }

    #[test]
    fn test_band_lock_thresholds_scale_invariance() {
        let base = ScoringParams::scan_default();
        let (lg1, ud1) = band_lock_thresholds(&base);
        assert_eq!((lg1, ud1), (20, 95));

        for scale in [2, 5] {
            let scaled = ScoringParams {
                match_score: base.match_score * scale,
                mismatch_penalty: base.mismatch_penalty * scale,
                gap_open_penalty: base.gap_open_penalty * scale,
                gap_extend_penalty: base.gap_extend_penalty * scale,
                ..base
            };
            let (lg_s, ud_s) = band_lock_thresholds(&scaled);
            assert_eq!(lg_s, lg1 * scale, "lock_gain scale invariance failed");
            assert_eq!(ud_s, ud1 * scale, "unlock_drop scale invariance failed");
        }
    }

    #[test]
    fn test_dynamic_band_unlock_recovers_midarray_indel() {
        // Synthetic m=340 repeat (bw=37) with a 45bp deletion (> bw) in copy 6,
        // followed by 8 clean copies. Dynamic band unlock should re-acquire phase
        // instead of stalling on the wrong diagonal for the remaining array.
        let mut motif = Vec::with_capacity(340);
        let mut seed: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..340 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            motif.push(((seed >> 62) & 3) as i8);
        }
        assert_eq!(motif.len(), 340);
        let bw = adaptive_band_width(motif.len());
        assert_eq!(bw, Some(37));

        let mut seq = Vec::new();
        for _ in 0..5 {
            seq.extend_from_slice(&motif);
        }
        // 45bp deletion (> bw=37) in copy 6, keeping total cost within x_drop
        seq.extend_from_slice(&motif[45..]);
        for _ in 0..8 {
            seq.extend_from_slice(&motif);
        }

        let params = ScoringParams::scan_default();
        let exact = cyclic_dp_align_checkpointed(&seq, &motif, &params, 512);
        let pass1 = cyclic_dp_pass1_checkpoints_banded(&seq, &motif, &params, 512, bw);
        let unbanded_rows: Vec<usize> = pass1
            .row_centers
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| ((c & ROW_UNBANDED_FLAG) != 0).then_some(i))
            .collect();
        let banded = cyclic_dp_align_checkpointed_banded(&seq, &motif, &params, 512, bw);
        assert!(
            banded.score >= (exact.score as f64 * 0.90) as i32 && banded.pct_matches >= 90,
            "dynamic band unlock should recover post-deletion array: exact={}, banded={} (m%={}), unbanded_count={}, head={:?}, tail={:?}",
            exact.score,
            banded.score,
            banded.pct_matches,
            unbanded_rows.len(),
            &unbanded_rows[..unbanded_rows.len().min(60)],
            &unbanded_rows[unbanded_rows.len().saturating_sub(30)..]
        );

        let fwd_ext = extend_border_xdrop(&seq, &motif, 120, &params, 540, 1020, bw);
        assert_eq!(
            fwd_ext.extend_len,
            seq.len(),
            "dynamic band unlock should extend through 45bp deletion to full seq len"
        );
    }
}
