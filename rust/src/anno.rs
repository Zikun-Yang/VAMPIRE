//! VAMPIRE v2 complete in-memory parallel tandem repeat annotation engine.
//!
//! Architecture:
//! - Track A (arbitrary-k DBG) + Track B (consensus-guided monomer slicing & variant retention)
//! - Double-strand symmetric `polish_motif` + `_try_cut` + RC-equivalence deduplication
//! - B-state local-entry cyclic roll-motif DP with packed 1-byte traceback (zero bleed-through)
//! - Exact `start_j`-preserving per-copy splitting (no fake MIN_PARTIAL deletion refunds)
//! - Rayon parallel windowing & exact shared-boundary overlap stitching
//! - 0-background `run_dp` weighted interval scheduling + short-internal-partial-copy rescue
//! - Seamless `valid2raw` coordinate restoration & exact `.` (`{len}N`) gap emission

use std::cmp::Ordering;

use rayon::ThreadPoolBuilder;
use rayon::prelude::*;

use crate::dbg::{
    DbgConfig, DiscoveredMotif, FastMap, FastSet, adaptive_tail_pad, auto_select_ksize,
    canonicalize_and_fold, discover_motifs_track_b, find_motifs_dbg, strand_canonical_key,
};
use crate::dp::{
    NEG_INF, ScoringParams, base_score, compute_scaled_gaps, ops_to_cigar,
};
use crate::seq::{booth_canonicalize, encode_seq_bytes, reverse_complement};

#[derive(Clone, Debug)]
pub struct AnnoConfig {
    pub ksize: usize,
    pub motifnum: usize,
    pub kratio: f64,
    pub kmin: usize,
    pub lmin: Option<usize>,
    pub lmax: Option<usize>,
    pub seq_win_size: usize,
    pub seq_ovlp_size: usize,
    pub auto: bool,
    pub no_denovo: bool,
    pub force: bool,
    pub reverse: bool,
    pub annotation_min_similarity: f64,
    pub finding_min_similarity: f64,
    pub scoring: ScoringParams,
    pub threads: usize,
    pub gpu: bool,
    pub gpu_strict: bool,
}

impl Default for AnnoConfig {
    fn default() -> Self {
        Self {
            ksize: 9,
            motifnum: 100,
            kratio: 0.0,
            kmin: 1,
            lmin: None,
            lmax: None,
            seq_win_size: 5000,
            seq_ovlp_size: 1000,
            auto: true,
            no_denovo: false,
            force: false,
            reverse: false,
            annotation_min_similarity: 0.6,
            finding_min_similarity: 0.5,
            scoring: ScoringParams::anno_default(),
            threads: 1,
            gpu: false,
            gpu_strict: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnnoMotif {
    pub id: usize,
    pub motif: String,
    pub copy_number: f64,
    pub label: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnoDist {
    pub target: usize,
    pub query: usize,
    pub distance: usize,
    pub is_rc: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AnnoRow {
    pub chrom: String,
    pub length: usize,
    pub start: usize,       // 1-based closed
    pub end: usize,         // 1-based closed
    pub motif: String,      // motif id decimal string or "."
    pub orientation: String, // "+", "-", or "."
    pub sequence: String,
    pub score: i32,
    pub cigar: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct AnnoConciseRow {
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

#[derive(Clone, Debug, Default)]
pub struct AnnoResult {
    pub motifs: Vec<AnnoMotif>,
    pub distances: Vec<AnnoDist>,
    pub annotations: Vec<AnnoRow>,
    pub concise: Vec<AnnoConciseRow>,
    pub auto_ksize: usize,
}

/// Standard Levenshtein edit distance between two ASCII byte slices using 2-row DP.
#[inline]
pub fn levenshtein_bytes(a: &[u8], b: &[u8]) -> usize {
    let n = a.len();
    let m = b.len();
    if n == 0 {
        return m;
    }
    if m == 0 {
        return n;
    }
    let (shorter, longer) = if m <= n { (b, a) } else { (a, b) };
    let sl = shorter.len();
    let ll = longer.len();
    let mut prev: Vec<usize> = (0..=sl).collect();
    let mut curr = vec![0usize; sl + 1];

    for i in 1..=ll {
        curr[0] = i;
        let li = longer[i - 1];
        for j in 1..=sl {
            let cost = usize::from(li != shorter[j - 1]);
            let del = prev[j] + 1;
            let ins = curr[j - 1] + 1;
            let sub = prev[j - 1] + cost;
            curr[j] = del.min(ins).min(sub);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[sl]
}

/// Compute candidate cyclic rotation shifts of `a` (using doubled `aa`) against `b`.
fn cyclic_candidate_shifts(aa: &[u8], la: usize, bb: &[u8], lb: usize) -> Vec<usize> {
    // Exact full-rotation search up to 128 bp guarantees strict rotation-invariance
    // and symmetry across STRs, VNTRs (e.g. 69 bp WDR7), and moderate monomers.
    if la <= 128 {
        return (0..la).collect();
    }

    // Fast 5-mer diagonal offset histogram for la > 128
    let mut b_pos: [Vec<usize>; 1024] = std::array::from_fn(|_| Vec::new());
    let encode5 = |s: &[u8], i: usize| -> Option<usize> {
        let mut v = 0usize;
        for &c in &s[i..i + 5] {
            let b = match c {
                b'A' | b'a' => 0,
                b'C' | b'c' => 1,
                b'G' | b'g' => 2,
                b'T' | b't' => 3,
                _ => return None,
            };
            v = (v << 2) | b;
        }
        Some(v)
    };
    if lb >= 5 {
        for j in 0..=lb - 5 {
            if let Some(k) = encode5(bb, j) {
                b_pos[k].push(j);
            }
        }
    }
    let mut votes = vec![0u32; la];
    for i in 0..la {
        if let Some(k) = encode5(aa, i) {
            for &j in &b_pos[k] {
                let shift = (i + la - (j % la)) % la;
                votes[shift] = votes[shift].saturating_add(1);
            }
        }
    }

    let mut shifts: Vec<(u32, usize)> = votes
        .iter()
        .enumerate()
        .filter(|&(_, &v)| v > 0)
        .map(|(r, &v)| (v, r))
        .collect();
    shifts.sort_unstable_by(|x, y| y.0.cmp(&x.0).then_with(|| x.1.cmp(&y.1)));

    let top_seeds: Vec<usize> = shifts.into_iter().take(6).map(|(_, r)| r).collect();
    let pad = la.abs_diff(lb).clamp(2, 6);
    let mut cand_r: Vec<usize> = Vec::new();
    for r in top_seeds {
        for d in 0..=pad {
            for cand in [(r + d) % la, (r + la - (d % la)) % la] {
                if !cand_r.contains(&cand) {
                    cand_r.push(cand);
                }
            }
        }
    }
    if !cand_r.contains(&0) {
        cand_r.push(0);
    }
    if cand_r.len() < 4 {
        let step = (la / 8).max(1);
        for r in (0..la).step_by(step) {
            if !cand_r.contains(&r) {
                cand_r.push(r);
            }
        }
    }
    cand_r
}

/// Cyclic rotation-invariant edit distance `(min_distance, best_phase_shift)`.
/// Tests all cyclic rotations of `a` for motifs up to `la <= 128`, and uses 5-mer offset
/// candidate pruning with neighborhood refinement for longer motifs (`la > 128`).
pub fn cyclic_edit_distance(a: &str, b: &str) -> (usize, usize) {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let la = ab.len();
    let lb = bb.len();
    if la == 0 {
        return (lb, 0);
    }
    if lb == 0 {
        return (la, 0);
    }
    if ab == bb {
        return (0, 0);
    }

    // Build doubled `aa` so `aa[r..r+la]` is zero-alloc rotation by `r`
    let mut aa = Vec::with_capacity(la * 2);
    aa.extend_from_slice(ab);
    aa.extend_from_slice(ab);

    let cand_r = cyclic_candidate_shifts(&aa, la, bb, lb);
    let mut best_dist = usize::MAX;
    let mut best_shift = 0usize;
    for r in cand_r {
        let rot = &aa[r..r + la];
        let d = levenshtein_bytes(rot, bb);
        if d < best_dist {
            best_dist = d;
            best_shift = r;
            if d == 0 {
                break;
            }
        }
    }
    (best_dist, best_shift)
}

/// Double-strand cyclic edit distance: returns `(best_dist, is_rc)`.
#[inline]
pub fn cyclic_edit_distance_ds(a: &str, b: &str) -> (usize, bool) {
    let (d_fwd, _) = cyclic_edit_distance(a, b);
    if d_fwd == 0 {
        return (0, false);
    }
    let rc_a = reverse_complement(a);
    let (d_rev, _) = cyclic_edit_distance(&rc_a, b);
    if d_rev < d_fwd {
        (d_rev, true)
    } else {
        (d_fwd, false)
    }
}

/// Compute phase difference between two motifs on the positive strand: `m1 ≈ m2[phase..] + m2[..phase]`.
pub fn phase_difference(m1: &str, m2: &str) -> usize {
    cyclic_edit_distance(m2, m1).1
}

/// Compute pairwise distance table sorted by `(distance ASC, sum_copyNumber ASC, target ASC, query ASC)`.
pub fn compute_motif_distances_rs_with_gpu(
    motifs: &[AnnoMotif],
    threads: usize,
    gpu_backend: Option<&crate::cuda::CudaBackend>,
) -> Vec<AnnoDist> {
    let n = motifs.len();
    if n == 0 {
        return Vec::new();
    }
    let mut pairs: Vec<(usize, usize, bool)> = Vec::with_capacity(n * n);
    for i in 0..n {
        pairs.push((i, i, true));
        for j in (i + 1)..n {
            pairs.push((i, j, false));
            pairs.push((i, j, true));
        }
    }

    let rc_motifs: Vec<String> = motifs.iter().map(|m| reverse_complement(&m.motif)).collect();
    let eff_threads = threads.max(1);
    let run_in_pool = |f: &(dyn Fn() -> Vec<AnnoDist> + Sync)| -> Vec<AnnoDist> {
        if eff_threads <= 1 {
            f()
        } else {
            rayon::ThreadPoolBuilder::new()
                .num_threads(eff_threads)
                .build()
                .map(|pool| pool.install(f))
                .unwrap_or_else(|_| f())
        }
    };
    let mut out_opt: Option<Vec<AnnoDist>> = None;

    if let Some(backend) = gpu_backend {
        let mut raw_buf: Vec<u8> = Vec::new();
        let mut a_offs: Vec<(u32, u32)> = Vec::with_capacity(n); // (off_doubled, la)
        for m in motifs {
            let ab = m.motif.as_bytes();
            let off = raw_buf.len() as u32;
            raw_buf.extend_from_slice(ab);
            raw_buf.extend_from_slice(ab);
            a_offs.push((off, ab.len() as u32));
        }
        let mut b_fwd_offs: Vec<(u32, u32)> = Vec::with_capacity(n);
        for m in motifs {
            let bb = m.motif.as_bytes();
            let off = raw_buf.len() as u32;
            raw_buf.extend_from_slice(bb);
            b_fwd_offs.push((off, bb.len() as u32));
        }
        let mut b_rc_offs: Vec<(u32, u32)> = Vec::with_capacity(n);
        for rc_s in &rc_motifs {
            let rb = rc_s.as_bytes();
            let off = raw_buf.len() as u32;
            raw_buf.extend_from_slice(rb);
            b_rc_offs.push((off, rb.len() as u32));
        }

        let map_pair = |&(i, j, is_rc): &(usize, usize, bool)| {
            let ab = motifs[i].motif.as_bytes();
            let bb = if is_rc {
                rc_motifs[j].as_bytes()
            } else {
                motifs[j].motif.as_bytes()
            };
            if ab.is_empty() || bb.is_empty() || ab == bb || bb.len() > crate::cuda::MAX_GPU_EDIT_LEN {
                return (0, Vec::new(), 0);
            }
            let aa_off = a_offs[i].0 as usize;
            let aa = &raw_buf[aa_off..aa_off + ab.len() * 2];
            let shifts = cyclic_candidate_shifts(aa, ab.len(), bb, bb.len());
            let work = (ab.len() as u64) * (bb.len() as u64) * (shifts.len() as u64);
            (bb.len(), shifts, work)
        };
        let per_pair: Vec<(usize, Vec<usize>, u64)> = if eff_threads <= 1 {
            pairs.iter().map(map_pair).collect()
        } else {
            rayon::ThreadPoolBuilder::new()
                .num_threads(eff_threads)
                .build()
                .map(|pool| pool.install(|| pairs.par_iter().map(map_pair).collect()))
                .unwrap_or_else(|_| pairs.iter().map(map_pair).collect())
        };

        let total_work: u64 = per_pair.iter().map(|x| x.2).sum();
        if total_work >= crate::cuda::gpu_min_cells(5_000_000) {
            let mut cands: Vec<crate::cuda::EditDistCandidateGpu> = Vec::new();
            let mut gpu_pair_indices: Vec<usize> = Vec::new();
            let mut max_lb = 0usize;
            for (pidx, (lb, shifts, _)) in per_pair.iter().enumerate() {
                if shifts.is_empty() {
                    continue;
                }
                let (i, j, is_rc) = pairs[pidx];
                let (a_off, la) = a_offs[i];
                let (b_off, lb_u) = if is_rc { b_rc_offs[j] } else { b_fwd_offs[j] };
                let gpu_pi = gpu_pair_indices.len() as u32;
                gpu_pair_indices.push(pidx);
                max_lb = max_lb.max(*lb);
                for &r in shifts {
                    cands.push(crate::cuda::EditDistCandidateGpu {
                        pair_idx: gpu_pi,
                        a_off,
                        la,
                        b_off,
                        lb: lb_u,
                        shift_r: r as u32,
                    });
                }
            }
            if let Ok(gpu_dists) =
                backend.cyclic_edit_dist_batch(&raw_buf, &cands, gpu_pair_indices.len(), max_lb)
            {
                let mut map_dist = vec![usize::MAX; pairs.len()];
                for (gi, &pidx) in gpu_pair_indices.iter().enumerate() {
                    map_dist[pidx] = gpu_dists[gi];
                }
                let built = run_in_pool(&|| {
                    let build_one = |(pidx, &(i, j, is_rc)): (usize, &(usize, usize, bool))| {
                        let d = if map_dist[pidx] != usize::MAX {
                            map_dist[pidx]
                        } else {
                            let q = if is_rc {
                                rc_motifs[j].as_str()
                            } else {
                                motifs[j].motif.as_str()
                            };
                            cyclic_edit_distance(&motifs[i].motif, q).0
                        };
                        AnnoDist {
                            target: i,
                            query: j,
                            distance: d,
                            is_rc,
                        }
                    };
                    if eff_threads <= 1 {
                        pairs.iter().enumerate().map(build_one).collect()
                    } else {
                        pairs.par_iter().enumerate().map(build_one).collect()
                    }
                });
                out_opt = Some(built);
            }
        }
    }

    let mut out: Vec<AnnoDist> = if let Some(v) = out_opt {
        v
    } else {
        let calc_pair = |(i, j, is_rc): &(usize, usize, bool)| -> AnnoDist {
            let q = if *is_rc {
                rc_motifs[*j].as_str()
            } else {
                motifs[*j].motif.as_str()
            };
            let (d, _) = cyclic_edit_distance(&motifs[*i].motif, q);
            AnnoDist {
                target: *i,
                query: *j,
                distance: d,
                is_rc: *is_rc,
            }
        };

        if eff_threads > 1 && pairs.len() > 16 {
            run_in_pool(&|| pairs.par_iter().map(calc_pair).collect())
        } else {
            pairs.iter().map(calc_pair).collect()
        }
    };

    out.sort_unstable_by(|a, b| {
        let sum_a = motifs[a.target].copy_number + motifs[a.query].copy_number;
        let sum_b = motifs[b.target].copy_number + motifs[b.query].copy_number;
        a.distance
            .cmp(&b.distance)
            .then_with(|| sum_a.partial_cmp(&sum_b).unwrap_or(Ordering::Equal))
            .then_with(|| a.target.cmp(&b.target))
            .then_with(|| a.query.cmp(&b.query))
            .then_with(|| a.is_rc.cmp(&b.is_rc))
    });
    out
}

#[derive(Clone, Debug)]
struct CandidatePoolEntry {
    seq: String, // Canonical ACGT uppercase
    label: String,
    support: usize,
}

/// Double-strand symmetric motif polishing:
/// - Matches de novo motifs against reference database (checking BOTH forward AND RC when `reverse` is true)
/// - Keeps UNKNOWN label if unmatched, ref label if matched >= `finding_min_similarity`
/// - Replaces with ref sequence when `--force` is true (preserving matched orientation before dedup)
/// - Splits exact periodic repeats & concatenations of higher-support motifs
/// - Deduplicates canonically (and under RC equivalence when `--reverse` is enabled, WITHOUT dropping `-` search!)
fn polish_candidate_motifs(
    denovo: Vec<DiscoveredMotif>,
    ref_motifs: &[(String, String)],
    cfg: &AnnoConfig,
) -> Vec<CandidatePoolEntry> {
    let mut prepped_refs: Vec<(String, String)> = Vec::new(); // (label, fwd_canon)
    for (lbl, seq) in ref_motifs {
        let clean: String = seq
            .bytes()
            .filter_map(|b| {
                let u = b.to_ascii_uppercase();
                matches!(u, b'A' | b'C' | b'G' | b'T').then_some(u as char)
            })
            .collect();
        if clean.is_empty() {
            continue;
        }
        let fwd_c = booth_canonicalize(&clean);
        prepped_refs.push((lbl.clone(), fwd_c));
    }

    if cfg.no_denovo {
        // Pure reference mode: filter optional lmin/lmax and deduplicate canonically/RC
        let mut seen: FastSet<String> = FastSet::default();
        let mut out = Vec::new();
        for (lbl, fwd_c) in prepped_refs {
            if let Some(mn) = cfg.lmin {
                if fwd_c.len() < mn {
                    continue;
                }
            }
            if let Some(mx) = cfg.lmax {
                if fwd_c.len() > mx {
                    continue;
                }
            }
            let key = strand_canonical_key(&fwd_c, cfg.reverse);
            if seen.insert(key.clone()) {
                out.push(CandidatePoolEntry {
                    seq: if cfg.reverse { key } else { fwd_c },
                    label: lbl,
                    support: 1,
                });
            }
        }
        return out;
    }

    // Match each de novo motif against reference motifs (symmetrically on both strands if reverse)
    let mut polished: Vec<CandidatePoolEntry> = Vec::with_capacity(denovo.len());
    for dm in denovo {
        let mut seq = canonicalize_and_fold(&dm.seq, true);
        if seq.is_empty() {
            continue;
        }
        let mut label = "UNKNOWN".to_string();

        if !prepped_refs.is_empty() {
            let mut best_sim = -1.0_f64;
            let mut best_ref_lbl = "";
            let mut best_ref_seq = "";
            let mut best_is_rc = false;

            let rc_seq = if cfg.reverse {
                Some(booth_canonicalize(&reverse_complement(&seq)))
            } else {
                None
            };

            for (rlbl, rfwd) in &prepped_refs {
                let max_l = seq.len().max(rfwd.len());
                if max_l == 0 {
                    continue;
                }
                let min_l = seq.len().min(rfwd.len());
                // Length difference bound avoids unnecessary DP
                if (min_l as f64) / (max_l as f64) < cfg.finding_min_similarity {
                    continue;
                }
                let (d_fwd, _) = cyclic_edit_distance(&seq, rfwd);
                let sim_fwd = 1.0 - (d_fwd as f64) / (max_l as f64);
                if sim_fwd > best_sim {
                    best_sim = sim_fwd;
                    best_ref_lbl = rlbl.as_str();
                    best_ref_seq = rfwd.as_str();
                    best_is_rc = false;
                }
                if let Some(ref rc_s) = rc_seq {
                    let (d_rev, _) = cyclic_edit_distance(rc_s, rfwd);
                    let sim_rev = 1.0 - (d_rev as f64) / (max_l as f64);
                    if sim_rev > best_sim {
                        best_sim = sim_rev;
                        best_ref_lbl = rlbl.as_str();
                        best_ref_seq = rfwd.as_str();
                        best_is_rc = true;
                    }
                }
            }

            if best_sim >= cfg.finding_min_similarity {
                label = best_ref_lbl.to_string();
                if cfg.force {
                    seq = best_ref_seq.to_string();
                } else if best_is_rc && cfg.reverse {
                    // Canonicalize onto matched ref strand first before RC-equivalence folding
                    seq = booth_canonicalize(&reverse_complement(&seq));
                }
            }
        }

        polished.push(CandidatePoolEntry {
            seq,
            label,
            support: dm.support,
        });
    }

    // Deduplicate canonically / under RC-equivalence (preserving highest support & ref label)
    polished.sort_unstable_by(|a, b| b.support.cmp(&a.support).then_with(|| a.seq.cmp(&b.seq)));
    let mut merged: FastMap<String, CandidatePoolEntry> = FastMap::default();
    let mut order: Vec<String> = Vec::new();
    for entry in polished {
        let key = if cfg.reverse {
            strand_canonical_key(&entry.seq, true)
        } else {
            entry.seq.clone()
        };
        if let Some(prev) = merged.get_mut(&key) {
            prev.support = prev.support.saturating_add(entry.support);
            if prev.label == "UNKNOWN" && entry.label != "UNKNOWN" {
                prev.label = entry.label;
                if cfg.force {
                    prev.seq = entry.seq;
                }
            }
        } else {
            order.push(key.clone());
            merged.insert(
                key.clone(),
                CandidatePoolEntry {
                    seq: if cfg.force { entry.seq } else { key },
                    label: entry.label,
                    support: entry.support,
                },
            );
        }
    }

    // Concatemer cut check: drop low-support longer motifs (`e.support * 3 < max_sup`)
    // that are exact tilings of shorter high-support motifs, while keeping genuine heterodimer
    // repeats whose support is comparable to their components.
    let max_sup = order
        .iter()
        .map(|k| merged[k].support)
        .max()
        .unwrap_or(1);
    let short_set: Vec<String> = order
        .iter()
        .filter_map(|k| {
            let e = &merged[k];
            (e.seq.len() <= 200).then(|| e.seq.clone())
        })
        .collect();

    let mut final_list = Vec::with_capacity(order.len());
    for k in order {
        let e = merged.remove(&k).unwrap();
        if e.seq.len() >= 8
            && e.label == "UNKNOWN"
            && ((cfg.reverse && is_single_motif_rc_concatemer(&e.seq, &short_set))
                || ((e.support == 1 || e.support.saturating_mul(3) < max_sup)
                    && is_exact_concatemer(&e.seq, &short_set, cfg.reverse)))
        {
            continue;
        }
        final_list.push(e);
    }

    if final_list.len() > cfg.motifnum {
        final_list.truncate(cfg.motifnum);
    }
    final_list
}

/// Check if `seq` (under any cyclic rotation) is an exact tiling of a single shorter motif `p`
/// in `pool` and its reverse complement `rc(p)` (i.e. an `M + rc(M)` inverted dimer/concatemer artifact).
fn is_single_motif_rc_concatemer(seq: &str, pool: &[String]) -> bool {
    let n = seq.len();
    if n < 8 {
        return false;
    }
    let doubled = format!("{seq}{seq}");
    let db = doubled.as_bytes();
    for p in pool {
        let pl = p.len();
        if pl < 3 || pl * 2 > n || n % pl != 0 || pl > 64 {
            continue;
        }
        let mut rots: Vec<Vec<u8>> = Vec::with_capacity(pl * 2);
        let dp = format!("{p}{p}");
        for r in 0..pl {
            rots.push(dp.as_bytes()[r..r + pl].to_vec());
        }
        let rc_p = reverse_complement(p);
        let drc = format!("{rc_p}{rc_p}");
        for r in 0..pl {
            rots.push(drc.as_bytes()[r..r + pl].to_vec());
        }
        rots.sort_unstable();
        rots.dedup();

        for start in 0..pl {
            let candidate = &db[start..start + n];
            if candidate
                .chunks_exact(pl)
                .all(|chunk| rots.binary_search_by(|r| r.as_slice().cmp(chunk)).is_ok())
            {
                return true;
            }
        }
    }
    false
}

/// Check if `seq` is an exact tiling of smaller motifs in `pool` (covering cyclic rotations too).
fn is_exact_concatemer(seq: &str, pool: &[String], reverse: bool) -> bool {
    let n = seq.len();
    let mut pieces: Vec<String> = Vec::new();
    for p in pool {
        if p.len() < n && !p.is_empty() {
            pieces.push(p.clone());
            if reverse {
                let rc_p = reverse_complement(p);
                if rc_p != *p {
                    pieces.push(rc_p);
                }
            }
        }
    }
    if pieces.is_empty() {
        return false;
    }

    // Expand piece rotations once for short components
    let mut all_rots: Vec<String> = Vec::new();
    for p in &pieces {
        let pl = p.len();
        if n % pl == 0 || pieces.len() >= 2 {
            let doubled = format!("{p}{p}");
            for r in 0..pl.min(64) {
                all_rots.push(doubled[r..r + pl].to_string());
            }
        }
    }
    all_rots.sort();
    all_rots.dedup();

    let sb = seq.as_bytes();
    let mut dp = vec![false; n + 1];
    dp[0] = true;
    for i in 0..n {
        if !dp[i] {
            continue;
        }
        for pat in &all_rots {
            let pl = pat.len();
            if i + pl <= n && &sb[i..i + pl] == pat.as_bytes() {
                dp[i + pl] = true;
            }
        }
    }
    dp[n]
}

#[derive(Clone, Debug)]
pub(crate) struct LocalSegment {
    pub(crate) start: usize,   // 0-based inclusive in window
    pub(crate) start_j: usize, // initial motif phase at seg.start
    pub(crate) ops: Vec<u8>,
}

/// Segment initiation threshold preventing clustered SNVs/indels in 15%-20% diverged TRs from
/// splitting into micro-gaps, while breaking cleanly on non-repetitive TEs/flanks and >=2-copy inversions.
#[inline]
pub(crate) fn segment_open_cost(m: usize, params: &ScoringParams) -> i32 {
    let base = if m <= 8 {
        16
    } else if m < 20 {
        (2 * m as i32 + 8).min(34)
    } else {
        44
    };
    base.max(params.match_score * 5)
        .max(params.mismatch_penalty + params.match_score * 2 + 2)
}

/// Packed 1-byte traceback bit layout:
/// - bits 0..=1: M source (0=M, 1=I, 2=D, 3=B segment start)
/// - bit 2:      I source (0=M, 1=I)
/// - bit 3:      D source (0=M, 1=D)
#[inline]
fn pack_trace(m_src: u8, i_src: u8, d_src: u8) -> u8 {
    (m_src & 3) | ((i_src & 1) << 2) | ((d_src & 1) << 3)
}

/// Exact 7-mer screen when there are >= 4 long motifs (`m >= 100`) to avoid wasted DP on non-matching loci.
fn motif_matches_7mer_screen(seq: &[i8], motif: &[i8], min_hits: usize) -> bool {
    if motif.len() < 7 || seq.len() < 7 {
        return true;
    }
    let mut bits = [0u64; 256]; // 16,384 bits = 2 KB on stack
    let mut cur: usize = 0;
    let mut run = 0usize;
    let doubled = [motif, motif].concat();
    for &b in &doubled[..motif.len() + 6.min(motif.len() - 1)] {
        if (0..=3).contains(&b) {
            cur = ((cur << 2) | (b as usize)) & 0x3FFF;
            run += 1;
            if run >= 7 {
                bits[cur >> 6] |= 1u64 << (cur & 63);
            }
        } else {
            cur = 0;
            run = 0;
        }
    }

    let mut hits = 0usize;
    let mut scur: usize = 0;
    let mut srun = 0usize;
    for &b in seq {
        if (0..=3).contains(&b) {
            scur = ((scur << 2) | (b as usize)) & 0x3FFF;
            srun += 1;
            if srun >= 7 && (bits[scur >> 6] & (1u64 << (scur & 63))) != 0 {
                hits += 1;
                if hits >= min_hits {
                    return true;
                }
            }
        } else {
            scur = 0;
            srun = 0;
        }
    }
    false
}

/// B-state local-entry cyclic roll-motif Viterbi DP.
/// Extracts all disjoint local TR alignment segments along `seq[0..n]`, costing 0/bp in `B` background
/// so random flanking sequence or TE/inversion interruptions never force bleed-through alignments.
pub(crate) fn align_motif_with_bg(
    seq: &[i8],
    go: &[i32],
    ge: &[i32],
    motif: &[i8],
    params: &ScoringParams,
) -> Vec<LocalSegment> {
    let n = seq.len();
    let m = motif.len();
    if n == 0 || m == 0 {
        return Vec::new();
    }

    let seg_open = segment_open_cost(m, params);
    let mut prev_m = vec![NEG_INF; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];

    let mut trace = vec![0u8; n * m];
    let mut b_trace = vec![-1i32; n];

    let mut prev_b: i32 = 0;

    for i in 0..n {
        let si = seq[i];
        let gap_open = go[i];
        let gap_extend = ge[i];
        let row_off = i * m;

        // Track best M->B exit in row i
        let mut best_m_val = NEG_INF;
        let mut best_m_j = 0usize;

        for j in 0..m {
            let prev_j = if j == 0 { m - 1 } else { j - 1 };
            let s = base_score(si, motif[j], params);

            // M[i, j]: from M/I/D at (i-1, prev_j) OR local entry from B at row i-1
            let mut best_p = prev_m[prev_j];
            let mut m_src = 0u8;
            if prev_i[prev_j] > best_p {
                best_p = prev_i[prev_j];
                m_src = 1;
            }
            if prev_d[prev_j] > best_p {
                best_p = prev_d[prev_j];
                m_src = 2;
            }
            let from_b = prev_b - seg_open;
            let cm = if from_b >= best_p {
                m_src = 3;
                from_b + s
            } else {
                best_p + s
            };
            curr_m[j] = cm;
            if cm > best_m_val {
                best_m_val = cm;
                best_m_j = j;
            }

            // I[i, j]: insert seq[i], from prev row same j
            let open_i = prev_m[j] - gap_open;
            let ext_i = prev_i[j] - gap_extend;
            let (ci, i_src) = if open_i >= ext_i {
                (open_i, 0u8)
            } else {
                (ext_i, 1u8)
            };
            curr_i[j] = ci;

            trace[row_off + j] = pack_trace(m_src, i_src, 0);
        }

        // Cyclic D relaxation within row i (cannot enter directly from B without M)
        curr_d[0] = curr_m[m - 1] - gap_open;
        // d_src = 0 already in trace[row_off + 0]
        for j in 1..m {
            let open_d = curr_m[j - 1] - gap_open;
            let ext_d = curr_d[j - 1] - gap_extend;
            if open_d >= ext_d {
                curr_d[j] = open_d;
            } else {
                curr_d[j] = ext_d;
                trace[row_off + j] |= 1 << 3;
            }
        }
        if m > 1 {
            if gap_extend > 0 && gap_open >= gap_extend {
                let mut wrap_val = curr_d[m - 1] - gap_extend;
                for j in 0..m {
                    if wrap_val > curr_d[j] {
                        curr_d[j] = wrap_val;
                        trace[row_off + j] |= 1 << 3;
                        wrap_val -= gap_extend;
                    } else {
                        break;
                    }
                }
            } else {
                for _ in 0..m {
                    let mut changed = false;
                    for j in 0..m {
                        let prev_j = if j == 0 { m - 1 } else { j - 1 };
                        let open_d = curr_m[prev_j] - gap_open;
                        let ext_d = curr_d[prev_j] - gap_extend;
                        let (cand, st) = if open_d >= ext_d {
                            (open_d, 0u8)
                        } else {
                            (ext_d, 1u8)
                        };
                        if cand > curr_d[j] {
                            curr_d[j] = cand;
                            if st == 1 {
                                trace[row_off + j] |= 1 << 3;
                            } else {
                                trace[row_off + j] &= !(1 << 3);
                            }
                            changed = true;
                        }
                    }
                    if !changed {
                        break;
                    }
                }
            }
        }

        // Background B update
        if best_m_val > prev_b {
            prev_b = best_m_val;
            b_trace[i] = best_m_j as i32;
        } else {
            b_trace[i] = -1;
        }

        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    // Traceback from row n-1 through B transitions
    let mut segments = Vec::new();
    let mut cur_i_opt: Option<usize> = Some(n - 1);
    while let Some(i) = cur_i_opt {
        let j_exit = b_trace[i];
        if j_exit < 0 {
            cur_i_opt = i.checked_sub(1);
            continue;
        }

        let mut r = i;
        let mut c = j_exit as usize;
        let mut st = 0u8; // Always exited from M
        let mut ops_rev: Vec<u8> = Vec::with_capacity(64);
        let seg_start: usize;
        let start_j: usize;

        loop {
            let t = trace[r * m + c];
            match st {
                0 => {
                    let op = if seq[r] >= 0 && motif[c] >= 0 && seq[r] == motif[c] {
                        b'='
                    } else {
                        b'X'
                    };
                    ops_rev.push(op);
                    let m_src = t & 3;
                    if m_src == 3 || r == 0 {
                        seg_start = r;
                        start_j = c;
                        break;
                    }
                    r -= 1;
                    c = if c == 0 { m - 1 } else { c - 1 };
                    st = m_src;
                }
                1 => {
                    ops_rev.push(b'I');
                    let i_src = (t >> 2) & 1;
                    if r == 0 {
                        seg_start = 0;
                        start_j = (c + 1) % m;
                        break;
                    }
                    r -= 1;
                    st = if i_src == 0 { 0 } else { 1 };
                }
                _ => {
                    ops_rev.push(b'D');
                    let d_src = (t >> 3) & 1;
                    c = if c == 0 { m - 1 } else { c - 1 };
                    st = if d_src == 0 { 0 } else { 2 };
                }
            }
        }

        ops_rev.reverse();
        segments.push(LocalSegment {
            start: seg_start,
            start_j,
            ops: ops_rev,
        });
        cur_i_opt = seg_start.checked_sub(1);
    }

    segments.reverse();
    segments
}

const DS_BSTATE_MAX_MOTIF_LEN: usize = 20;

#[inline]
fn pack_trace_ds(m_src: u8, i_src: u8, d_src: u8) -> u8 {
    (m_src & 7) | ((i_src & 1) << 3) | ((d_src & 1) << 4)
}

/// Double-strand cyclic roll-motif B-state Viterbi DP for short motifs (`m <= 20`).
/// Keeps full `segment_open_cost` entry barrier from `B` background (preventing flanking/TE bleed),
/// while allowing direct `+`/`-` strand transitions inside an active TR array for `switch_pen`
/// so 1-copy inversions and rapidly alternating strand mosaics are recovered seamlessly.
pub(crate) fn align_motif_with_bg_ds(
    seq: &[i8],
    go: &[i32],
    ge: &[i32],
    mf: &[i8],
    mr: &[i8],
    params: &ScoringParams,
) -> Vec<(bool, LocalSegment)> {
    let n = seq.len();
    let m = mf.len();
    if n == 0 || m == 0 || mr.len() != m {
        return Vec::new();
    }

    let seg_open = segment_open_cost(m, params);
    let switch_pen = if m <= 6 {
        (params.match_score * 2 + 1).max(4)
    } else if m <= 12 {
        (params.match_score * 3 + 1).max(6)
    } else {
        (params.match_score * 4 + 1).max(8)
    };

    let cols = 2 * m;
    let mut prev_m = vec![NEG_INF; cols];
    let mut prev_i = vec![NEG_INF; cols];
    let mut prev_d = vec![NEG_INF; cols];
    let mut curr_m = vec![NEG_INF; cols];
    let mut curr_i = vec![NEG_INF; cols];
    let mut curr_d = vec![NEG_INF; cols];

    let mut trace = vec![0u8; n * cols];
    let mut b_trace = vec![-1i32; n];
    let mut switch_from_j = vec![0u8; n * 2];
    let mut prev_b: i32 = 0;

    for i in 0..n {
        let si = seq[i];
        let gap_open = go[i];
        let gap_extend = ge[i];
        let row_off = i * cols;

        let mut best_prev_val = [NEG_INF; 2];
        let mut best_prev_j = [0usize; 2];
        if i > 0 {
            for s in 0..2 {
                let base = s * m;
                for j in 0..m {
                    let v = prev_m[base + j];
                    if v > best_prev_val[s] {
                        best_prev_val[s] = v;
                        best_prev_j[s] = j;
                    }
                }
            }
        }

        let mut best_m_val = NEG_INF;
        let mut best_m_col = 0usize;
        let from_b = prev_b - seg_open;

        for s in 0..2 {
            let other_s = 1 - s;
            let mseq = if s == 0 { mf } else { mr };
            let base = s * m;
            switch_from_j[i * 2 + s] = best_prev_j[other_s] as u8;
            let from_other = if i > 0 && best_prev_val[other_s] > NEG_INF / 2 {
                best_prev_val[other_s] - switch_pen
            } else {
                NEG_INF
            };

            for j in 0..m {
                let prev_j = if j == 0 { m - 1 } else { j - 1 };
                let sc = base_score(si, mseq[j], params);

                let mut best_p = prev_m[base + prev_j];
                let mut m_src = 0u8;
                if prev_i[base + prev_j] > best_p {
                    best_p = prev_i[base + prev_j];
                    m_src = 1;
                }
                if prev_d[base + prev_j] > best_p {
                    best_p = prev_d[base + prev_j];
                    m_src = 2;
                }
                if from_other > best_p {
                    best_p = from_other;
                    m_src = 4;
                }
                let cm = if from_b >= best_p {
                    m_src = 3;
                    from_b + sc
                } else {
                    best_p + sc
                };
                curr_m[base + j] = cm;
                if cm > best_m_val {
                    best_m_val = cm;
                    best_m_col = base + j;
                }

                let open_i = prev_m[base + j] - gap_open;
                let ext_i = prev_i[base + j] - gap_extend;
                let (ci, i_src) = if open_i >= ext_i {
                    (open_i, 0u8)
                } else {
                    (ext_i, 1u8)
                };
                curr_i[base + j] = ci;
                trace[row_off + base + j] = pack_trace_ds(m_src, i_src, 0);
            }

            curr_d[base] = curr_m[base + m - 1] - gap_open;
            for j in 1..m {
                let open_d = curr_m[base + j - 1] - gap_open;
                let ext_d = curr_d[base + j - 1] - gap_extend;
                if open_d >= ext_d {
                    curr_d[base + j] = open_d;
                } else {
                    curr_d[base + j] = ext_d;
                    trace[row_off + base + j] |= 1 << 4;
                }
            }
            if m > 1 {
                if gap_extend > 0 && gap_open >= gap_extend {
                    let mut wrap_val = curr_d[base + m - 1] - gap_extend;
                    for j in 0..m {
                        if wrap_val > curr_d[base + j] {
                            curr_d[base + j] = wrap_val;
                            trace[row_off + base + j] |= 1 << 4;
                            wrap_val -= gap_extend;
                        } else {
                            break;
                        }
                    }
                } else {
                    for _ in 0..m {
                        let mut changed = false;
                        for j in 0..m {
                            let prev_j = if j == 0 { m - 1 } else { j - 1 };
                            let open_d = curr_m[base + prev_j] - gap_open;
                            let ext_d = curr_d[base + prev_j] - gap_extend;
                            let (cand, st) = if open_d >= ext_d {
                                (open_d, 0u8)
                            } else {
                                (ext_d, 1u8)
                            };
                            if cand > curr_d[base + j] {
                                curr_d[base + j] = cand;
                                if st == 1 {
                                    trace[row_off + base + j] |= 1 << 4;
                                } else {
                                    trace[row_off + base + j] &= !(1 << 4);
                                }
                                changed = true;
                            }
                        }
                        if !changed {
                            break;
                        }
                    }
                }
            }
        }

        if best_m_val > prev_b {
            prev_b = best_m_val;
            b_trace[i] = best_m_col as i32;
        } else {
            b_trace[i] = -1;
        }

        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    let mut segments: Vec<(bool, LocalSegment)> = Vec::new();
    let mut cur_i_opt: Option<usize> = Some(n - 1);
    while let Some(i) = cur_i_opt {
        let col_exit = b_trace[i];
        if col_exit < 0 {
            cur_i_opt = i.checked_sub(1);
            continue;
        }
        let col_u = col_exit as usize;
        let mut r = i;
        let mut s = col_u / m;
        let mut c = col_u % m;
        let mut st = 0u8;
        let mut ops_rev: Vec<u8> = Vec::with_capacity(64);
        let seg_start: usize;

        loop {
            let base = s * m;
            let t = trace[r * cols + base + c];
            let mseq = if s == 0 { mf } else { mr };
            match st {
                0 => {
                    let op = if seq[r] >= 0 && mseq[c] >= 0 && seq[r] == mseq[c] {
                        b'='
                    } else {
                        b'X'
                    };
                    ops_rev.push(op);
                    let m_src = t & 7;
                    if m_src == 3 || r == 0 {
                        ops_rev.reverse();
                        segments.push((
                            s == 1,
                            LocalSegment {
                                start: r,
                                start_j: c,
                                ops: ops_rev,
                            },
                        ));
                        seg_start = r;
                        break;
                    }
                    if m_src == 4 {
                        ops_rev.reverse();
                        let seg_ops = std::mem::take(&mut ops_rev);
                        segments.push((
                            s == 1,
                            LocalSegment {
                                start: r,
                                start_j: c,
                                ops: seg_ops,
                            },
                        ));
                        c = switch_from_j[r * 2 + s] as usize;
                        s = 1 - s;
                        r -= 1;
                        st = 0;
                    } else {
                        r -= 1;
                        c = if c == 0 { m - 1 } else { c - 1 };
                        st = m_src;
                    }
                }
                1 => {
                    ops_rev.push(b'I');
                    let i_src = (t >> 3) & 1;
                    if r == 0 {
                        ops_rev.reverse();
                        segments.push((
                            s == 1,
                            LocalSegment {
                                start: 0,
                                start_j: (c + 1) % m,
                                ops: ops_rev,
                            },
                        ));
                        seg_start = 0;
                        break;
                    }
                    r -= 1;
                    st = if i_src == 0 { 0 } else { 1 };
                }
                _ => {
                    ops_rev.push(b'D');
                    let d_src = (t >> 4) & 1;
                    c = if c == 0 { m - 1 } else { c - 1 };
                    st = if d_src == 0 { 0 } else { 2 };
                }
            }
        }
        cur_i_opt = seg_start.checked_sub(1);
    }

    segments.reverse();
    segments
}

#[derive(Clone, Debug)]
struct CopySpan {
    start: usize, // 0-based inclusive in window
    end: usize,   // 0-based exclusive in window
    motif_id: usize,
    is_rev: bool,
    score: i32,
    cigar: String,
    non_i_ops: usize,
    require_abut: bool,
}

#[inline]
fn copy_meets_min_similarity(ops: &[u8], min_similarity: f64) -> bool {
    if min_similarity <= 0.0 || ops.is_empty() {
        return true;
    }
    let matches = ops.iter().filter(|&&op| op == b'=').count();
    (matches as f64) / (ops.len() as f64) + 1e-9 >= min_similarity
}

/// Score a slice of ops directly using exact homopolymer-scaled gap penalties from `(go, ge)`.
#[inline]
fn score_copy_ops(ops: &[u8], start_seq: usize, go: &[i32], ge: &[i32], params: &ScoringParams) -> i32 {
    let mut score = 0i32;
    let mut seq_pos = start_seq;
    let mut prev_st = 0u8;
    let max_idx = go.len().saturating_sub(1);
    for &op in ops {
        match op {
            b'=' => {
                score += params.match_score;
                seq_pos += 1;
                prev_st = 0;
            }
            b'X' => {
                score -= params.mismatch_penalty;
                seq_pos += 1;
                prev_st = 0;
            }
            b'I' => {
                let row = seq_pos.min(max_idx);
                let pen = if prev_st == 1 { ge[row] } else { go[row] };
                score -= pen;
                seq_pos += 1;
                prev_st = 1;
            }
            b'D' => {
                let row = seq_pos.saturating_sub(1).min(max_idx);
                let pen = if prev_st == 2 { ge[row] } else { go[row] };
                score -= pen;
                prev_st = 2;
            }
            _ => {}
        }
    }
    score
}

/// Split a `LocalSegment` cleanly at motif wrap boundaries (`cur_pos == m`), preserving exact `start_j`
/// on the first copy and NEVER applying fake MIN_PARTIAL deletion refunds.
#[allow(clippy::too_many_arguments)]
fn split_segment_to_copy_spans(
    seg: &LocalSegment,
    m: usize,
    motif_id: usize,
    is_rev: bool,
    go: &[i32],
    ge: &[i32],
    params: &ScoringParams,
    min_similarity: f64,
) -> Vec<CopySpan> {
    if seg.ops.is_empty() || m == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur_motif_pos = seg.start_j % m;
    let mut copy_ops: Vec<u8> = Vec::with_capacity(m + 4);
    let mut copy_start_seq = seg.start;
    let mut cur_seq = seg.start;
    let mut non_i_in_copy = 0usize;

    for &op in &seg.ops {
        copy_ops.push(op);
        if op != b'I' {
            cur_motif_pos += 1;
            non_i_in_copy += 1;
        }
        if op != b'D' {
            cur_seq += 1;
        }
        if cur_motif_pos == m {
            if cur_seq > copy_start_seq {
                if copy_meets_min_similarity(&copy_ops, min_similarity) {
                    let sc = score_copy_ops(&copy_ops, copy_start_seq, go, ge, params);
                    let cig = ops_to_cigar(&copy_ops, m);
                    out.push(CopySpan {
                        start: copy_start_seq,
                        end: cur_seq,
                        motif_id,
                        is_rev,
                        score: sc,
                        cigar: cig,
                        non_i_ops: non_i_in_copy,
                        require_abut: false,
                    });
                }
                // Also emit leading-I-trimmed candidate so a preceding strand transition
                // never lets glued leading insertions overlap/suppress a pure copy.
                // Setting `require_abut: true` prevents it from creating a spurious `.` hole
                // inside an otherwise continuous TR array.
                let leading_i = copy_ops.iter().take_while(|&&x| x == b'I').count();
                if leading_i > 0 && copy_start_seq + leading_i < cur_seq {
                    let t_ops = &copy_ops[leading_i..];
                    if copy_meets_min_similarity(t_ops, min_similarity) {
                        let t_start = copy_start_seq + leading_i;
                        let t_sc = score_copy_ops(t_ops, t_start, go, ge, params);
                        let t_cig = ops_to_cigar(t_ops, m);
                        out.push(CopySpan {
                            start: t_start,
                            end: cur_seq,
                            motif_id,
                            is_rev,
                            score: t_sc,
                            cigar: t_cig,
                            non_i_ops: non_i_in_copy,
                            require_abut: true,
                        });
                    }
                }
            }
            copy_ops.clear();
            cur_motif_pos = 0;
            copy_start_seq = cur_seq;
            non_i_in_copy = 0;
        }
    }

    // Trailing partial copy (e.g., end of TR array)
    if !copy_ops.is_empty()
        && cur_seq > copy_start_seq
        && copy_meets_min_similarity(&copy_ops, min_similarity)
    {
        let sc = score_copy_ops(&copy_ops, copy_start_seq, go, ge, params);
        let cig = ops_to_cigar(&copy_ops, m);
        out.push(CopySpan {
            start: copy_start_seq,
            end: cur_seq,
            motif_id,
            is_rev,
            score: sc,
            cigar: cig,
            non_i_ops: non_i_in_copy,
            require_abut: false,
        });
    }
    out
}

/// 0-background weighted interval scheduling `run_dp` across candidate `CopySpan`s on `seq[0..win_len]`.
/// Only accepts `span.score > 0`, breaks ties favoring `+` orientation then lower `motif_id`,
/// and enforces `require_abut` so trimmed spans can only follow an abutting upstream span.
fn run_dp_window(win_len: usize, mut spans: Vec<CopySpan>) -> Vec<CopySpan> {
    spans.retain(|s| s.score > 0 && s.start < s.end && s.end <= win_len);
    if spans.is_empty() {
        return Vec::new();
    }

    // Compute total candidate score per (motif_id, is_rev) across non-duplicate spans so
    // exact ties on partial edges favor the dominant motif owning the array (e.g. 18bp vs 9bp sub-loop).
    let mut mid_weight: FastMap<(usize, bool), i64> = FastMap::default();
    let mut seen_key: FastSet<(usize, usize, usize, bool)> = FastSet::default();
    for sp in &spans {
        if seen_key.insert((sp.start, sp.end, sp.motif_id, sp.is_rev)) {
            *mid_weight.entry((sp.motif_id, sp.is_rev)).or_insert(0) += sp.score as i64;
        }
    }

    // Group span indices by end coordinate `0..=win_len`
    let mut by_end: Vec<Vec<usize>> = vec![Vec::new(); win_len + 1];
    for (idx, sp) in spans.iter().enumerate() {
        by_end[sp.end].push(idx);
    }
    // Sort bucket deterministically: prefer highest span score, `+` strand, higher dominant motif weight, lower motif_id
    for bucket in &mut by_end {
        bucket.sort_unstable_by(|&ia, &ib| {
            let a = &spans[ia];
            let b = &spans[ib];
            let wa = mid_weight.get(&(a.motif_id, a.is_rev)).copied().unwrap_or(0);
            let wb = mid_weight.get(&(b.motif_id, b.is_rev)).copied().unwrap_or(0);
            b.score
                .cmp(&a.score)
                .then_with(|| a.is_rev.cmp(&b.is_rev))
                .then_with(|| wb.cmp(&wa))
                .then_with(|| a.motif_id.cmp(&b.motif_id))
                .then_with(|| a.start.cmp(&b.start))
        });
    }

    const NEG_INF_I64: i64 = i64::MIN / 4;
    let mut dp = vec![0i64; win_len + 1];
    let mut dp_span = vec![NEG_INF_I64; win_len + 1];
    // choice_take_span[i] = true -> dp[i] came from dp_span[i]; false -> came from dp[i-1] (0-background)
    let mut choice_take_span = vec![false; win_len + 1];
    // span_choice[i] = Some((span_idx, prev_used_dp_span))
    let mut span_choice: Vec<Option<(usize, bool)>> = vec![None; win_len + 1];

    for i in 1..=win_len {
        let mut best_sp_val = NEG_INF_I64;
        let mut best_sp_choice: Option<(usize, bool)> = None;

        for &sp_idx in &by_end[i] {
            let sp = &spans[sp_idx];
            let (base_score, from_span_table) = if sp.require_abut {
                if dp_span[sp.start] <= NEG_INF_I64 / 2 {
                    continue;
                }
                (dp_span[sp.start], true)
            } else {
                (dp[sp.start], false)
            };
            let cand = base_score + (sp.score as i64);
            let better = match best_sp_choice {
                None => true,
                Some((prev_idx, _)) => {
                    if cand != best_sp_val {
                        cand > best_sp_val
                    } else {
                        let prev = &spans[prev_idx];
                        let wsp = mid_weight.get(&(sp.motif_id, sp.is_rev)).copied().unwrap_or(0);
                        let wprev = mid_weight.get(&(prev.motif_id, prev.is_rev)).copied().unwrap_or(0);
                        (sp.is_rev, std::cmp::Reverse(wsp), sp.motif_id, sp.start)
                            < (prev.is_rev, std::cmp::Reverse(wprev), prev.motif_id, prev.start)
                    }
                }
            };
            if better {
                best_sp_val = cand;
                best_sp_choice = Some((sp_idx, from_span_table));
            }
        }
        dp_span[i] = best_sp_val;
        span_choice[i] = best_sp_choice;

        if best_sp_choice.is_some() && best_sp_val > dp[i - 1] {
            dp[i] = best_sp_val;
            choice_take_span[i] = true;
        } else {
            dp[i] = dp[i - 1];
            choice_take_span[i] = false;
        }
    }

    let mut chosen = Vec::new();
    let mut cur = win_len;
    let mut in_span_table = false;
    while cur > 0 {
        if in_span_table {
            if let Some((sp_idx, prev_in_span)) = span_choice[cur] {
                let sp = spans[sp_idx].clone();
                cur = sp.start;
                in_span_table = prev_in_span;
                chosen.push(sp);
            } else {
                in_span_table = false;
            }
        } else if choice_take_span[cur] {
            in_span_table = true;
        } else {
            cur -= 1;
        }
    }
    chosen.reverse();
    chosen
}

/// Semiglobal alignment of a short internal gap `gap_seq` against an arbitrary substring of cyclic `motif`.
#[allow(clippy::too_many_arguments)]
fn try_align_short_internal_gap(
    gap_seq: &[i8],
    motif_oriented: &[i8],
    m: usize,
    go_gap: &[i32],
    ge_gap: &[i32],
    params: &ScoringParams,
    same_bounding_motif: bool,
    min_similarity: f64,
) -> Option<(i32, String, usize)> {
    let gl = gap_seq.len();
    if gl < 2 || m == 0 || gl >= m {
        return None;
    }
    // Concatenate motif twice so any suffix/prefix wrap substring fits cleanly
    let m2_len = m * 2;
    let mut m2 = Vec::with_capacity(m2_len);
    m2.extend_from_slice(motif_oriented);
    m2.extend_from_slice(motif_oriented);

    // Semiglobal DP: row 0 has M=0, I=D=NEG_INF everywhere (free start in motif2!)
    // Require consuming entire gap_seq[0..gl], free ending column j in 0..=m2_len.
    let mut prev_m = vec![0i32; m2_len + 1];
    let mut prev_i = vec![NEG_INF; m2_len + 1];
    let mut prev_d = vec![NEG_INF; m2_len + 1];
    let mut curr_m = vec![NEG_INF; m2_len + 1];
    let mut curr_i = vec![NEG_INF; m2_len + 1];
    let mut curr_d = vec![NEG_INF; m2_len + 1];

    let cols = m2_len + 1;
    let mut tr = vec![0u8; gl * cols];

    for i in 0..gl {
        let si = gap_seq[i];
        let gap_open = go_gap[i];
        let gap_extend = ge_gap[i];
        curr_m[0] = NEG_INF;
        curr_i[0] = NEG_INF;
        curr_d[0] = NEG_INF;
        let off = i * cols;

        for j in 1..=m2_len {
            let s = base_score(si, m2[j - 1], params);
            let mut bp = prev_m[j - 1];
            let mut ms = 0u8;
            if prev_i[j - 1] > bp {
                bp = prev_i[j - 1];
                ms = 1;
            }
            if prev_d[j - 1] > bp {
                bp = prev_d[j - 1];
                ms = 2;
            }
            curr_m[j] = if bp <= NEG_INF / 2 { NEG_INF } else { bp + s };

            let oi = prev_m[j] - gap_open;
            let ei = prev_i[j] - gap_extend;
            let (ci, is) = if oi >= ei { (oi, 0u8) } else { (ei, 1u8) };
            curr_i[j] = ci;

            let od = curr_m[j - 1] - gap_open;
            let ed = curr_d[j - 1] - gap_extend;
            let (cd, ds) = if od >= ed { (od, 0u8) } else { (ed, 1u8) };
            curr_d[j] = cd;

            tr[off + j] = pack_trace(ms, is, ds);
        }
        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    let mut best_j = 1usize;
    let mut best_s = NEG_INF;
    for j in 1..=m2_len {
        if prev_m[j] > best_s {
            best_s = prev_m[j];
            best_j = j;
        }
    }
    let allow_micro_snv = same_bounding_motif && m >= 10 && gl <= 5;
    let min_allowed_score = if allow_micro_snv {
        -(params.mismatch_penalty.max(params.gap_open_penalty))
    } else {
        1
    };
    if best_s < min_allowed_score {
        return None;
    }

    let mut r = gl;
    let mut c = best_j;
    let mut st = 0u8;
    let mut ops_rev = Vec::with_capacity(gl + 4);
    let mut matches = 0usize;
    let mut non_i = 0usize;

    while r > 0 {
        if c == 0 {
            return None;
        }
        let t = tr[(r - 1) * cols + c];
        match st {
            0 => {
                let is_m = gap_seq[r - 1] >= 0 && gap_seq[r - 1] == m2[c - 1];
                if is_m {
                    matches += 1;
                    ops_rev.push(b'=');
                } else {
                    ops_rev.push(b'X');
                }
                non_i += 1;
                r -= 1;
                c -= 1;
                st = t & 3;
            }
            1 => {
                ops_rev.push(b'I');
                r -= 1;
                st = if ((t >> 2) & 1) == 0 { 0 } else { 1 };
            }
            _ => {
                ops_rev.push(b'D');
                non_i += 1;
                c -= 1;
                st = if ((t >> 3) & 1) == 0 { 0 } else { 2 };
            }
        }
    }

    // Require at least 70% matches over gap_len (or at most 1 edit for <=5bp internal fragments between same-motif copies)
    if allow_micro_snv {
        if matches + 1 < gl {
            return None;
        }
    } else if matches * 10 < gl * 7 {
        return None;
    }
    ops_rev.reverse();
    if min_similarity > 0.67 && !copy_meets_min_similarity(&ops_rev, min_similarity) {
        return None;
    }
    let cig = ops_to_cigar(&ops_rev, m);
    Some((best_s, cig, non_i))
}

/// Exact cyclic Viterbi alignment without `B`-state opening penalty for a short, strictly internal
/// TR gap (`gap_len >= m`, `<= 48 bp`), recovering 1–3 copy internal inversions or mutated blocks
/// suppressed solely by `segment_open_cost`.
#[allow(clippy::too_many_arguments)]
fn try_align_short_cyclic_gap(
    gap_seq: &[i8],
    gap_start: usize,
    motif_oriented: &[i8],
    mid: usize,
    is_rev: bool,
    gap_go: &[i32],
    gap_ge: &[i32],
    params: &ScoringParams,
    min_similarity: f64,
) -> Option<(i32, Vec<CopySpan>)> {
    let gl = gap_seq.len();
    let m = motif_oriented.len();
    if gl == 0 || m == 0 || gl < m {
        return None;
    }

    let mut prev_m = vec![NEG_INF; m];
    let mut prev_i = vec![NEG_INF; m];
    let mut prev_d = vec![NEG_INF; m];
    let mut curr_m = vec![NEG_INF; m];
    let mut curr_i = vec![NEG_INF; m];
    let mut curr_d = vec![NEG_INF; m];
    let mut trace = vec![0u8; gl * m];

    // Row 0: free cyclic starting phase `j` with 0 opening cost
    let go0 = gap_go[0];
    let ge0 = gap_ge[0];
    for j in 0..m {
        curr_m[j] = base_score(gap_seq[0], motif_oriented[j], params);
        trace[j] = pack_trace(3, 0, 0);
    }
    curr_d[0] = curr_m[m - 1] - go0;
    for j in 1..m {
        let od = curr_m[j - 1] - go0;
        let ed = curr_d[j - 1] - ge0;
        if od >= ed {
            curr_d[j] = od;
        } else {
            curr_d[j] = ed;
            trace[j] |= 1 << 3;
        }
    }
    if m > 1 && ge0 > 0 && go0 >= ge0 {
        let mut wrap_val = curr_d[m - 1] - ge0;
        for j in 0..m {
            if wrap_val > curr_d[j] {
                curr_d[j] = wrap_val;
                trace[j] |= 1 << 3;
                wrap_val -= ge0;
            } else {
                break;
            }
        }
    }
    std::mem::swap(&mut prev_m, &mut curr_m);
    std::mem::swap(&mut prev_i, &mut curr_i);
    std::mem::swap(&mut prev_d, &mut curr_d);

    for i in 1..gl {
        let si = gap_seq[i];
        let go = gap_go[i];
        let ge = gap_ge[i];
        let off = i * m;
        for j in 0..m {
            let prev_j = if j == 0 { m - 1 } else { j - 1 };
            let s = base_score(si, motif_oriented[j], params);
            let mut bp = prev_m[prev_j];
            let mut ms = 0u8;
            if prev_i[prev_j] > bp {
                bp = prev_i[prev_j];
                ms = 1;
            }
            if prev_d[prev_j] > bp {
                bp = prev_d[prev_j];
                ms = 2;
            }
            curr_m[j] = if bp <= NEG_INF / 2 { NEG_INF } else { bp + s };

            let oi = prev_m[j] - go;
            let ei = prev_i[j] - ge;
            let (ci, is) = if oi >= ei { (oi, 0u8) } else { (ei, 1u8) };
            curr_i[j] = ci;
            trace[off + j] = pack_trace(ms, is, 0);
        }

        curr_d[0] = curr_m[m - 1] - go;
        for j in 1..m {
            let od = curr_m[j - 1] - go;
            let ed = curr_d[j - 1] - ge;
            if od >= ed {
                curr_d[j] = od;
            } else {
                curr_d[j] = ed;
                trace[off + j] |= 1 << 3;
            }
        }
        if m > 1 && ge > 0 && go >= ge {
            let mut wrap_val = curr_d[m - 1] - ge;
            for j in 0..m {
                if wrap_val > curr_d[j] {
                    curr_d[j] = wrap_val;
                    trace[off + j] |= 1 << 3;
                    wrap_val -= ge;
                } else {
                    break;
                }
            }
        }
        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    let mut best_j = 0usize;
    let mut best_s = NEG_INF;
    for j in 0..m {
        if prev_m[j] > best_s {
            best_s = prev_m[j];
            best_j = j;
        }
    }
    if best_s <= 0 {
        return None;
    }

    let mut r = gl - 1;
    let mut c = best_j;
    let mut st = 0u8;
    let mut ops_rev = Vec::with_capacity(gl + 4);
    let mut matches = 0usize;
    let start_j: usize;
    loop {
        let t = trace[r * m + c];
        match st {
            0 => {
                let is_m = gap_seq[r] >= 0 && gap_seq[r] == motif_oriented[c];
                if is_m {
                    matches += 1;
                    ops_rev.push(b'=');
                } else {
                    ops_rev.push(b'X');
                }
                let ms = t & 3;
                if r == 0 {
                    start_j = c;
                    break;
                }
                r -= 1;
                c = if c == 0 { m - 1 } else { c - 1 };
                st = ms;
            }
            1 => {
                ops_rev.push(b'I');
                if r == 0 {
                    start_j = (c + 1) % m;
                    break;
                }
                r -= 1;
                st = if ((t >> 2) & 1) == 0 { 0 } else { 1 };
            }
            _ => {
                ops_rev.push(b'D');
                c = if c == 0 { m - 1 } else { c - 1 };
                st = if ((t >> 3) & 1) == 0 { 0 } else { 2 };
            }
        }
    }

    if matches * 10 < gl * 7 || !copy_meets_min_similarity(&ops_rev, min_similarity) {
        return None;
    }
    ops_rev.reverse();

    let seg = LocalSegment {
        start: 0,
        start_j,
        ops: ops_rev,
    };
    let mut spans: Vec<CopySpan> =
        split_segment_to_copy_spans(&seg, m, mid, is_rev, gap_go, gap_ge, params, min_similarity)
            .into_iter()
            .filter(|sp| !sp.require_abut)
            .collect();
    if spans.is_empty() || spans.iter().any(|sp| sp.score <= 0) {
        return None;
    }
    let total_score: i32 = spans.iter().map(|sp| sp.score).sum();
    for sp in &mut spans {
        sp.start += gap_start;
        sp.end += gap_start;
    }
    Some((total_score, spans))
}

/// Double-strand cyclic Viterbi alignment without `B`-state opening penalty for an internal TR gap
/// under `--reverse`. Allows alternating `+`/`-` strand blocks within a single bounded gap
/// (e.g. `1–3` copy alternating inversions in `s04` low-homogenization STRs) while charging a
/// strand-switch penalty to prevent spurious ping-ponging.
#[allow(clippy::too_many_arguments)]
fn try_align_short_double_strand_gap(
    gap_seq: &[i8],
    gap_start: usize,
    mf: &[i8],
    mr: &[i8],
    mid: usize,
    gap_go: &[i32],
    gap_ge: &[i32],
    params: &ScoringParams,
    min_similarity: f64,
) -> Option<(i32, Vec<CopySpan>)> {
    let gl = gap_seq.len();
    let m = mf.len();
    if gl == 0 || m == 0 || gl < m || mr.len() != m {
        return None;
    }

    let cols = 2 * m;
    let switch_pen = params.match_score * 2 + 1;

    let mut prev_m = vec![NEG_INF; cols];
    let mut prev_i = vec![NEG_INF; cols];
    let mut prev_d = vec![NEG_INF; cols];
    let mut curr_m = vec![NEG_INF; cols];
    let mut curr_i = vec![NEG_INF; cols];
    let mut curr_d = vec![NEG_INF; cols];
    let mut trace = vec![0u8; gl * cols];
    let mut switch_from_j = vec![0usize; gl * 2];

    // Row 0: free cyclic start on either strand s in {0, 1}, phase j in 0..m
    let go0 = gap_go[0];
    let ge0 = gap_ge[0];
    for s in 0..2 {
        let mseq = if s == 0 { mf } else { mr };
        let base = s * m;
        for j in 0..m {
            curr_m[base + j] = base_score(gap_seq[0], mseq[j], params);
            trace[base + j] = pack_trace(3, 0, 0);
        }
        curr_d[base] = curr_m[base + m - 1] - go0;
        for j in 1..m {
            let od = curr_m[base + j - 1] - go0;
            let ed = curr_d[base + j - 1] - ge0;
            if od >= ed {
                curr_d[base + j] = od;
            } else {
                curr_d[base + j] = ed;
                trace[base + j] |= 1 << 3;
            }
        }
        if m > 1 && ge0 > 0 && go0 >= ge0 {
            let mut wrap_val = curr_d[base + m - 1] - ge0;
            for j in 0..m {
                if wrap_val > curr_d[base + j] {
                    curr_d[base + j] = wrap_val;
                    trace[base + j] |= 1 << 3;
                    wrap_val -= ge0;
                } else {
                    break;
                }
            }
        }
    }
    std::mem::swap(&mut prev_m, &mut curr_m);
    std::mem::swap(&mut prev_i, &mut curr_i);
    std::mem::swap(&mut prev_d, &mut curr_d);

    for i in 1..gl {
        let si = gap_seq[i];
        let go = gap_go[i];
        let ge = gap_ge[i];
        let off = i * cols;

        let mut best_prev_val = [NEG_INF; 2];
        let mut best_prev_j = [0usize; 2];
        for s in 0..2 {
            let base = s * m;
            for j in 0..m {
                let v = prev_m[base + j];
                if v > best_prev_val[s] {
                    best_prev_val[s] = v;
                    best_prev_j[s] = j;
                }
            }
        }

        for s in 0..2 {
            let other_s = 1 - s;
            let mseq = if s == 0 { mf } else { mr };
            let base = s * m;
            switch_from_j[i * 2 + s] = best_prev_j[other_s];
            let from_other = if best_prev_val[other_s] > NEG_INF / 2 {
                best_prev_val[other_s] - switch_pen
            } else {
                NEG_INF
            };

            for j in 0..m {
                let prev_j = if j == 0 { m - 1 } else { j - 1 };
                let sc = base_score(si, mseq[j], params);
                let mut bp = prev_m[base + prev_j];
                let mut ms = 0u8;
                if prev_i[base + prev_j] > bp {
                    bp = prev_i[base + prev_j];
                    ms = 1;
                }
                if prev_d[base + prev_j] > bp {
                    bp = prev_d[base + prev_j];
                    ms = 2;
                }
                if from_other > bp {
                    bp = from_other;
                    ms = 3;
                }
                curr_m[base + j] = if bp <= NEG_INF / 2 { NEG_INF } else { bp + sc };

                let oi = prev_m[base + j] - go;
                let ei = prev_i[base + j] - ge;
                let (ci, is) = if oi >= ei { (oi, 0u8) } else { (ei, 1u8) };
                curr_i[base + j] = ci;
                trace[off + base + j] = pack_trace(ms, is, 0);
            }

            curr_d[base] = curr_m[base + m - 1] - go;
            for j in 1..m {
                let od = curr_m[base + j - 1] - go;
                let ed = curr_d[base + j - 1] - ge;
                if od >= ed {
                    curr_d[base + j] = od;
                } else {
                    curr_d[base + j] = ed;
                    trace[off + base + j] |= 1 << 3;
                }
            }
            if m > 1 && ge > 0 && go >= ge {
                let mut wrap_val = curr_d[base + m - 1] - ge;
                for j in 0..m {
                    if wrap_val > curr_d[base + j] {
                        curr_d[base + j] = wrap_val;
                        trace[off + base + j] |= 1 << 3;
                        wrap_val -= ge;
                    } else {
                        break;
                    }
                }
            }
        }
        std::mem::swap(&mut prev_m, &mut curr_m);
        std::mem::swap(&mut prev_i, &mut curr_i);
        std::mem::swap(&mut prev_d, &mut curr_d);
    }

    let mut best_s = 0usize;
    let mut best_j = 0usize;
    let mut best_val = NEG_INF;
    for s in 0..2 {
        let base = s * m;
        for j in 0..m {
            if prev_m[base + j] > best_val {
                best_val = prev_m[base + j];
                best_s = s;
                best_j = j;
            }
        }
    }
    if best_val <= 0 {
        return None;
    }

    let mut r = gl - 1;
    let mut s = best_s;
    let mut c = best_j;
    let mut st = 0u8;
    let mut ops_rev = Vec::with_capacity(gl + 4);
    let mut segments: Vec<(bool, LocalSegment)> = Vec::new();
    let mut total_matches = 0usize;
    let mut total_ops = 0usize;

    loop {
        let base = s * m;
        let t = trace[r * cols + base + c];
        let mseq = if s == 0 { mf } else { mr };
        match st {
            0 => {
                let is_m = gap_seq[r] >= 0 && gap_seq[r] == mseq[c];
                if is_m {
                    total_matches += 1;
                    ops_rev.push(b'=');
                } else {
                    ops_rev.push(b'X');
                }
                total_ops += 1;
                let ms = t & 3;
                if r == 0 {
                    ops_rev.reverse();
                    segments.push((
                        s == 1,
                        LocalSegment {
                            start: 0,
                            start_j: c,
                            ops: ops_rev,
                        },
                    ));
                    break;
                }
                if ms == 3 {
                    ops_rev.reverse();
                    let seg_ops = std::mem::take(&mut ops_rev);
                    segments.push((
                        s == 1,
                        LocalSegment {
                            start: r,
                            start_j: c,
                            ops: seg_ops,
                        },
                    ));
                    c = switch_from_j[r * 2 + s];
                    s = 1 - s;
                    r -= 1;
                    st = 0;
                } else {
                    r -= 1;
                    c = if c == 0 { m - 1 } else { c - 1 };
                    st = ms;
                }
            }
            1 => {
                ops_rev.push(b'I');
                total_ops += 1;
                if r == 0 {
                    ops_rev.reverse();
                    segments.push((
                        s == 1,
                        LocalSegment {
                            start: 0,
                            start_j: (c + 1) % m,
                            ops: ops_rev,
                        },
                    ));
                    break;
                }
                r -= 1;
                st = if ((t >> 2) & 1) == 0 { 0 } else { 1 };
            }
            _ => {
                ops_rev.push(b'D');
                total_ops += 1;
                c = if c == 0 { m - 1 } else { c - 1 };
                st = if ((t >> 3) & 1) == 0 { 0 } else { 2 };
            }
        }
    }

    segments.reverse();
    if total_ops == 0
        || total_matches * 10 < gl * 7
        || (total_matches as f64) / (total_ops as f64) + 1e-9 < min_similarity
    {
        return None;
    }

    let min_run_bp = m.min(3);
    let mut out_spans: Vec<CopySpan> = Vec::new();
    for (is_rev, seg) in &segments {
        let seg_seq_len = seg.ops.iter().filter(|&&op| op != b'D').count();
        if seg_seq_len < min_run_bp {
            return None;
        }
        let seg_spans: Vec<CopySpan> = split_segment_to_copy_spans(
            seg,
            m,
            mid,
            *is_rev,
            gap_go,
            gap_ge,
            params,
            min_similarity,
        )
        .into_iter()
        .filter(|sp| !sp.require_abut)
        .collect();
        if seg_spans.is_empty() || seg_spans.iter().any(|sp| sp.score <= 0) {
            return None;
        }
        out_spans.extend(seg_spans);
    }

    if out_spans.is_empty() {
        return None;
    }
    for sp in &mut out_spans {
        sp.start += gap_start;
        sp.end += gap_start;
    }
    Some((best_val, out_spans))
}

/// Rescue short internal gaps strictly bounded between two annotated spans:
/// - sub-motif partial fragments (`2 <= gap_len < max_m`, e.g. `005-18bp_partial.fa`)
/// - short internal inversions, alternating strand runs, or mutated blocks suppressed by
///   `segment_open_cost` (`<= 120 bp` for short motifs under `--reverse`, otherwise `<= 48..64 bp`).
#[allow(clippy::too_many_arguments)]
fn rescue_internal_partial_gaps(
    valid_enc: &[i8],
    go: &[i32],
    ge: &[i32],
    chosen: Vec<CopySpan>,
    motif_fwd: &[Vec<i8>],
    motif_rev: &[Vec<i8>],
    params: &ScoringParams,
    reverse: bool,
    min_similarity: f64,
) -> Vec<CopySpan> {
    if chosen.len() < 2 {
        return chosen;
    }
    let mut out = Vec::with_capacity(chosen.len() + 4);
    for idx in 0..chosen.len() {
        out.push(chosen[idx].clone());
        if idx + 1 >= chosen.len() {
            continue;
        }
        let left = &chosen[idx];
        let right = &chosen[idx + 1];
        if right.start <= left.end {
            continue;
        }
        let gap_len = right.start - left.end;
        let left_m = motif_fwd[left.motif_id].len();
        let right_m = motif_fwd[right.motif_id].len();
        let max_m = left_m.max(right_m);
        let min_m = left_m.min(right_m).max(1);
        if gap_len < 2 || max_m < 3 {
            continue;
        }
        let gap_seq = &valid_enc[left.end..right.start];
        let gap_go = &go[left.end..right.start];
        let gap_ge = &ge[left.end..right.start];

        if gap_len < max_m {
            let mut cand_models: Vec<(usize, bool)> = Vec::with_capacity(4);
            cand_models.push((left.motif_id, left.is_rev));
            if (right.motif_id, right.is_rev) != (left.motif_id, left.is_rev) {
                cand_models.push((right.motif_id, right.is_rev));
            }
            if reverse {
                if !cand_models.contains(&(left.motif_id, !left.is_rev)) {
                    cand_models.push((left.motif_id, !left.is_rev));
                }
                if !cand_models.contains(&(right.motif_id, !right.is_rev)) {
                    cand_models.push((right.motif_id, !right.is_rev));
                }
            }
            let same_strand_family = left.is_rev == right.is_rev;
            let mut best_rescue: Option<CopySpan> = None;
            for (mid, is_rev) in cand_models {
                let mvec = if is_rev { &motif_rev[mid] } else { &motif_fwd[mid] };
                let m = mvec.len();
                if gap_len >= m {
                    continue;
                }
                if let Some((sc, cig, non_i)) = try_align_short_internal_gap(
                    gap_seq,
                    mvec,
                    m,
                    gap_go,
                    gap_ge,
                    params,
                    same_strand_family && is_rev == left.is_rev,
                    min_similarity,
                ) {
                    let replace = best_rescue.as_ref().is_none_or(|prev| sc > prev.score);
                    if replace {
                        best_rescue = Some(CopySpan {
                            start: left.end,
                            end: right.start,
                            motif_id: mid,
                            is_rev,
                            score: sc,
                            cigar: cig,
                            non_i_ops: non_i,
                            require_abut: false,
                        });
                    }
                }
            }
            if let Some(rescued) = best_rescue {
                out.push(rescued);
            }
        } else {
            let seg_open = segment_open_cost(min_m, params).max(0) as usize;
            let base_cap = ((seg_open * 2) / (params.match_score.max(1) as usize) + max_m).min(if reverse { 64 } else { 48 });
            let max_rescue_len = if reverse && max_m <= 12 {
                120
            } else {
                base_cap
            };
            if gap_len <= max_rescue_len {
                if reverse {
                    let mut cand_mids = vec![left.motif_id];
                    if right.motif_id != left.motif_id {
                        cand_mids.push(right.motif_id);
                    }
                    let mut best_ds: Option<(i32, Vec<CopySpan>)> = None;
                    for mid in cand_mids {
                        let mf = &motif_fwd[mid];
                        let mr = &motif_rev[mid];
                        if mf.len() > gap_len {
                            continue;
                        }
                        let cand = if mf != mr {
                            try_align_short_double_strand_gap(
                                gap_seq,
                                left.end,
                                mf,
                                mr,
                                mid,
                                gap_go,
                                gap_ge,
                                params,
                                min_similarity,
                            )
                        } else {
                            try_align_short_cyclic_gap(
                                gap_seq,
                                left.end,
                                mf,
                                mid,
                                false,
                                gap_go,
                                gap_ge,
                                params,
                                min_similarity,
                            )
                        };
                        if let Some((tot_sc, spans)) = cand {
                            let replace = best_ds.as_ref().is_none_or(|(prev_sc, _)| tot_sc > *prev_sc);
                            if replace {
                                best_ds = Some((tot_sc, spans));
                            }
                        }
                    }
                    if let Some((_, spans)) = best_ds {
                        out.extend(spans);
                    }
                } else {
                    let mut cand_models: Vec<(usize, bool)> = vec![(left.motif_id, left.is_rev)];
                    if (right.motif_id, right.is_rev) != (left.motif_id, left.is_rev) {
                        cand_models.push((right.motif_id, right.is_rev));
                    }
                    let mut best_cyclic: Option<(i32, Vec<CopySpan>)> = None;
                    for (mid, is_rev) in cand_models {
                        let mvec = if is_rev { &motif_rev[mid] } else { &motif_fwd[mid] };
                        if mvec.len() > gap_len {
                            continue;
                        }
                        if let Some((tot_sc, spans)) = try_align_short_cyclic_gap(
                            gap_seq,
                            left.end,
                            mvec,
                            mid,
                            is_rev,
                            gap_go,
                            gap_ge,
                            params,
                            min_similarity,
                        ) {
                            let replace = best_cyclic.as_ref().is_none_or(|(prev_sc, _)| tot_sc > *prev_sc);
                            if replace {
                                best_cyclic = Some((tot_sc, spans));
                            }
                        }
                    }
                    if let Some((_, spans)) = best_cyclic {
                        out.extend(spans);
                    }
                }
            }
        }
    }
    out
}

/// Remove isolated short (<40bp, <1.8 copies) micro-islands separated by >=50bp gaps when the sequence
/// already carries genuine TR arrays (>=2.0 copies), eliminating spurious TE-internal micro-hits.
fn filter_isolated_micro_islands(spans: Vec<CopySpan>, motif_lens: &[usize]) -> Vec<CopySpan> {
    if spans.is_empty() {
        return spans;
    }
    let mut islands: Vec<(usize, usize)> = Vec::new(); // (start_idx, end_idx_excl)
    let mut cur_s = 0usize;
    for i in 1..spans.len() {
        if spans[i].start.saturating_sub(spans[i - 1].end) >= 50 {
            islands.push((cur_s, i));
            cur_s = i;
        }
    }
    islands.push((cur_s, spans.len()));

    let mut has_strong_island = false;
    let mut keep_island = vec![true; islands.len()];
    for (ii, &(s_idx, e_idx)) in islands.iter().enumerate() {
        let mut cn = 0.0_f64;
        for sp in &spans[s_idx..e_idx] {
            let ml = motif_lens.get(sp.motif_id).copied().unwrap_or(1).max(1);
            cn += (sp.non_i_ops as f64) / (ml as f64);
        }
        let bp = spans[e_idx - 1].end.saturating_sub(spans[s_idx].start);
        if cn >= 2.0 {
            has_strong_island = true;
        } else if cn < 1.8 && bp < 40 {
            keep_island[ii] = false;
        }
    }

    if !has_strong_island || keep_island.iter().all(|&k| k) {
        return spans;
    }

    let mut filtered = Vec::with_capacity(spans.len());
    for (ii, &(s_idx, e_idx)) in islands.iter().enumerate() {
        if keep_island[ii] {
            filtered.extend_from_slice(&spans[s_idx..e_idx]);
        }
    }
    filtered
}

/// Annotate one window slice `win_enc` against all candidate motifs (`+` and optionally `-`).
#[allow(clippy::too_many_arguments)]
fn annotate_one_window(
    win_enc: &[i8],
    motif_fwd: &[Vec<i8>],
    motif_rev: &[Vec<i8>],
    reverse: bool,
    params: &ScoringParams,
    min_similarity: f64,
) -> Vec<CopySpan> {
    if win_enc.is_empty() || motif_fwd.is_empty() {
        return Vec::new();
    }
    let (go, ge) = compute_scaled_gaps(win_enc, params);
    let n_motifs = motif_fwd.len();
    let use_screen = n_motifs >= 4;

    let mut all_spans: Vec<CopySpan> = Vec::new();
    for (mid, mf) in motif_fwd.iter().enumerate() {
        let m = mf.len();
        if m == 0 {
            continue;
        }
        let mr = &motif_rev[mid];
        if reverse && mr != mf && m <= DS_BSTATE_MAX_MOTIF_LEN {
            let segs = align_motif_with_bg_ds(win_enc, &go, &ge, mf, mr, params);
            for (is_rev, seg) in segs {
                all_spans.extend(split_segment_to_copy_spans(
                    &seg,
                    m,
                    mid,
                    is_rev,
                    &go,
                    &ge,
                    params,
                    min_similarity,
                ));
            }
            continue;
        }
        if !use_screen || m < 100 || motif_matches_7mer_screen(win_enc, mf, 2) {
            let segs = align_motif_with_bg(win_enc, &go, &ge, mf, params);
            for seg in segs {
                all_spans.extend(split_segment_to_copy_spans(
                    &seg,
                    m,
                    mid,
                    false,
                    &go,
                    &ge,
                    params,
                    min_similarity,
                ));
            }
        }
        if reverse {
            // Skip duplicate DP pass only if motif is an exact base palindrome (mf == mr)
            if mr != mf && (!use_screen || m < 100 || motif_matches_7mer_screen(win_enc, mr, 2)) {
                let segs = align_motif_with_bg(win_enc, &go, &ge, mr, params);
                for seg in segs {
                    all_spans.extend(split_segment_to_copy_spans(
                        &seg,
                        m,
                        mid,
                        true,
                        &go,
                        &ge,
                        params,
                        min_similarity,
                    ));
                }
            }
        }
    }

    run_dp_window(win_enc.len(), all_spans)
}

/// Merge overlapping per-window `CopySpan` lists for a single sequence at shared copy boundaries
/// (falls back cleanly to `next.start >= prev_end` when no exact shared boundary exists in overlap).
fn stitch_sequence_windows(
    win_results: Vec<(usize, usize, Vec<CopySpan>)>, // (w_start, w_end, spans_in_win_coords)
) -> Vec<CopySpan> {
    if win_results.is_empty() {
        return Vec::new();
    }
    let mut iter = win_results.into_iter();
    let (first_s, first_e, first_spans) = iter.next().unwrap();
    let mut merged: Vec<CopySpan> = first_spans
        .into_iter()
        .map(|mut sp| {
            sp.start += first_s;
            sp.end += first_s;
            sp
        })
        .collect();
    let mut prev_end = first_e;

    for (ws, we, spans) in iter {
        let global_spans: Vec<CopySpan> = spans
            .into_iter()
            .map(|mut sp| {
                sp.start += ws;
                sp.end += ws;
                sp
            })
            .collect();

        if merged.is_empty() {
            merged = global_spans;
            prev_end = we;
            continue;
        }
        if global_spans.is_empty() {
            prev_end = we;
            continue;
        }

        let mid = (ws + prev_end) / 2;
        // Look for an exact shared copy boundary `p` inside overlap `[ws + 32, prev_end - 32]` closest to `mid`
        let next_starts: FastSet<usize> = global_spans
            .iter()
            .filter(|s| s.start >= ws && s.start <= prev_end)
            .map(|s| s.start)
            .collect();

        let mut best_cut: Option<usize> = None;
        let mut best_dist = usize::MAX;
        for sp in &merged {
            if sp.end >= ws && sp.end <= prev_end && next_starts.contains(&sp.end) {
                let d = sp.end.abs_diff(mid);
                if d < best_dist {
                    best_dist = d;
                    best_cut = Some(sp.end);
                }
            }
        }

        if let Some(cut) = best_cut {
            merged.retain(|s| s.end <= cut);
            for sp in global_spans {
                if sp.start >= cut {
                    merged.push(sp);
                }
            }
        } else {
            // Trim merged right before `mid` and resume from next non-overlapping span
            let cut_idx = merged
                .iter()
                .rposition(|s| s.end <= mid)
                .map(|idx| idx + 1)
                .unwrap_or(0);
            merged.truncate(cut_idx);
            let cur_end = merged.last().map(|s| s.end).unwrap_or(ws);
            for sp in global_spans {
                if sp.start >= cur_end {
                    merged.push(sp);
                }
            }
        }
        prev_end = we;
    }

    merged
}

#[derive(Clone, Debug)]
struct PreparedSeq {
    chrom: String,
    raw_len: usize,
    valid_enc: Vec<i8>,
    valid_str: String,
    valid2raw: Vec<usize>,
}

fn prepare_sequence(chrom: &str, raw_seq: &str) -> PreparedSeq {
    let bytes = raw_seq.as_bytes();
    let raw_len = bytes.len();
    let mut valid_enc = Vec::with_capacity(raw_len);
    let mut valid_chars = Vec::with_capacity(raw_len);
    let mut valid2raw = Vec::with_capacity(raw_len);
    for (idx, &b) in bytes.iter().enumerate() {
        let u = b.to_ascii_uppercase();
        let code = match u {
            b'A' => 0i8,
            b'C' => 1i8,
            b'G' => 2i8,
            b'T' => 3i8,
            _ => continue,
        };
        valid_enc.push(code);
        valid_chars.push(u);
        valid2raw.push(idx);
    }
    let valid_str = unsafe { String::from_utf8_unchecked(valid_chars) };
    PreparedSeq {
        chrom: chrom.to_string(),
        raw_len,
        valid_enc,
        valid_str,
        valid2raw,
    }
}

/// Complete end-to-end in-memory annotation entry point (called from PyO3 `anno_sequences`).
pub fn anno_sequences_rs(
    sequences: &[(String, String)],
    ref_motifs: &[(String, String)],
    cfg: &AnnoConfig,
) -> AnnoResult {
    anno_sequences_rs_checked(sequences, ref_motifs, cfg)
        .unwrap_or_else(|e| panic!("{e}"))
}

/// Checked end-to-end annotation entry point returning `Err` cleanly when `--gpu-strict` fails.
pub fn anno_sequences_rs_checked(
    sequences: &[(String, String)],
    ref_motifs: &[(String, String)],
    cfg: &AnnoConfig,
) -> Result<AnnoResult, String> {
    let pool = ThreadPoolBuilder::new()
        .num_threads(cfg.threads.max(1))
        .build();
    match pool {
        Ok(p) => p.install(|| anno_sequences_inner(sequences, ref_motifs, cfg)),
        Err(_) => anno_sequences_inner(sequences, ref_motifs, cfg),
    }
}

fn anno_sequences_inner(
    sequences: &[(String, String)],
    ref_motifs: &[(String, String)],
    cfg: &AnnoConfig,
) -> Result<AnnoResult, String> {
    if sequences.is_empty() {
        return Ok(AnnoResult::default());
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

    let prepared: Vec<PreparedSeq> = sequences
        .par_iter()
        .map(|(name, seq)| prepare_sequence(name, seq))
        .collect();

    let min_valid_len = prepared
        .iter()
        .map(|p| p.valid_enc.len())
        .filter(|&l| l > 0)
        .min()
        .unwrap_or(0);

    // Build windows for Track A k-mer census
    let mut effective_k = cfg.ksize;
    let mut discovered: Vec<DiscoveredMotif> = Vec::new();

    if !cfg.no_denovo {
        let dbg_cfg_base = DbgConfig {
            ksize: cfg.ksize,
            motifnum: cfg.motifnum,
            kratio: cfg.kratio,
            kmin: cfg.kmin,
            lmin: cfg.lmin,
            lmax: cfg.lmax,
            reverse: cfg.reverse,
            auto: cfg.auto,
            scoring: cfg.scoring,
            threads: cfg.threads.max(1),
        };

        let max_valid_len = prepared
            .iter()
            .map(|p| p.valid_enc.len())
            .max()
            .unwrap_or(0);

        // Run Track B consensus detector when `--auto` is enabled on substantial arrays (max_len >= 150)
        // so short exact partial-copy benchmarks (<150bp) avoid fuzzy consensus smearing across partial gaps.
        let mut track_b_motifs = Vec::new();
        let mut dom_period = None;
        if cfg.auto && max_valid_len >= 150 {
            let valid_pairs: Vec<(String, String)> = prepared
                .iter()
                .filter(|p| !p.valid_str.is_empty())
                .map(|p| (p.chrom.clone(), p.valid_str.clone()))
                .collect();
            let (tb, dp) = discover_motifs_track_b(&valid_pairs, &dbg_cfg_base);
            track_b_motifs = tb;
            dom_period = dp;
        }
        effective_k = auto_select_ksize(cfg.ksize, dom_period, min_valid_len);

        // When Track B already locked a clean consensus (`dom_period >= 12`), skip noisy Track A
        // bubble enumeration so high-divergence medium arrays (e.g. 14–30bp, mr=15-20%) aren't shredded into
        // dozens of mutant motif IDs that fragment downstream region calls.
        // When `detect_short_str_mosaic` locked a short-STR mosaic (`3 <= dom_period <= 10`) under `--reverse`,
        // keep Track A enabled to discover same-length SNV variants (e.g. `ATTGG` + `ATTCG`) while bounding
        // `lmin`/`lmax` to `[dom_p..=dom_p+1]` so truncated fragments and chimeric `M+rc(M)` bubbles are excluded.
        let mut track_a_motifs = if dom_period.is_some_and(|p| p >= 12) && !track_b_motifs.is_empty() {
            Vec::new()
        } else {
            let mut dbg_cfg = dbg_cfg_base.clone();
            dbg_cfg.ksize = effective_k;
            if cfg.reverse && cfg.auto && !track_b_motifs.is_empty() {
                if let Some(dp) = dom_period.filter(|&p| (3..=10).contains(&p)) {
                    let lo = cfg.lmin.unwrap_or(1).max(dp);
                    let max_dp = if track_b_motifs.len() == 1 { dp } else { dp + 1 };
                    let hi = cfg.lmax.unwrap_or(usize::MAX).min(max_dp);
                    if lo <= hi {
                        dbg_cfg.lmin = Some(lo);
                        dbg_cfg.lmax = Some(hi);
                    }
                }
            }
            let padded_seqs: Vec<Vec<i8>> = prepared
                .par_iter()
                .filter(|p| !p.valid_enc.is_empty())
                .map(|p| adaptive_tail_pad(&p.valid_enc, effective_k))
                .collect();
            let padded_refs: Vec<&[i8]> = padded_seqs.iter().map(|v| v.as_slice()).collect();
            find_motifs_dbg(&padded_refs, &dbg_cfg)
        };

        // Fallback Track B if Track A returned 0 motifs (e.g. highly diverged TR or noisy consensus)
        if track_a_motifs.is_empty() && track_b_motifs.is_empty() {
            let valid_pairs: Vec<(String, String)> = prepared
                .iter()
                .filter(|p| !p.valid_str.is_empty())
                .map(|p| (p.chrom.clone(), p.valid_str.clone()))
                .collect();
            let (tb, _) = discover_motifs_track_b(&valid_pairs, &dbg_cfg_base);
            track_b_motifs = tb;
        }

        // Lock Track B consensus motifs ahead and merge Track A motifs (respecting canonical/RC dedup)
        let mut combined_map: FastMap<String, DiscoveredMotif> = FastMap::default();
        for m in track_b_motifs.into_iter().chain(track_a_motifs.drain(..)) {
            let key = strand_canonical_key(&m.seq, cfg.reverse);
            if let Some(prev) = combined_map.get_mut(&key) {
                prev.support = prev.support.saturating_add(m.support);
                prev.from_consensus |= m.from_consensus;
            } else {
                combined_map.insert(
                    key.clone(),
                    DiscoveredMotif {
                        seq: key,
                        support: m.support,
                        from_consensus: m.from_consensus,
                    },
                );
            }
        }
        discovered = combined_map.into_values().collect();
        discovered.sort_unstable_by(|a, b| {
            b.from_consensus
                .cmp(&a.from_consensus)
                .then_with(|| b.support.cmp(&a.support))
                .then_with(|| a.seq.cmp(&b.seq))
        });
    }

    let pool = polish_candidate_motifs(discovered, ref_motifs, cfg);
    if pool.is_empty() {
        // Still emit unannotated `.` rows if no motifs exist
        return Ok(build_empty_motif_result(&prepared, effective_k));
    }

    let motif_fwd: Vec<Vec<i8>> = pool
        .iter()
        .map(|e| encode_seq_bytes(e.seq.as_bytes()))
        .collect();
    let motif_rev: Vec<Vec<i8>> = pool
        .iter()
        .map(|e| encode_seq_bytes(reverse_complement(&e.seq).as_bytes()))
        .collect();

    let max_m = motif_fwd.iter().map(|v| v.len()).max().unwrap_or(1);
    let eff_win = cfg.seq_win_size.max(max_m.saturating_mul(4)).max(64);
    let eff_ovlp = cfg
        .seq_ovlp_size
        .max(max_m.saturating_mul(2))
        .min(eff_win / 2);
    let win_step = (eff_win - eff_ovlp).max(1);

    // Flatten `(seq_idx, w_idx, w_start, w_end)` jobs so long sequences parallelize across all threads!
    let mut win_jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (si, p) in prepared.iter().enumerate() {
        let vl = p.valid_enc.len();
        if vl == 0 {
            continue;
        }
        let mut ws = 0usize;
        let mut wi = 0usize;
        loop {
            let we = (ws + eff_win).min(vl);
            win_jobs.push((si, wi, ws, we));
            wi += 1;
            if we == vl {
                break;
            }
            ws += win_step;
        }
    }

    // Parallel B-state + run_dp annotation across all windows (optional Mega-Batch GPU offload)
    let n_motifs = motif_fwd.len();
    let use_screen = n_motifs >= 4;
    let mut gpu_win_spans: Option<Vec<Vec<CopySpan>>> = None;

    if let Some(ref backend) = gpu_backend {
        let ds_cpu_mids: Vec<usize> = (0..n_motifs)
            .filter(|&mid| {
                let mf = &motif_fwd[mid];
                let mr = &motif_rev[mid];
                cfg.reverse && mr != mf && !mf.is_empty() && mf.len() <= DS_BSTATE_MAX_MOTIF_LEN
            })
            .collect();
        let is_ds_mid = |mid: usize| -> bool {
            let mf = &motif_fwd[mid];
            let mr = &motif_rev[mid];
            cfg.reverse && mr != mf && !mf.is_empty() && mf.len() <= DS_BSTATE_MAX_MOTIF_LEN
        };

        let win_slices: Vec<&[i8]> = win_jobs
            .iter()
            .map(|&(si, _, ws, we)| &prepared[si].valid_enc[ws..we])
            .collect();
        let mut oriented_motifs: Vec<&[i8]> = Vec::with_capacity(n_motifs * if cfg.reverse { 2 } else { 1 });
        for mf in &motif_fwd {
            oriented_motifs.push(mf.as_slice());
        }
        if cfg.reverse {
            for mr in &motif_rev {
                oriented_motifs.push(mr.as_slice());
            }
        }

        // Pre-filter active `(win_idx, mid, is_rev)` pairs in parallel using identical 7-mer screen
        let per_win_pairs: Vec<Vec<(usize, bool, usize)>> = (0..win_jobs.len())
            .into_par_iter()
            .map(|widx| {
                let win_enc = win_slices[widx];
                let mut list = Vec::new();
                for mid in 0..n_motifs {
                    let mf = &motif_fwd[mid];
                    let m = mf.len();
                    if m == 0 || is_ds_mid(mid) {
                        continue;
                    }
                    if !use_screen || m < 100 || motif_matches_7mer_screen(win_enc, mf, 2) {
                        list.push((mid, false, mid));
                    }
                    if cfg.reverse {
                        let mr = &motif_rev[mid];
                        if mr != mf && (!use_screen || m < 100 || motif_matches_7mer_screen(win_enc, mr, 2)) {
                            list.push((mid, true, n_motifs + mid));
                        }
                    }
                }
                list
            })
            .collect();

        let mut total_gpu_cells: u64 = 0;
        let mut gpu_tasks: Vec<crate::cuda::BStateGpuTask> = Vec::new();
        let mut gpu_task_map: Vec<(usize, usize)> = Vec::new(); // (widx, local_pair_idx)
        let mut cpu_extra_map: Vec<(usize, usize)> = Vec::new();

        for (widx, plist) in per_win_pairs.iter().enumerate() {
            let wl = win_slices[widx].len() as u64;
            for (pidx, &(_mid, _is_rev, omid)) in plist.iter().enumerate() {
                let m = oriented_motifs[omid].len();
                if m <= crate::cuda::MAX_GPU_MOTIF_LEN {
                    total_gpu_cells = total_gpu_cells.saturating_add(wl * (m as u64));
                    gpu_tasks.push(crate::cuda::BStateGpuTask {
                        win_idx: widx,
                        motif_idx: omid,
                        seg_open: segment_open_cost(m, &cfg.scoring),
                    });
                    gpu_task_map.push((widx, pidx));
                } else {
                    cpu_extra_map.push((widx, pidx));
                }
            }
        }

        if total_gpu_cells >= crate::cuda::gpu_min_cells(2_000_000) && !gpu_tasks.is_empty() {
            match backend.bstate_cyclic_dp_batch(&win_slices, &oriented_motifs, &gpu_tasks, &cfg.scoring) {
                Ok((mut gpu_segs, overflow_indices)) => {
                    // Run any oversized (`m > 1024`) or trace-overflowed tasks cleanly on CPU
                    let mut fallback_indices: Vec<(usize, usize)> = cpu_extra_map;
                    for ovf_tidx in overflow_indices {
                        fallback_indices.push(gpu_task_map[ovf_tidx]);
                    }
                    let fallback_segs: Vec<((usize, usize), Vec<LocalSegment>)> = fallback_indices
                        .into_par_iter()
                        .map(|(widx, pidx)| {
                            let win_enc = win_slices[widx];
                            let (go, ge) = compute_scaled_gaps(win_enc, &cfg.scoring);
                            let (_mid, _is_rev, omid) = per_win_pairs[widx][pidx];
                            let segs = align_motif_with_bg(win_enc, &go, &ge, oriented_motifs[omid], &cfg.scoring);
                            ((widx, pidx), segs)
                        })
                        .collect();

                    let mut per_win_segs: Vec<Vec<Vec<LocalSegment>>> = per_win_pairs
                        .iter()
                        .map(|plist| vec![Vec::new(); plist.len()])
                        .collect();

                    for (tidx, segs) in gpu_segs.drain(..).enumerate() {
                        if !segs.is_empty() {
                            let (widx, pidx) = gpu_task_map[tidx];
                            per_win_segs[widx][pidx] = segs
                                .into_iter()
                                .map(|gs| LocalSegment {
                                    start: gs.start,
                                    start_j: gs.start_j,
                                    ops: gs.ops,
                                })
                                .collect();
                        }
                    }
                    for ((widx, pidx), segs) in fallback_segs {
                        per_win_segs[widx][pidx] = segs;
                    }

                    let spans_by_win: Vec<Vec<CopySpan>> = (0..win_jobs.len())
                        .into_par_iter()
                        .map(|widx| {
                            let win_enc = win_slices[widx];
                            let (go, ge) = compute_scaled_gaps(win_enc, &cfg.scoring);
                            let mut all_spans = Vec::new();
                            for &mid in &ds_cpu_mids {
                                let mf = &motif_fwd[mid];
                                let mr = &motif_rev[mid];
                                let m = mf.len();
                                for (is_rev, seg) in align_motif_with_bg_ds(win_enc, &go, &ge, mf, mr, &cfg.scoring) {
                                    all_spans.extend(split_segment_to_copy_spans(
                                        &seg,
                                        m,
                                        mid,
                                        is_rev,
                                        &go,
                                        &ge,
                                        &cfg.scoring,
                                        cfg.annotation_min_similarity,
                                    ));
                                }
                            }
                            for (pidx, &(mid, is_rev, omid)) in per_win_pairs[widx].iter().enumerate() {
                                let m = oriented_motifs[omid].len();
                                for seg in &per_win_segs[widx][pidx] {
                                    all_spans.extend(split_segment_to_copy_spans(
                                        seg,
                                        m,
                                        mid,
                                        is_rev,
                                        &go,
                                        &ge,
                                        &cfg.scoring,
                                        cfg.annotation_min_similarity,
                                    ));
                                }
                            }
                            run_dp_window(win_enc.len(), all_spans)
                        })
                        .collect();

                    gpu_win_spans = Some(spans_by_win);
                }
                Err(e) => {
                    if cfg.gpu_strict {
                        return Err(e);
                    }
                    eprintln!("[vampire-gpu] warning: GPU anno DP failed ({e}), falling back to CPU");
                }
            }
        }
    }

    let win_outputs: Vec<(usize, usize, usize, usize, Vec<CopySpan>)> = if let Some(spans_vec) = gpu_win_spans {
        win_jobs
            .iter()
            .zip(spans_vec)
            .map(|(&(si, wi, ws, we), spans)| (si, wi, ws, we, spans))
            .collect()
    } else {
        win_jobs
            .par_iter()
            .map(|&(si, wi, ws, we)| {
                let enc_slice = &prepared[si].valid_enc[ws..we];
                let spans = annotate_one_window(
                    enc_slice,
                    &motif_fwd,
                    &motif_rev,
                    cfg.reverse,
                    &cfg.scoring,
                    cfg.annotation_min_similarity,
                );
                (si, wi, ws, we, spans)
            })
            .collect()
    };

    // Group windows back per sequence
    let mut per_seq_wins: Vec<Vec<(usize, usize, Vec<CopySpan>)>> =
        vec![Vec::new(); prepared.len()];
    for (si, wi, ws, we, spans) in win_outputs {
        let _ = wi;
        per_seq_wins[si].push((ws, we, spans));
    }

    // Stitch windows + run short internal partial-copy rescue + isolated micro-island filtering per sequence in parallel
    let motif_lens: Vec<usize> = motif_fwd.iter().map(|v| v.len()).collect();
    let per_seq_spans: Vec<Vec<CopySpan>> = per_seq_wins
        .into_par_iter()
        .enumerate()
        .map(|(si, mut wins)| {
            wins.sort_unstable_by_key(|w| w.0);
            let stitched = stitch_sequence_windows(wins);
            let (go, ge) = compute_scaled_gaps(&prepared[si].valid_enc, &cfg.scoring);
            let rescued = rescue_internal_partial_gaps(
                &prepared[si].valid_enc,
                &go,
                &ge,
                stitched,
                &motif_fwd,
                &motif_rev,
                &cfg.scoring,
                cfg.reverse,
                cfg.annotation_min_similarity,
            );
            if !cfg.no_denovo && prepared[si].valid_enc.len() >= 1000 {
                filter_isolated_micro_islands(rescued, &motif_lens)
            } else {
                rescued
            }
        })
        .collect();

    // Aggregate per-motif copy numbers (and strand support) across all sequences, rank descending, filter unused
    let mut raw_cn_by_mid = vec![0.0_f64; pool.len()];
    let mut plus_cn_by_mid = vec![0.0_f64; pool.len()];
    let mut minus_cn_by_mid = vec![0.0_f64; pool.len()];
    for spans in &per_seq_spans {
        for sp in spans {
            let m = pool[sp.motif_id].seq.len();
            if m > 0 {
                let c = (sp.non_i_ops as f64) / (m as f64);
                raw_cn_by_mid[sp.motif_id] += c;
                if sp.is_rev {
                    minus_cn_by_mid[sp.motif_id] += c;
                } else {
                    plus_cn_by_mid[sp.motif_id] += c;
                }
            }
        }
    }

    let mut active_indices: Vec<usize> = (0..pool.len())
        .filter(|&mid| raw_cn_by_mid[mid] > 0.0)
        .collect();
    active_indices.sort_unstable_by(|&a, &b| {
        raw_cn_by_mid[b]
            .partial_cmp(&raw_cn_by_mid[a])
            .unwrap_or(Ordering::Equal)
            .then_with(|| pool[a].seq.cmp(&pool[b].seq))
    });

    if active_indices.is_empty() {
        return Ok(build_empty_motif_result(&prepared, effective_k));
    }

    // If a motif was predominantly observed on `-` strand (under `--reverse`), normalize motif sequence
    // to its majority `+` frame so the dominant array reads `+` and minority inversions read `-` (unless ref label locked with `--force`).
    let mut flip_strand_by_mid = vec![false; pool.len()];
    for &old_id in &active_indices {
        if cfg.reverse
            && !cfg.force
            && minus_cn_by_mid[old_id] > plus_cn_by_mid[old_id] + 1e-9
        {
            flip_strand_by_mid[old_id] = true;
        }
    }

    let mut old_to_new_id: Vec<Option<usize>> = vec![None; pool.len()];
    let mut final_motifs: Vec<AnnoMotif> = Vec::with_capacity(active_indices.len());
    for (new_id, &old_id) in active_indices.iter().enumerate() {
        old_to_new_id[old_id] = Some(new_id);
        let cn_rounded = (raw_cn_by_mid[old_id] * 10.0).round() / 10.0;
        let motif_seq = if flip_strand_by_mid[old_id] {
            booth_canonicalize(&reverse_complement(&pool[old_id].seq))
        } else {
            pool[old_id].seq.clone()
        };
        final_motifs.push(AnnoMotif {
            id: new_id,
            motif: motif_seq,
            copy_number: cn_rounded,
            label: pool[old_id].label.clone(),
        });
    }

    let distances =
        compute_motif_distances_rs_with_gpu(&final_motifs, cfg.threads, gpu_backend.as_deref());

    // Emit final `annotation` and `concise` rows with full leading/internal/trailing `.` gaps
    let mut annotations: Vec<AnnoRow> = Vec::new();
    let mut concise: Vec<AnnoConciseRow> = Vec::with_capacity(prepared.len());

    for (p, spans) in prepared.iter().zip(per_seq_spans.iter()) {
        let vl = p.valid_enc.len();
        if vl == 0 {
            if p.raw_len > 0 {
                annotations.push(AnnoRow {
                    chrom: p.chrom.clone(),
                    length: p.raw_len,
                    start: 1,
                    end: p.raw_len,
                    motif: ".".to_string(),
                    orientation: ".".to_string(),
                    sequence: String::new(),
                    score: 0,
                    cigar: format!("{}N", p.raw_len),
                });
                concise.push(AnnoConciseRow {
                    chrom: p.chrom.clone(),
                    length: p.raw_len,
                    start: 1,
                    end: p.raw_len,
                    motif: ".".to_string(),
                    orientation: ".".to_string(),
                    copy_number: 0.0,
                    score: 0,
                    cigar: format!("{}N", p.raw_len),
                });
            }
            continue;
        }

        let mut cursor = 0usize;
        let mut seq_rows: Vec<AnnoRow> = Vec::with_capacity(spans.len() + 2);
        let mut motif_id_strs: Vec<String> = Vec::new();
        let mut orient_strs: Vec<String> = Vec::new();
        let mut total_cn = 0.0_f64;
        let mut total_score = 0i32;
        let mut full_cigar = String::new();

        for sp in spans {
            let Some(new_mid) = old_to_new_id[sp.motif_id] else {
                continue;
            };
            if sp.start > cursor {
                let gl = sp.start - cursor;
                let g_cig = format!("{gl}N");
                let r_start = p.valid2raw[cursor] + 1;
                let r_end = p.valid2raw[sp.start - 1] + 1;
                seq_rows.push(AnnoRow {
                    chrom: p.chrom.clone(),
                    length: p.raw_len,
                    start: r_start,
                    end: r_end,
                    motif: ".".to_string(),
                    orientation: ".".to_string(),
                    sequence: p.valid_str[cursor..sp.start].to_string(),
                    score: 0,
                    cigar: g_cig.clone(),
                });
                full_cigar.push_str(&g_cig);
            }

            let mid_str = new_mid.to_string();
            let is_rev = sp.is_rev ^ flip_strand_by_mid[sp.motif_id];
            let orient = if is_rev { "-" } else { "+" };
            let r_start = p.valid2raw[sp.start] + 1;
            let r_end = p.valid2raw[sp.end - 1] + 1;
            seq_rows.push(AnnoRow {
                chrom: p.chrom.clone(),
                length: p.raw_len,
                start: r_start,
                end: r_end,
                motif: mid_str.clone(),
                orientation: orient.to_string(),
                sequence: p.valid_str[sp.start..sp.end].to_string(),
                score: sp.score,
                cigar: sp.cigar.clone(),
            });
            motif_id_strs.push(mid_str);
            orient_strs.push(orient.to_string());
            let mlen = final_motifs[new_mid].motif.len();
            if mlen > 0 {
                total_cn += (sp.non_i_ops as f64) / (mlen as f64);
            }
            total_score = total_score.saturating_add(sp.score);
            full_cigar.push_str(&sp.cigar);
            cursor = sp.end;
        }

        if cursor < vl {
            let gl = vl - cursor;
            let g_cig = format!("{gl}N");
            let r_start = p.valid2raw[cursor] + 1;
            let r_end = p.valid2raw[vl - 1] + 1;
            seq_rows.push(AnnoRow {
                chrom: p.chrom.clone(),
                length: p.raw_len,
                start: r_start,
                end: r_end,
                motif: ".".to_string(),
                orientation: ".".to_string(),
                sequence: p.valid_str[cursor..vl].to_string(),
                score: 0,
                cigar: g_cig.clone(),
            });
            full_cigar.push_str(&g_cig);
        }

        let c_start = seq_rows.first().map(|r| r.start).unwrap_or(1);
        let c_end = seq_rows.last().map(|r| r.end).unwrap_or(p.raw_len);
        let cn_rounded = (total_cn * 10.0).round() / 10.0;
        let c_motif = if motif_id_strs.is_empty() {
            ".".to_string()
        } else {
            motif_id_strs.join(",")
        };
        let c_orient = if orient_strs.is_empty() {
            ".".to_string()
        } else {
            orient_strs.join(",")
        };

        concise.push(AnnoConciseRow {
            chrom: p.chrom.clone(),
            length: p.raw_len,
            start: c_start,
            end: c_end,
            motif: c_motif,
            orientation: c_orient,
            copy_number: cn_rounded,
            score: total_score,
            cigar: full_cigar,
        });
        annotations.extend(seq_rows);
    }

    Ok(AnnoResult {
        motifs: final_motifs,
        distances,
        annotations,
        concise,
        auto_ksize: effective_k,
    })
}

fn build_empty_motif_result(prepared: &[PreparedSeq], effective_k: usize) -> AnnoResult {
    let mut annotations = Vec::with_capacity(prepared.len());
    let mut concise = Vec::with_capacity(prepared.len());
    for p in prepared {
        if p.raw_len == 0 {
            continue;
        }
        let vl = p.valid_enc.len();
        let (r_start, r_end, cig, seq) = if vl > 0 {
            (
                p.valid2raw[0] + 1,
                p.valid2raw[vl - 1] + 1,
                format!("{vl}N"),
                p.valid_str.clone(),
            )
        } else {
            (1, p.raw_len, format!("{}N", p.raw_len), String::new())
        };
        annotations.push(AnnoRow {
            chrom: p.chrom.clone(),
            length: p.raw_len,
            start: r_start,
            end: r_end,
            motif: ".".to_string(),
            orientation: ".".to_string(),
            sequence: seq,
            score: 0,
            cigar: cig.clone(),
        });
        concise.push(AnnoConciseRow {
            chrom: p.chrom.clone(),
            length: p.raw_len,
            start: r_start,
            end: r_end,
            motif: ".".to_string(),
            orientation: ".".to_string(),
            copy_number: 0.0,
            score: 0,
            cigar: cig,
        });
    }
    AnnoResult {
        motifs: Vec::new(),
        distances: Vec::new(),
        annotations,
        concise,
        auto_ksize: effective_k,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_reverse_strand_symmetry_when_rc_also_discovered() {
        // Construct a locus where BOTH ATTGG (+) and CCAAT (-) appear multiple times cleanly
        let fwd_block = "ATTGG".repeat(12); // 60 bp
        let rev_block = reverse_complement(&"ATTGG".repeat(4)); // 20 bp CCAAT
        let seq = format!("{fwd_block}{rev_block}{fwd_block}");

        let cfg = AnnoConfig {
            ksize: 5,
            kmin: 1,
            kratio: 0.0,
            reverse: true,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("sym".to_string(), seq)], &[], &cfg);
        assert!(
            res.motifs.iter().any(|m| m.motif == "ATTGG"),
            "Expected ATTGG motif, got {:?}",
            res.motifs
        );
        // Must have a single dominant canonical motif (not duplicated by RC) AND both '+' and '-' annotations!
        let n_plus = res
            .annotations
            .iter()
            .filter(|r| r.motif == "0" && r.orientation == "+")
            .count();
        let minus_bp: usize = res
            .annotations
            .iter()
            .filter(|r| r.motif == "0" && r.orientation == "-")
            .map(|r| r.end - r.start + 1)
            .sum();
        assert!(n_plus >= 20, "Expected >=20 plus copies, got {n_plus}");
        assert_eq!(minus_bp, 20, "Expected exact 20 bp (4.0 copies) on minus strand, got {minus_bp}");
    }

    #[test]
    fn test_short_inversion_in_forward_array() {
        // 15bp motif with 2 inverted copies sandwiched inside 8 + 8 forward copies
        let unit = "ACGTGACTGACTGAC";
        let rc_unit = reverse_complement(unit);
        let seq = format!("{}{}{}", unit.repeat(8), rc_unit.repeat(2), unit.repeat(8));

        let cfg = AnnoConfig {
            ksize: 9,
            kmin: 2,
            kratio: 0.01,
            reverse: true,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("inv2".to_string(), seq)], &[], &cfg);
        let minus_rows: Vec<&AnnoRow> = res
            .annotations
            .iter()
            .filter(|r| r.motif == "0" && r.orientation == "-")
            .collect();
        let minus_bp: usize = minus_rows.iter().map(|r| r.end - r.start + 1).sum();
        assert_eq!(
            minus_bp,
            30,
            "Expected exact 30 bp (2.0 copies) on minus strand for 15bp inversion, got {:?} (motifs={:?})",
            minus_rows,
            res.motifs
        );
        assert!(
            minus_rows.iter().all(|r| r.start >= 121 && r.end <= 150),
            "Minus rows out of inversion bounds [121..150]: {minus_rows:?}"
        );
        let total_gap: usize = res
            .annotations
            .iter()
            .filter(|r| r.motif == ".")
            .map(|r| r.end - r.start + 1)
            .sum();
        assert!(
            total_gap <= 4,
            "Short clean inversion should not leave large gaps, got {total_gap}"
        );
    }

    #[test]
    fn test_zero_background_flanks_unannotated() {
        // Deterministic pseudo-random 600bp flanks around 40x ATTGG
        let bases = [b'A', b'C', b'G', b'T'];
        let mut s = 42424242u64;
        let mut make_rand = |len: usize| -> String {
            let mut out = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                out.push(bases[((s >> 60) & 3) as usize]);
            }
            String::from_utf8(out).unwrap()
        };
        let flank1 = make_rand(600);
        let flank2 = make_rand(600);
        let core = "ATTGG".repeat(40); // 200 bp [601..800]
        let seq = format!("{flank1}{core}{flank2}");

        let cfg = AnnoConfig {
            ksize: 5,
            kmin: 3,
            kratio: 0.01,
            reverse: false,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("flanked".to_string(), seq)], &[], &cfg);
        let tr_rows: Vec<&AnnoRow> = res.annotations.iter().filter(|r| r.motif != ".").collect();
        let dot_rows: Vec<&AnnoRow> = res.annotations.iter().filter(|r| r.motif == ".").collect();
        assert!(!tr_rows.is_empty());
        assert!(
            dot_rows.len() >= 2,
            "Expected leading and trailing '.' background gaps, got {:?}",
            dot_rows
        );
        // Core array boundaries should fall tightly inside [595..805]
        let first_tr_start = tr_rows.first().unwrap().start;
        let last_tr_end = tr_rows.last().unwrap().end;
        assert!(
            first_tr_start >= 595 && last_tr_end <= 805,
            "Flanks bled into TR annotation: [{first_tr_start}..{last_tr_end}]"
        );
    }

    #[test]
    fn test_partial_copy_boundaries_and_internal_rescue() {
        // Matches 004-5bp_partial + 005-18bp_partial scenarios
        let s4 = format!("{}{}{}", "ATTGG".repeat(3), "TTGG", "ATTGG".repeat(3));
        let cfg4 = AnnoConfig {
            ksize: 5,
            kmin: 1,
            kratio: 0.0,
            auto: true,
            ..AnnoConfig::default()
        };
        let res4 = anno_sequences_rs(&[("p4".to_string(), s4)], &[], &cfg4);
        assert!(
            res4.annotations.iter().all(|r| r.motif != "."),
            "Expected zero N-gaps for 004, got {:?}",
            res4.annotations
        );
        assert!(res4.concise[0].copy_number > 6.0 && res4.concise[0].copy_number <= 7.0);

        let u18 = "ACGTACCTGGTTCAGATG";
        let s5 = format!("{}{}{}", u18.repeat(3), "GTTCAG", u18.repeat(3));
        let cfg5 = AnnoConfig {
            ksize: 9,
            kmin: 1,
            kratio: 0.0,
            auto: true,
            ..AnnoConfig::default()
        };
        let res5 = anno_sequences_rs(&[("p5".to_string(), s5)], &[], &cfg5);
        assert!(
            res5.annotations.iter().all(|r| r.motif != "."),
            "Expected zero N-gaps for 005 via short-internal-partial rescue (auto_k={}, motifs={:?}), got {:?}",
            res5.auto_ksize,
            res5.motifs,
            res5.annotations
        );
        assert!(
            res5.concise[0].copy_number >= 6.0 && res5.concise[0].copy_number <= 7.0,
            "Unexpected copy_number={}",
            res5.concise[0].copy_number
        );
    }

    #[test]
    fn test_multi_window_stitching_exact_long_tr() {
        let seq = "ATTGG".repeat(1400); // 7000 bp
        let cfg = AnnoConfig {
            ksize: 5,
            kmin: 1,
            kratio: 0.0,
            seq_win_size: 5000,
            seq_ovlp_size: 1000,
            auto: false,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("long_tr".to_string(), seq)], &[], &cfg);
        assert_eq!(res.concise.len(), 1);
        assert!(
            (res.concise[0].copy_number - 1400.0).abs() < 1e-6,
            "Expected exact 1400.0 copies across window seam, got {}",
            res.concise[0].copy_number
        );
    }

    #[test]
    fn test_n_gap_valid2raw_coordinate_restoration() {
        let seq = format!("{}NNNNN{}", "ATTGG".repeat(4), "ATTGG".repeat(4));
        let cfg = AnnoConfig {
            ksize: 5,
            kmin: 1,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("nseq".to_string(), seq)], &[], &cfg);
        assert!(!res.annotations.is_empty());
        assert_eq!(res.annotations.first().unwrap().start, 1);
        assert_eq!(res.annotations.last().unwrap().end, 45);
        assert_eq!(res.concise[0].length, 45);
    }

    #[test]
    fn test_no_1bp_dot_hole_on_motif_start_insertion() {
        // 1 bp insertion right at a copy wrap boundary inside a continuous TR must never leave a '.' hole
        let unit = "ACGTAGTCATGCTAGCTGAT"; // 20 bp
        let seq = format!("{}{}{}", unit.repeat(5), "C", unit.repeat(5));
        let cfg = AnnoConfig {
            ksize: 9,
            kmin: 1,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("ins_seam".to_string(), seq)], &[], &cfg);
        assert!(
            res.annotations.iter().all(|r| r.motif != "."),
            "Unexpected '.' hole at motif-start insertion: {:?}",
            res.annotations
        );
    }

    #[test]
    fn test_short_1copy_inversion_in_5bp_array() {
        // 1 inverted copy (5 bp) sandwiched inside forward 5 bp arrays under --reverse
        let unit = "ATTGG";
        let rc_unit = reverse_complement(unit);
        let seq = format!("{}{}{}", unit.repeat(6), rc_unit, unit.repeat(6));
        let cfg = AnnoConfig {
            ksize: 5,
            kmin: 1,
            reverse: true,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("inv1_5bp".to_string(), seq)], &[], &cfg);
        let dot_bp: usize = res
            .annotations
            .iter()
            .filter(|r| r.motif == ".")
            .map(|r| r.end - r.start + 1)
            .sum();
        assert_eq!(dot_bp, 0, "Expected 0 unannotated bp, got {:?}", res.annotations);
        let minus_bp: usize = res
            .annotations
            .iter()
            .filter(|r| r.motif != "." && r.orientation == "-")
            .map(|r| r.end - r.start + 1)
            .sum();
        assert_eq!(minus_bp, 5, "Expected 5 bp '-' strand coverage, got {:?}", res.annotations);
    }

    #[test]
    fn test_annotation_min_similarity_enforced() {
        // 20 bp motif with 2 SNVs per copy (= 90% similarity -> annotated at 0.6, rejected at 0.95)
        let unit = "ACGTAGTCATGCTAGCTGAT";
        let mut mutated = String::new();
        for _ in 0..8 {
            let mut bytes = unit.as_bytes().to_vec();
            bytes[4] = b'T';
            bytes[12] = b'A';
            mutated.push_str(std::str::from_utf8(&bytes).unwrap());
        }
        let refs = vec![("M20".to_string(), unit.to_string())];
        let cfg_low = AnnoConfig {
            no_denovo: true,
            annotation_min_similarity: 0.6,
            ..AnnoConfig::default()
        };
        let res_low = anno_sequences_rs(&[("sim".to_string(), mutated.clone())], &refs, &cfg_low);
        assert!(
            res_low.annotations.iter().any(|r| r.motif != "."),
            "Expected copies to pass 0.6 threshold: {:?}",
            res_low.annotations
        );

        let cfg_high = AnnoConfig {
            no_denovo: true,
            annotation_min_similarity: 0.95,
            ..AnnoConfig::default()
        };
        let res_high = anno_sequences_rs(&[("sim".to_string(), mutated)], &refs, &cfg_high);
        assert!(
            res_high.annotations.iter().all(|r| r.motif == "."),
            "Expected 90%-identity copies to be filtered at 0.95: {:?}",
            res_high.annotations
        );
    }

    #[test]
    fn test_alternating_1copy_6bp_inversions_zero_gaps() {
        // Reproduces s04 seq_1406 alternating 1-copy inversions: CCCTCT*3 + AGAGGG + CCCTCT + AGAGGG + CCCTCT + AGAGGG*3
        let fwd = "CCCTCT";
        let rev = "AGAGGG";
        let seq = format!(
            "{}{}{}{}{}{}{}{}",
            fwd.repeat(3),
            rev,
            fwd,
            rev,
            fwd,
            rev.repeat(3),
            fwd.repeat(3),
            rev.repeat(3)
        );
        let cfg = AnnoConfig {
            ksize: 6,
            kmin: 1,
            reverse: true,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("alt6".to_string(), seq)], &[], &cfg);
        let dot_bp: usize = res
            .annotations
            .iter()
            .filter(|r| r.motif == ".")
            .map(|r| r.end - r.start + 1)
            .sum();
        assert_eq!(dot_bp, 0, "Expected 0 '.' gaps, got {:?}", res.annotations);
        let minus_bp: usize = res
            .annotations
            .iter()
            .filter(|r| r.motif != "." && r.orientation == "-")
            .map(|r| r.end - r.start + 1)
            .sum();
        let plus_bp: usize = res
            .annotations
            .iter()
            .filter(|r| r.motif != "." && r.orientation == "+")
            .map(|r| r.end - r.start + 1)
            .sum();
        assert!(minus_bp >= 24 && plus_bp >= 24, "Expected both + ({plus_bp}) and - ({minus_bp}) strands recovered: {:?}", res.annotations);
    }

    #[test]
    fn test_ds_bstate_handles_long_alternating_1copy_5bp_and_preserves_flanks() {
        let bases = [b'A', b'C', b'G', b'T'];
        let mut s = 987654321u64;
        let mut mk_rand = |len: usize| -> String {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                v.push(bases[((s >> 60) & 3) as usize]);
            }
            String::from_utf8(v).unwrap()
        };
        let flank1 = mk_rand(200);
        let flank2 = mk_rand(200);
        let unit = "TAAGA";
        let rc_unit = reverse_complement(unit);
        let mut core = Vec::new();
        for b in 0..30 {
            let copies = if b % 3 == 0 { 2 } else { 1 };
            let block = if b % 2 == 0 { unit } else { &rc_unit }.repeat(copies);
            for &ch in block.as_bytes() {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                if ((s >> 56) % 10) == 0 {
                    core.push(bases[(((s >> 48) as usize) + 1) & 3]);
                } else {
                    core.push(ch);
                }
            }
        }
        let core_str = String::from_utf8(core).unwrap();
        let seq = format!("{flank1}{core_str}{flank2}");
        let cfg = AnnoConfig {
            ksize: 5,
            kmin: 2,
            reverse: true,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("ds5".to_string(), seq.clone())], &[], &cfg);
        let core_lo = 201usize;
        let core_hi = 200 + core_str.len();
        let mut flank_ann = 0usize;
        let mut core_ann = 0usize;
        let mut plus_cov = 0usize;
        let mut minus_cov = 0usize;
        for r in &res.annotations {
            if r.motif == "." {
                continue;
            }
            let f1_ov = r.end.min(200).saturating_sub(r.start.max(1) - 1);
            let f2_ov = r.end.min(seq.len()).saturating_sub(r.start.max(core_hi + 1) - 1);
            flank_ann += f1_ov + f2_ov;
            if r.end >= core_lo && r.start <= core_hi {
                let ov = r.end.min(core_hi) - r.start.max(core_lo) + 1;
                core_ann += ov;
                if r.orientation == "+" {
                    plus_cov += ov;
                } else if r.orientation == "-" {
                    minus_cov += ov;
                }
            }
        }
        assert!(
            flank_ann <= 40,
            "Random flanks leaked too much annotation ({flank_ann}/400): {:?}",
            res.annotations
        );
        assert!(
            core_ann * 10 >= core_str.len() * 9,
            "Expected >=90% core annotation on alternating 1-2 copy 5bp mosaic, got {core_ann}/{}",
            core_str.len()
        );
        assert!(plus_cov >= 30 && minus_cov >= 30, "Expected both strands annotated: +={plus_cov}, -={minus_cov}");
    }
}
