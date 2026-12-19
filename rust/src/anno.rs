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
            threads: 4,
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
    gpu_strict: bool,
) -> Result<Vec<AnnoDist>, String> {
    let n = motifs.len();
    if n == 0 {
        return Ok(Vec::new());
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
            match backend.cyclic_edit_dist_batch(&raw_buf, &cands, gpu_pair_indices.len(), max_lb) {
                Ok(gpu_dists) => {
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
                Err(e) => {
                    if gpu_strict {
                        return Err(e);
                    }
                    eprintln!(
                        "[vampire-gpu] warning: GPU motif distance failed ({e}), falling back to CPU"
                    );
                }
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
    Ok(out)
}

#[derive(Clone, Debug)]
struct CandidatePoolEntry {
    seq: String, // Canonical ACGT uppercase
    label: String,
    support: usize,
    is_ref: bool,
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
    let mut prepped_refs: Vec<(String, String, String)> = Vec::new(); // (label, orig_clean, fwd_canon)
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
        prepped_refs.push((lbl.clone(), clean, fwd_c));
    }

    if cfg.no_denovo {
        // Pure reference mode: filter optional lmin/lmax unless --force, preserve exact ref phase under --force
        let mut seen: FastSet<String> = FastSet::default();
        let mut out = Vec::new();
        for (lbl, orig_clean, fwd_c) in prepped_refs {
            if !cfg.force {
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
            }
            let key = strand_canonical_key(&fwd_c, cfg.reverse);
            if seen.insert(key.clone()) {
                out.push(CandidatePoolEntry {
                    seq: if cfg.force {
                        orig_clean
                    } else if cfg.reverse {
                        key
                    } else {
                        fwd_c
                    },
                    label: lbl,
                    support: 1,
                    is_ref: true,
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
        if let Some(mn) = cfg.lmin {
            if seq.len() < mn {
                continue;
            }
        }
        if let Some(mx) = cfg.lmax {
            if seq.len() > mx {
                continue;
            }
        }
        let mut label = "UNKNOWN".to_string();
        let mut is_ref = false;

        if !prepped_refs.is_empty() {
            let mut best_sim = -1.0_f64;
            let mut best_ref_lbl = "";
            let mut best_ref_orig = "";
            let mut best_is_rc = false;

            let rc_seq = if cfg.reverse {
                Some(booth_canonicalize(&reverse_complement(&seq)))
            } else {
                None
            };

            for (rlbl, rorig, rfwd) in &prepped_refs {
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
                    best_ref_orig = rorig.as_str();
                    best_is_rc = false;
                }
                if let Some(ref rc_s) = rc_seq {
                    let (d_rev, _) = cyclic_edit_distance(rc_s, rfwd);
                    let sim_rev = 1.0 - (d_rev as f64) / (max_l as f64);
                    if sim_rev > best_sim {
                        best_sim = sim_rev;
                        best_ref_lbl = rlbl.as_str();
                        best_ref_orig = rorig.as_str();
                        best_is_rc = true;
                    }
                }
            }

            if best_sim >= cfg.finding_min_similarity {
                label = best_ref_lbl.to_string();
                is_ref = true;
                if cfg.force {
                    seq = best_ref_orig.to_string();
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
            is_ref,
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
            booth_canonicalize(&entry.seq)
        };
        if let Some(prev) = merged.get_mut(&key) {
            prev.support = prev.support.saturating_add(entry.support);
            if !prev.is_ref && entry.is_ref {
                prev.label = entry.label;
                prev.is_ref = true;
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
                    is_ref: entry.is_ref,
                },
            );
        }
    }

    // Under `--force`, ensure ALL reference motifs from `-m/--motif` are added to the annotation
    // pool (preserving their exact reference phase and without lmin/lmax filtering).
    if cfg.force {
        for (rlbl, rorig, rfwd) in prepped_refs {
            let key = if cfg.reverse {
                strand_canonical_key(&rfwd, true)
            } else {
                rfwd
            };
            if !merged.contains_key(&key) {
                order.push(key.clone());
                merged.insert(
                    key,
                    CandidatePoolEntry {
                        seq: rorig,
                        label: rlbl,
                        support: 1,
                        is_ref: true,
                    },
                );
            }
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
    let mut denovo_kept = 0usize;
    for k in order {
        let e = merged.remove(&k).unwrap();
        if e.seq.len() >= 8
            && !e.is_ref
            && ((cfg.reverse && is_single_motif_rc_concatemer(&e.seq, &short_set))
                || ((e.support == 1 || e.support.saturating_mul(3) < max_sup)
                    && is_exact_concatemer(&e.seq, &short_set, cfg.reverse)))
        {
            continue;
        }
        if cfg.force && e.is_ref {
            final_list.push(e);
        } else if denovo_kept < cfg.motifnum {
            denovo_kept += 1;
            final_list.push(e);
        }
    }

    if !cfg.force && final_list.len() > cfg.motifnum {
        final_list.truncate(cfg.motifnum);
    }
    final_list
}

/// Cyclically rotate an ASCII motif string left by `shift % s.len()`.
#[inline]
fn rotate_motif_str(s: &str, shift: usize) -> String {
    let m = s.len();
    if m == 0 {
        return String::new();
    }
    let k = shift % m;
    if k == 0 {
        return s.to_string();
    }
    let mut out = String::with_capacity(m);
    out.push_str(&s[k..]);
    out.push_str(&s[..k]);
    out
}

/// Lock a repeat family leader motif onto the majority forward strand and the consensus
/// 5' starting phase of the input sequences so copy 1 begins cleanly at the biological locus
/// boundary instead of an arbitrary Booth lexicographical minimum.
fn lock_leader_5p_phase(seq: &str, prepared: &[PreparedSeq], cfg: &AnnoConfig) -> String {
    let m = seq.len();
    if m <= 1 || prepared.is_empty() {
        return seq.to_string();
    }

    let non_empty: Vec<usize> = prepared
        .iter()
        .enumerate()
        .filter_map(|(i, p)| (!p.valid_enc.is_empty()).then_some(i))
        .collect();
    if non_empty.is_empty() {
        return seq.to_string();
    }

    // Deterministically sample up to 256 evenly-spaced sequences for fast cohort consensus.
    let max_samples = 256usize;
    let sample_indices: Vec<usize> = if non_empty.len() <= max_samples {
        non_empty
    } else {
        (0..max_samples)
            .map(|k| non_empty[(k * non_empty.len()) / max_samples])
            .collect()
    };

    let m_fwd = encode_seq_bytes(seq.as_bytes());
    let rc_str = reverse_complement(seq);
    let m_rev = encode_seq_bytes(rc_str.as_bytes());
    let check_rev = cfg.reverse && m_rev != m_fwd;
    let min_seg_ops = (m / 2).max(2);
    let probe_cap = (m.saturating_mul(4)).clamp(1024, 2400);

    let per_sample: Vec<(usize, usize, Option<(bool, usize)>)> = sample_indices
        .par_iter()
        .map(|&si| {
            let enc = &prepared[si].valid_enc;
            let probe_len = enc.len().min(probe_cap);
            let slice = &enc[..probe_len];
            let (go, ge) = compute_scaled_gaps(slice, &cfg.scoring);

            let segs_fwd = align_motif_with_bg(slice, &go, &ge, &m_fwd, &cfg.scoring);
            let fwd_bases: usize = segs_fwd
                .iter()
                .filter(|s| s.ops.len() >= min_seg_ops)
                .map(|s| s.ops.len())
                .sum();

            let (rev_bases, segs_rev) = if check_rev {
                let sr = align_motif_with_bg(slice, &go, &ge, &m_rev, &cfg.scoring);
                let rb: usize = sr
                    .iter()
                    .filter(|s| s.ops.len() >= min_seg_ops)
                    .map(|s| s.ops.len())
                    .sum();
                (rb, sr)
            } else {
                (0usize, Vec::new())
            };

            if fwd_bases == 0 && rev_bases == 0 {
                return (0, 0, None);
            }
            let is_rev = check_rev && rev_bases > fwd_bases;
            let chosen_segs = if is_rev { &segs_rev } else { &segs_fwd };
            let first_seg = chosen_segs
                .iter()
                .filter(|s| s.ops.len() >= min_seg_ops)
                .min_by(|a, b| a.start.cmp(&b.start).then_with(|| b.ops.len().cmp(&a.ops.len())));
            let vote = first_seg.map(|s| (is_rev, s.start_j % m));
            (fwd_bases, rev_bases, vote)
        })
        .collect();

    let mut total_fwd = 0usize;
    let mut total_rev = 0usize;
    for &(fb, rb, _) in &per_sample {
        total_fwd = total_fwd.saturating_add(fb);
        total_rev = total_rev.saturating_add(rb);
    }
    let use_rev = check_rev && total_rev > total_fwd;
    let base_seq = if use_rev { rc_str } else { seq.to_string() };

    let mut phase_counts = vec![0usize; m];
    let mut total_votes = 0usize;
    for &(_, _, vote) in &per_sample {
        if let Some((is_rev, j)) = vote {
            if is_rev == use_rev {
                phase_counts[j] += 1;
                total_votes += 1;
            }
        }
    }
    if total_votes == 0 {
        return base_seq;
    }

    // Mode 5' starting phase across sampled sequences (smallest index on exact ties).
    let mut mode_j = 0usize;
    let mut mode_cnt = 0usize;
    for (j, &cnt) in phase_counts.iter().enumerate() {
        if cnt > mode_cnt {
            mode_cnt = cnt;
            mode_j = j;
        }
    }

    // Handle small upstream 5' boundary jitter (1..=4 bp on longer motifs, e.g. 0-2 bp locus
    // extraction variation across population haplotypes) by anchoring to the earliest phase in
    // the tight upstream cluster (>= 2 sequences and >= 2% of cohort) so haplotypes do not get
    // a spurious 1-2 bp leading sliver that shifts their waterfall column 0.
    let mut chosen_j = mode_j;
    let max_jitter = (m / 15).min(4);
    if max_jitter > 0 && total_votes >= 4 {
        for d in (1..=max_jitter).rev() {
            let cand = (mode_j + m - d) % m;
            let cnt = phase_counts[cand];
            if cnt >= 2 && cnt.saturating_mul(50) >= total_votes {
                chosen_j = cand;
                break;
            }
        }
    }

    rotate_motif_str(&base_seq, chosen_j)
}

/// Align candidate motifs into shared repeat-family phases before DP copy splitting:
/// 1. Family leaders lock onto the majority forward strand and consensus 5' repeat start phase
///    (unless `--force` preserves explicit reference motif phase/strand).
/// 2. Homologous variant motifs (`cyclic_edit_distance <= 45%`, length ratio `>= 55%`) align
///    to their family leader's exact strand and phase so DP can switch freely between variants
///    at every copy boundary without Booth-phase clashes.
fn align_pool_phases(pool: &mut [CandidatePoolEntry], prepared: &[PreparedSeq], cfg: &AnnoConfig) {
    if pool.is_empty() {
        return;
    }

    let mut leaders: Vec<String> = Vec::new();
    if cfg.force {
        for entry in pool.iter() {
            if entry.is_ref {
                leaders.push(entry.seq.clone());
            }
        }
    }

    for entry in pool.iter_mut() {
        if cfg.force && entry.is_ref {
            continue;
        }
        let m = entry.seq.len();
        if m <= 1 {
            leaders.push(entry.seq.clone());
            continue;
        }

        // Check if homologous to an already phase-locked family leader.
        let rc_seq = if cfg.reverse {
            Some(reverse_complement(&entry.seq))
        } else {
            None
        };
        let mut best_match: Option<(f64, usize, bool)> = None; // (norm_dist, shift, is_rev)
        for leader in &leaders {
            let lm = leader.len();
            if lm <= 1 {
                continue;
            }
            let min_l = m.min(lm);
            let max_l = m.max(lm);
            if (min_l as f64) / (max_l as f64) < 0.55 {
                continue;
            }
            let max_norm = if min_l <= 3 { 0.50 + 1e-9 } else { 0.45 };
            let (d_fwd, shift_fwd) = cyclic_edit_distance(&entry.seq, leader);
            let norm_fwd = (d_fwd as f64) / (max_l as f64);
            if norm_fwd <= max_norm && best_match.is_none_or(|b| norm_fwd < b.0) {
                best_match = Some((norm_fwd, shift_fwd, false));
            }
            if let Some(ref rc_s) = rc_seq {
                let (d_rev, shift_rev) = cyclic_edit_distance(rc_s, leader);
                let norm_rev = (d_rev as f64) / (max_l as f64);
                if norm_rev <= max_norm && best_match.is_none_or(|b| norm_rev < b.0) {
                    best_match = Some((norm_rev, shift_rev, true));
                }
            }
        }

        if let Some((_, shift, is_rev)) = best_match {
            let base = if is_rev {
                rc_seq.as_deref().unwrap_or(&entry.seq)
            } else {
                entry.seq.as_str()
            };
            entry.seq = rotate_motif_str(base, shift);
        } else {
            let locked = lock_leader_5p_phase(&entry.seq, prepared, cfg);
            entry.seq = locked.clone();
            leaders.push(locked);
        }
    }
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
    let scaled = ((base as i64) * (params.match_score as i64) / 2) as i32;
    scaled
        .max(params.match_score * 5)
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

/// Strand-switch penalty inside double-strand Viterbi DP (`align_motif_with_bg_ds` &
/// `try_align_short_double_strand_gap`). Set so a round-trip `+ -> - -> +` (`2 * switch_pen`)
/// strictly exceeds the score gain of escaping 1–2 SNPs on the opposite strand
/// (`2 * (match_score + mismatch_penalty)`), while allowing real 1-copy inversions and
/// alternating short-STR mosaics (`m >= 5`) to score strictly higher than staying on the wrong strand.
#[inline]
fn strand_switch_penalty(m: usize, params: &ScoringParams) -> i32 {
    let snp_gain = params.match_score + params.mismatch_penalty; // 6 at default (2, 4)
    if m <= 6 {
        (params.match_score * 2 + 1).max(5) // 5 at default (round-trip 10 > 1-SNP 6, keeps 1-SNP 5bp mosaics)
    } else if m <= 12 {
        (snp_gain + params.match_score * 2).max(10) // 10 at default (round-trip 20)
    } else {
        (snp_gain * 2 + params.match_score).max(14) // 14 at default (round-trip 28)
    }
}

/// Strand-switch penalty for 2-state `(+, -)` interval selection in `run_dp_window`.
/// - 1–2 bp micro-fragments (`non_i_ops <= 2`) always pay a steep barrier (`3 * match_score`,
///   round-trip `12 > 4`) so 1–2 bp opposite-strand SNP cherries can never flip strand.
/// - Complete copies (`non_i_ops >= m`) pay a modest barrier so genuine 1-copy inversions
///   (even 5 bp copies carrying 1 SNP) survive round-trip transitions cleanly.
/// - Other sub-motif partial fragments pay `match_score` for short motifs (`m <= 6`, preserving
///   3–4 bp boundary partials) and up to `5 * match_score` for long motifs (blocking 1–9 bp cherries).
#[inline]
fn window_strand_switch_penalty(m: usize, non_i_ops: usize, params: &ScoringParams) -> i32 {
    // Always block isolated 1-bp opposite-strand fragments (`1=`) on any motif length > 1.
    if non_i_ops <= 1 && m > 1 {
        return params.match_score * 3;
    }
    if m <= 6 {
        // Short motifs (`m <= 20`) already pay `strand_switch_penalty` inside `align_motif_with_bg_ds`;
        // avoid double-charging legitimate 2–5 bp boundary partials of 5–6 bp alternating mosaics.
        (params.match_score / 2).max(1)
    } else if non_i_ops >= m {
        params.match_score * 2
    } else {
        let copy_score = (m as i32) * params.match_score;
        ((copy_score - 1) / 2)
            .min(params.match_score * 5)
            .max(params.match_score * 2)
    }
}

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
    let switch_pen = strand_switch_penalty(m, params);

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

/// Capped affine deletion penalty for interior unaligned motif bases (`D`).
/// - Small interior deletions (`h = 1..3`) pay exact affine deletion cost
///   `gap_open + gap_extend * (h - 1)` so small deletions are natively absorbed as `D`.
/// - Larger interior structural truncations saturate at
///   `P_struct(m) = min(gap_open + 2 * gap_extend, max(0, (m - 4) * match_score))`:
///   scales smoothly with motif length (`15` for `m >= 12`, `12` for `m = 10`, `2` for `m = 5`),
///   blocking micro-fragments while preserving genuine half-monomer deletions and 5 bp STR mosaics.
#[inline]
fn internal_del_penalty(h: usize, m: usize, params: &ScoringParams) -> i32 {
    if h == 0 || m <= 4 {
        return 0;
    }
    let linear = params
        .gap_open_penalty
        .saturating_add(params.gap_extend_penalty.saturating_mul((h - 1) as i32));
    let base_cap = params
        .gap_open_penalty
        .saturating_add(params.gap_extend_penalty.saturating_mul(2));
    let len_cap = ((m.saturating_sub(4)) as i32).saturating_mul(params.match_score);
    linear.min(base_cap.min(len_cap))
}

/// Format a single copy's atomic `ops` into VAMPIRE CIGAR with strict boundary vs interior rules:
/// - Sequence-boundary unaligned motif bases (`lead_is_boundary` at seq 5' start / `trail_is_boundary`
///   at seq 3' end) use hard-clip `H` with `0` penalty and terminate the copy with `|`.
/// - Interior unaligned motif bases NEVER use `H`: they are real biological deletions (`D`),
///   coalesced with adjacent `D` ops, charged `internal_del_penalty`, and terminate with `/`
///   (unless the opposite end is a sequence boundary `H`).
/// Returns `(cigar, effective_non_i_ops, interior_deletion_penalty)`.
fn format_copy_cigar_with_bounds(
    ops: &[u8],
    m: usize,
    start_j: usize,
    non_i: usize,
    lead_is_boundary: bool,
    trail_is_boundary: bool,
    params: &ScoringParams,
) -> (String, usize, i32) {
    use std::fmt::Write;
    let lead_miss = start_j.min(m);
    let trail_miss = m.saturating_sub(lead_miss + non_i);
    if m > 0 && lead_miss == 0 && trail_miss == 0 {
        return (ops_to_cigar(ops, m), non_i, 0);
    }

    let lead_h = if lead_is_boundary { lead_miss } else { 0 };
    let lead_d = if lead_is_boundary { 0 } else { lead_miss };
    let trail_h = if trail_is_boundary { trail_miss } else { 0 };
    let trail_d = if trail_is_boundary { 0 } else { trail_miss };

    let pen = internal_del_penalty(lead_d, m, params)
        .saturating_add(internal_del_penalty(trail_d, m, params));
    let eff_non_i = non_i + lead_d + trail_d;

    let mut eff_ops: Vec<u8> = Vec::with_capacity(lead_d + ops.len() + trail_d);
    if lead_d > 0 {
        eff_ops.resize(lead_d, b'D');
    }
    eff_ops.extend_from_slice(ops);
    if trail_d > 0 {
        eff_ops.resize(eff_ops.len() + trail_d, b'D');
    }

    if lead_h == 0 && trail_h == 0 {
        // Pure interior copy: `= + X + D == m`, complete evolutionary unit ending with `/`.
        return (ops_to_cigar(&eff_ops, m), eff_non_i, pen);
    }

    // Sequence-boundary partial copy: `H + (= + X + D) == m`, ending with `|`.
    let body = ops_to_cigar(&eff_ops, 0);
    let mut out = String::with_capacity(body.len() + 12);
    if lead_h > 0 {
        let _ = write!(out, "{lead_h}H");
    }
    out.push_str(&body);
    if trail_h > 0 {
        let _ = write!(out, "{trail_h}H");
    }
    out.push('|');
    (out, eff_non_i, pen)
}

/// Split a `LocalSegment` cleanly at motif wrap boundaries (`cur_pos == m`), preserving exact `start_j`
/// on the first copy. Hard-clip `H` + `|` is allowed ONLY at sequence 5'/3' boundaries; interior
/// unaligned motif bases are emitted as `D` with capped affine deletion penalty.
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
    win_len: usize,
    is_seq_start: bool,
    is_seq_end: bool,
) -> Vec<CopySpan> {
    if seg.ops.is_empty() || m == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut copy_start_j = seg.start_j % m;
    let mut cur_motif_pos = copy_start_j;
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
                let lead_bnd = is_seq_start && copy_start_seq == 0;
                let trail_bnd = is_seq_end && cur_seq == win_len;
                if copy_meets_min_similarity(&copy_ops, min_similarity) {
                    let raw_sc = score_copy_ops(&copy_ops, copy_start_seq, go, ge, params);
                    let (cig, eff_non_i, pen) = format_copy_cigar_with_bounds(
                        &copy_ops,
                        m,
                        copy_start_j,
                        non_i_in_copy,
                        lead_bnd,
                        trail_bnd,
                        params,
                    );
                    out.push(CopySpan {
                        start: copy_start_seq,
                        end: cur_seq,
                        motif_id,
                        is_rev,
                        score: raw_sc - pen,
                        cigar: cig,
                        non_i_ops: eff_non_i,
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
                        let t_raw_sc = score_copy_ops(t_ops, t_start, go, ge, params);
                        let (t_cig, t_eff_non_i, t_pen) = format_copy_cigar_with_bounds(
                            t_ops,
                            m,
                            copy_start_j,
                            non_i_in_copy,
                            false,
                            trail_bnd,
                            params,
                        );
                        out.push(CopySpan {
                            start: t_start,
                            end: cur_seq,
                            motif_id,
                            is_rev,
                            score: t_raw_sc - t_pen,
                            cigar: t_cig,
                            non_i_ops: t_eff_non_i,
                            require_abut: true,
                        });
                    }
                }
            }
            copy_ops.clear();
            copy_start_j = 0;
            cur_motif_pos = 0;
            copy_start_seq = cur_seq;
            non_i_in_copy = 0;
        }
    }

    // Trailing partial copy (boundary H if at sequence 3' end, interior D with penalty otherwise)
    if !copy_ops.is_empty()
        && cur_seq > copy_start_seq
        && copy_meets_min_similarity(&copy_ops, min_similarity)
    {
        let lead_bnd = is_seq_start && copy_start_seq == 0;
        let trail_bnd = is_seq_end && cur_seq == win_len;
        let raw_sc = score_copy_ops(&copy_ops, copy_start_seq, go, ge, params);
        let (cig, eff_non_i, pen) = format_copy_cigar_with_bounds(
            &copy_ops,
            m,
            copy_start_j,
            non_i_in_copy,
            lead_bnd,
            trail_bnd,
            params,
        );
        out.push(CopySpan {
            start: copy_start_seq,
            end: cur_seq,
            motif_id,
            is_rev,
            score: raw_sc - pen,
            cigar: cig,
            non_i_ops: eff_non_i,
            require_abut: false,
        });
    }
    out
}

/// 0-background weighted interval scheduling `run_dp` across candidate `CopySpan`s on `seq[0..win_len]`.
/// Only accepts `span.score > 0`, breaks ties favoring `+` orientation then lower `motif_id`,
/// enforces `require_abut` so trimmed spans can only follow an abutting upstream span,
/// and when `reverse == true` tracks 2 strand states `(+, -)` with `window_strand_switch_penalty`
/// so short opposite-strand SNP fragments cannot ping-pong inside a single-strand array.
fn run_dp_window(
    win_len: usize,
    mut spans: Vec<CopySpan>,
    reverse: bool,
    motif_lens: &[usize],
    params: &ScoringParams,
) -> Vec<CopySpan> {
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
    if !reverse {
        let mut dp = vec![0i64; win_len + 1];
        let mut dp_span = vec![NEG_INF_I64; win_len + 1];
        let mut choice_take_span = vec![false; win_len + 1];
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
        return chosen;
    }

    // 2-state `(+, -)` weighted interval scheduling with strand-switch penalty
    let mut dp_free = vec![[0i64; 2]; win_len + 1];
    let mut dp_span = vec![[NEG_INF_I64; 2]; win_len + 1];
    let mut free_take_span = vec![[false; 2]; win_len + 1];
    // (sp_idx, prev_strand, prev_in_span_table)
    let mut span_choice: Vec<[Option<(usize, usize, bool)>; 2]> = vec![[None; 2]; win_len + 1];

    for i in 1..=win_len {
        let mut best_sp_val = [NEG_INF_I64; 2];
        let mut best_sp_choice: [Option<(usize, usize, bool)>; 2] = [None; 2];

        for &sp_idx in &by_end[i] {
            let sp = &spans[sp_idx];
            let s = usize::from(sp.is_rev);
            let other = 1 - s;
            let m = motif_lens.get(sp.motif_id).copied().unwrap_or(1).max(1);
            let sw = window_strand_switch_penalty(m, sp.non_i_ops, params) as i64;

            let (same_base, other_raw, from_span_table) = if sp.require_abut {
                (dp_span[sp.start][s], dp_span[sp.start][other], true)
            } else {
                (dp_free[sp.start][s], dp_free[sp.start][other], false)
            };
            let other_base = if other_raw > NEG_INF_I64 / 2 {
                other_raw - sw
            } else {
                NEG_INF_I64
            };
            let (base_score, prev_s) = if other_base > same_base {
                (other_base, other)
            } else {
                (same_base, s)
            };
            if base_score <= NEG_INF_I64 / 2 {
                continue;
            }

            let cand = base_score + (sp.score as i64);
            let better = match best_sp_choice[s] {
                None => true,
                Some((prev_idx, _, _)) => {
                    if cand != best_sp_val[s] {
                        cand > best_sp_val[s]
                    } else {
                        let prev = &spans[prev_idx];
                        let wsp = mid_weight.get(&(sp.motif_id, sp.is_rev)).copied().unwrap_or(0);
                        let wprev = mid_weight.get(&(prev.motif_id, prev.is_rev)).copied().unwrap_or(0);
                        (std::cmp::Reverse(wsp), sp.motif_id, sp.start)
                            < (std::cmp::Reverse(wprev), prev.motif_id, prev.start)
                    }
                }
            };
            if better {
                best_sp_val[s] = cand;
                best_sp_choice[s] = Some((sp_idx, prev_s, from_span_table));
            }
        }

        dp_span[i] = best_sp_val;
        span_choice[i] = best_sp_choice;

        for s in 0..2 {
            if best_sp_choice[s].is_some() && best_sp_val[s] > dp_free[i - 1][s] {
                dp_free[i][s] = best_sp_val[s];
                free_take_span[i][s] = true;
            } else {
                dp_free[i][s] = dp_free[i - 1][s];
                free_take_span[i][s] = false;
            }
        }
    }

    let mut chosen = Vec::new();
    let mut cur = win_len;
    let mut cur_s = usize::from(dp_free[win_len][1] > dp_free[win_len][0]);
    let mut in_span_table = false;
    while cur > 0 {
        if in_span_table {
            if let Some((sp_idx, prev_s, prev_in_span)) = span_choice[cur][cur_s] {
                let sp = spans[sp_idx].clone();
                cur = sp.start;
                cur_s = prev_s;
                in_span_table = prev_in_span;
                chosen.push(sp);
            } else {
                in_span_table = false;
            }
        } else if free_take_span[cur][cur_s] {
            in_span_table = true;
        } else {
            cur -= 1;
        }
    }
    chosen.reverse();
    chosen
}

/// Semiglobal alignment of a short internal gap `gap_seq` against an arbitrary substring of cyclic `motif`.
/// Strictly requires positive alignment score (`best_s > 0`), `>= 70%` match fraction, and
/// `min_similarity`, returning 1 (or 2 if wrapping across motif boundary `m`) `CopySpan`s
/// formatted with exact `H` + `|` CIGARs.
#[allow(clippy::too_many_arguments)]
fn try_align_short_internal_gap(
    gap_seq: &[i8],
    gap_start: usize,
    motif_oriented: &[i8],
    mid: usize,
    is_rev: bool,
    go_gap: &[i32],
    ge_gap: &[i32],
    params: &ScoringParams,
    min_similarity: f64,
    lead_is_boundary: bool,
    trail_is_boundary: bool,
) -> Option<(i32, Vec<CopySpan>)> {
    let gl = gap_seq.len();
    let m = motif_oriented.len();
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
    // Never emit zero- or negative-score annotations (Bug B first-principles invariant)
    if best_s <= 0 {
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

    if matches * 10 < gl * 7 {
        return None;
    }
    ops_rev.reverse();
    if !copy_meets_min_similarity(&ops_rev, min_similarity) {
        return None;
    }

    let start_j = c % m;
    if non_i <= m && start_j + non_i <= m {
        // Interior gaps use `D` + `/` (never interior `H`); true sequence boundaries preserve `H` + `|`.
        let (cig, eff_non_i, _pen) = format_copy_cigar_with_bounds(
            &ops_rev,
            m,
            start_j,
            non_i,
            lead_is_boundary,
            trail_is_boundary,
            params,
        );
        return Some((
            best_s,
            vec![CopySpan {
                start: gap_start,
                end: gap_start + gl,
                motif_id: mid,
                is_rev,
                score: best_s,
                cigar: cig,
                non_i_ops: eff_non_i,
                require_abut: false,
            }],
        ));
    }

    // Fragment wrapped across motif boundary `m`: split cleanly at `m` so every span
    // strictly satisfies `= + X + D == m` and `score > 0`.
    let seg = LocalSegment {
        start: 0,
        start_j,
        ops: ops_rev,
    };
    let mut spans: Vec<CopySpan> = split_segment_to_copy_spans(
        &seg,
        m,
        mid,
        is_rev,
        go_gap,
        ge_gap,
        params,
        min_similarity,
        gl,
        lead_is_boundary,
        trail_is_boundary,
    )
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
    let mut spans: Vec<CopySpan> = split_segment_to_copy_spans(
        &seg,
        m,
        mid,
        is_rev,
        gap_go,
        gap_ge,
        params,
        min_similarity,
        gl,
        false,
        false,
    )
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
    let switch_pen = strand_switch_penalty(m, params);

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
            gl,
            false,
            false,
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

/// Exact complete-copy tiling DP over a short strictly internal gap `gap_seq` using in-pool
/// motifs (`m >= 2`). Returns 100%-exact complete copies (`{m}=/`, score `m * match_score`)
/// when the entire gap is covered base-for-base, recovering 1–3 copy compound-TR interruptions
/// (e.g. `GT` inside `(AT)n`) that `segment_open_cost` suppresses on individual motifs.
fn try_exact_tile_gap(
    gap_seq: &[i8],
    gap_start: usize,
    motif_fwd: &[Vec<i8>],
    motif_rev: &[Vec<i8>],
    preferred_strand: bool,
    allow_rev: bool,
    params: &ScoringParams,
) -> Option<Vec<CopySpan>> {
    let gl = gap_seq.len();
    if gl < 2 || gl > 64 {
        return None;
    }
    // Build candidate (motif_id, is_rev, slice) preferring `preferred_strand` and lower motif_id
    let mut cands: Vec<(usize, bool, &[i8])> = Vec::new();
    for (mid, mf) in motif_fwd.iter().enumerate() {
        let m = mf.len();
        if m < 2 || m > gl {
            continue;
        }
        let pref_vec = if preferred_strand { &motif_rev[mid] } else { mf };
        cands.push((mid, preferred_strand, pref_vec.as_slice()));
        if allow_rev && m >= 5 {
            let opp_vec = if preferred_strand { mf } else { &motif_rev[mid] };
            if opp_vec != pref_vec {
                cands.push((mid, !preferred_strand, opp_vec.as_slice()));
            }
        }
    }
    if cands.is_empty() {
        return None;
    }

    // DP: dp[i] = Some((prev_pos, cand_idx, num_copies)) minimizing copy count (preferring longer exact motifs)
    let mut dp: Vec<Option<(usize, usize, usize)>> = vec![None; gl + 1];
    dp[0] = Some((0, 0, 0));
    for i in 0..gl {
        let Some((_, _, cur_cnt)) = dp[i] else {
            continue;
        };
        for (cidx, &(_, _, mvec)) in cands.iter().enumerate() {
            let m = mvec.len();
            if i + m <= gl && &gap_seq[i..i + m] == mvec {
                let next_cnt = cur_cnt + 1;
                if dp[i + m].is_none_or(|(_, _, prev_cnt)| next_cnt < prev_cnt) {
                    dp[i + m] = Some((i, cidx, next_cnt));
                }
            }
        }
    }
    dp[gl]?;

    let mut out = Vec::new();
    let mut cur = gl;
    while cur > 0 {
        let (prev, cidx, _) = dp[cur]?;
        let (mid, is_rev, mvec) = cands[cidx];
        let m = mvec.len();
        out.push(CopySpan {
            start: gap_start + prev,
            end: gap_start + cur,
            motif_id: mid,
            is_rev,
            score: (m as i32) * params.match_score,
            cigar: format!("{m}=/"),
            non_i_ops: m,
            require_abut: false,
        });
        cur = prev;
    }
    out.reverse();
    Some(out)
}

/// Minimum gap length required to rescue an unannotated sub-motif interior truncation
/// (preventing random 2–3 bp fragments on long motifs while preserving real >=1/3-monomer deletions).
#[inline]
fn min_internal_truncation_bases(m: usize) -> usize {
    if m <= 5 {
        2
    } else if m <= 9 {
        3
    } else if m <= 19 {
        5
    } else {
        (m / 5).clamp(5, 10)
    }
}

/// Insert a 1-bp homopolymer insertion (`1I`) into the trailing `=` run of `cigar`,
/// returning `(new_cigar, new_similarity)` if valid. Preserves `H + '=' + 'X' + 'D' == m`
/// and increases `'=' + 'X' + 'I'` by 1.
fn insert_1bp_trailing_homopolymer_i(cigar: &str) -> Option<(String, f64)> {
    let term = cigar.chars().last()?;
    if term != '/' && term != '|' {
        return None;
    }
    let body = &cigar[..cigar.len() - 1];
    // Parse tokens `(count, op)`
    let mut toks: Vec<(usize, char)> = Vec::new();
    let mut num = 0usize;
    let mut has_num = false;
    for ch in body.chars() {
        if let Some(d) = ch.to_digit(10) {
            num = num * 10 + (d as usize);
            has_num = true;
        } else if has_num {
            toks.push((num, ch));
            num = 0;
            has_num = false;
        } else {
            return None;
        }
    }
    if toks.is_empty() {
        return None;
    }
    // Must end with `=` (or `=` followed only by `H` on a boundary partial)
    let eq_idx = if toks.last().unwrap().1 == '=' {
        toks.len() - 1
    } else if toks.len() >= 2 && toks.last().unwrap().1 == 'H' && toks[toks.len() - 2].1 == '=' {
        toks.len() - 2
    } else {
        return None;
    };
    let eq_n = toks[eq_idx].0;
    if eq_n == 0 {
        return None;
    }
    let mut new_toks = Vec::with_capacity(toks.len() + 2);
    new_toks.extend_from_slice(&toks[..eq_idx]);
    if eq_n > 1 {
        new_toks.push((eq_n - 1, '='));
    }
    new_toks.push((1, 'I'));
    new_toks.push((1, '='));
    new_toks.extend_from_slice(&toks[eq_idx + 1..]);

    let mut matches = 0usize;
    let mut align_len = 0usize;
    let mut out = String::with_capacity(cigar.len() + 6);
    use std::fmt::Write;
    for (n, op) in new_toks {
        let _ = write!(out, "{n}{op}");
        if op == '=' {
            matches += n;
            align_len += n;
        } else if matches!(op, 'X' | 'I' | 'D') {
            align_len += n;
        }
    }
    out.push(term);
    let sim = if align_len == 0 {
        0.0
    } else {
        (matches as f64) / (align_len as f64)
    };
    Some((out, sim))
}

/// Rescue short internal gaps strictly bounded between two annotated spans:
/// - 1-bp homopolymer extensions at copy boundaries absorbed cleanly as `1I` into the preceding copy
/// - exact complete-copy tiling across in-pool motifs (compound TR interruptions like `GT` in `(AT)n`)
/// - genuine interior structural deletions (`gap_len >= min_internal_truncation_bases(m)`, e.g. `005-18bp_partial.fa`),
///   emitted with interior `D` + `/` (never interior `H`)
/// - short internal inversions, alternating strand runs, or mutated blocks suppressed by `segment_open_cost`.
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
    chunk_at_seq_start: bool,
    chunk_at_seq_end: bool,
) -> Vec<CopySpan> {
    if chosen.len() < 2 {
        return chosen;
    }
    let mut out = Vec::with_capacity(chosen.len() + 4);
    let mut skip_cur = false;
    for idx in 0..chosen.len() {
        if skip_cur {
            skip_cur = false;
        } else {
            out.push(chosen[idx].clone());
        }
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

        // Absorb a 1-bp interior gap that continues a >=2-bp homopolymer run at the 3' end of
        // `left` (e.g. `...CCCC` + `C` -> `...CCCCC` as `1I`), preventing motif-switch boundaries
        // from leaving spurious 1N homopolymer cracks.
        if gap_len == 1 {
            if let Some(prev_out) = out.last_mut() {
                if prev_out.end == left.end
                    && left.end >= 2
                    && left.end - prev_out.start >= 2
                    && valid_enc[left.end] >= 0
                    && valid_enc[left.end] == valid_enc[left.end - 1]
                    && valid_enc[left.end] == valid_enc[left.end - 2]
                {
                    let new_sc = prev_out.score - go[left.end];
                    if new_sc > 0 {
                        if let Some((new_cig, new_sim)) =
                            insert_1bp_trailing_homopolymer_i(&prev_out.cigar)
                        {
                            if new_sim + 1e-9 >= min_similarity {
                                prev_out.end += 1;
                                prev_out.score = new_sc;
                                prev_out.cigar = new_cig;
                            }
                        }
                    }
                }
            }
            continue;
        }

        if gap_len < 2 || max_m < 2 {
            continue;
        }
        let gap_seq = &valid_enc[left.end..right.start];
        let gap_go = &go[left.end..right.start];
        let gap_ge = &ge[left.end..right.start];

        // First check 100%-exact complete-copy tiling over all in-pool motifs (handles 1–3 copy
        // compound TR interruptions across different pool motifs, e.g. `GT` between `(AT)n` blocks).
        if gap_len <= (max_m * 4).clamp(16, 64) {
            if let Some(exact_spans) = try_exact_tile_gap(
                gap_seq,
                left.end,
                motif_fwd,
                motif_rev,
                left.is_rev,
                reverse,
                params,
            ) {
                out.extend(exact_spans);
                continue;
            }
        }

        if gap_len < max_m {
            let mut cand_models: Vec<(usize, bool)> = Vec::with_capacity(4);
            cand_models.push((left.motif_id, left.is_rev));
            if (right.motif_id, right.is_rev) != (left.motif_id, left.is_rev) {
                cand_models.push((right.motif_id, right.is_rev));
            }
            // Never rescue tiny sub-motif gaps onto the opposite strand (prevents SNP cherries)
            if reverse && gap_len >= (max_m / 2).clamp(3, 5) {
                if !cand_models.contains(&(left.motif_id, !left.is_rev)) {
                    cand_models.push((left.motif_id, !left.is_rev));
                }
                if !cand_models.contains(&(right.motif_id, !right.is_rev)) {
                    cand_models.push((right.motif_id, !right.is_rev));
                }
            }
            let mut best_rescue: Option<(i32, Vec<CopySpan>)> = None;
            for (mid, is_rev) in cand_models {
                let mvec = if is_rev { &motif_rev[mid] } else { &motif_fwd[mid] };
                let m = mvec.len();
                if gap_len >= m || gap_len < min_internal_truncation_bases(m) {
                    continue;
                }
                if let Some((sc, spans)) = try_align_short_internal_gap(
                    gap_seq,
                    left.end,
                    mvec,
                    mid,
                    is_rev,
                    gap_go,
                    gap_ge,
                    params,
                    min_similarity,
                    false,
                    false,
                ) {
                    let replace = best_rescue.as_ref().is_none_or(|(prev_sc, _)| sc > *prev_sc);
                    if replace {
                        best_rescue = Some((sc, spans));
                    }
                }
            }
            if let Some((_, rescued)) = best_rescue {
                out.extend(rescued);
            } else {
                // If an internal gap directly abuts a truncated copy of the same motif
                // (e.g. mutated 5' prefix `AGA` before `AGT` = `AGAAGT`), absorb gap + truncated
                // copy into one cohesive positive-scoring deletion copy (`12D2=1X3=/`).
                let mut absorbed = false;
                let comb_r_len = right.end - left.end;
                if !cigar_starts_at_phase0(&right.cigar)
                    && comb_r_len < right_m
                    && comb_r_len >= min_internal_truncation_bases(right_m)
                {
                    let mvec = if right.is_rev {
                        &motif_rev[right.motif_id]
                    } else {
                        &motif_fwd[right.motif_id]
                    };
                    if let Some((_, spans)) = try_align_short_internal_gap(
                        &valid_enc[left.end..right.end],
                        left.end,
                        mvec,
                        right.motif_id,
                        right.is_rev,
                        &go[left.end..right.end],
                        &ge[left.end..right.end],
                        params,
                        min_similarity,
                        false,
                        chunk_at_seq_end && right.end == valid_enc.len(),
                    ) {
                        out.extend(spans);
                        skip_cur = true;
                        absorbed = true;
                    }
                }
                let comb_l_len = right.start - left.start;
                if !absorbed
                    && out.last().is_some_and(|l| l.start == left.start && l.end == left.end)
                    && !cigar_ends_at_phase_m(&left.cigar)
                    && comb_l_len < left_m
                    && comb_l_len >= min_internal_truncation_bases(left_m)
                {
                    let mvec = if left.is_rev {
                        &motif_rev[left.motif_id]
                    } else {
                        &motif_fwd[left.motif_id]
                    };
                    if let Some((_, spans)) = try_align_short_internal_gap(
                        &valid_enc[left.start..right.start],
                        left.start,
                        mvec,
                        left.motif_id,
                        left.is_rev,
                        &go[left.start..right.start],
                        &ge[left.start..right.start],
                        params,
                        min_similarity,
                        chunk_at_seq_start && left.start == 0,
                        false,
                    ) {
                        out.pop();
                        out.extend(spans);
                    }
                }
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
                    if gap_len <= max_m * 4 && motif_fwd.len() <= 32 {
                        for mid in 0..motif_fwd.len() {
                            if !cand_mids.contains(&mid) && motif_fwd[mid].len() == min_m {
                                cand_mids.push(mid);
                            }
                        }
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
                    if gap_len <= max_m * 4 && motif_fwd.len() <= 32 {
                        for mid in 0..motif_fwd.len() {
                            if !cand_models.contains(&(mid, left.is_rev)) && motif_fwd[mid].len() == min_m {
                                cand_models.push((mid, left.is_rev));
                            }
                        }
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

/// Returns true iff a copy CIGAR begins at motif phase `0` (no leading `{k}H` or `{k}D`).
#[inline]
fn cigar_starts_at_phase0(cigar: &str) -> bool {
    let b = cigar.as_bytes();
    let mut i = 0;
    while i < b.len() && b[i].is_ascii_digit() {
        i += 1;
    }
    !(i > 0 && i < b.len() && (b[i] == b'H' || b[i] == b'D'))
}

/// Returns true iff a copy CIGAR ends at motif phase `m` (no trailing `{k}H|`, `{k}D|`, or `{k}D/`).
#[inline]
fn cigar_ends_at_phase_m(cigar: &str) -> bool {
    (cigar.ends_with('/') && !cigar.ends_with("D/"))
        || (cigar.ends_with('|') && !cigar.ends_with("H|") && !cigar.ends_with("D|"))
}

/// Strictly-abutting terminal exact complete-copy extension for compound TRs:
/// When an annotated array starts at `first.start > 0` (at phase `0`) or ends at `last.end < vl`
/// (at phase `m`), greedily absorb directly abutting 100%-exact complete copies of any in-pool
/// motif with the same period `m >= 2` and same strand (preferring the abutting motif itself).
/// Recovers 1–4 copy terminal blocks of a secondary compound motif (e.g. `ACAC` before `(AT)12`
/// or `AC`/`ATAC` after `(AT)10` on `chr20_19236303`) that `segment_open_cost` alone cannot open.
fn extend_abutting_terminal_exact_copies(
    valid_enc: &[i8],
    mut spans: Vec<CopySpan>,
    motif_fwd: &[Vec<i8>],
    motif_rev: &[Vec<i8>],
    params: &ScoringParams,
) -> Vec<CopySpan> {
    if spans.is_empty() {
        return spans;
    }

    // Upgrade a 5'-partial first copy (e.g. `1H1=|` sharing its suffix with another same-period
    // pool motif like `GT` before `(AT)n`) into a full exact copy if it strictly improves score.
    let first_m = motif_fwd[spans[0].motif_id].len();
    if first_m >= 2
        && spans[0].end >= first_m
        && !cigar_starts_at_phase0(&spans[0].cigar)
        && cigar_ends_at_phase_m(&spans[0].cigar)
    {
        let full_start = spans[0].end - first_m;
        let slice = &valid_enc[full_start..spans[0].end];
        let full_sc = (first_m as i32) * params.match_score;
        if full_sc > spans[0].score {
            let is_rev = spans[0].is_rev;
            if let Some(mid) = (0..motif_fwd.len()).find(|&mid| {
                let v = if is_rev { &motif_rev[mid] } else { &motif_fwd[mid] };
                v.len() == first_m && v.as_slice() == slice
            }) {
                spans[0] = CopySpan {
                    start: full_start,
                    end: spans[0].end,
                    motif_id: mid,
                    is_rev,
                    score: full_sc,
                    cigar: format!("{first_m}=/"),
                    non_i_ops: first_m,
                    require_abut: false,
                };
            }
        }
    }

    // Upgrade a 3'-partial last copy (e.g. `1=1H|` `A` of terminal `AC` after `(AT)n`) into a
    // full exact copy of a same-period pool motif if it strictly improves score.
    let last_idx = spans.len() - 1;
    let last_m = motif_fwd[spans[last_idx].motif_id].len();
    if last_m >= 2
        && spans[last_idx].start + last_m <= valid_enc.len()
        && cigar_starts_at_phase0(&spans[last_idx].cigar)
        && !cigar_ends_at_phase_m(&spans[last_idx].cigar)
    {
        let full_end = spans[last_idx].start + last_m;
        let slice = &valid_enc[spans[last_idx].start..full_end];
        let full_sc = (last_m as i32) * params.match_score;
        if full_sc > spans[last_idx].score {
            let is_rev = spans[last_idx].is_rev;
            if let Some(mid) = (0..motif_fwd.len()).find(|&mid| {
                let v = if is_rev { &motif_rev[mid] } else { &motif_fwd[mid] };
                v.len() == last_m && v.as_slice() == slice
            }) {
                spans[last_idx] = CopySpan {
                    start: spans[last_idx].start,
                    end: full_end,
                    motif_id: mid,
                    is_rev,
                    score: full_sc,
                    cigar: format!("{last_m}=/"),
                    non_i_ops: last_m,
                    require_abut: false,
                };
            }
        }
    }

    // 5' leftward exact complete-copy extension
    let first = &spans[0];
    let first_m = motif_fwd[first.motif_id].len();
    let mut prefix_spans: Vec<CopySpan> = Vec::new();
    if first_m >= 2 && first.start >= first_m && cigar_starts_at_phase0(&first.cigar) {
        let mut cands: Vec<(usize, &[i8])> = Vec::new();
        let first_vec = if first.is_rev {
            &motif_rev[first.motif_id]
        } else {
            &motif_fwd[first.motif_id]
        };
        cands.push((first.motif_id, first_vec.as_slice()));
        for mid in 0..motif_fwd.len() {
            if mid != first.motif_id && motif_fwd[mid].len() == first_m {
                let v = if first.is_rev { &motif_rev[mid] } else { &motif_fwd[mid] };
                cands.push((mid, v.as_slice()));
            }
        }
        let mut pos = first.start;
        let is_rev = first.is_rev;
        while pos >= first_m {
            let slice = &valid_enc[pos - first_m..pos];
            if let Some(&(mid, _)) = cands.iter().find(|&&(_, mv)| mv == slice) {
                prefix_spans.push(CopySpan {
                    start: pos - first_m,
                    end: pos,
                    motif_id: mid,
                    is_rev,
                    score: (first_m as i32) * params.match_score,
                    cigar: format!("{first_m}=/"),
                    non_i_ops: first_m,
                    require_abut: false,
                });
                pos -= first_m;
            } else {
                break;
            }
        }
        prefix_spans.reverse();
    }

    // 3' rightward exact complete-copy extension
    let last = spans.last().unwrap();
    let last_m = motif_fwd[last.motif_id].len();
    let mut suffix_spans: Vec<CopySpan> = Vec::new();
    if last_m >= 2
        && last.end + last_m <= valid_enc.len()
        && cigar_ends_at_phase_m(&last.cigar)
    {
        let mut cands: Vec<(usize, &[i8])> = Vec::new();
        let last_vec = if last.is_rev {
            &motif_rev[last.motif_id]
        } else {
            &motif_fwd[last.motif_id]
        };
        cands.push((last.motif_id, last_vec.as_slice()));
        for mid in 0..motif_fwd.len() {
            if mid != last.motif_id && motif_fwd[mid].len() == last_m {
                let v = if last.is_rev { &motif_rev[mid] } else { &motif_fwd[mid] };
                cands.push((mid, v.as_slice()));
            }
        }
        let mut pos = last.end;
        let is_rev = last.is_rev;
        while pos + last_m <= valid_enc.len() {
            let slice = &valid_enc[pos..pos + last_m];
            if let Some(&(mid, _)) = cands.iter().find(|&&(_, mv)| mv == slice) {
                suffix_spans.push(CopySpan {
                    start: pos,
                    end: pos + last_m,
                    motif_id: mid,
                    is_rev,
                    score: (last_m as i32) * params.match_score,
                    cigar: format!("{last_m}=/"),
                    non_i_ops: last_m,
                    require_abut: false,
                });
                pos += last_m;
            } else {
                break;
            }
        }
    }

    if prefix_spans.is_empty() && suffix_spans.is_empty() {
        return spans;
    }
    let mut merged = Vec::with_capacity(prefix_spans.len() + spans.len() + suffix_spans.len());
    merged.extend(prefix_spans);
    merged.append(&mut spans);
    merged.extend(suffix_spans);
    merged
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
    is_seq_start: bool,
    is_seq_end: bool,
) -> Vec<CopySpan> {
    if win_enc.is_empty() || motif_fwd.is_empty() {
        return Vec::new();
    }
    let win_len = win_enc.len();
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
                    win_len,
                    is_seq_start,
                    is_seq_end,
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
                    win_len,
                    is_seq_start,
                    is_seq_end,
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
                        win_len,
                        is_seq_start,
                        is_seq_end,
                    ));
                }
            }
        }
    }

    let motif_lens: Vec<usize> = motif_fwd.iter().map(|v| v.len()).collect();
    run_dp_window(win_len, all_spans, reverse, &motif_lens, params)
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
    raw_seq: String,
    valid_enc: Vec<i8>,
    valid_str: String,
    valid2raw: Vec<usize>,
    /// Maximal contiguous ACGT chunks `(v_start, v_end)` in `valid_enc` separated by non-ACGT (`N`/IUPAC) runs.
    chunks: Vec<(usize, usize)>,
}

fn prepare_sequence(chrom: &str, raw_seq: &str) -> PreparedSeq {
    let bytes = raw_seq.as_bytes();
    let raw_len = bytes.len();
    let raw_upper = raw_seq.to_ascii_uppercase();
    let mut valid_enc = Vec::with_capacity(raw_len);
    let mut valid_chars = Vec::with_capacity(raw_len);
    let mut valid2raw = Vec::with_capacity(raw_len);
    let mut chunks: Vec<(usize, usize)> = Vec::new();
    let mut chunk_start: Option<usize> = None;
    for (idx, &b) in bytes.iter().enumerate() {
        let u = b.to_ascii_uppercase();
        let code = match u {
            b'A' => 0i8,
            b'C' => 1i8,
            b'G' => 2i8,
            b'T' => 3i8,
            _ => {
                if let Some(cs) = chunk_start.take() {
                    chunks.push((cs, valid_enc.len()));
                }
                continue;
            }
        };
        if chunk_start.is_none() {
            chunk_start = Some(valid_enc.len());
        }
        valid_enc.push(code);
        valid_chars.push(u);
        valid2raw.push(idx);
    }
    if let Some(cs) = chunk_start {
        chunks.push((cs, valid_enc.len()));
    }
    let valid_str = unsafe { String::from_utf8_unchecked(valid_chars) };
    PreparedSeq {
        chrom: chrom.to_string(),
        raw_len,
        raw_seq: raw_upper,
        valid_enc,
        valid_str,
        valid2raw,
        chunks,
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
        effective_k = if cfg.auto {
            auto_select_ksize(cfg.ksize, dom_period, min_valid_len)
        } else if max_valid_len > 0 && cfg.ksize > max_valid_len {
            max_valid_len.max(1)
        } else {
            cfg.ksize.max(1)
        };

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

        // Fallback Track B if auto mode is enabled and Track A returned 0 motifs
        if cfg.auto && track_a_motifs.is_empty() && track_b_motifs.is_empty() {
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

    let mut pool = polish_candidate_motifs(discovered, ref_motifs, cfg);
    if pool.is_empty() {
        // Still emit unannotated `.` rows if no motifs exist
        return Ok(build_empty_motif_result(&prepared, effective_k));
    }
    align_pool_phases(&mut pool, &prepared, cfg);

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

    // Flatten `(seq_idx, w_idx, w_start, w_end)` jobs tiled strictly within contiguous ACGT chunks
    // (never crossing non-ACGT `N`/IUPAC runs) so long sequences parallelize across all threads.
    let mut win_jobs: Vec<(usize, usize, usize, usize)> = Vec::new();
    for (si, p) in prepared.iter().enumerate() {
        if p.valid_enc.is_empty() {
            continue;
        }
        let mut wi = 0usize;
        for &(cs, ce) in &p.chunks {
            let mut ws = cs;
            loop {
                let we = (ws + eff_win).min(ce);
                win_jobs.push((si, wi, ws, we));
                wi += 1;
                if we == ce {
                    break;
                }
                ws += win_step;
            }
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
                            let (si, _wi, ws, we) = win_jobs[widx];
                            let p = &prepared[si];
                            let is_seq_start = p.valid2raw[ws] == 0;
                            let is_seq_end = p.valid2raw[we - 1] + 1 == p.raw_len;
                            let win_enc = win_slices[widx];
                            let win_len = win_enc.len();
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
                                        win_len,
                                        is_seq_start,
                                        is_seq_end,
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
                                        win_len,
                                        is_seq_start,
                                        is_seq_end,
                                    ));
                                }
                            }
                            let gpu_motif_lens: Vec<usize> = motif_fwd.iter().map(|v| v.len()).collect();
                            run_dp_window(win_len, all_spans, cfg.reverse, &gpu_motif_lens, &cfg.scoring)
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
                let p = &prepared[si];
                let enc_slice = &p.valid_enc[ws..we];
                let is_seq_start = p.valid2raw[ws] == 0;
                let is_seq_end = p.valid2raw[we - 1] + 1 == p.raw_len;
                let spans = annotate_one_window(
                    enc_slice,
                    &motif_fwd,
                    &motif_rev,
                    cfg.reverse,
                    &cfg.scoring,
                    cfg.annotation_min_similarity,
                    is_seq_start,
                    is_seq_end,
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

    // Stitch windows + run short internal partial-copy rescue + isolated micro-island filtering per contiguous ACGT chunk
    let motif_lens: Vec<usize> = motif_fwd.iter().map(|v| v.len()).collect();
    let per_seq_spans: Vec<Vec<CopySpan>> = per_seq_wins
        .into_par_iter()
        .enumerate()
        .map(|(si, mut wins)| {
            let p = &prepared[si];
            wins.sort_unstable_by_key(|w| w.0);
            let mut seq_spans: Vec<CopySpan> = Vec::new();
            let mut win_idx = 0usize;
            for &(cs, ce) in &p.chunks {
                let mut chunk_wins: Vec<(usize, usize, Vec<CopySpan>)> = Vec::new();
                while win_idx < wins.len() && wins[win_idx].0 < ce {
                    let (ws, we, sp_vec) = std::mem::take(&mut wins[win_idx]);
                    chunk_wins.push((ws - cs, we - cs, sp_vec));
                    win_idx += 1;
                }
                if chunk_wins.is_empty() {
                    continue;
                }
                let chunk_enc = &p.valid_enc[cs..ce];
                let chunk_at_seq_start = p.valid2raw[cs] == 0;
                let chunk_at_seq_end = p.valid2raw[ce - 1] + 1 == p.raw_len;
                let stitched = stitch_sequence_windows(chunk_wins);
                let (go, ge) = compute_scaled_gaps(chunk_enc, &cfg.scoring);
                let rescued = rescue_internal_partial_gaps(
                    chunk_enc,
                    &go,
                    &ge,
                    stitched,
                    &motif_fwd,
                    &motif_rev,
                    &cfg.scoring,
                    cfg.reverse,
                    cfg.annotation_min_similarity,
                    chunk_at_seq_start,
                    chunk_at_seq_end,
                );
                let mut extended = extend_abutting_terminal_exact_copies(
                    chunk_enc,
                    rescued,
                    &motif_fwd,
                    &motif_rev,
                    &cfg.scoring,
                );
                for sp in &mut extended {
                    sp.start += cs;
                    sp.end += cs;
                }
                seq_spans.extend(extended);
            }
            if !cfg.no_denovo && p.valid_enc.len() >= 1000 {
                filter_isolated_micro_islands(seq_spans, &motif_lens)
            } else {
                seq_spans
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
            reverse_complement(&pool[old_id].seq)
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

    let distances = compute_motif_distances_rs_with_gpu(
        &final_motifs,
        cfg.threads,
        gpu_backend.as_deref(),
        cfg.gpu_strict,
    )?;

    // Emit final `annotation` and `concise` rows with full leading/internal/trailing `.` gaps
    let mut annotations: Vec<AnnoRow> = Vec::new();
    let mut concise: Vec<AnnoConciseRow> = Vec::with_capacity(prepared.len());

    for (p, spans) in prepared.iter().zip(per_seq_spans.iter()) {
        if p.raw_len == 0 {
            continue;
        }
        if p.valid_enc.is_empty() {
            annotations.push(AnnoRow {
                chrom: p.chrom.clone(),
                length: p.raw_len,
                start: 1,
                end: p.raw_len,
                motif: ".".to_string(),
                orientation: ".".to_string(),
                sequence: p.raw_seq.clone(),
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
            continue;
        }

        let mut raw_cursor = 0usize;
        let mut seq_rows: Vec<AnnoRow> = Vec::with_capacity(spans.len() + 2);
        let mut motif_id_strs: Vec<String> = Vec::new();
        let mut orient_strs: Vec<String> = Vec::new();
        let mut total_cn = 0.0_f64;
        let mut total_score = 0i32;

        for sp in spans {
            let Some(new_mid) = old_to_new_id[sp.motif_id] else {
                continue;
            };
            let r0 = p.valid2raw[sp.start];
            let r1 = p.valid2raw[sp.end - 1] + 1;
            if r0 > raw_cursor {
                let gl = r0 - raw_cursor;
                seq_rows.push(AnnoRow {
                    chrom: p.chrom.clone(),
                    length: p.raw_len,
                    start: raw_cursor + 1,
                    end: r0,
                    motif: ".".to_string(),
                    orientation: ".".to_string(),
                    sequence: p.raw_seq[raw_cursor..r0].to_string(),
                    score: 0,
                    cigar: format!("{gl}N"),
                });
            }

            let mid_str = new_mid.to_string();
            let is_rev = sp.is_rev ^ flip_strand_by_mid[sp.motif_id];
            let orient = if is_rev { "-" } else { "+" };
            seq_rows.push(AnnoRow {
                chrom: p.chrom.clone(),
                length: p.raw_len,
                start: r0 + 1,
                end: r1,
                motif: mid_str.clone(),
                orientation: orient.to_string(),
                sequence: p.raw_seq[r0..r1].to_string(),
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
            raw_cursor = r1;
        }

        if raw_cursor < p.raw_len {
            let gl = p.raw_len - raw_cursor;
            seq_rows.push(AnnoRow {
                chrom: p.chrom.clone(),
                length: p.raw_len,
                start: raw_cursor + 1,
                end: p.raw_len,
                motif: ".".to_string(),
                orientation: ".".to_string(),
                sequence: p.raw_seq[raw_cursor..p.raw_len].to_string(),
                score: 0,
                cigar: format!("{gl}N"),
            });
        }

        // Every block CIGAR is self-delimited (`/` complete, `|` partial, `N` unannotated gap),
        // so the sequence-level concise CIGAR is their direct concatenation.
        let mut full_cigar = String::new();
        for row in &seq_rows {
            full_cigar.push_str(&row.cigar);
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
        let r_start = 1usize;
        let r_end = p.raw_len;
        let cig = format!("{}N", p.raw_len);
        let seq = p.raw_seq.clone();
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

    #[test]
    fn test_5p_phase_lock_and_inter_motif_phase_alignment() {
        // 1) Pure 8x TGGAT (40 bp) must lock onto TGGAT and emit 8 exact complete copies (zero 5' sliver).
        let cfg = AnnoConfig {
            ksize: 5,
            reverse: true,
            auto: false,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("s1".to_string(), "TGGAT".repeat(8))], &[], &cfg);
        assert_eq!(res.motifs.len(), 1);
        assert_eq!(res.motifs[0].motif, "TGGAT");
        assert_eq!(res.annotations.len(), 8);
        assert!(res.annotations.iter().all(|r| r.cigar == "5=/"));

        // 2) Two homologous 24-bp variants whose Booth canonical starts differ by 12 bp
        //    (GCT vs AAC creates a different lexicographical minimum) must align to the same
        //    5' phase so an alternating array switches freely with zero mismatches.
        let v1 = "TATGTCCTAATAGGGCTATGCTAG"; // Booth min at AATAG (offset 8)
        let v2 = "TATGTCCTAATAGGAACTAGCTAG"; // Booth min at AACTA (offset 14, +6 bp shift!)
        let mut alt = String::new();
        for _ in 0..8 {
            alt.push_str(v1);
            alt.push_str(v2);
        }
        let cfg2 = AnnoConfig {
            ksize: 9,
            auto: false,
            ..AnnoConfig::default()
        };
        let res2 = anno_sequences_rs(&[("alt".to_string(), alt.clone())], &[], &cfg2);
        assert_eq!(res2.motifs.len(), 2, "Expected 2 aligned variant motifs, got {:?}", res2.motifs);
        for m in &res2.motifs {
            assert!(
                m.motif.starts_with("TATGTC"),
                "Expected motif locked to 5' phase TATGTC..., got {}",
                m.motif
            );
        }
        assert_eq!(res2.annotations.len(), 16);
        assert!(
            res2.annotations.iter().all(|r| r.cigar == "24=/"),
            "Expected 16 exact 24=/ copies with zero phase-clash mismatches, got {:?}",
            res2.annotations
        );
    }

    #[test]
    fn test_track_b_motifnum_ranks_minority_consensus_and_force_unknown_label() {
        // 1) Minority consensus: vA (45x) + vB (35x) + vC (20x) where column-wise consensus == vC.
        //    --motifnum 1 must keep the most abundant real variant (vA), NOT minority vC!
        let body = "TGCATGACGTTCAGGCTAGTCAGA"; // non-periodic 24 bp
        let va30 = format!("AGCATC{body}"); // pos0=A, pos5=C (45x)
        let vb30 = format!("GGCATT{body}"); // pos0=G, pos5=T (35x)
        let vc30 = format!("AGCATT{body}"); // pos0=A (65%), pos5=T (55%) == consensus (20x)
        let seq = format!("{}{}{}", va30.repeat(45), vb30.repeat(35), vc30.repeat(20));
        let cfg1 = AnnoConfig {
            motifnum: 1,
            auto: true,
            ..AnnoConfig::default()
        };
        let res1 = anno_sequences_rs(&[("s1".to_string(), seq.clone())], &[], &cfg1);
        assert_eq!(res1.motifs.len(), 1);
        assert_eq!(res1.motifs[0].motif, va30, "Expected top-1 motif to be 45x vA, got {:?}", res1.motifs);

        // Strict --kmin 500 on conserved array must not silently emit a 0-occurrence consensus.
        let cfg_kmin = AnnoConfig {
            kmin: 500,
            auto: true,
            ..AnnoConfig::default()
        };
        let res_kmin = anno_sequences_rs(&[("s1".to_string(), seq)], &[], &cfg_kmin);
        assert!(res_kmin.motifs.is_empty(), "Expected empty motifs under --kmin 500, got {:?}", res_kmin.motifs);

        // 2) Forced reference motif whose FASTA header is literally `UNKNOWN` must keep its 5' phase.
        let ref_unit = "TGCGACTAGGCA";
        let rot_unit = "ACTAGGCATGCG";
        let cfg_f = AnnoConfig {
            force: true,
            auto: true,
            ..AnnoConfig::default()
        };
        let res_f = anno_sequences_rs(
            &[("s2".to_string(), rot_unit.repeat(15))],
            &[("UNKNOWN".to_string(), ref_unit.to_string())],
            &cfg_f,
        );
        assert_eq!(res_f.motifs.len(), 1);
        assert_eq!(res_f.motifs[0].motif, ref_unit);
    }

    #[test]
    fn test_partial_copy_h_pipe_cigar_and_no_nonpositive_rescue() {
        // 1) 5' partial (1H + 9=), 4 complete (10=/), 3' partial (6= + 4H)
        let unit = "ACGTAGTCGA";
        let seq = format!("{}{}{}", &unit[1..], unit.repeat(4), &unit[..6]);
        let cfg = AnnoConfig {
            force: true,
            no_denovo: true,
            auto: false,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(
            &[("s1".to_string(), seq)],
            &[("M0".to_string(), unit.to_string())],
            &cfg,
        );
        assert_eq!(res.annotations.len(), 6);
        assert_eq!(res.annotations[0].cigar, "1H9=|");
        assert!(res.annotations[1..5].iter().all(|r| r.cigar == "10=/"));
        assert_eq!(res.annotations[5].cigar, "6=4H|");
        assert_eq!(res.concise[0].cigar, "1H9=|10=/10=/10=/10=/6=4H|");

        // 2) Bug B: 2bp mutated internal gap ("TG" inside 23bp CT VNTR) must never emit score <= 0.
        let ct23 = "CCCTCCTCTCTCCCTCTCCCCCT";
        let seq_b = format!("{}TG{}", ct23.repeat(6), ct23.repeat(6));
        let res_b = anno_sequences_rs(
            &[("ct".to_string(), seq_b)],
            &[("CT23".to_string(), ct23.to_string())],
            &cfg,
        );
        for row in &res_b.annotations {
            if row.motif != "." {
                assert!(
                    row.score > 0,
                    "Annotated row must have strictly positive score, got {:?}",
                    row
                );
            }
        }
    }

    #[test]
    fn test_compound_dinucleotide_phase_alignment_and_exact_rescue() {
        // Compound (AT)2(GT)1(AT)3(GT)6(AT)11(GT)1(AT)1 (50 bp) -> 100% coverage with AT + GT in exact phase
        let seq1 = "ATATGTATATATGTGTGTGTGTGTATATATATATATATATATATATGTAT".to_string();
        let cfg = AnnoConfig {
            auto: true,
            ..AnnoConfig::default()
        };
        let res1 = anno_sequences_rs(&[("d1".to_string(), seq1)], &[], &cfg);
        let motifs1: Vec<&str> = res1.motifs.iter().map(|m| m.motif.as_str()).collect();
        assert!(
            motifs1.contains(&"AT") && motifs1.contains(&"GT"),
            "Expected phase-aligned AT and GT motifs, got {:?}",
            motifs1
        );
        assert!(
            res1.annotations.iter().all(|r| r.motif != "."),
            "Expected 0 unannotated gaps on compound AT+GT repeat, got {:?}",
            res1.annotations
        );
        assert_eq!(res1.concise[0].copy_number, 25.0);

        // Cohort with 1–2 copy terminal AC/AT blocks abutting main (AT)12 array
        let cohort = vec![
            ("h1".to_string(), format!("{}{}", "AT".repeat(12), "AC".repeat(10))),
            ("h2".to_string(), format!("ACAC{}", "AT".repeat(12))),
            ("h3".to_string(), format!("{}AC", "AT".repeat(12))),
        ];
        let res2 = anno_sequences_rs(&cohort, &[], &cfg);
        assert!(
            res2.annotations.iter().all(|r| r.motif != "."),
            "Expected 100% exact terminal AC/AT rescue across all haplotypes, got {:?}",
            res2.annotations
        );
    }

    #[test]
    fn test_reverse_no_spurious_micro_minus_cherries() {
        // CT-rich 23bp VNTR with isolated 1–2 bp A/G mutations under --reverse must not emit 1–2 bp `-` cherries
        let ct23 = "CCCTCCTCTCTCCCTCTCCCCCT";
        let mut s = String::new();
        for i in 0..16 {
            if i == 4 {
                s.push_str("CCCTCCTCTGAACCTCTCCCCCT"); // 2-bp GA mutation
            } else if i == 10 {
                s.push_str("CCCTCCTCTGACCCTCTCCCCCT"); // 2-bp GA mutation
            } else {
                s.push_str(ct23);
            }
        }
        let cfg = AnnoConfig {
            reverse: true,
            auto: true,
            ..AnnoConfig::default()
        };
        let res = anno_sequences_rs(&[("ct_rev".to_string(), s)], &[], &cfg);
        let micro_rev: Vec<_> = res
            .annotations
            .iter()
            .filter(|r| r.orientation == "-" && r.sequence.len() <= 4)
            .collect();
        assert!(
            micro_rev.is_empty(),
            "Expected zero 1–4 bp spurious `-` strand cherries, got {:?}",
            micro_rev
        );
    }
}
