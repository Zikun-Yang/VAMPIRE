//! VAMPIRE v2 De Bruijn Graph (Track A) & Consensus-Guided Monomer Discovery (Track B).
//!
//! Fixes all 5 legacy v0.4.3 DBG failure modes:
//! 1. Supports arbitrary k-mer sizes (u64 fast path for k<=31, u128 for k<=63, packed bytes for k>=64).
//! 2. Never skips SCCs where |SCC| < lmin (filters resulting cycle lengths instead).
//! 3. Weight-first exploration (highest-weight outgoing edges explored first; no LIFO reversal).
//! 4. Booth canonicalization + bounded step budget (no L-fold duplicate explosion or 424-locus hangs).
//! 5. No 0-error hard Aho-Corasick deletion; combines bounded simple-cycle search + greedy heavy peeling,
//!    plus Track B consensus-guided motif discovery and repeated variant retention for long/diverged TRs.

use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

use rayon::prelude::*;

use crate::dp::{
    ScoringParams, adaptive_band_width, cyclic_dp_align_checkpointed_banded,
    refine_motif_cyclic_opts,
};
use crate::scan::{ScanConfig, scan_sequences_rs};
use crate::seq::{
    booth_canonicalize, decode_seq_bytes, encode_seq_bytes, is_periodic_seq, reverse_complement,
};

/// Fast non-cryptographic hasher (FxHash style) for integer/byte k-mer keys.
#[derive(Default)]
pub struct FastHasher {
    hash: u64,
}

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.hash
    }

    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.hash;
        let mut chunks = bytes.chunks_exact(8);
        for chunk in chunks.by_ref() {
            let v = u64::from_le_bytes(chunk.try_into().unwrap());
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
        }
        let rem = chunks.remainder();
        if !rem.is_empty() {
            let mut buf = [0u8; 8];
            buf[..rem.len()].copy_from_slice(rem);
            let v = u64::from_le_bytes(buf);
            h = (h.rotate_left(5) ^ v).wrapping_mul(0x517cc1b727220a95);
        }
        self.hash = h;
    }

    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.hash = (self.hash.rotate_left(5) ^ i).wrapping_mul(0x517cc1b727220a95);
    }

    #[inline]
    fn write_u128(&mut self, i: u128) {
        self.write_u64(i as u64);
        self.write_u64((i >> 64) as u64);
    }

    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
}

pub type FastBuildHasher = BuildHasherDefault<FastHasher>;
pub type FastMap<K, V> = HashMap<K, V, FastBuildHasher>;
pub type FastSet<K> = HashSet<K, FastBuildHasher>;

#[derive(Clone, Debug)]
pub struct DbgConfig {
    pub ksize: usize,
    pub motifnum: usize,
    pub kratio: f64,
    pub kmin: usize,
    pub lmin: Option<usize>,
    pub lmax: Option<usize>,
    pub reverse: bool,
    pub auto: bool,
    pub scoring: ScoringParams,
    pub threads: usize,
}

impl Default for DbgConfig {
    fn default() -> Self {
        Self {
            ksize: 9,
            motifnum: 100,
            kratio: 0.0,
            kmin: 1,
            lmin: None,
            lmax: None,
            reverse: false,
            auto: true,
            scoring: ScoringParams::anno_default(),
            threads: 1,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredMotif {
    pub seq: String,
    pub support: usize,
    pub from_consensus: bool,
}

/// Canonicalize uppercase DNA motif sequence and optionally collapse exact periodic multiples
/// (`ATTGGATTGG` -> `ATTGG`).
pub fn canonicalize_and_fold(seq: &str, fold_periodic: bool) -> String {
    if seq.is_empty() {
        return String::new();
    }
    let upper = seq.to_ascii_uppercase();
    let folded = if fold_periodic && upper.len() > 1 {
        let enc = encode_seq_bytes(upper.as_bytes());
        let (is_per, period) = is_periodic_seq(&enc);
        if is_per && period > 0 && period < upper.len() {
            upper[..period].to_string()
        } else {
            upper
        }
    } else {
        upper
    };
    booth_canonicalize(&folded)
}

/// Strand-canonicalize under RC when `--reverse` is enabled: `min(canon(M), canon(rc(M)))`.
#[inline]
pub fn strand_canonical_key(canon_seq: &str, reverse: bool) -> String {
    if !reverse || canon_seq.is_empty() {
        return canon_seq.to_string();
    }
    let rc_canon = booth_canonicalize(&reverse_complement(canon_seq));
    if rc_canon.as_str() < canon_seq {
        rc_canon
    } else {
        canon_seq.to_string()
    }
}

/// Fast O(min(n/2, max_p) * check_len) cyclic tail padding:
/// Only appends a cyclic suffix when the sequence tail closes onto its head or matches a local period,
/// closing boundary k-mers for short/clean TR arrays without corrupting flanking sequence.
pub fn adaptive_tail_pad(enc: &[i8], k: usize) -> Vec<i8> {
    let n = enc.len();
    if n == 0 || k <= 1 {
        return enc.to_vec();
    }
    let pad_len = (k - 1).min(n);
    if n < 3 * k {
        // Short repeat slice: wrap head conservatively so a 2-copy short STR still forms a cycle
        let mut out = Vec::with_capacity(n + pad_len);
        out.extend_from_slice(enc);
        out.extend_from_slice(&enc[..pad_len]);
        return out;
    }

    // Check whether tail matches prefix with period p <= min(n/2, 256)
    let max_p = (n / 2).min(256);
    let mut detected_p: Option<usize> = None;
    for p in 1..=max_p {
        let check_len = (p * 2).max(24).min(n - p);
        let tail_start = n - check_len;
        let mut matches = 0usize;
        for idx in 0..check_len {
            let a = enc[tail_start + idx];
            let b = enc[tail_start + idx - p];
            if a >= 0 && a == b {
                matches += 1;
            }
        }
        if matches * 5 >= check_len * 4 {
            detected_p = Some(p);
            break;
        }
    }

    if let Some(p) = detected_p {
        let mut out = Vec::with_capacity(n + pad_len);
        out.extend_from_slice(enc);
        let tail_unit_start = n - p;
        for idx in 0..pad_len {
            out.push(enc[tail_unit_start + (idx % p)]);
        }
        out
    } else {
        enc.to_vec()
    }
}

#[inline]
fn length_allowed(len: usize, lmin: Option<usize>, lmax: Option<usize>) -> bool {
    if let Some(mn) = lmin {
        if len < mn {
            return false;
        }
    }
    if let Some(mx) = lmax {
        if len > mx {
            return false;
        }
    }
    true
}

/// Abstract representation of a DBG edge for arbitrary `k >= 2`.
#[derive(Clone, Debug)]
struct DbgGraph {
    /// Distinct `(k-1)`-mer node labels encoded as uppercase ACGT strings.
    node_seqs: Vec<String>,
    /// Outgoing adjacency per node: `(dst_node_id, edge_weight, label_base_byte)`.
    /// Sorted descending by `edge_weight`, then ascending by `dst_node_id`.
    adj: Vec<Vec<(usize, u32, u8)>>,
    /// Maximum edge weight in filtered graph.
    max_weight: u32,
}

fn count_kmers_and_build_dbg(
    windows: &[&[i8]],
    k: usize,
    kratio: f64,
    kmin: usize,
    threads: usize,
) -> DbgGraph {
    if k <= 1 {
        return build_dbg_k1(windows, kratio, kmin);
    }
    if k <= 31 {
        build_dbg_u64(windows, k, kratio, kmin, threads)
    } else if k <= 63 {
        build_dbg_u128(windows, k, kratio, kmin, threads)
    } else {
        build_dbg_bytes(windows, k, kratio, kmin, threads)
    }
}

/// Special case `k == 1`: single-base self-loops / transitions from raw base counts.
fn build_dbg_k1(windows: &[&[i8]], kratio: f64, kmin: usize) -> DbgGraph {
    let mut counts = [0u32; 4];
    for w in windows {
        for &b in *w {
            if (0..=3).contains(&b) {
                counts[b as usize] = counts[b as usize].saturating_add(1);
            }
        }
    }
    let max_w = *counts.iter().max().unwrap_or(&0);
    let min_thresh = ((max_w as f64) * kratio).ceil().max(kmin as f64) as u32;
    let bases = [b'A', b'C', b'G', b'T'];
    let mut node_seqs = Vec::new();
    let mut adj = Vec::new();
    for (i, &c) in counts.iter().enumerate() {
        if c >= min_thresh && c > 0 {
            let id = node_seqs.len();
            node_seqs.push((bases[i] as char).to_string());
            adj.push(vec![(id, c, bases[i])]);
        }
    }
    DbgGraph {
        node_seqs,
        adj,
        max_weight: max_w,
    }
}

#[inline]
fn decode_u64_mer(code: u64, len: usize) -> String {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut out = vec![b'A'; len];
    let mut v = code;
    for pos in (0..len).rev() {
        out[pos] = BASES[(v & 3) as usize];
        v >>= 2;
    }
    unsafe { String::from_utf8_unchecked(out) }
}

#[inline]
fn decode_u128_mer(code: u128, len: usize) -> String {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut out = vec![b'A'; len];
    let mut v = code;
    for pos in (0..len).rev() {
        out[pos] = BASES[(v & 3) as usize];
        v >>= 2;
    }
    unsafe { String::from_utf8_unchecked(out) }
}

fn count_kmers_win_u64(enc: &[i8], k: usize) -> FastMap<u64, u32> {
    let mut map: FastMap<u64, u32> = FastMap::default();
    if enc.len() < k {
        return map;
    }
    let mask = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
    let mut cur: u64 = 0;
    let mut valid_run: usize = 0;
    for &b in enc {
        if (0..=3).contains(&b) {
            cur = ((cur << 2) | (b as u64)) & mask;
            valid_run += 1;
            if valid_run >= k {
                *map.entry(cur).or_insert(0) += 1;
            }
        } else {
            cur = 0;
            valid_run = 0;
        }
    }
    map
}

fn build_dbg_u64(
    windows: &[&[i8]],
    k: usize,
    kratio: f64,
    kmin: usize,
    threads: usize,
) -> DbgGraph {
    let global_counts: FastMap<u64, u32> = if threads > 1 && windows.len() > 1 {
        let local_maps: Vec<_> = windows
            .par_iter()
            .map(|w| count_kmers_win_u64(w, k))
            .collect();
        let mut merged: FastMap<u64, u32> = FastMap::default();
        for lm in local_maps {
            for (km, c) in lm {
                *merged.entry(km).or_insert(0) += c;
            }
        }
        merged
    } else {
        let mut merged: FastMap<u64, u32> = FastMap::default();
        for w in windows {
            if w.len() < k {
                continue;
            }
            let mask = if k == 32 { u64::MAX } else { (1u64 << (2 * k)) - 1 };
            let mut cur: u64 = 0;
            let mut valid_run = 0usize;
            for &b in *w {
                if (0..=3).contains(&b) {
                    cur = ((cur << 2) | (b as u64)) & mask;
                    valid_run += 1;
                    if valid_run >= k {
                        *merged.entry(cur).or_insert(0) += 1;
                    }
                } else {
                    cur = 0;
                    valid_run = 0;
                }
            }
        }
        merged
    };

    if global_counts.is_empty() {
        return DbgGraph {
            node_seqs: Vec::new(),
            adj: Vec::new(),
            max_weight: 0,
        };
    }

    let max_w = global_counts.values().copied().max().unwrap_or(0);
    let min_thresh = ((max_w as f64) * kratio).ceil().max(kmin as f64) as u32;
    let node_k = k - 1;
    let node_mask = (1u64 << (2 * node_k)) - 1;
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];

    let mut edges: Vec<(u64, u64, u32, u8)> = Vec::new();
    for (&kmer, &cnt) in &global_counts {
        if cnt >= min_thresh {
            let src = kmer >> 2;
            let dst = kmer & node_mask;
            let base = BASES[(kmer & 3) as usize];
            edges.push((src, dst, cnt, base));
        }
    }
    build_graph_from_numeric_edges(edges, node_k, max_w, decode_u64_mer)
}

fn count_kmers_win_u128(enc: &[i8], k: usize) -> FastMap<u128, u32> {
    let mut map: FastMap<u128, u32> = FastMap::default();
    if enc.len() < k {
        return map;
    }
    let mask = if k == 64 {
        u128::MAX
    } else {
        (1u128 << (2 * k)) - 1
    };
    let mut cur: u128 = 0;
    let mut valid_run: usize = 0;
    for &b in enc {
        if (0..=3).contains(&b) {
            cur = ((cur << 2) | (b as u128)) & mask;
            valid_run += 1;
            if valid_run >= k {
                *map.entry(cur).or_insert(0) += 1;
            }
        } else {
            cur = 0;
            valid_run = 0;
        }
    }
    map
}

fn build_dbg_u128(
    windows: &[&[i8]],
    k: usize,
    kratio: f64,
    kmin: usize,
    threads: usize,
) -> DbgGraph {
    let global_counts: FastMap<u128, u32> = if threads > 1 && windows.len() > 1 {
        let local_maps: Vec<_> = windows
            .par_iter()
            .map(|w| count_kmers_win_u128(w, k))
            .collect();
        let mut merged: FastMap<u128, u32> = FastMap::default();
        for lm in local_maps {
            for (km, c) in lm {
                *merged.entry(km).or_insert(0) += c;
            }
        }
        merged
    } else {
        let mut merged: FastMap<u128, u32> = FastMap::default();
        for w in windows {
            for (km, c) in count_kmers_win_u128(w, k) {
                *merged.entry(km).or_insert(0) += c;
            }
        }
        merged
    };

    if global_counts.is_empty() {
        return DbgGraph {
            node_seqs: Vec::new(),
            adj: Vec::new(),
            max_weight: 0,
        };
    }

    let max_w = global_counts.values().copied().max().unwrap_or(0);
    let min_thresh = ((max_w as f64) * kratio).ceil().max(kmin as f64) as u32;
    let node_k = k - 1;
    let node_mask = (1u128 << (2 * node_k)) - 1;
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];

    let mut edges: Vec<(u128, u128, u32, u8)> = Vec::new();
    for (&kmer, &cnt) in &global_counts {
        if cnt >= min_thresh {
            let src = kmer >> 2;
            let dst = kmer & node_mask;
            let base = BASES[(kmer & 3) as usize];
            edges.push((src, dst, cnt, base));
        }
    }
    build_graph_from_numeric_edges(edges, node_k, max_w, decode_u128_mer)
}

fn build_dbg_bytes(
    windows: &[&[i8]],
    k: usize,
    kratio: f64,
    kmin: usize,
    threads: usize,
) -> DbgGraph {
    let count_one = |enc: &[i8]| -> FastMap<Vec<u8>, u32> {
        let mut map: FastMap<Vec<u8>, u32> = FastMap::default();
        if enc.len() < k {
            return map;
        }
        let mut start = 0usize;
        for i in 0..=enc.len() {
            let end_block = i == enc.len() || !(0..=3).contains(&enc[i]);
            if end_block {
                if i >= start + k {
                    let slice = &enc[start..i];
                    let ascii: Vec<u8> = slice
                        .iter()
                        .map(|&b| match b {
                            0 => b'A',
                            1 => b'C',
                            2 => b'G',
                            _ => b'T',
                        })
                        .collect();
                    for win in ascii.windows(k) {
                        *map.entry(win.to_vec()).or_insert(0) += 1;
                    }
                }
                start = i + 1;
            }
        }
        map
    };

    let global_counts: FastMap<Vec<u8>, u32> = if threads > 1 && windows.len() > 1 {
        let local_maps: Vec<_> = windows.par_iter().map(|w| count_one(w)).collect();
        let mut merged: FastMap<Vec<u8>, u32> = FastMap::default();
        for lm in local_maps {
            for (km, c) in lm {
                *merged.entry(km).or_insert(0) += c;
            }
        }
        merged
    } else {
        let mut merged: FastMap<Vec<u8>, u32> = FastMap::default();
        for w in windows {
            for (km, c) in count_one(w) {
                *merged.entry(km).or_insert(0) += c;
            }
        }
        merged
    };

    if global_counts.is_empty() {
        return DbgGraph {
            node_seqs: Vec::new(),
            adj: Vec::new(),
            max_weight: 0,
        };
    }

    let max_w = global_counts.values().copied().max().unwrap_or(0);
    let min_thresh = ((max_w as f64) * kratio).ceil().max(kmin as f64) as u32;
    let mut node_to_id: FastMap<Vec<u8>, usize> = FastMap::default();
    let mut node_seqs: Vec<String> = Vec::new();
    let mut adj: Vec<Vec<(usize, u32, u8)>> = Vec::new();

    for (kmer, cnt) in global_counts {
        if cnt < min_thresh {
            continue;
        }
        let src_bytes = &kmer[..k - 1];
        let dst_bytes = &kmer[1..];
        let base = kmer[k - 1];
        let src_id = *node_to_id.entry(src_bytes.to_vec()).or_insert_with(|| {
            let id = node_seqs.len();
            node_seqs.push(String::from_utf8_lossy(src_bytes).into_owned());
            adj.push(Vec::new());
            id
        });
        let dst_id = *node_to_id.entry(dst_bytes.to_vec()).or_insert_with(|| {
            let id = node_seqs.len();
            node_seqs.push(String::from_utf8_lossy(dst_bytes).into_owned());
            adj.push(Vec::new());
            id
        });
        adj[src_id].push((dst_id, cnt, base));
    }

    sort_adj_desc(&mut adj);
    DbgGraph {
        node_seqs,
        adj,
        max_weight: max_w,
    }
}

fn build_graph_from_numeric_edges<K, F>(
    edges: Vec<(K, K, u32, u8)>,
    node_k: usize,
    max_w: u32,
    decode: F,
) -> DbgGraph
where
    K: Eq + std::hash::Hash + Copy + Ord,
    F: Fn(K, usize) -> String,
{
    if edges.is_empty() {
        return DbgGraph {
            node_seqs: Vec::new(),
            adj: Vec::new(),
            max_weight: max_w,
        };
    }
    let mut node_to_id: FastMap<K, usize> = FastMap::default();
    let mut node_seqs: Vec<String> = Vec::new();
    let mut adj: Vec<Vec<(usize, u32, u8)>> = Vec::new();

    for (src, dst, w, base) in edges {
        let src_id = *node_to_id.entry(src).or_insert_with(|| {
            let id = node_seqs.len();
            node_seqs.push(decode(src, node_k));
            adj.push(Vec::new());
            id
        });
        let dst_id = *node_to_id.entry(dst).or_insert_with(|| {
            let id = node_seqs.len();
            node_seqs.push(decode(dst, node_k));
            adj.push(Vec::new());
            id
        });
        adj[src_id].push((dst_id, w, base));
    }

    sort_adj_desc(&mut adj);
    DbgGraph {
        node_seqs,
        adj,
        max_weight: max_w,
    }
}

#[inline]
fn sort_adj_desc(adj: &mut [Vec<(usize, u32, u8)>]) {
    for nbrs in adj.iter_mut() {
        nbrs.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    }
}

/// Iterative Tarjan SCC computation returning components (only keeping components with >=1 internal edge).
fn tarjan_sccs(adj: &[Vec<(usize, u32, u8)>]) -> Vec<Vec<usize>> {
    let n = adj.len();
    if n == 0 {
        return Vec::new();
    }
    let mut index = 0usize;
    let mut indices = vec![usize::MAX; n];
    let mut lowlink = vec![usize::MAX; n];
    let mut on_stack = vec![false; n];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut sccs: Vec<Vec<usize>> = Vec::new();

    // Explicit DFS call stack: (node, next_neighbor_idx)
    let mut dfs_stack: Vec<(usize, usize)> = Vec::new();

    for root in 0..n {
        if indices[root] != usize::MAX {
            continue;
        }
        indices[root] = index;
        lowlink[root] = index;
        index += 1;
        on_stack[root] = true;
        tarjan_stack.push(root);
        dfs_stack.push((root, 0));

        while let Some((v, ni)) = dfs_stack.last_mut() {
            let u = *v;
            let cur_ni = *ni;
            if cur_ni < adj[u].len() {
                let w = adj[u][cur_ni].0;
                *ni += 1;
                if indices[w] == usize::MAX {
                    indices[w] = index;
                    lowlink[w] = index;
                    index += 1;
                    on_stack[w] = true;
                    tarjan_stack.push(w);
                    dfs_stack.push((w, 0));
                } else if on_stack[w] {
                    if indices[w] < lowlink[u] {
                        lowlink[u] = indices[w];
                    }
                }
            } else {
                let finished = u;
                dfs_stack.pop();
                if let Some(&(parent, _)) = dfs_stack.last() {
                    if lowlink[finished] < lowlink[parent] {
                        lowlink[parent] = lowlink[finished];
                    }
                }
                if lowlink[finished] == indices[finished] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == finished {
                            break;
                        }
                    }
                    // Keep SCC if size > 1 or it has a self-loop
                    let has_edge = if comp.len() > 1 {
                        true
                    } else {
                        let single = comp[0];
                        adj[single].iter().any(|&(dst, _, _)| dst == single)
                    };
                    if has_edge {
                        sccs.push(comp);
                    }
                }
            }
        }
    }
    sccs
}

/// Extract cycles from the De Bruijn Graph using:
/// 1. Greedy heavy-cycle residual peeling (extracts dominant backbones + multiple distinct haplotypes in O(E)).
/// 2. Bounded weight-first DFS per SCC (with Johnson-like canonical start pruning) to pick up any
///    remaining high-support simple cycles.
///
/// NOTE: Never discards an SCC with `|SCC| < lmin`! Only resulting cycle lengths are checked against
/// `lmin`/`lmax`.
pub fn find_motifs_dbg(windows: &[&[i8]], cfg: &DbgConfig) -> Vec<DiscoveredMotif> {
    let dbg = count_kmers_and_build_dbg(windows, cfg.ksize, cfg.kratio, cfg.kmin, cfg.threads);
    if dbg.node_seqs.is_empty() {
        return Vec::new();
    }

    // Poisson random collision noise floor: prevents birthday-paradox k-mer loops in long random flanks
    let total_bases: usize = windows.iter().map(|w| w.len()).sum();
    let poisson_floor: u32 = if cfg.ksize <= 10 && total_bases >= 200 {
        let space = (1u64 << (2 * cfg.ksize)) as f64;
        let lambda = (total_bases as f64) / space;
        (lambda + 3.5 * lambda.sqrt() + 1.0).ceil().max(2.0) as u32
    } else {
        2
    };
    let min_repeat_w: u32 = if dbg.max_weight >= 3 {
        (cfg.kmin as u32).max(poisson_floor)
    } else {
        (cfg.kmin as u32).max(1)
    };
    let n = dbg.node_seqs.len();
    let sccs = tarjan_sccs(&dbg.adj);
    if sccs.is_empty() {
        return Vec::new();
    }

    let mut raw_cycles: Vec<(String, usize)> = Vec::new(); // (canon_seq, bottleneck_weight)

    // Precompute node -> SCC id and SCC total weights
    let mut node_scc = vec![usize::MAX; n];
    let mut scc_scores: Vec<(usize, u64)> = Vec::with_capacity(sccs.len());
    for (sid, comp) in sccs.iter().enumerate() {
        for &u in comp {
            node_scc[u] = sid;
        }
        let mut tot: u64 = 0;
        for &u in comp {
            for &(v, w, _) in &dbg.adj[u] {
                if node_scc[v] == sid {
                    tot += w as u64;
                }
            }
        }
        scc_scores.push((sid, tot));
    }
    scc_scores.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let target_cap = cfg.motifnum.max(20).saturating_mul(3);
    let max_cycle_len = cfg
        .lmax
        .unwrap_or_else(|| cfg.ksize.saturating_mul(60).clamp(150, 600))
        .min(1200);

    for (sid, _) in scc_scores {
        let comp = &sccs[sid];

        // --- Pass 1: Greedy heavy-cycle residual peeling within SCC ---
        // Build local filtered residual edges sorted by weight descending
        let mut res_edges: Vec<Vec<(usize, u32, u8)>> = vec![Vec::new(); comp.len()];
        let mut global_to_local: FastMap<usize, usize> = FastMap::default();
        let mut local_to_global: Vec<usize> = Vec::with_capacity(comp.len());
        // Sort comp nodes by max outgoing intra-SCC weight descending, then sequence lex
        let mut ordered_comp = comp.clone();
        ordered_comp.sort_unstable_by(|&a, &b| {
            let wa = dbg.adj[a]
                .iter()
                .filter(|&&(v, _, _)| node_scc[v] == sid)
                .map(|&(_, w, _)| w)
                .max()
                .unwrap_or(0);
            let wb = dbg.adj[b]
                .iter()
                .filter(|&&(v, _, _)| node_scc[v] == sid)
                .map(|&(_, w, _)| w)
                .max()
                .unwrap_or(0);
            wb.cmp(&wa).then_with(|| dbg.node_seqs[a].cmp(&dbg.node_seqs[b]))
        });

        for (li, &gi) in ordered_comp.iter().enumerate() {
            global_to_local.insert(gi, li);
            local_to_global.push(gi);
        }
        for (li, &gi) in local_to_global.iter().enumerate() {
            for &(gv, w, base) in &dbg.adj[gi] {
                if let Some(&lv) = global_to_local.get(&gv) {
                    res_edges[li].push((lv, w, base));
                }
            }
            res_edges[li].sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }

        // Peel cycles iteratively from highest residual-weight edges, stopping before weight=1 chimeric bridges
        let peel_budget = (target_cap * 2).min(300);
        for _ in 0..peel_budget {
            // Find edge with highest residual weight >= min_repeat_w
            let mut best_u = usize::MAX;
            let mut best_ei = 0usize;
            let mut best_w = 0u32;
            for (u, edges) in res_edges.iter().enumerate() {
                for (ei, &(_, w, _)) in edges.iter().enumerate() {
                    if w > best_w {
                        best_w = w;
                        best_u = u;
                        best_ei = ei;
                    }
                }
            }
            if best_w < min_repeat_w || best_u == usize::MAX {
                break;
            }

            // Greedy weight-first walk until a vertex repeats on path or max_cycle_len exceeded
            let mut path_nodes: Vec<usize> = Vec::with_capacity(64);
            let mut path_edges: Vec<(usize, usize, u8)> = Vec::with_capacity(64); // (u, edge_idx, base)
            let mut pos_in_path: FastMap<usize, usize> = FastMap::default();

            let (first_v, _first_w, first_base) = res_edges[best_u][best_ei];
            pos_in_path.insert(best_u, 0);
            path_nodes.push(best_u);
            path_edges.push((best_u, best_ei, first_base));

            let mut cur = first_v;
            let mut cycle_start_idx: Option<usize> = pos_in_path.get(&cur).copied();

            while cycle_start_idx.is_none() && path_edges.len() < max_cycle_len {
                pos_in_path.insert(cur, path_nodes.len());
                path_nodes.push(cur);

                // Pick highest-weight residual edge (fallback ONLY to edges whose original graph weight >= min_repeat_w)
                let next_opt = res_edges[cur]
                    .iter()
                    .enumerate()
                    .filter(|(_, &(_, w, _))| w >= min_repeat_w)
                    .max_by_key(|(_, &(_, w, _))| w)
                    .map(|(ei, &(v, _, b))| (ei, v, b))
                    .or_else(|| {
                        let gi = local_to_global[cur];
                        res_edges[cur]
                            .iter()
                            .enumerate()
                            .find(|&(_, &(lv, _, _))| {
                                let gv = local_to_global[lv];
                                dbg.adj[gi]
                                    .iter()
                                    .any(|&(av, aw, _)| av == gv && aw >= min_repeat_w)
                            })
                            .map(|(ei, &(v, _, b))| (ei, v, b))
                    });

                match next_opt {
                    Some((ei, nxt, base)) => {
                        path_edges.push((cur, ei, base));
                        cur = nxt;
                        cycle_start_idx = pos_in_path.get(&cur).copied();
                    }
                    None => break,
                }
            }

            if let Some(cstart) = cycle_start_idx {
                let cyc_edges = &path_edges[cstart..];
                let cyc_len = cyc_edges.len();
                let mut bottle = u32::MAX;
                let mut orig_bottle = u32::MAX;
                let mut seq_bytes = Vec::with_capacity(cyc_len);
                for &(u, ei, base) in cyc_edges {
                    let w = res_edges[u][ei].1;
                    if w < bottle {
                        bottle = w;
                    }
                    let gi = local_to_global[u];
                    let gv = local_to_global[res_edges[u][ei].0];
                    let ow = dbg.adj[gi]
                        .iter()
                        .find(|&&(av, _, _)| av == gv)
                        .map(|&(_, aw, _)| aw)
                        .unwrap_or(0);
                    if ow < orig_bottle {
                        orig_bottle = ow;
                    }
                    seq_bytes.push(base);
                }
                if orig_bottle >= min_repeat_w {
                    let raw_cycle = String::from_utf8(seq_bytes).unwrap_or_default();
                    let canon = canonicalize_and_fold(&raw_cycle, true);
                    if length_allowed(canon.len(), cfg.lmin, cfg.lmax) {
                        let sup = bottle.max(orig_bottle).max(1) as usize;
                        raw_cycles.push((canon, sup));
                    }
                }
                // Peel bottleneck weight along cycle edges (at least 1 so residual graph progresses)
                let peel = bottle.max(1);
                for &(u, ei, _) in cyc_edges {
                    res_edges[u][ei].1 = res_edges[u][ei].1.saturating_sub(peel);
                }
            } else {
                // Could not close cycle within max_cycle_len: zero out starting edge to avoid infinite loop
                res_edges[best_u][best_ei].1 = 0;
            }
        }

        // --- Pass 2: Bounded weight-first Johnson-style DFS (allows <=1 internal node revisit for internal repeats) ---
        let mut dfs_steps = 0usize;
        let max_dfs_steps = 40_000usize;
        let max_starts = ordered_comp.len().min(64);
        let max_dfs_depth = cfg.lmax.unwrap_or(200).min(200);

        for start_li in 0..max_starts {
            if dfs_steps >= max_dfs_steps {
                break;
            }
            let gi_start = local_to_global[start_li];
            let mut visit_counts: FastMap<usize, u8> = FastMap::default();
            let mut dfs_bytes: Vec<u8> = Vec::with_capacity(max_dfs_depth);
            dfs_bounded_simple(
                gi_start,
                gi_start,
                start_li,
                min_repeat_w,
                &global_to_local,
                &dbg.adj,
                u32::MAX,
                &mut visit_counts,
                &mut dfs_bytes,
                max_dfs_depth,
                &mut dfs_steps,
                max_dfs_steps,
                &mut raw_cycles,
                cfg.lmin,
                cfg.lmax,
            );
        }
    }

    // Deduplicate canonical motifs, preserving highest support
    let mut best_by_canon: FastMap<String, usize> = FastMap::default();
    for (seq, sup) in raw_cycles {
        if seq.is_empty() {
            continue;
        }
        let key = strand_canonical_key(&seq, cfg.reverse);
        let entry = best_by_canon.entry(key).or_insert(0);
        if sup > *entry {
            *entry = sup;
        }
    }

    let mut out: Vec<DiscoveredMotif> = best_by_canon
        .into_iter()
        .map(|(seq, support)| DiscoveredMotif {
            seq,
            support,
            from_consensus: false,
        })
        .collect();
    out.sort_unstable_by(|a, b| b.support.cmp(&a.support).then_with(|| a.seq.cmp(&b.seq)));
    if out.len() > cfg.motifnum {
        out.truncate(cfg.motifnum);
    }
    out
}

#[allow(clippy::too_many_arguments)]
fn dfs_bounded_simple(
    cur: usize,
    start: usize,
    start_li: usize,
    min_repeat_w: u32,
    global_to_local: &FastMap<usize, usize>,
    adj: &[Vec<(usize, u32, u8)>],
    cur_bottle: u32,
    visit_counts: &mut FastMap<usize, u8>,
    seq_bytes: &mut Vec<u8>,
    max_depth: usize,
    steps: &mut usize,
    max_steps: usize,
    out: &mut Vec<(String, usize)>,
    lmin: Option<usize>,
    lmax: Option<usize>,
) {
    if *steps >= max_steps || seq_bytes.len() >= max_depth {
        return;
    }
    // Check intra-SCC neighbors in descending weight order
    // Limit branching factor to top 4 highest-weight outgoing edges per node to keep DFS bounded
    let mut explored_nbrs = 0usize;
    for &(nxt, w, base) in &adj[cur] {
        if *steps >= max_steps {
            break;
        }
        if w < min_repeat_w {
            break;
        }
        let Some(&nxt_li) = global_to_local.get(&nxt) else {
            continue;
        };
        // Canonical Johnson order: avoid re-discovering cycles anchored at smaller indices
        if nxt_li < start_li {
            continue;
        }
        *steps += 1;
        let next_bottle = cur_bottle.min(w);
        if nxt == start {
            seq_bytes.push(base);
            if let Ok(raw) = std::str::from_utf8(seq_bytes) {
                let canon = canonicalize_and_fold(raw, true);
                if length_allowed(canon.len(), lmin, lmax) {
                    out.push((canon, next_bottle as usize));
                }
            }
            // Allow at most 1 figure-8 pass through `start` for short motifs containing internal repeats
            let start_vc = visit_counts.get(&start).copied().unwrap_or(0);
            if start_vc == 0 && seq_bytes.len() <= 24 {
                visit_counts.insert(start, 1);
                dfs_bounded_simple(
                    start,
                    start,
                    start_li,
                    min_repeat_w,
                    global_to_local,
                    adj,
                    next_bottle,
                    visit_counts,
                    seq_bytes,
                    max_depth,
                    steps,
                    max_steps,
                    out,
                    lmin,
                    lmax,
                );
                visit_counts.remove(&start);
            }
            seq_bytes.pop();
            explored_nbrs += 1;
            if explored_nbrs >= 4 {
                break;
            }
            continue;
        }
        let vc = visit_counts.get(&nxt).copied().unwrap_or(0);
        // Allow revisiting an internal node once (vc < 2) so motifs with internal short repeats
        // (e.g. 15bp containing 4bp sub-repeat at k=9) still form closed cycles.
        let max_vc = if seq_bytes.len() < 40 { 2 } else { 1 };
        if vc < max_vc && seq_bytes.len() + 1 < max_depth {
            visit_counts.insert(nxt, vc + 1);
            seq_bytes.push(base);
            dfs_bounded_simple(
                nxt,
                start,
                start_li,
                min_repeat_w,
                global_to_local,
                adj,
                next_bottle,
                visit_counts,
                seq_bytes,
                max_depth,
                steps,
                max_steps,
                out,
                lmin,
                lmax,
            );
            seq_bytes.pop();
            if vc == 0 {
                visit_counts.remove(&nxt);
            } else {
                visit_counts.insert(nxt, vc);
            }
            explored_nbrs += 1;
            if explored_nbrs >= 4 {
                break;
            }
        }
    }
}

/// O(p) 4-base L1 composition lower bound on Levenshtein edit distance for ACGT slices.
#[inline]
fn base_freq_edit_lb(a: &[u8], b: &[u8]) -> usize {
    let mut ca = [0usize; 4];
    let mut cb = [0usize; 4];
    for &x in a {
        match x {
            b'A' => ca[0] += 1,
            b'C' => ca[1] += 1,
            b'G' => ca[2] += 1,
            b'T' => ca[3] += 1,
            _ => {}
        }
    }
    for &x in b {
        match x {
            b'A' => cb[0] += 1,
            b'C' => cb[1] += 1,
            b'G' => cb[2] += 1,
            b'T' => cb[3] += 1,
            _ => {}
        }
    }
    let mut pos_diff = 0usize;
    let mut neg_diff = 0usize;
    for i in 0..4 {
        if ca[i] > cb[i] {
            pos_diff += ca[i] - cb[i];
        } else {
            neg_diff += cb[i] - ca[i];
        }
    }
    pos_diff.max(neg_diff)
}

#[inline]
fn decode_u32_mer(code: u32, p: usize) -> String {
    const BASES: [u8; 4] = [b'A', b'C', b'G', b'T'];
    let mut out = vec![b'A'; p];
    let mut v = code;
    for pos in (0..p).rev() {
        out[pos] = BASES[(v & 3) as usize];
        v >>= 2;
    }
    unsafe { String::from_utf8_unchecked(out) }
}

/// Fast O(n) tandem-chained short-STR mosaic detector (`3 <= p <= 10`).
/// Returns up to 2 canonical motifs (`winner` plus `best_p + 1` runner-up if it also passes,
/// preventing homopolymer indel shrinkage such as `G4 -> G3` from locking onto `p - 1` alone).
pub(crate) fn detect_short_str_mosaic(
    seq: &str,
    min_period: usize,
    max_period: usize,
    reverse: bool,
) -> Vec<String> {
    let bytes = seq.as_bytes();
    let sn = bytes.len().min(6_000);
    if sn < 18 {
        return Vec::new();
    }
    let sample = &bytes[..sn];
    let lo_p = min_period.max(3);
    let hi_p = max_period.min(10).min(sn / 3);
    if lo_p > hi_p {
        return Vec::new();
    }

    let mut passing: Vec<(usize, f64, String, f64, f64)> = Vec::new();

    for p in lo_p..=hi_p {
        let mask = (1u32 << (2 * p)) - 1;
        let shift_top = 2 * (p - 1);
        let canon_code = |val: u32| -> u32 {
            let mut min_c = val;
            let mut cur = val;
            for _ in 1..p {
                let top = (cur >> shift_top) & 3;
                cur = ((cur << 2) & mask) | top;
                if cur < min_c {
                    min_c = cur;
                }
            }
            if reverse {
                let mut rc_v = 0u32;
                let mut tmp = val;
                for _ in 0..p {
                    rc_v = (rc_v << 2) | ((tmp & 3) ^ 3);
                    tmp >>= 2;
                }
                let mut cur_rc = rc_v;
                if cur_rc < min_c {
                    min_c = cur_rc;
                }
                for _ in 1..p {
                    let top = (cur_rc >> shift_top) & 3;
                    cur_rc = ((cur_rc << 2) & mask) | top;
                    if cur_rc < min_c {
                        min_c = cur_rc;
                    }
                }
            }
            min_c
        };

        let mut counts: FastMap<u32, usize> = FastMap::default();
        let mut cur: u32 = 0;
        let mut run = 0usize;
        for &b in sample {
            let code = match b.to_ascii_uppercase() {
                b'A' => 0u32,
                b'C' => 1u32,
                b'G' => 2u32,
                b'T' => 3u32,
                _ => {
                    cur = 0;
                    run = 0;
                    continue;
                }
            };
            cur = ((cur << 2) | code) & mask;
            run += 1;
            if run >= p {
                *counts.entry(canon_code(cur)).or_insert(0) += 1;
            }
        }
        let Some((&top_code, _)) = counts
            .iter()
            .max_by(|a, b| a.1.cmp(b.1).then_with(|| b.0.cmp(a.0)))
        else {
            continue;
        };

        let top_m = decode_u32_mer(top_code, p);
        if canonicalize_and_fold(&top_m, true).len() < p {
            continue;
        }

        // Build cyclic rotations of `top_m` and (when reverse) `rc(top_m)` on separate strand lists
        // so same-strand chaining requires a consistent cyclic rotation phase.
        let mut fwd_codes: Vec<u32> = Vec::with_capacity(p);
        let mut cur_rot = top_code;
        for _ in 0..p {
            fwd_codes.push(cur_rot);
            let top = (cur_rot >> shift_top) & 3;
            cur_rot = ((cur_rot << 2) & mask) | top;
        }
        fwd_codes.sort_unstable();
        fwd_codes.dedup();

        let mut rc_codes: Vec<u32> = if reverse { Vec::with_capacity(p) } else { Vec::new() };
        if reverse {
            let mut rc_v = 0u32;
            let mut tmp = top_code;
            for _ in 0..p {
                rc_v = (rc_v << 2) | ((tmp & 3) ^ 3);
                tmp >>= 2;
            }
            let mut cur_rc = rc_v;
            for _ in 0..p {
                rc_codes.push(cur_rc);
                let top = (cur_rc >> shift_top) & 3;
                cur_rc = ((cur_rc << 2) & mask) | top;
            }
            rc_codes.sort_unstable();
            rc_codes.dedup();
        }

        #[inline]
        fn base_diffs(a: u32, b: u32) -> usize {
            let x = a ^ b;
            (((x | (x >> 1)) & 0x5555_5555).count_ones()) as usize
        }

        // Self-complementary 2-letter motifs ({A,T}-only or {C,G}-only) have dense Hamming-1 balls
        // covering nearly all 2-letter p-mers; disable fuzzy 1-mismatch chaining on them.
        let is_two_letter_wc = top_m.bytes().all(|b| b == b'A' || b == b'T')
            || top_m.bytes().all(|b| b == b'C' || b == b'G');
        let max_mm = if p <= 4 || is_two_letter_wc { 0usize } else { 1usize };

        // Under --reverse, require `+` and `-` rotations to stay genuinely distinct so
        // near-palindromic / low-complexity motifs (e.g. 5bp AT-only with min_hd == 1) are
        // never misclassified as inverted-strand mosaics.
        if reverse {
            let min_rc_hd = fwd_codes
                .iter()
                .flat_map(|&f| rc_codes.iter().map(move |&r| base_diffs(f, r)))
                .min()
                .unwrap_or(0);
            let min_req = if p >= 5 { 2 } else { 1 };
            if min_rc_hd < min_req {
                continue;
            }
        }

        // Precompute encoded p-mer per position for O(1) lookup and Hamming <= 1 matching
        let mut pos_codes: Vec<Option<u32>> = vec![None; sn - p + 1];
        let mut c2: u32 = 0;
        let mut r2 = 0usize;
        for (idx, &b) in sample.iter().enumerate() {
            let code = match b.to_ascii_uppercase() {
                b'A' => 0u32,
                b'C' => 1u32,
                b'G' => 2u32,
                b'T' => 3u32,
                _ => {
                    c2 = 0;
                    r2 = 0;
                    continue;
                }
            };
            c2 = ((c2 << 2) | code) & mask;
            r2 += 1;
            if r2 >= p {
                pos_codes[idx + 1 - p] = Some(c2);
            }
        }

        let strand_mask_and_dist = |v: u32, max_d: usize| -> (usize, u8) {
            let in_fwd = fwd_codes.binary_search(&v).is_ok();
            let in_rc = rc_codes.binary_search(&v).is_ok();
            if in_fwd || in_rc {
                return (0, (in_fwd as u8) | ((in_rc as u8) << 1));
            }
            if max_d >= 1 {
                let in_fwd_1 = fwd_codes.iter().any(|&t| base_diffs(v, t) <= 1);
                let in_rc_1 = rc_codes.iter().any(|&t| base_diffs(v, t) <= 1);
                if in_fwd_1 || in_rc_1 {
                    return (1, (in_fwd_1 as u8) | ((in_rc_1 as u8) << 1));
                }
            }
            (2, 0)
        };
        let chains_with = |idx_a: usize, idx_b: usize, max_d: usize| -> bool {
            let (Some(va), Some(vb)) = (pos_codes[idx_a], pos_codes[idx_b]) else {
                return false;
            };
            let (da, ma) = strand_mask_and_dist(va, max_d);
            let (db, mb) = strand_mask_and_dist(vb, max_d);
            if da > max_d || db > max_d {
                return false;
            }
            if ((ma & 1) != 0 && (mb & 2) != 0) || ((ma & 2) != 0 && (mb & 1) != 0) {
                return true;
            }
            if max_d == 0 {
                va == vb
            } else {
                fwd_codes
                    .iter()
                    .any(|&t| base_diffs(va, t) <= 1 && base_diffs(vb, t) <= 1)
                    || rc_codes
                        .iter()
                        .any(|&t| base_diffs(va, t) <= 1 && base_diffs(vb, t) <= 1)
            }
        };

        let mut cov_tandem_exact = 0usize;
        let mut cov_same_strand_exact = 0usize;
        let mut cov_tandem_approx = 0usize;
        let mut i = 0usize;
        let mut prev_idx: Option<usize> = None;
        let mut prev_exact_idx: Option<usize> = None;
        while i + p <= sn {
            let d = pos_codes[i].map_or(2, |v| strand_mask_and_dist(v, max_mm).0);
            if d <= max_mm {
                let approx_chained = prev_idx
                    .is_some_and(|pi| pi + p == i && chains_with(pi, i, max_mm))
                    || (i + 2 * p <= sn && chains_with(i, i + p, max_mm));
                if approx_chained {
                    cov_tandem_approx += p;
                }
                if d == 0 {
                    let exact_chained = prev_exact_idx
                        .is_some_and(|pi| pi + p == i && chains_with(pi, i, 0))
                        || (i + 2 * p <= sn && chains_with(i, i + p, 0));
                    if exact_chained {
                        cov_tandem_exact += p;
                    }
                    let same_exact_chained = prev_exact_idx
                        .is_some_and(|pi| pi + p == i && pos_codes[pi] == pos_codes[i])
                        || (i + 2 * p <= sn && pos_codes[i + p] == pos_codes[i]);
                    if same_exact_chained {
                        cov_same_strand_exact += p;
                    }
                    prev_exact_idx = Some(i);
                } else {
                    prev_exact_idx = None;
                }
                prev_idx = Some(i);
                i += p;
            } else {
                prev_idx = None;
                prev_exact_idx = None;
                i += 1;
            }
        }

        let fe = (cov_tandem_exact as f64) / (sn as f64);
        let same_fe = (cov_same_strand_exact as f64) / (sn as f64);
        let fa = (cov_tandem_approx as f64) / (sn as f64);
        let ok = match p {
            // 2-letter self-complementary 3-mers (ATT/AAT, CCG/CGG) cover 75% of all 2-letter
            // 3-mers and match `(AT)n` / `(CG)n` as fake alternating `TAT+ATA`; require strong
            // same-strand tandem repeats (`AAT+AAT` / `ATT+ATT`) to accept them.
            3 => fe >= 0.65 && same_fe >= if is_two_letter_wc { 0.40 } else { 0.15 },
            4 => fe >= 0.45 && same_fe >= if is_two_letter_wc { 0.35 } else { 0.15 },
            5 => fe >= 0.15 && fa >= 0.60,
            _ => (fe >= 0.12 && fa >= 0.55) || (fe >= 0.06 && fa >= 0.70),
        };
        if ok {
            let score = fe + 0.5 * fa;
            passing.push((p, score, top_m, fe, fa));
        }
    }

    // Filter out shorter period candidates dominated in full-sequence alignment
    // coverage by a strictly longer candidate, while protecting true harmonic
    // sub-periods (e.g. 3bp AAT inside a 6bp AATAAT harmonic with lower exact tandemness).
    let filtered: Vec<_> = passing
        .iter()
        .filter(|&&(p, _, _, p_fe, p_fa)| {
            !passing.iter().any(|&(q, _, _, q_fe, q_fa)| {
                q > p && q_fa > p_fa + 0.05 && !(q % p == 0 && p_fe > q_fe + 0.10)
            })
        })
        .cloned()
        .collect();
    let candidates = if filtered.is_empty() { &passing } else { &filtered };

    let Some(&(best_p, _, ref best_m, _best_fe, best_fa)) = candidates
        .iter()
        .max_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal))
    else {
        return Vec::new();
    };
    // If candidate short monomer leaves >15% of sample uncovered and a true medium repeat
    // period (11..=45 bp) has >55% exact 6-mer periodicity (e.g. a 15 bp motif containing an
    // internal 4 bp sub-repeat), do not hijack the locus as a short STR mosaic.
    if best_fa < 0.85 {
        let chk_n = sn.min(1_500);
        if chk_n >= 60 {
            let mut k6_codes: Vec<Option<u32>> = vec![None; chk_n.saturating_sub(5)];
            let mut kc: u32 = 0;
            let mut kr = 0usize;
            for (idx, &b) in sample[..chk_n].iter().enumerate() {
                let code = match b.to_ascii_uppercase() {
                    b'A' => 0u32,
                    b'C' => 1u32,
                    b'G' => 2u32,
                    b'T' => 3u32,
                    _ => {
                        kc = 0;
                        kr = 0;
                        continue;
                    }
                };
                kc = ((kc << 2) | code) & 0xFFF;
                kr += 1;
                if kr >= 6 {
                    k6_codes[idx - 5] = Some(kc);
                }
            }
            for lag in 11..=(45.min(chk_n / 3)) {
                let total = chk_n.saturating_sub(lag + 5);
                if total == 0 {
                    continue;
                }
                let mut hits = 0usize;
                for i in 0..total {
                    if let (Some(a), Some(b)) = (k6_codes[i], k6_codes[i + lag]) {
                        if a == b {
                            hits += 1;
                        }
                    }
                }
                if hits * 100 > total * 55 {
                    return Vec::new();
                }
            }
        }
    }

    let mut out = Vec::with_capacity(2);
    let primary = strand_canonical_key(&canonicalize_and_fold(best_m, true), reverse);
    out.push(primary.clone());
    if best_fa < 0.85 {
        if let Some((_, _, runner_m, _, _)) = passing.iter().find(|&&(p, _, _, _, _)| p == best_p + 1) {
            let secondary = strand_canonical_key(&canonicalize_and_fold(runner_m, true), reverse);
            if secondary != primary {
                out.push(secondary);
            }
        }
    }
    out
}

/// Fold accidental harmonic/dimer consensus (including indel-jittered multiples and
/// mixed `+`/`-` composites under `--reverse`) down to its fundamental period while preserving
/// genuinely diverged HOR dimers (< 88% self-similarity) and short palindromes.
fn fold_approximate_harmonic(cons: &str, min_period: usize, reverse: bool) -> String {
    let n = cons.len();
    let min_p = min_period.max(3);
    if n < min_p * 2 {
        return cons.to_string();
    }
    let doubled = format!("{cons}{cons}");
    let db = doubled.as_bytes();

    let max_d = (n / min_p).min(10);
    for d in (2..=max_d).rev() {
        let p = (n + d / 2) / d;
        if p < min_p {
            continue;
        }
        // Require the consensus length n to sit tightly near an integer multiple d * p
        let diff = n.abs_diff(d * p);
        let len_ok = if p <= 4 {
            diff == 0
        } else if p < 10 {
            diff <= (d / 3).max(1)
        } else {
            diff <= d.min(p / 2).max(1)
        };
        if !len_ok {
            continue;
        }
        // Guard against false-folding genuine short palindromes or dinucleotide/trinucleotide junctions:
        // - For p == 3, require >= 3 copies (exact forward multiples were already folded by Booth+KMP).
        // - For p < 12 and d == 2, only allow p >= 8 under --reverse with exact 0-edit M + rc(M) match.
        if p == 3 && d < 3 {
            continue;
        }
        if p < 12 && d == 2 && (!reverse || p < 8) {
            continue;
        }

        // Because Booth canonicalization rotates `cons` to an arbitrary phase, test phase offsets
        // to locate repeat unit boundaries (all offsets for short/medium periods; strided + local
        // refinement for longer periods).
        let offsets: Vec<usize> = if p <= 24 || (reverse && p <= 36) {
            (0..p).collect()
        } else if reverse {
            let step = (p / 24).max(1);
            (0..p).step_by(step).collect()
        } else {
            vec![0]
        };

        let per_chunk_max = if p == 3 {
            0
        } else if p < 20 {
            ((p * 15 + 50) / 100).max(1)
        } else {
            (12 * p) / 100
        };

        let mut best_match: Option<(usize, Vec<Vec<u8>>)> = None;
        for r in offsets {
            let mut chunks: Vec<&[u8]> = Vec::with_capacity(d);
            let mut lengths_ok = true;
            for c in 0..d {
                let cs = r + (c * n) / d;
                let ce = r + ((c + 1) * n) / d;
                if ce <= cs {
                    lengths_ok = false;
                    break;
                }
                chunks.push(&db[cs..ce]);
            }
            if !lengths_ok {
                continue;
            }

            let first = chunks[0];
            // Never allow RC folding on short (p <= 5) 2-letter self-complementary units
            // ({A,T}-only or {C,G}-only): e.g. `TAT` and `rc(TAT)=ATA` are shifted phases of
            // `(AT)n`, which would falsely collapse a 9–15 bp AT-rich monomer into 3 bp `ATT`.
            let is_short_2letter_wc = p <= 5
                && (first.iter().all(|&b| b == b'A' || b == b'T')
                    || first.iter().all(|&b| b == b'C' || b == b'G'));
            let rc_first: Option<Vec<u8>> = if reverse && !is_short_2letter_wc {
                std::str::from_utf8(first)
                    .ok()
                    .map(|s| reverse_complement(s).into_bytes())
            } else {
                None
            };

            let mut total_dist = 0usize;
            let mut all_close = true;
            let mut oriented: Vec<Vec<u8>> = Vec::with_capacity(d);
            oriented.push(first.to_vec());

            for &chunk in &chunks[1..] {
                let lb_fwd = base_freq_edit_lb(first, chunk);
                let mut best_d = if lb_fwd > per_chunk_max {
                    per_chunk_max + 1
                } else {
                    simple_edit_distance_bytes(first, chunk)
                };
                let mut use_rc = false;
                if let Some(ref rcf) = rc_first {
                    let lb_rc = base_freq_edit_lb(rcf, chunk);
                    if lb_rc < best_d && lb_rc <= per_chunk_max {
                        let dist_rc = simple_edit_distance_bytes(rcf, chunk);
                        if dist_rc < best_d {
                            best_d = dist_rc;
                            use_rc = true;
                        }
                    }
                }
                if best_d > per_chunk_max {
                    all_close = false;
                    break;
                }
                total_dist += best_d;
                if use_rc {
                    if let Ok(cs) = std::str::from_utf8(chunk) {
                        oriented.push(reverse_complement(cs).into_bytes());
                    } else {
                        oriented.push(chunk.to_vec());
                    }
                } else {
                    oriented.push(chunk.to_vec());
                }
            }

            if !all_close {
                continue;
            }
            if p == 3 && total_dist != 0 {
                continue;
            }
            if p < 12 && d == 2 && total_dist != 0 {
                continue;
            }
            if total_dist * 100 > 12 * n {
                continue;
            }
            if best_match
                .as_ref()
                .is_none_or(|(prev_d, _)| total_dist < *prev_d)
            {
                best_match = Some((total_dist, oriented));
                if total_dist == 0 {
                    break;
                }
            }
        }

        if let Some((_, oriented)) = best_match {
            let consensus_bytes: Vec<u8> = if oriented.iter().all(|c| c.len() == oriented[0].len()) {
                let ulen = oriented[0].len();
                let mut col_cons = Vec::with_capacity(ulen);
                for pos in 0..ulen {
                    let mut counts = [0usize; 4];
                    for ch in &oriented {
                        match ch[pos] {
                            b'A' => counts[0] += 1,
                            b'C' => counts[1] += 1,
                            b'G' => counts[2] += 1,
                            b'T' => counts[3] += 1,
                            _ => {}
                        }
                    }
                    let bases = [b'A', b'C', b'G', b'T'];
                    let mut best_b = oriented[0][pos];
                    let mut best_cnt = 0usize;
                    for (bi, &cnt) in counts.iter().enumerate() {
                        if cnt > best_cnt {
                            best_cnt = cnt;
                            best_b = bases[bi];
                        }
                    }
                    col_cons.push(best_b);
                }
                col_cons
            } else {
                // Indel jitter between chunks: choose the medoid unit
                let mut best_idx = 0usize;
                let mut best_sum = usize::MAX;
                for (i, ci) in oriented.iter().enumerate() {
                    let mut s = 0usize;
                    for (j, cj) in oriented.iter().enumerate() {
                        if i != j {
                            s += simple_edit_distance_bytes(ci, cj);
                        }
                    }
                    if s < best_sum {
                        best_sum = s;
                        best_idx = i;
                    }
                }
                oriented[best_idx].clone()
            };
            if let Ok(s) = std::str::from_utf8(&consensus_bytes) {
                return canonicalize_and_fold(s, true);
            }
        }
    }

    if reverse && n >= 18 && min_period <= 10 {
        if let Some(m) = detect_short_str_mosaic(cons, min_period, 10.min(n / 3), true)
            .into_iter()
            .next()
        {
            return m;
        }
    }
    cons.to_string()
}

fn simple_edit_distance_bytes(a: &[u8], b: &[u8]) -> usize {
    let n = a.len();
    let m = b.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for i in 1..=n {
        curr[0] = i;
        let ai = a[i - 1];
        for j in 1..=m {
            let cost = usize::from(ai != b[j - 1]);
            curr[j] = (prev[j] + 1).min(curr[j - 1] + 1).min(prev[j - 1] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

/// Discover consensus motifs (Track B) using VAMPIRE's in-memory `scan v2` detector,
/// then slice representative alignments to extract repeated mutant variants (`freq >= 2`)
/// while locking `M_cons` as the dominant anchor motif.
pub fn discover_motifs_track_b(
    raw_seqs: &[(String, String)],
    cfg: &DbgConfig,
) -> (Vec<DiscoveredMotif>, Option<usize>) {
    if raw_seqs.is_empty() {
        return (Vec::new(), None);
    }
    let max_len = raw_seqs.iter().map(|(_, s)| s.len()).max().unwrap_or(0);
    if max_len < 6 {
        return (Vec::new(), None);
    }

    let max_period = cfg.lmax.unwrap_or_else(|| max_len.min(2000)).min(2000).max(1);
    let min_period = cfg.lmin.unwrap_or(1).max(1);

    // Fast O(n) pre-screen for rapidly alternating (+/-) short STR mosaics under --reverse:
    // prevents single-strand Track B periodicity scanners from latching onto long mosaic super-periods.
    if cfg.reverse && cfg.auto && max_len >= 150 && min_period <= 10 {
        if let Some((_, longest_seq)) = raw_seqs.iter().max_by_key(|(_, s)| s.len()) {
            let mosaics: Vec<String> = detect_short_str_mosaic(longest_seq, min_period, max_period, true)
                .into_iter()
                .filter(|m| m.len() >= min_period && m.len() <= max_period)
                .collect();
            if !mosaics.is_empty() {
                let dom_p = mosaics[0].len();
                let motifs = mosaics
                    .into_iter()
                    .map(|m| DiscoveredMotif {
                        support: (max_len / m.len().max(1)).max(10),
                        seq: m,
                        from_consensus: true,
                    })
                    .collect();
                return (motifs, Some(dom_p));
            }
        }
    }

    let mut scan_cfg = ScanConfig {
        ksizes: vec![17, 13, 9, 5, 3],
        max_period,
        min_smoothness: if max_len < 200 {
            2
        } else if max_len >= 5_000 {
            15
        } else {
            3
        },
        seq_win_size: 50_000,
        seq_ovlp_size: 5_000,
        scoring: cfg.scoring,
        min_score: if max_len < 200 { 12 } else { 24 },
        min_copy: 2.0,
        secondary: 1.0,
        skip_cigar: true,
        threads: cfg.threads.max(1),
        collect_stats: false,
        gpu: false,
        gpu_strict: false,
    };

    // For very long loci (> 90 kb), sample start/mid/end 30 kb chunks so consensus period
    // discovery runs in ~0.3s instead of scanning full 500 kb arrays in Python/worker loops.
    let mut scan_inputs: Vec<(String, String)> = Vec::with_capacity(raw_seqs.len());
    for (idx, (_name, seq)) in raw_seqs.iter().enumerate() {
        let l = seq.len();
        if l <= 90_000 {
            scan_inputs.push((idx.to_string(), seq.clone()));
        } else {
            let c1 = 0;
            let c2 = (l / 2).saturating_sub(15_000);
            let c3 = l.saturating_sub(30_000);
            scan_inputs.push((format!("{idx}_0"), seq[c1..c1 + 30_000].to_string()));
            scan_inputs.push((format!("{idx}_1"), seq[c2..c2 + 30_000].to_string()));
            scan_inputs.push((format!("{idx}_2"), seq[c3..l].to_string()));
        }
    }

    let (mut hits, _stats) = scan_sequences_rs(&scan_inputs, &scan_cfg);
    if hits.is_empty() && scan_cfg.min_smoothness > 3 {
        // Fallback for extreme low-copy/diverged long sequences
        scan_cfg.min_smoothness = 3;
        hits = scan_sequences_rs(&scan_inputs, &scan_cfg).0;
    }
    if hits.is_empty() {
        return (Vec::new(), None);
    }

    #[derive(Clone, Debug)]
    struct PeriodBucket {
        period: usize,
        total_score: i64,
        best_score: i32,
        best_motif: String,
        best_hit_seq: String,
        was_folded: bool,
    }

    // Fold exact/approximate harmonics first, then bucket by fuzzy period (±5%, min ±1 bp)
    let mut prepped_hits: Vec<(String, bool, &crate::scan::ScanHit)> = Vec::new();
    for hit in &hits {
        if hit.motif.is_empty() || hit.copy_number < 2.0 {
            continue;
        }
        let exact_folded = canonicalize_and_fold(&hit.motif, true);
        let folded = fold_approximate_harmonic(&exact_folded, min_period, cfg.reverse);
        if folded.len() < min_period || folded.len() > max_period {
            continue;
        }
        let was_folded = folded.len() * 10 < exact_folded.len() * 8;
        // Keep `folded` on the exact strand of `hit.sequence` until refinement completes.
        prepped_hits.push((folded, was_folded, hit));
    }
    if prepped_hits.is_empty() {
        return (Vec::new(), None);
    }

    // Assign highest-scoring hits first so bucket representative periods stabilize cleanly
    prepped_hits.sort_unstable_by(|a, b| b.2.score.cmp(&a.2.score));
    let mut buckets: Vec<PeriodBucket> = Vec::new();
    for (motif_str, was_folded, hit) in &prepped_hits {
        let p = motif_str.len();
        let mut found_idx: Option<usize> = None;
        for (bi, b) in buckets.iter().enumerate() {
            if p.abs_diff(b.period) * 20 <= b.period.max(20) {
                found_idx = Some(bi);
                break;
            }
        }
        let sc = hit.score.max(1) as i64;
        if let Some(bi) = found_idx {
            buckets[bi].total_score += sc;
            if hit.score > buckets[bi].best_score {
                buckets[bi].best_score = hit.score;
                buckets[bi].best_motif = motif_str.clone();
                buckets[bi].best_hit_seq = hit.sequence.clone();
                buckets[bi].was_folded = *was_folded;
            }
        } else {
            buckets.push(PeriodBucket {
                period: p,
                total_score: sc,
                best_score: hit.score,
                best_motif: motif_str.clone(),
                best_hit_seq: hit.sequence.clone(),
                was_folded: *was_folded,
            });
        }
    }

    // Merge harmonic 2x/3x buckets into their fundamental period bucket when self-similar
    let mut merged_into: Vec<Option<usize>> = vec![None; buckets.len()];
    for i in 0..buckets.len() {
        for j in 0..buckets.len() {
            if i == j || merged_into[j].is_some() {
                continue;
            }
            let p_small = buckets[j].period;
            let p_big = buckets[i].period;
            if p_small < 4 || p_big < p_small * 2 - 2 {
                continue;
            }
            for mult in [2usize, 3usize] {
                let target = p_small * mult;
                if p_big.abs_diff(target) * 20 <= target.max(20) {
                    let folded =
                        fold_approximate_harmonic(&buckets[i].best_motif, p_small.saturating_sub(3), cfg.reverse);
                    if folded.len().abs_diff(p_small) * 20 <= p_small.max(20) {
                        merged_into[i] = Some(j);
                        break;
                    }
                }
            }
            if merged_into[i].is_some() {
                break;
            }
        }
    }
    for i in 0..buckets.len() {
        if let Some(mut tgt) = merged_into[i] {
            while let Some(next_t) = merged_into[tgt] {
                tgt = next_t;
            }
            if tgt != i {
                buckets[tgt].total_score += buckets[i].total_score;
            }
        }
    }
    let mut active_buckets: Vec<PeriodBucket> = buckets
        .into_iter()
        .enumerate()
        .filter(|(i, _)| merged_into[*i].is_none())
        .map(|(_, b)| b)
        .collect();
    active_buckets.sort_unstable_by(|a, b| {
        b.total_score
            .cmp(&a.total_score)
            .then_with(|| a.period.cmp(&b.period))
    });

    if active_buckets.is_empty() {
        return (Vec::new(), None);
    }

    let mut out: Vec<DiscoveredMotif> = Vec::new();
    let mut seen: FastSet<String> = FastSet::default();
    let top_total = active_buckets[0].total_score;

    for (bi, b) in active_buckets.iter().take(2).enumerate() {
        if bi > 0 && b.total_score * 3 < top_total {
            continue;
        }
        let mut cons = b.best_motif.clone();
        if !b.was_folded && cons.len() >= 12 && !b.best_hit_seq.is_empty() {
            let sample_str = if b.best_hit_seq.len() > 25_000 {
                &b.best_hit_seq[..25_000]
            } else {
                b.best_hit_seq.as_str()
            };
            let sample_enc = encode_seq_bytes(sample_str.as_bytes());
            let init_enc = encode_seq_bytes(cons.as_bytes());
            let refined = refine_motif_cyclic_opts(&sample_enc, &init_enc, &cfg.scoring, 2, true);
            let ref_str = canonicalize_and_fold(&decode_seq_bytes(&refined), true);
            let ref_folded = fold_approximate_harmonic(&ref_str, min_period, cfg.reverse);
            if ref_folded.len() >= min_period
                && ref_folded.len() <= max_period
                && ref_folded.len().abs_diff(b.period) * 10 <= b.period
            {
                cons = ref_folded;
            }
        }
        let final_cons = strand_canonical_key(&cons, cfg.reverse);
        if seen.insert(final_cons.clone()) {
            out.push(DiscoveredMotif {
                seq: final_cons,
                support: ((b.total_score / 10).max(10)) as usize,
                from_consensus: true,
            });
        }
    }

    let dominant_period = out.first().map(|m| m.seq.len()).or(Some(active_buckets[0].period));

    // Slice repeated monomer variants (`freq >= 2`) anchored on the dominant consensus
    if let Some(dom_m) = out.first() {
        let m = dom_m.seq.len();
        if m >= 6 && m <= 2000 {
            let cons_enc = encode_seq_bytes(dom_m.seq.as_bytes());
            let rc_cons_str = if cfg.reverse {
                reverse_complement(&dom_m.seq)
            } else {
                String::new()
            };
            let rc_cons_enc = if cfg.reverse {
                encode_seq_bytes(rc_cons_str.as_bytes())
            } else {
                Vec::new()
            };
            let k_orient = m.clamp(4, 7);
            let build_cyclic_kmers = |s: &str| -> Vec<u32> {
                let sb = s.as_bytes();
                let slen = sb.len();
                let doubled_len = slen * 2;
                let mask = (1u32 << (2 * k_orient)) - 1;
                let mut codes = Vec::with_capacity(slen);
                let mut cur = 0u32;
                let mut run = 0usize;
                for i in 0..doubled_len.min(slen + k_orient - 1) {
                    let b = sb[i % slen].to_ascii_uppercase();
                    let code = match b {
                        b'A' => 0u32,
                        b'C' => 1u32,
                        b'G' => 2u32,
                        b'T' => 3u32,
                        _ => {
                            cur = 0;
                            run = 0;
                            continue;
                        }
                    };
                    cur = ((cur << 2) | code) & mask;
                    run += 1;
                    if run >= k_orient {
                        codes.push(cur);
                        if codes.len() >= slen {
                            break;
                        }
                    }
                }
                codes.sort_unstable();
                codes.dedup();
                codes
            };
            let fwd_kmers = if cfg.reverse {
                build_cyclic_kmers(&dom_m.seq)
            } else {
                Vec::new()
            };
            let rc_kmers = if cfg.reverse {
                build_cyclic_kmers(&rc_cons_str)
            } else {
                Vec::new()
            };
            let bw = adaptive_band_width(m);
            let mut variant_counts: FastMap<String, usize> = FastMap::default();

            // Deterministically collect non-overlapping hit slices across chunks (up to 256 slices).
            let mut hit_by_chunk: FastMap<&str, Vec<&crate::scan::ScanHit>> = FastMap::default();
            for (_, _, hit) in &prepped_hits {
                hit_by_chunk.entry(hit.chrom.as_str()).or_default().push(hit);
            }
            let mut chunk_keys: Vec<&str> = hit_by_chunk.keys().copied().collect();
            chunk_keys.sort_unstable();
            let mut all_slices: Vec<&str> = Vec::new();
            for chunk_id in chunk_keys {
                let mut sorted_hits = hit_by_chunk.remove(chunk_id).unwrap_or_default();
                sorted_hits.sort_unstable_by(|a, b| {
                    b.score.cmp(&a.score).then_with(|| a.start.cmp(&b.start))
                });
                let mut taken: Vec<(usize, usize)> = Vec::new();
                for h in sorted_hits {
                    if h.sequence.len() <= m {
                        continue;
                    }
                    let overlaps = taken.iter().any(|&(ts, te)| h.start <= te && h.end >= ts);
                    if !overlaps {
                        taken.push((h.start, h.end));
                        all_slices.push(h.sequence.as_str());
                    }
                }
            }
            let max_slices = 256usize;
            let sample_slices: Vec<&str> = if all_slices.len() <= max_slices {
                all_slices
            } else {
                (0..max_slices)
                    .map(|k| all_slices[(k * all_slices.len()) / max_slices])
                    .collect()
            };

            let per_seq_variants: Vec<Vec<String>> = sample_slices
                .par_iter()
                .map(|sub| {
                    let slice = if sub.len() > 25_000 {
                        &sub[..25_000]
                    } else {
                        *sub
                    };
                    let strand_cons_enc = if cfg.reverse {
                        let pref = &slice.as_bytes()[..slice.len().min(4_000)];
                        let mask = (1u32 << (2 * k_orient)) - 1;
                        let mut cur = 0u32;
                        let mut run = 0usize;
                        let mut fwd_hits = 0usize;
                        let mut rc_hits = 0usize;
                        for &b in pref {
                            let code = match b.to_ascii_uppercase() {
                                b'A' => 0u32,
                                b'C' => 1u32,
                                b'G' => 2u32,
                                b'T' => 3u32,
                                _ => {
                                    cur = 0;
                                    run = 0;
                                    continue;
                                }
                            };
                            cur = ((cur << 2) | code) & mask;
                            run += 1;
                            if run >= k_orient {
                                if fwd_kmers.binary_search(&cur).is_ok() {
                                    fwd_hits += 1;
                                }
                                if rc_kmers.binary_search(&cur).is_ok() {
                                    rc_hits += 1;
                                }
                            }
                        }
                        if rc_hits > fwd_hits {
                            &rc_cons_enc
                        } else {
                            &cons_enc
                        }
                    } else {
                        &cons_enc
                    };
                    let enc = encode_seq_bytes(slice.as_bytes());
                    let aln = cyclic_dp_align_checkpointed_banded(
                        &enc,
                        strand_cons_enc,
                        &cfg.scoring,
                        256,
                        bw,
                    );
                    extract_repeated_monomers_from_ops(&enc, &aln.ops, aln.start_j, m)
                })
                .collect();

            let mut total_sliced: usize = 0;
            for vars in per_seq_variants {
                for v in vars {
                    let key = strand_canonical_key(&v, cfg.reverse);
                    if length_allowed(key.len(), cfg.lmin, cfg.lmax) {
                        *variant_counts.entry(key).or_insert(0) += 1;
                        total_sliced += 1;
                    }
                }
            }

            let min_var_cnt = cfg.kmin.max(2);
            let min_ratio_cnt = if cfg.kratio > 0.0 {
                ((total_sliced as f64) * cfg.kratio).ceil() as usize
            } else {
                0
            };
            let min_cnt = min_var_cnt.max(min_ratio_cnt);

            let mut repeated_vars: Vec<(String, usize)> = variant_counts
                .iter()
                .filter(|(_, c)| **c >= min_cnt)
                .map(|(k, c)| (k.clone(), *c))
                .collect();
            repeated_vars.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            let raw_repeated_total: usize = variant_counts
                .values()
                .filter(|&&c| c >= 2)
                .sum();
            let repeated_total: usize = repeated_vars.iter().map(|(_, c)| *c).sum();
            let cap = cfg.motifnum.max(1);
            let dom_key = dom_m.seq.clone();

            // Prefer real observed repeated monomers over a synthetic majority-vote consensus
            // whenever real repeated monomers (`count >= 2`) explain >= 25% of sliced full copies.
            // Unconditionally remove `dom_key` from `out` before ranking `repeated_vars` so a
            // minority real variant matching the column-wise consensus never displaces more
            // abundant variants under small `--motifnum`, and strict `--kmin`/`--kratio` filters
            // do not silently fall back to a synthetic 0-occurrence consensus. Keep the consensus
            // fallback only for high-divergence arrays where few or no copies repeat identically.
            if total_sliced > 0 && raw_repeated_total.saturating_mul(4) >= total_sliced {
                out.retain(|m| m.seq != dom_key);
                seen.remove(&dom_key);
            } else if !repeated_vars.is_empty() && repeated_total.saturating_mul(4) >= total_sliced {
                out.retain(|m| m.seq != dom_key);
                seen.remove(&dom_key);
            }

            for (var_seq, cnt) in repeated_vars {
                if out.len() >= cap {
                    break;
                }
                if seen.insert(var_seq.clone()) {
                    out.push(DiscoveredMotif {
                        seq: var_seq,
                        support: cnt,
                        from_consensus: false,
                    });
                }
            }
        }
    }

    (out, dominant_period)
}

/// Walk DP alignment ops and slice individual full-copy monomer strings rotated back to consensus frame.
fn extract_repeated_monomers_from_ops(
    enc: &[i8],
    ops: &[u8],
    start_j: usize,
    m: usize,
) -> Vec<String> {
    if enc.is_empty() || ops.is_empty() || m == 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut seq_pos = 0usize;
    let mut motif_pos = start_j % m;
    let mut copy_bases: Vec<i8> = Vec::with_capacity(m + 8);
    let mut copy_started = motif_pos == 0;

    for &op in ops {
        match op {
            b'=' | b'X' => {
                if seq_pos < enc.len() {
                    if copy_started && enc[seq_pos] >= 0 {
                        copy_bases.push(enc[seq_pos]);
                    }
                    seq_pos += 1;
                }
                motif_pos += 1;
            }
            b'I' => {
                if seq_pos < enc.len() {
                    if copy_started && enc[seq_pos] >= 0 {
                        copy_bases.push(enc[seq_pos]);
                    }
                    seq_pos += 1;
                }
            }
            b'D' => {
                motif_pos += 1;
            }
            _ => {}
        }

        if motif_pos == m {
            motif_pos = 0;
            if copy_started && !copy_bases.is_empty() {
                // Only keep near-full monomers cleanly representing haplotypes
                if copy_bases.len() * 4 >= m * 3 && copy_bases.len() * 4 <= m * 5 {
                    let s = decode_seq_bytes(&copy_bases);
                    out.push(canonicalize_and_fold(&s, false));
                }
                copy_bases.clear();
            }
            copy_started = true;
        }
    }
    out
}

/// Auto-select optimal DBG k-size from detected dominant period when `--auto` is enabled.
#[inline]
pub fn auto_select_ksize(
    default_k: usize,
    dominant_period: Option<usize>,
    min_seq_len: usize,
) -> usize {
    let mut k = match dominant_period {
        Some(p) if p <= 4 => 3,
        Some(p) if p <= 16 => p.clamp(5, 13),
        Some(_) => 9,
        None => default_k,
    };
    if min_seq_len > 0 && k > min_seq_len {
        k = min_seq_len.clamp(2, 9);
    }
    k.max(2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dbg_short_str_and_homopolymer() {
        let poly_a = encode_seq_bytes(b"AAAAAAAAAAAAAAAAAAAA");
        let poly_pad = adaptive_tail_pad(&poly_a, 3);
        let cfg_a = DbgConfig {
            ksize: 3,
            ..DbgConfig::default()
        };
        let motifs_a = find_motifs_dbg(&[&poly_pad], &cfg_a);
        assert!(
            motifs_a.iter().any(|m| m.seq == "A"),
            "Expected canonical monomer 'A', got {motifs_a:?}"
        );

        let str5 = encode_seq_bytes(b"ATTGGATTGGATTGGATTGGATTGG");
        let str5_pad = adaptive_tail_pad(&str5, 5);
        let cfg_5 = DbgConfig {
            ksize: 5,
            ..DbgConfig::default()
        };
        let motifs_5 = find_motifs_dbg(&[&str5_pad], &cfg_5);
        assert!(
            motifs_5.iter().any(|m| m.seq == "ATTGG"),
            "Expected 'ATTGG', got {motifs_5:?}"
        );
    }

    #[test]
    fn test_dbg_internal_repeat_small_scc() {
        // Test that lmin does NOT erroneously drop SCCs whose node count < lmin
        // Also test k=51 (> 31 bits!) works cleanly without integer overflow
        let unit = "ACGTAGTCATGCTAGCTGATCGATGCTAGCTAGCATGCATGCTAGCTAGCA"; // 51 bp
        let repeated = unit.repeat(6);
        let enc = encode_seq_bytes(repeated.as_bytes());
        let pad = adaptive_tail_pad(&enc, 51);
        let cfg_51 = DbgConfig {
            ksize: 51,
            lmin: Some(40),
            ..DbgConfig::default()
        };
        let motifs_51 = find_motifs_dbg(&[&pad], &cfg_51);
        assert!(
            motifs_51.iter().any(|m| m.seq == booth_canonicalize(unit)),
            "k=51 failed to extract 51bp motif: {motifs_51:?}"
        );

        // Homopolymer / short cycle inside lmin check filters cycle length, not SCC nodes
        let a_enc = encode_seq_bytes(b"AAAAAAAAAAAA");
        let cfg_lmin = DbgConfig {
            ksize: 3,
            lmin: Some(4),
            ..DbgConfig::default()
        };
        // 'A' cycle length is 1 < 4, and doesn't crash or loop infinitely
        let motifs_lmin = find_motifs_dbg(&[&a_enc], &cfg_lmin);
        assert!(motifs_lmin.iter().all(|m| m.seq.len() >= 4));
    }

    #[test]
    fn test_dbg_bounded_budget_no_timeout() {
        // Construct a dense, noisy DBG with frequent mutations every ~9bp across 80 copies
        let base_unit = b"GATTACAGATTACACATGCTAGCTAGCTGATCGATCGATG"; // 40bp
        let mut seq = Vec::with_capacity(40 * 80);
        let mut state = 123456789u64;
        let bases = [b'A', b'C', b'G', b'T'];
        for _copy in 0..80 {
            for (j, &b) in base_unit.iter().enumerate() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                if (state >> 56) < 28 && j % 7 == 3 {
                    seq.push(bases[((state >> 32) & 3) as usize]);
                } else {
                    seq.push(b);
                }
            }
        }
        let enc = encode_seq_bytes(&seq);
        let cfg = DbgConfig {
            ksize: 9,
            kmin: 1,
            motifnum: 50,
            ..DbgConfig::default()
        };
        let t0 = std::time::Instant::now();
        let motifs = find_motifs_dbg(&[&enc], &cfg);
        let elapsed = t0.elapsed();
        assert!(!motifs.is_empty());
        assert!(
            elapsed.as_secs_f64() < 1.0,
            "Bounded DBG took too long: {elapsed:?}"
        );
    }

    #[test]
    fn test_track_b_long_divergent_consensus() {
        // 300 bp random motif, 15% mutation rate, 30 copies -> 9000 bp
        let bases = [b'A', b'C', b'G', b'T'];
        let mut state = 987654321u64;
        let mut unit = Vec::with_capacity(300);
        for _ in 0..300 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            unit.push(bases[((state >> 60) & 3) as usize]);
        }
        let mut seq_bytes = Vec::with_capacity(300 * 30);
        for _ in 0..30 {
            for &b in &unit {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let r = (state >> 52) % 100;
                if r < 15 {
                    let alt = bases[(((state >> 48) as usize) + 1) & 3];
                    seq_bytes.push(if alt == b { b'A' } else { alt });
                } else {
                    seq_bytes.push(b);
                }
            }
        }
        let seq_str = String::from_utf8(seq_bytes).unwrap();
        let cfg = DbgConfig {
            ksize: 9,
            kmin: 3,
            kratio: 0.01,
            threads: 2,
            ..DbgConfig::default()
        };
        let (motifs, dom_p) =
            discover_motifs_track_b(&[("sim300".to_string(), seq_str)], &cfg);
        assert!(!motifs.is_empty(), "Track B returned no motifs");
        let best = &motifs[0];
        let p = dom_p.unwrap_or(best.seq.len());
        assert!(
            (285..=315).contains(&best.seq.len()) && (285..=315).contains(&p),
            "Expected ~300bp period, got motif_len={} dom_p={p}",
            best.seq.len()
        );
    }

    #[test]
    fn test_fold_approximate_harmonic_mixed_strand_short() {
        // seq_1406: AGAGGG*3 + CCCTCT*2 -> fundamental 6 bp motif (CCCTCT canonicalized)
        let f1 = fold_approximate_harmonic("AGAGGGAGAGGGAGAGGGCCCTCTCCCTCT", 1, true);
        assert_eq!(f1.len(), 6, "Expected 6bp fold, got {f1}");
        assert_eq!(strand_canonical_key(&f1, true), "AGAGGG");

        // seq_140: Booth-rotated ATTTGG/CCAAAT composite (AAATATTTGGATTTGGCCAAATCCAAATCC -> AAATCC/ATTTGG)
        let f2 = fold_approximate_harmonic("AAATATTTGGATTTGGCCAAATCCAAATCC", 1, true);
        assert_eq!(f2.len(), 6, "Expected 6bp fold on rotated mixed composite, got {f2}");
        assert_eq!(strand_canonical_key(&f2, true), "AAATCC");

        // Genuine 6 bp palindrome (EcoRI GAATTC = GAA + TTC) must NOT be false-folded to 3 bp
        let pal = fold_approximate_harmonic("GAATTC", 1, true);
        assert_eq!(pal, "GAATTC", "Genuine 6bp palindrome must not collapse");

        // Genuine 20%-diverged 340 bp HOR dimer (two 170 bp units differing by >15%) must NOT fold
        let bases = [b'A', b'C', b'G', b'T'];
        let mut s = 13579u64;
        let mut u1 = Vec::with_capacity(170);
        for _ in 0..170 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            u1.push(bases[((s >> 60) & 3) as usize]);
        }
        let mut u2 = u1.clone();
        for i in (0..170).step_by(5) {
            u2[i] = bases[(bases.iter().position(|&x| x == u2[i]).unwrap() + 1) & 3];
        }
        let hor = format!(
            "{}{}",
            String::from_utf8(u1).unwrap(),
            String::from_utf8(u2).unwrap()
        );
        assert_eq!(
            fold_approximate_harmonic(&hor, 1, true).len(),
            340,
            "20%-diverged HOR dimer must preserve 340bp period"
        );
    }

    #[test]
    fn test_detect_short_str_mosaic_positives_and_negatives() {
        // Positives: rapidly alternating +/- 1-3 copy short STRs
        let mut s5 = String::new();
        for i in 0..40 {
            let unit = if i % 2 == 0 { "TGGTG" } else { "CACCA" };
            s5.push_str(&unit.repeat(1 + (i % 3)));
        }
        let d5 = detect_short_str_mosaic(&s5, 1, 2000, true);
        assert_eq!(d5.first().map(String::as_str), Some("ACACC"), "Expected 5bp ACACC/CACCA, got {d5:?}");

        let mut s6 = String::new();
        for i in 0..35 {
            let unit = if i % 2 == 0 { "AATGAT" } else { "ATCATT" };
            s6.push_str(&unit.repeat(1 + (i % 2)));
        }
        let d6 = detect_short_str_mosaic(&s6, 1, 2000, true);
        assert_eq!(d6.first().map(String::as_str), Some("AATGAT"), "Expected 6bp AATGAT, got {d6:?}");

        // Negatives: random DNA, 14bp inv (seed=3 from invariant tests), 67bp inv, 300bp satellite
        let bases = [b'A', b'C', b'G', b'T'];
        let mut s = 42u64;
        let mut mk = |len: usize| -> String {
            let mut v = Vec::with_capacity(len);
            for _ in 0..len {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                v.push(bases[((s >> 60) & 3) as usize]);
            }
            String::from_utf8(v).unwrap()
        };
        assert!(detect_short_str_mosaic(&mk(3000), 1, 2000, true).is_empty());
        let u14 = "CGCTTAGCGCATGA"; // non-repetitive 14bp unit
        let inv14 = format!("{}{}{}", u14.repeat(30), reverse_complement(&u14.repeat(30)), u14.repeat(30));
        assert!(detect_short_str_mosaic(&inv14, 1, 2000, true).is_empty());
        let u67 = mk(67);
        let inv67 = format!("{}{}{}", u67.repeat(5), reverse_complement(&u67.repeat(5)), u67.repeat(5));
        assert!(detect_short_str_mosaic(&inv67, 1, 2000, true).is_empty());
        let u300 = mk(300);
        assert!(detect_short_str_mosaic(&u300.repeat(30), 1, 2000, true).is_empty());
        // 15bp unit containing an internal 4bp sub-repeat (ACTG) must NOT be misclassified as 4bp
        let u15 = "ACGTGACTGACTGAC";
        let inv15 = format!("{}{}{}", u15.repeat(8), reverse_complement(&u15.repeat(2)), u15.repeat(8));
        assert!(detect_short_str_mosaic(&inv15, 1, 2000, true).is_empty());

        // 6bp alternating RC mosaic (TAGAGT / ACTCTA) must select 6bp cleanly (no 3bp false qualify, no +1 runner)
        let u6 = "TAGAGT";
        let rc6 = reverse_complement(u6);
        let alt6 = format!("{}{}", u6, rc6).repeat(40);
        let got6 = detect_short_str_mosaic(&alt6, 1, 2000, true);
        assert_eq!(got6.len(), 1);
        assert_eq!(got6[0].len(), 6);

        // Diverged 3bp AAT mosaic (~12.5% deterministic SNVs, simulating ATAATA / seq_548) must stay 3bp
        let mut s3_div = String::new();
        let bases_all = [b'A', b'C', b'G', b'T'];
        let mut st3 = 987654321u64;
        for blk in 0..40 {
            let unit = if blk % 2 == 0 { b"AAT" } else { b"ATT" };
            for _cp in 0..8 {
                for &b in unit {
                    st3 = st3.wrapping_mul(6364136223846793005).wrapping_add(1);
                    if (st3 >> 56) < 32 {
                        let cur_i = bases_all.iter().position(|&x| x == b).unwrap();
                        s3_div.push(bases_all[(cur_i + 1 + ((st3 >> 8) as usize % 3)) % 4] as char);
                    } else {
                        s3_div.push(b as char);
                    }
                }
            }
        }
        let got3 = detect_short_str_mosaic(&s3_div, 1, 2000, true);
        assert!(!got3.is_empty());
        assert_eq!(got3[0].len(), 3, "Expected 3bp AAT mosaic, got {got3:?}");
        assert_eq!(got3[0], "AAT");

        // 6bp X + rc_rot(X) unit (CCGTGA, seq_289) must return 6bp, NOT fake 3bp intra-monomer inversions
        let inv6_xrc = format!("{}{}{}", "CCGTGA".repeat(15), "TCACGG".repeat(15), "CCGTGA".repeat(15));
        let got_xrc = detect_short_str_mosaic(&inv6_xrc, 1, 2000, true);
        assert!(!got_xrc.is_empty());
        assert_eq!(got_xrc[0].len(), 6, "Expected 6bp on X+rc_rot(X) motif, got {got_xrc:?}");
    }

    #[test]
    fn test_track_b_reverse_strand_refinement_preserves_motif() {
        let bases = [b'A', b'C', b'G', b'T'];
        let mut s = 20260401u64;
        let mut raw = Vec::with_capacity(500);
        for _ in 0..500 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            raw.push(bases[((s >> 60) & 3) as usize]);
        }
        let mut u500 = String::from_utf8(raw).unwrap();
        let fwd_c = booth_canonicalize(&u500);
        // Ensure strand_canonical_key(..., true) flips u500 to rc(u500) so we directly exercise
        // the bug where pre-flipping before refinement aligned rc(motif) against + strand sequence.
        if strand_canonical_key(&fwd_c, true) == fwd_c {
            u500 = reverse_complement(&u500);
        }
        let rc500 = reverse_complement(&u500);
        let u500_b = u500.as_bytes();
        let rc500_b = rc500.as_bytes();

        let mut seq = Vec::with_capacity(25 * 500);
        for cp in 0..25 {
            let src = if (10..15).contains(&cp) { rc500_b } else { u500_b };
            for &b in src {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                if (s >> 56) < 20 {
                    // ~7.8% deterministic substitutions
                    let cur_i = bases.iter().position(|&x| x == b).unwrap();
                    seq.push(bases[(cur_i + 1 + ((s >> 12) as usize % 3)) % 4]);
                } else {
                    seq.push(b);
                }
            }
        }
        let seq_str = String::from_utf8(seq).unwrap();
        let cfg = DbgConfig {
            auto: true,
            reverse: true,
            ..DbgConfig::default()
        };
        let (motifs, _dom_p) =
            discover_motifs_track_b(&[("rev500".to_string(), seq_str)], &cfg);
        assert!(!motifs.is_empty(), "Track B returned no motifs");
        let top = &motifs[0].seq;
        assert!(
            (495..=505).contains(&top.len()),
            "Expected motif length in 495..=505, got {}",
            top.len()
        );
        let (dist, _) = crate::anno::cyclic_edit_distance_ds(top, &u500);
        assert!(
            dist < 15,
            "Expected cyclic edit distance < 15 (~3%) to u500, got dist={dist} (len={})",
            top.len()
        );
    }
}
