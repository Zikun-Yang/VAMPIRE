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
    pub seq_win_size: usize,
    pub seq_ovlp_size: usize,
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
            seq_win_size: 5000,
            seq_ovlp_size: 1000,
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
    if rc_canon < canon_seq.to_string() {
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

/// Fold accidental harmonic/dimer consensus (including indel-jittered 2x/3x harmonics
/// like `263*2 = 525bp` and `M + rc(M)` inverted dimers under `--reverse`) down to its
/// fundamental period while preserving genuinely diverged HOR dimers (< 88% self-similarity).
fn fold_approximate_harmonic(cons: &str, min_period: usize, reverse: bool) -> String {
    let n = cons.len();
    if n < 40 {
        return cons.to_string();
    }
    let bytes = cons.as_bytes();
    for d in [2usize, 3, 4, 5, 6] {
        let p = (n + d / 2) / d;
        if p < min_period.max(20) || p * d > n + d || n + d < p * d {
            continue;
        }
        let first = &bytes[..p];
        let mut all_close = true;
        for c in 1..d {
            let cs = c * p;
            let ce = ((c + 1) * p).min(n);
            if ce <= cs {
                all_close = false;
                break;
            }
            let chunk = &bytes[cs..ce];
            let mut dist = simple_edit_distance_bytes(first, chunk);
            if d == 2 && reverse {
                let rc_chunk = reverse_complement(&cons[cs..ce]);
                let rc_dist = simple_edit_distance_bytes(first, rc_chunk.as_bytes());
                if rc_dist < dist {
                    dist = rc_dist;
                }
            }
            if dist * 100 > 12 * p {
                all_close = false;
                break;
            }
        }
        if all_close {
            return canonicalize_and_fold(&cons[..p], true);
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

    let max_period = cfg.lmax.unwrap_or_else(|| max_len.min(2000)).min(2000).max(20);
    let min_period = cfg.lmin.unwrap_or(1).max(1);
    let mut scan_cfg = ScanConfig {
        ksizes: vec![17, 13, 9, 5, 3],
        max_period,
        rolling_win_size: 100,
        min_smoothness: 3,
        seq_win_size: 50_000,
        seq_ovlp_size: 5_000,
        scoring: cfg.scoring,
        min_score: 24,
        min_copy: 2.0,
        secondary: 0.0,
        skip_cigar: false,
        threads: cfg.threads.max(1),
        collect_stats: false,
        gpu: false,
        gpu_strict: false,
    };
    // For short loci (<100 bp, e.g. 001/004/005), smaller rolling window improves sensitivity
    if max_len < 200 {
        scan_cfg.rolling_win_size = max_len.clamp(10, 100);
        scan_cfg.min_smoothness = 2;
        scan_cfg.min_score = 12;
    }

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

    let (hits, _stats) = scan_sequences_rs(&scan_inputs, &scan_cfg);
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
    }

    // Fold exact/approximate harmonics first, then bucket by fuzzy period (±5%, min ±1 bp)
    let mut prepped_hits: Vec<(String, &crate::scan::ScanHit)> = Vec::new();
    for hit in &hits {
        if hit.motif.is_empty() || hit.copy_number < 2.0 {
            continue;
        }
        let exact_folded = canonicalize_and_fold(&hit.motif, true);
        let folded = fold_approximate_harmonic(&exact_folded, min_period, cfg.reverse);
        if folded.len() < min_period || folded.len() > max_period {
            continue;
        }
        prepped_hits.push((strand_canonical_key(&folded, cfg.reverse), hit));
    }
    if prepped_hits.is_empty() {
        return (Vec::new(), None);
    }

    // Assign highest-scoring hits first so bucket representative periods stabilize cleanly
    prepped_hits.sort_unstable_by(|a, b| b.1.score.cmp(&a.1.score));
    let mut buckets: Vec<PeriodBucket> = Vec::new();
    for (motif_str, hit) in &prepped_hits {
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
            }
        } else {
            buckets.push(PeriodBucket {
                period: p,
                total_score: sc,
                best_score: hit.score,
                best_motif: motif_str.clone(),
                best_hit_seq: hit.sequence.clone(),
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
            if p_small < 10 || p_big < p_small * 2 - 2 {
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
        if cons.len() >= 12 && !b.best_hit_seq.is_empty() {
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
                cons = strand_canonical_key(&ref_folded, cfg.reverse);
            }
        }
        if seen.insert(cons.clone()) {
            out.push(DiscoveredMotif {
                seq: cons,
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
            let bw = adaptive_band_width(m);
            let mut variant_counts: FastMap<String, usize> = FastMap::default();

            // Pick top non-overlapping hit sequences (using hit.chrom + [start..end] dedup on sampled chunks)
            let mut hit_by_chunk: FastMap<&str, Vec<&crate::scan::ScanHit>> = FastMap::default();
            for (_, hit) in &prepped_hits {
                hit_by_chunk.entry(hit.chrom.as_str()).or_default().push(hit);
            }
            let mut sample_slices: Vec<&str> = Vec::new();
            for (_chunk_id, chits) in hit_by_chunk {
                let mut sorted_hits = chits;
                sorted_hits.sort_unstable_by(|a, b| b.score.cmp(&a.score));
                let mut taken: Vec<(usize, usize)> = Vec::new();
                for h in sorted_hits {
                    if h.sequence.len() <= m {
                        continue;
                    }
                    let overlaps = taken.iter().any(|&(ts, te)| h.start <= te && h.end >= ts);
                    if !overlaps {
                        taken.push((h.start, h.end));
                        sample_slices.push(h.sequence.as_str());
                        if sample_slices.len() >= 48 {
                            break;
                        }
                    }
                }
                if sample_slices.len() >= 48 {
                    break;
                }
            }

            let per_seq_variants: Vec<Vec<String>> = sample_slices
                .par_iter()
                .map(|sub| {
                    let slice = if sub.len() > 25_000 {
                        &sub[..25_000]
                    } else {
                        *sub
                    };
                    let enc = encode_seq_bytes(slice.as_bytes());
                    let aln = cyclic_dp_align_checkpointed_banded(
                        &enc,
                        &cons_enc,
                        &cfg.scoring,
                        256,
                        bw,
                    );
                    extract_repeated_monomers_from_ops(&enc, &aln.ops, aln.start_j, m)
                })
                .collect();

            for vars in per_seq_variants {
                for v in vars {
                    let key = strand_canonical_key(&v, cfg.reverse);
                    if length_allowed(key.len(), cfg.lmin, cfg.lmax) {
                        *variant_counts.entry(key).or_insert(0) += 1;
                    }
                }
            }

            let mut repeated_vars: Vec<(String, usize)> = variant_counts
                .into_iter()
                .filter(|(k, c)| *c >= 2 && !seen.contains(k))
                .collect();
            repeated_vars.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            for (var_seq, cnt) in repeated_vars.into_iter().take(3) {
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
        Some(p) if p <= 30 => 9,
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
}
