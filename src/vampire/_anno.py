from __future__ import annotations

import gzip
import logging
import re
import shutil
import sys
import time
from collections import Counter
from importlib.resources import files
from pathlib import Path
from typing import Any

import edlib
import numpy as np
import polars as pl

from vampire._core import (
    anno_sequences as _core_anno_sequences,
    compute_motif_distances as _core_compute_motif_distances,
    cyclic_edit_distance as _core_cyclic_edit_distance,
    phase_difference as _core_phase_difference,
)
from vampire._report_utils import get_copy_number, ops_to_cigar
from vampire._utils import (
    canonicalize_motif_str,
    decode_array_to_seq,
    encode_seq_to_array,
    rc,
)

pl.Config.set_tbl_rows(-1)
pl.Config.set_tbl_cols(-1)

logger = logging.getLogger(__name__)

# Global scoring parameters used by split_ops / make_raw (and conftest fixtures).
MATCH_SCORE: int = 2
MISMATCH_PENALTY: int = 4
GAP_OPEN_PENALTY: int = 7
GAP_EXTEND_PENALTY: int = 4


def split_ops(
    ops: list[str],
    m: int,
    max_distance: int,
) -> list[tuple[int, int, int, int, str]]:
    """
    Split the operations into blocks.
    Inputs:
        ops : list[str], atomic operations: '=', 'X', 'I', 'D'
        m : int, length of the motif
    Outputs:
        list[tuple[int, int, int, int, str]], list of blocks: (start, end, distance, score, cigar),
        coordinates are 0-based, end is inclusive
    """
    cur_phase: int = -1
    cur_pos: int = -1
    cur_score: int = 0
    start: int = 0
    ops_start: int = 0
    distance: int = 0
    split_results: list[tuple[int, int, int, int, str]] = []
    for i, op in enumerate(ops):
        match op:
            case "=":
                cur_score += MATCH_SCORE
                cur_pos += 1
                cur_phase += 1
            case "X":
                cur_score -= MISMATCH_PENALTY
                cur_pos += 1
                cur_phase += 1
                distance += 1
            case "I":
                cur_score -= GAP_EXTEND_PENALTY
                cur_pos += 1
                distance += 1
            case "D":
                cur_score -= GAP_EXTEND_PENALTY
                cur_phase += 1
                distance += 1

        if cur_phase == m - 1:
            ops_list: list[str] = ops[ops_start : i + 1]
            leading_del: int = 0
            for item in ops_list:
                if item == "D":
                    leading_del += 1
                else:
                    break
            trailing_del: int = 0
            for item in reversed(ops_list):
                if item == "D":
                    trailing_del += 1
                else:
                    break
            MIN_PARTIAL = max(2, round(0.1 * m))
            if leading_del >= MIN_PARTIAL:
                distance -= leading_del
                cur_score += leading_del * GAP_EXTEND_PENALTY
            if trailing_del >= MIN_PARTIAL:
                distance -= trailing_del
                cur_score += trailing_del * GAP_EXTEND_PENALTY

            if distance <= max_distance:
                split_results.append(
                    (start, cur_pos, distance, cur_score, ops_to_cigar(ops[ops_start : i + 1], m))
                )
            start = cur_pos + 1
            ops_start = i + 1
            distance = 0
            cur_phase = -1
            cur_score = 0

    if cur_phase >= 0:
        split_results.append((start, cur_pos, distance, cur_score, ops_to_cigar(ops[ops_start:], m)))

    return split_results


def _encoded_or_str_to_dna(m: np.ndarray | str) -> str:
    if isinstance(m, str):
        return m.upper()
    return decode_array_to_seq(np.asarray(m, dtype=np.int8))


def calculate_edit_distance_between_motifs(m1: np.ndarray | str, m2: np.ndarray | str) -> int:
    """
    Calculate the rotation-invariant edit distance between two motifs using Rust `_core`.
    """
    s1 = _encoded_or_str_to_dna(m1)
    s2 = _encoded_or_str_to_dna(m2)
    dist, _ = _core_cyclic_edit_distance(s1, s2)
    return int(dist)


def calculate_phase_difference(m1: str, m2: str) -> int:
    """
    Calculate phase difference between motif1 and motif2, m1 = m2[phase_diff:] + m2[:phase_diff].
    """
    return int(_core_phase_difference(m1.upper(), m2.upper()))


def _select_best_ksize(
    expected_period: float | None,
    periodicity_by_k: dict[int, dict[str, float]],
    candidate_k: list[int],
) -> int:
    """
    Select a k-mer size appropriate for the estimated motif period.
    """
    if expected_period is None or expected_period <= 0 or not periodicity_by_k:
        return min(
            periodicity_by_k,
            key=lambda k: periodicity_by_k[k].get("mean_dev", float("inf")),
        )

    p = float(expected_period)
    if p <= 6:
        min_k, max_k = 3, 5
    elif p <= 12:
        min_k, max_k = 3, 7
    elif p <= 20:
        min_k, max_k = 7, 11
    elif p <= 40:
        min_k, max_k = 9, 21
    elif p <= 100:
        min_k, max_k = 11, 31
    elif p <= 200:
        min_k, max_k = 17, 51
    elif p <= 500:
        min_k, max_k = 25, 51
    else:
        min_k, max_k = 31, min(int(p), 51)

    target_k = max(min_k, min(int(p // 2), max_k))

    valid_k = [
        k for k in candidate_k
        if k in periodicity_by_k and min_k <= k <= max_k
    ]

    if not valid_k:
        relaxed_max = max(int(p * 1.5), min_k + 2)
        valid_k = [
            k for k in candidate_k
            if k in periodicity_by_k and min_k <= k <= relaxed_max
        ]

    if not valid_k:
        valid_k = [
            k for k in candidate_k
            if k in periodicity_by_k
        ]

    if any(periodicity_by_k[k].get("near_ratio", 0.0) >= 0.05 for k in valid_k):
        return min(
            valid_k,
            key=lambda k: (
                -periodicity_by_k[k].get("near_ratio", 0.0),
                abs(k - target_k),
            ),
        )
    return min(valid_k, key=lambda k: abs(k - target_k))


def _fold_to_fundamental_period(lengths: list[int], tolerance: float = 0.1) -> list[int]:
    """Fold integer-multiple motif lengths (dimers, trimers, ...) onto the
    dominant period so they do not inflate the estimated range.
    """
    counts = Counter(L for L in lengths if L > 0)
    if len(counts) <= 1:
        return list(lengths)
    base = counts.most_common(1)[0][0]
    normalized: list[int] = []
    for L in lengths:
        ratio = L / base
        k = round(ratio)
        normalized.append(base if k > 1 and abs(ratio - k) <= tolerance else L)
    return normalized


_EDLIB_CIGAR_RE = re.compile(r"(\d+)([=XID])")


def _parse_edlib_cigar_ops(ecigar: str) -> list[str]:
    """Expand an edlib extended CIGAR string into atomic VAMPIRE ops (`=`, `X`, `I`, `D`)."""
    ops: list[str] = []
    for num_str, op in _EDLIB_CIGAR_RE.findall(ecigar):
        ops.extend([op] * int(num_str))
    return ops


def _score_ops(
    ops: list[str],
    match_score: int,
    mismatch_penalty: int,
    gap_open_penalty: int,
    gap_extend_penalty: int,
) -> int:
    """Compute affine-gap alignment score for atomic ops (`=`, `X`, `I`, `D`)."""
    score = 0
    prev_op = ""
    for op in ops:
        if op == "=":
            score += match_score
        elif op == "X":
            score -= mismatch_penalty
        elif op == "I":
            score -= gap_extend_penalty if prev_op == "I" else gap_open_penalty
        elif op == "D":
            score -= gap_extend_penalty if prev_op == "D" else gap_open_penalty
        prev_op = op
    return score


def make_raw(
    anno_df: pl.DataFrame,
    concise_df: pl.DataFrame,
    motif_df: pl.DataFrame,
    dist_df: pl.DataFrame,
    match_score: int,
    mismatch_penalty: int,
    gap_open_penalty: int,
    gap_extend_penalty: int,
    min_partial_similarity: float = 0.6,
    threads: int = 1,
    gpu: bool = False,
    gpu_strict: bool = False,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """
    Recalculate annotation results using observed complete copies as raw motifs.

    - Unannotated gap rows (``motif`` null / ``"."`` or ``N`` CIGAR) are preserved as gaps
      (``motif = None``, ``cigar = "{len}N"``, ``copyNumber = 0.0``).
    - Complete copies (``"/" in cigar``) build the deduplicated raw motif catalog, preserving
      each motif's dominant observed forward phase.
    - Partial copies (``"/" not in cigar``) are assigned to the best matching complete raw
      motif via cyclic semi-global alignment (``edlib HW`` against ``r + r``), retaining exact
      alignment CIGAR, affine score, and fractional ``copyNumber``. Isolated partial copies
      whose best similarity falls below ``min_partial_similarity`` remain standalone raw motifs.
    """
    global MATCH_SCORE, MISMATCH_PENALTY, GAP_OPEN_PENALTY, GAP_EXTEND_PENALTY
    MATCH_SCORE = match_score
    MISMATCH_PENALTY = mismatch_penalty
    GAP_OPEN_PENALTY = gap_open_penalty
    GAP_EXTEND_PENALTY = gap_extend_penalty

    def _align_phase(ref: str, query: str) -> str:
        max_l = max(len(ref), len(query))
        min_l = min(len(ref), len(query))
        if max_l == 0 or (min_l / max_l) < 0.55:
            return query
        max_norm = 0.50 + 1e-9 if min_l <= 3 else 0.45
        dist, phase = _core_cyclic_edit_distance(query, ref)
        if (dist / max_l) > max_norm:
            return query
        return query[phase:] + query[:phase]

    def _parse_parent_id(val: Any) -> int | None:
        if val is None:
            return None
        s = str(val)
        if s in ("", "."):
            return None
        return int(s)

    id2label: dict[int, str] = {}
    if motif_df.height > 0 and "id" in motif_df.columns and "label" in motif_df.columns:
        for motif_id, label in zip(motif_df["id"], motif_df["label"]):
            if motif_id is not None and label is not None:
                id2label[int(motif_id)] = str(label)

    # First pass: classify every row into gap / complete / partial.
    raw_rows = anno_df.to_dicts()
    classified: list[tuple[str, int | None, str | None, str, str, str | None]] = []
    has_complete = False
    for row in raw_rows:
        parent_id = _parse_parent_id(row.get("motif"))
        seq = row.get("sequence") or ""
        cigar = row.get("cigar")
        cigar_str = "" if cigar is None else str(cigar)
        ori_raw = row.get("orientation")
        ori = str(ori_raw) if ori_raw in ("+", "-") else "+"

        if parent_id is None or not seq or "N" in cigar_str:
            classified.append(("gap", None, None, seq, "", cigar_str or f"{len(seq)}N"))
            continue

        fwd = rc(seq) if ori == "-" else seq
        if "/" in cigar_str:
            has_complete = True
            classified.append(("complete", parent_id, ori, seq, fwd, cigar_str))
        else:
            classified.append(("partial", parent_id, ori, seq, fwd, cigar_str))

    # Fallback when the dataset contains zero complete copies (e.g. tiny synthetic fragments):
    # promote annotated partial rows to complete so we still produce a valid motif table.
    if not has_complete:
        classified = [
            ("complete", pid, ori, seq, fwd, cig) if kind == "partial" else (kind, pid, ori, seq, fwd, cig)
            for kind, pid, ori, seq, fwd, cig in classified
        ]

    # Build complete raw motif catalog (keyed by Booth-canonical string for deduplication,
    # while remembering the dominant observed forward rotation to preserve 5' phase).
    complete_counts: Counter[str] = Counter()
    observed_rots: dict[str, Counter[str]] = {}
    parent_ids_by_canon: dict[str, set[int]] = {}
    label_by_canon: dict[str, str | None] = {}

    def _register_label(canon: str, pid: int | None) -> None:
        lbl = id2label.get(pid) if pid is not None else None
        if canon not in label_by_canon:
            label_by_canon[canon] = lbl
        elif label_by_canon[canon] is None and lbl is not None:
            label_by_canon[canon] = lbl

    for kind, pid, _ori, _seq, fwd, _cig in classified:
        if kind != "complete":
            continue
        canon = canonicalize_motif_str(fwd)
        complete_counts[canon] += 1
        observed_rots.setdefault(canon, Counter())[fwd] += 1
        if pid is not None:
            parent_ids_by_canon.setdefault(canon, set()).add(pid)
        _register_label(canon, pid)

    # Empty annotated input (all gaps or 0 rows)
    if not complete_counts:
        empty_anno = pl.DataFrame(
            [
                {
                    "chrom": row["chrom"],
                    "length": row["length"],
                    "start": row["start"],
                    "end": row["end"],
                    "motif": None,
                    "orientation": None,
                    "sequence": row.get("sequence") or "",
                    "copyNumber": 0.0,
                    "score": 0,
                    "cigar": f"{len(row.get('sequence') or '')}N",
                }
                for row in raw_rows
            ],
            schema={
                "chrom": pl.Utf8,
                "length": pl.Int64,
                "start": pl.Int64,
                "end": pl.Int64,
                "motif": pl.Utf8,
                "orientation": pl.Utf8,
                "sequence": pl.Utf8,
                "copyNumber": pl.Float64,
                "score": pl.Int64,
                "cigar": pl.Utf8,
            },
        )
        empty_motif = pl.DataFrame(
            schema={"id": pl.Int64, "motif": pl.Utf8, "copyNumber": pl.Float64, "label": pl.Utf8}
        )
        empty_dist = pl.DataFrame(
            schema={"target": pl.Int64, "query": pl.Int64, "distance": pl.Int64, "is_rc": pl.Boolean}
        )
        if empty_anno.height > 0:
            empty_concise = (
                empty_anno.group_by("chrom", maintain_order=True)
                .agg(
                    pl.col("length").first().alias("length"),
                    pl.col("start").min().alias("start"),
                    pl.col("end").max().alias("end"),
                    pl.lit(None, dtype=pl.Utf8).alias("motif"),
                    pl.lit(None, dtype=pl.Utf8).alias("orientation"),
                    pl.lit(0.0, dtype=pl.Float64).alias("copyNumber"),
                    pl.lit(0, dtype=pl.Int64).alias("score"),
                    pl.col("cigar").str.join("").alias("cigar"),
                )
            )
        else:
            empty_concise = pl.DataFrame(
                schema={
                    "chrom": pl.Utf8,
                    "length": pl.Int64,
                    "start": pl.Int64,
                    "end": pl.Int64,
                    "motif": pl.Utf8,
                    "orientation": pl.Utf8,
                    "copyNumber": pl.Float64,
                    "score": pl.Int64,
                    "cigar": pl.Utf8,
                }
            )
        return empty_anno, empty_concise, empty_motif, empty_dist

    raw_catalog: list[str] = sorted(complete_counts.keys(), key=lambda c: (-complete_counts[c], c))
    display_seq: dict[str, str] = {}
    for canon in raw_catalog:
        # Dominant observed forward rotation; tie-break prefers canonical string then lex order.
        best_rot = min(
            observed_rots[canon].items(),
            key=lambda kv: (-kv[1], kv[0] != canon, kv[0]),
        )[0]
        display_seq[canon] = best_rot

    # Phase-align homologous complete raw motifs to the most abundant modal-length motif BEFORE
    # aligning partial copies so every partial copy's `H` hard-clip coordinates match `motif.tsv`.
    pre_len_counts: Counter[int] = Counter()
    for canon in raw_catalog:
        pre_len_counts[len(display_seq[canon])] += complete_counts[canon]
    mode_length = min(pre_len_counts.items(), key=lambda kv: (-kv[1], kv[0]))[0]
    ref_canon = next(
        (c for c in raw_catalog if len(display_seq[c]) == mode_length),
        raw_catalog[0],
    )
    ref_motif = display_seq[ref_canon]
    for canon in raw_catalog:
        if canon != ref_canon:
            display_seq[canon] = _align_phase(ref_motif, display_seq[canon])

    # Assign each unique (parent_id, seq, ori, is_5p_bnd, is_3p_bnd) partial copy to its best complete raw motif.
    # Always align forward genomic `seq` against oriented `target` (`dseq` for '+', `rc(dseq)` for '-')
    # so 5'/3' boundary flags (`lead_h`/`trail_h`) and CIGAR op direction match `anno.rs` identically.
    partial_cache: dict[tuple[int | None, str, str, bool, bool], tuple[str, str, int, float, bool]] = {}

    def _match_partial(
        pid: int | None, seq: str, ori: str, is_5p_bnd: bool, is_3p_bnd: bool
    ) -> tuple[str, str, int, float, bool]:
        key = (pid, seq, ori, is_5p_bnd, is_3p_bnd)
        cached = partial_cache.get(key)
        if cached is not None:
            return cached

        fit_candidates: list[tuple[int, int, int, int, str]] = []
        all_candidates: list[tuple[int, int, int, int, str]] = []
        for canon in raw_catalog:
            dseq = display_seq[canon]
            target = rc(dseq) if ori == "-" else dseq
            mlen = len(target)
            res = edlib.align(seq, target, mode="HW", task="locations")
            dist = int(res["editDistance"])
            if dist < 0:
                continue
            locs = res.get("locations") or []
            # Prefer motifs where a 5' boundary partial aligns to the 3' suffix (t_e == mlen - 1)
            # and a 3' boundary partial aligns to the 5' prefix (t_s == 0).
            if is_5p_bnd and not is_3p_bnd:
                anchor_pen = 0 if any(t_e == mlen - 1 for _, t_e in locs) else 1
            elif is_3p_bnd and not is_5p_bnd:
                anchor_pen = 0 if any(t_s == 0 for t_s, _ in locs) else 1
            else:
                anchor_pen = 0
            parent_pen = 0 if (pid is not None and pid in parent_ids_by_canon.get(canon, set())) else 1
            cand = (dist, anchor_pen, parent_pen, -complete_counts[canon], canon)
            all_candidates.append(cand)
            fit_candidates.append(cand)

        pool_cands = fit_candidates if fit_candidates else all_candidates
        best_canon = min(pool_cands)[4]
        dseq = display_seq[best_canon]
        target = rc(dseq) if ori == "-" else dseq
        mlen = len(target)
        loc_res = edlib.align(seq, target, mode="HW", task="locations")
        locs = loc_res.get("locations") or [(0, max(0, mlen - 1))]
        if is_5p_bnd and not is_3p_bnd:
            t_s, t_e = next(((s, e) for s, e in locs if e == mlen - 1), locs[0])
        elif is_3p_bnd and not is_5p_bnd:
            t_s, t_e = next(((s, e) for s, e in locs if s == 0), locs[0])
        else:
            t_s, t_e = locs[0]
        # Align `seq` against the exact chosen target sub-slice so `ops` matches `(t_s, t_e)`
        # even when `edlib` HW returns multiple optimal locations with different span lengths.
        path_res = edlib.align(seq, target[t_s : t_e + 1], mode="NW", task="path")
        ecig = path_res.get("cigar") or ""
        ops = _parse_edlib_cigar_ops(ecig)
        sim = (ops.count("=") / len(ops)) if ops else 0.0

        if sim + 1e-9 < min_partial_similarity:
            fwd_own = rc(seq) if ori == "-" else seq
            own_canon = canonicalize_motif_str(fwd_own)
            out = (own_canon, f"{len(seq)}=/", len(seq) * match_score, 1.0, True)
        else:
            lead_miss = t_s
            trail_miss = max(0, mlen - (t_e + 1))
            lead_h = lead_miss if is_5p_bnd else 0
            lead_d = 0 if is_5p_bnd else lead_miss
            trail_h = trail_miss if is_3p_bnd else 0
            trail_d = 0 if is_3p_bnd else trail_miss
            eff_ops = (["D"] * lead_d) + ops + (["D"] * trail_d)
            body = ops_to_cigar(eff_ops, 0)
            if lead_h == 0 and trail_h == 0:
                cig = f"{body}/"
            else:
                prefix_h = f"{lead_h}H" if lead_h > 0 else ""
                suffix_h = f"{trail_h}H" if trail_h > 0 else ""
                cig = f"{prefix_h}{body}{suffix_h}|"
            sc = _score_ops(ops, match_score, mismatch_penalty, gap_open_penalty, gap_extend_penalty)
            cn = float(get_copy_number(cig, mlen, digits=None) or 0.0)
            out = (best_canon, cig, sc, cn, False)

        partial_cache[key] = out
        return out

    # Second pass: resolve every row and accumulate total copyNumber per raw motif.
    resolved_rows: list[dict[str, Any]] = []
    total_cn_by_canon: dict[str, float] = {}
    complete_len_counts: Counter[int] = Counter()

    for row, (kind, pid, ori, seq, fwd, orig_cig) in zip(raw_rows, classified):
        if kind == "gap":
            gap_cig = orig_cig if (orig_cig and "N" in orig_cig) else f"{len(seq)}N"
            resolved_rows.append(
                {
                    "chrom": row["chrom"],
                    "length": row["length"],
                    "start": row["start"],
                    "end": row["end"],
                    "motif_canon": None,
                    "orientation": None,
                    "sequence": seq,
                    "copyNumber": 0.0,
                    "score": 0,
                    "cigar": gap_cig,
                }
            )
            continue

        if kind == "complete":
            canon = canonicalize_motif_str(fwd)
            mlen = len(fwd)
            cig = f"{mlen}=/"
            sc = mlen * match_score
            cn = 1.0
            complete_len_counts[mlen] += 1
        else:
            is_5p_bnd = int(row["start"]) <= 1
            is_3p_bnd = int(row["end"]) >= int(row["length"])
            canon, cig, sc, cn, is_standalone = _match_partial(
                pid, seq, ori or "+", is_5p_bnd, is_3p_bnd
            )
            if is_standalone:
                if canon not in display_seq:
                    display_seq[canon] = fwd
                _register_label(canon, pid)

        total_cn_by_canon[canon] = total_cn_by_canon.get(canon, 0.0) + cn
        resolved_rows.append(
            {
                "chrom": row["chrom"],
                "length": row["length"],
                "start": row["start"],
                "end": row["end"],
                "motif_canon": canon,
                "orientation": ori,
                "sequence": seq,
                "copyNumber": cn,
                "score": sc,
                "cigar": cig,
            }
        )

    # Order final raw motifs by descending total copyNumber (deterministic tie-break).
    ranked_canons = sorted(
        total_cn_by_canon.keys(),
        key=lambda c: (-round(total_cn_by_canon[c], 6), c),
    )
    canon2id: dict[str, int] = {c: i for i, c in enumerate(ranked_canons)}

    # Standalone divergent partials (not in raw_catalog) still align phase to ref_motif.
    logger.debug(f"Use motif {canon2id[ref_canon]} {ref_motif} ({mode_length} bp) to align phase")

    motif_rows: list[dict[str, Any]] = []
    for idx, canon in enumerate(ranked_canons):
        mseq = display_seq[canon] if canon in raw_catalog else _align_phase(ref_motif, display_seq[canon])
        motif_rows.append(
            {
                "id": idx,
                "motif": mseq,
                "copyNumber": round(total_cn_by_canon[canon], 1),
                "label": label_by_canon.get(canon),
            }
        )
    motif_df = pl.DataFrame(
        motif_rows,
        schema={"id": pl.Int64, "motif": pl.Utf8, "copyNumber": pl.Float64, "label": pl.Utf8},
    )

    # Map motif_canon -> string ID (preserving None for gap rows).
    for r in resolved_rows:
        mc = r.pop("motif_canon")
        r["motif"] = str(canon2id[mc]) if mc is not None else None

    anno_df = pl.DataFrame(
        resolved_rows,
        schema={
            "chrom": pl.Utf8,
            "length": pl.Int64,
            "start": pl.Int64,
            "end": pl.Int64,
            "motif": pl.Utf8,
            "orientation": pl.Utf8,
            "sequence": pl.Utf8,
            "copyNumber": pl.Float64,
            "score": pl.Int64,
            "cigar": pl.Utf8,
        },
    )

    # Recompute pairwise cyclic motif distances via Rust engine (canonical target <= query).
    motif_pairs = [
        (row["motif"], float(row["copyNumber"]))
        for row in motif_rows
    ]
    rust_dists = _core_compute_motif_distances(
        motif_pairs,
        threads=max(1, int(threads)),
        gpu=bool(gpu),
        gpu_strict=bool(gpu_strict),
    )
    if rust_dists:
        dist_df = pl.DataFrame(
            [
                {
                    "target": int(d.target),
                    "query": int(d.query),
                    "distance": int(d.distance),
                    "is_rc": bool(d.is_rc),
                }
                for d in rust_dists
            ],
            schema={"target": pl.Int64, "query": pl.Int64, "distance": pl.Int64, "is_rc": pl.Boolean},
        )
    else:
        dist_df = pl.DataFrame(
            schema={"target": pl.Int64, "query": pl.Int64, "distance": pl.Int64, "is_rc": pl.Boolean}
        )

    concise_df = (
        anno_df.group_by("chrom", maintain_order=True)
        .agg(
            pl.col("length").first().alias("length"),
            pl.col("start").min().alias("start"),
            pl.col("end").max().alias("end"),
            pl.when(pl.col("motif").drop_nulls().len() > 0)
            .then(pl.col("motif").drop_nulls().str.join(","))
            .otherwise(pl.lit(None, dtype=pl.Utf8))
            .alias("motif"),
            pl.when(pl.col("orientation").drop_nulls().len() > 0)
            .then(pl.col("orientation").drop_nulls().str.join(","))
            .otherwise(pl.lit(None, dtype=pl.Utf8))
            .alias("orientation"),
            pl.col("copyNumber").sum().round(1).alias("copyNumber"),
            pl.col("score").sum().alias("score"),
            pl.col("cigar").str.join("").alias("cigar"),
        )
        .select([
            "chrom", "length", "start", "end", "motif", "orientation",
            "copyNumber", "score", "cigar",
        ])
    )
    anno_df = anno_df.with_columns(pl.col("copyNumber").round(1).alias("copyNumber"))

    return anno_df, concise_df, motif_df, dist_df


def _stream_fasta_records(path: Path | str) -> list[tuple[str, str]]:
    """Fast streaming FASTA parser supporting plain and `.fa.gz` files, returning `(record_id, upper_seq)` tuples."""
    p = Path(path)
    with open(p, "rb") as probe:
        is_gz = probe.read(2) == b"\x1f\x8b"
    opener = (
        gzip.open(p, "rt", encoding="utf-8", errors="replace")
        if is_gz
        else open(p, "r", encoding="utf-8", errors="replace")
    )
    records: list[tuple[str, str]] = []
    cur_name: str | None = None
    chunks: list[str] = []
    with opener as fi:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if cur_name is not None:
                    records.append((cur_name, "".join(chunks)))
                parts = line[1:].split(None, 1)
                cur_name = parts[0] if parts else f"seq_{len(records) + 1}"
                chunks = []
            else:
                chunks.append(line.upper())
    if cur_name is not None:
        records.append((cur_name, "".join(chunks)))
    return records


def _validate_anno_cfg(cfg: dict[str, Any]) -> None:
    """Validate CLI/library parameters for `vampire anno` early with clear errors."""
    threads = int(cfg.get("threads", 4))
    ksize = int(cfg.get("ksize", 9))
    motifnum = int(cfg.get("motifnum", 100))
    kmin = int(cfg.get("kmin", 1))
    kratio = float(cfg.get("kratio", 0.0))
    lmin = int(cfg.get("lmin", -1))
    lmax = int(cfg.get("lmax", -1))
    win = int(cfg.get("seq_win_size", 5000))
    ovlp = int(cfg.get("seq_ovlp_size", 1000))
    ann_sim = float(cfg.get("annotation_min_similarity", 0.6))
    find_sim = float(cfg.get("finding_min_similarity", 0.5))
    match_s = int(cfg.get("match_score", 2))
    mis_p = int(cfg.get("mismatch_penalty", 4))
    go_p = int(cfg.get("gap_open_penalty", 7))
    ge_p = int(cfg.get("gap_extend_penalty", 4))

    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}")
    if ksize < 1:
        raise ValueError(f"--ksize must be >= 1, got {ksize}")
    if motifnum < 1:
        raise ValueError(f"--motifnum must be >= 1, got {motifnum}")
    if kmin < 1:
        raise ValueError(f"--kmin must be >= 1, got {kmin}")
    if not (0.0 <= kratio <= 1.0):
        raise ValueError(f"--kratio must be in [0.0, 1.0], got {kratio}")
    if lmin != -1 and lmin < 1:
        raise ValueError(f"--lmin must be -1 (auto) or >= 1, got {lmin}")
    if lmax != -1 and lmax < 1:
        raise ValueError(f"--lmax must be -1 (auto) or >= 1, got {lmax}")
    if lmin > 0 and lmax > 0 and lmin > lmax:
        raise ValueError(f"--lmin ({lmin}) must be <= --lmax ({lmax})")
    if win < 1:
        raise ValueError(f"--seq-win-size must be >= 1, got {win}")
    if ovlp < 0:
        raise ValueError(f"--seq-ovlp-size must be >= 0, got {ovlp}")
    if ovlp >= win:
        raise ValueError(f"--seq-ovlp-size ({ovlp}) must be < --seq-win-size ({win})")
    if not (0.0 <= ann_sim <= 1.0):
        raise ValueError(f"--annotation-min-similarity must be in [0.0, 1.0], got {ann_sim}")
    if not (0.0 <= find_sim <= 1.0):
        raise ValueError(f"--finding-min-similarity must be in [0.0, 1.0], got {find_sim}")
    if match_s <= 0:
        raise ValueError(f"--match-score must be > 0, got {match_s}")
    if mis_p < 0:
        raise ValueError(f"--mismatch-penalty must be >= 0, got {mis_p}")
    if go_p < 0:
        raise ValueError(f"--gap-open-penalty must be >= 0, got {go_p}")
    if ge_p < 0:
        raise ValueError(f"--gap-extend-penalty must be >= 0, got {ge_p}")


def run_anno(cfg: dict[str, Any]) -> None:
    """
    Run VAMPIRE v2 annotation powered by Rust `_core`.

    Generates:
        - <prefix>.log
        - <prefix>.concise.tsv
        - <prefix>.annotation.tsv
        - <prefix>.motif.tsv
        - <prefix>.distance.tsv
        - <prefix>.h5ad (unless --skip-h5ad)
        - <prefix>.web_summary.html (unless --skip-report)
    """
    global MATCH_SCORE, MISMATCH_PENALTY, GAP_OPEN_PENALTY, GAP_EXTEND_PENALTY

    job_dir = str(cfg["job_dir"])
    Path(job_dir).mkdir(parents=True, exist_ok=True)
    log_path = Path(job_dir) / "log.log"
    resolved_log = log_path.resolve()
    root_has_log = any(
        isinstance(h, logging.FileHandler)
        and Path(h.baseFilename).resolve() == resolved_log
        for h in logging.getLogger().handlers
    )
    vampire_logger = logging.getLogger("vampire")
    file_handler: logging.FileHandler | None = None
    if not root_has_log:
        file_handler = logging.FileHandler(log_path, mode="a", encoding="utf-8")
        file_handler.setFormatter(logging.Formatter("%(asctime)s - %(levelname)s - %(message)s"))
        vampire_logger.addHandler(file_handler)

    try:
        _validate_anno_cfg(cfg)
        MATCH_SCORE = int(cfg.get("match_score", 2))
        MISMATCH_PENALTY = int(cfg.get("mismatch_penalty", 4))
        GAP_OPEN_PENALTY = int(cfg.get("gap_open_penalty", 7))
        GAP_EXTEND_PENALTY = int(cfg.get("gap_extend_penalty", 4))
        seq_win_size = int(cfg.get("seq_win_size", 5000))
        seq_ovlp_size = int(cfg.get("seq_ovlp_size", 1000))
        threads = int(cfg.get("threads", 4))

        START_TIME: float = time.time()

        input_path = Path(cfg["input"])
        if not input_path.exists():
            raise FileNotFoundError(cfg["input"])

        out_dir = Path(cfg["prefix"]).parent
        if str(out_dir):
            out_dir.mkdir(parents=True, exist_ok=True)

        sequences = _stream_fasta_records(input_path)
        logger.info(f"Finished reading fasta file: {cfg['input']} ({len(sequences)} sequences)")
        if not sequences:
            raise ValueError(f"Input FASTA contains no sequences: {cfg['input']}")

        max_seq_len = max(len(seq) for _, seq in sequences)
        logger.info(f"Whether to align reverse strand: {cfg.get('reverse', False)}")
        if max_seq_len > 5000 and not cfg.get("reverse", False):
            logger.warning(
                f"The maximum length of input sequences is {max_seq_len}. "
                "If you want to detect potential inversions, please add '--reverse' parameter."
            )

        motif_arg = cfg.get("motif", "base")
        if motif_arg == "base":
            db_path = Path(str(files("vampire.resources").joinpath("refMotif.fa")))
            ref_motifs = _stream_fasta_records(db_path)
        elif motif_arg:
            db_path = Path(motif_arg)
            if not db_path.exists():
                raise FileNotFoundError(motif_arg)
            ref_motifs = _stream_fasta_records(db_path)
        else:
            ref_motifs = []
        logger.info(f"Finished loading reference motif set ({len(ref_motifs)} motifs)")

        raw_lmin = int(cfg.get("lmin", -1))
        raw_lmax = int(cfg.get("lmax", -1))
        lmin = None if raw_lmin < 0 else raw_lmin
        lmax = None if raw_lmax < 0 else raw_lmax

        req_ksize = int(cfg.get("ksize", 9))
        auto_mode = not bool(cfg.get("no_auto", False))
        res = _core_anno_sequences(
            sequences=sequences,
            ref_motifs=ref_motifs,
            ksize=req_ksize,
            motifnum=int(cfg.get("motifnum", 100)),
            kratio=float(cfg.get("kratio", 0.0)),
            kmin=int(cfg.get("kmin", 1)),
            lmin=lmin,
            lmax=lmax,
            seq_win_size=seq_win_size,
            seq_ovlp_size=seq_ovlp_size,
            auto=auto_mode,
            no_denovo=bool(cfg.get("no_denovo", False)),
            force=bool(cfg.get("force", False)),
            reverse=bool(cfg.get("reverse", False)),
            annotation_min_similarity=float(cfg.get("annotation_min_similarity", 0.6)),
            finding_min_similarity=float(cfg.get("finding_min_similarity", 0.5)),
            match_score=MATCH_SCORE,
            mismatch_penalty=MISMATCH_PENALTY,
            gap_open_penalty=GAP_OPEN_PENALTY,
            gap_extend_penalty=GAP_EXTEND_PENALTY,
            threads=threads,
            gpu=bool(cfg.get("gpu", False)),
            gpu_strict=bool(cfg.get("gpu_strict", False)),
        )
        if auto_mode and req_ksize != 9 and res.auto_ksize != req_ksize:
            logger.info(
                f"Auto mode selected ksize={res.auto_ksize} (requested -k {req_ksize}; "
                "pass --no-auto to force the specified ksize)"
            )
        logger.info(f"Effective ksize: {res.auto_ksize}")

        motif_df = pl.DataFrame(
            {
                "id": [m.id for m in res.motifs],
                "motif": [m.motif for m in res.motifs],
                "copyNumber": [m.copy_number for m in res.motifs],
                "label": [m.label for m in res.motifs],
            },
            schema={
                "id": pl.Int64,
                "motif": pl.Utf8,
                "copyNumber": pl.Float64,
                "label": pl.Utf8,
            },
        )
        motif_df.write_csv(f"{cfg['prefix']}.motif.tsv", separator="\t", null_value=".")
        logger.info(f"Wrote {cfg['prefix']}.motif.tsv")

        dist_df = pl.DataFrame(
            {
                "target": [d.target for d in res.distances],
                "query": [d.query for d in res.distances],
                "distance": [d.distance for d in res.distances],
                "is_rc": [d.is_rc for d in res.distances],
            },
            schema={
                "target": pl.Int64,
                "query": pl.Int64,
                "distance": pl.Int64,
                "is_rc": pl.Boolean,
            },
        )
        dist_df.write_csv(f"{cfg['prefix']}.distance.tsv", separator="\t", null_value=".")
        logger.info(f"Wrote {cfg['prefix']}.distance.tsv")

        anno_df = pl.DataFrame(
            {
                "chrom": [r.chrom for r in res.annotations],
                "length": [r.length for r in res.annotations],
                "start": [r.start for r in res.annotations],
                "end": [r.end for r in res.annotations],
                "motif": [None if r.motif == "." else r.motif for r in res.annotations],
                "orientation": [None if r.orientation == "." else r.orientation for r in res.annotations],
                "sequence": [r.sequence for r in res.annotations],
                "score": [r.score for r in res.annotations],
                "cigar": [r.cigar for r in res.annotations],
            },
            schema={
                "chrom": pl.Utf8,
                "length": pl.Int64,
                "start": pl.Int64,
                "end": pl.Int64,
                "motif": pl.Utf8,
                "orientation": pl.Utf8,
                "sequence": pl.Utf8,
                "score": pl.Int64,
                "cigar": pl.Utf8,
            },
        )
        anno_df.write_csv(f"{cfg['prefix']}.annotation.tsv", separator="\t", null_value=".")
        logger.info(f"Wrote {cfg['prefix']}.annotation.tsv")

        concise_df = pl.DataFrame(
            {
                "chrom": [c.chrom for c in res.concise],
                "length": [c.length for c in res.concise],
                "start": [c.start for c in res.concise],
                "end": [c.end for c in res.concise],
                "motif": [None if c.motif == "." else c.motif for c in res.concise],
                "orientation": [None if c.orientation == "." else c.orientation for c in res.concise],
                "copyNumber": [c.copy_number for c in res.concise],
                "score": [c.score for c in res.concise],
                "cigar": [c.cigar for c in res.concise],
            },
            schema={
                "chrom": pl.Utf8,
                "length": pl.Int64,
                "start": pl.Int64,
                "end": pl.Int64,
                "motif": pl.Utf8,
                "orientation": pl.Utf8,
                "copyNumber": pl.Float64,
                "score": pl.Int64,
                "cigar": pl.Utf8,
            },
        )
        concise_df_low = concise_df.filter(pl.col("score") <= 0)
        if concise_df_low.shape[0] > 0:
            logger.warning(
                f"{concise_df_low.shape[0]} sequences have non-positive total scores."
            )
        concise_df.write_csv(f"{cfg['prefix']}.concise.tsv", separator="\t", null_value=".")
        logger.info(f"Wrote {cfg['prefix']}.concise.tsv")

        TIME_USED: float = round(time.time() - START_TIME, 2)
        logger.info(f"Time used: {TIME_USED:.2f} seconds")

        is_empty: bool = motif_df.height == 0 or anno_df.filter(pl.col("motif").is_not_null()).height == 0
        adata = None
        if not is_empty and (not cfg.get("skip_h5ad", False) or not cfg.get("skip_report", False)):
            import vampire as vp

            adata = vp.anno.pp.read_anno(f"{cfg['prefix']}.annotation.tsv")
            adata = vp.anno.pp.markdup(adata)
            if not cfg.get("skip_h5ad", False):
                adata.write(f"{cfg['prefix']}.h5ad")
                logger.info(f"Wrote {cfg['prefix']}.h5ad")
        elif is_empty and not cfg.get("skip_h5ad", False):
            logger.warning("No motif is annotated, skip generating h5ad file")

        raw_adata = None
        if cfg.get("use_raw", False):
            if is_empty:
                logger.warning("No motif is annotated, skip generating _raw outputs")
            else:
                raw_anno_df, raw_concise_df, raw_motif_df, raw_dist_df = make_raw(
                    anno_df,
                    concise_df,
                    motif_df,
                    dist_df,
                    match_score=MATCH_SCORE,
                    mismatch_penalty=MISMATCH_PENALTY,
                    gap_open_penalty=GAP_OPEN_PENALTY,
                    gap_extend_penalty=GAP_EXTEND_PENALTY,
                    min_partial_similarity=float(cfg.get("annotation_min_similarity", 0.6)),
                    threads=threads,
                    gpu=bool(cfg.get("gpu", False)),
                    gpu_strict=bool(cfg.get("gpu_strict", False)),
                )
                raw_anno_df.write_csv(f"{cfg['prefix']}_raw.annotation.tsv", separator="\t", null_value=".")
                raw_concise_df.write_csv(f"{cfg['prefix']}_raw.concise.tsv", separator="\t", null_value=".")
                raw_motif_df.write_csv(f"{cfg['prefix']}_raw.motif.tsv", separator="\t", null_value=".")
                raw_dist_df.write_csv(f"{cfg['prefix']}_raw.distance.tsv", separator="\t", null_value=".")
                logger.info(
                    f"Wrote {cfg['prefix']}_raw.annotation.tsv, {cfg['prefix']}_raw.concise.tsv, "
                    f"{cfg['prefix']}_raw.motif.tsv, {cfg['prefix']}_raw.distance.tsv"
                )
                if not cfg.get("skip_h5ad", False) or not cfg.get("skip_report", False):
                    import vampire as vp

                    raw_adata = vp.anno.pp.read_anno(f"{cfg['prefix']}_raw.annotation.tsv")
                    raw_adata = vp.anno.pp.markdup(raw_adata)
                    if not cfg.get("skip_h5ad", False):
                        raw_adata.write(f"{cfg['prefix']}_raw.h5ad")
                        logger.info(f"Wrote {cfg['prefix']}_raw.h5ad")

        if not cfg.get("skip_report", False) and not is_empty:
            from vampire._report_utils import make_report, make_stats

            report_cfg = dict(cfg)
            report_cfg["ksize"] = res.auto_ksize
            report_cfg["time_used"] = TIME_USED
            report_cfg["subcommand"] = "anno"
            if adata is not None:
                report_cfg["_adata"] = adata
            data: dict[str, Any] = make_stats(report_cfg)
            make_report(
                job_dir,
                str(files("vampire.resources").joinpath("anno_web_summary_template.html")),
                data,
            )
            web_summary_dst = f"{cfg['prefix']}.web_summary.html"
            shutil.copy2(f"{job_dir}/web_summary.html", web_summary_dst)
            logger.info(f"Generated web summary: {web_summary_dst}")

            if cfg.get("use_raw", False) and raw_adata is not None:
                raw_report_cfg = dict(report_cfg)
                raw_report_cfg["prefix"] = f"{cfg['prefix']}_raw"
                raw_report_cfg["_adata"] = raw_adata
                raw_data: dict[str, Any] = make_stats(raw_report_cfg)
                make_report(
                    job_dir,
                    str(files("vampire.resources").joinpath("anno_web_summary_template.html")),
                    raw_data,
                )
                raw_web_dst = f"{cfg['prefix']}_raw.web_summary.html"
                shutil.copy2(f"{job_dir}/web_summary.html", raw_web_dst)
                logger.info(f"Generated raw web summary: {raw_web_dst}")

        logger.info("Bye.")
    finally:
        if file_handler is not None:
            vampire_logger.removeHandler(file_handler)
            file_handler.close()
        out_log = Path(f"{cfg['prefix']}.log")
        if log_path.exists() and out_log.parent.exists():
            shutil.copy2(log_path, out_log)
