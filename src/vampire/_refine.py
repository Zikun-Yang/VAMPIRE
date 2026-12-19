"""Refine TR annotations produced by ``vampire anno`` via an action file.

The action file is a two-column TSV (no header): ``source`` and ``action``.
``source`` is a comma-separated list of motif ids with an optional strand
suffix (``+``/``-``; omit to match both strands), e.g.::

    1,0     REPLACE
    2+      DELETE
    3,4     MERGE

Actions:
    - REPLACE : reassign all copies of the first motif to the second motif
    - DELETE  : remove the motif(s); affected copies are reassigned to the most
                similar remaining (motif, strand), or marked unannotated (``"."``)
    - MERGE   : reassign all copies of the source motifs to the single source
                motif with the lowest total cyclic edit distance

A copy is reassigned only when its alignment similarity
``matches / (matches + mismatches + insertions + deletions) + 1e-9 >= annotation_min_similarity``
— matching ``vampire anno`` exactly without IEEE-754 truncation drift. Rejected
copies are converted to unannotated gap rows (``motif="."``, ``orientation="."``,
``score=0``, ``cigar="{len}N"``) rather than deleted, preserving exact sequence
reconstruction and contiguous coordinates.

Motif ids in the output files are re-numbered to contiguous 0..n-1
(ordered by descending copyNumber), and ``distance.tsv`` is recomputed using
Rust's canonical cyclic distance engine.
"""

import logging
import multiprocessing
from pathlib import Path
from typing import Any

import edlib
import pandas as pd

from vampire._core import compute_motif_distances, cyclic_edit_distance
from vampire._report_utils import get_copy_number
from vampire._utils import rc

logger = logging.getLogger(__name__)

Pool = multiprocessing.get_context("spawn").Pool

# alignment scoring used to recompute the score of reassigned copies
# (identical to the defaults of `vampire anno`)
MATCH_SCORE = 2
MISMATCH_PENALTY = 4
GAP_OPEN_PENALTY = 7
GAP_EXTEND_PENALTY = 4

NAN_VALUES = ["."]  # unannotated rows are written as "." by vampire anno


def parse_string(s: str) -> list[list[str | None]]:
    """Parse a source field like ``'1,0'``, ``'2+'`` or ``'1,3-'`` into [id, dir] pairs."""
    sources = []
    for source in s.split(","):
        source = source.strip()
        if source.endswith("+") or source.endswith("-"):
            sources.append([source[:-1], source[-1]])
        else:
            sources.append([source, None])
    return sources


def _expand_strand_keys(motif_id: str, direction: str | None) -> list[str]:
    return [f"{motif_id}+", f"{motif_id}-"] if direction is None else [f"{motif_id}{direction}"]


def parse_and_validate_actions(action_df: pd.DataFrame) -> list[tuple[list, str]]:
    """Parse the action file and reject conflicting/duplicate modifications.

    Multiple ``REPLACE`` actions may share the same destination motif (e.g.,
    ``1,0 REPLACE`` and ``2,0 REPLACE``), provided the destination is not also
    modified or deleted by another action.
    """
    actions = []
    for _, row in action_df.iterrows():
        sources = parse_string(str(row["source"]))
        action = str(row["action"]).strip().upper()
        if action not in ("MERGE", "DELETE", "REPLACE"):
            raise ValueError(f"invalid action: {action!r} (expected MERGE/DELETE/REPLACE)")
        if action == "REPLACE" and len(sources) != 2:
            raise ValueError(f"REPLACE requires exactly 2 source motifs, got: {row['source']!r}")
        if action == "MERGE" and len(sources) < 2:
            raise ValueError(f"MERGE requires at least 2 source motifs, got: {row['source']!r}")
        for s, _ in sources:
            try:
                int(s)
            except ValueError as exc:
                raise ValueError(
                    f"invalid motif id {s!r} in action {action}: expected an integer id"
                ) from exc
        actions.append((sources, action))

    # conflict check:
    # - a single (motif_id, strand) may not be modified/deleted by multiple actions
    # - a motif used as a REPLACE target may not be modified/deleted by another action
    modified: set[str] = set()
    targets: set[str] = set()
    for sources, action in actions:
        if action == "REPLACE":
            (old_s, old_d), (new_s, new_d) = sources
            if int(old_s) == int(new_s) and old_d == new_d:
                raise ValueError(f"REPLACE source and target cannot be identical: {sources}")
            old_keys = _expand_strand_keys(old_s, old_d)
            new_keys = _expand_strand_keys(new_s, new_d)
            for name in old_keys:
                if name in modified or name in targets:
                    raise ValueError(f"Single objective {name} corresponds to multiple actions.")
                modified.add(name)
            for name in new_keys:
                if name in modified:
                    raise ValueError(f"Single objective {name} corresponds to multiple actions.")
                targets.add(name)
        else:
            for s, d in sources:
                for name in _expand_strand_keys(s, d):
                    if name in modified or name in targets:
                        raise ValueError(f"Single objective {name} corresponds to multiple actions.")
                    modified.add(name)

    return actions


def best_rotation_distance(target: str, ref: str) -> tuple[int, str]:
    """Minimum global cyclic NW edit distance between ``target`` and any rotation of ``ref``.

    Uses Rust's ``cyclic_edit_distance`` (rotation-invariant for arbitrary motif lengths).
    Returns ``(distance, best_rotation)``.
    """
    if not ref:
        return len(target), ref
    dist, shift = cyclic_edit_distance(ref, target)
    best_rot = ref[shift:] + ref[:shift]
    return int(dist), best_rot


def compute_edit_distance(str1: str, str2: str) -> int:
    """Rotation-aware global cyclic edit distance."""
    return best_rotation_distance(str1, str2)[0]


def _format_hw_partial_cigar(target: str, motif_oriented: str) -> tuple[int, str]:
    """Align a partial copy against ``motif_oriented`` with ``H`` hard-clips and trailing ``'|'``."""
    mlen = len(motif_oriented)
    single = edlib.align(target, motif_oriented, mode="HW", task="path")
    doubled = edlib.align(target, motif_oriented + motif_oriented, mode="HW", task="path")
    if int(single["editDistance"]) <= int(doubled["editDistance"]):
        t_s, t_e = single["locations"][0]
        non_i = t_e - t_s + 1
        if t_s == 0 and non_i == mlen:
            return int(single["editDistance"]), single["cigar"] + "/"
        lead_h = t_s
        trail_h = max(0, mlen - (t_e + 1))
        prefix_h = f"{lead_h}H" if lead_h > 0 else ""
        suffix_h = f"{trail_h}H" if trail_h > 0 else ""
        return int(single["editDistance"]), f"{prefix_h}{single['cigar']}{suffix_h}|"
    return int(doubled["editDistance"]), f"{doubled['cigar']}|"


def cigar_on_rotation(target: str, rotation: str, *, is_partial: bool = False) -> str:
    """Align ``target`` against ``rotation`` in anno CIGAR convention.

    Full copies use global NW alignment with a trailing ``'/'``. Partial copies
    (boundary copies whose original CIGAR lacked ``'/'``) use infix HW alignment
    with explicit ``H`` hard-clipped unaligned motif bases and a trailing ``'|'``.
    """
    if is_partial and len(target) < len(rotation):
        return _format_hw_partial_cigar(target, rotation)[1]
    alignment = edlib.align(target, rotation, mode="NW", task="path")
    return alignment["cigar"] + "/"


def get_cigar(str1: str, str2: str) -> str:
    """NW cigar of ``str1`` vs the best rotation of ``str2`` (anno convention)."""
    _, rotation = best_rotation_distance(str1, str2)
    return cigar_on_rotation(str1, rotation)


def _cigar_counts(cigar: str) -> tuple[int, int, int, int]:
    """Return ``(matches, mismatches, ins_bases, del_bases)`` from a CIGAR string."""
    matches = mismatches = ins = dels = 0
    num = ""
    for ch in cigar:
        if ch.isdigit():
            num += ch
            continue
        if ch in ("/", "|"):
            continue
        n = int(num) if num else 0
        num = ""
        if ch == "=":
            matches += n
        elif ch == "X":
            mismatches += n
        elif ch == "I":
            ins += n
        elif ch == "D":
            dels += n
        elif ch in ("N", "H"):
            pass
        else:
            raise ValueError(f"unrecognized cigar op: {ch!r}")
    return matches, mismatches, ins, dels


def cigar_similarity(cigar: str) -> float:
    """Alignment similarity ``matches / align_len``, matching ``vampire anno``."""
    matches, mismatches, ins, dels = _cigar_counts(cigar)
    align_len = matches + mismatches + ins + dels
    if align_len == 0:
        return 0.0
    return matches / align_len


def _passes_similarity(cigar: str, min_similarity: float) -> bool:
    """Exact similarity check matching ``anno.rs`` (no IEEE-754 truncation drift)."""
    return cigar_similarity(cigar) + 1e-9 >= min_similarity


def score_from_cigar(cigar: str) -> int:
    """Recompute the alignment score from a cigar string (anno scoring scheme)."""
    score = 0
    num = ""
    for ch in cigar:
        if ch.isdigit():
            num += ch
            continue
        if ch in ("/", "|"):
            continue
        n = int(num)
        num = ""
        if ch == "=":
            score += MATCH_SCORE * n
        elif ch == "X":
            score -= MISMATCH_PENALTY * n
        elif ch in ("I", "D"):
            score -= GAP_OPEN_PENALTY + GAP_EXTEND_PENALTY * (n - 1)
        elif ch in ("N", "H"):
            pass
        else:
            raise ValueError(f"unrecognized cigar op: {ch!r}")
    return score


def _align_one_strand(target: str, motif_oriented: str, is_partial: bool) -> tuple[int, str]:
    """Align ``target`` to one oriented motif; return ``(edit_distance, cigar)``."""
    if is_partial and len(target) < len(motif_oriented):
        return _format_hw_partial_cigar(target, motif_oriented)
    distance, rotation = best_rotation_distance(target, motif_oriented)
    cigar = cigar_on_rotation(target, rotation, is_partial=False)
    return distance, cigar


def _best_strand_alignment(
    target: str,
    motif: str,
    direction: str | None,
    *,
    is_partial: bool = False,
    orig_dir: str | None = None,
) -> tuple[str, int, str]:
    """Best strand + rotation alignment of ``target`` against ``motif``.

    Returns ``(direction, distance, cigar)``. On exact distance ties (e.g.
    palindromic motifs), preserves ``orig_dir`` if provided instead of flipping
    strand arbitrarily.
    """
    if direction == "+":
        distance, cigar = _align_one_strand(target, motif, is_partial)
        return "+", distance, cigar
    if direction == "-":
        distance, cigar = _align_one_strand(target, rc(motif), is_partial)
        return "-", distance, cigar
    if direction is None:
        plus_distance, plus_cigar = _align_one_strand(target, motif, is_partial)
        minus_distance, minus_cigar = _align_one_strand(target, rc(motif), is_partial)
        if plus_distance < minus_distance:
            return "+", plus_distance, plus_cigar
        if minus_distance < plus_distance:
            return "-", minus_distance, minus_cigar
        if orig_dir == "-":
            return "-", minus_distance, minus_cigar
        return "+", plus_distance, plus_cigar
    raise ValueError(f"unrecognized direction: {direction!r}")


class _AlignmentPool:
    """One worker pool per action, reused only when the batch is large enough."""

    def __init__(self, threads: int):
        self.threads = threads
        self._pool = None

    def map(self, func, tasks):
        if not tasks:
            return []
        if self.threads > 1 and len(tasks) > 1:
            if self._pool is None:
                self._pool = Pool(processes=self.threads)
            return list(self._pool.imap(func, tasks))
        return [func(t) for t in tasks]

    def close(self) -> None:
        if self._pool is not None:
            self._pool.close()
            self._pool.join()
            self._pool = None

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()


def _assign_copy(annotation: pd.DataFrame, index: int, new_id: int, new_dir: str, cigar: str) -> None:
    """Write the reassignment of one copy (motif id, strand, cigar, score) into annotation."""
    annotation.loc[index, "motif"] = new_id
    annotation.loc[index, "orientation"] = new_dir
    annotation.loc[index, "cigar"] = cigar
    annotation.loc[index, "score"] = score_from_cigar(cigar)


def _mark_unannotated(annotation: pd.DataFrame, index: int) -> None:
    """Convert a rejected/deleted copy into an unannotated '.' gap row."""
    seq = str(annotation.at[index, "sequence"])
    annotation.loc[index, "motif"] = pd.NA
    annotation.loc[index, "orientation"] = "."
    annotation.loc[index, "score"] = 0
    annotation.loc[index, "cigar"] = f"{len(seq)}N"


def _row_is_partial(annotation: pd.DataFrame, idx: int) -> bool:
    cigar = annotation.at[idx, "cigar"]
    if pd.isna(cigar):
        return False
    return not str(cigar).endswith("/")


def _align_task(task: tuple) -> tuple:
    """Align one copy against a candidate motif."""
    index, target, motif, direction, is_partial, orig_dir = task
    out_dir, distance, cigar = _best_strand_alignment(
        target, motif, direction, is_partial=is_partial, orig_dir=orig_dir
    )
    return index, out_dir, distance, cigar


def _affected_indexes(annotation: pd.DataFrame, sources: list) -> list[int]:
    """Rows annotated as one of ``sources``, honouring an explicit strand."""
    index_list: list[int] = []
    for source, direction in sources:
        mask = annotation["motif"] == int(source)
        if direction is not None:
            mask &= annotation["orientation"] == direction
        index_list.extend(annotation[mask].index.tolist())
    return sorted(set(index_list))


def merge(
    annotation: pd.DataFrame,
    sources: list,
    id2motif: dict,
    min_similarity: float,
    threads: int,
    retired_pairs: set[tuple[int, str]] | None = None,
) -> pd.DataFrame:
    """Reassign copies of all source motifs to the single best source motif.

    Copies that already belong to the winning motif (on a compatible strand)
    keep their existing alignment and CIGAR untouched so valid boundary partial
    copies are never degraded.
    """
    index_list = _affected_indexes(annotation, sources)
    if not index_list:
        return annotation

    best_total = None
    best_results = None
    best_id = None
    best_dir_spec = None
    with _AlignmentPool(threads) as pool:
        for source, direction in sources:
            source_id = int(source)
            motif_seq = id2motif[source_id]
            tasks = [
                (
                    idx,
                    annotation.at[idx, "sequence"],
                    motif_seq,
                    direction,
                    _row_is_partial(annotation, idx),
                    annotation.at[idx, "orientation"],
                )
                for idx in index_list
            ]
            results = pool.map(_align_task, tasks)
            total_distance = sum(r[2] for r in results)
            if best_total is None or total_distance < best_total:
                best_total = total_distance
                best_results = results
                best_id = source_id
                best_dir_spec = direction

    unannotated = 0
    for index, direction, _distance, cigar in best_results:
        cur_id = annotation.at[index, "motif"]
        cur_dir = annotation.at[index, "orientation"]
        # Preserve already-aligned copies of the winning motif untouched
        if pd.notna(cur_id) and int(cur_id) == best_id and (
            best_dir_spec is None or cur_dir == best_dir_spec
        ):
            continue
        if _passes_similarity(cigar, min_similarity):
            _assign_copy(annotation, index, best_id, direction, cigar)
        else:
            _mark_unannotated(annotation, index)
            unannotated += 1
    if unannotated:
        logger.info(
            f"merge: marked {unannotated} copies below min_similarity={min_similarity} as unannotated ('.')"
        )

    if retired_pairs is not None:
        for source, direction in sources:
            sid = int(source)
            if sid == best_id and direction == best_dir_spec:
                continue
            if direction is None:
                if sid != best_id:
                    retired_pairs.add((sid, "+"))
                    retired_pairs.add((sid, "-"))
            else:
                if not (sid == best_id and best_dir_spec in (None, direction)):
                    retired_pairs.add((sid, direction))
    return annotation


def _delete_task(task: tuple) -> tuple:
    """Align one copy against one candidate (motif_id, allowed_direction)."""
    index, target, alt_id, alt_seq, allowed_dir, is_partial, orig_dir = task
    direction, distance, cigar = _best_strand_alignment(
        target, alt_seq, allowed_dir, is_partial=is_partial, orig_dir=orig_dir
    )
    return index, alt_id, direction, distance, cigar


def delete(
    annotation: pd.DataFrame,
    sources: list,
    id2motif: dict,
    min_similarity: float,
    threads: int,
    retired_pairs: set[tuple[int, str]] | None = None,
) -> pd.DataFrame:
    """Delete motif(s) (or specific strands); reassign copies to closest remaining target."""
    newly_deleted: set[tuple[int, str]] = set()
    for s, d in sources:
        sid = int(s)
        if d is None:
            newly_deleted.add((sid, "+"))
            newly_deleted.add((sid, "-"))
        else:
            newly_deleted.add((sid, d))

    excluded = (retired_pairs or set()) | newly_deleted
    if retired_pairs is not None:
        retired_pairs |= newly_deleted

    index_list = _affected_indexes(annotation, sources)
    if not index_list:
        logger.info("delete: no annotated copies reference the deleted motif(s)")
        return annotation

    # Build remaining allowed (motif_id, allowed_direction) targets
    remaining_targets: list[tuple[int, str | None]] = []
    for mid in id2motif:
        plus_ok = (mid, "+") not in excluded
        minus_ok = (mid, "-") not in excluded
        if plus_ok and minus_ok:
            remaining_targets.append((mid, None))
        elif plus_ok:
            remaining_targets.append((mid, "+"))
        elif minus_ok:
            remaining_targets.append((mid, "-"))

    if not remaining_targets:
        raise ValueError("DELETE would remove all motifs; nothing left to reassign to")

    tasks = []
    for idx in index_list:
        target = annotation.at[idx, "sequence"]
        is_partial = _row_is_partial(annotation, idx)
        orig_dir = annotation.at[idx, "orientation"]
        for alt_id, allowed_dir in remaining_targets:
            tasks.append((idx, target, alt_id, id2motif[alt_id], allowed_dir, is_partial, orig_dir))

    with _AlignmentPool(threads) as pool:
        results = pool.map(_delete_task, tasks)

    # per row, keep the closest alternative passing the similarity threshold
    best: dict[int, tuple] = {}
    for index, alt_id, direction, distance, cigar in results:
        if not _passes_similarity(cigar, min_similarity):
            continue
        sim = cigar_similarity(cigar)
        cand_key = (distance, -sim, alt_id)
        if index not in best or cand_key < best[index][0]:
            best[index] = (cand_key, alt_id, direction, cigar)

    unannotated = 0
    for idx in index_list:
        if idx in best:
            _, alt_id, direction, cigar = best[idx]
            _assign_copy(annotation, idx, alt_id, direction, cigar)
        else:
            _mark_unannotated(annotation, idx)
            unannotated += 1
    if unannotated:
        logger.info(
            f"delete: marked {unannotated} copies below min_similarity={min_similarity} as unannotated ('.')"
        )

    return annotation


def replace(
    annotation: pd.DataFrame,
    sources: list,
    id2motif: dict,
    min_similarity: float,
    threads: int,
    retired_pairs: set[tuple[int, str]] | None = None,
) -> pd.DataFrame:
    """Reassign all copies of the old motif to the new motif."""
    (old, old_dir), (new, new_dir) = sources
    old_id, new_id = int(old), int(new)
    new_motif = id2motif[new_id]

    if retired_pairs is not None:
        if old_dir is None:
            retired_pairs.add((old_id, "+"))
            retired_pairs.add((old_id, "-"))
        else:
            retired_pairs.add((old_id, old_dir))

    index_list = _affected_indexes(annotation, [[old, old_dir]])
    if not index_list:
        return annotation

    tasks = [
        (
            idx,
            annotation.at[idx, "sequence"],
            new_motif,
            new_dir,
            _row_is_partial(annotation, idx),
            annotation.at[idx, "orientation"],
        )
        for idx in index_list
    ]
    with _AlignmentPool(threads) as pool:
        results = pool.map(_align_task, tasks)

    unannotated = 0
    for index, direction, _distance, cigar in results:
        if _passes_similarity(cigar, min_similarity):
            _assign_copy(annotation, index, new_id, direction, cigar)
        else:
            _mark_unannotated(annotation, index)
            unannotated += 1
    if unannotated:
        logger.info(
            f"replace: marked {unannotated} copies below min_similarity={min_similarity} as unannotated ('.')"
        )

    return annotation


def prune_stale_motifs(annotation: pd.DataFrame, motif: pd.DataFrame, id2motif: dict) -> pd.DataFrame:
    """Drop ids that no longer annotate any copy from ``id2motif`` and ``motif``."""
    active = {int(m) for m in annotation["motif"].dropna().unique()}
    for motif_id in list(id2motif):
        if motif_id not in active:
            del id2motif[motif_id]
    return motif[motif["id"].astype(int).isin(active)].reset_index(drop=True)


def _write_outputs(
    out: str,
    annotation: pd.DataFrame,
    motif: pd.DataFrame,
    threads: int = 1,
) -> None:
    """Write annotation/concise/motif/distance files in the exact ``vampire anno`` format.

    - Preserves unannotated ``"."`` gap rows in ``annotation.tsv`` and ``concise.tsv``.
    - Uses exact unrounded per-copy copyNumbers when summing, rounding totals to 1 decimal
      to match ``vampire anno`` and prevent cumulative rounding drift vs ``adata.X``.
    - Re-numbers active motif ids to contiguous ``0..n-1`` ordered by descending copyNumber.
    - Recomputes canonical ``distance.tsv`` (``target <= query``) via Rust ``compute_motif_distances``.
    """
    id2motif = annotation.attrs["id2motif"]

    annotation = annotation.sort_values(["chrom", "start"]).reset_index(drop=True)

    # exact per-copy copyNumber (0.0 for unannotated '.' rows)
    def _row_cn(r) -> float:
        if pd.isna(r["motif"]):
            return 0.0
        return float(get_copy_number(r["cigar"], len(id2motif[int(r["motif"])]), digits=None))

    copy_number = annotation.apply(_row_cn, axis=1)
    annotation = annotation.assign(copyNumber=copy_number)

    # re-number active motif ids by descending total copyNumber (ties: original id order)
    annotated_rows = annotation[annotation["motif"].notna()]
    raw_counts = annotated_rows.groupby("motif")["copyNumber"].sum()
    raw_counts.index = raw_counts.index.astype(int)
    rounded_counts = raw_counts.round(1)
    ranked = rounded_counts.reset_index().sort_values(
        ["copyNumber", "motif"], ascending=[False, True]
    )
    old2new = {int(old): new for new, old in enumerate(ranked["motif"])}
    annotation["motif"] = annotation["motif"].map(old2new).astype("Int64")

    # annotation.tsv (unannotated rows written with '.')
    anno_out = annotation[
        ["chrom", "length", "start", "end", "motif", "orientation", "sequence", "score", "cigar"]
    ]
    anno_out.to_csv(f"{out}.annotation.tsv", sep="\t", index=False, na_rep=".")
    logger.info(f"Wrote {out}.annotation.tsv")

    # concise.tsv (same convention as anno.rs: motif/orientation list annotated copies only;
    # start/end/cigar cover the entire sequence span including unannotated N gaps)
    concise_rows = []
    for chrom, grp in annotation.groupby("chrom", sort=False):
        ann_grp = grp[grp["motif"].notna()]
        motif_str = (
            ",".join(ann_grp["motif"].astype(int).astype(str).tolist())
            if not ann_grp.empty
            else "."
        )
        orient_str = (
            ",".join(ann_grp["orientation"].astype(str).tolist())
            if not ann_grp.empty
            else "."
        )
        cigars = grp["cigar"].astype(str).tolist()
        joined_cigar_parts: list[str] = []
        for c_idx, c_str in enumerate(cigars):
            joined_cigar_parts.append(c_str)
            if (
                c_idx + 1 < len(cigars)
                and c_str
                and not c_str.endswith("/")
                and not c_str.endswith("|")
                and "N" not in c_str
            ):
                joined_cigar_parts.append("|")
        concise_rows.append(
            {
                "chrom": chrom,
                "length": grp["length"].iloc[0],
                "start": int(grp["start"].min()),
                "end": int(grp["end"].max()),
                "motif": motif_str,
                "orientation": orient_str,
                "copyNumber": round(float(grp["copyNumber"].sum()), 1),
                "score": int(grp["score"].sum()),
                "cigar": "".join(joined_cigar_parts),
            }
        )
    concise = pd.DataFrame(
        concise_rows,
        columns=["chrom", "length", "start", "end", "motif", "orientation", "copyNumber", "score", "cigar"],
    )
    concise.to_csv(f"{out}.concise.tsv", sep="\t", index=False, na_rep=".")
    logger.info(f"Wrote {out}.concise.tsv")

    # motif.tsv: recompute copyNumber, drop motifs without copies, re-number ids
    motif_out = motif[motif["id"].astype(int).isin(old2new)].copy()
    motif_out["copyNumber"] = motif_out["id"].astype(int).map(rounded_counts)
    motif_out["id"] = motif_out["id"].astype(int).map(old2new)
    motif_out = motif_out.sort_values("id", ascending=True).reset_index(drop=True)
    motif_out = motif_out[["id", "motif", "copyNumber", "label"]]
    motif_out.to_csv(f"{out}.motif.tsv", sep="\t", index=False, na_rep=".")
    logger.info(f"Wrote {out}.motif.tsv")

    # distance.tsv: recompute canonical (target <= query) pairwise cyclic distances via Rust
    motif_pairs = list(zip(motif_out["motif"].tolist(), motif_out["copyNumber"].astype(float).tolist()))
    rust_dists = compute_motif_distances(motif_pairs, threads=threads)
    dist = pd.DataFrame(
        [
            {
                "target": d.target,
                "query": d.query,
                "distance": d.distance,
                "is_rc": d.is_rc,
            }
            for d in rust_dists
        ],
        columns=["target", "query", "distance", "is_rc"],
    )
    dist.to_csv(f"{out}.distance.tsv", sep="\t", index=False)
    logger.info(f"Wrote {out}.distance.tsv")


def run_refine(cfg: dict[str, Any]) -> None:
    prefix: str = cfg["prefix"]
    out: str = cfg.get("out") or f"{prefix}.revised"
    threads: int = int(cfg.get("threads", 8))
    min_similarity: float = float(cfg.get("annotation_min_similarity", 0.6))

    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}")
    if not (0.0 <= min_similarity <= 1.0):
        raise ValueError(f"--annotation-min-similarity must be in [0.0, 1.0], got {min_similarity}")

    action_path = Path(cfg["action"])
    if not action_path.exists():
        raise FileNotFoundError(f"Action file not found: {action_path}")
    for suffix in (".annotation.tsv", ".motif.tsv", ".distance.tsv"):
        p = Path(f"{prefix}{suffix}")
        if not p.exists():
            raise FileNotFoundError(f"Required input file not found: {p}")

    out_parent = Path(out).parent
    if str(out_parent):
        out_parent.mkdir(parents=True, exist_ok=True)

    # parse and check action file
    if action_path.stat().st_size == 0:
        actions: list[tuple[list, str]] = []
    else:
        action_df = pd.read_table(cfg["action"], sep="\t", header=None, names=["source", "action"])
        actions = parse_and_validate_actions(action_df)

    annotation = pd.read_table(f"{prefix}.annotation.tsv", sep="\t", header=0, na_values=NAN_VALUES)
    motif = pd.read_table(f"{prefix}.motif.tsv", sep="\t", header=0, na_values=NAN_VALUES)
    motif = motif.dropna(subset=["id", "motif"]).reset_index(drop=True)

    # preserve unannotated ('.') rows; normalize orientation/score/cigar on them
    annotation["motif"] = annotation["motif"].astype("Int64")
    unann_mask = annotation["motif"].isna()
    if unann_mask.any():
        annotation.loc[unann_mask, "orientation"] = "."
        annotation.loc[unann_mask, "score"] = 0
        nan_cigar = unann_mask & annotation["cigar"].isna()
        if nan_cigar.any():
            annotation.loc[nan_cigar, "cigar"] = (
                annotation.loc[nan_cigar, "sequence"].fillna("").astype(str).str.len().astype(str) + "N"
            )
        annotation["score"] = annotation["score"].fillna(0).astype(int)
    else:
        annotation["score"] = annotation["score"].astype(int)

    id2motif = {int(row["id"]): row["motif"] for _, row in motif.iterrows()}
    annotation.attrs["id2motif"] = id2motif
    annotation.attrs["prefix"] = prefix

    # validate that all referenced motif ids exist
    for sources, action in actions:
        for source, _ in sources:
            if int(source) not in id2motif:
                raise ValueError(
                    f"action {action} references motif id {source}, which is not in {prefix}.motif.tsv"
                )

    # revise annotation file; track retired (motif_id, strand) pairs without
    # prematurely pruning ids that later actions still reference as targets
    retired_pairs: set[tuple[int, str]] = set()
    for sources, action in actions:
        if action == "MERGE":
            logger.info(f"merging: {sources}")
            annotation = merge(
                annotation, sources, id2motif, min_similarity, threads, retired_pairs=retired_pairs
            )
        elif action == "DELETE":
            logger.info(f"deleting: {sources}")
            annotation = delete(
                annotation, sources, id2motif, min_similarity, threads, retired_pairs=retired_pairs
            )
        elif action == "REPLACE":
            logger.info(f"replacing: {sources}")
            annotation = replace(
                annotation, sources, id2motif, min_similarity, threads, retired_pairs=retired_pairs
            )

        annotation.attrs["id2motif"] = id2motif
        annotation.attrs["prefix"] = prefix

    if annotation["motif"].notna().sum() == 0:
        raise ValueError(
            "refine removed every annotated copy; loosen --annotation-min-similarity "
            "or review the action file"
        )

    motif = prune_stale_motifs(annotation, motif, id2motif)
    annotation.attrs["id2motif"] = id2motif
    _write_outputs(out, annotation, motif, threads=threads)

    # regenerate h5ad
    if not cfg.get("skip_h5ad", False):
        import vampire as vp

        adata = vp.anno.pp.read_anno(f"{out}.annotation.tsv")
        adata = vp.anno.pp.markdup(adata)
        adata.write(f"{out}.h5ad")
        logger.info(f"Wrote {out}.h5ad")
