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
                similar remaining motif, or dropped
    - MERGE   : reassign all copies of the source motifs to the single source
                motif with the lowest total edit distance

A copy is only reassigned when its (rotation-aware, NW) edit distance to the
target motif is at most ``int(len(target_motif) * (1 - annotation_min_similarity))``
— the same convention as ``vampire anno --annotation-min-similarity``;
otherwise the copy is dropped from the annotation. The distance and the cigar
are produced by the same alignment, so a copy is never kept with a cigar that
disagrees with the threshold that accepted it.

Motif ids in the output files are re-numbered to contiguous 0..n-1
(ordered by descending copyNumber), following the `vampire anno` convention.

Input files (produced by `vampire anno`):
    - <prefix>.annotation.tsv : chrom, length, start, end, motif(id), orientation, sequence, score, cigar
    - <prefix>.motif.tsv      : id, motif, copyNumber, label
    - <prefix>.distance.tsv   : target, query, distance, is_rc

Output files (same formats as `vampire anno`):
    - <out>.annotation.tsv / <out>.concise.tsv / <out>.motif.tsv / <out>.distance.tsv
    - <out>.h5ad (unless --skip-h5ad)
"""

import logging
import multiprocessing
from pathlib import Path
from typing import Any

import edlib
import pandas as pd

from vampire._report_utils import get_copy_number
from vampire._utils import canonicalize_motif_str, rc

logger = logging.getLogger(__name__)

Pool = multiprocessing.get_context("spawn").Pool

# alignment scoring used to recompute the score of reassigned copies
# (identical to the defaults of `vampire anno`)
MATCH_SCORE = 2
MISMATCH_PENALTY = 4
GAP_OPEN_PENALTY = 7
GAP_EXTEND_PENALTY = 4

NAN_VALUES = ["."]  # unannotated rows are written as "." by vampire anno

# Above this motif length a full cyclic-rotation search is too expensive per
# copy; the canonical rotation is used as a single representative instead.
MAX_ROTATIONS = 64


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


def parse_and_validate_actions(action_df: pd.DataFrame) -> list[tuple[list, str]]:
    """Parse the action file and reject conflicting/duplicate actions."""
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
        actions.append((sources, action))

    # conflict check: a single motif id (+strand) may only appear in one action
    seen = []
    for sources, _ in actions:
        for s, d in sources:
            names = [f"{s}+", f"{s}-"] if d is None else [f"{s}{d}"]
            for name in names:
                if name in seen:
                    raise ValueError(f"Single objective {name} corresponds to multiple actions.")
                seen.append(name)

    return actions


def _rotation_candidates(ref: str) -> list[str]:
    """Distinct cyclic rotations of ``ref`` used for rotation-invariant alignment."""
    n = len(ref)
    if n <= 1:
        return [ref]
    if n > MAX_ROTATIONS:
        return [canonicalize_motif_str(ref)]
    return list(dict.fromkeys(ref[r:] + ref[:r] for r in range(n)))


def best_rotation_distance(target: str, ref: str) -> tuple[int, str]:
    """Minimum NW edit distance between ``target`` and any rotation of ``ref``.

    Returns ``(distance, best_rotation)`` so callers can derive a cigar from the
    exact same alignment that produced the distance.
    """
    best: tuple[int, str] | None = None
    for candidate in _rotation_candidates(ref):
        distance = edlib.align(target, candidate, mode="NW", task="distance")["editDistance"]
        if best is None or distance < best[0]:
            best = (distance, candidate)
            if distance == 0:
                break
    assert best is not None
    return best


def compute_edit_distance(str1: str, str2: str) -> int:
    """Rotation-aware NW edit distance (same metric the threshold uses)."""
    return best_rotation_distance(str1, str2)[0]


def cigar_on_rotation(target: str, rotation: str) -> str:
    """NW cigar in the anno convention (trailing '/') for a given ref rotation."""
    alignment = edlib.align(target, rotation, mode="NW", task="path")
    return alignment["cigar"] + "/"


def get_cigar(str1: str, str2: str) -> str:
    """NW cigar of ``str1`` vs the best rotation of ``str2`` (anno convention)."""
    _, rotation = best_rotation_distance(str1, str2)
    return cigar_on_rotation(str1, rotation)


def score_from_cigar(cigar: str) -> int:
    """Recompute the alignment score from a cigar string (anno scoring scheme)."""
    score = 0
    num = ""
    for ch in cigar:
        if ch.isdigit():
            num += ch
            continue
        if ch == "/":
            continue
        n = int(num)
        num = ""
        if ch == "=":
            score += MATCH_SCORE * n
        elif ch == "X":
            score -= MISMATCH_PENALTY * n
        elif ch in ("I", "D"):
            score -= GAP_OPEN_PENALTY + GAP_EXTEND_PENALTY * (n - 1)
        else:
            raise ValueError(f"unrecognized cigar op: {ch!r}")
    return score


def _best_strand_alignment(target: str, motif: str, direction: str | None) -> tuple[str, int, str]:
    """Best strand + rotation alignment of ``target`` against ``motif``.

    Returns ``(direction, distance, cigar)``; distance and cigar come from the
    same alignment, so thresholding and scoring stay consistent.
    """
    if direction == "+":
        distance, rotation = best_rotation_distance(target, motif)
        return "+", distance, cigar_on_rotation(target, rotation)
    if direction == "-":
        distance, rotation = best_rotation_distance(target, rc(motif))
        return "-", distance, cigar_on_rotation(target, rotation)
    if direction is None:
        plus_distance, plus_rotation = best_rotation_distance(target, motif)
        minus_distance, minus_rotation = best_rotation_distance(target, rc(motif))
        if plus_distance <= minus_distance:
            return "+", plus_distance, cigar_on_rotation(target, plus_rotation)
        return "-", minus_distance, cigar_on_rotation(target, minus_rotation)
    raise ValueError(f"unrecognized direction: {direction!r}")


class _AlignmentPool:
    """One worker pool per action, reused for every alignment batch of it.

    Previously each source-motif candidate spawned its own ``Pool``, so a single
    action could pay the process-spawn cost several times.
    """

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


def _align_task(task: tuple) -> tuple:
    """Align one copy against a candidate motif in a worker process."""
    index, target, motif, direction = task
    direction, distance, cigar = _best_strand_alignment(target, motif, direction)
    return index, direction, distance, cigar


def merge(annotation: pd.DataFrame, sources: list, id2motif: dict, max_dist_ratio: float, threads: int) -> pd.DataFrame:
    """Reassign copies of all source motifs to the single best source motif."""
    # rows annotated as any of the source motifs
    index_list: list[int] = []
    for source, direction in sources:
        mask = annotation["motif"] == int(source)
        if direction is not None:
            mask &= annotation["orientation"] == direction
        index_list.extend(annotation[mask].index.tolist())
    index_list = sorted(set(index_list))
    if not index_list:
        return annotation

    # pick the source motif with the lowest total distance over all affected rows
    best_total = None
    best_results = None
    best_id = None
    best_max_distance = None
    with _AlignmentPool(threads) as pool:
        for source, direction in sources:
            source_id = int(source)
            motif_seq = id2motif[source_id]
            max_distance = int(len(motif_seq) * max_dist_ratio)
            tasks = [
                (idx, annotation.at[idx, "sequence"], motif_seq, direction)
                for idx in index_list
            ]
            results = pool.map(_align_task, tasks)
            total_distance = sum(r[2] for r in results)
            if best_total is None or total_distance < best_total:
                best_total = total_distance
                best_results = results
                best_id = source_id
                best_max_distance = max_distance

    dropped = 0
    for index, direction, distance, cigar in best_results:
        if distance <= best_max_distance:
            _assign_copy(annotation, index, best_id, direction, cigar)
        else:
            annotation.loc[index, "motif"] = pd.NA
            dropped += 1
    if dropped:
        logger.info(f"merge: dropped {dropped} copies exceeding the distance threshold")

    return annotation[annotation["motif"].notna()].copy()


def _affected_indexes(annotation: pd.DataFrame, sources: list) -> list[int]:
    """Rows annotated as one of ``sources``, honouring an explicit strand."""
    index_list: list[int] = []
    for source, direction in sources:
        mask = annotation["motif"] == int(source)
        if direction is not None:
            mask &= annotation["orientation"] == direction
        index_list.extend(annotation[mask].index.tolist())
    return sorted(set(index_list))


def _delete_task(task: tuple) -> tuple:
    """Align one copy against one candidate motif in a worker process."""
    index, target, alt_id, alt_seq = task
    direction, distance, cigar = _best_strand_alignment(target, alt_seq, None)
    return index, alt_id, direction, distance, cigar


def delete(annotation: pd.DataFrame, sources: list, id2motif: dict, max_dist_ratio: float, threads: int) -> pd.DataFrame:
    """Delete motifs; reassign their copies to the most similar remaining motif."""
    ids_to_del = {int(s) for s, _ in sources}

    # rows to revise: only the requested (motif, strand) combinations, so
    # "2+ DELETE" leaves the minus-strand copies of motif 2 untouched
    index_list = _affected_indexes(annotation, sources)
    if not index_list:
        logger.info("delete: no annotated copies reference the deleted motif(s)")
        return annotation

    # remaining motif set (all ids named in the action are excluded as targets)
    remaining = [i for i in id2motif if i not in ids_to_del]
    if not remaining:
        raise ValueError("DELETE would remove all motifs; nothing left to reassign to")

    tasks = []
    for idx in index_list:
        target = annotation.at[idx, "sequence"]
        for alt_id in remaining:
            tasks.append((idx, target, alt_id, id2motif[alt_id]))

    with _AlignmentPool(threads) as pool:
        results = pool.map(_delete_task, tasks)

    # per row, keep the closest alternative that is within its distance threshold
    best: dict[int, tuple] = {}
    for index, alt_id, direction, distance, cigar in results:
        max_distance = int(len(id2motif[alt_id]) * max_dist_ratio)
        if distance > max_distance:
            continue
        if index not in best or distance < best[index][3]:
            best[index] = (alt_id, direction, cigar, distance)

    dropped = 0
    for idx in index_list:
        if idx in best:
            alt_id, direction, cigar, _ = best[idx]
            _assign_copy(annotation, idx, alt_id, direction, cigar)
        else:
            annotation.loc[idx, "motif"] = pd.NA
            dropped += 1
    if dropped:
        logger.info(f"delete: dropped {dropped} copies exceeding the distance threshold")

    return annotation[annotation["motif"].notna()].copy()


def replace(annotation: pd.DataFrame, sources: list, id2motif: dict, max_dist_ratio: float, threads: int) -> pd.DataFrame:
    """Reassign all copies of the old motif to the new motif."""
    (old, old_dir), (new, new_dir) = sources
    old_id, new_id = int(old), int(new)
    new_motif = id2motif[new_id]

    index_list = _affected_indexes(annotation, [[old, old_dir]])
    if not index_list:
        return annotation

    max_distance = int(len(new_motif) * max_dist_ratio)
    tasks = [
        (idx, annotation.at[idx, "sequence"], new_motif, new_dir)
        for idx in index_list
    ]
    with _AlignmentPool(threads) as pool:
        results = pool.map(_align_task, tasks)

    dropped = 0
    for index, direction, distance, cigar in results:
        if distance <= max_distance:
            _assign_copy(annotation, index, new_id, direction, cigar)
        else:
            annotation.loc[index, "motif"] = pd.NA
            dropped += 1
    if dropped:
        logger.info(f"replace: dropped {dropped} copies exceeding the distance threshold")

    return annotation[annotation["motif"].notna()].copy()


def prune_stale_motifs(annotation: pd.DataFrame, motif: pd.DataFrame, id2motif: dict) -> pd.DataFrame:
    """Drop ids that no longer annotate any copy from ``id2motif`` and ``motif``.

    Without this, a later action could reassign a copy to a motif id that was
    deleted by an earlier action (a resurrected stale id).
    """
    active = {int(m) for m in annotation["motif"].dropna().unique()}
    for motif_id in list(id2motif):
        if motif_id not in active:
            del id2motif[motif_id]
    return motif[motif["id"].astype(int).isin(active)].reset_index(drop=True)


def _write_outputs(out: str, annotation: pd.DataFrame, motif: pd.DataFrame) -> None:
    """Write annotation/concise/motif/distance files in the anno formats.

    Motif ids are re-numbered to contiguous 0..n-1 ordered by descending
    copyNumber (the same convention as `vampire anno`; `anno.pp.read_anno`
    assumes contiguous ids when building the distance matrices).
    """
    id2motif = annotation.attrs["id2motif"]
    prefix = annotation.attrs["prefix"]

    annotation = annotation.sort_values(["chrom", "start"]).reset_index(drop=True)

    # per-copy copyNumber: derived from cigar, same as anno (get_copy_number)
    copy_number = annotation.apply(
        lambda r: get_copy_number(r["cigar"], len(id2motif[int(r["motif"])])), axis=1
    )
    annotation = annotation.assign(copyNumber=copy_number)

    # re-number motif ids by descending copyNumber (ties: keep original id order)
    counts = annotation.groupby("motif")["copyNumber"].sum().round(1)
    counts.index = counts.index.astype(int)
    ranked = counts.reset_index().sort_values(["copyNumber", "motif"], ascending=[False, True])
    old2new = {int(old): new for new, old in enumerate(ranked["motif"])}
    annotation["motif"] = annotation["motif"].map(old2new).astype("Int64")

    # annotation.tsv
    anno_out = annotation[["chrom", "length", "start", "end", "motif", "orientation", "sequence", "score", "cigar"]]
    anno_out.to_csv(f"{out}.annotation.tsv", sep="\t", index=False, na_rep=".")
    logger.info(f"Wrote {out}.annotation.tsv")

    # concise.tsv (same format as anno: one row per chrom)
    concise = (
        annotation.groupby("chrom", sort=False)
        .agg(
            length=("length", "first"),
            start=("start", "min"),
            end=("end", "max"),
            motif=("motif", lambda x: ",".join(x.astype(str))),
            orientation=("orientation", lambda x: ",".join(x)),
            copyNumber=("copyNumber", "sum"),
            score=("score", "sum"),
            cigar=("cigar", lambda x: "".join(x)),
        )
        .reset_index()
    )
    concise["copyNumber"] = concise["copyNumber"].round(1)
    concise = concise[["chrom", "length", "start", "end", "motif", "orientation", "copyNumber", "score", "cigar"]]
    concise.to_csv(f"{out}.concise.tsv", sep="\t", index=False, na_rep=".")
    logger.info(f"Wrote {out}.concise.tsv")

    # motif.tsv: recompute copyNumber, drop motifs without copies, re-number ids
    motif_out = motif[motif["id"].isin(old2new)].copy()
    motif_out["copyNumber"] = motif_out["id"].map(counts)
    motif_out["id"] = motif_out["id"].map(old2new)
    motif_out = motif_out.sort_values("copyNumber", ascending=False)
    motif_out = motif_out[["id", "motif", "copyNumber", "label"]]
    motif_out.to_csv(f"{out}.motif.tsv", sep="\t", index=False, na_rep=".")
    logger.info(f"Wrote {out}.motif.tsv")

    # distance.tsv: keep distances among remaining motif ids, re-numbered
    dist = pd.read_table(f"{prefix}.distance.tsv", sep="\t", header=0)
    dist = dist[dist["target"].isin(old2new) & dist["query"].isin(old2new)].copy()
    dist["target"] = dist["target"].map(old2new)
    dist["query"] = dist["query"].map(old2new)
    dist.to_csv(f"{out}.distance.tsv", sep="\t", index=False, columns=["target", "query", "distance", "is_rc"])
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

    max_dist_ratio = 1 - min_similarity

    # parse and check action file
    action_df = pd.read_table(cfg["action"], sep="\t", header=None, names=["source", "action"])
    actions = parse_and_validate_actions(action_df)

    annotation = pd.read_table(f"{prefix}.annotation.tsv", sep="\t", header=0, na_values=NAN_VALUES)
    motif = pd.read_table(f"{prefix}.motif.tsv", sep="\t", header=0, na_values=NAN_VALUES)
    motif = motif.dropna(subset=["id", "motif"]).reset_index(drop=True)

    # drop unannotated rows; motif column holds motif ids (nullable Int64 so
    # that dropped copies can be marked NA without upcasting to float)
    annotation = annotation.dropna(subset=["motif"]).reset_index(drop=True)
    annotation["motif"] = annotation["motif"].astype("Int64")

    id2motif = {int(row["id"]): row["motif"] for _, row in motif.iterrows()}
    annotation.attrs["id2motif"] = id2motif
    annotation.attrs["prefix"] = prefix

    # validate that all referenced motif ids exist
    for sources, action in actions:
        for source, _ in sources:
            if int(source) not in id2motif:
                raise ValueError(f"action {action} references motif id {source}, which is not in {prefix}.motif.tsv")

    # revise annotation file
    for sources, action in actions:
        if action == "MERGE":
            logger.info(f"merging: {sources}")
            annotation = merge(annotation, sources, id2motif, max_dist_ratio, threads)
        elif action == "DELETE":
            logger.info(f"deleting: {sources}")
            annotation = delete(annotation, sources, id2motif, max_dist_ratio, threads)
        elif action == "REPLACE":
            logger.info(f"replacing: {sources}")
            annotation = replace(annotation, sources, id2motif, max_dist_ratio, threads)

        # keep id2motif / motif in sync so later actions cannot revive stale ids
        motif = prune_stale_motifs(annotation, motif, id2motif)
        annotation.attrs["id2motif"] = id2motif
        annotation.attrs["prefix"] = prefix

    if annotation.empty:
        raise ValueError(
            "refine removed every annotated copy; loosen --annotation-min-similarity "
            "or review the action file"
        )

    _write_outputs(out, annotation, motif)

    # regenerate h5ad
    if not cfg.get("skip_h5ad", False):
        import vampire as vp
        adata = vp.anno.pp.read_anno(f"{out}.annotation.tsv")
        adata = vp.anno.pp.markdup(adata)
        adata.write(f"{out}.h5ad")
        logger.info(f"Wrote {out}.h5ad")
