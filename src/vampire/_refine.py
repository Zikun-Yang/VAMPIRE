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

A copy is only reassigned when its edit distance to the target motif is at
most ``int(len(target_motif) * (1 - annotation_min_similarity))`` — the same
convention as ``vampire anno --annotation-min-similarity``; otherwise the copy
is dropped from the annotation.

    Motif ids in the output files are re-numbered to contiguous 0..n-1
    (ordered by descending copyNumber), following the `vampire anno`
    convention.

Input files (produced by ``vampire anno``):
    - <prefix>.annotation.tsv : chrom, length, start, end, motif(id), orientation, sequence, score, cigar
    - <prefix>.motif.tsv      : id, motif, copyNumber, label
    - <prefix>.distance.tsv   : target, query, distance, is_rc

Output files (same formats as ``vampire anno``):
    - <out>.annotation.tsv / <out>.concise.tsv / <out>.motif.tsv / <out>.distance.tsv
    - <out>.h5ad (unless --skip-h5ad)
"""

import logging
from multiprocessing import Pool
from typing import Any

import edlib
import pandas as pd

from vampire._report_utils import get_copy_number

logger = logging.getLogger(__name__)

# alignment scoring used to recompute the score of reassigned copies
# (identical to the defaults of `vampire anno`)
MATCH_SCORE = 2
MISMATCH_PENALTY = 4
GAP_OPEN_PENALTY = 7
GAP_EXTEND_PENALTY = 4

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def rc(seq: str) -> str:
    """Reverse complement of a DNA sequence (N is preserved)."""
    return seq.translate(_COMPLEMENT)[::-1]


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


def compute_edit_distance(str1: str, str2: str) -> int:
    alignment = edlib.align(str1, str2, mode="HW", task="distance")
    return alignment["editDistance"]


def get_cigar(str1: str, str2: str) -> str:
    """NW alignment cigar in the anno convention (trailing '/')."""
    alignment = edlib.align(str1, str2, mode="NW", task="path")
    return alignment["cigar"] + "/"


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


def _best_strand_distance(target: str, motif: str, direction: str | None) -> tuple[str, int]:
    """Min edit distance between target and motif, over the allowed strand(s)."""
    if direction == "+":
        return "+", compute_edit_distance(target, motif)
    if direction == "-":
        return "-", compute_edit_distance(target, rc(motif))
    if direction is None:
        d_plus = compute_edit_distance(target, motif)
        d_minus = compute_edit_distance(target, rc(motif))
        return ("+", d_plus) if d_plus <= d_minus else ("-", d_minus)
    raise ValueError(f"unrecognized direction: {direction!r}")


def _pool_map(func, tasks, threads: int):
    if threads > 1 and len(tasks) > 1:
        with Pool(processes=threads) as pool:
            return list(pool.imap(func, tasks))
    return [func(t) for t in tasks]


def _assign_copy(annotation: pd.DataFrame, index: int, new_id: int, new_dir: str) -> None:
    """Write the reassignment of one copy (motif id, strand, cigar, score) into annotation."""
    motif_seq = annotation.attrs["id2motif"][new_id]
    target = annotation.at[index, "sequence"]
    ref = motif_seq if new_dir == "+" else rc(motif_seq)
    cigar = get_cigar(target, ref)
    annotation.loc[index, "motif"] = new_id
    annotation.loc[index, "orientation"] = new_dir
    annotation.loc[index, "cigar"] = cigar
    annotation.loc[index, "score"] = score_from_cigar(cigar)


def _merge_task(task: tuple) -> tuple:
    index, target, motif, direction, max_distance = task
    direction, dist = _best_strand_distance(target, motif, direction)
    return index, direction, dist, dist <= max_distance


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
    for source, direction in sources:
        source_id = int(source)
        motif_seq = id2motif[source_id]
        max_distance = int(len(motif_seq) * max_dist_ratio)
        tasks = [
            (idx, annotation.at[idx, "sequence"], motif_seq, direction, max_distance)
            for idx in index_list
        ]
        results = _pool_map(_merge_task, tasks, threads)
        total_distance = sum(r[2] for r in results)
        if best_total is None or total_distance < best_total:
            best_total = total_distance
            best_results = results
            best_id = source_id

    dropped = 0
    for index, direction, dist, keep in best_results:
        if keep:
            _assign_copy(annotation, index, best_id, direction)
        else:
            annotation.loc[index, "motif"] = pd.NA
            dropped += 1
    if dropped:
        logger.info(f"merge: dropped {dropped} copies exceeding the distance threshold")

    return annotation[annotation["motif"].notna()].copy()


def _delete_task(task: tuple) -> tuple:
    index, target, alt_id, alt_seq, max_distance = task
    direction, dist = _best_strand_distance(target, alt_seq, None)
    return index, alt_id, direction, dist, dist <= max_distance


def delete(annotation: pd.DataFrame, sources: list, id2motif: dict, max_dist_ratio: float, threads: int) -> pd.DataFrame:
    """Delete motifs; reassign their copies to the most similar remaining motif."""
    ids_to_del = {int(s) for s, _ in sources}

    # rows to revise
    index_list = annotation[annotation["motif"].isin(ids_to_del)].index.tolist()
    if not index_list:
        logger.info("delete: no annotated copies reference the deleted motif(s)")
        return annotation

    # remaining motif set
    remaining = [i for i in id2motif if i not in ids_to_del]
    if not remaining:
        raise ValueError("DELETE would remove all motifs; nothing left to reassign to")

    tasks = []
    for idx in index_list:
        target = annotation.at[idx, "sequence"]
        for alt_id in remaining:
            alt_seq = id2motif[alt_id]
            max_distance = int(len(alt_seq) * max_dist_ratio)
            tasks.append((idx, target, alt_id, alt_seq, max_distance))
    results = _pool_map(_delete_task, tasks, threads)

    # per row, keep the closest alternative
    best: dict[int, tuple] = {}
    for result in results:
        index, alt_id, direction, dist, within = result
        if not within:
            continue
        if index not in best or dist < best[index][2]:
            best[index] = (alt_id, direction, dist)

    dropped = 0
    for idx in index_list:
        if idx in best:
            alt_id, direction, _ = best[idx]
            _assign_copy(annotation, idx, alt_id, direction)
        else:
            annotation.loc[idx, "motif"] = pd.NA
            dropped += 1
    if dropped:
        logger.info(f"delete: dropped {dropped} copies exceeding the distance threshold")

    return annotation[annotation["motif"].notna()].copy()


def _replace_task(task: tuple) -> tuple:
    index, target, new_motif, new_dir, max_distance = task
    direction, dist = _best_strand_distance(target, new_motif, new_dir)
    return index, direction, dist <= max_distance


def replace(annotation: pd.DataFrame, sources: list, id2motif: dict, max_dist_ratio: float, threads: int) -> pd.DataFrame:
    """Reassign all copies of the old motif to the new motif."""
    (old, old_dir), (new, new_dir) = sources
    old_id, new_id = int(old), int(new)
    new_motif = id2motif[new_id]

    mask = annotation["motif"] == old_id
    if old_dir is not None:
        mask &= annotation["orientation"] == old_dir
    index_list = annotation[mask].index.tolist()
    if not index_list:
        return annotation

    max_distance = int(len(new_motif) * max_dist_ratio)
    tasks = [
        (idx, annotation.at[idx, "sequence"], new_motif, new_dir, max_distance)
        for idx in index_list
    ]
    results = _pool_map(_replace_task, tasks, threads)

    dropped = 0
    for index, direction, is_replace in results:
        if is_replace:
            _assign_copy(annotation, index, new_id, direction)
        else:
            annotation.loc[index, "motif"] = pd.NA
            dropped += 1
    if dropped:
        logger.info(f"replace: dropped {dropped} copies exceeding the distance threshold")

    return annotation[annotation["motif"].notna()].copy()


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
    threads: int = cfg.get("threads", 8)
    min_similarity: float = cfg.get("annotation_min_similarity", 0.6)
    max_dist_ratio = 1 - min_similarity

    # parse and check action file
    action_df = pd.read_table(cfg["action"], sep="\t", header=None, names=["source", "action"])
    actions = parse_and_validate_actions(action_df)

    annotation = pd.read_table(f"{prefix}.annotation.tsv", sep="\t", header=0, na_values=["."])
    motif = pd.read_table(f"{prefix}.motif.tsv", sep="\t", header=0, na_values=["."])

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
        annotation.attrs["id2motif"] = id2motif
        annotation.attrs["prefix"] = prefix

    _write_outputs(out, annotation, motif)

    # regenerate h5ad
    if not cfg.get("skip_h5ad", False):
        import vampire as vp
        adata = vp.anno.pp.read_anno(f"{out}.annotation.tsv")
        adata = vp.anno.pp.markdup(adata)
        adata.write(f"{out}.h5ad")
        logger.info(f"Wrote {out}.h5ad")
