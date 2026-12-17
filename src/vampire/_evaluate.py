"""Evaluate TR annotations by comparing actual motif copies against reference motifs.

Input files (produced by ``vampire anno``):
    - <prefix>.annotation.tsv : chrom, length, start, end, motif(id), orientation, sequence, score, cigar
    - <prefix>.motif.tsv      : id, motif, copyNumber, label

Rows are read once and every distinct sequence pair is aligned once; the four
``(mode, strand_mode)`` matrices are then assembled from that cache instead of
re-reading the TSVs and re-running edlib four times.

Output files:
    - <output>_{mode}_{strand_mode}_distance.tsv : mean edit-distance matrix (motif id labelled)
    - <output>_{mode}_{strand_mode}.pdf          : clustered heatmap of the distance matrix
"""

import logging
import multiprocessing
from pathlib import Path
from typing import Any

import edlib
import matplotlib

matplotlib.use("Agg")  # headless-safe

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from tqdm import tqdm

from vampire._utils import canonicalize_motif_str, rc

Pool = multiprocessing.get_context("spawn").Pool

logger = logging.getLogger(__name__)

NAN_VALUES = ["."]  # unannotated rows are written as "." by vampire anno

# Above this motif length a full cyclic-rotation search is too expensive per
# pair; the canonical rotation is used as a single representative instead.
MAX_ROTATIONS = 64


def _hw_distance(seq_a: str, seq_b: str) -> int:
    """Plain infix (HW) edit distance."""
    if seq_a == seq_b:
        return 0
    return edlib.align(seq_a, seq_b, mode="HW", task="distance")["editDistance"]


def rotational_distance(seq: str, motif: str) -> int:
    """Infix edit distance between ``seq`` and any cyclic rotation of ``motif``.

    Two copies of the same tandem repeat that start at a different phase are the
    same repeat; rotating the reference motif before aligning makes the score
    phase-invariant instead of penalising a shifted reading frame.
    """
    n = len(motif)
    if n <= 1:
        return _hw_distance(seq, motif)
    if n > MAX_ROTATIONS:
        return _hw_distance(seq, canonicalize_motif_str(motif))
    best = None
    for rotation in dict.fromkeys(motif[r:] + motif[:r] for r in range(n)):
        distance = _hw_distance(seq, rotation)
        if best is None or distance < best:
            best = distance
            if best == 0:
                break
    return best


def calculate_dist(task: tuple) -> list:
    """Edit distances between one annotated copy and every reference motif.

    ``normalized`` mode subtracts the distance of the assigned reference motif,
    highlighting copies that are closer to a different reference motif.
    """
    actual_motif, ref_motif, annotated_motif, mode = task
    result = [actual_motif, ref_motif]
    for motif in annotated_motif:
        dist_actual = rotational_distance(actual_motif, motif)
        if mode == "normalized":
            dist_ref = rotational_distance(ref_motif, motif)
            result.append(abs(dist_actual - dist_ref))
        else:
            result.append(dist_actual)
    return result


def _distance_task(pair: tuple) -> tuple:
    seq, motif = pair
    return seq, motif, rotational_distance(seq, motif)


def _pair_key(seq: str, motif: str) -> tuple:
    """Cache key: the motif is always the rotated side, so the order matters."""
    return (seq, motif)


def read_inputs(prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read annotation + motif tables once, dropping unannotated (".") rows."""
    annotation = pd.read_table(f"{prefix}.annotation.tsv", sep="\t", header=0, na_values=NAN_VALUES)
    motif = pd.read_table(f"{prefix}.motif.tsv", sep="\t", header=0, na_values=NAN_VALUES)

    # drop rows without an assigned motif (unannotated segments) or sequence
    annotation = annotation.dropna(subset=["motif", "sequence"]).reset_index(drop=True)
    motif = motif.dropna(subset=["motif"]).reset_index(drop=True)
    return annotation, motif


def prepare_view(
    annotation: pd.DataFrame,
    motif: pd.DataFrame,
    strand_mode: str,
) -> tuple[pd.DataFrame, list[tuple[str, str]]]:
    """Project the annotation onto one strand convention.

    Returns ``(annotation, ref_entries)`` where ``annotation`` carries
    ``sequence``, ``motif`` (reference sequence on the compared strand), and
    ``ref_label`` (unique motif-id / strand label), and ``ref_entries`` is the
    ordered list of ``(label, motif_seq)`` pairs (avoiding collisions when a
    motif is palindromic or two distinct motif IDs are reverse complements).
    """
    annotation = annotation.copy()

    # map motif id -> motif sequence; annotation['motif'] stores motif ids
    id2motif = {int(row["id"]): row["motif"] for _, row in motif.iterrows()}
    motif_ids = annotation["motif"].astype(int)
    annotation["motif"] = motif_ids.map(id2motif)
    if annotation["motif"].isna().any():
        missing = annotation.loc[annotation["motif"].isna()].index.tolist()
        raise ValueError(
            f"annotation rows {missing} reference motif ids missing from the motif table"
        )

    if strand_mode == "separate":
        annotation["ref_label"] = [
            f"{mid}{ori}" for mid, ori in zip(motif_ids.tolist(), annotation["orientation"].tolist())
        ]
    else:
        annotation["ref_label"] = motif_ids.astype(str)

    # ordered reference entries (label, seq); deduplicated by label
    ref_entries: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    for _, row in motif.iterrows():
        mid = int(row["id"])
        mseq = row["motif"]
        lbl = f"{mid}+" if strand_mode == "separate" else f"{mid}"
        if lbl not in seen_labels:
            seen_labels.add(lbl)
            ref_entries.append((lbl, mseq))

    minus_mask = annotation["orientation"] == "-"
    if strand_mode == "separate":
        for mid in motif_ids.loc[minus_mask].unique():
            lbl = f"{int(mid)}-"
            if lbl not in seen_labels:
                seen_labels.add(lbl)
                ref_entries.append((lbl, rc(id2motif[int(mid)])))
        annotation.loc[minus_mask, "motif"] = annotation.loc[minus_mask, "motif"].apply(rc)
    else:
        annotation.loc[minus_mask, "sequence"] = annotation.loc[minus_mask, "sequence"].apply(rc)

    return annotation, ref_entries


def _collect_pairs(view: pd.DataFrame, ref_entries: list[tuple[str, str]]) -> set[tuple]:
    """Every (sequence, reference motif) pair needed to encode this view."""
    pairs: set[tuple] = set()
    sequences = set(view["motif"].unique().tolist()) | set(view["sequence"].unique().tolist())
    ref_seqs = list(dict.fromkeys(seq for _, seq in ref_entries))
    for seq in sequences:
        for m in ref_seqs:
            pairs.add(_pair_key(seq, m))
    return pairs


def run_evaluate(cfg: dict[str, Any]) -> None:
    prefix: str = cfg["prefix"]
    output: str = cfg["output"]
    threads: int = int(cfg.get("threads", 6))
    percentage: int = int(cfg.get("percentage", 75))
    show_distance: bool = bool(cfg.get("show_distance", False))

    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}")
    if not (0 <= percentage <= 100):
        raise ValueError(f"--percentage must be in [0, 100], got {percentage}")
    for suffix in (".annotation.tsv", ".motif.tsv"):
        p = Path(f"{prefix}{suffix}")
        if not p.exists():
            raise FileNotFoundError(f"Required input file not found: {p}")

    out_parent = Path(output).parent
    if str(out_parent):
        out_parent.mkdir(parents=True, exist_ok=True)

    annotation, motif = read_inputs(prefix)
    if annotation.empty or motif.empty:
        logger.warning("No annotated motifs found, skip evaluate")
        return

    strand_modes = ["merged", "separate"]
    views: dict[str, tuple[pd.DataFrame, list[tuple[str, str]]]] = {}
    for strand_mode in strand_modes:
        views[strand_mode] = prepare_view(annotation, motif, strand_mode)

    # one alignment pass over the union of all (sequence, motif) pairs
    pairs: set[tuple] = set()
    for strand_mode in strand_modes:
        view, ref_entries = views[strand_mode]
        pairs |= _collect_pairs(view, ref_entries)
    pair_list = sorted(pairs)
    logger.info(f"evaluate: {len(pair_list)} unique sequence pairs to align")

    if threads > 1 and len(pair_list) > 1:
        chunksize = max(1, len(pair_list) // max(1, threads * 4))
        with Pool(processes=threads) as pool:
            alignments = list(
                tqdm(
                    pool.imap(_distance_task, pair_list, chunksize=chunksize),
                    total=len(pair_list),
                    desc="evaluating",
                )
            )
    else:
        alignments = [_distance_task(pair) for pair in pair_list]
    dist_cache: dict[tuple, int] = {(a, b): d for a, b, d in alignments}

    for mode in ["raw", "normalized"]:
        for strand_mode in strand_modes:
            logger.info(f"evaluate: mode={mode}, strand={strand_mode}")
            view, ref_entries = views[strand_mode]
            ref_labels = [lbl for lbl, _ in ref_entries]

            rows = list(
                zip(
                    view["sequence"].tolist(),
                    view["motif"].tolist(),
                    view["ref_label"].tolist(),
                )
            )
            values = []
            for actual, ref_seq, ref_lbl in rows:
                row = [actual, ref_lbl]
                for _, m_seq in ref_entries:
                    d_actual = dist_cache[_pair_key(actual, m_seq)]
                    if mode == "normalized":
                        d_ref = dist_cache[_pair_key(ref_seq, m_seq)]
                        row.append(abs(d_actual - d_ref))
                    else:
                        row.append(d_actual)
                values.append(row)
            stats = pd.DataFrame(values, columns=["actual_motif", "ref_motif"] + ref_labels)

            # get average distances
            average_dist = stats.groupby("ref_motif")[ref_labels].mean().reset_index()

            # set row and column same
            rownames = average_dist["ref_motif"].to_list()
            average_dist = average_dist.loc[:, ["ref_motif"] + rownames]

            # ------------------------------------------------------------
            # save distance matrix
            # ------------------------------------------------------------
            average_dist = average_dist.round(2)
            dist_path = f"{output}_{mode}_{strand_mode}_distance.tsv"
            average_dist.to_csv(dist_path, sep="\t", index=False)
            logger.info(f"Wrote {dist_path}")

            average_dist = average_dist.set_index("ref_motif")
            # ------------------------------------------------------------
            # plot clustered heatmap
            # ------------------------------------------------------------
            data_matrix = average_dist.values.astype(float)
            if mode == "normalized":
                data_matrix = np.abs(data_matrix)

            # cluster by row (linkage requires >= 2 observations)
            if data_matrix.shape[0] > 1:
                row_linkage = linkage(data_matrix, method="ward", metric="euclidean")
                row_order = leaves_list(row_linkage)
            else:
                row_order = np.arange(data_matrix.shape[0])

            # set columns index same as row's
            clustered_data = data_matrix[row_order, :][:, row_order]

            # get labels
            row_labels = average_dist.index[row_order].tolist()
            col_labels = row_labels

            # plot
            vmax = max(1, np.percentile(data_matrix, percentage))  # set vmax
            plt.figure(figsize=(12, 8))
            cmap = "Reds" if mode == "normalized" else "Reds_r"
            sns.heatmap(
                clustered_data,
                vmin=0,
                vmax=vmax,
                cmap=cmap,
                annot=show_distance,
                fmt=".2f",
                xticklabels=col_labels,
                yticklabels=row_labels,
                cbar_kws={"label": "Mean Edit Distance"},
                square=True,
                annot_kws={"fontsize": 6},
            )
            plt.title(f"Average Edit Distance Heatmap ({mode} distance, dir {strand_mode})")
            plt.xlabel("Reference Motif")
            plt.ylabel("Actual Motif")
            plt.tight_layout()
            pdf_path = f"{output}_{mode}_{strand_mode}.pdf"
            plt.savefig(pdf_path, dpi=300)
            plt.close()
            logger.info(f"Wrote {pdf_path}")
