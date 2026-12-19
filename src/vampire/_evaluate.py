"""Evaluate TR annotations by comparing actual motif copies against reference motifs.

Input files (produced by ``vampire anno``):
    - <prefix>.annotation.tsv : chrom, length, start, end, motif(id), orientation, sequence, score, cigar
    - <prefix>.motif.tsv      : id, motif, copyNumber, label

Rows are read once and every distinct sequence pair is aligned once using
Rust's phase-invariant global cyclic edit distance (``vampire._core.cyclic_edit_distance``);
the four ``(mode, strand_mode)`` matrices are then assembled from that cache.

Output files:
    - <output>_{mode}_{strand_mode}_distance.tsv : mean cyclic edit-distance (``raw``) or
      mean signed residual ``d_actual - d_ref`` (``normalized``) matrix
    - <output>_{mode}_{strand_mode}.pdf          : clustered heatmap of the matrix
"""

import logging
import multiprocessing
import re
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")  # headless-safe

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import pdist
from tqdm import tqdm

from vampire._core import cyclic_edit_distance
from vampire._utils import rc

Pool = multiprocessing.get_context("spawn").Pool

logger = logging.getLogger(__name__)

NAN_VALUES = ["."]  # unannotated rows are written as "." by vampire anno


def rotational_distance(seq: str, motif: str) -> int:
    """Global phase-invariant cyclic edit distance between ``seq`` and ``motif``.

    Uses Rust's ``cyclic_edit_distance`` (exact full-rotation search for short
    motifs and 5-mer offset voting for arbitrarily long motifs), ensuring
    symmetry and rotation invariance for all motif lengths (including 69 bp
    VNTRs and 171+ bp centromeric satellites).
    """
    if seq == motif:
        return 0
    dist, _ = cyclic_edit_distance(motif, seq)
    return int(dist)


def calculate_dist(task: tuple) -> list:
    """Cyclic edit distances between one annotated copy and every reference motif.

    ``raw`` mode returns ``d(actual, motif_j)``.
    ``normalized`` mode returns the signed residual ``d(actual, motif_j) - d(ref, motif_j)``:
    negative values highlight copies closer to motif ``j`` than their assigned
    reference consensus is (merge/reassignment candidates); positive values
    indicate copies diverged farther from motif ``j``.
    """
    actual_motif, ref_motif, annotated_motif, mode = task
    result = [actual_motif, ref_motif]
    for motif in annotated_motif:
        dist_actual = rotational_distance(actual_motif, motif)
        if mode == "normalized":
            dist_ref = rotational_distance(ref_motif, motif)
            result.append(dist_actual - dist_ref)
        else:
            result.append(dist_actual)
    return result


def _distance_task(pair: tuple) -> tuple:
    seq, motif = pair
    return seq, motif, rotational_distance(seq, motif)


def _pair_key(seq: str, motif: str) -> tuple:
    """Canonical unordered cache key (cyclic edit distance is symmetric)."""
    return (seq, motif) if seq <= motif else (motif, seq)


def _label_sort_key(label: str) -> tuple[int, int, str]:
    """Sort motif labels numerically (0, 1, 2, ..., 10) with '+' before '-'."""
    m = re.match(r"^(\d+)([+-]?)$", str(label))
    if m:
        strand_rank = 0 if m.group(2) in ("", "+") else 1
        return (int(m.group(1)), strand_rank, str(label))
    return (10**9, 0, str(label))


def _is_partial_cigar(cigar_series: pd.Series) -> pd.Series:
    """Return boolean mask for partial copies (``|`` / ``H`` or non-empty CIGAR lacking ``/``)."""
    s = cigar_series.fillna("").astype(str).str.strip()
    return s.str.endswith("|") | s.str.contains("H", regex=False) | (s.ne("") & ~s.str.endswith("/"))


def read_inputs(prefix: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read annotation + motif tables once, dropping unannotated (".") and partial boundary rows."""
    annotation = pd.read_table(f"{prefix}.annotation.tsv", sep="\t", header=0, na_values=NAN_VALUES)
    motif = pd.read_table(f"{prefix}.motif.tsv", sep="\t", header=0, na_values=NAN_VALUES)

    # drop rows without an assigned motif (unannotated segments), sequence, or valid strand
    annotation = annotation.dropna(subset=["motif", "sequence", "orientation"]).reset_index(drop=True)
    annotation = annotation.loc[annotation["orientation"].isin(["+", "-"])].reset_index(drop=True)
    motif = motif.dropna(subset=["motif"]).reset_index(drop=True)

    # drop boundary-truncated partial copies (marked with trailing '|' or 'H' hard-clipping);
    # their shorter length introduces artificial length-difference penalties in global cyclic distance
    if "cigar" in annotation.columns and not annotation.empty:
        partial_mask = _is_partial_cigar(annotation["cigar"])
        n_partial = int(partial_mask.sum())
        if n_partial > 0:
            all_mids = set(annotation["motif"].astype(int).unique().tolist())
            annotation = annotation.loc[~partial_mask].reset_index(drop=True)
            kept_mids = (
                set(annotation["motif"].astype(int).unique().tolist())
                if not annotation.empty
                else set()
            )
            dropped_mids = sorted(all_mids - kept_mids)
            logger.info(
                f"evaluate: excluded {n_partial} partial boundary copies (CIGAR with '|' or 'H')"
            )
            if dropped_mids:
                logger.info(
                    f"evaluate: omitted motif(s) with no full copies: {dropped_mids}"
                )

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
    ordered list of ``(label, motif_seq)`` pairs.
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

    # ordered reference entries (label, seq); only include observed (motif, strand) labels in separate mode
    ref_entries: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    observed_labels = set(annotation["ref_label"].unique().tolist())
    for _, row in motif.iterrows():
        mid = int(row["id"])
        mseq = row["motif"]
        if strand_mode == "separate":
            for ori, seq_ori in (("+", mseq), ("-", rc(mseq))):
                lbl = f"{mid}{ori}"
                if lbl in observed_labels and lbl not in seen_labels:
                    seen_labels.add(lbl)
                    ref_entries.append((lbl, seq_ori))
        else:
            lbl = f"{mid}"
            if lbl in observed_labels and lbl not in seen_labels:
                seen_labels.add(lbl)
                ref_entries.append((lbl, mseq))

    minus_mask = annotation["orientation"] == "-"
    if strand_mode == "separate":
        annotation.loc[minus_mask, "motif"] = annotation.loc[minus_mask, "motif"].apply(rc)
    else:
        annotation.loc[minus_mask, "sequence"] = annotation.loc[minus_mask, "sequence"].apply(rc)

    return annotation, ref_entries


def _collect_pairs(view: pd.DataFrame, ref_entries: list[tuple[str, str]]) -> set[tuple]:
    """Every unique unordered (sequence, reference motif) pair needed to encode this view."""
    pairs: set[tuple] = set()
    sequences = set(view["motif"].unique().tolist()) | set(view["sequence"].unique().tolist())
    ref_seqs = list(dict.fromkeys(seq for _, seq in ref_entries))
    for seq in sequences:
        for m in ref_seqs:
            pairs.add(_pair_key(seq, m))
    return pairs


def _adaptive_heatmap_layout(n: int, show_distance: bool) -> tuple[tuple[float, float], float, float]:
    """Choose readable figure size, annotation font size, and tick font size for N motifs."""
    if show_distance:
        cell_in = 0.70 if n <= 12 else (0.58 if n <= 25 else 0.52)
        annot_fs = 8.0 if n <= 12 else (6.5 if n <= 25 else 5.5)
    else:
        cell_in = 0.65 if n <= 12 else (0.45 if n <= 25 else 0.34)
        annot_fs = 6.0
    tick_fs = 9.0 if n <= 20 else (7.5 if n <= 35 else 6.5)
    side = max(6.5, min(32.0, n * cell_in + 2.8))
    return (side + 1.4, side), annot_fs, tick_fs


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

    # one alignment pass over the union of all unique unordered pairs
    pairs: set[tuple] = set()
    for strand_mode in strand_modes:
        view, ref_entries = views[strand_mode]
        pairs |= _collect_pairs(view, ref_entries)
    pair_list = sorted(pairs)
    logger.info(f"evaluate: {len(pair_list)} unique sequence pairs to align")

    # Rust cyclic_edit_distance is sub-millisecond per pair; only spawn workers for large workloads
    if threads > 1 and len(pair_list) >= 5000:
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
    dist_cache: dict[tuple, int] = {_pair_key(a, b): d for a, b, d in alignments}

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
                        row.append(d_actual - d_ref)
                    else:
                        row.append(d_actual)
                values.append(row)
            stats = pd.DataFrame(values, columns=["actual_motif", "ref_motif"] + ref_labels)

            # get average distances ordered numerically by motif id
            average_dist = stats.groupby("ref_motif", sort=False)[ref_labels].mean().reset_index()
            ordered_labels = sorted(average_dist["ref_motif"].tolist(), key=_label_sort_key)
            average_dist = (
                average_dist.set_index("ref_motif")
                .loc[ordered_labels, ordered_labels]
                .reset_index()
            )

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

            # cluster row profiles using explicit condensed Euclidean pdist (avoids ClusterWarning)
            if data_matrix.shape[0] > 1:
                row_pdist = pdist(data_matrix, metric="euclidean")
                if np.all(row_pdist == 0):
                    row_order = np.arange(data_matrix.shape[0])
                else:
                    row_linkage = linkage(row_pdist, method="ward")
                    row_order = leaves_list(row_linkage)
            else:
                row_order = np.arange(data_matrix.shape[0])

            # set columns index same as row's
            clustered_data = data_matrix[row_order, :][:, row_order]

            row_labels = average_dist.index[row_order].tolist()
            col_labels = row_labels

            figsize, annot_fs, tick_fs = _adaptive_heatmap_layout(
                clustered_data.shape[0], show_distance
            )
            fig, ax = plt.subplots(figsize=figsize)
            if mode == "normalized":
                vlim = max(1.0, float(np.percentile(np.abs(data_matrix), percentage)))
                vmin, vmax = -vlim, vlim
                cmap = "RdBu_r"
                cbar_kws = {
                    "label": "Mean Distance Residual (d_actual - d_ref, bp)",
                    "extend": "both",
                }
                title = f"Signed Distance Residual Heatmap (normalized, dir {strand_mode})"
            else:
                vmin = 0.0
                vmax = max(1.0, float(np.percentile(data_matrix, percentage)))
                cmap = "Reds_r"
                cbar_kws = {
                    "label": "Mean Cyclic Edit Distance (bp)",
                    "extend": "max",
                }
                title = f"Average Cyclic Edit Distance Heatmap (raw, dir {strand_mode})"

            sns.heatmap(
                clustered_data,
                ax=ax,
                vmin=vmin,
                vmax=vmax,
                center=0.0 if mode == "normalized" else None,
                cmap=cmap,
                annot=show_distance,
                fmt=".2f",
                xticklabels=col_labels,
                yticklabels=row_labels,
                cbar_kws=cbar_kws,
                square=True,
                annot_kws={"fontsize": annot_fs},
            )
            ax.tick_params(axis="both", labelsize=tick_fs)
            ax.set_title(title)
            ax.set_xlabel("Reference Motif")
            ax.set_ylabel("Actual Motif")
            fig.tight_layout()
            pdf_path = f"{output}_{mode}_{strand_mode}.pdf"
            fig.savefig(pdf_path, dpi=300)
            plt.close(fig)
            logger.info(f"Wrote {pdf_path}")
