"""Evaluate TR annotations by comparing actual motif copies against reference motifs.

Input files (produced by ``vampire anno``):
    - <prefix>.annotation.tsv : chrom, length, start, end, motif(id), orientation, sequence, score, cigar
    - <prefix>.motif.tsv      : id, motif, copyNumber, label

Output files:
    - <output>_{mode}_{strand_mode}_distance.tsv : mean edit-distance matrix (motif id labelled)
    - <output>_{mode}_{strand_mode}.pdf          : clustered heatmap of the distance matrix
"""

import logging
from typing import Any

import edlib
import matplotlib

matplotlib.use("Agg")  # headless-safe

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import leaves_list, linkage
from tqdm.contrib.concurrent import process_map

logger = logging.getLogger(__name__)

_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")


def rc(seq: str) -> str:
    """Reverse complement of a DNA sequence (N is preserved)."""
    return seq.translate(_COMPLEMENT)[::-1]


def calculate_dist(task: tuple) -> list:
    """Edit distances between one annotated copy and every reference motif.

    ``normalized`` mode subtracts the distance of the assigned reference motif,
    highlighting copies that are closer to a different reference motif.
    """
    actual_motif, ref_motif, annotated_motif, mode = task
    result = [actual_motif, ref_motif]
    for motif in annotated_motif:
        matches1 = edlib.align(actual_motif, motif, mode="HW", task="distance")
        matches2 = edlib.align(ref_motif, motif, mode="HW", task="distance")
        dist = abs(matches1["editDistance"] - matches2["editDistance"]) if mode == "normalized" else matches1["editDistance"]
        result.append(dist)
    return result


def run_evaluate(cfg: dict[str, Any]) -> None:
    prefix: str = cfg["prefix"]
    output: str = cfg["output"]
    threads: int = cfg.get("threads", 6)
    percentage: int = cfg.get("percentage", 75)
    show_distance: bool = cfg.get("show_distance", False)

    for mode in ["raw", "normalized"]:
        for strand_mode in ["merged", "separate"]:
            logger.info(f"evaluate: mode={mode}, strand={strand_mode}")
            # ------------------------------------------------------------
            # read data
            # ------------------------------------------------------------
            annotation = pd.read_table(f"{prefix}.annotation.tsv", sep="\t", header=0)
            motif = pd.read_table(f"{prefix}.motif.tsv", sep="\t", header=0)

            # drop rows without an assigned motif (unannotated segments)
            annotation = annotation.dropna(subset=["motif", "sequence"]).reset_index(drop=True)
            if annotation.empty:
                logger.warning("No annotated motifs found, skip evaluate")
                return

            # map motif id -> motif sequence; annotation['motif'] stores motif ids
            id2motif = {row["id"]: row["motif"] for _, row in motif.iterrows()}
            annotation["motif"] = annotation["motif"].astype(int).map(id2motif)
            if annotation["motif"].isna().any():
                missing = annotation.loc[annotation["motif"].isna()].index.tolist()
                raise ValueError(f"annotation rows {missing} reference motif ids missing from {prefix}.motif.tsv")

            # get reference motif and their id
            annotated_motif = motif["motif"].to_list()
            motif2id = {
                row["motif"]: f"{row['id']}+" if strand_mode == "separate" else f"{row['id']}"
                for _, row in motif.iterrows()
            }

            if strand_mode == "separate":
                # minus-strand copies are compared against the reverse complement
                # of their reference motif, labelled "<id>-"
                motif_counts = annotation.groupby(["motif", "orientation"]).size().reset_index(name="counts")
                for idx in range(motif_counts.shape[0]):
                    if motif_counts.loc[idx, "orientation"] == "-":
                        m = motif_counts.loc[idx, "motif"]
                        m_rc = rc(m)
                        motif2id[m_rc] = motif2id[m].replace("+", "-")
                        annotated_motif.append(m_rc)

            # adjust to plus strand
            minus_mask = annotation["orientation"] == "-"
            if strand_mode == "merged":
                annotation.loc[minus_mask, "sequence"] = annotation.loc[minus_mask, "sequence"].apply(rc)
            else:
                annotation.loc[minus_mask, "motif"] = annotation.loc[minus_mask, "motif"].apply(rc)

            tasks = [
                (row["sequence"], row["motif"], annotated_motif, mode)
                for _, row in annotation.iterrows()
            ]

            results = process_map(calculate_dist, tasks, max_workers=threads, chunksize=1)

            stats = pd.DataFrame(list(results), columns=["actual_motif", "ref_motif"] + annotated_motif)

            # get average distances
            average_dist = stats.groupby("ref_motif")[annotated_motif].mean().reset_index()

            # ------------------------------------------------------------
            # replace long motif with id
            # ------------------------------------------------------------
            def shorten_motif(m: str) -> str:
                if m in ["actual_motif", "ref_motif"]:
                    return m
                if m not in motif2id:
                    raise ValueError(f"motif {m} not in motif2id")
                return str(motif2id[m])

            # replace names of row and column
            average_dist["ref_motif"] = average_dist["ref_motif"].apply(shorten_motif)
            average_dist.columns = [shorten_motif(col) for col in average_dist.columns]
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
