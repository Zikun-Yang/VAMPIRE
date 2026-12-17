"""Calculate windowed identity matrices for TR sequences annotated by ``vampire anno``.

Input files (produced by ``vampire anno``):
    - <prefix>.annotation.tsv : chrom, length, start, end, motif(id), orientation, sequence, score, cigar
        Coordinates in this file are 1-based, closed intervals.

Output files (one per sequence):
    - <output>_<seq>.bed : window-pair identity matrix in BED-like format
        (0-based, half-open coordinates; perID_by_events in percent)

The identity between two windows is computed by aligning the shorter window
sequence against the other window extended by half of each flanking window
(edlib HW mode), and counting CIGAR events. Indels whose length falls outside
[min_indel, max_indel] are not counted as events.
"""

import logging
import multiprocessing
from pathlib import Path
from typing import Any

import edlib
import pandas as pd
from tqdm import tqdm

from vampire._utils import rc

logger = logging.getLogger(__name__)

Pool = multiprocessing.get_context("spawn").Pool


class _SerialPool:
    """Drop-in single-process stand-in for Pool when threads == 1."""

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def imap(self, func, iterable):
        return map(func, iterable)

NAN_VALUES = ["."]  # unannotated rows are written as "." by vampire anno


def read_file(prefix: str) -> pd.DataFrame:
    """Read <prefix>.annotation.tsv, sorted by chrom/start, without unannotated rows."""
    annotation = pd.read_table(
        f"{prefix}.annotation.tsv", sep="\t", header=0, na_values=NAN_VALUES
    )
    annotation = annotation.dropna(subset=["sequence", "motif"])
    annotation = annotation.sort_values(["chrom", "start"]).reset_index(drop=True)
    return annotation


def get_motifs(task: tuple) -> tuple:
    """Build the plus-strand motif sequence of one window.

    ``task`` is ``(window, rows, window_size)`` where ``rows`` is a list of
    ``(sequence, orientation)`` tuples for that window; only that small list is
    shipped to the worker instead of the whole annotation frame.

    Returns (seq, (motif_list, direction_list)); seq is None when the window
    contains fewer than half of window_size annotated copies.
    """
    window, rows, window_size = task
    if len(rows) < 0.5 * window_size:
        return None, (None, None)

    motif_direction = [orientation for _, orientation in rows]
    # invert if motif_direction is '-'
    motif = [seq if orientation == "+" else rc(seq) for seq, orientation in rows]

    seq = "".join(motif[::-1]) if "+" not in motif_direction else "".join(motif)

    return seq, (motif, motif_direction)


def get_extend_seq_for_precise(m1: tuple, m2: tuple, m3: tuple) -> tuple:
    """Extend window m2 with the adjacent halves of the flanking windows.

    The right half of the left window and the left half of the right window are
    the bases physically adjacent to m2, so those are the halves that extend it.
    """
    m2 = list(m2)
    if m1[0] is not None and len(m1[0]) >= 2:
        half = len(m1[0]) // 2
        m2[0] = m1[0][half:] + m2[0]
        m2[1] = m1[1][half:] + m2[1]

    if m3[0] is not None and len(m3[0]) >= 2:
        half = len(m3[0]) // 2
        m2[0] = m2[0] + m3[0][:half]
        m2[1] = m2[1] + m3[1][:half]

    return tuple(m2)


def extend_motifs(task: tuple) -> str | None:
    """Build the extended window sequence used as the alignment target."""
    window, raw_motifs_window = task

    if raw_motifs_window[window][0] is None:
        return None

    l_notna = True
    r_notna = True
    if window == 0 or raw_motifs_window[window - 1][0] is None:
        l_notna = False
    if window == len(raw_motifs_window) - 1 or raw_motifs_window[window + 1][0] is None:
        r_notna = False

    left = raw_motifs_window[window - 1] if l_notna else (None, None)
    right = raw_motifs_window[window + 1] if r_notna else (None, None)
    result = get_extend_seq_for_precise(left, raw_motifs_window[window], right)
    result = list(result)
    if "+" not in result[1]:
        result[0] = result[0][::-1]
        result[1] = result[1][::-1]
    seq = "".join(result[0])
    return seq


def invert_annotation(annotation: pd.DataFrame) -> pd.DataFrame:
    """Flip contiguous minus-strand blocks to the plus strand (per sequence).

    Within each minus-strand run the copy order is reversed and every sequence
    is reverse-complemented, so downstream windows see a pure plus-strand view.
    """
    sub_annotation_list = []
    for _, sub_annotation in annotation.groupby("chrom", sort=False):
        sub_annotation = sub_annotation.sort_values("start").reset_index(drop=True)

        is_minus = (sub_annotation["orientation"] == "-").to_numpy()
        # find contiguous minus-strand runs
        runs = []
        run_start = None
        for i, m in enumerate(is_minus):
            if m and run_start is None:
                run_start = i
            elif not m and run_start is not None:
                runs.append((run_start, i))
                run_start = None
        if run_start is not None:
            runs.append((run_start, len(is_minus)))

        for run_start, run_end in runs:
            block = sub_annotation.iloc[run_start:run_end]
            sub_annotation.iloc[run_start:run_end, sub_annotation.columns.get_loc("sequence")] = (
                block["sequence"].iloc[::-1].apply(rc).to_numpy()
            )
            sub_annotation.iloc[run_start:run_end, sub_annotation.columns.get_loc("orientation")] = "+"

        sub_annotation_list.append(sub_annotation)

    if not sub_annotation_list:
        return annotation.reset_index(drop=True)

    inverted_annotation = pd.concat(sub_annotation_list)
    inverted_annotation.reset_index(inplace=True, drop=True)

    return inverted_annotation


def process_cigar(cigar: str, min_indel: int, max_indel: int) -> tuple:
    """Count CIGAR events: (= bases, X bases, insertions, deletions).

    Only indels with length in [min_indel, max_indel] are counted as events.
    """
    # symbol: =, X, I, D
    match_base = 0
    mismatch_base = 0
    insert_event = 0
    delete_event = 0
    num = ""
    for i in cigar:
        if i not in ["=", "X", "I", "D"]:
            num += i
        else:
            if i == "=":
                match_base += int(num)
            elif i == "X":
                mismatch_base += int(num)
            elif i == "I":
                if min_indel <= int(num) <= max_indel:
                    insert_event += 1
            elif i == "D":
                if min_indel <= int(num) <= max_indel:
                    delete_event += 1
            num = ""

    return match_base, mismatch_base, insert_event, delete_event


def _identity_from_cigar(cigar: str, min_indel: int, max_indel: int) -> float:
    """Sequence identity (%) from a cigar, guarding against empty alignments."""
    match_base, mismatch_base, insert_event, delete_event = process_cigar(cigar, min_indel, max_indel)
    denominator = match_base + mismatch_base + insert_event + delete_event
    if denominator == 0:
        # nothing aligned (e.g. an all-indel alignment) -> no identity
        return 0.0
    return match_base / denominator * 100


def calculate_identity_precisely(task: tuple) -> tuple:
    """Sequence identity (%) between two windows, aligned both ways.

    In both directions the *unextended* window is the query and the *extended*
    window is the target, so the extension is usable as flanking context.
    """
    window1, window2, seq1, seq2, seq1_extend, seq2_extend, min_indel, max_indel = task

    if seq1 is None or seq2 is None:
        return None, None, None

    if window1 == window2:
        return window1, window2, 100

    alignment = edlib.align(seq1, seq2_extend, mode="HW", task="path")
    id1 = _identity_from_cigar(alignment["cigar"], min_indel, max_indel)

    alignment = edlib.align(seq2, seq1_extend, mode="HW", task="path")
    id2 = _identity_from_cigar(alignment["cigar"], min_indel, max_indel)

    return window1, window2, max(id1, id2)


def run_identity(cfg: dict[str, Any]) -> None:
    prefix: str = cfg["prefix"]
    output: str = cfg["output"]
    window_size: int = int(cfg.get("window_size", 100))
    threads: int = int(cfg.get("threads", 8))
    mode: str = cfg.get("mode", "raw")
    min_indel: int = int(cfg.get("min_indel", 0))
    max_indel: int = int(cfg.get("max_indel", 0))

    if window_size < 1:
        raise ValueError(f"--window-size must be >= 1, got {window_size}")
    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}")
    if mode not in ("raw", "invert"):
        raise ValueError(f"--mode must be 'raw' or 'invert', got {mode!r}")
    if min_indel < 0:
        raise ValueError(f"--min-indel must be >= 0, got {min_indel}")
    if max_indel < min_indel:
        raise ValueError(f"--max-indel ({max_indel}) must be >= --min-indel ({min_indel})")

    anno_path = Path(f"{prefix}.annotation.tsv")
    if not anno_path.exists():
        raise FileNotFoundError(f"Required input file not found: {anno_path}")

    out_parent = Path(output).parent
    if str(out_parent):
        out_parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"mode: {mode}")

    # read files
    annotation = read_file(prefix)
    seq_names = list(annotation["chrom"].unique())

    if mode == "invert":
        logger.info("inverting annotation")
        annotation = invert_annotation(annotation)

    # a single pool is reused for every stage and every sequence instead of
    # spawning a fresh Pool(threads) three times per sequence
    pool_ctx = Pool(threads) if threads > 1 else _SerialPool()
    with pool_ctx as pool:
        for seq in seq_names:
            sub_annotation = annotation[annotation["chrom"] == seq].reset_index(drop=True)
            if sub_annotation.empty:
                logger.warning(f"no annotated copies for {seq}, skipping")
                continue
            sub_annotation["window"] = sub_annotation.index // window_size
            window_num = int(sub_annotation["window"].max()) + 1

            # annotation.tsv coordinates are 1-based closed; BED output is 0-based half-open
            window2start = {i: sub_annotation[sub_annotation["window"] == i]["start"].min() - 1 for i in range(window_num)}
            window2end = {i: sub_annotation[sub_annotation["window"] == i]["end"].max() for i in range(window_num)}

            # group the rows per window once, in the parent, so the workers only
            # receive the small per-window lists (not the whole annotation frame)
            window_rows: dict[int, list[tuple[str, str]]] = {}
            for window, group in sub_annotation.groupby("window", sort=False):
                window_rows[int(window)] = list(zip(group["sequence"], group["orientation"]))

            tasks = [(i, window_rows.get(i, []), window_size) for i in range(window_num)]
            # get motifs for each window
            result = list(tqdm(pool.imap(get_motifs, tasks), total=len(tasks), desc="building motifs"))

            motifs_window = [result[i][0] for i in range(len(result))]
            raw_motifs_window = [result[i][1] for i in range(len(result))]

            tasks = [(i, raw_motifs_window) for i in range(window_num)]
            motifs_extended_window = list(tqdm(pool.imap(extend_motifs, tasks), total=len(tasks), desc="extending motifs"))

            # generate tasks
            tasks = []
            for i in range(window_num):
                for j in range(i, window_num):
                    tasks.append((i, j, motifs_window[i], motifs_window[j], motifs_extended_window[i], motifs_extended_window[j], min_indel, max_indel))
            # calculate identity matrix
            identity_matrix = list(tqdm(pool.imap(calculate_identity_precisely, tasks), total=len(tasks), desc="calculating identity"))

            # process the identity matrix
            identity_matrix = pd.DataFrame(identity_matrix, columns=["window1", "window2", "perID_by_events"])
            identity_matrix = identity_matrix.dropna()
            identity_matrix["query_name"] = seq
            identity_matrix["reference_name"] = seq
            identity_matrix["query_start"] = identity_matrix["window1"].map(window2start)
            identity_matrix["query_end"] = identity_matrix["window1"].map(window2end)
            identity_matrix["reference_start"] = identity_matrix["window2"].map(window2start)
            identity_matrix["reference_end"] = identity_matrix["window2"].map(window2end)
            identity_matrix = identity_matrix[["query_name", "query_start", "query_end", "reference_name", "reference_start", "reference_end", "perID_by_events"]]

            # save the identity matrix
            safe_seq = str(seq).replace("/", "_")
            filename = f"{output}_{safe_seq}.bed"
            with open(filename, "w") as f:
                f.write("#" + "\t".join(identity_matrix.columns) + "\n")
                identity_matrix.to_csv(f, sep="\t", index=False, header=False)
            logger.info(f"Wrote {filename}")
