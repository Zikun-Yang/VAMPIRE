"""Calculate windowed identity matrices for TR sequences annotated by ``vampire anno``.

Input files (produced by ``vampire anno``):
    - <prefix>.annotation.tsv : chrom, length, start, end, motif(id), orientation, sequence, score, cigar
        Coordinates in this file are 1-based, closed intervals; ``sequence`` is always
        on the genomic forward strand.

Output files (one per sequence):
    - <output>_<seq>.bed : window-pair identity matrix in BED-like format
        (0-based, half-open coordinates; perID_by_events in percent)

To preserve smooth phase-aligned heatmaps across periodic tandem repeats (such as
centromeric HORs), each target window is extended with adjacent flanking context and
localized via infix alignment (``edlib HW``), then refined with global alignment
(``NW``) subject to two anti-leakage guards:
  1. Adjacent pairs ``(i, i + 1)`` clip the shared boundary flank so a window never
     aligns to its own sequence inside its neighbor's extension.
  2. The localized target span must overlap the target's core window by at least 50%
     of ``min(len(query), len(core))``; otherwise alignment falls back to the core only.

Strand modes:
    - ``raw``    : forward genomic sequence vs. forward genomic sequence.
    - ``invert`` : strand-invariant ``max(fwd vs fwd, rc(query) vs fwd)`` at true
                   genomic coordinates (never mutates or flips intervals in-place).
"""

import logging
import multiprocessing
import re
from pathlib import Path
from typing import Any

import edlib
import pandas as pd
import parasail
from tqdm import tqdm

from vampire._utils import rc

logger = logging.getLogger(__name__)

Pool = multiprocessing.get_context("spawn").Pool

_PARASAIL_MATRIX = parasail.matrix_create("ACGTN", 2, -4)
_PARASAIL_MAX_LEN = 2000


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
    """Build the true genomic forward-strand sequence of one window.

    ``task`` is ``(window, rows, window_size)`` where ``rows`` is a list of
    ``(sequence, orientation)`` tuples in genomic order. Because
    ``annotation.tsv`` always stores ``sequence`` on the genomic forward strand,
    concatenating the copies preserves exact genomic DNA without chimeric
    mixed-strand artifacts.

    Returns ``(seq, (copy_list, direction_list))``; ``seq`` is ``None`` when
    the window contains fewer than ``0.5 * window_size`` annotated copies.
    """
    _window, rows, window_size = task
    if len(rows) < 0.5 * window_size:
        return None, (None, None)

    motif = [seq for seq, _ in rows]
    motif_direction = [orientation for _, orientation in rows]
    seq = "".join(motif)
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


def _build_window_flanks(window: int, raw_motifs_window: list[tuple]) -> tuple[str, str, str] | None:
    """Return ``(left_flank, core_seq, right_flank)`` for ``window`` (or ``None``)."""
    cur = raw_motifs_window[window]
    if cur[0] is None:
        return None
    core_seq = "".join(cur[0])
    left_flank = ""
    if window > 0 and raw_motifs_window[window - 1][0] is not None and len(raw_motifs_window[window - 1][0]) >= 2:
        prev_copies = raw_motifs_window[window - 1][0]
        left_flank = "".join(prev_copies[len(prev_copies) // 2 :])
    right_flank = ""
    if (
        window < len(raw_motifs_window) - 1
        and raw_motifs_window[window + 1][0] is not None
        and len(raw_motifs_window[window + 1][0]) >= 2
    ):
        next_copies = raw_motifs_window[window + 1][0]
        right_flank = "".join(next_copies[: len(next_copies) // 2])
    return left_flank, core_seq, right_flank


def extend_motifs(task: tuple) -> str | None:
    """Build the extended forward-strand window sequence used as the alignment target."""
    window, raw_motifs_window = task
    flanks = _build_window_flanks(window, raw_motifs_window)
    if flanks is None:
        return None
    left_flank, core_seq, right_flank = flanks
    return left_flank + core_seq + right_flank


def process_cigar(cigar: str, min_indel: int, max_indel: int) -> tuple:
    """Count CIGAR events: (= bases, X bases, insertions, deletions).

    Only indels whose length satisfies ``min_indel <= len <= max_indel`` are
    counted as events. Setting ``max_indel == -1`` removes the upper bound
    (counting all indels of length ``>= max(1, min_indel)``). Setting both
    ``min_indel == 0`` and ``max_indel == 0`` disables counting indels.
    """
    match_base = 0
    mismatch_base = 0
    insert_event = 0
    delete_event = 0
    num = ""
    indels_enabled = not (min_indel == 0 and max_indel == 0)
    lo = max(1, min_indel)
    for ch in cigar:
        if ch not in ("=", "X", "I", "D"):
            num += ch
        else:
            val = int(num)
            if ch == "=":
                match_base += val
            elif ch == "X":
                mismatch_base += val
            elif ch == "I":
                if indels_enabled and val >= lo and (max_indel < 0 or val <= max_indel):
                    insert_event += 1
            elif ch == "D":
                if indels_enabled and val >= lo and (max_indel < 0 or val <= max_indel):
                    delete_event += 1
            num = ""

    return match_base, mismatch_base, insert_event, delete_event


def _identity_from_cigar(cigar: str, min_indel: int, max_indel: int) -> float:
    """Sequence identity (%) from a cigar, guarding against empty alignments."""
    match_base, mismatch_base, insert_event, delete_event = process_cigar(cigar, min_indel, max_indel)
    denominator = match_base + mismatch_base + insert_event + delete_event
    if denominator == 0:
        return 0.0
    return match_base / denominator * 100.0


def _edge_ins_count(cigar: str) -> tuple[int, int]:
    """Count insertion bases inside leading/trailing unanchored zones of an HW CIGAR."""
    ops = [(int(n), op) for n, op in re.findall(r"(\d+)([=XID])", cigar)]
    if not ops:
        return 0, 0
    lead_i = 0
    for n, op in ops:
        if op == "=" and n >= 4:
            break
        if op == "I":
            lead_i += n
    trail_i = 0
    for n, op in reversed(ops):
        if op == "=" and n >= 4:
            break
        if op == "I":
            trail_i += n
    return lead_i, trail_i


def _global_nw_cigar(query: str, target: str) -> str:
    """Global NW alignment CIGAR: affine-gap parasail for <=2 kb, bit-parallel edlib for huge windows."""
    if query == target:
        return f"{len(query)}=" if query else ""
    if max(len(query), len(target)) <= _PARASAIL_MAX_LEN:
        res = parasail.nw_trace_striped_sat(query, target, 7, 4, _PARASAIL_MATRIX)
        return res.cigar.decode.decode("ascii")
    return edlib.align(query, target, mode="NW", task="path")["cigar"]


def _align_query_to_target(
    query: str,
    target_ext: str,
    core_start: int | None,
    core_end: int | None,
    min_indel: int,
    max_indel: int,
) -> float:
    """Align ``query`` into ``target_ext`` with core-overlap guard and global NW refinement."""
    if not query or not target_ext:
        return 0.0
    aln = edlib.align(query, target_ext, mode="HW", task="path")
    locs = aln["locations"] or []

    if core_start is not None and core_end is not None:
        core_len = core_end - core_start
        min_ovlp = 0.5 * min(len(query), core_len)
        best_loc = None
        best_ovlp = -1
        for s, e_incl in locs:
            ovlp = max(0, min(e_incl + 1, core_end) - max(s, core_start))
            if ovlp > best_ovlp:
                best_ovlp = ovlp
                best_loc = (s, e_incl)
        if best_loc is None or best_ovlp < min_ovlp:
            cigar = _global_nw_cigar(query, target_ext[core_start:core_end])
            return _identity_from_cigar(cigar, min_indel, max_indel)
        if aln["editDistance"] == 0:
            return 100.0
        t_s, t_e_incl = best_loc
    else:
        if aln["editDistance"] == 0:
            return 100.0
        if not locs:
            return _identity_from_cigar(aln["cigar"], min_indel, max_indel)
        t_s, t_e_incl = locs[0]

    t_e = t_e_incl + 1
    # edlib returns aln["cigar"] strictly for locs[0]; only expand edge insertions
    # when the selected location is locs[0] and shorter than query.
    if locs and (t_s, t_e_incl) == locs[0] and (t_e - t_s) < len(query):
        lead_i, trail_i = _edge_ins_count(aln["cigar"])
        if lead_i > 0:
            t_s = max(0, t_s - lead_i)
        if trail_i > 0:
            t_e = min(len(target_ext), t_e + trail_i)

    cigar = _global_nw_cigar(query, target_ext[t_s:t_e])
    return _identity_from_cigar(cigar, min_indel, max_indel)


def _unpack_ext(ext: str | tuple | None) -> tuple[str | None, int | None, int | None]:
    if isinstance(ext, tuple):
        return ext[0], ext[1], ext[2]
    return ext, None, None


def calculate_identity_precisely(task: tuple) -> tuple:
    """Sequence identity (%) between two windows, aligned symmetrically both ways.

    Supports both the legacy 8-tuple
    ``(w1, w2, seq1, seq2, seq1_ext, seq2_ext, min_indel, max_indel)``
    and the 9-tuple adding ``mode`` (``'raw'`` or ``'invert'``) and optional
    ``(ext_seq, core_start, core_end)`` target descriptors.
    """
    if len(task) == 8:
        window1, window2, seq1, seq2, ext1, ext2, min_indel, max_indel = task
        mode = "raw"
    else:
        window1, window2, seq1, seq2, ext1, ext2, min_indel, max_indel, mode = task

    if seq1 is None or seq2 is None:
        return None, None, None

    if window1 == window2:
        return window1, window2, 100.0

    ext1_seq, c1_s, c1_e = _unpack_ext(ext1)
    ext2_seq, c2_s, c2_e = _unpack_ext(ext2)

    id1 = _align_query_to_target(seq1, ext2_seq, c2_s, c2_e, min_indel, max_indel)
    id2 = _align_query_to_target(seq2, ext1_seq, c1_s, c1_e, min_indel, max_indel)
    best = max(id1, id2)

    if mode == "invert":
        rc1 = rc(seq1)
        rc2 = rc(seq2)
        id1_rc = _align_query_to_target(rc1, ext2_seq, c2_s, c2_e, min_indel, max_indel)
        id2_rc = _align_query_to_target(rc2, ext1_seq, c1_s, c1_e, min_indel, max_indel)
        best = max(best, id1_rc, id2_rc)

    return window1, window2, best


def _resolve_indel_bounds(min_indel: int, max_indel: int | None) -> tuple[int, int]:
    """Validate and normalize ``(min_indel, max_indel)``.

    - ``max_indel is None``: defaults to ``0`` when ``min_indel == 0`` (indels
      disabled), or ``-1`` (unlimited) when ``min_indel > 0``.
    - ``max_indel == -1``: unlimited upper bound (counts all indels >= ``max(1, min_indel)``).
    """
    if min_indel < 0:
        raise ValueError(f"--min-indel must be >= 0, got {min_indel}")
    if max_indel is None:
        max_indel = 0 if min_indel == 0 else -1
    if max_indel < -1:
        raise ValueError(f"--max-indel must be >= 0 or -1 (unlimited), got {max_indel}")
    if max_indel >= 0 and max_indel < min_indel:
        raise ValueError(f"--max-indel ({max_indel}) must be >= --min-indel ({min_indel})")
    return min_indel, max_indel


def run_identity(cfg: dict[str, Any]) -> None:
    prefix: str = cfg["prefix"]
    output: str = cfg["output"]
    window_size: int = int(cfg.get("window_size", 100))
    threads: int = int(cfg.get("threads", 8))
    mode: str = cfg.get("mode", "raw")
    min_indel_raw = int(cfg.get("min_indel", 0))
    max_indel_raw = cfg.get("max_indel", None)
    max_indel_val = None if max_indel_raw is None else int(max_indel_raw)

    if window_size < 1:
        raise ValueError(f"--window-size must be >= 1, got {window_size}")
    if threads < 1:
        raise ValueError(f"--threads must be >= 1, got {threads}")
    if mode not in ("raw", "invert"):
        raise ValueError(f"--mode must be 'raw' or 'invert', got {mode!r}")
    min_indel, max_indel = _resolve_indel_bounds(min_indel_raw, max_indel_val)

    anno_path = Path(f"{prefix}.annotation.tsv")
    if not anno_path.exists():
        raise FileNotFoundError(f"Required input file not found: {anno_path}")

    out_parent = Path(output).parent
    if str(out_parent):
        out_parent.mkdir(parents=True, exist_ok=True)

    logger.info(f"mode: {mode} (min_indel={min_indel}, max_indel={max_indel})")

    annotation = read_file(prefix)
    seq_names = list(annotation["chrom"].unique())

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
            window2start = {
                i: int(sub_annotation[sub_annotation["window"] == i]["start"].min()) - 1
                for i in range(window_num)
            }
            window2end = {
                i: int(sub_annotation[sub_annotation["window"] == i]["end"].max())
                for i in range(window_num)
            }

            window_rows: dict[int, list[tuple[str, str]]] = {}
            for window, group in sub_annotation.groupby("window", sort=False):
                window_rows[int(window)] = list(zip(group["sequence"], group["orientation"]))

            tasks = [(i, window_rows.get(i, []), window_size) for i in range(window_num)]
            result = list(
                tqdm(pool.imap(get_motifs, tasks), total=len(tasks), desc="building motifs")
            )

            motifs_window = [result[i][0] for i in range(len(result))]
            raw_motifs_window = [result[i][1] for i in range(len(result))]

            # Precompute (left_flank, core, right_flank) for each valid window so
            # adjacent pairs (i, i + 1) can clip the shared boundary flank cleanly.
            window_flanks = [_build_window_flanks(i, raw_motifs_window) for i in range(window_num)]

            if all(m is None for m in motifs_window):
                logger.warning(
                    f"sequence {seq} has {len(sub_annotation)} annotated copies (< 0.5 * window_size={window_size}); "
                    "writing empty identity BED (consider lowering -w/--window-size)"
                )

            pair_tasks = []
            for i in range(window_num):
                for j in range(i, window_num):
                    fi = window_flanks[i]
                    fj = window_flanks[j]
                    if fi is None or fj is None:
                        pair_tasks.append((i, j, None, None, None, None, min_indel, max_indel, mode))
                        continue
                    li, ci, ri = fi
                    lj, cj, rj = fj
                    if j == i + 1:
                        # Clip shared boundary flank so adjacent windows never align to themselves
                        ext_i = (li + ci, len(li), len(li) + len(ci))
                        ext_j = (cj + rj, 0, len(cj))
                    else:
                        ext_i = (li + ci + ri, len(li), len(li) + len(ci))
                        ext_j = (lj + cj + rj, len(lj), len(lj) + len(cj))
                    pair_tasks.append(
                        (i, j, motifs_window[i], motifs_window[j], ext_i, ext_j, min_indel, max_indel, mode)
                    )

            identity_matrix = list(
                tqdm(
                    pool.imap(calculate_identity_precisely, pair_tasks),
                    total=len(pair_tasks),
                    desc="calculating identity",
                )
            )

            identity_matrix = pd.DataFrame(
                identity_matrix, columns=["window1", "window2", "perID_by_events"]
            )
            identity_matrix = identity_matrix.dropna()
            identity_matrix["query_name"] = seq
            identity_matrix["reference_name"] = seq
            identity_matrix["query_start"] = identity_matrix["window1"].map(window2start)
            identity_matrix["query_end"] = identity_matrix["window1"].map(window2end)
            identity_matrix["reference_start"] = identity_matrix["window2"].map(window2start)
            identity_matrix["reference_end"] = identity_matrix["window2"].map(window2end)
            identity_matrix = identity_matrix[
                [
                    "query_name",
                    "query_start",
                    "query_end",
                    "reference_name",
                    "reference_start",
                    "reference_end",
                    "perID_by_events",
                ]
            ]

            safe_seq = str(seq).replace("/", "_")
            filename = f"{output}_{safe_seq}.bed"
            with open(filename, "w") as f:
                f.write("#" + "\t".join(identity_matrix.columns) + "\n")
                identity_matrix.to_csv(f, sep="\t", index=False, header=False)
            logger.info(f"Wrote {filename}")
