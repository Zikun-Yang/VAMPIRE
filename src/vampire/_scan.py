from __future__ import annotations

import csv
import gzip
import logging
import os
import shutil
import time
from importlib.resources import files
from pathlib import Path
from typing import Any, Iterator

import numpy as np
from Bio import SeqIO

from vampire._color import motif_to_rgb_str
from vampire._core import (
    compressed_distance_array as _rust_compressed_distance_array,
    scan_sequences as _rust_scan_sequences,
)

logger = logging.getLogger(__name__)

_BATCH_TARGET_BASES = 256 * 1024 * 1024  # ~256 MB decoded DNA per Rayon batch
_GPU_BATCH_TARGET_BASES = 512 * 1024 * 1024  # ~512 MB decoded DNA per GPU batch

_HEADERS: dict[str, list[str]] = {
    "brief": ["chrom", "start", "end", "period", "copyNumber", "score", "motif"],
    "trf": [
        "chrom",
        "start",
        "end",
        "period",
        "copyNumber",
        "consensusSize",
        "percentMatches",
        "percentIndels",
        "score",
        "A",
        "C",
        "G",
        "T",
        "entropy",
        "motif",
        "sequence",
        "cigar",
    ],
    "bed": [
        "chrom",
        "start",
        "end",
        "motif",
        "pseudoScore",
        "strand",
        "thickStart",
        "thickEnd",
        "itemRgb",
        "blockCount",
        "blockSizes",
        "blockStarts",
        "period",
        "copyNumber",
        "percentMatches",
        "percentIndels",
        "score",
        "A",
        "C",
        "G",
        "T",
        "entropy",
        "sequence",
        "cigar",
    ],
}

_BED12_PLUS1_AUTOSQL = """table vampireTrBed12Plus1
"VAMPIRE tandem repeat annotation (BED12+1 with full motif)"
    (
    string chrom;      "Reference sequence chromosome or scaffold"
    uint   chromStart; "Start position in chromosome (0-based)"
    uint   chromEnd;   "End position in chromosome"
    string name;       "Compact display label: motif_summary|periodbp|copyNumber"
    uint   score;      "Clamped alignment score (0-1000)"
    char[1] strand;    "Not applicable (.)"
    uint   thickStart; "Start position (same as chromStart)"
    uint   thickEnd;   "End position (same as chromEnd)"
    uint   itemRgb;    "RGB color derived from circular multi-scale k-mer embedding"
    int    blockCount; "Number of blocks (1)"
    int[blockCount] blockSizes;  "Block span lengths"
    int[blockCount] chromStarts; "Block start offsets relative to chromStart (0)"
    lstring motif;     "Full untruncated tandem repeat motif sequence"
    )
"""


def _open_fasta_text(fasta_path: str):
    if fasta_path.endswith(".gz"):
        return gzip.open(fasta_path, "rt", encoding="utf-8")
    return open(fasta_path, "rt", encoding="utf-8")


def _iter_fasta_batches(
    fasta_path: str,
    max_batch_bases: int = _BATCH_TARGET_BASES,
) -> Iterator[list[tuple[str, str]]]:
    """Stream FASTA records (plain or .gz) into memory-bounded batches."""
    batch: list[tuple[str, str]] = []
    batch_bases = 0
    with _open_fasta_text(fasta_path) as handle:
        for record in SeqIO.parse(handle, "fasta"):
            seq_str = str(record.seq).upper()
            seq_len = len(seq_str)
            if batch and batch_bases + seq_len > max_batch_bases:
                yield batch
                batch = []
                batch_bases = 0
            batch.append((record.id, seq_str))
            batch_bases += seq_len
            if batch_bases >= max_batch_bases:
                yield batch
                batch = []
                batch_bases = 0
    if batch:
        yield batch


def _format_hit_row(hit: Any, fmt: str) -> list[Any]:
    copy_str = f"{hit.copy_number:.2f}"
    entropy_str = f"{hit.entropy:.2f}"
    a_pct, c_pct, g_pct, t_pct = hit.nt_counts
    match fmt:
        case "brief":
            return [
                hit.chrom,
                hit.start,
                hit.end,
                hit.period,
                copy_str,
                hit.score,
                hit.motif,
            ]
        case "trf":
            return [
                hit.chrom,
                hit.start,
                hit.end,
                hit.period,
                copy_str,
                hit.consensus_size,
                hit.percent_matches,
                hit.percent_indels,
                hit.score,
                a_pct,
                c_pct,
                g_pct,
                t_pct,
                entropy_str,
                hit.motif,
                hit.sequence,
                hit.cigar,
            ]
        case "bed":
            span = hit.end - hit.start + 1
            pseudo_score = min(1000, max(0, int(hit.score)))
            bed_start = hit.start - 1
            return [
                hit.chrom,
                bed_start,
                hit.end,
                hit.motif,
                pseudo_score,
                ".",
                bed_start,
                hit.end,
                motif_to_rgb_str(hit.motif),
                1,
                span,
                0,
                hit.period,
                copy_str,
                hit.percent_matches,
                hit.percent_indels,
                hit.score,
                a_pct,
                c_pct,
                g_pct,
                t_pct,
                entropy_str,
                hit.sequence,
                hit.cigar,
            ]
        case _:
            raise ValueError(f"Unsupported output format: {fmt!r}")


def _format_bed12_row(hit: Any) -> list[Any]:
    span = hit.end - hit.start + 1
    bed_start = hit.start - 1
    if len(hit.motif) > 10:
        flank = min(6, (len(hit.motif) - 1) // 2)
        motif_disp = f"{hit.motif[:flank]}...{hit.motif[-flank:]}"
    else:
        motif_disp = hit.motif
    name = f"{motif_disp}|{hit.period}bp|{hit.copy_number:.2f}"
    pseudo_score = min(1000, max(0, int(hit.score)))
    return [
        hit.chrom,
        bed_start,
        hit.end,
        name,
        pseudo_score,
        ".",
        bed_start,
        hit.end,
        motif_to_rgb_str(hit.motif),
        1,
        span,
        0,
        hit.motif,
    ]


def run_scan(cfg: dict[str, Any]) -> None:
    """Run VAMPIRE scan v2 in memory via Rust/Rayon with zero intermediate TSVs.

    Generates:
        - ``<prefix>.tsv`` (and ``<prefix>.bed`` + ``<prefix>.as`` when ``--format bed``)
        - ``<prefix>.web_summary.html`` (when ``--skip-report`` is False and hits > 0)
        - ``<prefix>.log``
    """
    job_dir = cfg["job_dir"]
    match_score = int(cfg["match_score"])
    mismatch_penalty = int(cfg["mismatch_penalty"])
    gap_open_penalty = int(cfg["gap_open_penalty"])
    gap_extend_penalty = int(cfg["gap_extend_penalty"])

    if match_score <= 0:
        msg = f"Match score must be a positive integer (> 0), got {match_score}"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)
    if mismatch_penalty < 0 or gap_open_penalty < 0 or gap_extend_penalty < 0:
        msg = (
            "Mismatch penalty, gap open penalty, and gap extend penalty "
            "must be non-negative integers"
        )
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    seq_win_size = int(cfg["seq_win_size"])
    seq_ovlp_size = int(cfg["seq_ovlp_size"])
    if seq_win_size < 1:
        msg = f"Sequence window size must be >= 1, got {seq_win_size}"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)
    if seq_ovlp_size < 0:
        msg = f"Sequence overlap size must be >= 0, got {seq_ovlp_size}"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)
    if seq_win_size <= seq_ovlp_size:
        msg = "Sequence window size must be greater than overlap size"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    threads = int(cfg["threads"])
    if threads < 1:
        msg = "Number of threads must be >= 1"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    max_period = int(cfg["max_period"])
    if max_period < 1:
        msg = "Maximum period must be >= 1"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    min_score = int(cfg["min_score"])
    if min_score < 0:
        msg = "Minimum alignment score must be >= 0"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    min_copy = float(cfg["min_copy"])
    if min_copy < 1.0:
        msg = "Minimum copy number must be >= 1.0"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    secondary = float(cfg["secondary"])
    if not (0.0 <= secondary <= 1.0):
        msg = "Secondary threshold must be between 0.0 and 1.0"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    fmt = cfg["format"]
    if fmt not in _HEADERS:
        raise ValueError(f"Unsupported format {fmt!r}; expected one of {list(_HEADERS)}")
    header = _HEADERS[fmt]

    ksizes = [int(k) for k in cfg["ksize"]]
    if not ksizes or any(k < 2 or k > 31 for k in ksizes):
        msg = f"k-mer sizes must be integers in [2, 31], got {ksizes}"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)

    min_smoothness = int(cfg["min_smoothness"])
    if not (0 <= min_smoothness <= 100):
        msg = f"Minimum smoothness must be in [0, 100], got {min_smoothness}"
        logger.error(f"ERROR: {msg}")
        raise ValueError(msg)
    collect_stats = not bool(cfg.get("skip_report", False))
    save_distance = os.getenv("VAMPIRE_SAVE_DISTANCE") == "1"
    distance_dir: Path | None = None
    if save_distance:
        distance_dir = Path(job_dir) / "distance"
        distance_dir.mkdir(parents=True, exist_ok=True)
        max_dist = int(cfg["max_period"]) * 4

    start_time = time.time()
    logger.info(f"{cfg['threads']} cores are used")

    prefix_path = Path(cfg["prefix"])
    prefix_path.parent.mkdir(parents=True, exist_ok=True)
    final_results_dst = f"{cfg['prefix']}.tsv"
    bed_dst = f"{cfg['prefix']}.bed"
    as_dst = f"{cfg['prefix']}.as"

    total_hits = 0
    total_raw_trs = 0
    total_polished_trs = 0
    merged_histograms: dict[int, list[int]] = {k: [0] * 101 for k in ksizes}
    fasta_metainfo: dict[str, int] = {}
    hit_entropies: list[float] = []
    hit_pct_matches: list[int] = []
    hit_pct_indels: list[int] = []

    bed_file = (
        open(bed_dst, "w", newline="", encoding="utf-8") if fmt == "bed" else None
    )
    try:
        with open(final_results_dst, "w", newline="", encoding="utf-8") as tsv_file:
            tsv_writer = csv.writer(tsv_file, delimiter="\t", lineterminator="\n")
            tsv_writer.writerow(header)
            bed_writer = (
                csv.writer(bed_file, delimiter="\t", lineterminator="\n")
                if bed_file is not None
                else None
            )

            batch_mb_env = os.getenv("VAMPIRE_SCAN_BATCH_MB")
            if batch_mb_env and batch_mb_env.isdigit() and int(batch_mb_env) > 0:
                batch_target_bases = int(batch_mb_env) * 1024 * 1024
            elif bool(cfg.get("gpu", False)):
                batch_target_bases = _GPU_BATCH_TARGET_BASES
            else:
                batch_target_bases = _BATCH_TARGET_BASES

            for batch_idx, batch in enumerate(
                _iter_fasta_batches(cfg["input"], batch_target_bases), start=1
            ):
                if save_distance and distance_dir is not None:
                    for chrom, seq_str in batch:
                        safe_chrom = chrom.replace("/", "_")
                        for k in ksizes:
                            arr = np.asarray(
                                _rust_compressed_distance_array(seq_str, k, max_dist),
                                dtype=np.float32,
                            )
                            np.save(distance_dir / f"{safe_chrom}-{k}.npy", arr)
                if collect_stats:
                    for chrom, seq in batch:
                        fasta_metainfo[chrom] = len(seq)

                hits, stats = _rust_scan_sequences(
                    batch,
                    ksizes=ksizes,
                    max_period=max_period,
                    min_smoothness=int(cfg["min_smoothness"]),
                    seq_win_size=seq_win_size,
                    seq_ovlp_size=seq_ovlp_size,
                    match_score=match_score,
                    mismatch_penalty=mismatch_penalty,
                    gap_open_penalty=gap_open_penalty,
                    gap_extend_penalty=gap_extend_penalty,
                    min_score=min_score,
                    min_copy=min_copy,
                    secondary=secondary,
                    skip_cigar=bool(cfg["skip_cigar"]),
                    threads=threads,
                    collect_stats=collect_stats,
                    gpu=bool(cfg.get("gpu", False)),
                    gpu_strict=bool(cfg.get("gpu_strict", False)),
                )

                total_raw_trs += stats.n_raw_trs
                total_polished_trs += stats.n_polished_trs
                if collect_stats:
                    for k, hist in stats.smoothness_histograms:
                        target = merged_histograms.setdefault(k, [0] * 101)
                        for idx, count in enumerate(hist):
                            target[idx] += int(count)

                tsv_rows = [_format_hit_row(h, fmt) for h in hits]
                tsv_writer.writerows(tsv_rows)
                if bed_writer is not None:
                    bed_writer.writerows(_format_bed12_row(h) for h in hits)

                if collect_stats:
                    for h in hits:
                        hit_entropies.append(float(h.entropy))
                        hit_pct_matches.append(int(h.percent_matches))
                        hit_pct_indels.append(int(h.percent_indels))

                total_hits += len(hits)
                logger.debug(
                    f"Batch {batch_idx}: {len(batch)} contig(s), {len(hits)} call(s)"
                )
    finally:
        if bed_file is not None:
            bed_file.close()

    logger.info(
        f"Generated final annotation: {final_results_dst} ({total_hits} calls)"
    )
    if fmt == "bed":
        Path(as_dst).write_text(_BED12_PLUS1_AUTOSQL, encoding="utf-8")
        logger.info(f"Generated bed file: {bed_dst}")
        logger.info(f"Generated AutoSql schema: {as_dst}")

    time_used = round(time.time() - start_time, 2)
    logger.info(f"Time used: {time_used:.2f} seconds")

    if not cfg.get("skip_report", False) and total_hits > 0:
        from vampire._report_utils import make_report, make_stats

        cfg["time_used"] = time_used
        cfg["subcommand"] = "scan"
        cfg["final_results_path"] = final_results_dst
        cfg["scan_stats"] = {
            "n_raw_trs": total_raw_trs,
            "n_polished_trs": total_polished_trs,
            "smoothness_histograms": merged_histograms,
            "fasta_metainfo": fasta_metainfo,
            "entropies": hit_entropies,
            "percent_matches": hit_pct_matches,
            "percent_indels": hit_pct_indels,
        }
        data = make_stats(cfg)
        make_report(
            job_dir,
            str(files("vampire.resources").joinpath("scan_web_summary_template.html")),
            data,
        )
        web_summary_src = f"{job_dir}/web_summary.html"
        web_summary_dst = f"{cfg['prefix']}.web_summary.html"
        shutil.copy2(web_summary_src, web_summary_dst)
        logger.info(f"Generated web summary: {web_summary_dst}")
    else:
        if total_hits == 0:
            logger.info("No tandem repeat detected. Skipping report generation")
        else:
            logger.info("Skipping report generation")

    logger.info("Bye.")
    log_src = Path(job_dir) / "log.log"
    if log_src.exists():
        shutil.copy2(log_src, f"{cfg['prefix']}.log")
