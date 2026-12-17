"""Tandem repeat sequence generator backed by the Rust ``vampire._core`` engine.

Provides:
- :func:`simulate_tr` — structured Python API returning :class:`PySimResult`
- :func:`run_generator` — CLI entry point streaming directly to FASTA/TSV/BED
- :class:`TR_singleMotif`, :class:`TR_multiMotif`, :func:`mutate` —
  backward-compatible wrappers preserving the v0.4 Python contracts
"""

from __future__ import annotations

import logging
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import polars as pl

from vampire import _core

logger = logging.getLogger(__name__)

VALID_MODES = ("block", "ordered", "interleaved", "hor", "pattern")
VALID_COORD_SYSTEMS = ("0-based", "1-based")
DEFAULT_LENGTH = 1000
DEFAULT_INDEL_RATIO = 0.2


# ---------------------------------------------------------------------------
# Validation & parameter normalization helpers
# ---------------------------------------------------------------------------


def _normalize_and_validate_motifs(motifs: Sequence[str]) -> list[str]:
    if not motifs:
        raise ValueError("motifs must not be empty")
    normalized: list[str] = []
    for i, raw in enumerate(motifs):
        if not isinstance(raw, str):
            raise ValueError(f"motif at index {i} must be a string")
        m = raw.upper()
        if not m:
            raise ValueError(f"motif at index {i} must not be empty")
        if not all(c in "ACGT" for c in m):
            raise ValueError(
                f"ERROR: Invalid characters in motif '{raw}' (only A, C, G, T are allowed)"
            )
        normalized.append(m)
    return normalized


def parse_pattern(pattern_str: str) -> list[tuple[int, bool, float]]:
    """Parse a pattern recipe like ``'0:20,1:10,-0:15'`` into ``(motif_id, is_rc, copies)``."""
    if not isinstance(pattern_str, str) or not pattern_str.strip():
        raise ValueError("pattern must be a non-empty string, e.g. '0:20,1:10,-0:15'")
    items: list[tuple[int, bool, float]] = []
    for raw_token in pattern_str.split(","):
        token = raw_token.strip()
        if not token:
            continue
        parts = token.split(":")
        if len(parts) != 2:
            raise ValueError(
                f"Invalid pattern token '{token}'; expected '<motif_index>:<copies>' (prefix '-' for reverse strand)"
            )
        idx_str, copies_str = parts[0].strip(), parts[1].strip()
        is_rc = False
        if idx_str.startswith("-"):
            is_rc = True
            idx_str = idx_str[1:]
        elif idx_str.startswith("+"):
            idx_str = idx_str[1:]
        if not idx_str.isdigit():
            raise ValueError(f"Invalid motif index in pattern token '{token}'")
        motif_id = int(idx_str)
        try:
            copies = float(copies_str)
        except ValueError as exc:
            raise ValueError(f"Invalid copy count in pattern token '{token}'") from exc
        if not math.isfinite(copies) or copies <= 0.0:
            raise ValueError(f"Copy count must be finite and > 0 in pattern token '{token}'")
        items.append((motif_id, is_rc, copies))
    if not items:
        raise ValueError("pattern produced no valid items")
    return items


def resolve_mutation_rates(
    *,
    mutation_rate: float | None = None,
    indel_ratio: float = DEFAULT_INDEL_RATIO,
    sub_rate: float | None = None,
    ins_rate: float | None = None,
    del_rate: float | None = None,
) -> tuple[float, float, float]:
    """Resolve shortcut or fine-grained mutation rates into ``(sub_rate, ins_rate, del_rate)``."""
    has_fine = any(v is not None for v in (sub_rate, ins_rate, del_rate))
    if has_fine and mutation_rate is not None:
        raise ValueError(
            "Cannot combine --mutation-rate with --sub-rate/--ins-rate/--del-rate; "
            "specify either shortcut mode (-r / --indel-ratio) or fine-grained rates."
        )

    if has_fine:
        s = 0.0 if sub_rate is None else float(sub_rate)
        i = 0.0 if ins_rate is None else float(ins_rate)
        d = 0.0 if del_rate is None else float(del_rate)
    else:
        r = 0.0 if mutation_rate is None else float(mutation_rate)
        f = float(indel_ratio)
        if not math.isfinite(r) or not (0.0 <= r <= 1.0):
            raise ValueError(f"mutation_rate must be in [0, 1] (got {r})")
        if not math.isfinite(f) or not (0.0 <= f <= 1.0):
            raise ValueError(f"indel_ratio must be in [0, 1] (got {f})")
        s = r * (1.0 - f)
        i = r * f * 0.5
        d = r * f * 0.5

    for label, val in (("sub_rate", s), ("ins_rate", i), ("del_rate", d)):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{label} must be in [0, 1] (got {val})")
    if s + d > 1.0 + 1e-12:
        raise ValueError(f"sub_rate + del_rate must be <= 1.0 (got {s} + {d} = {s + d})")
    return s, i, d


def _normalize_sim_args(
    *,
    motifs: Sequence[str],
    length: int | None,
    copy_number: float | None,
    mode: str,
    weights: Sequence[float] | None,
    blocks: int | None,
    min_block_copies: int,
    pattern: str | Sequence[tuple[int, bool, float]] | None,
    mutation_rate: float | None,
    indel_ratio: float,
    sub_rate: float | None,
    ins_rate: float | None,
    del_rate: float | None,
    indel_ext_prob: float,
    max_indel_len: int | None,
    ts_tv: float,
    keep_nonempty_copy: bool,
    revcomp_prob: float,
    num_seqs: int,
    length_sd: float,
    copy_sd: float,
    flank_left: int,
    flank_right: int,
    flank_gc: float,
    seed: int,
    name_prefix: str,
    threads: int,
) -> dict[str, Any]:
    norm_motifs = _normalize_and_validate_motifs(motifs)

    mode_lower = str(mode).lower()
    if mode_lower not in VALID_MODES:
        raise ValueError(f"Invalid mode '{mode}'; expected one of {VALID_MODES}")

    parsed_pattern: list[tuple[int, bool, float]] | None = None
    if pattern is not None:
        if mode_lower not in ("block", "pattern"):
            raise ValueError(
                f"Cannot combine --pattern with --mode {mode_lower}; use --mode pattern (or omit --mode)."
            )
        mode_lower = "pattern"
        if isinstance(pattern, str):
            parsed_pattern = parse_pattern(pattern)
        else:
            parsed_pattern = [(int(m), bool(rc), float(c)) for m, rc, c in pattern]
        if length is not None or copy_number is not None:
            raise ValueError("--pattern cannot be combined with --length or --copy-number")
    elif mode_lower == "pattern":
        raise ValueError("--mode pattern requires --pattern to be specified")

    if mode_lower != "pattern":
        if length is not None and copy_number is not None:
            raise ValueError("--length and --copy-number are mutually exclusive")
        if length is None and copy_number is None:
            length = DEFAULT_LENGTH
        if length is not None:
            if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
                raise ValueError(f"length must be a positive integer (got {length})")
        if copy_number is not None:
            copy_number = float(copy_number)
            if not math.isfinite(copy_number) or copy_number <= 0.0:
                raise ValueError(f"copy_number must be finite and > 0 (got {copy_number})")

    if length_sd < 0.0 or not math.isfinite(length_sd):
        raise ValueError(f"length_sd must be >= 0 (got {length_sd})")
    if copy_sd < 0.0 or not math.isfinite(copy_sd):
        raise ValueError(f"copy_sd must be >= 0 (got {copy_sd})")
    if length_sd > 0.0 and length is None:
        raise ValueError("--length-sd can only be used in length mode (-l/--length)")
    if copy_sd > 0.0 and copy_number is None:
        raise ValueError("--copy-sd can only be used in copy-number mode (-c/--copy-number)")

    norm_weights: list[float] | None = None
    if weights is not None:
        norm_weights = [float(w) for w in weights]
        if len(norm_weights) != len(norm_motifs):
            raise ValueError(
                f"weights length ({len(norm_weights)}) must match motifs length ({len(norm_motifs)})"
            )
        for i, w in enumerate(norm_weights):
            if not math.isfinite(w) or w <= 0.0:
                raise ValueError(f"weight at index {i} must be finite and > 0 (got {w})")

    if blocks is not None and blocks <= 0:
        raise ValueError(f"blocks must be >= 1 (got {blocks})")
    if min_block_copies <= 0:
        raise ValueError(f"min_block_copies must be >= 1 (got {min_block_copies})")

    s_rate, i_rate, d_rate = resolve_mutation_rates(
        mutation_rate=mutation_rate,
        indel_ratio=indel_ratio,
        sub_rate=sub_rate,
        ins_rate=ins_rate,
        del_rate=del_rate,
    )

    if not math.isfinite(indel_ext_prob) or not (0.0 <= indel_ext_prob < 0.95):
        raise ValueError(f"indel_ext_prob must be in [0, 0.95) (got {indel_ext_prob})")
    if max_indel_len is not None and max_indel_len <= 0:
        raise ValueError(f"max_indel_len must be >= 1 (got {max_indel_len})")
    if not math.isfinite(ts_tv) or ts_tv <= 0.0:
        raise ValueError(f"ts_tv must be finite and > 0 (got {ts_tv})")
    if not math.isfinite(revcomp_prob) or not (0.0 <= revcomp_prob <= 1.0):
        raise ValueError(f"revcomp_prob must be in [0, 1] (got {revcomp_prob})")
    if num_seqs <= 0:
        raise ValueError(f"num_seqs must be >= 1 (got {num_seqs})")
    if flank_left < 0 or flank_right < 0:
        raise ValueError(f"flank_left and flank_right must be >= 0 (got {flank_left}, {flank_right})")
    if not math.isfinite(flank_gc) or not (0.0 <= flank_gc <= 1.0):
        raise ValueError(f"flank_gc must be in [0, 1] (got {flank_gc})")
    if seed < 0:
        raise ValueError(f"seed must be >= 0 (got {seed})")
    if threads <= 0:
        raise ValueError(f"threads must be >= 1 (got {threads})")
    if not name_prefix:
        raise ValueError("name_prefix must not be empty")

    return {
        "motifs": norm_motifs,
        "length": length,
        "copy_number": copy_number,
        "mode": mode_lower,
        "weights": norm_weights,
        "blocks": blocks,
        "min_block_copies": int(min_block_copies),
        "pattern": parsed_pattern,
        "sub_rate": s_rate,
        "ins_rate": i_rate,
        "del_rate": d_rate,
        "indel_ext_prob": float(indel_ext_prob),
        "max_indel_len": max_indel_len,
        "ts_tv": float(ts_tv),
        "keep_nonempty_copy": bool(keep_nonempty_copy),
        "revcomp_prob": float(revcomp_prob),
        "num_seqs": int(num_seqs),
        "length_sd": float(length_sd),
        "copy_sd": float(copy_sd),
        "flank_left": int(flank_left),
        "flank_right": int(flank_right),
        "flank_gc": float(flank_gc),
        "seed": int(seed),
        "name_prefix": str(name_prefix),
        "threads": int(threads),
    }


def _expected_mean_indel_len(p_ext: float, max_indel_len: int | None) -> float:
    if p_ext <= 0.0:
        return 1.0
    if max_indel_len is None:
        return 1.0 / (1.0 - p_ext)
    return (1.0 - (p_ext ** max_indel_len)) / (1.0 - p_ext)


def _log_simulation_summary(
    stats: _core.PySimStats,
    params: dict[str, Any],
    elapsed_sec: float,
) -> None:
    s_rate = params["sub_rate"]
    i_rate = params["ins_rate"]
    d_rate = params["del_rate"]
    p_ext = params["indel_ext_prob"]
    max_indel = params["max_indel_len"]
    mu = _expected_mean_indel_len(p_ext, max_indel)
    denom = 1.0 + d_rate * (mu - 1.0)
    exp_sub_bp = s_rate / denom
    exp_ins_bp = i_rate * mu / denom
    exp_del_bp = d_rate * mu / denom

    ref_bases = max(stats.n_ref_bases, 1)
    decisions = max(stats.n_decisions, 1)
    obs_sub_ev = stats.n_sub / decisions
    obs_ins_ev = stats.n_ins_events / decisions
    obs_del_ev = stats.n_del_events / decisions

    obs_sub_bp = stats.n_sub / ref_bases
    obs_ins_bp = stats.n_ins_bases / ref_bases
    obs_del_bp = stats.n_del_bases / ref_bases

    obs_ins_len = stats.n_ins_bases / stats.n_ins_events if stats.n_ins_events > 0 else 0.0
    obs_del_len = stats.n_del_bases / stats.n_del_events if stats.n_del_events > 0 else 0.0

    logger.info(
        "Simulated %d sequence(s): total=%d bp, TR=%d bp, copies=%d (empty=%d) in %.3fs",
        params["num_seqs"],
        stats.total_length,
        stats.tr_length,
        stats.n_copies,
        stats.n_empty_copies,
        elapsed_sec,
    )
    logger.info(
        "Event rates (expected vs observed): sub=%.4f/%.4f, ins=%.4f/%.4f, del=%.4f/%.4f",
        s_rate,
        obs_sub_ev,
        i_rate,
        obs_ins_ev,
        d_rate,
        obs_del_ev,
    )
    logger.info(
        "Per-ref-base rates (expected vs observed): sub=%.4f/%.4f, ins=%.4f/%.4f, del=%.4f/%.4f",
        exp_sub_bp,
        obs_sub_bp,
        exp_ins_bp,
        obs_ins_bp,
        exp_del_bp,
        obs_del_bp,
    )
    if stats.n_ins_events > 0 or stats.n_del_events > 0:
        logger.info(
            "Mean indel length (expected=%.2f bp): ins=%.2f bp (%d events), del=%.2f bp (%d events)",
            mu,
            obs_ins_len,
            stats.n_ins_events,
            obs_del_len,
            stats.n_del_events,
        )
    if stats.n_sub > 0:
        obs_ts_tv = stats.n_ts / stats.n_tv if stats.n_tv > 0 else float("inf")
        logger.info(
            "Substitutions: %d (Ts=%d, Tv=%d, Ts/Tv=%.2f vs expected %.2f)",
            stats.n_sub,
            stats.n_ts,
            stats.n_tv,
            obs_ts_tv,
            params["ts_tv"],
        )
    if params["keep_nonempty_copy"] and d_rate > 0.0:
        min_motif_len = min(len(m) for m in params["motifs"])
        if min_motif_len <= mu:
            logger.warning(
                "--keep-nonempty-copy is enabled with min motif length %d <= expected indel length %.2f; "
                "realized deletion rate/length on short motifs is intentionally truncated.",
                min_motif_len,
                mu,
            )


# ---------------------------------------------------------------------------
# Public Python API
# ---------------------------------------------------------------------------


def simulate_tr(
    motifs: Sequence[str],
    *,
    length: int | None = None,
    copy_number: float | None = None,
    mode: str = "block",
    weights: Sequence[float] | None = None,
    blocks: int | None = None,
    min_block_copies: int = 2,
    pattern: str | Sequence[tuple[int, bool, float]] | None = None,
    mutation_rate: float | None = None,
    indel_ratio: float = DEFAULT_INDEL_RATIO,
    sub_rate: float | None = None,
    ins_rate: float | None = None,
    del_rate: float | None = None,
    indel_ext_prob: float = 0.0,
    max_indel_len: int | None = None,
    ts_tv: float = 0.5,
    keep_nonempty_copy: bool = False,
    revcomp_prob: float = 0.0,
    num_seqs: int = 1,
    length_sd: float = 0.0,
    copy_sd: float = 0.0,
    flank_left: int = 0,
    flank_right: int = 0,
    flank_gc: float = 0.5,
    seed: int = 42,
    name_prefix: str = "sim",
    threads: int = 1,
    collect_copies: bool = True,
) -> _core.PySimResult:
    """Simulate tandem repeat sequence(s) in memory using the Rust core."""
    params = _normalize_sim_args(
        motifs=motifs,
        length=length,
        copy_number=copy_number,
        mode=mode,
        weights=weights,
        blocks=blocks,
        min_block_copies=min_block_copies,
        pattern=pattern,
        mutation_rate=mutation_rate,
        indel_ratio=indel_ratio,
        sub_rate=sub_rate,
        ins_rate=ins_rate,
        del_rate=del_rate,
        indel_ext_prob=indel_ext_prob,
        max_indel_len=max_indel_len,
        ts_tv=ts_tv,
        keep_nonempty_copy=keep_nonempty_copy,
        revcomp_prob=revcomp_prob,
        num_seqs=num_seqs,
        length_sd=length_sd,
        copy_sd=copy_sd,
        flank_left=flank_left,
        flank_right=flank_right,
        flank_gc=flank_gc,
        seed=seed,
        name_prefix=name_prefix,
        threads=threads,
    )
    return _core.simulate_tr(**params, collect_copies=collect_copies)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------


def run_generator(cfg: dict[str, Any]) -> None:
    """Run ``vampire generator`` from CLI config dict and write output files.

    Generates:
        - ``<prefix>.fa`` — simulated FASTA sequence(s) (60 bp wrapped)
        - ``<prefix>.anno.tsv`` — per-copy ground truth with source motif & CIGAR
        - ``<prefix>.anno_woMut.tsv`` — per-block ground truth with true copy counts
        - ``<prefix>.bed`` — 0-based BED6 TR interval(s)
    """
    prefix = str(cfg["prefix"])
    if not prefix:
        raise ValueError("prefix must not be empty")

    coord_system = str(cfg.get("coord_system", "0-based")).lower()
    if coord_system not in VALID_COORD_SYSTEMS:
        raise ValueError(
            f"Invalid coord_system '{coord_system}'; expected one of {VALID_COORD_SYSTEMS}"
        )
    one_based = coord_system == "1-based"
    skip_anno = bool(cfg.get("skip_anno", False))

    default_name = Path(prefix).name or "sim"
    name_prefix = str(cfg.get("name") or default_name)

    params = _normalize_sim_args(
        motifs=cfg["motifs"],
        length=cfg.get("length", None),
        copy_number=cfg.get("copy_number", None),
        mode=cfg.get("mode", "block"),
        weights=cfg.get("weights", None),
        blocks=cfg.get("blocks", None),
        min_block_copies=cfg.get("min_block_copies", 2),
        pattern=cfg.get("pattern", None),
        mutation_rate=cfg.get("mutation_rate", None),
        indel_ratio=cfg.get("indel_ratio", DEFAULT_INDEL_RATIO),
        sub_rate=cfg.get("sub_rate", None),
        ins_rate=cfg.get("ins_rate", None),
        del_rate=cfg.get("del_rate", None),
        indel_ext_prob=cfg.get("indel_ext_prob", 0.0),
        max_indel_len=cfg.get("max_indel_len", None),
        ts_tv=cfg.get("ts_tv", 0.5),
        keep_nonempty_copy=cfg.get("keep_nonempty_copy", False),
        revcomp_prob=cfg.get("revcomp_prob", 0.0),
        num_seqs=cfg.get("num_seqs", 1),
        length_sd=cfg.get("length_sd", 0.0),
        copy_sd=cfg.get("copy_sd", 0.0),
        flank_left=cfg.get("flank_left", 0),
        flank_right=cfg.get("flank_right", 0),
        flank_gc=cfg.get("flank_gc", 0.5),
        seed=cfg.get("seed", 42),
        name_prefix=name_prefix,
        threads=cfg.get("threads", 1),
    )

    t0 = time.perf_counter()
    stats = _core.simulate_tr_to_files(
        prefix=prefix,
        one_based=one_based,
        skip_anno=skip_anno,
        **params,
    )
    elapsed = time.perf_counter() - t0
    _log_simulation_summary(stats, params, elapsed)


# ---------------------------------------------------------------------------
# Backward-compatibility layer (legacy helpers & classes)
# ---------------------------------------------------------------------------


def mutate(motif: str, mutation_df: pl.DataFrame) -> str:
    """Apply mutations inside a single motif using motif-local coordinates.

    Preserved for backward compatibility with existing Python callers and tests.
    """
    let2num = {"A": 0, "G": 1, "C": 2, "T": 3}
    num2let = {0: "A", 1: "G", 2: "C", 3: "T"}

    motif_list = list(motif.upper())
    offset = 0

    for row in mutation_df.iter_rows(named=True):
        pos: int = int(row["position"]) + offset
        typ: str = str(row["type"])
        sft: int = int(row["shift"])

        if typ == "ins":
            if 0 <= pos <= len(motif_list):
                motif_list.insert(pos, num2let[sft % 4])
                offset += 1
        elif typ == "del":
            if 0 <= pos < len(motif_list) and len(motif_list) > 1:
                del motif_list[pos]
                offset -= 1
        elif typ == "sub":
            if 0 <= pos < len(motif_list):
                if sft % 4 == 0:
                    sft = int(np.random.randint(1, 4))
                motif_list[pos] = num2let[(let2num[motif_list[pos]] + sft) % 4]

    return "".join(motif_list)


def _sim_seq_to_legacy_frames(
    sim_seq: _core.PySimSequence,
) -> tuple[str, pl.DataFrame, pl.DataFrame]:
    """Convert a Rust ``PySimSequence`` to the legacy 4-column annotation DataFrames."""
    if sim_seq.copies:
        anno_df = pl.DataFrame(
            {
                "start": pl.Series([c.start for c in sim_seq.copies], dtype=pl.Int64),
                "end": pl.Series([c.end for c in sim_seq.copies], dtype=pl.Int64),
                "motif": pl.Series([c.sequence for c in sim_seq.copies], dtype=pl.Utf8),
                "rep": pl.Series([1] * len(sim_seq.copies), dtype=pl.Int64),
            }
        )
    else:
        anno_df = pl.DataFrame(
            {
                "start": pl.Series([], dtype=pl.Int64),
                "end": pl.Series([], dtype=pl.Int64),
                "motif": pl.Series([], dtype=pl.Utf8),
                "rep": pl.Series([], dtype=pl.Int64),
            }
        )

    if sim_seq.blocks:
        womut_df = pl.DataFrame(
            {
                "start": pl.Series([b.start for b in sim_seq.blocks], dtype=pl.Int64),
                "end": pl.Series([b.end for b in sim_seq.blocks], dtype=pl.Int64),
                "motif": pl.Series([b.motif for b in sim_seq.blocks], dtype=pl.Utf8),
                "rep": pl.Series([b.copy_number for b in sim_seq.blocks], dtype=pl.Float32),
            }
        )
    else:
        womut_df = pl.DataFrame(
            {
                "start": pl.Series([], dtype=pl.Int64),
                "end": pl.Series([], dtype=pl.Int64),
                "motif": pl.Series([], dtype=pl.Utf8),
                "rep": pl.Series([], dtype=pl.Float32),
            }
        )

    return sim_seq.sequence, anno_df, womut_df


def _write_legacy_outputs(
    prefix: str,
    sequence: str,
    annotation: pl.DataFrame,
    annotation_woMut: pl.DataFrame,
) -> None:
    prefix_path = Path(prefix)
    if prefix_path.parent and str(prefix_path.parent) != ".":
        prefix_path.parent.mkdir(parents=True, exist_ok=True)
    header = prefix_path.name or prefix
    width = 60
    with open(f"{prefix}.fa", "w", encoding="utf-8") as f:
        f.write(f">{header}\n")
        for i in range(0, len(sequence), width):
            f.write(f"{sequence[i : i + width]}\n")
    annotation.write_csv(f"{prefix}.anno.tsv", separator="\t", include_header=True)
    annotation_woMut.write_csv(f"{prefix}.anno_woMut.tsv", separator="\t", include_header=True)


class TR_singleMotif:
    """Backward-compatible single-motif TR simulator class."""

    def __init__(self, motif: str, length: int, mutation_rate: float, seed: int):
        norm = _normalize_and_validate_motifs([motif])[0]
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            raise ValueError(f"length must be a positive integer (got {length})")
        if not math.isfinite(mutation_rate) or not (0.0 <= mutation_rate <= 1.0):
            raise ValueError(f"mutation_rate must be in [0, 1] (got {mutation_rate})")
        if seed < 0:
            raise ValueError(f"seed must be >= 0 (got {seed})")

        self.motif = norm
        self.length = length
        self.mutation_rate = float(mutation_rate)
        self.seed = int(seed)
        logger.debug(
            "Initialized TR_singleMotif(motif=%s, length=%d, mutation_rate=%s, seed=%d)",
            self.motif,
            self.length,
            self.mutation_rate,
            self.seed,
        )
        self.sequence, self.annotation, self.annotation_woMut = self.generate_seq()
        self.validate_annotation()

    def build_mutation_table(self) -> pl.DataFrame:
        """Legacy hook retained for callers/tests that explicitly override it."""
        rng = np.random.default_rng(self.seed)
        mutation_num = int(self.mutation_rate * self.length)
        if mutation_num > 0:
            positions = rng.integers(0, self.length, size=mutation_num)
            types = rng.choice(np.array(["sub", "ins", "del"]), size=mutation_num)
            shifts = rng.integers(0, 4, size=mutation_num)
            order = np.argsort(positions, kind="stable")
            return pl.DataFrame(
                {
                    "position": positions[order].tolist(),
                    "type": types[order].tolist(),
                    "shift": shifts[order].tolist(),
                },
                schema={"position": pl.Int64, "type": pl.Utf8, "shift": pl.Int64},
            )
        return pl.DataFrame(
            {
                "position": pl.Series([], dtype=pl.Int64),
                "type": pl.Series([], dtype=pl.Utf8),
                "shift": pl.Series([], dtype=pl.Int64),
            }
        )

    def _generate_from_mutation_table(
        self, mutation_df: pl.DataFrame
    ) -> tuple[str, pl.DataFrame, pl.DataFrame]:
        """O(N + M) two-pointer path used when ``build_mutation_table`` is overridden."""
        motif = self.motif
        motif_len = len(motif)
        positions = mutation_df["position"].to_list()
        types = mutation_df["type"].to_list()
        shifts = mutation_df["shift"].to_list()
        n_muts = len(positions)

        annotation: list[tuple[int, int, str, int]] = []
        seq_parts: list[str] = []
        ref_cur = 0
        seq_pos = 0
        mut_idx = 0

        def _emit(motif_seq: str) -> None:
            nonlocal seq_pos
            remaining = self.length - seq_pos
            if remaining <= 0 or not motif_seq:
                return
            if len(motif_seq) > remaining:
                motif_seq = motif_seq[:remaining]
            seq_parts.append(motif_seq)
            annotation.append((seq_pos, seq_pos + len(motif_seq), motif_seq, 1))
            seq_pos += len(motif_seq)

        while ref_cur < self.length and seq_pos < self.length:
            ref_end = min(ref_cur + motif_len, self.length)
            while mut_idx < n_muts and positions[mut_idx] < ref_cur:
                mut_idx += 1
            start_idx = mut_idx
            while mut_idx < n_muts and positions[mut_idx] < ref_end:
                mut_idx += 1

            template = motif[: ref_end - ref_cur]
            if mut_idx > start_idx:
                local_df = pl.DataFrame(
                    {
                        "position": [positions[k] - ref_cur for k in range(start_idx, mut_idx)],
                        "type": types[start_idx:mut_idx],
                        "shift": shifts[start_idx:mut_idx],
                    },
                    schema={"position": pl.Int64, "type": pl.Utf8, "shift": pl.Int64},
                )
                motif_seq = mutate(template, local_df)
            else:
                motif_seq = template
            _emit(motif_seq)
            ref_cur = ref_end

        while seq_pos < self.length:
            _emit(motif[: self.length - seq_pos])

        seq = "".join(seq_parts)
        annotation_df = pl.DataFrame(
            annotation,
            schema={"start": pl.Int64, "end": pl.Int64, "motif": pl.Utf8, "rep": pl.Int64},
            orient="row",
        )
        annotation_woMut_df = pl.DataFrame(
            {
                "start": pl.Series([0], dtype=pl.Int64),
                "end": pl.Series([self.length], dtype=pl.Int64),
                "motif": pl.Series([motif], dtype=pl.Utf8),
                "rep": pl.Series([self.length / motif_len], dtype=pl.Float32),
            }
        )
        return seq, annotation_df, annotation_woMut_df

    def generate_seq(self) -> tuple[str, pl.DataFrame, pl.DataFrame]:
        # Respect explicit monkeypatching or subclass override of build_mutation_table
        if type(self).build_mutation_table is not _ORIG_BUILD_MUTATION_TABLE:
            return self._generate_from_mutation_table(self.build_mutation_table())
        res = simulate_tr(
            [self.motif],
            length=self.length,
            mode="block",
            mutation_rate=self.mutation_rate,
            indel_ratio=DEFAULT_INDEL_RATIO,
            seed=self.seed,
            collect_copies=True,
        )
        return _sim_seq_to_legacy_frames(res.sequences[0])

    def validate_annotation(self) -> None:
        for row in self.annotation.rows():
            s, e, motif, _ = row
            seq_slice = self.sequence[int(s) : int(e)]
            assert seq_slice == motif, f"Annotation mismatch {s}-{e}: {seq_slice} != {motif}"
        assert (
            len(self.sequence) == self.length
        ), f"Sequence length {len(self.sequence)} != {self.length}"

    def save_seq_and_anno(self, prefix: str) -> None:
        _write_legacy_outputs(prefix, self.sequence, self.annotation, self.annotation_woMut)


_ORIG_BUILD_MUTATION_TABLE = TR_singleMotif.build_mutation_table


class TR_multiMotif:
    """Backward-compatible multi-motif TR simulator class."""

    def __init__(
        self,
        motif_list: Sequence[str],
        length: int,
        mutation_rate: float,
        seed: int,
    ):
        norm_motifs = _normalize_and_validate_motifs(motif_list)
        if not isinstance(length, int) or isinstance(length, bool) or length <= 0:
            raise ValueError(f"length must be a positive integer (got {length})")
        if not math.isfinite(mutation_rate) or not (0.0 <= mutation_rate <= 1.0):
            raise ValueError(f"mutation_rate must be in [0, 1] (got {mutation_rate})")
        if seed < 0:
            raise ValueError(f"seed must be >= 0 (got {seed})")

        self.motif_list = norm_motifs
        self.length = length
        self.mutation_rate = float(mutation_rate)
        self.seed = int(seed)

        self.sequence, self.annotation, self.annotation_woMut = self.generate_seq()
        self.validate_annotation()

    def generate_seq(self) -> tuple[str, pl.DataFrame, pl.DataFrame]:
        res = simulate_tr(
            self.motif_list,
            length=self.length,
            mode="block",
            mutation_rate=self.mutation_rate,
            indel_ratio=DEFAULT_INDEL_RATIO,
            seed=self.seed,
            collect_copies=True,
        )
        return _sim_seq_to_legacy_frames(res.sequences[0])

    def validate_annotation(self) -> None:
        for row in self.annotation.rows():
            s, e, motif, _ = row
            seq_slice = self.sequence[int(s) : int(e)]
            assert seq_slice == motif, f"Annotation mismatch {s}-{e}: {seq_slice} != {motif}"
        assert (
            len(self.sequence) == self.length
        ), f"Sequence length {len(self.sequence)} != {self.length}"

    def save_seq_and_anno(self, prefix: str) -> None:
        _write_legacy_outputs(prefix, self.sequence, self.annotation, self.annotation_woMut)
