"""First-principles invariants for ``vampire anno`` (the v2 acceptance gate).

``anno`` answers a different question than ``scan``: it decomposes a locus into
motifs and explains *every* base of the input, marking the parts it cannot
explain with ``motif == '.'``.  The invariants below follow from that contract,
not from the current implementation:

* strand symmetry - with ``--reverse`` an inverted block must be annotated on
  the minus strand, at any block size (zero-mutation block, or 1-3 inverted
  copies inside a forward array);
* zero background - bases that do not belong to a tandem repeat (random flanking
  DNA, an inserted non-repetitive element) must stay ``motif == '.'`` instead of
  being force-fitted to a motif;
* period fidelity - a long, divergent motif must be recovered with the right
  period in bounded time;
* window invariance - a locus crossing a window boundary must be annotated the
  same way as one that does not;
* output switches - ``--skip-h5ad`` must not break the remaining outputs.

Tests whose invariant the v0.4.3 baseline violates are marked
``xfail(strict=False, reason="WP4/WP5 target: ...")``: the suite is green today
and the same assertion becomes the acceptance gate once WP4/WP5 land.

All tests drive the real CLI (``python -m vampire.main anno``) through a
subprocess with a private ``-j`` job directory, so runs cannot interfere.
"""

from __future__ import annotations

import csv
import random
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

DEFAULT_TIMEOUT = 1800.0
BASES = "ACGT"
_COMPLEMENT = str.maketrans("ACGTN", "TGCAN")

ANNOTATION_HEADER = [
    "chrom", "length", "start", "end", "motif", "orientation", "sequence",
    "score", "cigar",
]
UNANNOTATED = "."


# ---------------------------------------------------------------------------
# sequence synthesis
# ---------------------------------------------------------------------------
def random_dna(length: int, seed: int) -> str:
    rng = random.Random(seed)
    return "".join(rng.choices(BASES, k=length))


def revcomp(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def mutated(seq: str, mutation_rate: float, seed: int) -> str:
    rng = random.Random(seed)
    out = []
    for base in seq:
        if rng.random() < mutation_rate:
            out.append(rng.choice([b for b in BASES if b != base]))
        else:
            out.append(base)
    return "".join(out)


def tandem(unit: str, copies: int, mutation_rate: float = 0.0, seed: int = 1) -> str:
    seq = unit * int(copies)
    return mutated(seq, mutation_rate, seed) if mutation_rate else seq


# ---------------------------------------------------------------------------
# CLI harness
# ---------------------------------------------------------------------------
@dataclass
class AnnoRun:
    seq: str
    input_fa: Path
    prefix: Path
    proc: subprocess.CompletedProcess

    @property
    def stderr(self) -> str:
        return self.proc.stderr or ""

    def table(self, suffix: str = "annotation") -> list[dict[str, str]]:
        return read_tsv(Path(f"{self.prefix}.{suffix}.tsv"))

    @property
    def rows(self) -> list[dict[str, str]]:
        return self.table("annotation")


def write_fasta(path: Path, name: str, seq: str) -> Path:
    path.write_text(f">{name}\n{seq}\n", encoding="utf-8")
    return path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def run_vampire(subcommand: str, input_fa: Path, prefix: Path,
                extra: Sequence[str] = (), threads: int = 2,
                timeout: float = DEFAULT_TIMEOUT) -> subprocess.CompletedProcess:
    cmd = [
        sys.executable, "-m", "vampire.main", subcommand,
        str(input_fa), str(prefix),
        "-t", str(threads),
        "-j", str(prefix.parent / "job"),
        *extra,
    ]
    return subprocess.run(
        cmd, capture_output=True, text=True, cwd=str(prefix.parent), timeout=timeout,
    )


def anno_run(workdir: Path, seq: str, extra: Sequence[str] = (), *,
             name: str = "anno", threads: int = 2,
             timeout: float = DEFAULT_TIMEOUT) -> AnnoRun:
    workdir.mkdir(parents=True, exist_ok=True)
    input_fa = write_fasta(workdir / f"{name}.fa", "chr1", seq)
    prefix = workdir / name
    proc = run_vampire("anno", input_fa, prefix, extra, threads=threads, timeout=timeout)
    return AnnoRun(seq=seq, input_fa=input_fa, prefix=prefix, proc=proc)


def assert_succeeded(run: AnnoRun) -> None:
    assert run.proc.returncode == 0, (
        f"vampire anno failed (rc={run.proc.returncode})\n"
        f"--- stderr tail ---\n{run.stderr[-4000:]}"
    )
    assert Path(f"{run.prefix}.annotation.tsv").exists(), (
        f"missing {run.prefix}.annotation.tsv\n--- stderr tail ---\n{run.stderr[-4000:]}"
    )


# ---------------------------------------------------------------------------
# interval helpers (annotation rows are 1-based closed intervals)
# ---------------------------------------------------------------------------
def covered_bases(rows: Iterable[dict[str, str]], lo: int, hi: int,
                  predicate: Callable[[dict[str, str]], bool] | None = None) -> set[int]:
    covered: set[int] = set()
    for row in rows:
        if predicate is not None and not predicate(row):
            continue
        start, end = int(row["start"]), int(row["end"])
        covered.update(range(max(start, lo), min(end, hi) + 1))
    return covered


def coverage(rows: Iterable[dict[str, str]], lo: int, hi: int,
             predicate: Callable[[dict[str, str]], bool] | None = None) -> float:
    span = max(1, hi - lo + 1)
    return len(covered_bases(rows, lo, hi, predicate)) / span


def is_annotated(row: dict[str, str]) -> bool:
    return row["motif"] not in (UNANNOTATED, "", None)


def strand_is(strand: str) -> Callable[[dict[str, str]], bool]:
    return lambda row: row["orientation"] == strand


def assert_pairwise_disjoint(rows: Sequence[dict[str, str]]) -> None:
    ordered = sorted((int(r["start"]), int(r["end"])) for r in rows)
    for (s1, e1), (s2, e2) in zip(ordered, ordered[1:], strict=False):
        assert s2 > e1, f"overlapping/duplicated annotation intervals: {s1}-{e1} and {s2}-{e2}"


def dominant_motif_length(run: AnnoRun) -> int | None:
    """Length of the motif that explains the most bases (the locus' main period)."""
    by_motif: dict[str, int] = {}
    for row in run.rows:
        if not is_annotated(row):
            continue
        span = int(row["end"]) - int(row["start"]) + 1
        by_motif[row["motif"]] = by_motif.get(row["motif"], 0) + span
    if not by_motif:
        return None
    motif_id = max(by_motif, key=lambda key: by_motif[key])
    for entry in run.table("motif"):
        if entry["id"] == motif_id:
            return len(entry["motif"])
    return None


# ===========================================================================
# Harness sanity - must pass on the baseline, otherwise nothing below is trusted
# ===========================================================================
def test_perfect_tr_is_annotated(tmp_path) -> None:
    """The annotation table parses and a perfect 5 bp array is explained by a motif."""
    seq = random_dna(100, seed=1) + tandem("ATTGG", 40) + random_dna(100, seed=2)
    run = anno_run(tmp_path, seq, ["--no-auto", "-k", "5"], name="sanity")
    assert_succeeded(run)

    assert run.rows, "annotation table is empty"
    assert list(run.rows[0]) == ANNOTATION_HEADER
    for row in run.rows:
        assert 1 <= int(row["start"]) <= int(row["end"]) <= len(seq)
        assert row["orientation"] in {"+", "-", UNANNOTATED}

    covered = coverage(run.rows, 101, 300, is_annotated)
    assert covered >= 0.9, f"only {covered:.0%} of the perfect ATTGG x 40 array was annotated"
    motifs = [entry["motif"] for entry in run.table("motif")]
    assert any(m in ("ATTGG", "TTGGA", "TGGAT", "GGATT", "GATTG") for m in motifs), (
        f"the ATTGG motif was not discovered: {motifs[:10]}"
    )


# ===========================================================================
# Strand symmetry under --reverse
# ===========================================================================
def test_zero_mutation_inversion_l14(tmp_path) -> None:
    """L=14: forward block | reverse-complement block | forward block, ``--reverse``.

    The inverted block must be annotated on the minus strand (>= 90% of it), while
    the forward blocks stay on the plus strand - never "everything is plus".
    """
    unit = random_dna(14, seed=3)
    block = tandem(unit, 30)  # 420 bp
    fwd1 = (51, 51 + len(block) - 1)
    rc_block = (fwd1[1] + 1, fwd1[1] + len(block))
    fwd2 = (rc_block[1] + 1, rc_block[1] + len(block))
    seq = random_dna(50, seed=4) + block + revcomp(block) + block + random_dna(50, seed=5)

    run = anno_run(tmp_path, seq, ["--reverse"], name="inv14")
    assert_succeeded(run)

    minus = coverage(run.rows, *rc_block, strand_is("-"))
    plus = coverage(run.rows, *rc_block, strand_is("+"))
    assert minus >= 0.9, (
        f"the inverted block {rc_block} was only {minus:.0%} annotated on the minus "
        f"strand ({plus:.0%} on the plus strand) - the inversion is not detected"
    )
    assert plus < 0.5, f"{plus:.0%} of the inverted block was annotated as plus strand"
    for label, interval in (("first", fwd1), ("second", fwd2)):
        got = coverage(run.rows, *interval, strand_is("+"))
        assert got >= 0.8, f"{label} forward block {interval} only {got:.0%} on the plus strand"


def test_zero_mutation_inversion_l67(tmp_path) -> None:
    """L=67: same three-block inversion, longer motif, ``--reverse``."""
    unit = random_dna(67, seed=6)
    block = tandem(unit, 5)  # 335 bp
    fwd1 = (51, 51 + len(block) - 1)
    rc_block = (fwd1[1] + 1, fwd1[1] + len(block))
    fwd2 = (rc_block[1] + 1, rc_block[1] + len(block))
    seq = random_dna(50, seed=7) + block + revcomp(block) + block + random_dna(50, seed=8)

    run = anno_run(tmp_path, seq, ["--reverse"], name="inv67")
    assert_succeeded(run)

    minus = coverage(run.rows, *rc_block, strand_is("-"))
    plus = coverage(run.rows, *rc_block, strand_is("+"))
    assert minus >= 0.9, (
        f"the inverted block {rc_block} was only {minus:.0%} annotated on the minus "
        f"strand ({plus:.0%} on the plus strand)"
    )
    assert plus < 0.5
    for label, interval in (("first", fwd1), ("second", fwd2)):
        assert coverage(run.rows, *interval, strand_is("+")) >= 0.8, label


@pytest.mark.xfail(
    strict=False,
    reason="WP5 target: a 2-copy inverted block inside a forward array is not annotated on the minus strand",
)
def test_short_inversion_is_detected(tmp_path) -> None:
    """1-3 inverted copies flanked by forward copies must still yield minus-strand calls."""
    unit = "AACCGGTTAC"  # 10 bp
    array = tandem(unit, 30)  # 300 bp, at 201-500
    inverted = (201 + 200, 201 + 200 + 2 * len(unit) - 1)  # copies 21-22, 20 bp
    seq = (
        random_dna(200, seed=9)
        + array[:200]
        + revcomp(array[200:220])
        + array[220:]
        + random_dna(200, seed=10)
    )
    run = anno_run(tmp_path, seq, ["--reverse"], name="inv_short")
    assert_succeeded(run)

    minus = coverage(run.rows, *inverted, strand_is("-"))
    assert minus >= 0.9, (
        f"the short inverted stretch {inverted} was only {minus:.0%} annotated on the "
        "minus strand - short inversions are missed"
    )


# ===========================================================================
# Zero background: non-TR DNA must stay unannotated
# ===========================================================================
@pytest.mark.xfail(
    strict=False,
    reason=(
        "WP5 target: 0-error hard delete removed, so random flanks and "
        "inserts are force-annotated instead of motif='.'"
    ),
)
def test_zero_background_does_not_pass_through_non_repetitive_dna(tmp_path) -> None:
    """Flanking DNA and a TE insertion must keep ``motif='.'``.

    Layout: 300 bp random leader | 1 kb TR | 400 bp random insert | 1 kb TR |
    300 bp random tail.
    """
    leader = (1, 300)
    tr1 = (301, 1300)
    insert = (1301, 1700)
    tr2 = (1701, 2700)
    tail = (2701, 3000)
    seq = (
        random_dna(300, seed=11)
        + tandem("ATTGG", 200)
        + random_dna(400, seed=12)
        + tandem("ATTGG", 200)
        + random_dna(300, seed=13)
    )
    run = anno_run(tmp_path, seq, ["--reverse"], name="zero_bg")
    assert_succeeded(run)

    for label, interval in (("leader", leader), ("insert", insert), ("tail", tail)):
        got = coverage(run.rows, *interval, is_annotated)
        assert got < 0.2, (
            f"{got:.0%} of the non-repetitive {label} {interval} was force-annotated "
            "with a motif instead of '.'"
        )
    for label, interval in (("TR1", tr1), ("TR2", tr2)):
        got = coverage(run.rows, *interval, is_annotated)
        assert got >= 0.9, f"only {got:.0%} of {label} {interval} was annotated"


# ===========================================================================
# Period fidelity and bounded runtime on a long divergent motif
# ===========================================================================
@pytest.mark.xfail(
    strict=False,
    reason="WP4/WP5 target: L=300 mr=15% cn=30 breaks the graph / picks a 24 bp period instead of 300",
)
def test_high_divergence_long_motif_period_and_runtime(tmp_path) -> None:
    """L=300, 15% mutations, 30 copies: period within +-15% of 300, in under 15 s.

    The 15 s budget covers the whole CLI invocation (interpreter start, auto ksize
    scan and annotation) for a ~10 kb single-locus input.
    """
    unit = random_dna(300, seed=14)
    seq = random_dna(500, seed=15) + tandem(unit, 30, 0.15, seed=16) + random_dna(500, seed=17)
    started = time.monotonic()
    run = anno_run(tmp_path, seq, ["--reverse"], name="long_divergent")
    elapsed = time.monotonic() - started
    assert_succeeded(run)

    assert elapsed < 15.0, f"annotation of a 10 kb locus took {elapsed:.1f} s (budget 15 s)"
    period = dominant_motif_length(run)
    assert period is not None, "no motif was discovered for the divergent locus"
    assert 300 * 0.85 <= period <= 300 * 1.15, (
        f"dominant motif period {period} is outside 300 +- 15%"
    )


# ===========================================================================
# Window invariance
# ===========================================================================
def test_multi_window_stitching_is_seamless(tmp_path) -> None:
    """A 5 kb locus across window boundaries: no lost blocks, no overlapping conflicts."""
    unit = "ATTGA"
    tr_lo = 251
    seq = random_dna(250, seed=18) + tandem(unit, 1000) + random_dna(250, seed=19)
    tr_hi = len(seq) - 250
    run = anno_run(
        tmp_path, seq,
        ["--reverse", "--seq-win-size", "2000", "--seq-ovlp-size", "400"],
        name="multiwin",
    )
    assert_succeeded(run)

    assert_pairwise_disjoint(run.rows)
    assert coverage(run.rows, 1, len(seq)) >= 0.99, "the annotation table does not cover the input"
    annotated = coverage(run.rows, tr_lo, tr_hi, is_annotated)
    assert annotated >= 0.95, (
        f"only {annotated:.0%} of the window-spanning 5 kb locus was annotated; "
        "blocks were lost at the window seams"
    )


# ===========================================================================
# Output switches
# ===========================================================================
@pytest.mark.xfail(
    strict=False,
    reason="WP1/WP5 target: --skip-h5ad without --skip-report raises FileNotFoundError on the missing .h5ad",
)
def test_skip_h5ad_without_skip_report(tmp_path) -> None:
    """``--skip-h5ad`` alone must exit cleanly and still write the text outputs."""
    seq = random_dna(100, seed=20) + tandem("ATTGG", 40) + random_dna(100, seed=21)
    run = anno_run(tmp_path, seq, ["--skip-h5ad"], name="skip_h5ad")

    assert run.proc.returncode == 0, (
        f"anno --skip-h5ad exited {run.proc.returncode} without --skip-report:\n"
        f"{run.stderr[-4000:]}"
    )
    assert "FileNotFoundError" not in run.stderr
    for suffix in ("annotation", "motif", "concise", "distance"):
        assert Path(f"{run.prefix}.{suffix}.tsv").exists(), f"missing .{suffix}.tsv"
