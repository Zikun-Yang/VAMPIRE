"""First-principles regression suite for ``vampire scan``.

The suite is written against the *contract* of ``vampire scan`` (CLI in,
plain-text out) instead of against the current implementation, so it keeps its
meaning while the scan core is rewritten (WP2 engineering + WP3 algorithms).

Two kinds of tests live here:

* **Section A - core contract.** Invariants any correct TR scanner must satisfy
  (detection, 1-based closed coordinates, output schema, output filters). These
  pass on the v0.4.3 baseline and must keep passing.
* **Section B - v2 targets.** Invariants the v0.4.3 baseline violates: confirmed
  bugs (``'N'`` silently rewritten to ``'T'``, invalid BED12, dead
  ``--secondary``/scoring switches) and confirmed recall gaps (low-copy short
  TRs, high-divergence long motifs, nested-element pass-through). Each of them
  is marked ``xfail(strict=False)``: the suite stays green today and the *same*
  assertion becomes the acceptance gate once WP2/WP3 land (pytest reports
  ``XPASS`` when the behaviour is fixed, never a hard failure).

Every test drives the real CLI (``python -m vampire.main scan``) in a subprocess
with a private ``-j`` job directory, so no state leaks between tests and the
temporary window/region files never collide with a parallel run.

Sequence synthesis is local and seeded by hand (``random.Random``) on purpose:
the test must not depend on ``vampire._generator``, whose mutation/coordinate
handling is itself under repair.
"""

from __future__ import annotations

import csv
import random
import subprocess
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import pytest

DEFAULT_TIMEOUT = 1800.0
"""Seconds allowed for one CLI invocation (long-motif runs are DP heavy)."""

BASES = "ACGT"

TRF_HEADER = [
    "chrom", "start", "end", "period", "copyNumber", "consensusSize",
    "percentMatches", "percentIndels", "score", "A", "C", "G", "T", "entropy",
    "motif", "sequence", "cigar",
]
BRIEF_HEADER = ["chrom", "start", "end", "period", "copyNumber", "score", "motif"]


# ---------------------------------------------------------------------------
# sequence synthesis
# ---------------------------------------------------------------------------
def random_dna(length: int, seed: int) -> str:
    """Random non-repetitive DNA: the negative control for TR detection."""
    rng = random.Random(seed)
    return "".join(rng.choices(BASES, k=length))


def mutated(seq: str, mutation_rate: float, seed: int) -> str:
    """Substitute single bases at ``mutation_rate`` (SNV only, no indels)."""
    rng = random.Random(seed)
    out = []
    for base in seq:
        if rng.random() < mutation_rate:
            out.append(rng.choice([b for b in BASES if b != base]))
        else:
            out.append(base)
    return "".join(out)


def tandem(unit: str, copies: int, mutation_rate: float = 0.0, seed: int = 1) -> str:
    """``copies`` full copies of ``unit``, optionally SNV-mutated."""
    seq = unit * int(copies)
    return mutated(seq, mutation_rate, seed) if mutation_rate else seq


def partial_tandem(unit: str, copies: float, mutation_rate: float = 0.0,
                   seed: int = 1) -> str:
    """``copies`` (fractional) copies of ``unit``: e.g. 2.5 copies of a 20 bp unit."""
    total = int(round(copies * len(unit)))
    reps = -(-total // len(unit))
    seq = (unit * reps)[:total]
    return mutated(seq, mutation_rate, seed) if mutation_rate else seq


def is_rotation(motif: str, unit: str) -> bool:
    """True when ``motif`` is a cyclic rotation of ``unit`` (same minimal period)."""
    return len(motif) == len(unit) and motif in (unit + unit)


# ---------------------------------------------------------------------------
# CLI harness
# ---------------------------------------------------------------------------
@dataclass
class ScanRun:
    """Result of one ``vampire scan`` invocation."""

    seq: str
    input_fa: Path
    prefix: Path
    proc: subprocess.CompletedProcess

    @property
    def rows(self) -> list[dict[str, str]]:
        return read_tsv(Path(f"{self.prefix}.tsv"))

    @property
    def stderr(self) -> str:
        return self.proc.stderr or ""


def write_fasta(path: Path, name: str, seq: str) -> Path:
    path.write_text(f">{name}\n{seq}\n", encoding="utf-8")
    return path


def read_tsv(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle, delimiter="\t"))


def read_header(path: Path) -> list[str]:
    with open(path, newline="", encoding="utf-8") as handle:
        return next(csv.reader(handle, delimiter="\t"))


def run_vampire(subcommand: str, input_fa: Path, prefix: Path,
                extra: Sequence[str] = (), threads: int = 2,
                timeout: float = DEFAULT_TIMEOUT) -> subprocess.CompletedProcess:
    """Run one CLI invocation in a throw-away job directory inside ``prefix`` parent."""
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


def scan_run(workdir: Path, seq: str, extra: Sequence[str] = (), *,
             name: str = "scan", threads: int = 2,
             timeout: float = DEFAULT_TIMEOUT) -> ScanRun:
    workdir.mkdir(parents=True, exist_ok=True)
    input_fa = write_fasta(workdir / f"{name}.fa", "chr1", seq)
    prefix = workdir / name
    proc = run_vampire("scan", input_fa, prefix, extra, threads=threads, timeout=timeout)
    return ScanRun(seq=seq, input_fa=input_fa, prefix=prefix, proc=proc)


def assert_succeeded(run: ScanRun) -> None:
    assert run.proc.returncode == 0, (
        f"vampire scan failed (rc={run.proc.returncode})\n"
        f"--- stderr tail ---\n{run.stderr[-4000:]}"
    )
    assert Path(f"{run.prefix}.tsv").exists(), (
        f"missing {run.prefix}.tsv\n--- stderr tail ---\n{run.stderr[-4000:]}"
    )


# ---------------------------------------------------------------------------
# interval helpers (scan reports 1-based closed intervals)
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
    """Fraction of ``[lo, hi]`` (1-based, inclusive) covered by the given rows."""
    span = max(1, hi - lo + 1)
    return len(covered_bases(rows, lo, hi, predicate)) / span


def overlapping(rows: Iterable[dict[str, str]], lo: int, hi: int) -> list[dict[str, str]]:
    return [r for r in rows if int(r["start"]) <= hi and int(r["end"]) >= lo]


def assert_pairwise_disjoint(rows: Sequence[dict[str, str]]) -> None:
    ordered = sorted((int(r["start"]), int(r["end"])) for r in rows)
    for (s1, e1), (s2, e2) in zip(ordered, ordered[1:], strict=False):
        assert s2 > e1, f"overlapping/duplicated output intervals: {s1}-{e1} and {s2}-{e2}"


# ---------------------------------------------------------------------------
# shared fixtures (identical CLI work is done once per module)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def perfect_str(tmp_path_factory) -> ScanRun:
    """100 bp of random flanks around a perfect ``ATTGG`` x 20 array (TR: 101-200)."""
    workdir = tmp_path_factory.mktemp("perfect_str")
    seq = random_dna(100, seed=1) + tandem("ATTGG", 20) + random_dna(100, seed=2)
    run = scan_run(workdir, seq, name="perfect_str")
    assert_succeeded(run)
    return run


# ===========================================================================
# Section A - core contract (passes on v0.4.3, must keep passing)
# ===========================================================================
def test_perfect_short_str_is_detected(perfect_str: ScanRun) -> None:
    """A perfect 5 bp x 20 STR must be called with period 5 at its true locus."""
    rows = overlapping(perfect_str.rows, 101, 200)
    assert rows, (
        "no TR call overlaps the ATTGG x 20 locus (101-200); "
        f"all calls: {[(r['start'], r['end'], r['period']) for r in perfect_str.rows]}"
    )
    best = max(rows, key=lambda r: int(r["period"]) == 5)
    assert int(best["period"]) == 5, f"expected period 5, got {best['period']}"
    assert is_rotation(best["motif"], "ATTGG"), (
        f"motif {best['motif']!r} is not a rotation of 'ATTGG'"
    )
    assert coverage(rows, 101, 200) >= 0.9, (
        f"only {coverage(rows, 101, 200):.0%} of the STR locus was covered"
    )


def test_mid_length_vntr_is_detected(tmp_path) -> None:
    """A 45 bp x 10 VNTR (450 bp) must be called with period 45."""
    unit = "ACGTGCAATCCGTAGGTTACCGATTCAGGCTAGCTAACGTAGCTT"
    assert len(unit) == 45
    seq = random_dna(300, seed=3) + tandem(unit, 10) + random_dna(300, seed=4)
    run = scan_run(tmp_path, seq, name="vntr45")
    assert_succeeded(run)

    rows = overlapping(run.rows, 301, 750)
    assert rows, f"no call overlaps the 45 bp VNTR locus; rows={run.rows}"
    covering = max(rows, key=lambda r: coverage([r], 301, 750))
    assert int(covering["period"]) == 45, (
        f"expected period 45, got {covering['period']} (motif {covering['motif']!r})"
    )
    assert coverage(rows, 301, 750) >= 0.9


def test_coordinates_are_one_based_closed(perfect_str: ScanRun) -> None:
    """``start``/``end`` are 1-based, closed, and consistent with ``sequence`` length."""
    seq_len = len(perfect_str.seq)
    for row in perfect_str.rows:
        start, end = int(row["start"]), int(row["end"])
        assert 1 <= start <= end <= seq_len, f"coordinate out of range: {start}-{end}"
        span = end - start + 1
        assert len(row["sequence"]) == span, (
            f"{start}-{end} implies {span} bp but the emitted sequence is "
            f"{len(row['sequence'])} bp"
        )
        period, copies = int(row["period"]), float(row["copyNumber"])
        assert abs(copies * period - span) <= max(2, 0.05 * span), (
            f"copyNumber {copies} x period {period} != span {span}"
        )
        assert row["cigar"], "cigar is reported unless --skip-cigar is given"


def test_trf_output_schema(perfect_str: ScanRun) -> None:
    """The default (``--format trf``) table keeps its documented header/fields."""
    assert read_header(Path(f"{perfect_str.prefix}.tsv")) == TRF_HEADER
    for row in perfect_str.rows:
        assert set(row) == set(TRF_HEADER)
        for field in ("start", "end", "period", "consensusSize", "percentMatches",
                      "percentIndels", "score", "A", "C", "G", "T"):
            int(row[field])  # must be parseable integers
        float(row["copyNumber"])
        float(row["entropy"])
        assert row["motif"] and set(row["motif"]) <= set("ACGTN"), (
            f"motif {row['motif']!r} contains unexpected characters"
        )
        assert set(row["sequence"]) <= set("ACGTN"), (
            f"sequence contains unexpected characters: {row['sequence'][:40]!r}"
        )


def test_brief_output_schema(tmp_path) -> None:
    """``--format brief`` emits the 7-column summary table (report skipped)."""
    seq = random_dna(100, seed=5) + tandem("ATTGG", 20) + random_dna(100, seed=6)
    run = scan_run(tmp_path, seq, ["--format", "brief", "--skip-report"], name="brief")
    assert_succeeded(run)
    assert read_header(Path(f"{run.prefix}.tsv")) == BRIEF_HEADER
    assert run.rows, "perfect ATTGG x 20 array must still be reported in brief format"
    for row in run.rows:
        int(row["start"]), int(row["end"]), int(row["period"])
        float(row["copyNumber"]), int(row["score"])
        assert row["motif"]


def test_min_score_filter_is_applied(perfect_str: ScanRun, tmp_path) -> None:
    """``--min-score`` above the achievable score removes the call."""
    run = scan_run(tmp_path, perfect_str.seq, ["--min-score", "100000"], name="minscore")
    assert_succeeded(run)
    assert run.rows == [], (
        "--min-score 100000 returned calls: "
        f"{[(r['start'], r['end'], r['score']) for r in run.rows]}"
    )


def test_min_copy_filter_is_applied(perfect_str: ScanRun, tmp_path) -> None:
    """``--min-copy`` above the array's copy number removes the call."""
    run = scan_run(tmp_path, perfect_str.seq, ["--min-copy", "1000"], name="mincopy")
    assert_succeeded(run)
    assert run.rows == [], (
        "--min-copy 1000 returned calls: "
        f"{[(r['start'], r['end'], r['copyNumber']) for r in run.rows]}"
    )


# ===========================================================================
# Section B - v2 targets (violated by v0.4.3, xfail until WP2/WP3)
# ===========================================================================
@pytest.mark.xfail(
    strict=False,
    reason="WP2 target: 'N' bases are silently rewritten to 'T' by the array<->string LUT",
)
def test_n_bases_are_preserved(tmp_path) -> None:
    """``'N'`` in the input must survive into the reported sequence/motif."""
    array = tandem("ATTGG", 40)
    n_offset = 100 + 20  # 0-based position of the injected N inside the array
    seq = random_dna(100, seed=7) + array[:20] + "N" + array[21:] + random_dna(100, seed=8)
    run = scan_run(tmp_path, seq, name="with_n")
    assert_succeeded(run)

    n_pos = n_offset + 1  # 1-based
    rows = overlapping(run.rows, n_pos, n_pos)
    assert rows, f"the array containing an 'N' at {n_pos} was not called at all"
    assert any("N" in row["sequence"] for row in rows), (
        "no reported sequence keeps the input 'N' (N was rewritten, e.g. to 'T'): "
        f"{[row['sequence'][:30] for row in rows]}"
    )
    assert any("N" in row["motif"] for row in rows), (
        f"no reported motif keeps the input 'N': {[row['motif'] for row in rows]}"
    )


@pytest.mark.xfail(
    strict=False,
    reason="WP2 target: a window with zero candidate regions raises FileNotFoundError on the missing final_results.tsv",
)
def test_zero_tr_input_is_safe(tmp_path) -> None:
    """A sequence without any TR must produce an empty, header-only table - no crash.

    Three independent TR-free inputs are used on purpose: the failure is triggered
    by "this window produced no candidate region at all", which depends on the
    sequence, so a single input would make the test pass or fail by accident.
    """
    failures: list[str] = []
    for seed in (1, 2, 3):
        seq = random_dna(500, seed=seed)
        run = scan_run(tmp_path, seq, name=f"zero_tr_{seed}")
        out = Path(f"{run.prefix}.tsv")
        tail = run.stderr.strip().splitlines()[-1] if run.stderr.strip() else "no stderr"
        if run.proc.returncode != 0:
            failures.append(f"seed {seed}: exit {run.proc.returncode} ({tail})")
        elif not out.exists():
            failures.append(f"seed {seed}: exit 0 but no results table")
        elif read_header(out) != TRF_HEADER:
            failures.append(f"seed {seed}: wrong header {read_header(out)}")
        elif read_tsv(out):
            failures.append(
                f"seed {seed}: {len(read_tsv(out))} calls reported for a TR-free input"
            )
    assert not failures, (
        "scan is not safe on TR-free input: " + "; ".join(failures)
    )


@pytest.mark.xfail(
    strict=False,
    reason="WP2 target: --format brief crashes the HTML report (ColumnNotFoundError: entropy)",
)
def test_brief_format_supports_report_generation(tmp_path) -> None:
    """Every output format must be able to produce the HTML report."""
    seq = random_dna(100, seed=5) + tandem("ATTGG", 20) + random_dna(100, seed=6)
    run = scan_run(tmp_path, seq, ["--format", "brief"], name="brief_report")
    assert run.proc.returncode == 0, (
        f"--format brief failed with the default --skip-report=False "
        f"(rc={run.proc.returncode}):\n{run.stderr[-4000:]}"
    )
    assert Path(f"{run.prefix}.web_summary.html").exists()


@pytest.mark.xfail(
    strict=False,
    reason="WP2 target: --format bed emits blockSizes=end-start and itemRgb='.', i.e. invalid BED12",
)
def test_bed12_output_is_valid(tmp_path) -> None:
    """``--format bed`` must be valid BED12 in a ``.bed`` file."""
    seq = random_dna(100, seed=10) + tandem("ATTGG", 20) + random_dna(100, seed=11)
    run = scan_run(tmp_path, seq, ["--format", "bed"], name="bed")
    assert_succeeded(run)

    bed_path = Path(f"{run.prefix}.bed")
    assert bed_path.exists(), (
        "expected a .bed file next to the .tsv, found "
        f"{sorted(p.name for p in tmp_path.iterdir())}"
    )

    lines = [ln for ln in bed_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines, "the perfect ATTGG x 20 array produced no BED line"
    for line in lines:
        fields = line.split("\t")
        assert len(fields) == 12, f"BED line has {len(fields)} columns: {line}"
        chrom, start, end, name, score, strand, thick_start, thick_end, \
            item_rgb, block_count, block_sizes, block_starts = fields
        assert chrom and name
        start, end = int(start), int(end)
        thick_start, thick_end = int(thick_start), int(thick_end)
        assert int(score) >= 0
        assert strand in {"+", "-", "."}

        # BED is 0-based half-open; the 1-based closed length is end - start.
        sizes = [int(x) for x in block_sizes.split(",") if x]
        assert sum(sizes) == end - start, (
            f"blockSizes {sizes} sum to {sum(sizes)} but start..end is {start}..{end} "
            f"({end - start} bp)"
        )
        assert thick_start == start and thick_end == end, (
            f"thickStart/thickEnd {thick_start}/{thick_end} != {start}/{end}"
        )
        parts = item_rgb.split(",")
        assert len(parts) == 3 and all(p.isdigit() and 0 <= int(p) <= 255 for p in parts), (
            f"itemRgb {item_rgb!r} is not a valid RGB triple (BED12 requires e.g. 0,0,0)"
        )
        assert int(block_count) == len(sizes)
        offsets = [int(x) for x in block_starts.split(",") if x]
        assert len(offsets) == len(sizes) and offsets[0] == 0


def test_skip_cigar_keeps_other_fields(tmp_path) -> None:
    """``--skip-cigar`` writes ``'.'`` but keeps a correct copy number."""
    seq = random_dna(100, seed=12) + tandem("ATTGG", 40, 0.05, seed=13) + random_dna(100, seed=14)
    run = scan_run(tmp_path, seq, ["--skip-cigar"], name="nocigar")
    assert_succeeded(run)

    rows = overlapping(run.rows, 101, 300)
    assert rows, "the ATTGG x 40 array was not called"
    for row in rows:
        assert row["cigar"] == ".", f"--skip-cigar still emitted cigar {row['cigar']!r}"
        assert float(row["copyNumber"]) > 0, "--skip-cigar dropped copyNumber"
    assert max(float(r["copyNumber"]) for r in rows) >= 35


@pytest.mark.xfail(
    strict=False,
    reason="WP3 target: --secondary is inert - no sub-optimal harmonic annotation is ever emitted",
)
def test_secondary_annotation_is_reported(tmp_path) -> None:
    """A near-dimer repeat must also report its period-5 (secondary) reading.

    The array is ``(ATTGG ATTGA) x 40``: the period-10 reading is perfect, and the
    period-5 reading (``ATTGG``) scores slightly lower but well above 0.8x, so
    ``--secondary 0.8`` must emit both.
    """
    unit = "ATTGG" + "ATTGA"
    seq = random_dna(100, seed=15) + tandem(unit, 40) + random_dna(100, seed=16)
    run = scan_run(tmp_path, seq, ["--secondary", "0.8"], name="secondary")
    assert_succeeded(run)

    rows = overlapping(run.rows, 101, 900)
    assert rows, "the near-dimer array was not called"
    periods = {int(r["period"]) for r in rows}
    assert len(periods) >= 2, (
        f"--secondary 0.8 emitted a single period ({periods}); secondary/harmonic "
        "annotations are never reported"
    )
    primary = max(float(r["score"]) for r in rows)
    for row in rows:
        assert float(row["score"]) >= 0.8 * primary, (
            f"secondary score {row['score']} is below 0.8 x primary {primary}"
        )


@pytest.mark.xfail(
    strict=False,
    reason=(
        "WP2 target: scoring parameters do not reach the DP/score "
        "(reported score unchanged for --mismatch-penalty 2 vs 9)"
    ),
)
def test_scoring_parameters_change_the_score(tmp_path) -> None:
    """``--mismatch-penalty`` must change the reported score of the same input."""
    seq = random_dna(100, seed=17) + tandem("ATTGG", 40, 0.12, seed=18) + random_dna(100, seed=19)

    best_scores = {}
    for penalty in ("2", "9"):
        run = scan_run(tmp_path, seq, ["--mismatch-penalty", penalty], name=f"mm{penalty}")
        assert_succeeded(run)
        rows = overlapping(run.rows, 101, 300)
        assert rows, f"the mutated array was not called with --mismatch-penalty {penalty}"
        best_scores[penalty] = max(float(r["score"]) for r in rows)

    assert best_scores["2"] != best_scores["9"], (
        "--mismatch-penalty 2 and 9 produced the identical score "
        f"{best_scores['2']}; the parameter never reaches scoring"
    )


def test_low_copy_short_tr_is_recalled(tmp_path) -> None:
    """P=20, cn=1.5, no mutations, random flanks: must be recalled (coverage >= 0.7).

    Output thresholds are relaxed (``-c 1.0 -s 20``) so the test measures detector
    recall and not the default reporting cut-offs.  Three independent flanking
    contexts are checked, because a *detector* must not depend on what surrounds
    the array.
    """
    unit = random_dna(20, seed=77)  # deliberately non-periodic: 20 bp minimal period
    for seed in (1, 3, 4):
        seq = (
            random_dna(200, seed=seed)
            + partial_tandem(unit, 1.5)
            + random_dna(200, seed=seed + 100)
        )
        run = scan_run(tmp_path, seq, ["-c", "1.0", "-s", "20"], name=f"lowcopy20_{seed}")
        assert_succeeded(run)
        got = coverage(run.rows, 201, 230)
        assert got >= 0.7, (
            f"low-copy P=20 cn=1.5 TR coverage {got:.0%} < 70% (flank seed {seed}); rows="
            f"{[(r['start'], r['end'], r['period']) for r in run.rows]}"
        )


@pytest.mark.xfail(
    strict=False,
    reason="WP3 target: P=60 cn=1.8 mr=5% is only partially recalled (69% coverage; the array start is truncated)",
)
def test_low_copy_medium_tr_is_recalled(tmp_path) -> None:
    """P=60, cn=1.8, 5% mutations, random flanks: must be recalled (coverage >= 0.7)."""
    unit = random_dna(60, seed=88)  # non-periodic: 60 bp minimal period
    for seed in (1, 2, 3):
        seq = (
            random_dna(200, seed=seed)
            + partial_tandem(unit, 1.8, 0.05, seed=seed + 50)
            + random_dna(200, seed=seed + 100)
        )
        run = scan_run(tmp_path, seq, ["-c", "1.0", "-s", "20"], name=f"lowcopy60_{seed}")
        assert_succeeded(run)
        got = coverage(run.rows, 201, 308)
        assert got >= 0.7, (
            f"low-copy P=60 cn=1.8 TR coverage {got:.0%} < 70% (flank seed {seed}); rows="
            f"{[(r['start'], r['end'], r['period']) for r in run.rows]}"
        )


@pytest.mark.xfail(
    strict=False,
    reason="WP3 target: P=200 cn=20 mr=15% is truncated to a few percent of the locus (0.5% length truncation)",
)
def test_high_divergence_long_motif_p200(tmp_path) -> None:
    """P=200, cn=20, 15% mutations: locus coverage >= 0.8."""
    unit = random_dna(200, seed=25)
    seq = random_dna(500, seed=26) + tandem(unit, 20, 0.15, seed=27) + random_dna(500, seed=28)
    run = scan_run(tmp_path, seq, ["-c", "1.0", "-s", "20"], name="hd200")
    assert_succeeded(run)
    got = coverage(run.rows, 501, 4500)
    assert got >= 0.8, (
        f"high-divergence P=200 TR coverage {got:.1%} < 80%; rows="
        f"{[(r['start'], r['end'], r['period']) for r in run.rows][:12]}"
    )


@pytest.mark.xfail(
    strict=False,
    reason="WP3 target: P=600 cn=15 mr=15% is truncated to a few percent of the locus",
)
def test_high_divergence_long_motif_p600(tmp_path) -> None:
    """P=600, cn=15, 15% mutations: locus coverage >= 0.8."""
    unit = random_dna(600, seed=29)
    seq = random_dna(500, seed=30) + tandem(unit, 15, 0.15, seed=31) + random_dna(500, seed=32)
    run = scan_run(tmp_path, seq, ["-c", "1.0", "-s", "20"], name="hd600")
    assert_succeeded(run)
    got = coverage(run.rows, 501, 9500)
    assert got >= 0.8, (
        f"high-divergence P=600 TR coverage {got:.1%} < 80%; rows="
        f"{[(r['start'], r['end'], r['period']) for r in run.rows][:12]}"
    )


@pytest.mark.xfail(
    strict=False,
    reason=(
        "WP3 target: X-drop absent - two TR blocks are merged across a "
        "400 bp random insert (nested TE pass-through)"
    ),
)
def test_nested_element_is_not_passed_through(tmp_path) -> None:
    """Two 2 kb arrays separated by 400 bp of random DNA must not merge into one call."""
    seq = tandem("ATTGG", 400) + random_dna(400, seed=33) + tandem("ATTGG", 400)
    run = scan_run(tmp_path, seq, name="nested")
    assert_succeeded(run)
    got = coverage(run.rows, 2001, 2400)
    assert got < 0.2, (
        f"{got:.0%} of the 400 bp non-repetitive insert (2001-2400) was swallowed "
        "into the repeat call(s): "
        f"{[(r['start'], r['end'], r['period']) for r in run.rows]}"
    )


def test_cross_window_stitching_is_invariant(tmp_path) -> None:
    """A 4.5 kb array spanning a window boundary must be reported once, unbroken."""
    seq = random_dna(300, seed=34) + tandem("ACGTT", 900) + random_dna(300, seed=35)
    assert len(seq) == 5100
    run = scan_run(
        tmp_path, seq,
        ["--seq-win-size", "2000", "--seq-ovlp-size", "400"],
        name="crosswin",
    )
    assert_succeeded(run)

    rows = overlapping(run.rows, 301, 4800)
    assert rows, "the window-spanning array was not called at all"
    assert coverage(rows, 301, 4800) >= 0.9, (
        f"only {coverage(rows, 301, 4800):.0%} of the 4.5 kb array was covered; "
        f"rows={[(r['start'], r['end']) for r in rows]}"
    )
    assert_pairwise_disjoint(rows)
    assert len(rows) == 1, (
        "the array was fragmented/duplicated across window boundaries: "
        f"{[(r['start'], r['end'], r['period']) for r in rows]}"
    )
    assert int(rows[0]["period"]) == 5
