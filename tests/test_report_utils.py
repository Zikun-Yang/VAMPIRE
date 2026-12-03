"""Regression tests for ``vampire._report_utils`` and ``anno.pp`` helpers.

Covers: ``__all__`` must contain strings (``import *`` used to raise
``TypeError``), the Hamilton largest-remainder rounding of nucleotide
composition, the zero-length alignment guard, the duplicated first row of
``read_indexed_bed``, the dead figure block in the enrichment plot, and the
``anno --skip-h5ad`` (without ``--skip-report``) report path.
"""

from pathlib import Path

import polars as pl
import pytest

import vampire._report_utils as report_utils
from vampire._report_utils import _stats_cigar, _stats_seq
from vampire._report_utils._plot import plot_enriched_motifs_by_copy_number
from vampire.anno.pp._read import BED_COLS, read_indexed_bed

ROOT_DATA_DIR = Path(__file__).parent
DATA_DIR = ROOT_DATA_DIR / "anno" / "data"


class TestPublicApi:
    def test_all_entries_are_strings(self):
        assert report_utils.__all__
        for name in report_utils.__all__:
            assert isinstance(name, str)
            assert hasattr(report_utils, name)

    def test_star_import_works(self):
        namespace: dict = {}
        exec("from vampire._report_utils import *", namespace)  # noqa: S102
        for name in report_utils.__all__:
            assert name in namespace


class TestNucleotideComposition:
    @pytest.mark.parametrize(
        "seq",
        ["ACGT", "A" * 7 + "C" * 2 + "G", "A" * 2 + "C" + "G" + "T" * 2, "G" * 5 + "T"],
    )
    def test_percentages_sum_to_100_for_pure_acgt(self, seq):
        composition, _ = _stats_seq.calculate_nucleotide_composition(seq)
        assert sum(composition.values()) == 100

    def test_largest_remainder_uses_fractional_parts(self):
        # a=2/7 (28.57), c=1/7 (14.29), g=1/7 (14.29), t=3/7 (42.86)
        # floors 28+14+14+42 = 98; the two spare points belong to the largest
        # fractional parts (t=.86, a=.57), not to the alphabetically last keys
        composition, _ = _stats_seq.calculate_nucleotide_composition("AACGTTT")
        assert composition == {"A": 29, "C": 14, "G": 14, "T": 43}
        assert sum(composition.values()) == 100

    def test_n_is_not_counted_but_entropy_sees_it(self):
        composition, entropy = _stats_seq.calculate_nucleotide_composition("ACGTN")
        assert sum(composition.values()) == 80
        assert composition == {"A": 20, "C": 20, "G": 20, "T": 20}
        assert entropy > 2.0

    def test_empty_sequence(self):
        assert _stats_seq.calculate_nucleotide_composition("") == ({"A": 0, "C": 0, "G": 0, "T": 0}, 0.0)


class TestAlignmentMetrics:
    @pytest.mark.parametrize("seq_len", [0, -1])
    def test_zero_length_is_guarded(self, seq_len):
        assert _stats_cigar.calculate_alignment_metrics([], seq_len) == (0, 0)
        assert _stats_cigar.calculate_alignment_metrics(["=", "X"], seq_len) == (0, 0)

    def test_percentages(self):
        assert _stats_cigar.calculate_alignment_metrics(list("==XID"), 10) == (20, 20)


class TestReadIndexedBed:
    @pytest.fixture
    def bed_gz(self, tmp_path):
        pysam = pytest.importorskip("pysam")
        bed = tmp_path / "regions.bed"
        bed.write_text("chr1\t0\t10\ta\nchr1\t20\t30\tb\nchr2\t0\t5\tc\n")
        gz = str(bed) + ".gz"
        pysam.tabix_compress(str(bed), gz, force=True)
        pysam.tabix_index(gz, preset="bed", force=True)
        return gz

    def test_first_row_is_not_duplicated(self, bed_gz):
        frame = read_indexed_bed(bed_gz, "chr1", 0, 1000, columns=BED_COLS).collect()
        assert frame.height == 2
        assert frame["name"].to_list() == ["a", "b"]
        assert frame["start"].to_list() == [0, 20]
        assert frame["start"].dtype == pl.Int64

    def test_empty_region_returns_empty_frame(self, bed_gz):
        frame = read_indexed_bed(bed_gz, "chr2", 1000, 2000, columns=BED_COLS).collect()
        assert frame.height == 0
        assert frame.columns[:4] == ["chrom", "start", "end", "name"]

    def test_unknown_contig_returns_empty_frame(self, bed_gz):
        frame = read_indexed_bed(bed_gz, "chr3", 0, 1000, columns=BED_COLS).collect()
        assert frame.height == 0


class TestEnrichmentPlot:
    def test_live_legend_layout_is_used(self):
        df = pl.DataFrame(
            {
                "canonical_motif": [f"AC{i}" for i in range(3)],
                "copyNumber": [5.0, 4.0, 3.0],
                "tr_count": [10, 8, 6],
            }
        )
        fig = plot_enriched_motifs_by_copy_number(df)
        assert len(fig.data) == 2  # main bubble panel + legend panel
        # the main panel occupies roughly 60% of the width, from the live layout
        # [0.6, 0.4] — the discarded [0.85, 0.15] block would put it near 0.85
        assert 0.55 <= fig.layout.xaxis.domain[1] <= 0.60
        assert fig.layout.xaxis2.domain[1] == pytest.approx(1.0)


class TestSkipH5adReport:
    def test_anno_skip_h5ad_still_writes_report(self, tmp_path):
        from vampire._anno import run_anno

        prefix = tmp_path / "skip_h5ad"
        cfg = {
            "input": str(DATA_DIR / "002-5bp_perfect.fa"),
            "prefix": str(prefix),
            "job_dir": str(tmp_path / ".vampire"),
            "threads": 1,
            "no_auto": False,
            "ksize": 5,
            "motif": "base",
            "motifnum": 30,
            "kratio": 0.01,
            "kmin": 3,
            "lmin": -1,
            "lmax": -1,
            "seq_win_size": 5000,
            "seq_ovlp_size": 1000,
            "resource": 50,
            "auto": False,
            "no_denovo": False,
            "force": False,
            "reverse": False,
            "annotation_min_similarity": 0.6,
            "finding_min_similarity": 0.8,
            "match_score": 2,
            "mismatch_penalty": 7,
            "gap_open_penalty": 7,
            "gap_extend_penalty": 7,
            "debug": False,
            "skip_report": False,
            "skip_h5ad": True,
        }
        run_anno(cfg)

        assert not Path(f"{prefix}.h5ad").exists()
        report = Path(f"{prefix}.web_summary.html")
        assert report.exists() and report.stat().st_size > 0
        html = report.read_text()
        # placeholders are substituted, and the h5ad-derived numbers are present
        assert "$NUMBER_OF_SAMPLES$" not in html
        assert "$WATERFALL_PLOT$" not in html
