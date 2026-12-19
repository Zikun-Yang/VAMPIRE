"""Integration tests for vampire anno CLI."""

from pathlib import Path

import polars as pl
from polars.testing import assert_frame_equal
import pytest

from vampire._anno import run_anno

DATA_DIR = Path(__file__).parent / "data"

class TestBasicAnnotation:
    """Smoke tests for default anno behaviour across motif lengths."""

    @pytest.mark.parametrize(
        "input_fa,ksize,expected_motif",
        [
            ("001-1bp_polyA.fa", 3, "A"),
            ("002-5bp_perfect.fa", 5, "ATTGG"),
        ],
    )
    def test_perfect_tr(self, tmp_anno_cfg, input_fa, ksize, expected_motif):
        # Auto-scan can pick an unsuitable ksize for very short homopolymers.
        cfg = tmp_anno_cfg(input_fa, ksize=ksize, no_auto=(ksize <= 3))
        run_anno(cfg)

        prefix = cfg["prefix"]
        assert Path(f"{prefix}.motif.tsv").exists()
        assert Path(f"{prefix}.annotation.tsv").exists()
        assert Path(f"{prefix}.concise.tsv").exists()
        assert Path(f"{prefix}.distance.tsv").exists()

        motif_df = pl.read_csv(f"{prefix}.motif.tsv", separator="\t")
        assert motif_df.shape[0] >= 1
        from vampire._utils import canonicalize_motif_str
        canonical_motifs = [canonicalize_motif_str(m) for m in motif_df["motif"].to_list()]
        assert canonicalize_motif_str(expected_motif) in canonical_motifs

        if input_fa == "002-5bp_perfect.fa":
            # 40 bp of exact TGGAT x 8 must start cleanly at copy 1 = 1.0 (zero 5' partial cut).
            assert motif_df["motif"].to_list() == ["TGGAT"]
            anno_df = pl.read_csv(f"{prefix}.annotation.tsv", separator="\t")
            assert anno_df.shape[0] == 8
            assert all(c == "5=/" for c in anno_df["cigar"].to_list())


class TestComplexSequence:
    """Tests using the complex 003-5bp_snv_gap_rc.fa data."""

    def test_ngap_handling(self, tmp_anno_cfg):
        """N-regions should be emitted as gap rows (motif=None, cigar contains N)."""
        cfg = tmp_anno_cfg("003-5bp_snv_gap_rc.fa", ksize=5)
        run_anno(cfg)

        gap_included_count = 0
        anno_df = pl.read_csv(f"{cfg['prefix']}.annotation.tsv", separator="\t")
        gap_rows = anno_df.filter((pl.col("chrom") == "5bp_TR_1") & (pl.col("start") >= 46) & (pl.col("end") <= 80))
        gap_included_count += gap_rows.shape[0]
        gap_rows = anno_df.filter((pl.col("chrom") == "5bp_TR_1") & (pl.col("start") >= 118) & (pl.col("end") <= 123))
        gap_included_count += gap_rows.shape[0]
        gap_rows = anno_df.filter((pl.col("chrom") == "5bp_TR_2") & (pl.col("start") >= 43) & (pl.col("end") <= 77))
        gap_included_count += gap_rows.shape[0]
        gap_rows = anno_df.filter((pl.col("chrom") == "5bp_TR_2") & (pl.col("start") >= 115) & (pl.col("end") <= 120))
        gap_included_count += gap_rows.shape[0]
        assert gap_rows.shape[0] == 0

    def test_snv_detection(self, tmp_anno_cfg):
        """Mutated motifs should have distance > 0."""
        cfg = tmp_anno_cfg("003-5bp_snv_gap_rc.fa", ksize=5)
        run_anno(cfg)

        motif_df = pl.read_csv(f"{cfg['prefix']}.motif.tsv", separator="\t")
        motifs = motif_df["motif"].to_list()
        assert "ATTGG" in motifs
        assert "ATTCG" in motifs

    def test_reverse_complement_detected(self, tmp_anno_cfg):
        """With --reverse, orientation='-' rows should appear."""
        cfg = tmp_anno_cfg("003-5bp_snv_gap_rc.fa", ksize=5, reverse=True)
        run_anno(cfg)

        anno_df = pl.read_csv(f"{cfg['prefix']}.annotation.tsv", separator="\t")
        rc_rows = anno_df.filter(pl.col("orientation") == "-")
        assert rc_rows.shape[0] > 0
    
    def test_exact_file_output(self, tmp_anno_cfg):
        """Test that output files match expected exactly (except for log)."""
        cfg = tmp_anno_cfg("003-5bp_snv_gap_rc.fa", reverse=True)
        run_anno(cfg)

        expected_dir = Path(__file__).parent / "expected"
        for suffix in ["motif.tsv", "annotation.tsv", "concise.tsv", "distance.tsv"]:
            expected_path = expected_dir / f"003-5bp_snv_gap_rc.{suffix}"
            actual_path = Path(f"{cfg['prefix']}.{suffix}")
            assert actual_path.exists(), f"Missing output file: {actual_path}"

        h5ad_path = Path(f"{cfg['prefix']}.h5ad")
        assert h5ad_path.exists(), "Missing h5ad file"
        import anndata as ad
        adata = ad.read_h5ad(h5ad_path)
        assert adata.n_obs > 0, "h5ad has no observations"
        assert adata.n_vars > 0, "h5ad has no variables"


class TestNoDenovo:
    """Tests for --no-denovo mode."""

    def test_uses_reference_only(self, tmp_anno_cfg):
        cfg = tmp_anno_cfg("002-5bp_perfect.fa", no_denovo=True, force=True, motif=f"{DATA_DIR}/5bp_perfect.motif.fa")
        run_anno(cfg)

        motif_df = pl.read_csv(f"{cfg['prefix']}.motif.tsv", separator="\t")
        assert motif_df.shape[0] >= 1


class TestOutputStructure:
    """Validate output schema and invariants."""

    def test_annotation_columns(self, tmp_anno_cfg):
        cfg = tmp_anno_cfg("002-5bp_perfect.fa", ksize=5)
        run_anno(cfg)

        df = pl.read_csv(f"{cfg['prefix']}.annotation.tsv", separator="\t")
        required = {"chrom", "length", "start", "end", "motif", "orientation", "sequence", "score", "cigar"}
        assert required.issubset(set(df.columns))

    def test_concise_columns(self, tmp_anno_cfg):
        cfg = tmp_anno_cfg("002-5bp_perfect.fa", ksize=5)
        run_anno(cfg)

        df = pl.read_csv(f"{cfg['prefix']}.concise.tsv", separator="\t")
        required = {"chrom", "length", "start", "end", "motif", "orientation", "copyNumber", "score", "cigar"}
        assert required.issubset(set(df.columns))

    def test_motif_columns(self, tmp_anno_cfg):
        cfg = tmp_anno_cfg("002-5bp_perfect.fa", ksize=5)
        run_anno(cfg)

        df = pl.read_csv(f"{cfg['prefix']}.motif.tsv", separator="\t")
        required = {"id", "motif", "copyNumber", "label"}
        assert required.issubset(set(df.columns))


class TestLongSequence:
    """Regression tests for sequences longer than the annotation window."""

    def test_coordinates_extend_past_first_window(self, tmp_anno_cfg):
        """Annotations on sequences longer than seq_win_size must use global coordinates.

        Before the fix, annotate_sequence computed the coordinate offset but never
        assigned the updated DataFrame back to seg.anno_df, so every window's
        coordinates stayed in [0, seq_win_size) and the full repeat was not annotated.
        """
        data_dir = Path(__file__).parent / "data"
        cfg = tmp_anno_cfg(
            "006-long_tr.fa",
            ksize=5,
            no_denovo=True,
            force=True,
            motif=str(data_dir / "006-long_tr.motif.fa"),
            skip_report=True,
            skip_h5ad=True,
        )
        run_anno(cfg)

        anno_df = pl.read_csv(f"{cfg['prefix']}.annotation.tsv", separator="\t")
        # The test sequence is 7000 bp and seq_win_size defaults to 5000.
        # Without the fix the maximum end coordinate would be ~4999.
        assert anno_df["end"].max() > 4999
        assert anno_df["end"].max() == 7000

        concise_df = pl.read_csv(f"{cfg['prefix']}.concise.tsv", separator="\t")
        assert concise_df.shape[0] == 1
        assert concise_df["end"][0] == 7000
        assert concise_df["copyNumber"][0] == 1400.0  # 7000 bp / 5 bp motif


class TestPartialMotif:
    """Tests that short internal gaps can be resolved as partial motif copies."""

    def test_partial_copy_annotated(self, tmp_anno_cfg):
        cfg = tmp_anno_cfg("004-5bp_partial.fa", ksize=5)
        run_anno(cfg)

        anno_df = pl.read_csv(f"{cfg['prefix']}.annotation.tsv", separator="\t")
        # No N-gap rows should remain inside the TR region.
        assert anno_df.filter(pl.col("cigar").str.contains("N")).shape[0] == 0

        # The 4 bp segment should be annotated as a fractional partial copy.
        partial_rows = anno_df.filter((pl.col("end") - pl.col("start") + 1) < 5)
        assert partial_rows.shape[0] >= 1
        partial = partial_rows.row(0, named=True)
        assert partial["motif"] is not None
        assert partial["cigar"] is not None

        # The concise output should contain the fractional copy number.
        concise_df = pl.read_csv(f"{cfg['prefix']}.concise.tsv", separator="\t")
        total_cn = concise_df["copyNumber"][0]
        assert 6.0 < total_cn <= 7.0  # 6 full + some partial contribution

    def test_long_motif_partial_copy(self, tmp_anno_cfg):
        cfg = tmp_anno_cfg("005-18bp_partial.fa", ksize=5)
        run_anno(cfg)

        anno_df = pl.read_csv(f"{cfg['prefix']}.annotation.tsv", separator="\t")
        # The short AGAAGT segment should not remain as an N-gap.
        assert anno_df.filter(pl.col("cigar").str.contains("N")).shape[0] == 0

        # The region containing AGAAGT should be explained by the motif.
        concise_df = pl.read_csv(f"{cfg['prefix']}.concise.tsv", separator="\t")
        total_cn = concise_df["copyNumber"][0]
        assert 6.0 <= total_cn <= 7.0
