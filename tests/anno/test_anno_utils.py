"""Unit tests for pure utility functions in vampire._anno."""

import numpy as np
import polars as pl
import pytest

from vampire._anno import (
    canonicalize_motif_str,
    rc,
    calculate_phase_difference,
    calculate_edit_distance_between_motifs,
    split_ops,
    make_raw,
    _select_best_ksize,
    _fold_to_fundamental_period,
)


class TestCanonicalizeMotifStr:
    """Tests for canonicalize_motif_str (Booth algorithm)."""

    @pytest.mark.parametrize(
        "motif,expected",
        [
            ("A", "A"),
            ("AT", "AT"),
            ("TA", "AT"),
            ("AAA", "AAA"),
            ("TGGAT", "ATTGG"),
            ("ATGATG", "ATGATG"),
            ("TGATGA", "ATGATG"),
            ("CCAGCCAG", "AGCCAGCC"),
        ],
    )
    def test_canonicalize(self, motif, expected):
        assert canonicalize_motif_str(motif) == expected

    def test_empty(self):
        assert canonicalize_motif_str("") == ""


class TestRC:
    """Tests for reverse complement."""

    @pytest.mark.parametrize(
        "seq,expected",
        [
            ("A", "T"),
            ("AT", "AT"),
            ("GC", "GC"),
            ("TGGAT", "ATCCA"),
            ("ATCCA", "TGGAT"),
            ("NNN", "NNN"),
            ("ACGT", "ACGT"),
        ],
    )
    def test_rc(self, seq, expected):
        assert rc(seq) == expected


class TestCalculatePhaseDifference:
    """Tests for calculate_phase_difference."""

    @pytest.mark.parametrize(
        "m1,m2,expected",
        [
            ("ATGTTT", "TGTTTA", 5),
            ("ATGAGG", "GAGGAT", 4),
            ("TGGAT", "ATTGG", 2),
            ("ATTC", "ATTCG", 0),
        ],
    )
    def test_phase(self, m1, m2, expected):
        result = calculate_phase_difference(m1, m2)
        assert result == expected


class TestEditDistanceBetweenMotifs:
    """Tests for calculate_edit_distance_between_motifs."""

    def test_identical(self):
        m = np.array([0, 1, 2, 3])  # A, T, G, C
        assert calculate_edit_distance_between_motifs(m, m) == 0

    def test_one_mismatch(self):
        m1 = np.array([0, 1, 2, 3])  # ATGC
        m2 = np.array([0, 1, 2, 0])  # ATGA
        assert calculate_edit_distance_between_motifs(m1, m2) == 1

    def test_rotation_invariant_distance(self):
        # TGGAT vs ATTGG are rotations, edit distance should be 0
        from vampire._utils import encode_seq_to_array

        m1 = encode_seq_to_array("TGGAT")
        m2 = encode_seq_to_array("ATTGG")
        assert calculate_edit_distance_between_motifs(m1, m2) == 0


class TestSplitOps:
    """Tests for split_ops (CIGAR block splitting)."""

    def test_perfect_match(self):
        ops = ["=", "=", "=", "=", "="]
        result = split_ops(ops, 5, 2)
        assert len(result) == 1
        start, end, distance, score, cigar = result[0]
        assert start == 0
        assert end == 4
        assert distance == 0
        assert cigar == "5=/"

    def test_with_mismatch(self):
        ops = ["=", "=", "X", "=", "="]
        result = split_ops(ops, 5, 2)
        assert len(result) == 1
        assert result[0][2] == 1  # distance

    def test_exceeds_max_distance(self):
        ops = ["X", "X", "X", "X", "X"]
        result = split_ops(ops, 5, 2)
        assert len(result) == 0  # all blocks exceed max_distance

    def test_multi_blocks(self):
        ops = ["=", "=", "=", "=", "=", "=", "=", "=", "=", "="]
        result = split_ops(ops, 5, 0)
        assert len(result) == 2
        assert result[0][0] == 0
        assert result[0][1] == 4
        assert result[1][0] == 5
        assert result[1][1] == 9


class TestMakeRaw:
    """Tests for make_raw."""

    def _make_anno_df(self, rows):
        return pl.DataFrame(
            rows,
            schema={
                "chrom": pl.Utf8,
                "length": pl.Int64,
                "start": pl.Int64,
                "end": pl.Int64,
                "motif": pl.Int64,
                "orientation": pl.Utf8,
                "sequence": pl.Utf8,
                "score": pl.Int64,
                "cigar": pl.Utf8,
            },
        )

    def _make_motif_df(self, rows):
        return pl.DataFrame(
            rows,
            schema={"id": pl.Int64, "motif": pl.Utf8, "copyNumber": pl.Float64, "label": pl.Utf8},
        )

    def test_canonicalizes_and_deduplicates_rotations(self):
        motif_df = self._make_motif_df(
            [{"id": 0, "motif": "ATTGG", "copyNumber": 0.0, "label": "A"}]
        )
        anno_df = self._make_anno_df([
            {"chrom": "s1", "length": 10, "start": 0, "end": 4, "motif": 0, "orientation": "+", "sequence": "ATTGG", "score": 10, "cigar": "5=/"},
            {"chrom": "s1", "length": 10, "start": 5, "end": 9, "motif": 0, "orientation": "+", "sequence": "GGATT", "score": 10, "cigar": "5=/"},
        ])
        anno_out, concise_out, motif_out, dist_out = make_raw(
            anno_df, pl.DataFrame(), motif_df, pl.DataFrame(), 2, 7, 7, 7
        )

        assert motif_out.shape[0] == 1
        assert motif_out.item(0, "motif") == "ATTGG"
        assert motif_out.item(0, "copyNumber") == 2.0
        assert motif_out.item(0, "label") == "A"
        assert anno_out["cigar"].to_list() == ["5=/", "5=/"]
        assert anno_out["copyNumber"].to_list() == [1.0, 1.0]

    def test_reverse_complement_is_normalized(self):
        motif_df = self._make_motif_df(
            [{"id": 0, "motif": "ATTGG", "copyNumber": 0.0, "label": "B"}]
        )
        # rc("CCAAT") == "ATTGG"
        anno_df = self._make_anno_df([
            {"chrom": "s2", "length": 5, "start": 0, "end": 4, "motif": 0, "orientation": "-", "sequence": "CCAAT", "score": 10, "cigar": "5=/"},
        ])
        anno_out, concise_out, motif_out, dist_out = make_raw(
            anno_df, pl.DataFrame(), motif_df, pl.DataFrame(), 2, 7, 7, 7
        )

        assert motif_out.item(0, "motif") == "ATTGG"
        assert motif_out.item(0, "label") == "B"

    def test_gap_rows_preserved_as_gaps(self):
        motif_df = self._make_motif_df(
            [{"id": 0, "motif": "ATTGG", "copyNumber": 0.0, "label": "C"}]
        )
        anno_df = self._make_anno_df([
            {"chrom": "s3", "length": 8, "start": 1, "end": 5, "motif": 0, "orientation": "+", "sequence": "ATTGG", "score": 10, "cigar": "5=/"},
            {"chrom": "s3", "length": 8, "start": 6, "end": 8, "motif": None, "orientation": None, "sequence": "AAA", "score": 0, "cigar": "3N"},
        ])
        anno_out, concise_out, motif_out, dist_out = make_raw(
            anno_df, pl.DataFrame(), motif_df, pl.DataFrame(), 2, 7, 7, 7
        )

        # Unannotated gap row stays unannotated instead of polluting the raw motif catalog.
        gap_row = anno_out.filter(pl.col("sequence") == "AAA").row(0, named=True)
        assert gap_row["cigar"] == "3N"
        assert gap_row["copyNumber"] == 0.0
        assert gap_row["motif"] is None
        assert gap_row["orientation"] is None
        assert motif_out.shape[0] == 1
        assert motif_out.item(0, "motif") == "ATTGG"
        assert concise_out.item(0, "copyNumber") == 1.0
        assert concise_out.item(0, "motif") == "0"

    def test_partial_copies_assigned_to_complete_raw_motifs(self):
        # Complete 10-bp raw motifs build the catalog; 6-bp partial tail maps onto its
        # closest complete motif with fractional copyNumber and real CIGAR (no '/').
        m0 = "ACGTACGTAC"
        m1 = "ACGTACGTAG"
        motif_df = self._make_motif_df([
            {"id": 0, "motif": m0, "copyNumber": 2.6, "label": "UNKNOWN"},
            {"id": 1, "motif": m1, "copyNumber": 1.0, "label": "UNKNOWN"},
        ])
        anno_df = self._make_anno_df([
            {"chrom": "s1", "length": 26, "start": 1, "end": 10, "motif": 0, "orientation": "+", "sequence": m0, "score": 20, "cigar": "10=/"},
            {"chrom": "s1", "length": 26, "start": 11, "end": 20, "motif": 0, "orientation": "+", "sequence": m0, "score": 20, "cigar": "10=/"},
            {"chrom": "s1", "length": 26, "start": 21, "end": 26, "motif": 0, "orientation": "+", "sequence": "ACGTAC", "score": 12, "cigar": "6="},
            {"chrom": "s2", "length": 12, "start": 1, "end": 10, "motif": 1, "orientation": "+", "sequence": m1, "score": 20, "cigar": "10=/"},
            {"chrom": "s2", "length": 12, "start": 11, "end": 12, "motif": 1, "orientation": "+", "sequence": "AC", "score": 4, "cigar": "2="},
        ])
        anno_out, concise_out, motif_out, dist_out = make_raw(
            anno_df, pl.DataFrame(), motif_df, pl.DataFrame(), 2, 4, 7, 4
        )

        # Only the 2 complete 10-bp motifs enter the catalog (no 6-bp or 2-bp fragment motifs).
        assert motif_out.shape[0] == 2
        assert all(len(m) == 10 for m in motif_out["motif"].to_list())
        # s1 total copyNumber is 2.6 (not inflated to 3.0), s2 is 1.2 (2-bp tie broken via parent 1).
        cn_by_chrom = dict(zip(concise_out["chrom"], concise_out["copyNumber"]))
        assert cn_by_chrom["s1"] == pytest.approx(2.6, abs=1e-6)
        assert cn_by_chrom["s2"] == pytest.approx(1.2, abs=1e-6)
        # The 2-bp tail on s2 broke its exact edit-distance tie toward parent motif 1 (id "1").
        s2_rows = anno_out.filter(pl.col("chrom") == "s2")
        assert s2_rows["motif"].to_list() == ["1", "1"]
        assert "/" not in s2_rows["cigar"].to_list()[1]

    def test_divergent_isolated_partial_copy_kept_standalone(self):
        motif_df = self._make_motif_df([
            {"id": 0, "motif": "AAAAAAAAAA", "copyNumber": 2.0, "label": "A"},
            {"id": 1, "motif": "CGCGCGCGCG", "copyNumber": 0.6, "label": "B"},
        ])
        anno_df = self._make_anno_df([
            {"chrom": "s1", "length": 26, "start": 1, "end": 10, "motif": 0, "orientation": "+", "sequence": "AAAAAAAAAA", "score": 20, "cigar": "10=/"},
            {"chrom": "s1", "length": 26, "start": 11, "end": 20, "motif": 0, "orientation": "+", "sequence": "AAAAAAAAAA", "score": 20, "cigar": "10=/"},
            {"chrom": "s1", "length": 26, "start": 21, "end": 26, "motif": 1, "orientation": "+", "sequence": "CGCGCG", "score": 12, "cigar": "6="},
        ])
        anno_out, concise_out, motif_out, dist_out = make_raw(
            anno_df, pl.DataFrame(), motif_df, pl.DataFrame(), 2, 4, 7, 4
        )
        # Similarity between CGCGCG and AAAAAAAAAA is 0.0 < 0.6 -> kept as standalone raw motif.
        assert motif_out.shape[0] == 2
        assert "CGCGCG" in motif_out["motif"].to_list()

    def test_all_partial_fallback_no_crash(self):
        motif_df = self._make_motif_df([
            {"id": 0, "motif": "ACGTACGTAC", "copyNumber": 0.6, "label": "A"},
        ])
        anno_df = self._make_anno_df([
            {"chrom": "s1", "length": 6, "start": 1, "end": 6, "motif": 0, "orientation": "+", "sequence": "ACGTAC", "score": 12, "cigar": "6="},
        ])
        anno_out, concise_out, motif_out, dist_out = make_raw(
            anno_df, pl.DataFrame(), motif_df, pl.DataFrame(), 2, 4, 7, 4
        )
        assert motif_out.shape[0] == 1
        assert concise_out.item(0, "copyNumber") == 1.0

    def test_partial_delimiter_pipe_in_concise_and_1dec_anno_copynumber(self):
        from vampire._report_utils import get_copy_number

        m0 = "ATGCCGTAGTC"  # 11 bp non-periodic -> 7/11 = 0.63636..., rounds to 0.6 in anno_out
        motif_df = self._make_motif_df([
            {"id": 0, "motif": m0, "copyNumber": 2.3, "label": "UNKNOWN"},
        ])
        anno_df = self._make_anno_df([
            {"chrom": "s1", "length": 25, "start": 1, "end": 7, "motif": 0, "orientation": "+", "sequence": m0[4:], "score": 14, "cigar": "4H7=|"},
            {"chrom": "s1", "length": 25, "start": 8, "end": 18, "motif": 0, "orientation": "+", "sequence": m0, "score": 22, "cigar": "11=/"},
            {"chrom": "s1", "length": 25, "start": 19, "end": 25, "motif": 0, "orientation": "+", "sequence": m0[:7], "score": 14, "cigar": "7=4H|"},
        ])
        anno_out, concise_out, motif_out, _ = make_raw(
            anno_df, pl.DataFrame(), motif_df, pl.DataFrame(), 2, 4, 7, 4
        )
        # 1-decimal rounding in annotation.tsv, exact unrounded sum (7/11 + 1 + 7/11 = 2.2727 -> 2.3) in concise.tsv
        assert anno_out["copyNumber"].to_list() == [0.6, 1.0, 0.6]
        assert anno_out["cigar"].to_list() == ["4H7=|", "11=/", "7=4H|"]
        assert concise_out.item(0, "copyNumber") == 2.3
        # Every partial copy carries explicit H hard-clips and trailing `|` in both annotation & concise
        concise_cigar = concise_out.item(0, "cigar")
        assert concise_cigar == "4H7=|11=/7=4H|"
        assert get_copy_number(concise_cigar, 11) == 2.3
        assert get_copy_number("1H68=|69=/69=/46=23H|", 69) == 3.7


class TestFoldToFundamentalPeriod:
    """Tests for _fold_to_fundamental_period."""

    def test_single_spurious_short_call_does_not_collapse_lengths(self):
        # One 1 bp mis-call must not make every 69 bp call fold down to 1.
        lengths = [69] * 10 + [68] * 3 + [1, 2, 4, 5]
        assert _fold_to_fundamental_period(lengths) == [69] * 10 + [68] * 3 + [1, 2, 4, 5]

    def test_dimers_fold_onto_dominant_period(self):
        lengths = [69, 69, 69, 138, 137]
        assert _fold_to_fundamental_period(lengths) == [69, 69, 69, 69, 69]

    def test_non_multiple_is_left_alone(self):
        # 307 / 69 = 4.45, well outside tolerance.
        assert _fold_to_fundamental_period([69, 307]) == [69, 307]

    def test_phase_variant_is_left_alone(self):
        # 68 / 69 rounds to k=1, so it is not a multiple of the base.
        assert _fold_to_fundamental_period([69, 68]) == [69, 68]

    def test_uniform_lengths_pass_through(self):
        assert _fold_to_fundamental_period([69, 69, 69]) == [69, 69, 69]

    def test_all_dimers_are_not_folded(self):
        # The dominant period is the dimer itself; behaviour is unchanged.
        assert _fold_to_fundamental_period([138, 138, 207]) == [138, 138, 207]


class TestSelectBestKsize:
    """Tests for _select_best_ksize."""

    def _make_per(self, near_ratio: float, mean_dev: float = 1.0, valid_ratio: float = 0.5) -> dict[str, float]:
        return {
            "near_ratio": near_ratio,
            "mean_dev": mean_dev,
            "valid_ratio": valid_ratio,
        }

    def test_short_period_prefers_small_k(self):
        # A 2 bp motif (e.g. AT) should get k=3, not k=17.
        candidate_k = [17, 13, 11, 9, 7, 5, 3]
        periodicity = {
            17: self._make_per(near_ratio=1.0),
            13: self._make_per(near_ratio=1.0),
            11: self._make_per(near_ratio=1.0),
            9: self._make_per(near_ratio=1.0),
            7: self._make_per(near_ratio=1.0),
            5: self._make_per(near_ratio=1.0),
            3: self._make_per(near_ratio=1.0),
        }
        assert _select_best_ksize(2.0, periodicity, candidate_k) == 3

    def test_long_period_prefers_larger_k(self):
        # A 53 bp motif: k values in [5, 31] are valid.  If one of them shows a
        # clear periodicity signal above the threshold, it wins regardless of
        # being exactly at period/2.
        candidate_k = [31, 25, 17, 13, 11, 9, 7, 5, 3]
        periodicity = {
            31: self._make_per(near_ratio=0.30),
            25: self._make_per(near_ratio=0.32),
            17: self._make_per(near_ratio=0.33),
            13: self._make_per(near_ratio=0.34),
            11: self._make_per(near_ratio=0.33),
            9: self._make_per(near_ratio=0.32),
            7: self._make_per(near_ratio=0.31),
            5: self._make_per(near_ratio=0.29),
            3: self._make_per(near_ratio=0.10),
        }
        # 13 has the highest near_ratio and is above the 0.05 threshold.
        assert _select_best_ksize(53.0, periodicity, candidate_k) == 13

    def test_long_period_prefers_target_on_weak_signal(self):
        # When no k reaches the near_ratio threshold, fall back to the k
        # closest to period/2.
        candidate_k = [31, 25, 17, 13, 11, 9, 7, 5, 3]
        periodicity = {
            31: self._make_per(near_ratio=0.03),
            25: self._make_per(near_ratio=0.02),
            17: self._make_per(near_ratio=0.03),
            13: self._make_per(near_ratio=0.02),
            11: self._make_per(near_ratio=0.01),
            9: self._make_per(near_ratio=0.01),
            7: self._make_per(near_ratio=0.01),
            5: self._make_per(near_ratio=0.03),
            3: self._make_per(near_ratio=0.01),
        }
        # period=53 -> target=25, all below threshold -> fall back to closest.
        assert _select_best_ksize(53.0, periodicity, candidate_k) == 25

    def test_no_period_estimate_falls_back_to_mean_dev(self):
        candidate_k = [17, 13, 9, 5, 3]
        periodicity = {
            17: self._make_per(near_ratio=0.1, mean_dev=50.0),
            13: self._make_per(near_ratio=0.2, mean_dev=30.0),
            9: self._make_per(near_ratio=0.3, mean_dev=10.0),
            5: self._make_per(near_ratio=0.4, mean_dev=5.0),
            3: self._make_per(near_ratio=0.5, mean_dev=1.0),
        }
        assert _select_best_ksize(None, periodicity, candidate_k) == 3

    def test_k_exceeding_period_is_filtered(self):
        # period=10 -> max_k=10, so 17/13/11 are filtered out even if they look
        # good by near_ratio.  Among the remaining valid k [5, 7, 9], the one
        # with the highest near_ratio wins.
        candidate_k = [17, 13, 11, 9, 7, 5, 3]
        periodicity = {
            17: self._make_per(near_ratio=0.9),
            13: self._make_per(near_ratio=0.9),
            11: self._make_per(near_ratio=0.9),
            9: self._make_per(near_ratio=0.4),
            7: self._make_per(near_ratio=0.5),
            5: self._make_per(near_ratio=0.6),
            3: self._make_per(near_ratio=0.3),
        }
        assert _select_best_ksize(10.0, periodicity, candidate_k) == 5

