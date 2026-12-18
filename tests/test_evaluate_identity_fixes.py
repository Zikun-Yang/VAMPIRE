"""Regression tests for the evaluate/identity engineering fixes.

Covers: unannotated (".") rows must not crash the readers, the flank halves in
``get_extend_seq_for_precise``, the edlib query/target order in
``calculate_identity_precisely``, the all-indel zero-division guard, and the
single reused worker pool.
"""

from pathlib import Path

import edlib
import numpy as np
import pandas as pd
import pytest

import vampire._identity as identity_module
from vampire._anno import run_anno
from vampire._evaluate import calculate_dist, rotational_distance, run_evaluate
from vampire._identity import (
    _identity_from_cigar,
    calculate_identity_precisely,
    get_extend_seq_for_precise,
    get_motifs,
    read_file,
    run_identity,
)

ROOT_DATA_DIR = Path(__file__).parent


@pytest.fixture(scope="module")
def anno_prefix(tmp_path_factory):
    """Run anno once on the two-locus STR example."""
    tmp_path = tmp_path_factory.mktemp("eval_id_anno")
    cfg = {
        "input": str(ROOT_DATA_DIR / "001-anno_STR.fa"),
        "prefix": str(tmp_path / "output"),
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
        "skip_report": True,
        "skip_h5ad": True,
    }
    run_anno(cfg)
    return cfg["prefix"]


def _append_unannotated_rows(prefix: str, tmp_path: Path) -> str:
    """Copy the anno products and append rows carrying the "." null marker."""
    annotation = pd.read_table(f"{prefix}.annotation.tsv", sep="\t", na_values=["."])
    extra = pd.DataFrame(
        [
            {
                "chrom": annotation["chrom"].iloc[0],
                "length": annotation["length"].iloc[0],
                "start": 1,
                "end": 8,
                "motif": ".",
                "orientation": ".",
                "sequence": "ACGTACGT",
                "score": ".",
                "cigar": ".",
            },
            {
                "chrom": annotation["chrom"].iloc[0],
                "length": annotation["length"].iloc[0],
                "start": 1,
                "end": 4,
                "motif": ".",
                "orientation": ".",
                "sequence": ".",
                "score": ".",
                "cigar": ".",
            },
        ]
    )
    out = tmp_path / "unannotated"
    pd.concat([annotation, extra], ignore_index=True).to_csv(
        f"{out}.annotation.tsv", sep="\t", index=False, na_rep="."
    )
    motif = pd.read_table(f"{prefix}.motif.tsv", sep="\t", na_values=["."])
    motif.to_csv(f"{out}.motif.tsv", sep="\t", index=False, na_rep=".")
    return str(out)


class TestNullMarkerRows:
    def test_read_file_drops_unannotated_rows(self, anno_prefix, tmp_path):
        prefix = _append_unannotated_rows(anno_prefix, tmp_path)
        annotation = read_file(prefix)
        assert not annotation["motif"].isna().any()
        assert not annotation["sequence"].isna().any()
        assert "." not in set(annotation["sequence"])

    def test_evaluate_handles_unannotated_rows(self, anno_prefix, tmp_path):
        prefix = _append_unannotated_rows(anno_prefix, tmp_path)
        run_evaluate(
            {
                "prefix": prefix,
                "output": str(tmp_path / "eval"),
                "threads": 1,
                "percentage": 75,
                "show_distance": False,
            }
        )
        for mode in ("raw", "normalized"):
            for strand in ("merged", "separate"):
                assert (tmp_path / f"eval_{mode}_{strand}_distance.tsv").exists()

    def test_identity_handles_unannotated_rows(self, anno_prefix, tmp_path):
        prefix = _append_unannotated_rows(anno_prefix, tmp_path)
        run_identity(
            {
                "prefix": prefix,
                "output": str(tmp_path / "id"),
                "window_size": 5,
                "threads": 1,
                "mode": "raw",
                "min_indel": 0,
                "max_indel": 0,
            }
        )
        beds = sorted(tmp_path.glob("id_*.bed"))
        assert len(beds) == 2
        for bed in beds:
            df = pd.read_table(bed, comment="#", header=None)
            assert df.shape[0] > 0


class TestExtensionHalves:
    def test_left_uses_adjacent_second_half(self):
        m1 = (["A1", "A2", "A3", "A4"], ["+", "+", "+", "+"])
        m2 = (["B1"], ["+"])
        m3 = (["C1", "C2", "C3", "C4"], ["+", "+", "+", "+"])
        left, direction = get_extend_seq_for_precise(m1, m2, m3)
        # adjacent copies: second half of m1 on the left, first half of m3 on the right
        assert left == ["A3", "A4", "B1", "C1", "C2"]
        assert direction == ["+", "+", "+", "+", "+"]

    def test_missing_flanks_are_no_ops(self):
        m2 = (["B1", "B2"], ["+", "+"])
        left, _ = get_extend_seq_for_precise((None, None), m2, (None, None))
        assert left == ["B1", "B2"]

    def test_single_copy_flank_adds_nothing(self):
        m1 = (["A1"], ["+"])
        m2 = (["B1"], ["+"])
        m3 = (["C1"], ["+"])
        left, _ = get_extend_seq_for_precise(m1, m2, m3)
        assert left == ["B1"]


class TestIdentityAlignment:
    def test_query_is_unextended_window_in_both_directions(self):
        seq1, seq2 = "AAAA", "GGGG"
        seq1_extend, seq2_extend = "CCAAAAAA", "AAAAGGGG"
        task = (0, 1, seq1, seq2, seq1_extend, seq2_extend, 0, 0)
        w1, w2, identity = calculate_identity_precisely(task)
        assert (w1, w2) == (0, 1)

        expected = max(
            _identity_from_cigar(edlib.align(seq1, seq2_extend, mode="HW", task="path")["cigar"], 0, 0),
            _identity_from_cigar(edlib.align(seq2, seq1_extend, mode="HW", task="path")["cigar"], 0, 0),
        )
        assert identity == pytest.approx(expected)
        # the reversed parametrisation would align the extended sequence as the
        # query and lose the flank, so the correct order must score higher
        reversed_identity = _identity_from_cigar(
            edlib.align(seq1_extend, seq2, mode="HW", task="path")["cigar"], 0, 0
        )
        assert identity > reversed_identity

    def test_diagonal_is_100(self):
        task = (3, 3, "ACGT", "ACGT", "ACGT", "ACGT", 0, 0)
        assert calculate_identity_precisely(task) == (3, 3, 100)

    def test_missing_sequence_returns_none(self):
        assert calculate_identity_precisely((0, 1, None, "ACGT", None, "ACGT", 0, 0)) == (None, None, None)

    @pytest.mark.parametrize("cigar", ["0=", "", "3I", "2D"])
    def test_zero_denominator_guard(self, cigar):
        assert _identity_from_cigar(cigar, 0, 0) == pytest.approx(0.0)

    def test_all_indel_alignment_does_not_divide_by_zero(self):
        task = (0, 1, "A", "TTTT", "A", "TTTT", 100, 100)  # indels outside [100,100] are not counted
        _, _, identity = calculate_identity_precisely(task)
        assert np.isfinite(identity)


class TestWindowMotifs:
    def test_worker_receives_only_window_rows(self):
        rows = [("AC", "+"), ("GT", "-")]
        seq, (motifs, directions) = get_motifs((0, rows, 2))
        # annotation.tsv stores sequences on the genomic forward strand regardless of orientation
        assert seq == "ACGT"
        assert motifs == ["AC", "GT"]
        assert directions == ["+", "-"]

    def test_short_window_is_skipped(self):
        seq, payload = get_motifs((0, [("AC", "+")], 10))
        assert seq is None
        assert payload == (None, None)


class TestSingleWorkerPool:
    def test_run_identity_creates_one_pool(self, anno_prefix, tmp_path, monkeypatch):
        created = []
        real_pool = identity_module.Pool

        class CountingPool:
            def __init__(self, *args, **kwargs):
                created.append((args, kwargs))
                self._pool = real_pool(*args, **kwargs)

            def __enter__(self):
                return self._pool.__enter__()

            def __exit__(self, *exc_info):
                return self._pool.__exit__(*exc_info)

        monkeypatch.setattr(identity_module, "Pool", CountingPool)
        run_identity(
            {
                "prefix": anno_prefix,
                "output": str(tmp_path / "pooled"),
                "window_size": 5,
                "threads": 2,
                "mode": "raw",
                "min_indel": 0,
                "max_indel": 0,
            }
        )
        # two sequences, three stages each: still only one pool for the whole run
        assert len(created) == 1


class TestRotationalDistance:
    @pytest.mark.parametrize(("seq", "motif"), [("TA", "AT"), ("GCA", "CAG"), ("GGC", "GCG")])
    def test_phase_shifted_copy_is_an_exact_match(self, seq, motif):
        assert rotational_distance(seq, motif) == 0

    def test_mutation_is_still_counted(self):
        assert rotational_distance("TTA", "AT") == 1
        assert rotational_distance("GGA", "GGC") == 1

    def test_calculate_dist_uses_the_cached_metric(self):
        assert calculate_dist(("TA", "AT", ["AT"], "raw")) == ["TA", "AT", 0]
        assert calculate_dist(("TA", "AT", ["AT"], "normalized")) == ["TA", "AT", 0]


class TestAuxCliValidationAndDirs:
    def test_evaluate_creates_nested_output_dir_and_validates(self, anno_prefix, tmp_path):
        nested = tmp_path / "deep" / "sub" / "eval"
        run_evaluate({"prefix": anno_prefix, "output": str(nested), "threads": 1})
        assert (tmp_path / "deep" / "sub" / "eval_raw_merged_distance.tsv").exists()

        with pytest.raises(ValueError, match="--threads"):
            run_evaluate({"prefix": anno_prefix, "output": str(nested), "threads": 0})
        with pytest.raises(ValueError, match="--percentage"):
            run_evaluate({"prefix": anno_prefix, "output": str(nested), "percentage": 120})

    def test_identity_creates_nested_output_dir_and_validates(self, anno_prefix, tmp_path):
        nested = tmp_path / "deep" / "id_out" / "res"
        run_identity({"prefix": anno_prefix, "output": str(nested), "window_size": 5, "threads": 1})
        assert list((tmp_path / "deep" / "id_out").glob("res_*.bed"))

        with pytest.raises(ValueError, match="--window-size"):
            run_identity({"prefix": anno_prefix, "output": str(nested), "window_size": 0})
        with pytest.raises(ValueError, match="--mode"):
            run_identity({"prefix": anno_prefix, "output": str(nested), "mode": "bogus"})
        with pytest.raises(ValueError, match="--max-indel"):
            run_identity({"prefix": anno_prefix, "output": str(nested), "min_indel": 5, "max_indel": 2})
