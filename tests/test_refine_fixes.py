"""Regression tests for the ``vampire refine`` engineering fixes.

Covers the strand-aware DELETE, stale ``id2motif`` cleanup between consecutive
actions (no resurrected motif ids), rotation-invariant alignment that shares one
metric with the cigar/threshold, and the parallelised reassignment.
"""

from pathlib import Path

import pandas as pd
import pytest

import vampire._refine as refine_module
from vampire._refine import (
    _best_strand_alignment,
    compute_edit_distance,
    delete,
    get_cigar,
    merge,
    prune_stale_motifs,
    run_refine,
    score_from_cigar,
)

COLUMNS = [
    "chrom",
    "length",
    "start",
    "end",
    "motif",
    "orientation",
    "sequence",
    "score",
    "cigar",
]


def _make_annotation(rows):
    annotation = pd.DataFrame(rows, columns=COLUMNS)
    annotation["motif"] = annotation["motif"].astype("Int64")
    return annotation


def _make_motif_table(id2motif):
    return pd.DataFrame(
        {
            "id": list(id2motif),
            "motif": list(id2motif.values()),
            "copyNumber": [float(len(m)) for m in id2motif.values()],
            "label": ["label"] * len(id2motif),
        }
    )


class TestStrandAwareDelete:
    def test_plus_delete_keeps_minus_copies(self):
        # Non-palindromic motif 0 = AAAC (rc = GTTT): deleting 0+ marks AAAC unannotated ('.')
        # while keeping 0- (GTTT) and 1+ (CCCC) untouched.
        annotation = _make_annotation(
            [
                ["chr1", 100, 1, 4, 0, "+", "AAAC", 8, "4=/"],
                ["chr1", 100, 5, 8, 0, "+", "AAAC", 8, "4=/"],
                ["chr1", 100, 9, 12, 0, "-", "GTTT", 8, "4=/"],
                ["chr1", 100, 13, 16, 1, "+", "CCCC", 8, "4=/"],
            ]
        )
        out = delete(annotation, [["0", "+"]], {0: "AAAC", 1: "CCCC"}, 0.9, 1)
        # All 4 rows preserved (first two marked unannotated '.' gap rows)
        assert len(out) == 4
        ann_only = out[out["motif"].notna()]
        assert ann_only["sequence"].tolist() == ["GTTT", "CCCC"]
        assert ann_only["orientation"].tolist() == ["-", "+"]
        assert ann_only["motif"].tolist() == [0, 1]

    def test_deleting_both_strands_reassigns_every_copy(self):
        annotation = _make_annotation(
            [
                ["chr1", 100, 1, 2, 2, "+", "AT", 4, "2=/"],
                ["chr1", 100, 3, 4, 2, "-", "AT", 4, "2=/"],
                ["chr1", 100, 5, 6, 1, "+", "AT", 4, "2=/"],
            ]
        )
        out = delete(annotation, [["2", None]], {2: "AT", 1: "AT"}, 0.9, 1)
        assert set(out["motif"].dropna().tolist()) == {1}

    def test_only_requested_strand_rows_are_considered(self):
        annotation = _make_annotation(
            [
                ["chr1", 100, 1, 2, 0, "+", "AT", 4, "2=/"],
                ["chr1", 100, 3, 4, 0, "-", "AT", 4, "2=/"],
            ]
        )
        # deleting both strands of the sole motif leaves no remaining target -> ValueError
        with pytest.raises(ValueError):
            delete(annotation, [["0", None]], {0: "AT"}, 0.9, 1)


class TestStaleIdCleanup:
    def test_prune_drops_only_inactive_ids(self):
        annotation = _make_annotation(
            [["chr1", 100, 1, 2, 0, "+", "AT", 4, "2=/"]]
        )
        id2motif = {0: "AT", 1: "GC"}
        motif = _make_motif_table(id2motif)
        pruned = prune_stale_motifs(annotation, motif, id2motif)
        assert list(id2motif) == [0]
        assert pruned["id"].tolist() == [0]

    def test_delete_then_merge_cannot_resurrect_deleted_id(self):
        annotation = _make_annotation(
            [
                ["chr1", 100, 1, 2, 0, "+", "AT", 4, "2=/"],
                ["chr1", 100, 3, 4, 1, "+", "GG", 4, "2=/"],
                ["chr1", 100, 5, 6, 2, "+", "AT", 4, "2=/"],
            ]
        )
        id2motif = {0: "AT", 1: "GG", 2: "AT"}
        motif = _make_motif_table(id2motif)

        executed = delete(annotation, [["2", None]], id2motif, 0.9, 1)
        motif = prune_stale_motifs(executed, motif, id2motif)
        assert 2 not in id2motif

        merged = merge(executed, [["0", None], ["1", None]], id2motif, 0.9, 1)
        motif = prune_stale_motifs(merged, motif, id2motif)
        assert set(merged["motif"].dropna().unique()) <= {0, 1}
        assert 2 not in id2motif

    def test_pipeline_does_not_revive_deleted_motif(self, tmp_path):
        prefix = tmp_path / "anno"
        annotation = _make_annotation(
            [
                ["chr1", 100, 1, 2, 0, "+", "AT", 4, "2=/"],
                ["chr1", 100, 3, 4, 1, "+", "GG", 4, "2=/"],
                ["chr1", 100, 5, 6, 2, "+", "AT", 4, "2=/"],
            ]
        )
        annotation.to_csv(f"{prefix}.annotation.tsv", sep="\t", index=False, na_rep=".")
        _make_motif_table({0: "AT", 1: "GG", 2: "AT"}).to_csv(
            f"{prefix}.motif.tsv", sep="\t", index=False, na_rep="."
        )
        pd.DataFrame(
            {
                "target": [0, 0, 1, 1, 2, 2],
                "query": [1, 2, 0, 2, 0, 1],
                "distance": [2, 0, 2, 2, 0, 2],
                "is_rc": [False] * 6,
            }
        ).to_csv(f"{prefix}.distance.tsv", sep="\t", index=False)

        action_file = tmp_path / "action.tsv"
        action_file.write_text("2\tDELETE\n0\tDELETE\n")

        out = tmp_path / "refined"
        run_refine(
            {
                "prefix": str(prefix),
                "action": str(action_file),
                "out": str(out),
                "threads": 1,
                "annotation_min_similarity": 0.1,  # very permissive
                "skip_h5ad": True,
            }
        )

        refined_annotation = pd.read_table(f"{out}.annotation.tsv", na_values=["."])
        refined_motif = pd.read_table(f"{out}.motif.tsv", na_values=["."])
        assert sorted(refined_motif["id"].tolist()) == [0]
        assert refined_motif["motif"].tolist() == ["GG"]
        assert set(refined_annotation["motif"].dropna().unique()) <= set(refined_motif["id"])
        assert "AT" not in set(refined_motif["motif"])


class TestRotationInvariantAlignment:
    @pytest.mark.parametrize(
        "target,motif",
        [("TA", "AT"), ("GGC", "GCG"), ("CAG", "GCA"), ("TTAGG", "AGGTT")],
    )
    def test_rotated_motif_is_an_exact_match(self, target, motif):
        assert compute_edit_distance(target, motif) == 0
        _, distance, cigar = _best_strand_alignment(target, motif, "+")
        assert distance == 0
        assert set(cigar) <= set("0123456789=/")
        assert score_from_cigar(cigar) > 0

    def test_cigar_and_threshold_share_one_alignment(self):
        for target, motif in [("TA", "AT"), ("TTA", "AT"), ("AG", "AT"), ("GGGG", "AT")]:
            _, distance, cigar = _best_strand_alignment(target, motif, "+")
            exact = set(cigar) <= set("0123456789=/")
            assert exact == (distance == 0), (target, motif, distance, cigar)
            assert get_cigar(target, motif)  # non-empty cigar in anno convention

    def test_strand_selection_returns_direction(self):
        direction, distance, _ = _best_strand_alignment("TA", "AT", None)
        assert direction in ("+", "-")
        assert distance == 0


class TestParallelReassignment:
    def test_merge_matches_serial_result_and_uses_one_pool(self, monkeypatch):
        annotation = _make_annotation(
            [
                ["chr1", 100, i, i + 1, 0, "+", "AT", 4, "2=/"]
                for i in range(1, 20, 2)
            ]
        )
        id2motif = {0: "AT", 1: "TA"}
        serial = merge(annotation.copy(), [["0", None], ["1", None]], id2motif, 0.5, 1)

        created = []
        real_pool = refine_module.Pool

        class CountingPool:
            def __init__(self, *args, **kwargs):
                created.append((args, kwargs))
                self._pool = real_pool(*args, **kwargs)

            def __getattr__(self, name):
                return getattr(self._pool, name)

        monkeypatch.setattr(refine_module, "Pool", CountingPool)
        parallel = merge(annotation.copy(), [["0", None], ["1", None]], id2motif, 0.5, 4)

        assert len(created) == 1
        assert sorted(parallel["motif"].tolist()) == sorted(serial["motif"].tolist())
        assert sorted(parallel["cigar"].tolist()) == sorted(serial["cigar"].tolist())


class TestRefineCliHardening:
    def test_refine_creates_nested_output_dir_and_validates(self, tmp_path):
        prefix = tmp_path / "anno"
        annotation = _make_annotation(
            [
                ["chr1", 100, 1, 2, 0, "+", "AT", 4, "2=/"],
                ["chr1", 100, 3, 4, 1, "+", "TA", 4, "2=/"],
            ]
        )
        annotation.to_csv(f"{prefix}.annotation.tsv", sep="\t", index=False, na_rep=".")
        _make_motif_table({0: "AT", 1: "TA"}).to_csv(f"{prefix}.motif.tsv", sep="\t", index=False, na_rep=".")
        pd.DataFrame({"target": [0], "query": [1], "distance": [0], "is_rc": [False]}).to_csv(
            f"{prefix}.distance.tsv", sep="\t", index=False
        )
        action_file = tmp_path / "act.tsv"
        action_file.write_text("1,0\tREPLACE\n")

        nested_out = tmp_path / "nested" / "sub" / "rev"
        run_refine(
            {
                "prefix": str(prefix),
                "action": str(action_file),
                "out": str(nested_out),
                "threads": 1,
                "annotation_min_similarity": 0.6,
                "skip_h5ad": True,
            }
        )
        assert Path(f"{nested_out}.annotation.tsv").exists()

        with pytest.raises(ValueError, match="--threads"):
            run_refine({"prefix": str(prefix), "action": str(action_file), "out": str(nested_out), "threads": 0})
        with pytest.raises(ValueError, match="--annotation-min-similarity"):
            run_refine(
                {
                    "prefix": str(prefix),
                    "action": str(action_file),
                    "out": str(nested_out),
                    "annotation_min_similarity": 1.5,
                }
            )
