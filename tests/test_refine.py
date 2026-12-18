"""Integration tests for vampire refine.

``vampire refine`` consumes the output of ``vampire anno`` plus an action file
(MERGE/DELETE/REPLACE over motif ids) and rewrites the annotation products.
"""

from pathlib import Path

import pandas as pd
import pytest

from vampire._anno import run_anno
from vampire._refine import parse_and_validate_actions, run_refine

ROOT_DATA_DIR = Path(__file__).parent


@pytest.fixture(scope="module")
def anno_prefix(tmp_path_factory):
    """Run anno once on the two-locus STR example and return the output prefix."""
    tmp_path = tmp_path_factory.mktemp("refine_anno")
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


def _run_refine(anno_prefix, tmp_path, action_text, **overrides):
    action_file = tmp_path / "action.tsv"
    action_file.write_text(action_text)
    cfg = {
        "prefix": anno_prefix,
        "action": str(action_file),
        "out": str(tmp_path / "refined"),
        "threads": 1,
        "annotation_min_similarity": 0.6,
        "skip_h5ad": False,
    }
    cfg.update(overrides)
    run_refine(cfg)
    return cfg["out"]


def _check_output_files(out, anno_prefix):
    """All products exist, are consistent, and keep untouched motifs intact."""
    for suffix in [".annotation.tsv", ".concise.tsv", ".motif.tsv", ".distance.tsv", ".h5ad"]:
        assert Path(f"{out}{suffix}").exists(), suffix

    annotation = pd.read_table(f"{out}.annotation.tsv", na_values=["."])
    motif = pd.read_table(f"{out}.motif.tsv")
    dist = pd.read_table(f"{out}.distance.tsv")
    concise = pd.read_table(f"{out}.concise.tsv")

    # motif ids are contiguous 0..n-1 (anno convention, required by read_anno)
    assert sorted(motif["id"]) == list(range(len(motif)))
    # annotated rows only reference existing motif ids (unannotated '.' gap rows are preserved)
    ann_motifs = annotation["motif"].dropna().astype(int)
    assert set(ann_motifs.unique()) <= set(motif["id"])
    # distance matrix only references existing motif ids and respects canonical target <= query
    assert set(dist["target"].unique()) <= set(motif["id"])
    assert set(dist["query"].unique()) <= set(motif["id"])
    assert (dist["target"] <= dist["query"]).all()
    # one concise row per chrom, and copyNumber totals are internally consistent
    assert concise["chrom"].nunique() == len(concise)
    assert motif["copyNumber"].sum() == pytest.approx(concise["copyNumber"].sum(), abs=0.15)

    # per-row copyNumber follows the anno convention (exact unrounded cigar-based sum)
    from vampire._report_utils import get_copy_number
    motif_len = dict(zip(motif["id"], motif["motif"].str.len()))
    ann_only = annotation[annotation["motif"].notna()]
    expected_cn = [
        get_copy_number(c, motif_len[int(m)], digits=None)
        for c, m in zip(ann_only["cigar"], ann_only["motif"])
    ]
    assert motif["copyNumber"].sum() == pytest.approx(round(sum(expected_cn), 1), abs=0.15 * len(motif))

    # the refined annotation must be loadable by the analysis ecosystem
    import vampire as vp
    adata = vp.anno.pp.read_anno(f"{out}.annotation.tsv")
    assert adata.n_vars == len(motif)


class TestRefineActions:
    def test_replace(self, anno_prefix, tmp_path):
        motif_before = pd.read_table(f"{anno_prefix}.motif.tsv")
        out = _run_refine(anno_prefix, tmp_path, "1,0\tREPLACE\n")
        _check_output_files(out, anno_prefix)

        motif_after = pd.read_table(f"{out}.motif.tsv")
        # one motif eliminated by the replacement
        assert len(motif_after) == len(motif_before) - 1

    def test_merge(self, anno_prefix, tmp_path):
        motif_before = pd.read_table(f"{anno_prefix}.motif.tsv")
        out = _run_refine(anno_prefix, tmp_path, "0,1\tMERGE\n")
        _check_output_files(out, anno_prefix)

        motif_after = pd.read_table(f"{out}.motif.tsv")
        assert len(motif_after) == len(motif_before) - 1

    def test_delete(self, anno_prefix, tmp_path):
        motif_before = pd.read_table(f"{anno_prefix}.motif.tsv")
        out = _run_refine(anno_prefix, tmp_path, "2\tDELETE\n")
        _check_output_files(out, anno_prefix)

        motif_after = pd.read_table(f"{out}.motif.tsv")
        assert len(motif_after) == len(motif_before) - 1
        # copies of the deleted motif were reassigned: total copyNumber unchanged-ish
        anno_after = pd.read_table(f"{out}.annotation.tsv")
        anno_before = pd.read_table(f"{anno_prefix}.annotation.tsv")
        assert len(anno_after) >= len(anno_before) - 10  # at most the deleted copies dropped

    def test_strand_specific_action(self, anno_prefix, tmp_path):
        out = _run_refine(anno_prefix, tmp_path, "1+\tDELETE\n")
        _check_output_files(out, anno_prefix)


class TestActionValidation:
    def test_replace_requires_two_sources(self):
        df = pd.DataFrame({"source": ["1,0,2"], "action": ["REPLACE"]})
        with pytest.raises(ValueError, match="exactly 2"):
            parse_and_validate_actions(df)

    def test_merge_requires_two_sources(self):
        df = pd.DataFrame({"source": ["1"], "action": ["MERGE"]})
        with pytest.raises(ValueError, match="at least 2"):
            parse_and_validate_actions(df)

    def test_conflicting_actions_rejected(self):
        df = pd.DataFrame({"source": ["1+", "1"], "action": ["DELETE", "DELETE"]})
        with pytest.raises(ValueError, match="multiple actions"):
            parse_and_validate_actions(df)

    def test_invalid_action_rejected(self):
        df = pd.DataFrame({"source": ["1"], "action": ["FROBNICATE"]})
        with pytest.raises(ValueError, match="invalid action"):
            parse_and_validate_actions(df)

    def test_unknown_motif_id_rejected(self, anno_prefix, tmp_path):
        with pytest.raises(ValueError, match="not in"):
            _run_refine(anno_prefix, tmp_path, "999\tDELETE\n")
