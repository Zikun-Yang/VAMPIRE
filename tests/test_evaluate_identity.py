"""Integration tests for vampire evaluate and vampire identity.

Both subcommands consume the output of ``vampire anno``; each test first runs
``run_anno`` on a tiny synthetic locus and then exercises the subcommand.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vampire._anno import run_anno
from vampire._evaluate import run_evaluate
from vampire._identity import run_identity

DATA_DIR = Path(__file__).parent / "anno" / "data"
ROOT_DATA_DIR = Path(__file__).parent


@pytest.fixture
def anno_cfg(tmp_path):
    """Factory fixture returning a cfg dict for run_anno."""

    def _make(input_fa: str, **overrides):
        cfg = {
            "input": input_fa,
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
        cfg.update(overrides)
        return cfg

    return _make


class TestEvaluate:
    """run_evaluate consumes <prefix>.annotation.tsv and <prefix>.motif.tsv."""

    def test_evaluate_outputs(self, anno_cfg, tmp_path):
        cfg = anno_cfg(str(DATA_DIR / "002-5bp_perfect.fa"))
        run_anno(cfg)

        eval_cfg = {
            "prefix": cfg["prefix"],
            "output": str(tmp_path / "eval"),
            "threads": 1,
            "percentage": 75,
            "show_distance": False,
        }
        run_evaluate(eval_cfg)

        for mode in ["raw", "normalized"]:
            for strand_mode in ["merged", "separate"]:
                tsv = tmp_path / f"eval_{mode}_{strand_mode}_distance.tsv"
                pdf = tmp_path / f"eval_{mode}_{strand_mode}.pdf"
                assert tsv.exists(), tsv
                assert pdf.exists() and pdf.stat().st_size > 0, pdf

                mat = pd.read_table(tsv, index_col=0)
                # square matrix with identical row/column labels
                assert mat.shape[0] == mat.shape[1]
                assert list(map(str, mat.index)) == list(map(str, mat.columns))
                # raw edit distances are non-negative; normalized residuals are finite signed floats
                vals = mat.to_numpy(dtype=float)
                assert np.isfinite(vals).all()
                if mode == "raw":
                    assert (vals >= 0).all()


class TestIdentity:
    """run_identity consumes <prefix>.annotation.tsv."""

    def _run_identity(self, anno_cfg, tmp_path, mode):
        cfg = anno_cfg(str(ROOT_DATA_DIR / "001-anno_STR.fa"))
        run_anno(cfg)

        id_cfg = {
            "prefix": cfg["prefix"],
            "output": str(tmp_path / f"id_{mode}"),
            "window_size": 5,
            "threads": 1,
            "mode": mode,
            "min_indel": 0,
            "max_indel": 0,
        }
        run_identity(id_cfg)
        return tmp_path

    @pytest.mark.parametrize("mode", ["raw", "invert"])
    def test_identity_bed_outputs(self, anno_cfg, tmp_path, mode):
        self._run_identity(anno_cfg, tmp_path, mode)

        beds = sorted(tmp_path.glob(f"id_{mode}_*.bed"))
        assert len(beds) == 2  # 5bp_TR_1 and 5bp_TR_2

        for bed in beds:
            with open(bed) as f:
                header = f.readline()
            assert header.startswith("#query_name\tquery_start\tquery_end")

            cols = [
                "query_name", "query_start", "query_end",
                "reference_name", "reference_start", "reference_end",
                "perID_by_events",
            ]
            df = pd.read_table(bed, comment="#", header=None, names=cols)
            # BED coordinates are 0-based half-open
            assert df["query_start"].min() >= 0
            assert (df["query_end"] > df["query_start"]).all()
            # diagonal (window vs itself) must be 100% identity
            diag = df[(df["query_start"] == df["reference_start"]) & (df["query_end"] == df["reference_end"])]
            assert len(diag) > 0
            assert (diag["perID_by_events"] == 100).all()
            assert df["perID_by_events"].between(0, 100).all()
