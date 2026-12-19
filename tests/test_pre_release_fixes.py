"""Regression tests for pre-v0.5.0 adversarial audit fixes.

Covers:
  - anno.rs: N/IUPAC chunk splitting (no stitching across N, verbatim FASTA reconstruction,
    all-N sequence preservation), boundary H/| preservation during gap absorption.
  - _anno.py (make_raw): reverse-strand '-' boundary partial copies, multi-location HW
    alignment invariant sum(=,X,D,H) == len(motif), trailing-I full copy CIGAR delimiter.
  - _evaluate.py: legacy partial copies without '/' or '|', whitespace, invalid orientation.
  - Python API: motif_msa -> write_h5ad() serialization, pp.read_anno(Path) + all-unannotated
    + verbatim '.' gap sequence, waterfall NaN & natural palette order, stacked_violin >101
    motifs, haplotype_neighbor(k=0), tracksplot dx==0 & _get_colorscale, logo 0-motif &
    store_key, haplotype_distance_heatmap x hover ticktext, waterfall_legend 1-motif range,
    copy_number_violin int group_by + str colormap, motif_abundance_pca NaN & categorical cmap.
"""

from __future__ import annotations

import re
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import vampire as vp
from vampire._anno import run_anno
from vampire._evaluate import run_evaluate
from vampire._utils import rc


def _cigar_sums(cigar: str) -> tuple[int, int]:
    """Return (query_consumed = + X + I, motif_consumed = + X + D + H)."""
    q = m = 0
    for n_str, op in re.findall(r"(\d+)([=XIDHN])", cigar):
        n = int(n_str)
        if op in ("=", "X", "I"):
            q += n
        if op in ("=", "X", "D", "H"):
            m += n
    return q, m


def _base_anno_cfg(fa_path: Path, prefix: Path, **overrides) -> dict:
    cfg = {
        "input": str(fa_path),
        "prefix": str(prefix),
        "job_dir": str(prefix.parent / ".job"),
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
        "auto": False,
        "no_denovo": False,
        "force": False,
        "reverse": False,
        "use_raw": False,
        "annotation_min_similarity": 0.6,
        "finding_min_similarity": 0.8,
        "match_score": 2,
        "mismatch_penalty": 7,
        "gap_open_penalty": 7,
        "gap_extend_penalty": 7,
        "debug": False,
        "skip_report": True,
        "skip_h5ad": False,
    }
    cfg.update(overrides)
    return cfg


class TestAnnoAuditFixes:
    def test_n_and_iupac_chunks_preserve_exact_fasta_and_coords(self, tmp_path):
        fa = tmp_path / "with_n.fa"
        seqs = {
            "split_n": "ATTGG" * 4 + "ATT" + "NNNNN" + "GG" + "ATTGG" * 4,
            "flank_n": "NNN" + "ATTGG" * 6 + "RY",
            "all_n": "NNNNNNNNNN",
        }
        fa.write_text("".join(f">{k}\n{v}\n" for k, v in seqs.items()))
        prefix = tmp_path / "out_n"
        run_anno(_base_anno_cfg(fa, prefix, use_raw=True))

        for suf in ("", "_raw"):
            ann = pd.read_table(f"{prefix}{suf}.annotation.tsv")
            conc = pd.read_table(f"{prefix}{suf}.concise.tsv")
            assert len(conc) == len(seqs)
            for chrom, expected in seqs.items():
                grp = ann[ann["chrom"] == chrom].sort_values("start")
                # Exact 1-based contiguous intervals & verbatim FASTA reconstruction
                assert "".join(grp["sequence"].astype(str).tolist()) == expected
                assert int(grp["start"].iloc[0]) == 1
                assert int(grp["end"].iloc[-1]) == len(expected)
                for _, r in grp.iterrows():
                    assert int(r["end"]) - int(r["start"]) + 1 == len(str(r["sequence"]))
                # Never stitch across NNNNN
                assert not any(
                    str(r["motif"]) != "." and "N" in str(r["sequence"])
                    for _, r in grp.iterrows()
                )
            # All-N sequence keeps 10N (never overwritten to 0N by make_raw)
            all_n_row = ann[ann["chrom"] == "all_n"].iloc[0]
            assert all_n_row["cigar"] == "10N"
            assert all_n_row["sequence"] == "NNNNNNNNNN"

    def test_use_raw_reverse_strand_boundary_partials(self, tmp_path):
        a20 = "GTTATGTCCCTTACAGGATT"  # strongly asymmetric non-palindromic 20-bp motif
        rc_a20 = rc(a20)
        # Include 5' and 3' reverse-strand boundary partials (5' partial has an interior SNP)
        rc_5p_snp = rc_a20[5:12] + ("A" if rc_a20[12] != "A" else "C") + rc_a20[13:]
        seq_rev = rc_5p_snp + rc_a20 * 3 + a20 * 8 + rc_a20 * 3 + rc_a20[:-6]
        seq_dom = a20 * 12
        fa = tmp_path / "rev_part.fa"
        fa.write_text(f">dom\n{seq_dom}\n>mix\n{seq_rev}\n")
        prefix = tmp_path / "out_rev"
        run_anno(_base_anno_cfg(fa, prefix, reverse=True, use_raw=True))

        ann_raw = pd.read_table(f"{prefix}_raw.annotation.tsv")
        mot_raw = pd.read_table(f"{prefix}_raw.motif.tsv")
        id2m = dict(zip(mot_raw["id"].astype(str), mot_raw["motif"]))
        mix = ann_raw[ann_raw["chrom"] == "mix"].sort_values("start")
        assert "".join(mix["sequence"].astype(str)) == seq_rev

        first = mix.iloc[0]
        last = mix.iloc[-1]
        assert first["orientation"] == "-" and str(first["cigar"]).endswith("|")
        assert str(first["cigar"]).startswith("5H")
        assert last["orientation"] == "-" and str(last["cigar"]).endswith("|")
        assert str(last["cigar"]).endswith("6H|")

        # Verify CIGAR query/motif length invariants across EVERY row
        for _, r in mix.iterrows():
            q_sum, m_sum = _cigar_sums(str(r["cigar"]))
            assert q_sum == len(str(r["sequence"]))
            assert m_sum == len(id2m[str(r["motif"])])

    def test_rescue_internal_gap_preserves_true_boundary_hard_clip(self, tmp_path):
        u60 = "GTTATGTCCCTTACAGGATTTCACATATCCCTATTCTCAGACAGGAATAGGGATATGTGA"
        # 5 full copies + 12-bp divergent internal gap + 3' boundary partial missing 5 bp at 3' end
        seq = u60 * 5 + "C" * 12 + u60[25:55]
        fa = tmp_path / "gap_bnd.fa"
        fa.write_text(f">s1\n{seq}\n")
        motif_fa = tmp_path / "u60.fa"
        motif_fa.write_text(f">m0\n{u60}\n")
        prefix = tmp_path / "out_gap_bnd"
        run_anno(_base_anno_cfg(fa, prefix, no_denovo=True, force=True, motif=str(motif_fa)))

        ann = pd.read_table(f"{prefix}.annotation.tsv")
        assert "".join(ann["sequence"].astype(str)) == seq
        last = ann.iloc[-1]
        assert str(last["motif"]) != "."
        assert str(last["cigar"]).endswith("5H|")


class TestEvaluateAuditFixes:
    def test_legacy_partial_and_invalid_orientation_handled(self, tmp_path):
        m0 = "GTTATGTCCCTTACAGGATTTCACATATCCCTATTCTCAGACAGGAATAGGGATATGTGAGCTATGATA"
        prefix = tmp_path / "eval_edge"
        pd.DataFrame([{"id": 0, "motif": m0, "copyNumber": 2.0, "label": "UNKNOWN"}]).to_csv(
            f"{prefix}.motif.tsv", sep="\t", index=False
        )
        pd.DataFrame(
            [
                {"chrom": "s1", "length": 120, "start": 1, "end": 69, "motif": 0, "orientation": "+", "sequence": m0, "score": 138, "cigar": "69=/"},
                # Legacy partial without '|' or 'H' or '/'
                {"chrom": "s1", "length": 120, "start": 70, "end": 94, "motif": 0, "orientation": "+", "sequence": m0[:25], "score": 50, "cigar": "25="},
                # Trailing whitespace on '|' partial
                {"chrom": "s1", "length": 120, "start": 95, "end": 115, "motif": 0, "orientation": "+", "sequence": m0[:21], "score": 42, "cigar": "21=| "},
                # Corrupt row with '.' orientation
                {"chrom": "s1", "length": 120, "start": 116, "end": 120, "motif": 0, "orientation": ".", "sequence": "AAAAA", "score": 0, "cigar": "5=/"},
            ]
        ).to_csv(f"{prefix}.annotation.tsv", sep="\t", index=False)

        out = tmp_path / "ev"
        run_evaluate({"prefix": str(prefix), "output": str(out), "threads": 1})
        raw = pd.read_table(f"{out}_raw_merged_distance.tsv", index_col=0)
        norm = pd.read_table(f"{out}_normalized_merged_distance.tsv", index_col=0)
        assert float(raw.iloc[0, 0]) == 0.0
        assert float(norm.iloc[0, 0]) == 0.0


class TestPythonApiAuditFixes:
    def test_motif_msa_write_h5ad_and_logo_store_key_and_empty(self, tmp_path):
        adata = vp.datasets.wdr7_hprc().copy()
        vp.anno.tl.motif_msa(adata, store_key="custom_msa")
        assert isinstance(adata.uns["custom_msa"]["variants"], pd.DataFrame)
        h5_path = tmp_path / "roundtrip.h5ad"
        adata.write_h5ad(h5_path)
        reloaded = ad.read_h5ad(h5_path)
        fig = vp.anno.pl.logo(reloaded, store_key="custom_msa")
        assert len(fig.data) > 0

        # 0-motif AnnData -> motif_msa writes pandas DataFrame, logo raises clear ValueError
        empty = ad.AnnData(
            X=np.zeros((2, 0)),
            obs=pd.DataFrame(index=["s1", "s2"]),
            var=pd.DataFrame({"motif": pd.Series([], dtype=str), "copy_number": pd.Series([], dtype=float)}),
        )
        vp.anno.tl.motif_msa(empty)
        empty.write_h5ad(tmp_path / "empty.h5ad")
        with pytest.raises(ValueError, match="Empty motif alignment"):
            vp.anno.pl.logo(empty)

    def test_read_anno_path_object_unannotated_and_gap_sequence(self, tmp_path):
        prefix = tmp_path / "unann"
        # Case A: all-unannotated file (must not raise Polars SchemaError, accepts Path)
        pd.DataFrame(columns=["id", "motif", "copyNumber", "label"]).to_csv(
            f"{prefix}.motif.tsv", sep="\t", index=False
        )
        pd.DataFrame(columns=["target", "query", "distance", "is_rc"]).to_csv(
            f"{prefix}.distance.tsv", sep="\t", index=False
        )
        pd.DataFrame(
            [{"chrom": "s_only", "length": 10, "start": 1, "end": 10, "motif": ".", "orientation": ".", "sequence": "ACGTACGTAC", "score": 0, "cigar": "10N"}]
        ).to_csv(f"{prefix}.annotation.tsv", sep="\t", index=False)
        pd.DataFrame(
            [{"chrom": "s_only", "length": 10, "start": 1, "end": 10, "motif": ".", "orientation": ".", "copyNumber": 0.0, "score": 0, "cigar": "10N"}]
        ).to_csv(f"{prefix}.concise.tsv", sep="\t", index=False)
        adata = vp.anno.pp.read_anno(Path(f"{prefix}.annotation.tsv"))
        assert adata.n_obs == 1 and adata.n_vars == 0
        assert adata.uns["sequence"]["s_only"] == "ACGTACGTAC"
        assert adata.uns["motif_array"]["s_only"] == []

        # Case B: mixed annotated + gap bases + unannotated sample
        p2 = tmp_path / "mixed"
        pd.DataFrame([{"id": 0, "motif": "ATTGG", "copyNumber": 2.0, "label": "UNKNOWN"}]).to_csv(
            f"{p2}.motif.tsv", sep="\t", index=False
        )
        pd.DataFrame([{"target": 0, "query": 0, "distance": 0, "is_rc": False}]).to_csv(
            f"{p2}.distance.tsv", sep="\t", index=False
        )
        pd.DataFrame(
            [
                {"chrom": "s1", "length": 13, "start": 1, "end": 3, "motif": ".", "orientation": ".", "sequence": "CCC", "score": 0, "cigar": "3N"},
                {"chrom": "s1", "length": 13, "start": 4, "end": 8, "motif": "0", "orientation": "+", "sequence": "ATTGG", "score": 10, "cigar": "5=/"},
                {"chrom": "s1", "length": 13, "start": 9, "end": 13, "motif": "0", "orientation": "+", "sequence": "ATTGG", "score": 10, "cigar": "5=/"},
                {"chrom": "s2", "length": 6, "start": 1, "end": 6, "motif": ".", "orientation": ".", "sequence": "GGGGGG", "score": 0, "cigar": "6N"},
            ]
        ).to_csv(f"{p2}.annotation.tsv", sep="\t", index=False)
        pd.DataFrame(
            [
                {"chrom": "s1", "length": 13, "start": 1, "end": 13, "motif": "0,0", "orientation": "+,+", "copyNumber": 2.0, "score": 20, "cigar": "3N5=/5=/"},
                {"chrom": "s2", "length": 6, "start": 1, "end": 6, "motif": ".", "orientation": ".", "copyNumber": 0.0, "score": 0, "cigar": "6N"},
            ]
        ).to_csv(f"{p2}.concise.tsv", sep="\t", index=False)
        ad2 = vp.anno.pp.read_anno(Path(f"{p2}.annotation.tsv"))
        assert list(ad2.obs.index) == ["s1", "s2"]
        assert ad2.uns["sequence"]["s1"] == "CCCATTGGATTGG"
        assert ad2.uns["sequence"]["s2"] == "GGGGGG"
        assert float(ad2.X[1, 0]) == 0.0

    def test_waterfall_nan_and_natural_sort_and_legend_single_motif(self):
        adata = vp.datasets.wdr7_hprc().copy()[:12].copy()
        adata.obs["grp"] = [f"H{i + 1}" for i in range(11)] + [np.nan]
        fig = vp.anno.pl.waterfall(adata, row_annotation="grp")
        legend_names = [t.name for t in fig.data if getattr(t, "legend", None) == "legend2"]
        assert legend_names[:3] == ["H1", "H2", "H3"]
        assert legend_names[-1] == "NA"
        # H2 must receive the 2nd palette color (natural sort, not lexicographic H10)
        h2_color = [t.marker.color for t in fig.data if getattr(t, "name", None) == "H2"][0]
        from vampire.anno.pl._setting import _GLASBEY_COLORMAP

        assert h2_color == _GLASBEY_COLORMAP[1]

        # Single-motif waterfall_legend must leave horizontal room for label text beyond x=1.5
        one_var = adata[:, :1].copy()
        leg_fig = vp.anno.pl.waterfall_legend(one_var, color="motif")
        assert leg_fig.layout.xaxis.range[1] > 10.0

    def test_stacked_violin_over_101_motifs_and_violin_int_group_colormap(self):
        rng = np.random.default_rng(0)
        n_obs, n_vars = 6, 105
        ad_many = ad.AnnData(
            X=rng.uniform(0, 5, size=(n_obs, n_vars)),
            obs=pd.DataFrame({"grp": [0, 0, 1, 1, 2, 2], "copy_number": [10.0] * n_obs}, index=[f"s{i}" for i in range(n_obs)]),
            var=pd.DataFrame({"motif": [f"M{i}" for i in range(n_vars)], "copy_number": [1.0] * n_vars}, index=[str(i) for i in range(n_vars)]),
        )
        fig_sv = vp.anno.pl.copy_number_stacked_violin(ad_many, group_by="grp")
        assert len(fig_sv.data) > 0

        fig_v = vp.anno.pl.copy_number_violin(
            ad_many,
            group_by="grp",
            colormap={"0": "#ff0000", "1": "#00ff00", "2": "#0000ff"},
        )
        colors = [t.fillcolor for t in fig_v.data]
        assert colors == ["#ff0000", "#00ff00", "#0000ff"]

    def test_haplotype_neighbor_k_validation_and_heatmap_hover_ticktext(self):
        adata = vp.datasets.wdr7_hprc().copy()[:10].copy()
        vp.anno.tl.sample_msa(adata)
        with pytest.raises(ValueError, match="k must be >= 1"):
            vp.anno.tl.haplotype_neighbor(adata, k=0)
        vp.anno.tl.haplotype_neighbor(adata, k=3)
        vp.anno.tl.haplotype_leiden(adata)
        fig = vp.anno.pl.haplotype_distance_heatmap(adata)
        assert fig.layout.xaxis.showticklabels is False
        assert len(fig.layout.xaxis.ticktext) == adata.n_obs
        assert set(fig.layout.xaxis.ticktext) == set(adata.obs.index)

    def test_tracksplot_zero_width_arrow_and_colorscale_edges(self):
        import polars as pl
        from vampire.anno.pl._plot import _get_colorscale, _make_solid_arrow

        pts = _make_solid_arrow(10.0, 0.0, 0.0, 0.0, 1.0)
        assert np.isfinite(pts).all()

        palette = ["#5E4FA2", "#FFFFBF", "#9E0142"]
        # NaN values must not collapse the colorscale to single color
        cs_nan = _get_colorscale(np.array([np.nan, 10.0, 50.0, 100.0]), palette)
        assert len({c for _, c in cs_nan}) >= 2
        # Tied values must still reach top of palette (not drop top color)
        cs_tied = _get_colorscale(np.array([85.0, 100.0, 100.0, 100.0]), palette, zmin=85.0, zmax=100.0)
        assert cs_tied[-1][1] == "#9E0142"

        # End-to-end tracksplot with start==end stranded BED record
        bed_df = pl.DataFrame(
            {"chrom": ["chr1", "chr1"], "start": [10, 20], "end": [10, 50], "name": ["pt", "seg"], "score": [0, 0], "strand": ["+", "-"]}
        )
        fig = vp.anno.pl.tracksplot(
            [{"name": "bed", "type": "bed", "data": bed_df, "stranded": True}],
            region="chr1:0-100",
        )
        assert len(fig.data) > 0

    def test_pca_categorical_nan_preserved_and_colormap_respected(self):
        adata = vp.datasets.wdr7_hprc().copy()[:12].copy()
        vp.anno.tl.motif_abundance_pca(adata, n_components=3)
        adata.obs["pop"] = ["AFR"] * 5 + ["EUR"] * 6 + [np.nan]
        fig = vp.anno.pl.motif_abundance_pca(
            adata,
            color_by="pop",
            colormap={"AFR": "#112233", "EUR": "#445566"},
        )
        total_pts = sum(len(t.x) for t in fig.data)
        assert total_pts == 12
        by_name = {t.name: t.marker.color for t in fig.data}
        assert by_name["AFR"] == "#112233"
        assert by_name["EUR"] == "#445566"
        assert "NA" in by_name
