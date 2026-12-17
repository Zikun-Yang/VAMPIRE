"""Regression tests for anno.tl and anno.pl bug fixes."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd
import pytest

import vampire as vp


def _make_mini_adata(
    sample_motifs: dict[str, list[str]],
    obs_order: list[str] | None = None,
    motifs: list[str] | None = None,
) -> ad.AnnData:
    if motifs is None:
        motifs = ["AAAAA", "CCCCC", "GGGGG"]
    obs_names = obs_order if obs_order is not None else list(sample_motifs.keys())
    n_obs = len(obs_names)
    n_var = len(motifs)

    X = np.zeros((n_obs, n_var), dtype=float)
    for i, name in enumerate(obs_names):
        for m in sample_motifs[name]:
            X[i, int(m)] += 1.0

    obs = pd.DataFrame(
        {
            "length": [len(sample_motifs[n]) * 5 for n in obs_names],
            "copy_number": [float(len(sample_motifs[n])) for n in obs_names],
            "score": [len(sample_motifs[n]) * 10 for n in obs_names],
        },
        index=obs_names,
    )
    var = pd.DataFrame(
        {
            "motif": motifs,
            "motif_length": [len(m) for m in motifs],
            "copy_number": X.sum(axis=0),
            "label": pd.Categorical(["UNKNOWN"] * n_var),
        },
        index=[str(i) for i in range(n_var)],
    )
    dist = np.full((n_var, n_var), 5, dtype=float)
    np.fill_diagonal(dist, 0.0)

    adata = ad.AnnData(X=X, obs=obs, var=var)
    adata.varp["motif_distance"] = dist
    adata.varp["rc_motif_distance"] = dist.copy()
    adata.uns["motif_array"] = dict(sample_motifs)
    adata.uns["orientation_array"] = {k: ["+"] * len(v) for k, v in sample_motifs.items()}
    return adata


class TestGroup1HaplotypeAndAlign:
    def test_haplotype_non_identity_unique_group_preserves_alignment(self):
        # 4 unique samples where unique_group is a non-identity permutation [2, 0, 3, 1].
        sample_motifs = {
            "sA": ["0", "0", "0", "0", "0"],
            "sB": ["1", "1", "1", "1", "1"],
            "sC": ["0", "0", "0", "0", "2"],
            "sD": ["1", "1", "1", "1", "2"],
        }
        adata = _make_mini_adata(sample_motifs, obs_order=["sA", "sB", "sC", "sD"])
        adata.obs["unique_group"] = [2, 0, 3, 1]

        vp.anno.tl.sample_msa(adata)
        # Re-apply non-identity permutation after sample_msa to test haplotype_neighbor/leiden directly
        adata.obs["unique_group"] = [2, 0, 3, 1]
        vp.anno.tl.haplotype_neighbor(adata, metrics=["structural", "composition"], k=1)
        vp.anno.tl.haplotype_leiden(adata, resolution=1.0)

        D_comp = adata.obsp["haplotype_composition_distance"]
        # sA (index 0) and sC (index 2) share 4/5 motif '0'; sA and sB (index 1) share 0 motifs
        assert D_comp[0, 2] < D_comp[0, 1]
        assert D_comp[1, 3] < D_comp[1, 0]
        # sA must cluster with sC, and sB with sD
        hap = adata.obs["haplotype"].to_dict()
        assert hap["sA"] == hap["sC"]
        assert hap["sB"] == hap["sD"]
        assert hap["sA"] != hap["sB"]

    def test_haplotype_leiden_auto_markdup_and_res_scan_validation(self):
        sample_motifs = {
            "s1": ["0", "0", "0"],
            "s2": ["1", "1", "1"],
            "s3": ["0", "0", "2"],
        }
        adata = _make_mini_adata(sample_motifs)
        vp.anno.tl.sample_msa(adata)
        vp.anno.tl.haplotype_neighbor(adata, metrics=["structural"], k=2)
        del adata.obs["unique_group"]

        # Must auto-run markdup instead of raising KeyError
        vp.anno.tl.haplotype_leiden(adata, resolution=1.0)
        assert "haplotype" in adata.obs.columns

        with pytest.raises(ValueError, match="resolution_step"):
            vp.anno.tl.haplotype_leiden_res_scan(adata, resolution_step=0.0)
        with pytest.raises(ValueError, match="resolution_min"):
            vp.anno.tl.haplotype_leiden_res_scan(adata, resolution_min=2.0, resolution_max=1.0)

    def test_subsetted_adata_works_end_to_end(self):
        sample_motifs = {
            "s1": ["0", "0", "0"],
            "s2": ["1", "1", "1"],
            "s3": ["0", "0", "2"],
            "s4": ["1", "1", "2"],
        }
        adata = _make_mini_adata(sample_motifs)
        vp.anno.pp.markdup(adata)
        # Subset keeps only s2, s3, s4 while adata.uns retains s1
        sub = adata[["s2", "s3", "s4"], :].copy()
        vp.anno.tl.sample_msa(sub)
        vp.anno.tl.haplotype_neighbor(sub, metrics=["structural", "composition"], k=2)
        vp.anno.tl.haplotype_leiden(sub, resolution=1.0, sort_by="copy_number")
        assert list(sub.obs_names) == ["s2", "s3", "s4"]
        assert set(sub.uns["aligned_motif_array"].keys()) == {"s2", "s3", "s4"}
        assert "haplotype" in sub.obs.columns

    def test_sample_msa_single_sample_sets_consensus(self):
        adata = _make_mini_adata({"only": ["0", "1", "0"]})
        out = vp.anno.tl.sample_msa(adata)
        assert out is adata
        assert adata.uns["aligned_consensus"] == ["0", "1", "0"]
        assert adata.uns["aligned_consensus_orientation"] == ["+", "+", "+"]

    def test_motif_msa_empty_returns_adata_and_pairwise_handles_lowercase(self):
        adata = _make_mini_adata({"s1": ["0"]}, motifs=["acgta", "acgtt"])
        out = vp.anno.tl.motif_msa(adata, reference="acgta")
        assert out is adata
        assert adata.uns["motif_msa"]["reference"] == "ACGTA"
        assert adata.uns["motif_msa"]["n_motifs"] == 2

        empty = adata[:, :0].copy()
        out_empty = vp.anno.tl.motif_msa(empty)
        assert out_empty is empty
        assert empty.uns["motif_msa"]["n_motifs"] == 0


class TestGroup2PcaAndViolin:
    def test_pca_clamps_to_n_samples_and_log_variance_has_no_clipped_range(self):
        # 3 samples x 12 motifs: default n_components=10 must clamp to 3
        motifs = [f"A{'C' * (i + 1)}G" for i in range(12)]
        adata = _make_mini_adata(
            {"s1": ["0", "1"], "s2": ["2", "3"], "s3": ["4", "5"]},
            motifs=motifs,
        )
        vp.anno.tl.motif_abundance_pca(adata)
        assert adata.obsm["X_motif_abundance_pca"].shape == (3, 3)

        fig_lin = vp.anno.pl.motif_abundance_pca_variance(adata, log=False)
        assert list(fig_lin.layout.yaxis.range) == [0, 1]

        fig_log = vp.anno.pl.motif_abundance_pca_variance(adata, log=True)
        assert fig_log.layout.yaxis.type == "log"
        assert fig_log.layout.yaxis.range is None

    def test_violin_group_order_subset_unknown_and_log1p(self):
        adata = _make_mini_adata(
            {"s1": ["0", "0"], "s2": ["1", "1"], "s3": ["0", "1"]}
        )
        adata.obs["pop"] = ["AFR", "EUR", "EAS"]

        # Valid subset must succeed
        fig_sub = vp.anno.pl.copy_number_violin(
            adata, motif="0", group_by="pop", group_order=["AFR", "EUR"], log=True
        )
        assert len(fig_sub.data) == 2
        # EUR has 0 copies of motif "0" -> log1p(0) == 0.0 (preserved, not dropped)
        assert list(fig_sub.data[1].y) == [0.0]
        assert fig_sub.layout.yaxis.type != "log"
        assert "log1p" in fig_sub.layout.yaxis.title.text

        # Unknown group must raise ValueError
        with pytest.raises(ValueError, match="unknown groups"):
            vp.anno.pl.copy_number_violin(
                adata, group_by="pop", group_order=["AFR", "NOT_A_POP"]
            )
        with pytest.raises(ValueError, match="unknown groups"):
            vp.anno.pl.copy_number_stacked_violin(
                adata, group_by="pop", group_order=["AFR", "NOT_A_POP"]
            )

        # Stacked violin subset must succeed
        fig_stack = vp.anno.pl.copy_number_stacked_violin(
            adata, group_by="pop", group_order=["AFR", "EAS"], log=True
        )
        assert len(fig_stack.data) > 0


class TestGroup3WaterfallAndTracksplot:
    def test_waterfall_integer_copy_number_keeps_last_block_and_validates_anno_cmap(self):
        # No block_copy_number in uns + integer copy_number=3.0: last block must have width 1.0 (not 0.0)
        adata = _make_mini_adata({"s1": ["0", "1", "2"], "s2": ["0", "0", "1"]})
        adata.obs["pop"] = ["AFR", "EUR"]
        adata.obs["batch"] = ["B1", "B2"]

        fig = vp.anno.pl.waterfall(
            adata,
            row_annotation=["pop", "batch"],
            row_annotation_colormap={"pop": {"AFR": "#e63946", "EUR": "#457b9d"}},
        )
        assert fig.layout.width > 0 and fig.layout.height > 0
        # Verify the last motif block of s1 has base=2.0 and width=1.0 (not 0.0)
        bar_blocks = [
            (float(b), float(w))
            for t in fig.data
            if getattr(t, "type", None) == "bar" and t.base is not None and t.x is not None
            for b, w in zip(t.base, t.x)
        ]
        assert any(b == pytest.approx(2.0) and w == pytest.approx(1.0) for b, w in bar_blocks)

        # Flat dict with non-dimension keys must raise clear ValueError
        with pytest.raises(ValueError, match="do not match row_annotation dimensions"):
            vp.anno.pl.waterfall(
                adata,
                row_annotation="pop",
                row_annotation_colormap={"AFR": "#e63946", "EUR": "#457b9d"},
            )

    def test_waterfall_real_wdr7_hprc_dataset_layout(self):
        vp.anno.pl.set_default_plotstyle()
        adata = vp.datasets.wdr7_hprc()
        ancestry = vp.datasets.ancestry()
        adata.obs["ancestry"] = [ancestry.get(s.split(".")[0], "Unknown") for s in adata.obs_names]

        fig = vp.anno.pl.waterfall(
            adata,
            deduplicate=True,
            row_annotation="ancestry",
        )
        assert fig.layout.width >= 300 and fig.layout.height >= 200
        assert len(fig.data) > 0

    def test_tracksplot_empty_single_bin_and_constant_heatmap(self):
        import polars as pl
        from vampire.anno.pl._plot import _get_colorscale

        assert _get_colorscale([], ["#ff0000", "#0000ff"]) == []
        const_cs = _get_colorscale([5.0, 5.0, 5.0], ["#ff0000", "#0000ff"])
        assert const_cs == [(0.0, "#ff0000"), (1.0, "#ff0000")]

        empty_hm = pl.DataFrame(
            schema={
                "chrom1": pl.Utf8,
                "start1": pl.Int64,
                "end1": pl.Int64,
                "chrom2": pl.Utf8,
                "start2": pl.Int64,
                "end2": pl.Int64,
                "value": pl.Float64,
            }
        )
        single_bin_hm = pl.DataFrame(
            {
                "chrom1": ["chr1"],
                "start1": [100],
                "end1": [200],
                "chrom2": ["chr1"],
                "start2": [100],
                "end2": [200],
                "value": [95.0],
            }
        )
        fig = vp.anno.pl.tracksplot(
            [
                {"name": "empty", "type": "heatmap", "data": empty_hm},
                {"name": "single", "type": "heatmap", "data": single_bin_hm},
            ],
            "chr1:0-500",
        )
        assert fig.layout.width > 0 and fig.layout.height > 0

        # Unknown track type must raise ValueError (not AttributeError on dict.columns)
        with pytest.raises(ValueError, match="Unsupported track type"):
            vp.anno.pl.tracksplot(
                [{"name": "bad", "type": "bogus", "data": single_bin_hm}],
                "chr1:0-500",
            )


class TestGroup4LogoSettingHeatmapAndWdr7:
    def test_logo_path_to_xy_supports_cubic_bezier_and_figsize_none(self):
        from vampire.anno.pl._logo import _path_to_xy

        xs, ys = _path_to_xy("M 0 0 C 0 1 1 1 1 0 Z", n_samples=5)
        assert len(xs) == len(ys) == 7  # M + 5 cubic samples + Z
        assert xs[0] == 0.0 and xs[-1] == 0.0 and ys[-1] == 0.0

        fig = vp.anno.pl.logo_from_matrix(
            np.array([[10, 0, 0, 0], [0, 10, 0, 0], [0, 0, 10, 0], [0, 0, 0, 10]]),
            letters=["A", "C", "G", "T"],
            figsize=None,
        )
        assert fig.layout.width > 0 and fig.layout.height > 0

    def test_categorical_colormap_dna_preset(self):
        from vampire.anno.pl._setting import _get_categorical_colormap

        colors, mapping = _get_categorical_colormap(["A", "C", "G", "T", "N", "Z"], "dna")
        assert len(colors) == 6
        assert mapping["N"] == "#403d39"
        assert mapping["Z"] == "#0c0c0c"
        assert mapping["A"] != "#0c0c0c"

    def test_heatmap_figsize_none_and_haplotype_error_message(self):
        adata = _make_mini_adata({"s1": ["0", "0"], "s2": ["1", "1"], "s3": ["0", "1"]})
        fig = vp.anno.pl.motif_abundance_heatmap(adata, figsize=None)
        assert fig.layout.width > 0 and fig.layout.height > 0

        vp.anno.tl.sample_msa(adata)
        vp.anno.tl.haplotype_neighbor(adata, metrics=["structural", "composition"], k=1)
        with pytest.raises(KeyError, match="haplotype_leiden"):
            vp.anno.pl.haplotype_distance_heatmap(adata, metric="composition")

        vp.anno.tl.haplotype_leiden(adata, resolution=1.0)
        fig_hd = vp.anno.pl.haplotype_distance_heatmap(adata, metric="composition", figsize=None)
        assert fig_hd.layout.width > 0 and fig_hd.layout.height > 0

        # Long row labels on the right axis must expand right margin to prevent clipping
        long_adata = _make_mini_adata(
            {"SAMPLE_VERY_LONG_NAME_001 ... (n=12)": ["0", "0"], "s2": ["1", "1"]}
        )
        fig_long = vp.anno.pl.motif_abundance_heatmap(long_adata, figsize=None)
        assert fig_long.layout.margin.r > 200

    def test_full_wdr7_hprc_analysis_and_plotting_pipeline(self):
        vp.anno.pl.set_default_plotstyle()
        adata = vp.datasets.wdr7_hprc()
        ancestry = vp.datasets.ancestry()
        adata.obs["ancestry"] = [ancestry.get(s.split(".")[0], "Unknown") for s in adata.obs_names]

        vp.anno.tl.motif_msa(adata)
        vp.anno.tl.motif_abundance_pca(adata)
        vp.anno.tl.sample_msa(adata)
        vp.anno.tl.haplotype_neighbor(adata, metrics=["structural", "cnv", "composition"])
        vp.anno.tl.haplotype_leiden_res_scan(adata, resolution_min=0.2, resolution_max=1.0, resolution_step=0.4)
        vp.anno.tl.haplotype_leiden(adata, resolution=0.6)

        figs = [
            vp.anno.pl.logo(adata, figsize=None),
            vp.anno.pl.motif_msa(adata),
            vp.anno.pl.motif_abundance_pca(adata, color_by="ancestry"),
            vp.anno.pl.motif_abundance_pca_variance(adata, log=True),
            vp.anno.pl.motif_abundance_heatmap(adata, deduplicate=True, row_annotation="ancestry", figsize=None),
            vp.anno.pl.haplotype_leiden_res_scan(adata),
            vp.anno.pl.haplotype_distance_heatmap(adata, metric="composition", deduplicate=True, figsize=None),
            vp.anno.pl.copy_number_violin(adata, group_by="ancestry", group_order=["AFR", "EUR"], log=True),
            vp.anno.pl.copy_number_stacked_violin(adata, group_by="ancestry", motifs=["0", "1", "2"], log=True),
            vp.anno.pl.waterfall(adata, deduplicate=True, row_annotation=["haplotype", "ancestry"]),
            vp.anno.pl.waterfall_legend(adata),
        ]
        for fig in figs:
            assert len(fig.data) > 0
            assert fig.layout.width is None or fig.layout.width > 0
            assert fig.layout.height is None or fig.layout.height > 0
