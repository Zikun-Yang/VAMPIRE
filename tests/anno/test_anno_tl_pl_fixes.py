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


class TestAuditC1ToC9AndM1ToM13:
    def test_c1_homopolymer_sliding_never_mutates_sequences(self):
        # 1) Real human WDR7 dataset: stripping gaps MUST reproduce exact original motif array
        adata = vp.datasets.wdr7_hprc()
        for refine in (True, False):
            vp.anno.tl.sample_msa(adata, refine=refine)
            for s in adata.obs_names:
                orig = list(adata.uns["motif_array"][s])
                aln = [m for m in adata.uns["aligned_motif_array"][s] if m != "-"]
                assert aln == orig, f"sample_msa(refine={refine}) corrupted {s}"

        # 2) motif_msa (both MSA and pairwise): SNPs inside homopolymers must never shift
        seqs = ["GCAAAAACG", "GCCAAAACG", "GCAAAACCG", "GCAAAACG"]
        ad_m = ad.AnnData(
            X=np.ones((2, len(seqs))),
            obs=pd.DataFrame({"copy_number": [4.0, 4.0]}, index=["s0", "s1"]),
            var=pd.DataFrame(
                {"motif": seqs, "motif_length": [len(s) for s in seqs], "copy_number": [10.0] * len(seqs)},
                index=[str(i) for i in range(len(seqs))],
            ),
        )
        for ref in (None, 0):
            vp.anno.tl.motif_msa(ad_m, reference=ref)
            aln_dict = ad_m.uns["motif_msa"]["alignment"]
            for i, expected in enumerate(seqs):
                restored = aln_dict[str(i)].replace("-", "")
                assert restored == expected, f"motif_msa(ref={ref}) corrupted motif {i}: {restored} != {expected}"
            # Motif 2 has SNP A->C at pos 6 (not pos 2!)
            vdf = ad_m.uns["motif_msa"]["variants"]
            assert isinstance(vdf, pd.DataFrame)
            m2_subs = vdf[(vdf["sample"] == "2") & (vdf["type"] == "sub")]
            assert len(m2_subs) == 1 and int(m2_subs["pos"].iloc[0]) == 6

    def test_c2_and_c8_structural_orientation_and_n_unique_1(self):
        # C2: identical motif IDs with opposite strand orientations must have distance > 0
        adata = _make_mini_adata({"s_plus": ["0", "0", "1", "1"], "s_minus": ["0", "0", "1", "1"]})
        adata.uns["orientation_array"]["s_minus"] = ["-", "-", "-", "-"]
        adata.varp["rc_motif_distance"] = np.array([[4.0, 4.0, 4.0], [4.0, 4.0, 4.0], [4.0, 4.0, 4.0]])
        vp.anno.tl.sample_msa(adata)
        vp.anno.tl.haplotype_neighbor(adata, metrics=["structural"], k=1)
        D = adata.obsp["haplotype_structural_distance"]
        assert D[0, 1] > 0.5 and D[0, 1] == pytest.approx(D[1, 0])

        # C8: n_unique == 1 must still store obsp distance matrices so heatmap works
        ad_id = _make_mini_adata({"a": ["0", "1"], "b": ["0", "1"]})
        vp.anno.tl.sample_msa(ad_id)
        vp.anno.tl.haplotype_neighbor(ad_id, metrics=["structural", "cnv", "composition"])
        for m in ("structural", "cnv", "composition"):
            key = f"haplotype_{m}_distance"
            assert key in ad_id.obsp
            assert ad_id.obsp[key].shape == (2, 2)
            assert np.all(ad_id.obsp[key] == 0.0)
        vp.anno.tl.haplotype_leiden(ad_id)
        fig = vp.anno.pl.haplotype_distance_heatmap(ad_id, metric="structural", legend2=dict(visible=False))
        assert len(fig.data) > 0

    def test_c3_and_m13_motif_msa_same_pos_and_phase_rotation(self):
        import polars as pl

        ad_m = ad.AnnData(
            X=np.array([[10, 5]], dtype=float),
            obs=pd.DataFrame({"copy_number": [15.0]}, index=["s0"]),
            var=pd.DataFrame(
                {"motif": ["ACGTACGTAC", "ACGTTTGACGTAC"], "motif_length": [10, 13], "copy_number": [10.0, 5.0]},
                index=["0", "1"],
            ),
        )
        ad_m.uns["motif_msa"] = {
            "mode": "pairwise",
            "reference": "ACGTACGTAC",
            "reference_id": "0",
            "alignment": {"reference": "ACGTACGTAC", "0": "ACGTACGTAC", "1": "ACGTTTGACGTAC"},
            "consensus": "ACGTACGTAC",
            "n_motifs": 2,
            "variants": pl.DataFrame([
                {"sample": "1", "pos": 4, "type": "ins", "ref": None, "alt": None, "seq": "TT", "length": 2},
                {"sample": "1", "pos": 4, "type": "sub", "ref": "A", "alt": "G", "seq": None, "length": 1},
            ]),
        }
        fig = vp.anno.pl.motif_msa(ad_m, show_ins_bases=True)
        # Row 0 is y=2, Row 1 is y=1, ref is y=3. Every variant trace for motif 1 must sit strictly at y=1!
        variant_ys = [
            float(t.y[0])
            for t in fig.data
            if t.hovertext and "Sample: 1" in str(t.hovertext)
        ]
        assert len(variant_ys) == 2
        assert all(y == pytest.approx(1.0) for y in variant_ys)

        # M13: end insertion (pos == seq_len) rotates with phase > 0
        ad_m.uns["motif_msa"]["variants"] = pl.DataFrame([
            {"sample": "1", "pos": 10, "type": "ins", "ref": None, "alt": None, "seq": "GG", "length": 2},
        ])
        fig_p = vp.anno.pl.motif_msa(ad_m, phase=3)
        ins_xs = [
            float(t.x[0])
            for t in fig_p.data
            if t.hovertext and "Type: insertion" in str(t.hovertext)
        ]
        assert ins_xs == [pytest.approx(7.0)]

    def test_c4_and_m5_stacked_violin_smooth_gradient_and_int_groups(self):
        adata = _make_mini_adata(
            {"s1": ["0"], "s2": ["0", "0"], "s3": ["0", "0", "0", "0"]}
        )
        adata.obs["grp"] = [1, 2, 3]
        fig = vp.anno.pl.copy_number_stacked_violin(adata, group_by="grp", motifs=["0"])
        fills = [t.fillcolor for t in fig.data if getattr(t, "type", None) == "violin"]
        # Middle group (median=2, norm=0.333) must get an intermediate pink color, not pure white or pure red
        assert len(fills) == 3
        assert len(set(fills)) == 3
        # M5: tickvals must be strings matching trace x values
        assert list(fig.layout.xaxis.tickvals) == ["1", "2", "3"]

        # C4: CSS named colors and [pos, color] pairs must interpolate smoothly without TypeError
        fig_css = vp.anno.pl.copy_number_stacked_violin(
            adata, group_by="grp", motifs=["0"], colormap=["white", "blue"]
        )
        css_fills = [t.fillcolor for t in fig_css.data if getattr(t, "type", None) == "violin"]
        assert len(set(css_fills)) == 3
        fig_pairs = vp.anno.pl.copy_number_stacked_violin(
            adata, group_by="grp", motifs=["0"], colormap=[[0.0, "white"], [1.0, "crimson"]]
        )
        assert len({t.fillcolor for t in fig_pairs.data if getattr(t, "type", None) == "violin"}) == 3

    def test_c5_c6_m9_m10_heatmap_colorbar_small_figsize_zmid0(self):
        rng = np.random.default_rng(7)
        mat = rng.uniform(-3, 5, size=(10, 12))
        r_labels = [f"VERY_LONG_SAMPLE_NAME_{i:02d}_CHROMOSOME_18" for i in range(10)]
        c_labels = [f"M{j:02d}" for j in range(12)]
        r_ann = {
            "superpopulation_group": [[f"POP_{i%3}"] for i in range(10)],
            "sequencing_batch": [[f"B{i%2}"] for i in range(10)],
        }
        # C5: colorbar x sits centered under the heatmap core [x0, 1.0]
        fig = vp.anno.pl.heatmap_from_matrix(
            mat, row_labels=r_labels, col_labels=c_labels,
            row_annotation=r_ann, standard_scale="zscore_var",
        )
        hm_trace = [t for t in fig.data if getattr(t, "type", None) == "heatmap"][0]
        x0, x1 = fig.layout.xaxis.domain
        assert hm_trace.colorbar.x == pytest.approx((x0 + x1) / 2.0)
        # M9: zscore diverging colormap centered at zmid=0
        assert hm_trace.zmid == 0

        # C6: small explicit figsize must scale down losslessly without Plotly ValueError
        # or colorbar.y < -2.0 teleportation even with 5 annotations
        r_ann5 = {f"Dim_{k}": [[f"G{i%3}"] for i in range(10)] for k in range(5)}
        fig_small = vp.anno.pl.heatmap_from_matrix(
            mat, row_labels=r_labels, col_labels=c_labels,
            row_annotation=r_ann5, figsize=(250, 250),
        )
        sx0, sx1 = fig_small.layout.xaxis.domain
        sy0, sy1 = fig_small.layout.yaxis.domain
        assert 0.0 <= sx0 < sx1 <= 1.0
        assert 0.0 <= sy0 < sy1 <= 1.0
        hm_small = [t for t in fig_small.data if getattr(t, "type", None) == "heatmap"][0]
        assert hm_small.colorbar.y >= -1.95
        plot_h_small = fig_small.layout.height - fig_small.layout.margin.t - fig_small.layout.margin.b
        assert plot_h_small >= 250 * 0.30

    def test_c7_m2_read_bed_path_and_indexed_bed_null_score_bed12plus1(self, tmp_path):
        import pysam

        bed_path = tmp_path / "test.bed"
        bed_path.write_text(
            "chr1\t10\t20\ttr1\t.\t+\t10\t20\t255,0,0\t1\t10\t0\textra_val\n"
            "chr1\t30\t50\ttr2\t42.5\t-\t30\t50\t0,255,0\t1\t20\t0\tother_val\n"
        )
        # M2: Path object works in read_bed and read_bedgraph
        df_bed = vp.anno.pp.read_bed(bed_path).collect()
        assert df_bed.height == 2
        assert df_bed["score"][0] is None and df_bed["score"][1] == pytest.approx(42.5)

        bg_path = tmp_path / "test.bedgraph"
        bg_path.write_text("chr1\t0\t100\t3.5\n")
        assert vp.anno.pp.read_bedgraph(bg_path).collect().height == 1

        # C7: read_indexed_bed handles Path, '.' null score, AND 13-column BED12+1
        gz_path = tmp_path / "test.bed.gz"
        pysam.tabix_compress(str(bed_path), str(gz_path), force=True)
        pysam.tabix_index(str(gz_path), preset="bed", force=True)
        df_idx = vp.anno.pp.read_indexed_bed(gz_path, "chr1", 0, 100).collect()
        assert df_idx.height == 2
        assert df_idx.width == 13
        assert df_idx["score"][0] is None and df_idx["score"][1] == pytest.approx(42.5)
        assert df_idx["column_13"].to_list() == ["extra_val", "other_val"]

    def test_c9_m1_m3_m4_m6_m7_m8_m11_m12_all_minor_fixes(self, caplog):
        import logging
        import polars as pl
        from vampire.anno.pl._setting import _GLASBEY_COLORMAP
        from vampire._report_utils._stats_cigar import get_copy_number

        # M1: no duplicate hex codes in _GLASBEY_COLORMAP
        assert len(_GLASBEY_COLORMAP) == len(set(_GLASBEY_COLORMAP))

        # M3: motif_msa preserves 'N' and emits warning
        ad_n = ad.AnnData(
            X=np.array([[2.0, 2.0], [1.0, 3.0]]),
            obs=pd.DataFrame({"copy_number": [4.0, 4.0]}, index=["s0", "s1"]),
            var=pd.DataFrame(
                {"motif": ["ACGTACGT", "ACGNACGT"], "motif_length": [8, 8], "copy_number": [3.0, 5.0]},
                index=["0", "1"],
            ),
        )
        with caplog.at_level(logging.WARNING):
            vp.anno.tl.motif_msa(ad_n)
        assert any("non-ACGT" in rec.message or "'N'" in rec.message for rec in caplog.records)
        assert ad_n.uns["motif_msa"]["alignment"]["1"].replace("-", "") == "ACGNACGT"
        fig_logo_n = vp.anno.pl.logo(ad_n, title="Motif With N")
        assert fig_logo_n.layout.margin.t >= 60

        # M4: motif_abundance_pca rejects <2 samples with clear ValueError
        ad_1 = _make_mini_adata({"only": ["0", "1"]})
        with pytest.raises(ValueError, match="at least 2 samples"):
            vp.anno.tl.motif_abundance_pca(ad_1)

        # C9: PCA numeric color + categorical shape hides bogus 'Samples' legend
        ad_pca = _make_mini_adata({"s1": ["0", "0"], "s2": ["1", "1"], "s3": ["0", "1", "2"]})
        ad_pca.obs["grp"] = ["A", "B", "A"]
        vp.anno.tl.motif_abundance_pca(ad_pca)
        fig_pca = vp.anno.pl.motif_abundance_pca(ad_pca, color_by="copy_number", shape_by="grp")
        shown_names = [t.name for t in fig_pca.data if t.showlegend is not False]
        assert "Samples" not in shown_names

        # M6 & M7: tracksplot clips instead of dropping & expands degenerate y-ranges
        bg_const = pl.DataFrame({"chrom": ["chr1"], "start": [0], "end": [100], "value": [5.0]})
        bg_clip = pl.DataFrame({"chrom": ["chr1", "chr1"], "start": [0, 50], "end": [50, 100], "value": [50.0, 999.0]})
        hm_single = pl.DataFrame({
            "chrom1": ["chr1"], "start1": [0], "end1": [50],
            "chrom2": ["chr1"], "start2": [0], "end2": [50], "value": [999.0],
        })
        fig_tp = vp.anno.pl.tracksplot(
            [
                {"name": "c", "type": "bedgraph", "plot_type": "line", "data": bg_const},
                {"name": "d", "type": "bedgraph", "plot_type": "density", "data": bg_clip, "min_value": 0, "max_value": 100},
                {"name": "h", "type": "heatmap", "data": hm_single, "min_value": 0, "max_value": 100},
            ],
            "chr1:0-100",
        )
        assert fig_tp.layout.yaxis.range[0] < 5.0 < fig_tp.layout.yaxis.range[1]
        assert fig_tp.layout.yaxis3.range[1] > 0.0
        # Density trace kept BOTH bins (clipped 999 -> 100 rather than dropping)
        density_trace = [t for t in fig_tp.data if getattr(t, "type", None) == "heatmap"][0]
        assert len(density_trace.x) == 2 and density_trace.z[0][1] == pytest.approx(100.0)

        # M8: custom non-DNA logo uses 'Position' x-axis and expands top margin for title
        fig_custom = vp.anno.pl.logo_from_matrix(
            np.eye(4),
            letters=["V", "A", "M", "P"],
            colormap={"V": "#f64021", "A": "#f98016", "M": "#ffff00", "P": "#00cc66"},
            feature="count",
            title="Custom Title",
        )
        assert fig_custom.layout.xaxis.title.text == "Position"
        assert fig_custom.layout.margin.t >= 60

        # M11: waterfall legend categories are naturally sorted (H1, H2, ..., H10)
        ad_wf = _make_mini_adata({"s1": ["0"], "s2": ["0"], "s3": ["0"]})
        ad_wf.obs["hap"] = ["H10", "H2", "H1"]
        fig_wf = vp.anno.pl.waterfall(ad_wf, row_annotation="hap")
        wf_legend_names = [t.name for t in fig_wf.data if t.showlegend]
        assert wf_legend_names == ["H1", "H2", "H10"]

        # M12: get_copy_number(digits=None) preserves exact unrounded float
        assert get_copy_number("2=", 6, digits=None) == pytest.approx(2.0 / 6.0)
        assert get_copy_number("2=", 6, digits=1) == pytest.approx(0.3)
