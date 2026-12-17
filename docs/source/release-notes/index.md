---
tocdepth: 0
---

(release-notes)=

# Release notes

## Future features

| Status | Feature Description | Priority | Target Version |
|:---|:---|:---:|:---:|
| Planned   | Downstream analysis module for `scan` (`vp.scan.{pp,tl,pl}`) | P1 | v0.6 |
| Planned   | Reverse-strand (`-`) visual glyph option in `vp.anno.pl.waterfall` | P2 | v0.6 |
| Discussed | Comprehensive metadata of human population genome resources | P2 | v0.6 |
| Discussed | Disease-associated expansion quantification & TR catalog pipeline | P3 | v0.6+ |

## Versions

### **[Latest] — v0.5.0**

#### New Features
- **Unified Rust/Rayon + CUDA core (`vampire._core`)**: Rebuilt `vampire scan`, `vampire anno`, and `vampire generator` on a native Rust extension with optional CUDA GPU acceleration (`--gpu`, `--gpu-strict`), eliminating intermediate temporary TSV files and dramatically accelerating genome-scale and population-scale runs.
- **Streaming gzipped FASTA input**: Added direct `.fa.gz` streaming support for both `vampire scan` and `vampire anno`.
- **BED12+1 genome browser export**: Added `<prefix>.bed` and matching AutoSql `<prefix>.as` export under `scan --format bed` with batch-independent, sequence- and orientation-sensitive OKLCH→RGB coloring for UCSC/IGV and `bedToBigBed`, plus `--skip-cigar`.
- **TR simulator v2 (`vampire generator`)**: Rebuilt the synthetic TR generator in Rust with 5 structural layout modes (`block`, `ordered`, `interleaved`, `hor`, `pattern`), independent sub/ins/del rates with geometric multi-base indels, Ts/Tv substitution bias, flanking DNA, and multi-sample population simulation.
- **Global version flag**: Added `vampire -V` / `--version` and `vampire.__version__`.

#### Improvements
- **Updated post-processing CLIs**: Modernized `vampire evaluate`, `vampire refine`, and `vampire identity` for the v0.4+ annotation schema (`--annotation-min-similarity`, `--skip-h5ad`, `--mode {raw,invert}`, default `identity -t 8`, spawn-safe multiprocessing, auto-creation of nested output directories).
- **Upgraded `scan` alignment & post-processing**: Dynamic band unlocking, score-driven diffusion X-drop extension, same-strand overlap splicing and contained patching, and higher-order repeat (HOR) periodicity detection for accurate centromere annotation; removed unused `--rolling-win-size` and aligned `min_smoothness = 50`.
- **Clean temporary workspace management**: Default job workspaces now live under `$TMPDIR` with automatic cleanup on exit and `SIGTERM`; `--debug` preserves local `.vampire/<run_id>` logs, and `-j/--job` refuses to overwrite existing non-empty directories.
- **Pruned unused runtime dependencies**: Removed `numba`, `networkx`, `pyahocorasick`, `pybktree`, `ete3`, and `mafft` for faster, lighter installs.
- **Publication-grade plotting defaults**: Set pure black (`font_color="black"`) text and axis ticks in `set_default_plotstyle()`, centered heatmap colorbars under the heatmap core, added lossless downscaling for compact explicit `figsize`, enabled `zmid=0` for z-score heatmaps, smoothed `copy_number_stacked_violin` default/CSS color gradients, and naturally sorted `waterfall` annotation legends.

#### Breaking changes
- `anno.tl.haplotype_neighbor()` now combines the metrics in **distance space**
  before building the kNN graph, instead of converting each metric into a
  similarity graph and fusing those graphs element-wise.  The three metrics are
  designed to have complementary blind spots, and the old behaviour let a
  metric that is blind to a pair contribute `exp(0) = 1`, i.e. *maximum*
  similarity, to the fused graph.  In practice the default fusion therefore
  collapsed onto the copy-number axis: on the WDR7 HPRC locus the result had an
  adjusted Rand index of 0.75 against a copy-number-only clustering and only
  0.20 / 0.29 against composition-only / structural-only, and every edge the
  fused graph rated at weight >= 0.99 came from a pair whose copy-number
  distance was exactly zero.

  `fusion_method` accepts `"euclid"`, `"max"`, `"mean"` and `"min"`, read
  literally in distance space, and now defaults to `"euclid"`
  (`sqrt(sum_m D_m ** 2)`, the Euclidean norm of the vector of rescaled
  per-metric differences).  It equals `"max"` when a single metric dominates a
  difference and approaches `"mean"` when several metrics are of comparable
  size.  On the 576-dataset simulation grid it recovers the classes best
  overall and is the most stable across the number of classes:

  | `fusion_method` | mean ARI | K=4 | K=7 | K=10 | spread over K |
  |---|---:|---:|---:|---:|---:|
  | `"euclid"` (default) | **0.783** | 0.721 | 0.832 | 0.797 | 0.112 |
  | `"mean"` | 0.751 | 0.623 | 0.819 | 0.811 | 0.196 |
  | `"max"` | 0.689 | **0.806** | 0.697 | 0.565 | 0.241 |
  | `"min"` | 0.500 | 0.336 | 0.640 | 0.525 | \-- |

  `"max"` is still the best operator when there are few classes separated by a
  single axis each, but it inherits the false positives of the noisiest metric
  and degrades as the number of classes grows: at `k = 10` the mean fraction of
  a node's ten nearest neighbours that share its class is 0.45-0.65 under
  `"max"` versus 0.68-0.81 under `"euclid"` and `"mean"`.  Pass
  `fusion_method="max"` explicitly to opt into it.  Note that the meaning of
  `"max"`/`"min"` is the mirror image of the old graph-level description, where
  `"max"` meant "at least one metric says they are similar".

  To recover the pre-0.5 behaviour exactly, pass a custom callable metric that
  performs the graph-level fusion itself.

#### Bug fixes
- **Homopolymer MSA sequence integrity**: Restricted homopolymer variant sliding in `anno.tl.sample_msa()` and `anno.tl.motif_msa()` to pure gap (`"-"`) runs so non-gap substitutions and motif orders are never altered; preserved ambiguous `'N'` bases with a warning instead of silently dropping them.
- **Strand-aware structural distance**: Updated `anno.tl.haplotype_neighbor()` (`structural` metric) to incorporate `aligned_orientation_array` and `varp["rc_motif_distance"]`, and ensured `n_unique == 1` still populates zero `obsp` distance matrices.
- **Order-invariant kNN graph**: `anno.tl.haplotype_neighbor()` no longer produces graphs that depend on the order of the samples. `_distance_to_knn_graph()` now masks the diagonal explicitly and keeps every neighbour tied with the *k*-th nearest distance, while treating non-finite distances as infinitely far away.
- **IO & plotting edge cases**: Hardened `read_anno()` schema overrides and exact unrounded per-block copy numbers (`X.sum(axis=1)` matches `obs["copy_number"]`); fixed `read_indexed_bed()` for `.` null scores, BED12+N files, and `pathlib.Path` inputs; fixed `pl.motif_msa()` same-position multi-variant row bleed and circular `phase > 0` end insertions; fixed `pl.motif_abundance_pca()` spurious `"Samples"` legend; fixed `pl.tracksplot()` value clipping and degenerate y-ranges; removed duplicate `#f2b668` in `_GLASBEY_COLORMAP`.

### v0.4.3 (2026-07-14)

#### New Features
- Added automatic k-size selection for `anno`. The tool runs a quick internal `scan`, estimates the motif period range, and picks the k-size whose distance-derived periodicity best matches the expected period.
- Added adaptive boundary padding in `anno` so that boundary k-mers appear in multiple copies and can form SCCs in the De Bruijn graph.
- Added exact motif occurrence counting with an Aho-Corasick automaton; `anno` now reports true copy numbers across all input sequences rather than De Bruijn graph edge-weight estimates.
- Added `--use-raw` output mode for `anno` to export observed aligned sequences as raw motifs without polishing or compression.

#### Improvements
- Set `POLARS_MAX_THREADS=1` in `vampire/__init__.py` before importing any submodule to avoid fork-related deadlocks when `anno` uses `multiprocessing.Pool`.
- Updated CLI help examples for `vampire anno` and `vampire generator`.

#### Bug Fixes
- Fixed a bug in `src/vampire/_anno.py`.

### v0.4.2 (2026-06-22)

#### Bug Fixes
- Fixed a bug in `src/vampire/_anno.py`.

#### New Features
- Added GitHub Actions workflow (`.github/workflows/docker.yml`) to build and push Docker images to Docker Hub (`zikunyang/vampire-tr`) on every `v*` tag push.
- Added `Dockerfile` at repository root.

### v0.4.1 (2026-06-22)

#### Bug Fixes
- Added missing runtime dependencies discovered during v0.4.0 usage:
  - `parasail>=1.3` (required by `vampire.anno.tl.motif_msa`)
  - `nbformat>=4.2.0` (required by Plotly for Jupyter rendering)
  - `ipywidgets>=7.0` (required by `tqdm` for Jupyter progress bar widgets)

### v0.4.0 (2026-06-22)

#### New Features
- Added API framework (`vp.datasets`, `vp.anno.pp`, `vp.anno.pl`, `vp.anno.tl`) (Issues [#2](https://github.com/Zikun-Yang/VAMPIRE/issues/2), [#3](https://github.com/Zikun-Yang/VAMPIRE/issues/3))
- Added CLI (`scan`)
- Added `vp.datasets` module: `wdr7_hprc()`, `ancestry()`

#### Improvements
- We update `anno` with length-restrained loop searching method to resolve more complex tandem repeats.
- We add the parameter `--use-raw` to `anno`. This can preserve all different motifs without compression. 

#### Bug Fixes
- Fixed Issue [#5](https://github.com/Zikun-Yang/VAMPIRE/issues/5)

### **[Initial] — v0.3.0 (2025-06-02)**

#### New Features
- Added CLI framework (`anno`, ...)
