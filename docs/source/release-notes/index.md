---
tocdepth: 0
---

(release-notes)=

# Release notes

## Future features

| Status | Feature Description | Priority | Target Version |
|:---|:---|:---:|:---:|
| Planned   | Comprehensive metadata of human populational genome resources | P1 | v0.4 |
| Planned   | Downstream analysis module for `scan` | P1 | v0.5 |
| Discussed | Disease-associated expansion quantification | P3 | v0.5-0.6 |
| Discussed | TR catalog generation pipeline | P3 | v0.5-0.6 |

## Versions

### **Unreleased**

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

  `fusion_method` keeps its values and its default (`"max"`), which in distance
  space is the operator that matches the design: a pair counts as different as
  soon as any metric sees a difference.  Note that this is the mirror image of
  the old description, where `"max"` meant "at least one metric says they are
  similar".  To recover the previous behaviour, pass a custom callable metric
  that performs the graph-level fusion itself.

#### Bug fixes
- `anno.tl.haplotype_neighbor()` no longer produces graphs that depend on the
  order of the samples.  `_distance_to_knn_graph()` excluded the self-distance
  with `argsort(D)[:, 1:k+1]` and took a fixed number of neighbours, but
  `argsort` resolves ties by position.  Distances are frequently tied (integer
  copy-number differences produce repeated values), so the selected neighbours
  -- and the resulting clusters -- changed when the input rows were reordered.
  The kNN graph now masks the diagonal explicitly and keeps every neighbour
  tied with the *k*-th nearest distance, which makes it order-invariant.  As a
  consequence each node has *at least* `k` edges, and more when ties are
  present.  Non-finite distances are now treated as infinitely far away instead
  of propagating `NaN` through the whole graph.

### **[Latest] — v0.4.3 (2026-07-14)**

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
