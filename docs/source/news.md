# News

<!-- marker: after prelude -->

## 2026-12-19 - VAMPIRE v0.5.0 Release

- **Rust/Rayon + CUDA core engine**: Rebuilt `vampire scan`, `vampire anno`, and `vampire generator` on a unified native Rust core (`vampire._core`) with optional `--gpu` / `--gpu-strict` CUDA acceleration and streaming `.fa.gz` input support.
- **BED12+1 genome browser export**: Added `scan --format bed` with AutoSql (`.as`) schema and batch-independent, sequence- and orientation-sensitive OKLCH→RGB coloring.
- **High-speed TR simulator v2**: Rebuilt `vampire generator` with 5 structural layout modes (`block`, `ordered`, `interleaved`, `hor`, `pattern`), geometric multi-base indels, Ts/Tv substitution bias, flanking DNA, and population-scale simulation.
- **Updated post-processing CLIs**: Modernized `evaluate`, `refine`, and `identity` for the v0.4+ annotation schema and added global `-V` / `--version`.
- **Distance-space haplotype clustering & API hardening**: Switched `anno.tl.haplotype_neighbor()` to order-invariant distance-space fusion (`euclid` default), made structural distance strand-aware, fixed homopolymer MSA variant sliding, and polished `anno.pl` figures (pure black publication typography, smooth stacked-violin gradients, centered heatmap colorbars, lossless tight-canvas scaling).

## 2026-07-14 - VAMPIRE v0.4.3 Release

- Added automatic k-size selection for `anno` based on internal scan coverage and periodicity metrics.
- Added adaptive boundary padding in `anno` to recover motifs at sequence edges.
- Replaced De Bruijn graph edge-weight copy numbers with exact motif occurrence counts using Aho-Corasick matching.
- Added `--use-raw` output mode for `anno` to preserve observed motifs without post-processing compression.
- Fixed a Polars fork-safety issue by setting `POLARS_MAX_THREADS=1` before submodule import.
- Updated CLI help text and added unit tests for `anno` utility functions.

<!-- marker: before old news -->

## 2026-06-22 - VAMPIRE v0.4.2 Release

- Fixed a bug in `src/vampire/_anno.py`.
- Added GitHub Actions workflow to build and push Docker images to `zikunyang/vampire-tr` automatically on version tags.

## 2026-06-22 - VAMPIRE v0.4.1 Release

- Fixed missing runtime dependencies: `parasail>=1.3`, `nbformat>=4.2.0`, `ipywidgets>=7.0`.
- These packages are now declared in `pyproject.toml` so `pip install vampire-tr` brings in everything needed for CLI and Jupyter notebook usage.

## 2026-06-22 - VAMPIRE v0.4.0 Release

- Added API framework (`vp.datasets`, `vp.anno.pp`, `vp.anno.pl`, `vp.anno.tl`) (Issues [#2](https://github.com/Zikun-Yang/VAMPIRE/issues/2), [#3](https://github.com/Zikun-Yang/VAMPIRE/issues/3))
- Added CLI (`scan`)
- Added `vp.datasets` module: `wdr7_hprc()`, `ancestry()`
- We update `anno` with length-restrained loop searching method to resolve more complex tandem repeats.
- We add the parameter `--use-raw` to `anno`. This can preserve all different motifs without compression. 

## 2026-05-19 — VAMPIRE v0.4.0a2 (preview)

Second alpha release with bug fixes, CI improvements, and relaxed integration tests.

- **Bug fix:** Fixed motif polishing logic that lost unmatched de-novo motifs.
- **CI:** Removed ruff lint workflow; relaxed exact DataFrame comparison in integration tests.
- **Tests:** Added `--job` parameter for subprocess isolation between `scan` and `anno`.

## 2026-05-07 — VAMPIRE v0.4.0a1 (preview)

Preview release of VAMPIRE 0.4.0 with a refactored `scan` / `anno` module split, polars 1.x compatibility, and updated container definition.

- **Breaking change:** `vampire.scan` and `vampire.anno` are now separate top-level modules with their own `pp`, `pl`, and `tl` subpackages.
- **Dependencies:** Removed unused packages (`Levenshtein`, `rich`, `logomaker`). Added minimum version constraints. Upgraded to `polars>=1.0`.
- **Container:** `vampire.def` now supports conditional Tsinghua TUNA mirrors for Chinese users and no longer bundles R.