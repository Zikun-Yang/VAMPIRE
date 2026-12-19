<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/Zikun-Yang/VAMPIRE/main/docs/source/_static/img/vampire_banner_dark.png">
    <source media="(prefers-color-scheme: light)" srcset="https://raw.githubusercontent.com/Zikun-Yang/VAMPIRE/main/docs/source/_static/img/vampire_banner_light.png">
    <img alt="VAMPIRE — VAriation and Motif Patterns In tandem REpeats" src="https://raw.githubusercontent.com/Zikun-Yang/VAMPIRE/main/docs/source/_static/img/vampire_banner_light.png" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://doi.org/10.1101/2025.06.15.659631"><img src="https://img.shields.io/badge/bioRxiv-10.1101%2F2025.06.15.659631-b31b1b" alt="bioRxiv"></a>
  <a href="https://pypi.org/project/vampire-tr/"><img src="https://img.shields.io/pypi/v/vampire-tr" alt="PyPI"></a>
  <a href="https://pypi.org/project/vampire-tr/"><img src="https://img.shields.io/pypi/pyversions/vampire-tr" alt="Python"></a>
  <a href="https://hub.docker.com/r/zikunyang/vampire-tr/tags"><img src="https://img.shields.io/docker/v/zikunyang/vampire-tr/latest?color=blue&label=docker" alt="Docker"></a>
  <a href="https://vampire-tr.readthedocs.io/en/latest/"><img src="https://readthedocs.org/projects/vampire-tr/badge/?version=latest" alt="Docs"></a>
  <a href="https://pepy.tech/project/vampire-tr"><img src="https://img.shields.io/pepy/dt/vampire-tr?logo=pypi" alt="PyPI Downloads"></a>
  <a href="https://github.com/Zikun-Yang/VAMPIRE/blob/main/LICENSE"><img src="https://img.shields.io/github/license/Zikun-Yang/VAMPIRE" alt="License"></a>
  <a href="https://github.com/Zikun-Yang/VAMPIRE/stargazers"><img src="https://img.shields.io/github/stars/Zikun-Yang/VAMPIRE?style=flat&logo=GitHub&color=yellow" alt="Stars"></a>
</p>

<p align="center">
  <a href="https://vampire-tr.readthedocs.io/en/latest/">Documentation</a> ·
  <a href="https://vampire-tr.readthedocs.io/en/latest/tutorials/basic/cli_workflow.html">CLI Quickstart</a> ·
  <a href="https://vampire-tr.readthedocs.io/en/latest/tutorials/index.html">Tutorials</a> ·
  <a href="https://www.biorxiv.org/content/10.1101/2025.06.15.659631v1">Preprint (bioRxiv)</a> ·
  <a href="https://github.com/Zikun-Yang/VAMPIRE/issues">Issues</a>
</p>

---

## Overview

**VAMPIRE** (**VA**riation and **M**otif **P**atterns **I**n tandem **RE**peats) is a unified framework for *de novo* [tandem repeat (TR)](https://en.wikipedia.org/wiki/Tandem_repeat) annotation and analysis—spanning short tandem repeats (STRs), variable number tandem repeats (VNTRs), and megabase-scale satellite arrays.

By representing TR arrays as hierarchical motif compositions and quantifying copy-number changes, motif substitutions, strand inversions, and structural reorganization across samples, VAMPIRE turns raw sequences into standardized, queryable repeat-variation matrices backed by the [AnnData](https://anndata.readthedocs.io/) ecosystem.

### Key Features

- **Beyond Copy Number:** Resolves internal motif composition, point variation, orientation flips, and structural haplotype diversity within TR arrays.
- **Rust + CUDA Engine:** In-memory Rust core (`vampire._core`) with streaming `.fa`/`.fa.gz` I/O and optional NVIDIA CUDA GPU acceleration (`--gpu`, no separate `nvcc` required).
- **Complete CLI Suite:** Six integrated subcommands (`scan`, `anno`, `evaluate`, `refine`, `identity`, `generator`) with interactive HTML summary reports and genome-browser BED12+1 / AutoSql export.
- **AnnData Python API:** Modular `vampire.anno.{pp, tl, pl}` toolkit for deduplication, motif MSA, haplotype distance & Leiden clustering, PCA, waterfall plots, sequence logos, and genomic track visualization.

---

## Performance

Benchmarked against **TRF** on the **T2T-CHM13v2.0** human genome (3.12 Gb, `vampire scan -t 16`, n = 3 replicates; GPU: NVIDIA RTX PRO 5000 48 GB) and simulated canonical/satellite repeat genomes:

- **Speed & Memory:** **2.1× less CPU time** on CPU (**0.53 h** wall time with 16 threads vs. **11.7 h** for TRF) and **5.8× less CPU time** with `--gpu` (**0.25 h** wall time, ~15 min), while using **3.2× lower peak memory** on CPU (6.06 GB vs. 19.6 GB).
- **Accuracy:** Higher recall (**0.934** vs. **0.835**) and F1 (**0.962** vs. **0.910**) on canonical TRs, and **1.000** recall (**0.997** F1) on satellite arrays.
- **Strand- & Type-Aware Color Encoding (`--format bed`):** Deterministic cyclic k-mer coloring visualizes both **repeat types** and **strand inversions** in a single genome-browser track—recovering contiguous megabase arrays (e.g., the 28.2 Mbp T2T-CHM13v2.0 `chr9q12` satellite region below) where TRF fragments.

<p align="center">
  <img src="https://raw.githubusercontent.com/Zikun-Yang/VAMPIRE/main/docs/source/_static/img/bench_scan_perf.png" alt="VAMPIRE v0.5.0 vs TRF CPU Time and Peak Memory on T2T-CHM13v2.0" width="92%">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/Zikun-Yang/VAMPIRE/main/docs/source/_static/img/bench_scan_accuracy.png" alt="VAMPIRE v0.5.0 vs TRF Accuracy on Canonical and Satellite Simulated Genomes" width="92%">
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/Zikun-Yang/VAMPIRE/main/docs/source/_static/img/bench_scan_chr9_tracks.png" alt="T2T-CHM13v2.0 chr9q12 28.2 Mbp Satellite Array: VAMPIRE BED Color Encoding vs CenSat Type/Strand and TRF" width="100%">
  <br>
  <em>
    T2T-CHM13v2.0 <code>chr9q12</code> (28.2 Mbp): Centromeric satellite reference tracks (Type &amp; Strand) from the Miga Lab / T2T-CHM13 CenSat annotations
    (<a href="https://github.com/kmiga/alphaAnnotation">kmiga/alphaAnnotation</a>, <a href="https://github.com/marbl/CHM13">marbl/CHM13</a>).
    <code>VAMPIRE Tandem Repeats</code> (<code>--format bed</code>) captures both repeat type and strand inversions in a single contiguous track, whereas
    <code>TRF Tandem Repeats</code> (green: STR, motif 1–6 bp; yellow: VNTR, motif &gt;6 bp) is fragmented across the same array.
  </em>
</p>

---

## Installation

VAMPIRE requires **Python 3.10–3.13**. Prebuilt wheels on PyPI include the compiled Rust extension (`vampire._core`).

### Pip (Recommended)

```bash
# Optional: create an isolated environment
mamba create -n vampire python=3.12 -y
mamba activate vampire

# Install from PyPI
pip install vampire-tr
```

### Containers (Docker / Apptainer)

```bash
# Docker
docker pull zikunyang/vampire-tr:latest
docker run --rm -v "$PWD":/data -w /data zikunyang/vampire-tr:latest \
    vampire scan -t 8 genome.fa.gz genome_scan

# Apptainer / Singularity (HPC)
apptainer pull docker://zikunyang/vampire-tr:latest
apptainer exec vampire-tr_latest.sif vampire --version
```

> **Optional GPU Acceleration:** Passing `--gpu` to `vampire scan` or `vampire anno` uses bundled PTX/NVRTC kernels on NVIDIA GPUs with a standard CUDA driver and falls back cleanly to CPU if no GPU is available.

Verify your installation with `vampire --version` and `vampire --help`. See the [Installation Guide](https://vampire-tr.readthedocs.io/en/latest/installation.html) for source builds and Apptainer definition options.

---

## Quick Start

### Subcommands at a Glance

| Subcommand | Purpose | Documentation |
| --- | --- | --- |
| `scan` | Genome-wide *de novo* TR discovery from assemblies (`.fa` / `.fa.gz`) | [CLI: scan](https://vampire-tr.readthedocs.io/en/latest/cli/scan.html) |
| `anno` | Motif-level *de novo* or reference-guided annotation of a TR locus across samples | [CLI: anno](https://vampire-tr.readthedocs.io/en/latest/cli/anno.html) |
| `evaluate` | Inspect pairwise motif edit distances to identify candidates for merging or cleanup | [CLI: evaluate](https://vampire-tr.readthedocs.io/en/latest/cli/evaluate.html) |
| `refine` | Merge, replace, or delete motifs via a TSV action table and rebuild outputs | [CLI: refine](https://vampire-tr.readthedocs.io/en/latest/cli/refine.html) |
| `identity` | Compute windowed pairwise sequence-identity matrices for TR arrays (e.g., StainedGlass-style tracks) | [CLI: identity](https://vampire-tr.readthedocs.io/en/latest/cli/identity.html) |
| `generator` | Rust-accelerated TR sequence simulator with ground-truth annotations (`block`, `ordered`, `interleaved`, `hor`, `pattern`) | [CLI: generator](https://vampire-tr.readthedocs.io/en/latest/cli/generator.html) |

### CLI Usage

Want to try VAMPIRE right away on real human data (< 10 seconds)? Run the bundled [`examples/quickstart.sh`](https://github.com/Zikun-Yang/VAMPIRE/blob/main/examples/quickstart.sh) script:

```bash
bash examples/quickstart.sh
```

Or run individual subcommands directly:

```bash
# 1. Genome-wide TR discovery (plain or gzipped FASTA; add --gpu for CUDA acceleration)
vampire scan -t 16 genome.fa.gz genome_scan
vampire scan --gpu -t 16 --format bed genome.fa.gz genome_scan_bed

# 2. Population-scale motif annotation at a single TR locus
#    (--use-raw preserves unmerged raw motif variants; add --reverse for inverted repeats)
vampire anno -t 16 --use-raw locus_population.fa locus_anno

# 3. Evaluate motif distances and optionally refine motif definitions
vampire evaluate locus_anno locus_eval
vampire refine locus_anno actions.tsv -o locus_anno_refined

# 4. Compute windowed pairwise identity matrix (for centromere / satellite tracks)
vampire identity -t 16 -w 100 locus_anno locus_identity

# 5. Simulate synthetic TR benchmarks with ground-truth CIGAR and coordinates
vampire generator -m AACGTT AACGGT --mode hor -c 100 \
    --sub-rate 0.04 --ins-rate 0.01 --del-rate 0.01 --indel-ext-prob 0.5 \
    -n 20 -t 4 -p sim_hor
```

### Downstream Analysis in Python

`vampire anno` exports an AnnData `.h5ad` file ready for interactive analysis and publication-ready plotting:

```python
import anndata as ad
import vampire as vp

adata = ad.read_h5ad("locus_anno_raw.h5ad")

# Structural haplotype clustering & motif alignment
vp.anno.tl.sample_msa(adata)
vp.anno.tl.haplotype_neighbor(adata)
vp.anno.tl.haplotype_leiden(adata, resolution=0.5)
vp.anno.tl.motif_msa(adata)

# Visualization
vp.anno.pl.waterfall(adata, colormap="rainbow", deduplicate=True, row_annotation="haplotype")
vp.anno.pl.haplotype_distance_heatmap(adata)
```

---

## Documentation & Tutorials

Full guides, interactive reports, parameter recommendations, and reproducible walkthroughs are hosted on [Read the Docs](https://vampire-tr.readthedocs.io/en/latest/):

- [CLI Quickstart & Parameter Guide](https://vampire-tr.readthedocs.io/en/latest/tutorials/basic/cli_workflow.html) — Choose the right subcommand and flags for STRs, VNTRs, and satellites.
- [Population VNTR Analysis (*WDR7*)](https://vampire-tr.readthedocs.io/en/latest/tutorials/basic/wdr7_analysis.html) — End-to-end population variation, PCA, motif MSA, and haplotype clustering across HPRC haplotypes.
- [Centromere & Satellite Analysis (T2T-CHM13 chr1)](https://vampire-tr.readthedocs.io/en/latest/tutorials/basic/cen1_analysis.html) — Multi-track visualization of HORs, identity heatmaps, and epigenetic tracks.
- [CLI Reference](https://vampire-tr.readthedocs.io/en/latest/cli/index.html) & [Python API Reference](https://vampire-tr.readthedocs.io/en/latest/api/index.html)

---

## Citing VAMPIRE

If you use VAMPIRE in your research, please cite our preprint:

> Yang, Z., Zhang, S., Logsdon, G. A., & Mao, Y. (2025). **VAMPIRE: Analyzing variation and motif pattern in tandem repeats.** *bioRxiv*. https://doi.org/10.1101/2025.06.15.659631

```bibtex
@article{yang2025vampire,
  author  = {Yang, Zikun and Zhang, Shilong and Logsdon, Glennis A. and Mao, Yafei},
  title   = {VAMPIRE: Analyzing variation and motif pattern in tandem repeats},
  year    = {2025},
  doi     = {10.1101/2025.06.15.659631},
  url     = {https://www.biorxiv.org/content/10.1101/2025.06.15.659631v1},
  journal = {bioRxiv}
}
```

By default, `vampire anno` also leverages the built-in `base` reference motif set (human α-satellite monomers and *Pan* pCht/StSat) curated from:

> Altemose, N., Logsdon, G. A., Bzikadze, A. V., *et al.* (2022). Complete genomic and epigenetic maps of human centromeres. *Science*, 376(6588), eabl4178. https://doi.org/10.1126/science.abl4178

---

## Getting Help & Contributing

- **Questions & Bug Reports:** Open an issue on the [GitHub Issues page](https://github.com/Zikun-Yang/VAMPIRE/issues).
- **Contributions:** Pull requests are welcome—see the [Contributing Guide](https://vampire-tr.readthedocs.io/en/latest/contributing/index.html).
- **License:** Distributed under the [MIT License](https://github.com/Zikun-Yang/VAMPIRE/blob/main/LICENSE).
