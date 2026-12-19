# CLI Quickstart & Parameter Guide

This hands-on guide helps you pick the right VAMPIRE command and tune only the parameters that matter for your biological task. For exhaustive flag tables, see the [CLI Reference](../../cli/index.md).

---

## 1. Which Command Should I Use?

| Your Goal | Command | Typical Input | Key Outputs |
|---|---|---|---|
| **Discover all TR loci** across a genome assembly or long contigs | `vampire scan` | Assembly FASTA (`.fa` / `.fa.gz`) | `<prefix>.tsv`, `<prefix>.bed` + `.as` (with `--format bed`), HTML report |
| **Decompose one TR locus** into motifs across a population of samples | `vampire anno` | Multi-sample TR locus FASTA without flanking sequences (`.fa` / `.fa.gz`) | `<prefix>.h5ad`, `annotation/concise/motif/distance.tsv`, HTML report |
| **Compute self-identity heatmap** (StainedGlass-style) along a satellite array | `vampire identity` | `<anno_prefix>` | `<output>_<seq>.bed` (for `vp.anno.pl.tracksplot`) |
| **Simulate ground-truth TR datasets** for method testing or benchmarking | `vampire generator` | CLI parameters (no input file) | Simulated FASTA + truth tables |
| *(Optional)* **Check & curate** `anno` motif calls (rarely needed) | `vampire evaluate` → `vampire refine` | `<anno_prefix>` (+ `actions.tsv`) | Distance heatmaps (PDF), refined `.tsv` & `.h5ad` |

---

## 2. Task 1 — Genome-Wide TR Discovery (`vampire scan`)

Start with the default Rust engine and 8 threads (both `.fa` and `.fa.gz` work out of the box):

```bash
vampire scan -t 8 genome.fa.gz results/genome_tr
```

### How to Choose Parameters for Your Task

- **Viewing in IGV / UCSC Genome Browser (recommended for assemblies):**
  Add `--format bed` to export a color-coded BED12+1 track (`<prefix>.bed`) plus an AutoSql schema (`<prefix>.as`) ready for `bedToBigBed`:
  ```bash
  vampire scan -t 8 --format bed genome.fa.gz results/genome_tr
  ```
- **Have an NVIDIA GPU?**
  Add `--gpu` to accelerate seeding and cyclic DP alignment (automatically falls back to CPU if unavailable; use `--gpu-strict` on GPU cluster jobs if you want to fail fast instead of falling back):
  ```bash
  vampire scan -t 8 --gpu --format bed genome.fa.gz results/genome_tr
  ```
- **Only interested in STRs / VNTRs vs. large satellites & HORs?**
  - Default maximum repeat period is `-p 1000` (1,000 bp, covering STRs through large satellites); raise `-p` (e.g., `-p 3000`) when scanning multi-kb higher-order repeats (HORs).
  - Raise `--min-smoothness` (default `50`), `-s` / `--min-score` (default `50`), or `-c` / `--min-copy` (default `1.5`) to keep only cleaner, higher-confidence arrays; lower `--min-smoothness` (e.g., `35–40`) when hunting for heavily diverged repeats.
- **Fast screening of very large genomes:**
  Add `--skip-cigar` when you only need coordinates, periods, copy numbers, and motifs without base-level CIGAR strings.
- **Only need primary non-overlapping calls (default):**
  `--secondary 1.0` reports clean primary hits; lower it (e.g., `--secondary 0.8`) only if you want overlapping secondary repeat periodicities (such as monomers nested inside a higher-order repeat).

---

## 3. Task 2 — Population Motif Decomposition at One Locus (`vampire anno`)

Extract your target TR locus **without flanking non-repetitive sequences** across samples into a multi-FASTA file (one sequence per haplotype/sample) and run:

```bash
vampire anno -t 8 locus_samples.fa.gz results/locus_anno
```

By default, VAMPIRE automatically estimates the optimal k-mer size and motif length bounds from your input sequences, builds the De Bruijn graph, annotates every sample, and produces both `<prefix>.h5ad` and an interactive HTML summary.

### How to Choose Parameters for Your Task

- **Want exact observed copy sequences (e.g., studying rare single-bp motif variants in a VNTR)?**
  Add `--use-raw` to keep every observed sequence variant as its own motif without consensus compression (writes `<prefix>_raw.*` files alongside the standard `<prefix>.*` outputs):
  ```bash
  vampire anno -t 8 --use-raw locus_samples.fa.gz results/locus_anno
  ```
  *Tip:* For clean high-level haplotype structure on noisy or complex satellites, stick with the default polished mode first; switch to `--use-raw` when fine-grained SNP tracking inside motifs matters.
- **Annotating centromeres or known satellite families?**
  - VAMPIRE ships with a built-in reference motif set (`-m base`, including human α-satellite monomers and *Pan* pCht/StSat).
  - To annotate strictly with your own known motif catalog without *de novo* discovery:
    ```bash
    vampire anno -t 8 --no-denovo -f -m my_motifs.fa locus_samples.fa results/locus_anno
    ```
  - If your locus contains **inverted repeat blocks** (head-to-head / mixed-strand satellite arrays), enable `--reverse`:
    ```bash
    vampire anno -t 8 --reverse locus_samples.fa results/locus_anno
    ```
- **Auto-estimated motif length looks off (e.g., short STRs or very diverged repeats)?**
  Override auto-detection manually with `--no-auto -k <ksize>` and optional length bounds `--lmin` / `--lmax`:
  ```bash
  # Example: short 6-bp STR where default k=9 is longer than the repeat unit
  vampire anno -t 8 --no-auto -k 5 --lmin 4 --lmax 10 str_locus.fa results/str_anno
  ```
- **Large sample cohorts or megabase satellite arrays:**
  Add `--gpu` to speed up pairwise motif distances and alignment kernels.

### Handing Off to Python

Once `vampire anno` finishes, jump straight into downstream analysis and plotting (see [STR/VNTR population tutorial](wdr7_analysis.ipynb)):

```python
import anndata as ad
import vampire as vp

# Fast load directly from the generated .h5ad
adata = ad.read_h5ad("results/locus_anno.h5ad")

# Or load from TSVs (with optional use_raw=True)
adata = vp.anno.pp.read_anno("results/locus_anno.annotation.tsv")
```

---

## 4. Optional — Checking & Curating Motif Calls (`evaluate` → `refine`)

```{note}
**Rarely needed in routine workflows.** `vampire anno` already polishes motifs automatically and produces ready-to-use `.h5ad` outputs. Only use `evaluate` / `refine` when you want to inspect pairwise motif distances or manually merge/delete specific motifs.
```

When decomposing an unusually complex locus *de novo*, you may occasionally see two nearly identical motifs that should be merged, or a rare noisy motif that should be dropped.

**Step 1 — Inspect motif quality with `evaluate`:**

```bash
vampire evaluate -t 8 -s results/locus_anno results/locus_eval
```

Open `results/locus_eval_normalized_merged.pdf` (and `*_separate.pdf` if your locus has both `+` and `-` strands):
- **Small off-diagonal distances** between two motifs indicate candidates to `MERGE` or `REPLACE`.
- **High self-distance** on a low-copy motif indicates a noisy motif to `DELETE`.

**Step 2 — Write a tiny 2-column TSV (`actions.tsv`):**

```text
1,0	REPLACE
4	DELETE
2,3	MERGE
```

**Step 3 — Apply curation with `refine`:**

```bash
vampire refine -t 8 -o results/locus_refined results/locus_anno actions.tsv
```

VAMPIRE re-annotates affected copies, re-numbers motif IDs contiguously (`0..n-1`), and writes a fresh `results/locus_refined.h5ad` ready for plotting.

---

## 5. Task 3 — Self-Identity Heatmaps & Synthetic Benchmarks

### Self-Identity Heatmap (`vampire identity`)

To visualize internal repeat similarity and inversions across a satellite array (as shown in the [Centromere visualization tutorial](cen1_analysis.ipynb)):

```bash
# Forward self-identity in 100-motif windows
vampire identity -t 8 -w 100 results/cen_anno results/cen_id

# Strand-invariant identity (max of forward vs forward and RC vs forward)
vampire identity -t 8 -w 100 --mode invert results/cen_anno results/cen_id_inv
```

*Tuning `-w`:* Use smaller windows (`20–50`) for shorter VNTRs (tens of kb) and larger windows (`100–200`) for multi-megabase centromeres.

### Synthetic Benchmarks (`vampire generator`)

Need a quick ground-truth dataset with known motifs, mutation rates, and population structure?

```bash
# 20 samples of a 3-motif HOR array with 2% substitutions, 0.5% indels, and 200-bp flanks
vampire generator \
  -m ACGTACGTACGT ACGTACGTCCGT ACGTACGGACGT \
  -c 30 --mode hor -n 20 --copy-sd 5 \
  --sub-rate 0.02 --ins-rate 0.0025 --del-rate 0.0025 \
  --flank-left 200 --flank-right 200 --seed 42 \
  -p results/sim_hor
```

See the [`generator` CLI reference](../../cli/generator.md) for all 5 layout modes (`block`, `ordered`, `interleaved`, `hor`, `pattern`).
