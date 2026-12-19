# anno

Annotate a single tandem repeat (TR) locus across a population with motif decomposition and variation analysis.

This subcommand runs on VAMPIRE's native Rust/Rayon engine (with optional CUDA GPU acceleration via `--gpu`) and accepts plain FASTA or gzip-compressed `.fa.gz` files containing one or more sequences of a single TR locus (e.g., an STR, VNTR, centromere, or satellite array):

1. **Decomposition** — Builds a De Bruijn graph from k-mers to discover the underlying motif set, either de novo or using a reference motif database.
2. **Annotation** — Aligns the sequence against the discovered motifs to produce a motif-level annotation (position, copy number, orientation).
3. **Report generation** — Produces tabular outputs and an interactive HTML report summarizing motif composition and variation.
4. **h5ad file generation** - Produces h5ad file for downstream analysis.

## Usage

```bash
vampire anno [options] <input.fa|input.fa.gz> <output_prefix>
```

### Best Practice

```bash
# Standard locus annotation across samples (input should be TR locus sequences without flanking DNA)
vampire anno -t 16 locus_samples.fa.gz results/locus_anno

# Track fine-grained single-bp motif variants (--use-raw), or include inverted repeat blocks (--reverse)
vampire anno -t 16 --use-raw locus_samples.fa.gz results/locus_anno
vampire anno -t 16 --reverse satellite_samples.fa.gz results/sat_anno
```

## Examples

```bash
# Auto-detect parameters (default)
vampire anno input.fa output/prefix

# Preserve every observed motif sequence without polishing/compression
vampire anno --use-raw input.fa output/prefix

# Enable CUDA GPU acceleration with 8 CPU threads
vampire anno -t 8 --gpu input.fa.gz output/prefix

# Manually set k-mer size
vampire anno --no-auto -k 13 input.fa output/prefix

# Use a custom reference motif FASTA
vampire anno -m /path/to/motifs.fa input.fa output/prefix

# Disable de novo motif finding; annotate using only a custom reference motif set
vampire anno --no-denovo -f -m /path/to/motifs.fa input.fa output/prefix

# Align motifs on the reverse strand as well (useful for long satellite sequences)
vampire anno --reverse input.fa output/prefix
```

## Example run

Below is a real run on a 30 bp VNTR (`chr1:152,046,914-152,048,075`) in the gene *IVL* across 321 samples:

```
>T2T-CHM13
TGGAGCTCCCAGAGCAGCAGGAGGGGCACCTGAAGCACCTAGAGCAGCAGGAGGGACAGCTGAAGCACCCGGAGCAGCAGGAGGGGCAGCTGGAGCTCCCAGAGCAGCAGGAGGGGCAGCTGGAGCTCCCAGAGCAGCAGGAGGGGCAGCTGGAGCTCCCAGAGCAGCAGGAGGGGCAGCTGGAGCTCCCAGAGCAGCAGGAGGGGCAGCTGGAGCTCCCACAGCAGCAGGAGGGGCAGCTGGAGCTCTCTGAGCAGCAGGAGGGGCAGCTGGAGCTCTCTGAGCAGCAGGAGGGGCAGCTGGAGCTCTCTGAGCAGCAGGAGGGACAGCTGAAGCACCTGGAGCACCAGGAGGGGCAGCTGGAGGTCCCAGAGGAGCAGATGGGGCAGCTGAAGTACCTGGAACAGCAGGAGGGGCAGCTGAAGCACCTGGATCAGCAGGAGAAGCAGCCAGAGCTCCCAGAGCAGCAGATGGGGCAGCTGAAGCACCTGGAGCAGCAGGAGGGGCAGCCTAAGCATCTGGAGCAGCAGGAGGGGCAACTGGAGCAGCTGGAGGAGCAGGAGGGGCAGCTGAAGCACCTGGAGCAGCAGGAGGGGCAGCTGGAGCACCTGGAGCACCAGGAAGGGCAGCTGGGGCTCCCAGAGCAGCAGGTGCTGCAGCTGAAGCAGCTAGAGAAGCAGCAGGGGCAGCCAAAgcacctggaggaggaggaggggcagctGAAGCACCTGGTGCAGCAGGAGGGGCAGCTGAAGCATCTGGTGCAGCAGGAGGGGCAGCTGGAGCAGCAGGAGAGGCAGGTGGAGCACCTGGAGCAGCAGGTGGGGCAGCTGAAGCACCTAGAGGAGCAGGAGGGACAACTGAAGCATCTGGAGCAGCAGCAGGGGCAGTTGGAGGTCCCAGAGCAGCAGGTGGGGCAGCCAAAGAacctggagcaggaggagaagcaaCTGGAGCTCCCAGAGCAGCAAGAGGGCCAGGTGAAGCACCTGGAGAAGCAGGAGGCACAGCTGGAGCTCCCAGAGCAGCAGGTAGGACAGCCAAAGCACCTGGAACAGCAGGAAAAGCACCTAGAGCACCCAGAGCAGCAGGACGGACAACTAAAACATCTGGAGCAGCAGGAGGGGCAGCTGAAGGACCTGGAGCAGCAGAAGGGGCAGCTGGAGCAGCCTG
...
```

Command:

```bash
vampire anno IVL.fa IVL_anno
```

### Discovered motif `IVL_anno.motif.tsv`:

| id | motif                          | copyNumber | label      |
| -: | :----------------------------- | ---------: | :--------- |
|  0 | GGAGCAGCAGGAGGGGCAGCTGAAGCTCCT |     5446.0 | UNKNOWN |
|  1 | AGAGCAGCAGGAGGGGCAGCTGGAGCTCCC |     5269.4 | UNKNOWN |
|  2 | GGTGCAGCAGGAGGGGCAGCTGAAGCATCT |     1296.0 | UNKNOWN |
|  3 | TGAGCAGCAGGAGGGGCAGCTGGAGCTCTC |      835.0 | UNKNOWN |

Motif sequences are phase-locked to the majority forward strand and the consensus 5' starting phase (homologous variants are rotation-aligned to their family leader; `--force` preserves the exact reference motif phase).

### Locus-level summary `IVL_anno.concise.tsv`:

| chrom     | length | start |  end | motif                                                                           |                                                                     orientation | copyNumber | score | cigar                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                  |
| --------- | -----: | ----: | ---: | ------------------------------------------------------------------------------- | ------------------------------------------------------------------------------: | ---------: | ----: | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| T2T-CHM13 |   1173 |     1 | 1173 | 1,0,0,1,1,1,1,1,3,3,3,0,1,0,0,1,0,2,0,0,0,1,0,0,2,1,1,0,0,2,1,0,1,0,1,0,1,2,0,1 | +,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+,+ |       39.4 |  1620 | 28=1X1=/6=1X3=1X14=1X4=/6=1X2=1X20=/30=/30=/30=/30=/11=1X18=/30=/30=/25=1X4=/6=1X9=1X13=/5=1X8=1X5=2X8=/5=2X6=1X16=/6=1X6=1X9=2X5=/2X18=2X8=/6=1X23=/2X10=1X15=1X1=/2=1X3=2X6=1X15=/6=1X23=/2=1X3=1X9=1X5=1X7=/3=1X17=1X1=2X5=/6=2X2=1X3=1X5=1X9=/2X4=1X7=1X2=1X12=/7=1X22=/2=1X3=2X1=2X1=1X17=/3=7D1=2D10=1X5=1X/2=1X3=1X14=1X8=/6=1X3=1X3=1X10=1X2=1X1=/12=1X7=1X8=1X/5=1X15=1X8=/2X3=2X10=1X5=2X3=1X1=/19=1X5=1X3=1X/6=1X7=1X9=2X4=/21=2X2=1X4=/2X4=1X6=1X8=3X3=1X1=/1=1X4=1X15=1X2=1X2=1X1=/1=1X2=1X7=1X17=/5=2X13=1X9=/6=2X2=1X1=18H\| |
| ... | ... | ... | ... | ... | ... | ... | ... | ... |


`copyNumber` is the estimated total copy number of the motif across the locus, and `cigar` concatenates the per-block motif CIGARs (`/` terminates complete or interior copies, where interior missing bases use `D`; `|` terminates sequence-boundary partial copies paired with `H` hard-clip counts; see [CIGAR Convention](#cigar-convention)).

### Segment-level annotation `IVL_anno.annotation.tsv`:

| chrom     | length | start | end | motif | orientation | sequence                       | score | cigar            |
| --------- | -----: | ----: | --: | ----: | :---------: | ------------------------------ | ----: | ---------------- |
| T2T-CHM13 |   1173 |     1 |  30 |     1 |      +      | TGGAGCTCCCAGAGCAGCAGGAGGGGCACC |    54 | 28=1X1=/         |
| T2T-CHM13 |   1173 |    31 |  60 |     0 |      +      | TGAAGCACCTAGAGCAGCAGGAGGGACAGC |    42 | 6=1X3=1X14=1X4=/ |
| T2T-CHM13 |   1173 |    61 |  90 |     0 |      +      | TGAAGCACCCGGAGCAGCAGGAGGGGCAGC |    48 | 6=1X2=1X20=/     |
| T2T-CHM13 |   1173 |    91 | 120 |     1 |      +      | TGGAGCTCCCAGAGCAGCAGGAGGGGCAGC |    60 | 30=/             |
| T2T-CHM13 |   1173 |   121 | 150 |     1 |      +      | TGGAGCTCCCAGAGCAGCAGGAGGGGCAGC |    60 | 30=/             |
| ...       |    ... |   ... | ... |   ... |     ...     | ...                            |   ... | ...              |

Here, the first block contains a 1-bp mismatch (`28=1X1=/`) relative to the canonical motif, demonstrating the sequence 
divergence between the actual sequence and the annotated motif. Add the `--use-raw` parameter to capture every distinct motif sequence.

### Pairwise motif distance `IVL_anno.distance.tsv`:

| target | query | distance | is\_rc |
| -----: | ----: | -------: | :----- |
|      1 |     3 |        2 | false  |
|      0 |     3 |        3 | false  |
|      0 |     2 |        3 | false  |
|      0 |     1 |        3 | false  |
|      2 |     3 |        4 | false  |
|      1 |     2 |        6 | false  |
|      0 |     0 |       10 | true   |
|      3 |     3 |       11 | true   |
|      0 |     1 |       12 | true   |
|      1 |     3 |       13 | true   |
|      0 |     3 |       13 | true   |
|      0 |     2 |       13 | true   |
|      1 |     1 |       13 | true   |
|      2 |     3 |       14 | true   |
|      2 |     2 |       14 | true   |
|      1 |     2 |       15 | true   |

Here stores the pairwise distances between any two motifs on both strands. This will be used in the adata object construction process.

### AnnData object `IVL_anno.h5ad`

This file is one of the core outputs of the VAMPIRE annotation pipeline, storing the processed tandem repeat motif annotation results in AnnData format for downstream Python analysis.

### Web summary `IVL_anno.web_summary.html`

This interactive HTML report presents the annotation results generated by VAMPIRE. It provides an overview of run parameters, copy number distribution, motif statistics, and a waterfall plot across samples.

![anno workflow](../_static/img/cli/anno_web_summary.png) 

### Downstream analysis using `vp.anno`

```python
import vampire as vp

# read_anno() uses *.annotation/concise/motif/distance.tsv to load data

# directly use annotation results
adata = vp.anno.pp.read_anno("IVL_anno.annotation.tsv")

# use raw sequences
# read pre-computed raw sequence annotations (generated with --use-raw)
adata = vp.anno.pp.read_anno("IVL_anno_raw.annotation.tsv")
# compute raw sequences from standard annotation results
adata = vp.anno.pp.read_anno("IVL_anno.annotation.tsv", use_raw = True)
```

> **When to use** `--use-raw` for `vampire anno` **or** `use_raw=True` for `vp.anno.pp.read_anno()`
>
> Use this mode when you need to analyze the actual observed sequences
> instead of the detected, canonicalized motif catalog. This preserves rare variants
> and structural heterogeneity, but increases the number of motifs.
> 
> **Note:** Complex or mixed tandem repeats may yield ambiguous motif alignments
> and unstable phase calling in this mode.

## Arguments

| Argument | Description |
|----------|-------------|
| `input` | Input FASTA or gzip-compressed `.fa.gz` file to annotate |
| `prefix` | Output prefix for all result files |

## Options

### General Options

| Option | Default | Description |
|--------|---------|-------------|
| `-t, --thread, --threads` | `4` | Number of threads |
| `--no-auto` | `False` | Skip automatic estimation of k-mer size and related parameters |
| `--debug` | `False` | Enable verbose DEBUG logs and retain the job workspace (`$TMPDIR/vampire_<run_id>` or `-j/--job`) on exit |
| `--seq-win-size` | `5000` | Parallel window size for annotation (bp) |
| `--seq-ovlp-size` | `1000` | Overlap between consecutive windows (bp) |
| `-j, --job` | `None` | Custom temporary job directory (default: auto-cleaned workspace in `$TMPDIR`; refuses existing non-empty directories) |

### GPU Options

| Option | Default | Description |
|--------|---------|-------------|
| `--gpu` | `False` | Enable CUDA GPU acceleration for motif distance and alignment kernels (automatically falls back to CPU if unavailable) |
| `--gpu-strict` | `False` | Require CUDA GPU execution and abort instead of falling back to CPU when `--gpu` is set and CUDA is unavailable |

### Decomposition Options

| Option | Default | Description |
|--------|---------|-------------|
| `-k, --ksize` | `9` | k-mer size for building the De Bruijn graph |
| `-m, --motif` | `base` | Reference motif set path. Use `base` for the built-in default (FASTA) |
| `-n, --motifnum` | `100` | Maximum number of motifs to discover |
| `--kratio` | `0.00` | Minimum edge weight threshold relative to the top edge weight in the De Bruijn graph |
| `--kmin` | `1` | Minimum absolute edge weight in the De Bruijn graph |
| `--lmin` | `-1` | Minimum motif length (overrides auto-estimation if >0) |
| `--lmax` | `-1` | Maximum motif length (overrides auto-estimation if >0) |
| `--no-denovo` | `False` | Skip de novo motif discovery; annotate using only the reference motif set |

### Annotation Options

| Option | Default | Description |
|--------|---------|-------------|
| `-f, --force` | `False` | Force-add reference motifs into the annotation module |
| `--reverse` | `False` | Align motif on the reverse strand |
| `--annotation-min-similarity` | `0.6` | Minimum motif similarity required for annotation |
| `--finding-min-similarity` | `0.5` | Minimum motif similarity to match a query against the reference motif set |
| `--match-score` | `2` | Match score for alignment |
| `--mismatch-penalty` | `4` | Mismatch penalty for alignment |
| `--gap-open-penalty` | `7` | Gap open penalty for alignment |
| `--gap-extend-penalty` | `4` | Gap extend penalty for alignment |

### Output Options

| Option | Default | Description |
|--------|---------|-------------|
| `--use-raw` | `False` | Output raw motifs based on observed sequences without post-processing |
| `--skip-report` | `False` | Skip HTML report generation |
| `--skip-h5ad` | `False` | Skip h5ad generation |

## Output Files

Results are written with the provided `<prefix>`:

- `<prefix>.annotation.tsv` — Per-segment annotation (motif id, CIGAR, position, sequence)
- `<prefix>.concise.tsv` — Locus-level summary per sample (copy number, motif array, orientation)
- `<prefix>.motif.tsv` — Discovered motif metadata (motif sequence, copy number, label)
- `<prefix>.distance.tsv` — Pairwise motif distance matrix
- `<prefix>.web_summary.html` — Interactive HTML report (unless `--skip-report` is set)
- `<prefix>.h5ad` — Annotated data object for downstream analysis (unless `--skip-h5ad` is set)
- `<prefix>.log` — Run log

If `--use-raw` is set, the following additional files are generated:

- `<prefix>_raw.annotation.tsv` — Raw observed-motif segment table (includes an additional 1-decimal `copyNumber` column alongside the 9 standard columns)
- `<prefix>_raw.concise.tsv`
- `<prefix>_raw.motif.tsv`
- `<prefix>_raw.distance.tsv`
- `<prefix>_raw.h5ad` (unless `--skip-h5ad` is set)
- `<prefix>_raw.web_summary.html` (unless `--skip-report` is set)

> **Note:** If zero motifs are annotated across all input sequences, `.h5ad`, `.web_summary.html`, and `_raw.*` files are omitted.

(cigar-convention)=
### CIGAR Convention

Every row in `annotation.tsv` and `concise.tsv` uses extended CIGAR operators (`=`, `X`, `I`, `D`, `N`, `H`) with explicit copy boundary delimiters:

- `/` — terminates a **complete** or **interior** motif copy (`= + X + D == motif_length`, e.g. `69=/`, `15=1X53=/`, or interior deletions like `12D2=1X3=/`). Interior missing motif bases are always modeled as biological deletions (`D`), never hard-clipped (`H`).
- `|` — terminates a **sequence-boundary partial** motif copy (5' start or 3' end of a sequence cut by the locus/read boundary), paired with `H` hard-clipped counts for the unaligned boundary motif bases (e.g. `1H68=|`, `46=23H|`), incurring zero clip penalty.
- `N` — unannotated gap bases (`motif = "."`, `orientation = "."`, e.g. `4N`).

For every annotated copy, `H + '=' + 'X' + 'D' == motif_length` and `'=' + 'X' + 'I' == len(sequence)`. Because every block is self-delimited (`/` / `|` / `N`), the `concise.tsv` CIGAR is the direct concatenation of per-row CIGARs.
