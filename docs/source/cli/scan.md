# scan

Scan and annotate tandem repeats (TRs) across a genome or long sequences.

`vampire scan` uses an in-memory Rust engine (with optional CUDA GPU acceleration) to detect TR regions by multi-scale k-mer periodicity and annotate each locus by cyclic dynamic programming, producing full repeat boundaries, consensus motifs, copy numbers, and CIGAR alignments.

## Usage

```bash
vampire scan [options] <input.fa> <output_prefix>
```

### Best Practice

```bash
# Recommended for most genome assemblies (BED12+1 track + HTML report; supports .fa and .fa.gz)
vampire scan -t 16 --format bed genome.fa.gz results/genome_scan

# On an NVIDIA GPU node, add --gpu for ~5–10x faster whole-genome scanning
vampire scan -t 16 --gpu --format bed genome.fa.gz results/genome_scan
```

## Examples

```bash
# Basic scan with 8 threads (supports plain .fa or gzipped .fa.gz)
vampire scan -t 8 genome.fa genome_scan
vampire scan -t 8 genome.fa.gz genome_scan

# Scan with CUDA GPU acceleration (fails if CUDA is unavailable when --gpu-strict is set)
vampire scan --gpu --gpu-strict -t 16 genome.fa genome_scan

# Scan with custom alignment scoring parameters
vampire scan --match-score 2 --mismatch-penalty 4 --gap-open-penalty 7 --gap-extend-penalty 4 -s 40 genome.fa genome_scan

# Output BED12+1 format + AutoSql schema for genome browsers / BigBed
vampire scan --format bed genome.fa genome_scan
bedToBigBed -type=bed12+1 -as=genome_scan.as genome_scan.bed chrom.sizes genome_scan.bb

# Output secondary motifs when alignment score reaches 80% of the primary motif
vampire scan --secondary 0.8 genome.fa genome_scan
```

## Example run

Below is a real run on human reference genome T2T-CHM13v2.0:

Command:

```bash
vampire scan T2T-CHM13v2.0.fa T2T-CHM13v2.0_tr_scan
```

### Discovered TR `T2T-CHM13v2.0_tr_scan.tsv`

The output format basically follows the TRF output specification, using 1-based, fully closed intervals for all coordinates

| chrom | start |  end | period | copyNumber | consensusSize | percentMatches | percentIndels | score |   A |   C |   G |   T | entropy | motif  | sequence                                                                                                                                                                                                                                                                                                                                                                                                                      | cigar                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                   |
| ----- | ----: | ---: | -----: | ---------: | ------------: | -------------: | ------------: | ----: | --: | --: | --: | --: | ------: | ------ | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| chr1  |     2 | 2705 |      6 |      447.8 |             6 |             96 |             1 |  4547 |  31 |  52 |   1 |  16 |    1.52 | ACCCTA | ACCCTAAACCCTAACCCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCCTAAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTAACCCTA | 6=/1=1I5=/4=1I2=/6=/6=/6=/6=/6=/4=1I2=/1=1I5=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/4=1I2=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/4=1D1=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/4=3I2=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/1=2D1=1D1=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/6=/5=1I1=/6=/6=/6=/6=/6=/6=/1D5=/6=/6=/6=/6=/6=/6=/6=/5=1I1=/5=1I1=/6=/6=/6=/6=/6=/6=/1X5=/1X5=/1X5=/1X5=/1X5=/6=/1X3=1D1=/3=1I1=1D1=/3=1I1=1D1=/3=1I1=1D1=/3=1I1=1D1=/3=1I1=1D1=/3=1I1=1D1=/6=/6=/6=/6=/6=/6=/4=1D1=/6=/6=/6=/6=/6=/6=/6=/4=2I2=/6=/6=/6=/6=/4=1X1=/4=1X1=/4=1X1=/4=1X1=/4=1X1=/4=1X1=/4=1X1=/4=1X1=/4=1X1=/5=1I1=/6=/6=/6=/6=/6=/6=/6=/5=1I1=/6=/6=/6=/6=/6=/6=/5=1I1=/6=/6=/6=/6=/6=/6=/1D5=/6=/6=/6=/6=/6=/6=/1=1I5=/6=/6=/6=/6=/6=/6=/6=/6=/5=1I1=/6=/6=/6=/4=1D1X/5=1X/5=1X/5=1X/5=1X/5=1X/1I5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/6=/5=1X/6=/6=/6=/6=/6=/4=1D1=/4=1D1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/5=1X/6=/2=1X3=/6=/4=1I2=/6=/6=/6=/6=/6=/4=1I2=/6=/4=1I2=/1=1I5=/6=/6=/6=/6=/6=/6=/6=/1D5=/6=/6=/6=/6=/6=/6=/4=1I2=/6=/4=1I2=/6=/6=/6=/6=/6=/4=1I2=/6=/6=/6=/6=/6=/6=/4=1I2=/6=/4=1I2=/6=/6=/6=/6=/6=/4=1I2=/6=/6=/6=/6=/6=/6=/5= |
| ...   |   ... |  ... |    ... |        ... |           ... |            ... |           ... |   ... | ... | ... | ... | ... |     ... | ...    | ...                                                                                                                                                                                                                                                                                                                                                                                                                           | ...                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                     |



### Web summary `T2T-CHM13v2.0_tr_scan.web_summary.html`

This interactive HTML report contains three tabs: `Summary`, `Distribution` and `Motif`.

The `Summary` tab provides an overview of the tandem repeat (TR) scanning run, including the executed command, parameter settings, and key statistics. The "Smoothness Score" panel visualizes the distribution of k-mer smoothness scores across different k-mer sizes, indicating the proportion of genomic regions passing the periodicity threshold. The "Called Tandem Repeats" section reports the number of raw, polished, and final TR calls after successive filtering stages.

![scan summary tab](../_static/img/cli/scan_web_summary_p1.png)

The `Distribution` tab displays the genomic landscape of detected tandem repeats across all chromosomes. The interactive ideogram shows TR density as a fraction of each chromosome (TR fraction), with red bars indicating repeat-rich regions, such as centromere regions. Users can toggle between different metrics (e.g., TR fraction, median TR length, median motif length) to explore chromosome-specific TR distribution patterns.

![scan distribution tab](../_static/img/cli/scan_web_summary_p2.png)

The `Motif` tab presents detailed characterization of the detected repeat motifs. Includes histograms of TR length/period and sequence entropy, bubble charts of enriched canonical motifs ranked by TR number or total copy number, and a sortable table of the largest tandem repeats by copy number.

![scan motif tab](../_static/img/cli/scan_web_summary_p3.png)

## Arguments

| Argument | Description |
|----------|-------------|
| `input` | Input FASTA file to scan for tandem repeats (supports plain FASTA and gzipped `.fa.gz`) |
| `prefix` | Output prefix for all result files |

## Options

### General Options

| Option | Default | Description |
|--------|---------|-------------|
| `-t, --thread, --threads` | `8` | Number of CPU threads (`>= 1`) |
| `--debug` | `False` | Enable verbose DEBUG logs and retain the `$TMPDIR/vampire_<run_id>` workspace on exit instead of auto-cleaning it |
| `--seq-win-size` | `5000000` | Window size for scanning (bp) |
| `--seq-ovlp-size` | `100000` | Overlap between consecutive scanning windows (bp) |
| `-j, --job` | `None` | Temporary job directory (defaults to a unique `$TMPDIR/vampire_<run_id>` directory that auto-cleans on exit/error; pass `--debug` to keep it for inspection) |

### GPU Options

| Option | Default | Description |
|--------|---------|-------------|
| `--gpu` | `False` | Use CUDA GPU acceleration when available |
| `--gpu-strict` | `False` | Fail instead of falling back to CPU when `--gpu` is set and CUDA is unavailable |

### Candidate Finding Options

| Option | Default | Description |
|--------|---------|-------------|
| `--ksize` | `17,13,9,5,3` | Comma-separated k-mer sizes. Larger `k` extends unambiguous detection for longer periods; smaller `k` improves sensitivity for short or diverged arrays. |
| `--min-smoothness` | `50` | Minimum smoothness score to call a candidate region |

### Alignment Options

| Option | Default | Description |
|--------|---------|-------------|
| `--match-score` | `2` | Match score for alignment |
| `--mismatch-penalty` | `7` | Mismatch penalty for alignment |
| `--gap-open-penalty` | `7` | Gap open penalty for alignment |
| `--gap-extend-penalty` | `7` | Gap extend penalty for alignment |

### Output Options

| Option | Default | Description |
|--------|---------|-------------|
| `-p, --max-period` | `1000` | Maximum repeat period (motif length) to report (`>= 1`) |
| `-s, --min-score` | `50` | Minimum alignment score to report (`>= 0`) |
| `-c, --min-copy` | `1.5` | Minimum copy number to report (`>= 1.0`) |
| `--secondary` | `1.0` | Minimum secondary hit score relative to the overlapping primary hit (`0.0–1.0`). Set to `1.0` to report only non-redundant primary hits. |
| `--format` | `trf` | Output schema (`brief`, `trf`, or `bed`). With `bed`, also writes `<prefix>.bed` and `<prefix>.as`. |
| `--skip-cigar` | `False` | Output `.` instead of CIGAR strings and skip CIGAR-level merging |
| `--skip-report` | `False` | Skip HTML report generation |

## Output Files

Results are written with the provided `<prefix>`:

- **`<prefix>.tsv`** — Main annotation table (columns depend on `--format`):
  - `trf` (default, 17 columns, 1-based closed coordinates): `chrom`, `start`, `end`, `period`, `copyNumber`, `consensusSize`, `percentMatches`, `percentIndels`, `score`, `A`, `C`, `G`, `T`, `entropy`, `motif`, `sequence`, `cigar`
  - `brief` (7 columns, 1-based closed coordinates): `chrom`, `start`, `end`, `period`, `copyNumber`, `score`, `motif`
  - `bed` (24 columns, 0-based `start` / 1-based `end`): BED12 columns (`chrom`, `start`, `end`, `motif`, `pseudoScore`, `strand`, `thickStart`, `thickEnd`, `itemRgb`, `blockCount`, `blockSizes`, `blockStarts`) followed by `period`, `copyNumber`, `percentMatches`, `percentIndels`, `score`, `A`, `C`, `G`, `T`, `entropy`, `sequence`, `cigar`
- **`<prefix>.bed`** *(when `--format bed`)* — Headerless BED12+1 track sorted-ready for genome browsers: column 4 stores a compact label (`motif_summary|periodbp|copyNumber`), column 9 stores a batch-independent, direction-sensitive RGB color derived from the motif sequence (column 6 `strand` is `.`), and column 13 stores the full untruncated `motif`.
- **`<prefix>.as`** *(when `--format bed`)* — UCSC AutoSql schema describing the BED12+1 format for BigBed conversion (`bedToBigBed -type=bed12+1 -as=<prefix>.as`).
- **`<prefix>.web_summary.html`** — Interactive HTML report (omitted when `--skip-report` is set or no repeats are detected).
- **`<prefix>.log`** — Run log.
