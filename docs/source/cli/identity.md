# identity

Calculate pairwise sequence identity across tandem repeat arrays from a `vampire anno` run.

This subcommand slices each annotated sequence in `<prefix>.annotation.tsv` into consecutive motif-level windows and computes all-vs-all window sequence identity (similar to StainedGlass-style self-identity heatmaps). The resulting 0-based half-open paired-interval BED files can be loaded directly into `vp.anno.pl.tracksplot()` for triangle heatmap visualization.

## Usage

```bash
vampire identity [options] <anno_prefix> <output_prefix>
```

### Best Practice

```bash
# Centromeres / large satellites: 100-motif windows, strand-invariant (--mode invert) for inverted HOR blocks
vampire identity -t 8 -w 100 --mode invert results/cen_anno results/cen_identity

# Shorter VNTRs (tens of kb): lower -w (e.g., 10–30) and optionally include indels (--min-indel 1)
vampire identity -t 8 -w 20 --min-indel 1 results/vntr_anno results/vntr_identity
```

## Examples

```bash
# Compute window-by-window identity with default 100-motif windows
vampire identity results/locus_anno results/locus_identity

# Use 200-motif windows, 8 threads, and count small indels (1–2 bp) as events
vampire identity -t 8 -w 200 --min-indel 1 --max-indel 2 results/locus_anno results/locus_identity

# Compare inverted (reverse-complement) repeat orientation
vampire identity --mode invert results/locus_anno results/locus_identity_inv
```

## Arguments

| Argument | Description |
|----------|-------------|
| `prefix` | Input prefix of a `vampire anno` run (expects `<prefix>.annotation.tsv`) |
| `output` | Output prefix; writes one BED file per annotated sequence (`<output>_<seq>.bed`) |

## Options

### General Options

| Option | Default | Description |
|--------|---------|-------------|
| `-t, --thread, --threads` | `8` | Number of worker processes |
| `-j, --job` | `None` | Custom temporary job directory (default: auto-cleaned workspace in `$TMPDIR`; refuses existing non-empty directories) |
| `--debug` | `False` | Enable verbose DEBUG logs and retain the job workspace (`$TMPDIR/vampire_<run_id>` or `-j/--job`) on exit |

### Identity Options

| Option | Default | Description |
|--------|---------|-------------|
| `-w, --window-size` | `100` | Window size in number of motif copies |
| `--mode` | `raw` | Comparison mode: `raw` (strictly forward vs. forward genomic sequence) or `invert` (strand-invariant max of forward and reverse-complement at true genomic coordinates) |
| `--min-indel` | `0` | Minimum indel length counted as an event in `perID_by_events` (`0` with `--max-indel 0` disables counting indels) |
| `--max-indel` | `0` | Maximum indel length counted as an event (`-1` = unlimited; defaults to `0` when `--min-indel 0`, or `-1` when `--min-indel > 0`) |

## Output Files

For each annotated sequence `<seq>` in `<prefix>.annotation.tsv`, VAMPIRE writes a tab-separated 0-based half-open paired-interval BED file:

- `<output>_<seq>.bed` — Columns: `#query_name`, `query_start`, `query_end`, `reference_name`, `reference_start`, `reference_end`, `perID_by_events`. To load into `vp.anno.pl.tracksplot()`, pass a 7-column `polars` schema (or bgzip + tabix-index for `vp.anno.pp.read_indexed_bed()`, see the [Centromere visualization tutorial](../tutorials/basic/cen1_analysis.ipynb)).
