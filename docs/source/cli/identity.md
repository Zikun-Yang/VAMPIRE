# identity

Calculate pairwise sequence identity across tandem repeat arrays from a `vampire anno` run.

This subcommand slices each annotated sequence in `<prefix>.annotation.tsv` into consecutive motif-level windows and computes all-vs-all window sequence identity (similar to StainedGlass-style self-identity heatmaps). The resulting 0-based half-open paired-interval BED files can be loaded directly into `vp.anno.pl.tracksplot()` for triangle heatmap visualization.

## Usage

```bash
vampire identity [options] <anno_prefix> <output_prefix>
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
| `-j, --job` | `None` | Temporary job directory (default: auto-cleaned workspace in `$TMPDIR`) |
| `--debug` | `False` | Output debug logs and keep local `.vampire/<run_id>` workspace |

### Identity Options

| Option | Default | Description |
|--------|---------|-------------|
| `-w, --window-size` | `100` | Window size in number of motif copies |
| `--mode` | `raw` | Comparison mode: `raw` (forward vs. forward) or `invert` (forward vs. reverse-complement) |
| `--min-indel` | `0` | Minimum indel length counted as an event in `perID_by_events` (`0` disables counting indels) |
| `--max-indel` | `0` | Maximum indel length counted as an event in `perID_by_events` (`0` disables counting indels) |

## Output Files

For each annotated sequence `<seq>` in `<prefix>.annotation.tsv`, VAMPIRE writes a tab-separated 0-based half-open paired-interval BED file:

- `<output>_<seq>.bed` — Columns: `#query_name`, `query_start`, `query_end`, `reference_name`, `reference_start`, `reference_end`, `perID_by_events`. Compatible with `vp.anno.pl.tracksplot()` (see the [Centromere visualization tutorial](../tutorials/basic/cen1_analysis.ipynb)).
