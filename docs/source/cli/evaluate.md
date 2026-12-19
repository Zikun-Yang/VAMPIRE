# evaluate

Evaluate motif-level annotation quality for a `vampire anno` result set.

This subcommand computes rotation-aware global cyclic edit distances between every complete repeat copy (`sequence` in `<prefix>.annotation.tsv`, automatically excluding unannotated `.` gaps and boundary-truncated partial copies marked with `|` / `H` in CIGAR) and every motif in `<prefix>.motif.tsv`. It outputs distance matrices and heatmaps across four views (`raw` vs. reference-distance-`normalized` distance × `merged` vs. `separate` strand), making it easy to spot over-split motifs, misassigned copies, or strand-specific divergence before running `vampire refine`.

## Usage

```bash
vampire evaluate [options] <anno_prefix> <output_prefix>
```

### Best Practice

```bash
# Optional: inspect pairwise cyclic motif distances with numeric values overlaid (rarely needed in routine runs)
vampire evaluate -t 8 -s results/locus_anno results/locus_eval
```

## Examples

```bash
# Evaluate a vampire anno run using 6 threads
vampire evaluate -t 6 results/locus_anno results/locus_eval

# Overlay exact numeric distances on the heatmaps and cap colormap at the 90th percentile
vampire evaluate -t 8 -p 90 -s results/locus_anno results/locus_eval
```

## Arguments

| Argument | Description |
|----------|-------------|
| `prefix` | Input prefix of a `vampire anno` run (expects `<prefix>.annotation.tsv` and `<prefix>.motif.tsv`) |
| `output` | Output prefix for evaluation tables and PDF heatmaps |

## Options

### General Options

| Option | Default | Description |
|--------|---------|-------------|
| `-t, --thread, --threads` | `6` | Number of worker processes |
| `-j, --job` | `None` | Custom temporary job directory (default: auto-cleaned workspace in `$TMPDIR`; refuses existing non-empty directories) |
| `--debug` | `False` | Enable verbose DEBUG logs and retain the job workspace (`$TMPDIR/vampire_<run_id>` or `-j/--job`) on exit |

### Evaluation & Plotting Options

| Option | Default | Description |
|--------|---------|-------------|
| `-p, --percentage` | `75` | Upper percentile (`0–100`) used as heatmap `vmax` color cap |
| `-s, --show-distance` | `False` | Annotate each heatmap cell with its numeric mean edit distance |

## Output Files

Results are written with the provided `<output>` prefix (8 files total):

- `<output>_raw_merged_distance.tsv` / `<output>_raw_merged.pdf` — Mean global cyclic edit distance (bp), strands merged per motif
- `<output>_raw_separate_distance.tsv` / `<output>_raw_separate.pdf` — Mean global cyclic edit distance (bp), `+` and `-` strands separated
- `<output>_normalized_merged_distance.tsv` / `<output>_normalized_merged.pdf` — Mean signed distance residual (`dist(copy, motif) - dist(assigned_motif, motif)`, bp; negative values highlight copies closer to another motif), strands merged
- `<output>_normalized_separate_distance.tsv` / `<output>_normalized_separate.pdf` — Mean signed distance residual (`dist(copy, motif) - dist(assigned_motif, motif)`, bp), `+` and `-` strands separated
