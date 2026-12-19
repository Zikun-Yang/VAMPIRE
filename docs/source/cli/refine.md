# refine

Refine a `vampire anno` motif annotation using a tab-separated action file.

This subcommand loads a `vampire anno` result set (`<prefix>.annotation.tsv`, `<prefix>.motif.tsv`, and `<prefix>.distance.tsv`), applies user-specified motif curation rules (`MERGE`, `DELETE`, or `REPLACE`), re-indexes motif IDs contiguously (`0..n-1`), and writes an updated annotation set ready for downstream `vp.anno` analysis.

## Usage

```bash
vampire refine [options] <anno_prefix> <actions.tsv>
```

### Best Practice

```bash
# Optional: manually merge/replace/delete motifs after inspecting evaluate heatmaps (rarely needed in routine runs)
vampire refine -t 8 -o results/locus_refined results/locus_anno actions.tsv
```

## Examples

```bash
# Apply motif curation rules and write to results/locus_anno.revised.*
vampire refine results/locus_anno actions.tsv

# Custom output prefix, 8 threads, and stricter similarity threshold
vampire refine -t 8 --annotation-min-similarity 0.7 \
    -o results/locus_refined results/locus_anno actions.tsv
```

## Action File Format (`actions.tsv`)

The action file is a **headerless, 2-column tab-separated file** (`<target>\t<ACTION>`). Motif IDs refer to `id` in `<prefix>.motif.tsv` and may optionally carry a strand suffix (`+` or `-`):

```text
1,0	REPLACE
2+	DELETE
3,4	MERGE
```

| Action | Syntax | Behavior |
|--------|--------|----------|
| `REPLACE` | `<src_id>,<dst_id>\tREPLACE` | Reassign copies of `<src_id>` to `<dst_id>` when alignment similarity meets `--annotation-min-similarity` |
| `DELETE` | `<id>[+|-]\tDELETE` | Remove motif `<id>` (optionally restricted to `+` or `-` strand) and re-annotate affected copies against remaining motifs |
| `MERGE` | `<id1>,<id2>[,...]\tMERGE` | Reassign copies across the listed motifs to the existing source motif with the lowest total edit distance |

## Arguments

| Argument | Description |
|----------|-------------|
| `prefix` | Input prefix of a `vampire anno` run (`<prefix>.annotation.tsv`, `<prefix>.motif.tsv`, and `<prefix>.distance.tsv`) |
| `action` | Path to the 2-column TSV action file (`actions.tsv`) |

## Options

### General Options

| Option | Default | Description |
|--------|---------|-------------|
| `-t, --thread, --threads` | `8` | Number of worker processes |
| `-j, --job` | `None` | Custom temporary job directory (default: auto-cleaned workspace in `$TMPDIR`; refuses existing non-empty directories) |
| `--debug` | `False` | Enable verbose DEBUG logs and retain the job workspace (`$TMPDIR/vampire_<run_id>` or `-j/--job`) on exit |

### Refinement & Output Options

| Option | Default | Description |
|--------|---------|-------------|
| `-o, --out` | `<prefix>.revised` | Output prefix for refined files |
| `--annotation-min-similarity` | `0.6` | Minimum motif similarity (`0.0–1.0`) required when reassigning copies |
| `--skip-h5ad` | `False` | Skip regenerating `<out>.h5ad` |

## Output Files

Results are written with the output prefix (`-o`, default `<prefix>.revised`):

- `<out>.annotation.tsv` — Refined per-segment annotation table (preserves existing unannotated `.` rows and marks rejected copies as `.` `{len}N` gaps so exact FASTA coordinates and sequences remain intact)
- `<out>.concise.tsv` — Rebuilt per-sample locus summary
- `<out>.motif.tsv` — Re-indexed motif catalog (`id` numbered contiguously `0..n-1`)
- `<out>.distance.tsv` — Recomputed canonical (`target <= query`) pairwise cyclic motif distance table
- `<out>.h5ad` — Updated AnnData object (unless `--skip-h5ad` is set)
