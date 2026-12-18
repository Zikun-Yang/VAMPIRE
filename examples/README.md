# VAMPIRE Quickstart Examples

Lightweight, real human datasets for testing **VAMPIRE** end-to-end in a few seconds.

## Included Datasets

| File | Size | Description |
| --- | --- | --- |
| `chm13_chr18_wdr7_100kb.fa.gz` | ~30 KB | Real 100 kb segment from T2T-CHM13v2.0 (`chr18:57,177,001–57,277,000`) spanning the 69 bp *WDR7* intronic VNTR and flanking STRs/VNTRs. Demonstrates native gzipped FASTA streaming in `vampire scan`. |
| `wdr7_hprc.fa` | ~122 KB | Real 95-haplotype HPRC population sequences of the *WDR7* 69 bp VNTR locus for `vampire anno`. |

## Run the Quickstart Script

```bash
bash examples/quickstart.sh
```

You can override the thread count via `THREADS=8 bash examples/quickstart.sh`. All outputs are written to `examples/output/` (git-ignored):

1. **`vampire scan --format bed`** → `chm13_wdr7_scan.tsv`, `chm13_wdr7_scan.bed` (BED12+1 with cyclic k-mer motif RGB colors), `chm13_wdr7_scan.as`, and `chm13_wdr7_scan.web_summary.html`.
2. **`vampire anno --use-raw`** → motif catalog (`*.motif.tsv`), per-copy & concise annotations, AnnData matrix (`wdr7_hprc_anno_raw.h5ad`), and interactive waterfall report (`wdr7_hprc_anno_raw.web_summary.html`).
3. **`vampire generator`** → simulated 10-haplotype higher-order repeat (HOR) FASTA with exact ground-truth coordinates and CIGARs (`sim_hor.fa`, `sim_hor.anno.tsv`, `sim_hor.bed`).
