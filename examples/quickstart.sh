#!/usr/bin/env bash
# Quickstart demo for VAMPIRE v0.5.0
# Runs scan (TSV + BED12+1), anno (--use-raw), and generator on lightweight
# real human tandem-repeat datasets and writes outputs to examples/output/.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT_DIR="${SCRIPT_DIR}/output"
THREADS="${THREADS:-4}"

mkdir -p "${OUT_DIR}"

echo "==> [1/3] Running vampire scan on 100 kb T2T-CHM13v2.0 chr18 (WDR7 locus)..."
vampire scan -t "${THREADS}" --format bed \
    "${SCRIPT_DIR}/chm13_chr18_wdr7_100kb.fa.gz" \
    "${OUT_DIR}/chm13_wdr7_scan"

echo "==> [2/3] Running vampire anno (--use-raw) on 95 HPRC WDR7 haplotypes..."
vampire anno -t "${THREADS}" --use-raw \
    "${SCRIPT_DIR}/wdr7_hprc.fa" \
    "${OUT_DIR}/wdr7_hprc_anno"

echo "==> [3/3] Running vampire generator to simulate a 10-haplotype HOR array..."
vampire generator \
    -m AACGTT AACGGT \
    --mode hor -c 40 \
    --sub-rate 0.03 --ins-rate 0.005 --del-rate 0.005 \
    -n 10 -t "${THREADS}" -s 42 \
    -p "${OUT_DIR}/sim_hor"

echo ""
echo "Done! Inspect the generated outputs in: ${OUT_DIR}"
echo "  - Genome scan report & BED12+1 : ${OUT_DIR}/chm13_wdr7_scan.web_summary.html, ${OUT_DIR}/chm13_wdr7_scan.bed"
echo "  - Locus annotation report      : ${OUT_DIR}/wdr7_hprc_anno_raw.web_summary.html"
echo "  - AnnData matrix for Python    : ${OUT_DIR}/wdr7_hprc_anno_raw.h5ad"
echo "  - Simulated TR ground truth    : ${OUT_DIR}/sim_hor.fa, ${OUT_DIR}/sim_hor.anno.tsv"
