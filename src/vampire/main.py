import argparse
import logging
import os
import shutil
import signal
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, List


def _parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",")]


def _add_gpu_options(parser_: argparse.ArgumentParser) -> None:
    """Register the ``--gpu`` and ``--gpu-strict`` CUDA flags shared by scan/anno."""
    gpu_group = parser_.add_argument_group("GPU Options")
    gpu_group.add_argument(
        "--gpu",
        action="store_true",
        default=False,
        help="Use dynamic CUDA acceleration for batched cyclic DP when available [False]",
    )
    gpu_group.add_argument(
        "--gpu-strict",
        dest="gpu_strict",
        action="store_true",
        default=False,
        help="Fail instead of falling back to CPU when CUDA is unavailable [False]",
    )


def _default_job_dir(debug: bool = False) -> str:
    """Return a per-run job directory that cannot collide with a concurrent run.

    Normal runs use the OS temporary directory (``$TMPDIR`` / ``/tmp``) so no
    hidden ``.vampire/`` directory is left in the working tree. Debug runs keep
    ``.vampire/<run_id>`` locally for easier inspection.
    """
    run_id = "{}_{}_{}".format(
        time.strftime("%Y%m%d_%H%M%S"),
        os.getpid(),
        uuid.uuid4().hex[:6],
    )
    if debug:
        return os.path.join(".vampire", run_id)
    return os.path.join(tempfile.gettempdir(), f"vampire_{run_id}")


def _init_gpu_logging(cfg: dict[str, Any], parser: argparse.ArgumentParser) -> None:
    """Lazily probe CUDA ONLY when ``--gpu`` is enabled; enforce ``--gpu-strict``."""
    logger = logging.getLogger(__name__)
    if not cfg.get("gpu", False):
        if cfg.get("gpu_strict", False):
            logger.warning("--gpu-strict has no effect unless --gpu is also specified.")
        return

    from vampire._core import cuda_info

    info = cuda_info()
    if info.get("available") == "true":
        logger.info(
            "CUDA GPU active: %s (CC %s, driver %s, VRAM %s/%s MB, mode=%s)",
            info.get("name", "NVIDIA GPU"),
            info.get("compute_capability", "?"),
            info.get("driver_version", "?"),
            info.get("free_vram_mb", "?"),
            info.get("total_vram_mb", "?"),
            info.get("compiler_mode", "?"),
        )
        return

    err = info.get("error", "unknown CUDA error")
    if cfg.get("gpu_strict", False):
        logger.error("CUDA unavailable under --gpu-strict: %s", err)
        parser.exit(1, f"ERROR: CUDA acceleration requested with --gpu-strict but unavailable: {err}\n")
    logger.warning("--gpu requested but CUDA is unavailable (%s); falling back to CPU.", err)

def main():
    parser = argparse.ArgumentParser(
        prog="vampire",
        description="🧛 VAMPIRE: Comprehensive tool for annotating the motif variation and complex patterns in tandem repeats."
    )

    subparsers = parser.add_subparsers(title="subcommands", dest="command")
    subparsers.required = True

    # ------------------------------------------------------------
    # scan
    # ------------------------------------------------------------
    parser_scan = subparsers.add_parser("scan",
                                        description="VAMPIRE scan\n"
                                                    "Usage: vampire scan [options] <input.fa> <output_prefix>\n"
                                                    "For example: vampire scan <input.fa> <output_prefix>\n",
                                        formatter_class=argparse.RawTextHelpFormatter,
                                        help="Scan and annotate tandem repeats on genome")
    # I/O Options
    file_group = parser_scan.add_argument_group("I/O Options")
    file_group.add_argument("input", type=str, help="Input FASTA file to scan TRs")
    file_group.add_argument("prefix", type=str, help="Output prefix")

    # General Options
    general_group = parser_scan.add_argument_group("General Options")
    general_group.add_argument("-t", "--thread", "--threads", dest="threads", type=int, default=8, help="Number of threads [8]")
    general_group.add_argument("--debug", action="store_true", help="Output debug info and keep temporary files [False]")
    general_group.add_argument("--seq-win-size", dest="seq_win_size", type=int, default=5000000, help="Window sequence size for scanning [5000000]")
    general_group.add_argument("--seq-ovlp-size", dest="seq_ovlp_size", type=int, default=100000, help="Overlap sequence size between windows [100000]")
    general_group.add_argument("-j", "--job", type=str, default=None, help="Job directory for temporary files [None]")

    _add_gpu_options(parser_scan)

    # Candidate Finding Options
    candidate_group = parser_scan.add_argument_group("Candidate Finding Options")
    candidate_group.add_argument("--ksize", type=_parse_int_list, default=[17, 13, 9, 5, 3], help="List of k-mer sizes for detect, e.g. --ksize 17,13,9,5,3 [17, 13, 9, 5, 3]")
    candidate_group.add_argument("--min-smoothness", type=int, default=50, help="Minimum smoothness score to call candidates [50]")

    # Alignment Options
    alignment_group = parser_scan.add_argument_group("Alignment Options")
    alignment_group.add_argument("--match-score", type=int, default=2, help="Match score for alignment [2]")
    alignment_group.add_argument("--mismatch-penalty", type=int, default=7, help="Mismatch penalty for alignment [7]")
    alignment_group.add_argument("--gap-open-penalty", type=int, default=7, help="Gap open penalty for alignment [7]")
    alignment_group.add_argument("--gap-extend-penalty", type=int, default=7, help="Gap extend penalty for alignment [7]")

    # Output Options
    output_group = parser_scan.add_argument_group("Output Options")
    output_group.add_argument("-p", "--max-period", dest="max_period", type=int, default=1000, help="Maximum period for output [1000]")
    output_group.add_argument("-s", "--min-score", dest="min_score", type=int, default=50, help="Minimum alignment score for output [50]")
    output_group.add_argument("-c", "--min-copy", dest="min_copy", type=float, default=1.5, help="Minimum copy number for output [1.5]")
    output_group.add_argument("--secondary", type=float, default=1.0, help="Minimum secondary annotation score compared with primary, set to 1 if no secondary annotation is needed [1.0]")
    output_group.add_argument("--format", type=str, choices=["brief", "trf", "bed"], default="trf", help="Output format [trf]")
    output_group.add_argument("--skip-cigar", action="store_true", default=False, help="Skip cigar string output [False]")
    output_group.add_argument("--skip-report", action="store_true", default=False, help="Skip HTML report generation [False]")

    # ------------------------------------------------------------
    # integrate
    # ------------------------------------------------------------
    """
    parser_integrate = subparsers.add_parser("integrate",
                                        description="VAMPIRE integrate\n"
                                                    "Usage: vampire integrate [options] <input.tsv> <output_prefix>\n"
                                                    "For example: vampire integrate --reference <input.tsv> <output_prefix>\n",
                                        formatter_class=argparse.RawTextHelpFormatter,
                                        help="Integrate tandem repeats across samples")
    
    # I/O Options
    file_group = parser_integrate.add_argument_group("I/O Options")
    file_group.add_argument("input", type=str, help="Input tsv file of sample, genome and annotation")
    file_group.add_argument("prefix", type=str, help="Output prefix")

    # General Options
    general_group = parser_integrate.add_argument_group("General Options")
    general_group.add_argument("-r", "--reference", action="store_true", help="Use the first sample as reference [False]")
    general_group.add_argument("--debug", action="store_true", help="Output debug info and keep temporary files [False]")
    general_group.add_argument("-t", "--thread", "--threads", dest="threads", type=int, default=8, help="Number of threads [16]")

    # Alignment Options
    alignment_group = parser_integrate.add_argument_group("Alignment Options")
    alignment_group.add_argument("-a", "--alignment-params", type=str, default="-x asm20 --secondary=no --cs", help="Alignment parameters for integration [-x asm20 --secondary=no --cs]")
    
    # Integration Options
    integration_group = parser_integrate.add_argument_group("Integration Options")
    integration_group.add_argument("-f", "--flanking-length", type=int, default=100, help="Flanking length for integration [100]")
    
    # Output Options
    output_group = parser_integrate.add_argument_group("Output Options")
    output_group.add_argument("--redo", action="store_true", help="Overwrite existing results [False]")
    """

    # ------------------------------------------------------------
    # anno
    # ------------------------------------------------------------
    parser_anno = subparsers.add_parser("anno",
                                        description="VAMPIRE anno\n"
                                                    "Usage: vampire anno [options] <input.fa> <output_prefix>\n"
                                                    "For example: vampire anno <input.fa> <output_prefix>\n"
                                                    "             vampire anno --no-auto -k 13 <input.fa> <output_prefix>\n"
                                                    "             vampire anno --no-denovo -m <motifs.fa> <input.fa> <output_prefix>\n",
                                        formatter_class=argparse.RawTextHelpFormatter,
                                        help="Annotate single tandem repeat locus")

    # I/O Options
    file_group = parser_anno.add_argument_group("I/O Options")
    file_group.add_argument("input", type=str, help="Input FASTA file to annotate")
    file_group.add_argument("prefix", type=str, help="Output prefix")

    # General Options
    general_group = parser_anno.add_argument_group("General Options")
    general_group.add_argument("-t", "--thread", "--threads", dest="threads", type=int, default=4, help="Number of threads [4]")
    general_group.add_argument("--no-auto", action="store_true", help="Disable automatic estimation of k-mer size and related parameters [False]")
    general_group.add_argument("--debug", action="store_true", help="Output debug info and keep temporary files [False]")
    general_group.add_argument("--seq-win-size", type=int, default=5000, help="Parallel window size (bp) [5000]")
    general_group.add_argument("--seq-ovlp-size", type=int, default=1000, help="Overlap between consecutive windows (bp) [1000]")
    general_group.add_argument("-j", "--job", type=str, default=None, help="Job directory for temporary files [None]")
    general_group.add_argument("-r", "--resource", type=int, default=50, help="Memory limit (GB) [50]")

    _add_gpu_options(parser_anno)

    # Decomposition Options
    decompose_group = parser_anno.add_argument_group("Decomposition Options")
    decompose_group.add_argument("-k", "--ksize", type=int, default=9, help="k-mer size for building De Bruijn graph [9]")
    decompose_group.add_argument("-m", "--motif", type=str, default="base", help="Reference motif set path [base]")
    decompose_group.add_argument("-n", "--motifnum", type=int, default=100, help="Maximum number of motifs [100]")
    decompose_group.add_argument("--kratio", type=float, default=0.00, help="Minimum threshold compared with top edge weight [0.00]")
    decompose_group.add_argument("--kmin", type=int, default=1, help="Minimum edge weight in De Bruijn graph [1]")
    decompose_group.add_argument("--lmin", type=int, default=-1, help="Minimum motif length [-1]")
    decompose_group.add_argument("--lmax", type=int, default=-1, help="Maximum motif length [-1]")
    decompose_group.add_argument("--no-denovo", action="store_true", help="Do not de novo find motifs, use reference motifs to annotate [False]")

    # Annotation Options
    annotation_group = parser_anno.add_argument_group("Annotation Options")
    annotation_group.add_argument("-f", "--force", action="store_true", help="Add reference motifs into annotation module [False]")
    annotation_group.add_argument("--reverse", action="store_true", help="Align motif on the reverse strand [False]")
    annotation_group.add_argument("--annotation-min-similarity", type=float, default=0.6, help="Min motif similarity to annotate [0.6]")
    annotation_group.add_argument("--finding-min-similarity", type=float, default=0.5, help="Min motif similarity to match a query in reference motif set [0.5]")
    annotation_group.add_argument("--match-score", type=int, default=2, help="Match score for alignment [2]")
    annotation_group.add_argument("--mismatch-penalty", type=int, default=4, help="Mismatch penalty for alignment [4]")
    annotation_group.add_argument("--gap-open-penalty", type=int, default=7, help="Gap open penalty for alignment [7]")
    annotation_group.add_argument("--gap-extend-penalty", type=int, default=4, help="Gap extend penalty for alignment [4]")

    # Output Options
    output_group = parser_anno.add_argument_group("Output Options")
    output_group.add_argument("--use-raw", action="store_true", default=False, help="Output raw motif based on annotation without any post-processing [False]")
    output_group.add_argument("--skip-report", action="store_true", default=False, help="Skip HTML report generation [False]")
    output_group.add_argument("--skip-h5ad", action="store_true", default=False, help="Skip h5ad generation [False]")

    # ------------------------------------------------------------
    # generator
    # ------------------------------------------------------------
    parser_generator = subparsers.add_parser(
        "generator",
        description=(
            "VAMPIRE generator — Rust-accelerated tandem repeat (TR) dataset simulator.\n\n"
            "Usage:\n"
            "  vampire generator -m <motif> ... -p <prefix> [options]\n\n"
            "Examples:\n"
            "  # 1. Pure single-motif TR (1000 bp)\n"
            "  vampire generator -m GGC -l 1000 -r 0 -p sim\n\n"
            "  # 2. Ordered multi-motif TR with 3:1 weights and 5% mutation\n"
            "  vampire generator -m GGC GGT --mode ordered --weights 3 1 -l 5000 -r 0.05 -p sim\n\n"
            "  # 3. HOR with fine-grained rates, mean 2 bp indels, and human-like Ts/Tv\n"
            "  vampire generator -m AACGTT AACGGT --mode hor -c 100 \\\n"
            "      --sub-rate 0.04 --ins-rate 0.01 --del-rate 0.01 --indel-ext-prob 0.5 --ts-tv 2.0 -p hor\n\n"
            "  # 4. Custom block recipe (with reverse-strand block), flanks, and 20 haplotypes\n"
            "  vampire generator -m GGC GGT --pattern 0:30,1:15,-0:20 \\\n"
            "      --flank-left 500 --flank-right 500 -n 20 -t 4 -p pop"
        ),
        epilog=(
            "Output files (written under <prefix>):\n"
            "  <prefix>.fa              60 bp wrapped FASTA sequence(s)\n"
            "  <prefix>.anno.tsv        Per-copy ground truth (source motif, orientation, extended CIGAR =/X/I/D)\n"
            "  <prefix>.anno_woMut.tsv  Per-block ground truth (coordinates, motif, true copyNumber)\n"
            "  <prefix>.bed             0-based half-open BED6 interval(s) of each TR locus\n\n"
            "Indel length quick reference (--indel-ext-prob p -> mean length = 1/(1-p)):\n"
            "  p=0.0 -> 1.0 bp | p=0.2 -> 1.25 bp | p=0.5 -> 2.0 bp | p=0.75 -> 4.0 bp | p=0.8 -> 5.0 bp | p=0.9 -> 10.0 bp"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        help="Generate simulated tandem repeat datasets from reference motifs",
    )

    gen_io = parser_generator.add_argument_group("I/O Options")
    gen_io.add_argument("-m", "--motifs", required=True, type=str, nargs="+", metavar="MOTIF", help="One or more input motifs (A/C/G/T, case-insensitive)")
    gen_io.add_argument("-p", "--prefix", required=True, type=str, metavar="PREFIX", help="Output path prefix (parent directories created automatically)")
    gen_io.add_argument("--name", type=str, default=None, metavar="STR", help="FASTA sequence ID prefix (<name> or <name>_1..N) [basename(prefix)]")
    gen_io.add_argument("--coord-system", dest="coord_system", choices=["0-based", "1-based"], default="0-based", help="Annotation TSV coordinates: 0-based (half-open) or 1-based (closed, matches anno/scan) [0-based]")
    gen_io.add_argument("--skip-anno", dest="skip_anno", action="store_true", default=False, help="Only write <prefix>.fa, skip TSV and BED files [False]")

    gen_struct = parser_generator.add_argument_group("Size & Structure Options")
    gen_struct.add_argument("-l", "--length", default=None, type=int, metavar="BP", help="Exact target TR length in bp (mutually exclusive with -c/--pattern) [1000]")
    gen_struct.add_argument("-c", "--copy-number", dest="copy_number", default=None, type=float, metavar="FLOAT", help="Target TR copy number, float allowed (mutually exclusive with -l/--pattern) [None]")
    gen_struct.add_argument(
        "--mode",
        choices=["block", "ordered", "interleaved", "hor", "pattern"],
        default="block",
        help=(
            "Multi-motif layout mode [block]:\n"
            "  block       - random contiguous blocks (motif-aligned, no adjacent duplicates)\n"
            "  ordered     - contiguous blocks in input motif order\n"
            "  interleaved - per-copy weighted random mixing\n"
            "  hor         - cyclic higher-order repeat (M0 M1 ... Mk-1)\n"
            "  pattern     - exact custom recipe specified via --pattern"
        ),
    )
    gen_struct.add_argument("--weights", type=float, nargs="+", default=None, metavar="W", help="Relative motif weights (> 0, count must match -m) [uniform]")
    gen_struct.add_argument("--blocks", type=int, default=None, metavar="INT", help="Number of blocks in 'block' mode [auto]")
    gen_struct.add_argument("--min-block-copies", dest="min_block_copies", type=int, default=2, metavar="INT", help="Minimum copies per block in 'block' mode [2]")
    gen_struct.add_argument("--pattern", type=str, default=None, metavar="SPEC", help="Exact recipe '<idx>:<copies>,...' (prefix '-' for reverse strand, e.g. '0:20,1:10,-0:15') [None]")
    gen_struct.add_argument("--revcomp-prob", dest="revcomp_prob", type=float, default=0.0, metavar="PROB", help="Probability in [0, 1] of reverse-complement orientation per block/sequence [0.0]")

    gen_mut = parser_generator.add_argument_group("Mutation Model Options")
    gen_mut.add_argument("-r", "--mutation-rate", dest="mutation_rate", default=None, type=float, metavar="RATE", help="Shortcut total mutation event rate in [0, 1] (mutually exclusive with --sub/ins/del-rate) [0.0]")
    gen_mut.add_argument("--indel-ratio", dest="indel_ratio", default=0.2, type=float, metavar="FRAC", help="Indel share f in shortcut -r mode: sub=r*(1-f), ins=del=r*f/2 (0.0 = sub only) [0.2]")
    gen_mut.add_argument("--sub-rate", dest="sub_rate", default=None, type=float, metavar="RATE", help="Fine-grained substitution event rate in [0, 1] (sub+del <= 1; unspecified rates default to 0) [None]")
    gen_mut.add_argument("--ins-rate", dest="ins_rate", default=None, type=float, metavar="RATE", help="Fine-grained insertion event initiation rate in [0, 1] [None]")
    gen_mut.add_argument("--del-rate", dest="del_rate", default=None, type=float, metavar="RATE", help="Fine-grained deletion event initiation rate in [0, 1] [None]")
    gen_mut.add_argument("--indel-ext-prob", dest="indel_ext_prob", default=0.0, type=float, metavar="PROB", help="Geometric indel extension prob p in [0, 0.95); mean len = 1/(1-p) (0.0->1bp, 0.5->2bp, 0.75->4bp) [0.0]")
    gen_mut.add_argument("--max-indel-len", dest="max_indel_len", default=None, type=int, metavar="BP", help="Optional hard cap on single indel length (>= 1) [None]")
    gen_mut.add_argument("--ts-tv", dest="ts_tv", default=0.5, type=float, metavar="RATIO", help="Literal transition/transversion ratio Ts/Tv (> 0; 0.5 = uniform, 2.0 = human-like) [0.5]")
    gen_mut.add_argument("--keep-nonempty-copy", dest="keep_nonempty_copy", action="store_true", default=False, help="Keep >= 1 bp per copy under high deletion rates (may truncate deletions on short motifs) [False]")

    gen_pop = parser_generator.add_argument_group("Population & Flanking Options")
    gen_pop.add_argument("-n", "--num-seqs", dest="num_seqs", type=int, default=1, metavar="INT", help="Number of independent sequences/haplotypes to generate [1]")
    gen_pop.add_argument("--length-sd", dest="length_sd", type=float, default=0.0, metavar="BP", help="Std dev of TR length across sequences (-l mode, -n > 1) [0.0]")
    gen_pop.add_argument("--copy-sd", dest="copy_sd", type=float, default=0.0, metavar="FLOAT", help="Std dev of TR copy number across sequences (-c mode, -n > 1) [0.0]")
    gen_pop.add_argument("--flank-left", dest="flank_left", type=int, default=0, metavar="BP", help="Random non-repetitive left flanking DNA length in bp [0]")
    gen_pop.add_argument("--flank-right", dest="flank_right", type=int, default=0, metavar="BP", help="Random non-repetitive right flanking DNA length in bp [0]")
    gen_pop.add_argument("--flank-gc", dest="flank_gc", type=float, default=0.5, metavar="FRAC", help="GC content of random flanking DNA in [0, 1] [0.5]")

    gen_general = parser_generator.add_argument_group("General Options")
    gen_general.add_argument("-s", "--seed", default=42, type=int, metavar="INT", help="Random seed (>= 0, deterministic & thread-count independent) [42]")
    gen_general.add_argument("-t", "--thread", "--threads", dest="threads", type=int, default=1, metavar="INT", help="Number of CPU threads for multi-sequence generation [1]")
    gen_general.add_argument("-j", "--job", type=str, default=None, metavar="DIR", help="Job directory for temporary log files [None]")
    gen_general.add_argument("--debug", action="store_true", help="Output debug logs and keep job directory [False]")

    # ------------------------------------------------------------
    # evaluate
    # ------------------------------------------------------------
    parser_evaluate = subparsers.add_parser("evaluate", 
                                            description="VAMPIRE evaluate\n"
                                                "Usage: vampire evaluate [options] [input_prefix] [output_prefix]\n"
                                                "For example: vampire evaluate [input_prefix] [output_prefix]\n",
                                            formatter_class=argparse.RawTextHelpFormatter,
                                            help="Evaluate the tandem repeats.")
    parser_evaluate.add_argument("prefix", help="input prefix of raw results")
    parser_evaluate.add_argument("output", help="output prefix of evaluation results")
    parser_evaluate.add_argument("-t","--thread","--threads", dest="threads", type=int, default=6, help="thread number [6]")
    parser_evaluate.add_argument("-p","--percentage", type=int, default=75, help="threshold for identifying abnormal values (0-100) [75]")
    parser_evaluate.add_argument("-s","--show-distance", action="store_true", help="set to show detailed distance on heatmap")
    parser_evaluate.add_argument("-j", "--job", type=str, default=None, help="Job directory for temporary files [None]")
    parser_evaluate.add_argument("--debug", action="store_true", help="Output debug info and keep temporary files [False]")

    # ------------------------------------------------------------
    # refine
    # ------------------------------------------------------------
    parser_refine = subparsers.add_parser("refine", 
                                          description="VAMPIRE refine\n"
                                                "Usage: vampire refine [options] [prefix] [action]\n"
                                                "For example: vampire refine [prefix] [action]\n",
                                          formatter_class=argparse.RawTextHelpFormatter,
                                          help="Refine the tandem repeats.")
    parser_refine.add_argument("prefix", type=str, help="output prefix of raw results")
    parser_refine.add_argument("action", type=str, help="action file")
    parser_refine.add_argument("-o", "--out", type=str, default=None, help="output prefix of modified results [prefix.revised]")
    parser_refine.add_argument("-t", "--thread", "--threads", dest="threads", type=int, default=8, help="number of thread [8]")
    parser_refine.add_argument("--annotation-min-similarity", type=float, default=0.6, help="Min similarity to reassign a copy to a motif, same convention as anno [0.6]")
    parser_refine.add_argument("--skip-h5ad", action="store_true", default=False, help="Skip h5ad generation [False]")
    parser_refine.add_argument("-j", "--job", type=str, default=None, help="Job directory for temporary files [None]")
    parser_refine.add_argument("--debug", action="store_true", help="Output debug info and keep temporary files [False]")

    # ------------------------------------------------------------
    # identity
    # ------------------------------------------------------------
    parser_identity = subparsers.add_parser("identity", 
                                            description="VAMPIRE identity\n"
                                                "Usage: vampire identity [options] [input prefix] [output_prefix]\n"
                                                "For example: vampire identity [input prefix] [output_prefix]\n",
                                            formatter_class=argparse.RawTextHelpFormatter,
                                            help="Calculate the identity of the tandem repeats.")
    parser_identity.add_argument("prefix", type=str, help="prefix of the input file")
    parser_identity.add_argument("output", type=str, help="output prefix")
    parser_identity.add_argument("-w", "--window-size", type=int, default=100, help="window size (unit: motif)")
    parser_identity.add_argument("-t", "--thread", "--threads", dest="threads", type=int, default=30, help="thread number")
    parser_identity.add_argument("--mode", type=str, default="raw", help="mode: raw or invert")
    parser_identity.add_argument("--max-indel", type=int, default=0, help="maximum indel length")
    parser_identity.add_argument("--min-indel", type=int, default=0, help="minimum indel length")
    parser_identity.add_argument("-j", "--job", type=str, default=None, help="Job directory for temporary files [None]")
    parser_identity.add_argument("--debug", action="store_true", help="Output debug info and keep temporary files [False]")

    # get arguments
    args = parser.parse_args()
    cfg: dict[str, Any] = args.__dict__

    DEBUG = bool(cfg.get("debug", False))
    if cfg.get("job", None) is None:
        JOB_DIR = _default_job_dir(debug=DEBUG)
    else:
        JOB_DIR = cfg["job"]
    cfg["job_dir"] = JOB_DIR

    # make directory for temporary files
    if Path(JOB_DIR).exists():
        shutil.rmtree(JOB_DIR)
    Path(JOB_DIR).mkdir(parents=True, exist_ok=True)

    prev_sigterm = None
    install_sigterm = not DEBUG and threading.current_thread() is threading.main_thread()
    if install_sigterm:
        def _handle_sigterm(signum, _frame):
            raise SystemExit(128 + signum)
        prev_sigterm = signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        # set up logging
        handlers = [
            logging.StreamHandler(),                                     # terminal
            logging.FileHandler(JOB_DIR + "/log.log", encoding="utf-8")  # log file
        ]
        if DEBUG:
            logging.basicConfig(
                level=logging.DEBUG,
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
                handlers=handlers
            )
            logging.getLogger("numpy").setLevel(logging.WARNING)
            logging.getLogger("numba").setLevel(logging.WARNING)
            logging.getLogger("plotly").setLevel(logging.WARNING)
            logging.getLogger("h5py").setLevel(logging.WARNING)
            logging.getLogger("numcodecs").setLevel(logging.WARNING)
        else:
            logging.basicConfig(
                level=logging.INFO,
                format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
                handlers=handlers
            )
        logger = logging.getLogger(__name__)
        logger.info(f"Created job directory: {JOB_DIR}")
        _init_gpu_logging(cfg, parser)

        match cfg.get("command"):
            case "scan":
                from vampire._scan import run_scan
                run_scan(cfg)

            case "anno":
                from vampire._anno import run_anno
                run_anno(cfg)

            case "generator":
                from vampire._generator import run_generator
                run_generator(cfg)

            case "evaluate":
                from vampire._evaluate import run_evaluate
                run_evaluate(cfg)

            case "refine":
                from vampire._refine import run_refine
                run_refine(cfg)

            case "identity":
                from vampire._identity import run_identity
                run_identity(cfg)

            case _:
                parser.print_help()
                parser.exit(1)
    finally:
        if install_sigterm and prev_sigterm is not None:
            signal.signal(signal.SIGTERM, prev_sigterm)
        logging.shutdown()
        if not DEBUG:
            shutil.rmtree(JOB_DIR, ignore_errors=True)

if __name__ == "__main__":
    main()
