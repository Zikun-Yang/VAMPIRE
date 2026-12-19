"""Tests for the ``vampire`` CLI surface: help text, job directories, flags.

The CLI is exercised through subprocesses so each invocation gets a fresh
logger/job directory, exactly like a real user run.
"""

import gzip
import os
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from vampire.main import _default_job_dir

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
DATA_DIR = Path(__file__).parent / "anno" / "data"


def _run_cli(argv, cwd, extra_env=None):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + os.pathsep + env.get("PYTHONPATH", "")
    if extra_env:
        env.update(extra_env)
    return subprocess.run(
        [sys.executable, "-m", "vampire.main", *argv],
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


@pytest.fixture(scope="module")
def help_texts(tmp_path_factory):
    cwd = tmp_path_factory.mktemp("cli_help")
    texts = {}
    for argv in (
        ["--help"],
        ["scan", "--help"],
        ["anno", "--help"],
        ["evaluate", "--help"],
        ["identity", "--help"],
        ["refine", "--help"],
        ["generator", "--help"],
    ):
        proc = _run_cli(argv, cwd)
        assert proc.returncode == 0, proc.stderr
        texts[tuple(argv)] = proc.stdout
    return texts


class TestHelpText:
    def test_no_auto_help_is_not_inverted(self, help_texts):
        text = help_texts[("anno", "--help")]
        assert "Disable automatic estimation of k-mer size and related parameters" in text
        assert "Automatically estimate k-mer size and related parameters" not in text

    def test_scan_and_anno_expose_gpu_placeholders(self, help_texts):
        for command in ("scan", "anno"):
            text = help_texts[(command, "--help")]
            assert "--gpu" in text
            assert "--gpu-strict" in text

    @pytest.mark.parametrize("command", ["evaluate", "identity", "refine"])
    def test_auxiliary_commands_have_job_and_debug(self, help_texts, command):
        text = help_texts[(command, "--help")]
        assert "--job JOB" in text
        assert "--debug" in text

    def test_integrate_is_not_advertised(self, help_texts):
        text = help_texts[("--help",)]
        assert "integrate" not in text
        for command in ("scan", "anno", "generator", "evaluate", "refine", "identity"):
            assert command in text

    def test_version_flag_and_package_version(self, tmp_path):
        import vampire

        assert vampire.__version__ == "0.5.0"
        for flag in ("--version", "-V"):
            proc = _run_cli([flag], tmp_path)
            assert proc.returncode == 0, proc.stderr
            assert "0.5.0" in proc.stdout

    def test_identity_help_shows_updated_defaults(self, help_texts):
        text = help_texts[("identity", "--help")]
        assert "{raw,invert}" in text
        assert "[8]" in text


class TestDefaultJobDir:
    def test_unique_across_many_calls(self):
        dirs = {_default_job_dir() for _ in range(500)}
        assert len(dirs) == 500

    def test_format_carries_timestamp_pid_and_suffix(self):
        job_dir = _default_job_dir()
        assert Path(job_dir).parent == Path(tempfile.gettempdir())
        match = re.fullmatch(
            r"vampire_(\d{8}_\d{6})_(\d+)_([0-9a-f]{6})", Path(job_dir).name
        )
        assert match, job_dir
        assert int(match.group(2)) == os.getpid()

        debug_dir = _default_job_dir(debug=True)
        assert Path(debug_dir).parent == Path(tempfile.gettempdir())
        debug_match = re.fullmatch(
            r"vampire_(\d{8}_\d{6})_(\d+)_([0-9a-f]{6})", Path(debug_dir).name
        )
        assert debug_match, debug_dir
        assert int(debug_match.group(2)) == os.getpid()

    def test_concurrent_runs_do_not_share_a_job_dir(self, tmp_path):
        """Four simultaneous runs must each keep their own job directory in TMPDIR."""
        motif = "GGC"
        length = 300
        sys_tmp = tmp_path / "sys_tmp"
        sys_tmp.mkdir()

        def _generate(i):
            return _run_cli(
                [
                    "generator",
                    "-m",
                    motif,
                    "-l",
                    str(length),
                    "-r",
                    "0",
                    "-p",
                    f"sim_{i}",
                    "--debug",
                ],
                tmp_path,
                extra_env={"TMPDIR": str(sys_tmp)},
            )

        with ThreadPoolExecutor(max_workers=4) as executor:
            procs = list(executor.map(_generate, range(4)))

        for i, proc in enumerate(procs):
            assert proc.returncode == 0, proc.stderr
            fa = tmp_path / f"sim_{i}.fa"
            assert fa.exists()
            sequence = "".join(fa.read_text().splitlines()[1:])
            assert len(sequence) == length
            assert set(sequence) <= set("ACGT")

        assert not (tmp_path / ".vampire").exists()
        job_dirs = [p for p in sys_tmp.iterdir() if p.is_dir()]
        assert len(job_dirs) == 4, [p.name for p in job_dirs]
        for job_dir in job_dirs:
            assert (job_dir / "log.log").exists()

    def test_debug_keeps_job_dir_and_plain_run_cleans_up(self, tmp_path):
        sys_tmp = tmp_path / "sys_tmp"
        sys_tmp.mkdir()
        debug_prefix = str(tmp_path / "debug_sim")
        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "120", "-r", "0", "-p", debug_prefix, "--debug"],
            tmp_path,
            extra_env={"TMPDIR": str(sys_tmp)},
        )
        assert proc.returncode == 0, proc.stderr
        assert not (tmp_path / ".vampire").exists()
        kept = [p for p in sys_tmp.iterdir() if p.is_dir()]
        assert len(kept) == 1

        plain_tmp = tmp_path / "plain_tmp"
        plain_tmp.mkdir()
        plain_prefix = str(tmp_path / "plain_sim")
        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "120", "-r", "0", "-p", plain_prefix],
            tmp_path,
            extra_env={"TMPDIR": str(plain_tmp)},
        )
        assert proc.returncode == 0, proc.stderr
        # debug kept its temp dir in sys_tmp without touching cwd; plain run cleaned up plain_tmp
        assert not (tmp_path / ".vampire").exists()
        assert len([p for p in sys_tmp.iterdir() if p.is_dir()]) == 1
        assert list(plain_tmp.iterdir()) == []

    def test_plain_run_creates_no_hidden_vampire_dir_and_cleans_up_on_error(self, tmp_path):
        cwd = tmp_path / "work"
        cwd.mkdir()
        sys_tmp = tmp_path / "sys_tmp"
        sys_tmp.mkdir()
        env = {"TMPDIR": str(sys_tmp)}

        # Success run must not create .vampire in cwd or leave leftovers in TMPDIR.
        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "120", "-r", "0", "-p", str(cwd / "sim")],
            cwd,
            extra_env=env,
        )
        assert proc.returncode == 0, proc.stderr
        assert not (cwd / ".vampire").exists()
        assert list(sys_tmp.iterdir()) == []

        # Failing run (e.g. validation error) must also clean up its temp dir via finally.
        fa = cwd / "in.fa"
        fa.write_text(">s1\n" + "ACGT" * 20 + "\n")
        bad_proc = _run_cli(
            ["scan", "-t", "0", "--skip-report", str(fa), str(cwd / "bad")],
            cwd,
            extra_env=env,
        )
        assert bad_proc.returncode != 0
        assert not (cwd / ".vampire").exists()
        assert list(sys_tmp.iterdir()) == []

    def test_explicit_job_directory_is_used(self, tmp_path):
        job_dir = tmp_path / "custom_job"
        proc = _run_cli(
            [
                "generator",
                "-m",
                "GGC",
                "-l",
                "120",
                "-r",
                "0",
                "-p",
                str(tmp_path / "sim"),
                "-j",
                str(job_dir),
                "--debug",
            ],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        assert (job_dir / "log.log").exists()

    def test_explicit_nonempty_job_directory_is_rejected_without_deleting_files(self, tmp_path):
        job_dir = tmp_path / "existing_dir"
        job_dir.mkdir()
        sentinel = job_dir / "keep_me.txt"
        sentinel.write_text("important user data", encoding="utf-8")

        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "120", "-r", "0", "-p", str(tmp_path / "sim"), "-j", str(job_dir)],
            tmp_path,
        )
        assert proc.returncode != 0
        assert "already exists and is not empty" in proc.stderr
        assert sentinel.exists()
        assert sentinel.read_text(encoding="utf-8") == "important user data"

    def test_explicit_empty_job_directory_is_preserved_after_run(self, tmp_path):
        job_dir = tmp_path / "empty_dir"
        job_dir.mkdir()

        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "120", "-r", "0", "-p", str(tmp_path / "sim"), "-j", str(job_dir)],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        assert job_dir.exists() and job_dir.is_dir()
        assert list(job_dir.iterdir()) == []


class TestGpuCli:
    def test_anno_accepts_gpu_and_logs(self, tmp_path):
        input_fa = DATA_DIR / "002-5bp_perfect.fa"
        prefix = tmp_path / "anno_gpu"
        proc = _run_cli(
            [
                "anno",
                "--no-denovo",
                "-k",
                "5",
                "--gpu",
                "--skip-report",
                "--skip-h5ad",
                "--debug",
                "-j",
                str(tmp_path / "job"),
                str(input_fa),
                str(prefix),
            ],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        log = (tmp_path / "job" / "log.log").read_text()
        assert "CUDA GPU active" in log or "falling back to CPU" in log

    def test_anno_gpu_missing_lib_falls_back_cleanly(self, tmp_path):
        input_fa = DATA_DIR / "002-5bp_perfect.fa"
        prefix = tmp_path / "anno_gpu_fb"
        proc = _run_cli(
            [
                "anno",
                "-k",
                "5",
                "--gpu",
                "--skip-report",
                "--skip-h5ad",
                "--debug",
                "-j",
                str(tmp_path / "job_fb"),
                str(input_fa),
                str(prefix),
            ],
            tmp_path,
            extra_env={"VAMPIRE_CUDA_LIB": "/nonexistent/libcuda.so.1"},
        )
        assert proc.returncode == 0, proc.stderr
        log = (tmp_path / "job_fb" / "log.log").read_text()
        assert "falling back to CPU" in log

    def test_anno_gpu_strict_fails_when_cuda_missing(self, tmp_path):
        input_fa = DATA_DIR / "002-5bp_perfect.fa"
        prefix = tmp_path / "anno_gpu_strict"
        proc = _run_cli(
            [
                "anno",
                "-k",
                "5",
                "--gpu",
                "--gpu-strict",
                "--skip-report",
                "--skip-h5ad",
                "-j",
                str(tmp_path / "job_strict"),
                str(input_fa),
                str(prefix),
            ],
            tmp_path,
            extra_env={"VAMPIRE_CUDA_LIB": "/nonexistent/libcuda.so.1"},
        )
        assert proc.returncode != 0
        assert "--gpu-strict" in proc.stderr


class TestAnnoCliImprovements:
    def test_anno_gzip_fasta_and_single_log_handler(self, tmp_path):
        fa_gz = tmp_path / "loci.fa.gz"
        with gzip.open(fa_gz, "wt", encoding="utf-8") as fh:
            fh.write(">tr1\n" + "ATTGG" * 30 + "\n")

        prefix = tmp_path / "gz_out"
        proc = _run_cli(
            ["anno", "-k", "5", "--skip-report", "--skip-h5ad", str(fa_gz), str(prefix)],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        motif_txt = Path(f"{prefix}.motif.tsv").read_text()
        assert "ATTGG" in motif_txt

        # main.py already attaches FileHandler to root logger; run_anno must not duplicate log lines
        log_lines = Path(f"{prefix}.log").read_text().splitlines()
        bye_lines = [ln for ln in log_lines if "Bye." in ln]
        assert len(bye_lines) == 1, f"Duplicate log lines detected: {bye_lines}"

    def test_anno_validation_errors(self, tmp_path):
        fa = DATA_DIR / "002-5bp_perfect.fa"
        for bad_flags, expected_msg in (
            (["-t", "0"], "--threads must be >= 1"),
            (["--seq-win-size", "100", "--seq-ovlp-size", "100"], "--seq-ovlp-size"),
            (["--annotation-min-similarity", "1.5"], "--annotation-min-similarity"),
            (["--lmin", "20", "--lmax", "10"], "--lmin"),
        ):
            proc = _run_cli(
                ["anno", *bad_flags, "--skip-report", "--skip-h5ad", str(fa), str(tmp_path / "bad")],
                tmp_path,
            )
            assert proc.returncode != 0
            assert expected_msg in proc.stderr

    def test_anno_use_raw_empty_annotation_no_crash(self, tmp_path):
        fa = tmp_path / "short_rand.fa"
        fa.write_text(">r1\nACGTAGCTA\n", encoding="utf-8")
        prefix = tmp_path / "empty_raw"
        proc = _run_cli(
            [
                "anno",
                "--no-denovo",
                "--use-raw",
                "--skip-report",
                "--skip-h5ad",
                str(fa),
                str(prefix),
            ],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        assert Path(f"{prefix}.annotation.tsv").exists()
        assert "skip generating _raw outputs" in Path(f"{prefix}.log").read_text()

    def test_anno_annotation_min_similarity_filters(self, tmp_path):
        unit = "ACGTAGTCATGCTAGCTGAT"  # 20 bp
        # 2 mismatches per 20 bp copy -> 90% similarity
        copy_90 = unit[:4] + ("A" if unit[4] != "A" else "T") + unit[5:12] + ("G" if unit[12] != "G" else "C") + unit[13:]
        fa = tmp_path / "sim90.fa"
        fa.write_text(">s1\n" + copy_90 * 8 + "\n", encoding="utf-8")
        mfa = tmp_path / "ref.fa"
        mfa.write_text(f">m20\n{unit}\n", encoding="utf-8")

        pre_low = tmp_path / "low"
        p_low = _run_cli(
            [
                "anno", "--no-denovo", "-m", str(mfa),
                "--annotation-min-similarity", "0.6",
                "--skip-report", "--skip-h5ad", str(fa), str(pre_low),
            ],
            tmp_path,
        )
        assert p_low.returncode == 0, p_low.stderr
        assert any(
            line.split("\t")[4] != "."
            for line in Path(f"{pre_low}.annotation.tsv").read_text().splitlines()[1:]
            if line.strip()
        )

        pre_high = tmp_path / "high"
        p_high = _run_cli(
            [
                "anno", "--no-denovo", "-m", str(mfa),
                "--annotation-min-similarity", "0.95",
                "--skip-report", "--skip-h5ad", str(fa), str(pre_high),
            ],
            tmp_path,
        )
        assert p_high.returncode == 0, p_high.stderr
        assert all(
            line.split("\t")[4] == "."
            for line in Path(f"{pre_high}.annotation.tsv").read_text().splitlines()[1:]
            if line.strip()
        )

    def test_anno_use_raw_preserves_length_column_for_downstream_tools(self, tmp_path):
        fa = DATA_DIR / "002-5bp_perfect.fa"
        prefix = tmp_path / "raw_schema"
        proc = _run_cli(
            ["anno", "--use-raw", "--skip-report", "--skip-h5ad", str(fa), str(prefix)],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        raw_cols = Path(f"{prefix}_raw.annotation.tsv").read_text().splitlines()[0].split("\t")
        assert raw_cols == [
            "chrom", "length", "start", "end", "motif", "orientation", "sequence", "copyNumber", "score", "cigar",
        ]

    def test_anno_lmax_below_20_enforced_in_auto_mode(self, tmp_path):
        # 15 bp VNTR (240 bp >= 150 bp triggers Track B); --lmax 10 must reject 15 bp motif.
        fa = tmp_path / "vntr15.fa"
        unit = "ACGTCTGAATCGGTA"
        fa.write_text(f">s1\n{unit * 16}\n", encoding="utf-8")
        prefix = tmp_path / "lmax10"
        proc = _run_cli(
            ["anno", "--lmax", "10", "--skip-report", "--skip-h5ad", str(fa), str(prefix)],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        motif_lines = Path(f"{prefix}.motif.tsv").read_text().splitlines()[1:]
        for line in motif_lines:
            if line.strip():
                assert len(line.split("\t")[1]) <= 10

    def test_anno_force_adds_unmatched_ref_motifs_and_preserves_phase(self, tmp_path):
        # Sequence has 12 copies of a 12-bp motif; pass --lmax 6 alongside -f -m custom_ref.fa.
        # De novo discovery cannot find the 12-bp motif due to --lmax 6, yet -f MUST still add
        # the reference motif without lmin/lmax filtering and preserve its exact 5' phase!
        unit = "TGCGACTAGGCA"  # non-Booth rotation (Booth starts with ACTAGG...)
        fa = tmp_path / "seq.fa"
        fa.write_text(f">s1\n{unit * 12}\n", encoding="utf-8")
        mfa = tmp_path / "ref.fa"
        mfa.write_text(f">CUSTOM_REF\n{unit}\n", encoding="utf-8")
        prefix = tmp_path / "forced"
        proc = _run_cli(
            [
                "anno", "-f", "-m", str(mfa), "--lmax", "6",
                "--skip-report", "--skip-h5ad", str(fa), str(prefix),
            ],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        motif_rows = [
            line.split("\t")
            for line in Path(f"{prefix}.motif.tsv").read_text().splitlines()[1:]
            if line.strip()
        ]
        assert len(motif_rows) == 1
        assert motif_rows[0][1] == unit
        assert motif_rows[0][3] == "CUSTOM_REF"

    def test_anno_no_auto_respects_exact_ksize_including_k1(self, tmp_path):
        fa = tmp_path / "polyA.fa"
        fa.write_text(">s1\n" + "A" * 30 + "\n", encoding="utf-8")
        prefix = tmp_path / "k1"
        proc = _run_cli(
            ["anno", "--no-auto", "-k", "1", "--skip-report", "--skip-h5ad", str(fa), str(prefix)],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        log_text = Path(f"{prefix}.log").read_text()
        assert "Effective ksize: 1" in log_text

    def test_anno_resource_flag_removed(self, tmp_path):
        fa = DATA_DIR / "002-5bp_perfect.fa"
        proc = _run_cli(["anno", "-r", "50", str(fa), str(tmp_path / "out")], tmp_path)
        assert proc.returncode != 0

    def test_scan_validation_rejects_invalid_ksize_ovlp_smoothness_match(self, tmp_path):
        fa = DATA_DIR / "002-5bp_perfect.fa"
        for bad_args in [
            ["scan", "--ksize", "1", "--skip-report", str(fa), str(tmp_path / "k1")],
            ["scan", "--ksize", "32", "--skip-report", str(fa), str(tmp_path / "k32")],
            ["scan", "--seq-ovlp-size", "-1", "--skip-report", str(fa), str(tmp_path / "ov")],
            ["scan", "--min-smoothness", "101", "--skip-report", str(fa), str(tmp_path / "sm")],
            ["scan", "--match-score", "0", "--skip-report", str(fa), str(tmp_path / "ms")],
        ]:
            proc = _run_cli(bad_args, tmp_path)
            assert proc.returncode != 0, f"Expected failure for {bad_args}"
