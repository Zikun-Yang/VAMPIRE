"""Tests for the ``vampire`` CLI surface: help text, job directories, flags.

The CLI is exercised through subprocesses so each invocation gets a fresh
logger/job directory, exactly like a real user run.
"""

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
        debug_match = re.fullmatch(
            r"\.vampire/(\d{8}_\d{6})_(\d+)_([0-9a-f]{6})", debug_dir
        )
        assert debug_match, debug_dir
        assert int(debug_match.group(2)) == os.getpid()

    def test_concurrent_runs_do_not_share_a_job_dir(self, tmp_path):
        """Four simultaneous runs must each keep their own job directory."""
        motif = "GGC"
        length = 300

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

        job_dirs = [p for p in (tmp_path / ".vampire").iterdir() if p.is_dir()]
        assert len(job_dirs) == 4, [p.name for p in job_dirs]
        for job_dir in job_dirs:
            assert (job_dir / "log.log").exists()

    def test_debug_keeps_job_dir_and_plain_run_cleans_up(self, tmp_path):
        debug_prefix = str(tmp_path / "debug_sim")
        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "120", "-r", "0", "-p", debug_prefix, "--debug"],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        kept = [p for p in (tmp_path / ".vampire").iterdir() if p.is_dir()]
        assert len(kept) == 1

        sys_tmp = tmp_path / "sys_tmp"
        sys_tmp.mkdir()
        plain_prefix = str(tmp_path / "plain_sim")
        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "120", "-r", "0", "-p", plain_prefix],
            tmp_path,
            extra_env={"TMPDIR": str(sys_tmp)},
        )
        assert proc.returncode == 0, proc.stderr
        # the plain run cleans up its OS temp dir and leaves only the debug directory in .vampire
        assert len([p for p in (tmp_path / ".vampire").iterdir() if p.is_dir()]) == 1
        assert list(sys_tmp.iterdir()) == []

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
