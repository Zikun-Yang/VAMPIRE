"""End-to-end CPU vs CUDA GPU byte-level parity and lazy-load invariants."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from vampire._core import cuda_info

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"

_CUDA_AVAILABLE = cuda_info().get("available") == "true"


def _run_cli(argv: list[str], cwd: Path, extra_env: dict[str, str] | None = None):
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


def _mutate_seq(seq: str, mr: float, seed: int) -> str:
    rng = random.Random(seed)
    bases = "ACGT"
    out: list[str] = []
    for ch in seq:
        r = rng.random()
        if r < mr * 0.65:
            alts = [b for b in bases if b != ch]
            out.append(rng.choice(alts))
        elif r < mr * 0.82:
            out.append(rng.choice(bases))
            out.append(ch)
        elif r >= mr:
            out.append(ch)
    return "".join(out)


def _rc(s: str) -> str:
    tr = str.maketrans("ACGT", "TGCA")
    return s.translate(tr)[::-1]


def test_cpu_mode_never_loads_libcuda(tmp_path: Path):
    """Default CPU runs without --gpu must never dlopen libcuda.so or libnvrtc.so."""
    script = (
        "import pathlib\n"
        "from vampire._core import anno_sequences, scan_sequences\n"
        "seq = 'ATGCA' * 40\n"
        "anno_sequences([('s1', seq)], [], threads=1, gpu=False)\n"
        "scan_sequences([('s1', seq)], [5, 3], threads=1, collect_stats=False, gpu=False)\n"
        "maps = pathlib.Path('/proc/self/maps').read_text()\n"
        "assert 'libcuda.so' not in maps, 'unexpected libcuda load on CPU path'\n"
        "assert 'libnvrtc.so' not in maps, 'unexpected libnvrtc load on CPU path'\n"
        "print('CLEAN_CPU_MAPS')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(tmp_path),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLEAN_CPU_MAPS" in proc.stdout


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="No NVIDIA CUDA device on runner")
def test_anno_gpu_byte_identical_with_base_motifs_and_reverse(tmp_path: Path):
    """vampire anno --gpu produces byte-identical TSVs vs CPU (forward + --reverse + --motif base)."""
    rng = random.Random(2026)
    m1 = "AATCCATTCCATTCGATGATTCCATTCGAG"
    m2 = "TGGGAATCCGATTCAT"
    flank1 = "".join(rng.choice("ACGT") for _ in range(180))
    flank2 = "".join(rng.choice("ACGT") for _ in range(180))

    fwd_array = _mutate_seq(m1 * 60, 0.12, 11)
    inv_block = _rc(_mutate_seq(m1 * 12, 0.10, 12))
    tail_array = _mutate_seq(m1 * 35, 0.12, 13)
    het_array = _mutate_seq((m2 + "CCAAT") * 40, 0.10, 14)

    fa = tmp_path / "loci.fa"
    fa.write_text(
        f">loc_fwd\n{flank1}{fwd_array}{'N'*25}{tail_array}{flank2}\n"
        f">loc_inv\n{flank1}{fwd_array}{inv_block}{tail_array}{flank2}\n"
        f">loc_het\n{flank2}{het_array}{flank1}\n",
        encoding="utf-8",
    )

    for reverse_flag in (False, True):
        tag = "rev" if reverse_flag else "fwd"
        cpu_pre = tmp_path / f"cpu_{tag}"
        gpu_pre = tmp_path / f"gpu_{tag}"
        common = [
            "anno",
            "-m",
            "base",
            "-t",
            "4",
            "--skip-report",
            "--skip-h5ad",
            *(["--reverse"] if reverse_flag else []),
        ]
        p_cpu = _run_cli([*common, str(fa), str(cpu_pre)], tmp_path)
        assert p_cpu.returncode == 0, p_cpu.stderr

        p_gpu = _run_cli(
            [*common, "--gpu", "--gpu-strict", str(fa), str(gpu_pre)],
            tmp_path,
            extra_env={"VAMPIRE_GPU_MIN_CELLS": "1"},
        )
        assert p_gpu.returncode == 0, p_gpu.stderr

        for suffix in (".motif.tsv", ".distance.tsv", ".annotation.tsv", ".concise.tsv"):
            c_txt = Path(f"{cpu_pre}{suffix}").read_text(encoding="utf-8")
            g_txt = Path(f"{gpu_pre}{suffix}").read_text(encoding="utf-8")
            assert g_txt == c_txt, f"CPU vs GPU mismatch on {tag}{suffix}"


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="No NVIDIA CUDA device on runner")
def test_anno_gpu_embedded_ptx_fallback_byte_identical(tmp_path: Path):
    """Embedded compute_75 PTX fallback produces byte-identical CLI output vs CPU."""
    fa = tmp_path / "ptx_locus.fa"
    fa.write_text(">ptx1\n" + "AACCGTTAG" * 180 + "\n", encoding="utf-8")

    cpu_pre = tmp_path / "cpu_ptx"
    gpu_pre = tmp_path / "gpu_ptx"
    base = ["anno", "--reverse", "-t", "4", "--skip-report", "--skip-h5ad"]

    p_cpu = _run_cli([*base, str(fa), str(cpu_pre)], tmp_path)
    assert p_cpu.returncode == 0, p_cpu.stderr

    p_gpu = _run_cli(
        [*base, "--gpu", "--gpu-strict", str(fa), str(gpu_pre)],
        tmp_path,
        extra_env={"VAMPIRE_CUDA_FORCE_PTX": "1", "VAMPIRE_GPU_MIN_CELLS": "1"},
    )
    assert p_gpu.returncode == 0, p_gpu.stderr

    for suffix in (".motif.tsv", ".distance.tsv", ".annotation.tsv", ".concise.tsv"):
        assert Path(f"{gpu_pre}{suffix}").read_text() == Path(f"{cpu_pre}{suffix}").read_text()


@pytest.mark.skipif(not _CUDA_AVAILABLE, reason="No NVIDIA CUDA device on runner")
def test_scan_gpu_byte_identical(tmp_path: Path):
    """vampire scan --gpu produces byte-identical TSV output vs CPU (default, PTX, constrained VRAM)."""
    rng = random.Random(99)
    flank = "".join(rng.choice("ACGT") for _ in range(300))
    tr1 = _mutate_seq("GATTACAGATTACACCCGG" * 40, 0.08, 21)
    tr2 = _mutate_seq("AATCGATCG" * 60, 0.12, 22)
    # Larger ~20 kb divergent satellite array (m=180) to exercise GPU refine, extend, & checkpoint Phase 3
    sat_unit = "".join(rng.choice("ACGT") for _ in range(180))
    tr3 = _mutate_seq(sat_unit * 120, 0.10, 23)
    fa = tmp_path / "scan_loci.fa"
    fa.write_text(
        f">chrA\n{flank}{tr1}{flank}{tr2}{flank}\n"
        f">chrB\n{flank}{tr3}{flank}\n",
        encoding="utf-8",
    )

    cpu_pre = tmp_path / "scan_cpu"
    base = ["scan", "-t", "4", "--skip-report"]

    p_cpu = _run_cli([*base, str(fa), str(cpu_pre)], tmp_path)
    assert p_cpu.returncode == 0, p_cpu.stderr
    expected_tsv = Path(f"{cpu_pre}.tsv").read_text(encoding="utf-8")

    for tag, env_ov in (
        ("default", {}),
        ("ptx75", {"VAMPIRE_CUDA_FORCE_PTX": "1"}),
        ("vram512", {"VAMPIRE_GPU_VRAM_LIMIT_MB": "512"}),
        ("forced_wave", {"VAMPIRE_GPU_MIN_WAVE_SHARDS": "1"}),
    ):
        gpu_pre = tmp_path / f"scan_gpu_{tag}"
        p_gpu = _run_cli(
            [*base, "--gpu", "--gpu-strict", str(fa), str(gpu_pre)],
            tmp_path,
            extra_env=env_ov,
        )
        assert p_gpu.returncode == 0, f"{tag}: {p_gpu.stderr}"
        assert Path(f"{gpu_pre}.tsv").read_text(encoding="utf-8") == expected_tsv, (
            f"CPU vs GPU mismatch under {tag}"
        )
