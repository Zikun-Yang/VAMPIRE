from __future__ import annotations

import math
import random

from vampire._color import motif_to_rgb, motif_to_rgb_str

_COMP = str.maketrans("ACGT", "TGCA")


def _revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def _rgb_dist(a: tuple[int, int, int], b: tuple[int, int, int]) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def test_motif_to_rgb_cyclic_rotation_invariance() -> None:
    rng = random.Random(2026)
    long_sat = "".join(rng.choice("ACGT") for _ in range(340))
    for motif in ("AATGG", "TTAGGG", "ACAGAGGCGCGTCCCCTGGGAGGGC", long_sat):
        base = motif_to_rgb(motif)
        for shift in (1, 2, len(motif) // 3, len(motif) - 1):
            rot = motif[shift:] + motif[:shift]
            assert motif_to_rgb(rot) == base, (
                f"rotation mismatch at shift={shift} for len={len(motif)}"
            )


def test_motif_to_rgb_strand_sensitivity() -> None:
    rng = random.Random(99)
    long_sat = "".join(rng.choice("ACGT") for _ in range(340))
    for motif in ("AATGG", "AACCCT", "TTAGGG", long_sat):
        c_fwd = motif_to_rgb(motif)
        c_rc = motif_to_rgb(_revcomp(motif))
        assert c_fwd != c_rc
        assert _rgb_dist(c_fwd, c_rc) >= 25.0, (
            f"expected forward vs RC separation >= 25, got {c_fwd} vs {c_rc}"
        )


def test_motif_to_rgb_smooth_for_similar_variants() -> None:
    c_aatgg = motif_to_rgb("AATGG")
    c_agtgg = motif_to_rgb("AGTGG")
    c_ccatt = motif_to_rgb("CCATT")
    assert _rgb_dist(c_aatgg, c_agtgg) < _rgb_dist(c_aatgg, c_ccatt)

    rng = random.Random(1234)
    mon = [rng.choices("ACGT", weights=[30, 20, 20, 30])[0] for _ in range(170)]
    sat = mon + [rng.choice([b for b in "ACGT" if b != x]) if rng.random() < 0.10 else x for x in mon]
    sat_str = "".join(sat)
    mut = list(sat)
    for idx in rng.sample(range(len(mut)), 7):  # ~2% SNPs
        mut[idx] = rng.choice([b for b in "ACGT" if b != mut[idx]])
    mut_str = "".join(mut)
    mean_unrel = (
        sum(
            _rgb_dist(motif_to_rgb(sat_str), motif_to_rgb("".join(rng.choice("ACGT") for _ in range(340))))
            for _ in range(10)
        )
        / 10.0
    )
    assert _rgb_dist(motif_to_rgb(sat_str), motif_to_rgb(mut_str)) < mean_unrel


def test_motif_to_rgb_short_edge_cases_and_readable_gamut() -> None:
    for m in ("A", "C", "G", "T", "AT", "CG", "CAG", "NNNN", "", "aatgg"):
        rgb = motif_to_rgb(m)
        assert len(rgb) == 3
        assert all(isinstance(v, int) and 0 <= v <= 255 for v in rgb)
        assert motif_to_rgb_str(m) == f"{rgb[0]},{rgb[1]},{rgb[2]}"
        if m and m != "NNNN":
            # Avoid invisible near-white, washed-out gray, or near-black in genome browsers
            assert min(rgb) <= 210, f"near-white {rgb} for {m}"
            assert max(rgb) - min(rgb) >= 40, f"low chromatic contrast {rgb} for {m}"
            assert max(rgb) >= 80, f"near-black {rgb} for {m}"
    assert motif_to_rgb("aatgg") == motif_to_rgb("AATGG")
    assert motif_to_rgb("NNNN") == (128, 128, 128)
