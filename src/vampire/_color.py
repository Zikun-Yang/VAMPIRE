from __future__ import annotations

import math
from functools import lru_cache

# Fixed 64-bit SplitMix64 seed ("VAMPIRE1" in ASCII hex) for bit-reproducible
# across-platform, across-run orthogonal projection matrices.
_SEED_U64 = 0x56414D5049524531

_WEIGHT_K1 = math.sqrt(0.20)
_WEIGHT_K3 = math.sqrt(0.30)
_WEIGHT_K5 = math.sqrt(0.50)

_WEIGHT_L3 = math.sqrt(0.375)
_WEIGHT_L5 = math.sqrt(0.625)

_BASE_CODE: dict[str, int] = {
    "A": 0,
    "C": 1,
    "G": 2,
    "T": 3,
}


def _splitmix64(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return state, z


def _build_walsh_k1_matrix() -> tuple[tuple[float, ...], ...]:
    # Exact orthonormal Walsh-Hadamard basis on the 3D zero-mean subspace of R^4
    # (A=0, C=1, G=2, T=3), scaled by sqrt(4 - 1) = sqrt(3):
    #   axis 0 (R/Y skew, strand-flipping): (+1, -1, +1, -1)
    #   axis 1 (M/K skew, strand-flipping): (+1, +1, -1, -1)
    #   axis 2 (GC skew, strand-invariant): (-1, +1, +1, -1)
    s = math.sqrt(3.0) * 0.5
    return (
        (s, -s, s, -s),
        (s, s, -s, -s),
        (-s, s, s, -s),
    )


def _build_centered_ortho_matrix(dim: int, seed_offset: int) -> tuple[tuple[float, ...], ...]:
    state = (_SEED_U64 + seed_offset) & 0xFFFFFFFFFFFFFFFF
    rows: list[list[float]] = []
    for _ in range(3):
        row: list[float] = []
        while len(row) < dim:
            state, z1 = _splitmix64(state)
            state, z2 = _splitmix64(state)
            u1 = ((z1 >> 11) + 1) / (1 << 53)
            u2 = (z2 >> 11) / (1 << 53)
            mag = math.sqrt(-2.0 * math.log(u1))
            ang = 2.0 * math.pi * u2
            row.append(mag * math.cos(ang))
            if len(row) < dim:
                row.append(mag * math.sin(ang))
        mean = sum(row) / dim
        for j in range(dim):
            row[j] -= mean
        rows.append(row)

    # Modified Gram-Schmidt orthonormalization, then scale by sqrt(dim - 1)
    # so unit-sphere vectors in the (dim - 1)-D zero-mean subspace have N(0, 1) marginals.
    scale = math.sqrt(dim - 1)
    ortho: list[tuple[float, ...]] = []
    for r in range(3):
        cur = rows[r]
        for prev in ortho:
            # prev is currently scaled by `scale`, so dot(cur, prev / scale) / scale
            dot = sum(cur[j] * prev[j] for j in range(dim)) / (scale * scale)
            for j in range(dim):
                cur[j] -= dot * prev[j]
        norm = math.sqrt(sum(x * x for x in cur))
        factor = scale / norm if norm > 0.0 else 0.0
        ortho.append(tuple(x * factor for x in cur))
    return tuple(ortho)


_P1 = _build_walsh_k1_matrix()
_P3 = _build_centered_ortho_matrix(64, 3)
_P5 = _build_centered_ortho_matrix(1024, 5)


def _oklab_to_linear_srgb(l_val: float, a_val: float, b_val: float) -> tuple[float, float, float]:
    l_ = l_val + 0.3963377774 * a_val + 0.2158037573 * b_val
    m_ = l_val - 0.1055613458 * a_val - 0.0638541728 * b_val
    s_ = l_val - 0.0894841775 * a_val - 1.2914855480 * b_val
    l = l_ * l_ * l_
    m = m_ * m_ * m_
    s = s_ * s_ * s_
    r = +4.0767416621 * l - 3.3077115913 * m + 0.2309699292 * s
    g = -1.2684380046 * l + 2.6097574011 * m - 0.3413193965 * s
    b = -0.0041960863 * l - 0.7034186147 * m + 1.7076147010 * s
    return r, g, b


def _in_srgb_gamut(r: float, g: float, b: float) -> bool:
    return 0.0 <= r <= 1.0 and 0.0 <= g <= 1.0 and 0.0 <= b <= 1.0


def _to_srgb_byte(c: float) -> int:
    c = 0.0 if c <= 0.0 else (1.0 if c >= 1.0 else c)
    v = 12.92 * c if c <= 0.0031308 else 1.055 * (c ** (1.0 / 2.4)) - 0.055
    return min(255, max(0, round(v * 255.0)))


def _project_sparse_kmer(
    counts: dict[int, int] | list[int],
    p: int,
    dim: int,
    proj: tuple[tuple[float, ...], ...],
) -> tuple[float, float, float]:
    p0, p1, p2 = proj
    d0 = 0.0
    d1 = 0.0
    d2 = 0.0
    sum_sq = 0
    if isinstance(counts, list):
        for idx, cnt in enumerate(counts):
            if cnt:
                sum_sq += cnt * cnt
                d0 += cnt * p0[idx]
                d1 += cnt * p1[idx]
                d2 += cnt * p2[idx]
    else:
        for idx, cnt in counts.items():
            sum_sq += cnt * cnt
            d0 += cnt * p0[idx]
            d1 += cnt * p1[idx]
            d2 += cnt * p2[idx]
    norm_sq = max(0.0, sum_sq / (p * p) - 1.0 / dim)
    if norm_sq <= 1e-18:
        return (0.0, 0.0, 0.0)
    # 1-observation binomial variance shrinkage attenuates flat near-uniform k=1
    # sampling fluctuations on long motifs while leaving skewed repeats untouched.
    reg_sq = (1.0 - 1.0 / dim) / p
    denom = p * math.sqrt(norm_sq + reg_sq)
    return (d0 / denom, d1 / denom, d2 / denom)


@lru_cache(maxsize=65536)
def motif_to_rgb(motif: str) -> tuple[int, int, int]:
    """Map a TR motif sequence to a deterministic, batch-independent RGB triple.

    Uses cyclic-rotation-invariant, strand-sensitive circular multi-scale
    ``(1+3+5)-mer`` embeddings on the centered L2 unit sphere, projected via
    fixed orthonormal matrices into an ``OKLCH -> sRGB`` readable gamut.
    """
    codes = [_BASE_CODE[ch] for ch in motif.upper() if ch in _BASE_CODE]
    p = len(codes)
    if p == 0:
        return (128, 128, 128)

    c1 = [0, 0, 0, 0]
    c3: dict[int, int] = {}
    c5: dict[int, int] = {}

    if p == 1:
        b = codes[0]
        c1[b] = 1
        c3[(b << 4) | (b << 2) | b] = 1
        c5[(b << 8) | (b << 6) | (b << 4) | (b << 2) | b] = 1
    else:
        for i in range(p):
            b0 = codes[i]
            b1 = codes[(i + 1) % p]
            b2 = codes[(i + 2) % p]
            b3 = codes[(i + 3) % p]
            b4 = codes[(i + 4) % p]
            c1[b0] += 1
            k3 = (b0 << 4) | (b1 << 2) | b2
            c3[k3] = c3.get(k3, 0) + 1
            k5 = (k3 << 4) | (b3 << 2) | b4
            c5[k5] = c5.get(k5, 0) + 1

    z1_0, z1_1, z1_2 = _project_sparse_kmer(c1, p, 4, _P1)
    z3_0, z3_1, z3_2 = _project_sparse_kmer(c3, p, 64, _P3)
    z5_0, z5_1, z5_2 = _project_sparse_kmer(c5, p, 1024, _P5)

    z0 = _WEIGHT_K1 * z1_0 + _WEIGHT_K3 * z3_0 + _WEIGHT_K5 * z5_0
    z1 = _WEIGHT_K1 * z1_1 + _WEIGHT_K3 * z3_1 + _WEIGHT_K5 * z5_1
    # Decouple lightness from AT/GC skew by using zero-mean 3/5-mer axes only
    # (0.375 + 0.625 = 1.0 unit variance), so AT-rich satellites stay bright.
    z2 = _WEIGHT_L3 * z3_2 + _WEIGHT_L5 * z5_2

    hue = math.atan2(z1, z0)
    t_light = 0.5 * (1.0 + math.erf(z2 / math.sqrt(2.0)))
    r2 = z0 * z0 + z1 * z1
    u_chroma = 1.0 - math.exp(-0.5 * r2)

    lightness = 0.52 + 0.26 * t_light
    cos_h = math.cos(hue)
    sin_h = math.sin(hue)

    # Binary-search exact sRGB gamut ceiling C_max(L, H), then scale to 80%..98%
    # for crisp, vibrant colors without clipping distortion.
    lo, hi = 0.0, 0.36
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        rt, gt, bt = _oklab_to_linear_srgb(lightness, mid * cos_h, mid * sin_h)
        if _in_srgb_gamut(rt, gt, bt):
            lo = mid
        else:
            hi = mid
    c_final = lo * (0.80 + 0.18 * u_chroma)
    r_lin, g_lin, b_lin = _oklab_to_linear_srgb(lightness, c_final * cos_h, c_final * sin_h)

    return (_to_srgb_byte(r_lin), _to_srgb_byte(g_lin), _to_srgb_byte(b_lin))


def motif_to_rgb_str(motif: str) -> str:
    """Return ``\"R,G,B\"`` BED ``itemRgb`` string for ``motif``."""
    r, g, b = motif_to_rgb(motif)
    return f"{r},{g},{b}"
