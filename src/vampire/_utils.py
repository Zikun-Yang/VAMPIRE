import numpy as np
from typing import Tuple

# Rust core (`vampire._core`, built by maturin). Shared sequence primitives
# (reverse complement, Booth canonicalization, homopolymer compression,
# periodicity check) are implemented once there; the NumPy adapters below
# preserve the existing public Python API (str / np.ndarray).
try:
    from vampire import _core
except ImportError as exc:  # pragma: no cover - depends on the build
    raise ImportError(
        "vampire._core (Rust extension) is missing; build it with "
        "`maturin develop --release` or reinstall the package."
    ) from exc

# 5-state decoding table: index 0-3 are A/C/G/T and index 4 is "anything else".
# Using a 5-entry lookup keeps N (encoded as -1) intact instead of silently
# wrapping around to the last entry ('T').
DECODE_LUT = np.array(['A', 'C', 'G', 'T', 'N'], dtype='<U1')

ENCODE_TABLE = np.full(256, -1, dtype=np.int8)
ENCODE_TABLE[ord('A')] = 0
ENCODE_TABLE[ord('C')] = 1
ENCODE_TABLE[ord('G')] = 2
ENCODE_TABLE[ord('T')] = 3
# lowercase input is accepted and normalized (mirrors vampire_core::seq)
ENCODE_TABLE[ord('a')] = 0
ENCODE_TABLE[ord('c')] = 1
ENCODE_TABLE[ord('g')] = 2
ENCODE_TABLE[ord('t')] = 3


def encode_seq_to_array(seq: str) -> np.ndarray:
    """
    Encode a sequence into a 5-state integer array.
    A=0, C=1, G=2, T=3, N and other invalid characters are encoded as -1.
    Lowercase bases are normalized to their uppercase code. No homopolymer
    compression is performed here (use ``compress_homopolymers`` for that).
    """
    return ENCODE_TABLE[np.frombuffer(seq.encode(), dtype=np.uint8)]


def decode_array_to_seq(encoded_seq: np.ndarray) -> str:
    """
    Decode an encoded sequence into a string.
    0 - 3 map to A, C, G, T; any other value (notably -1) is decoded as 'N'.
    """
    arr = np.asarray(encoded_seq)
    if arr.size == 0:
        return ""
    idx = arr.astype(np.int64, copy=False)
    idx = np.where((idx < 0) | (idx > 3), 4, idx)
    return ''.join(DECODE_LUT[idx])


def rc(seq: str) -> str:
    """
    Reverse complement of a DNA sequence (delegates to vampire._core).

    Complemented bases keep their case; 'N'/'n' are preserved and any other
    byte is mapped to 'N'.
    """
    return _core.reverse_complement(seq)


def canonicalize_motif_str(seq: str) -> str:
    """
    Return the lexicographically smallest cyclic rotation of a motif string
    (Booth's algorithm, delegated to vampire._core).
    """
    return _core.booth_canonicalize(seq)


def compress_homopolymers(encoded_seq: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compress homopolymer runs in an encoded sequence and return compressed sequence with counts.
    """
    arr = np.asarray(encoded_seq, dtype=np.int8)
    if arr.size == 0:
        return np.empty(0, dtype=np.int8), np.empty(0, dtype=np.int32)
    comp, counts = _core.compress_homopolymers(arr.tolist())
    return np.asarray(comp, dtype=np.int8), np.asarray(counts, dtype=np.int32)


def decompress_array(compressed_seq: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """
    Decompress a compressed sequence and counts into an encoded sequence.
    """
    return np.repeat(np.asarray(compressed_seq, dtype=np.int8), np.asarray(counts, dtype=np.int64))


def encode_array_to_int(encoded_seq: np.ndarray) -> int | None:
    """
    Convert an encoded sequence (array) to a 2-bit integer value (A=0, C=1, G=2, T=3).
    Returns None if any element is outside 0..3.
    Raises ValueError if the encoded sequence is empty (k <= 0).
    """
    arr = np.asarray(encoded_seq)
    k = len(arr)
    if k <= 0:
        raise ValueError("encode_array_to_int requires a non-empty encoded sequence (k > 0)")
    if np.any((arr < 0) | (arr > 3)):
        return None
    value = 0
    for b in arr.tolist():
        value = (value << 2) | int(b)
    return value


def decode_int_to_array(value: int, k: int) -> np.ndarray:
    """
    Decode a non-negative 2-bit integer value into an encoded int8 sequence array of length k.
    Raises ValueError if k <= 0 or value < 0.
    """
    if k <= 0:
        raise ValueError("decode_int_to_array requires k > 0")
    if value < 0:
        raise ValueError("decode_int_to_array requires a non-negative integer value")
    arr = np.empty(k, dtype=np.int8)
    val = int(value)
    for i in range(k - 1, -1, -1):
        arr[i] = val & 3
        val >>= 2
    return arr


def canonicalize_motif(encoded_motif: np.ndarray) -> np.ndarray:
    """
    Canonicalize an encoded motif using Booth's algorithm (O(n), delegated to vampire._core).
    Returns the lexicographically smallest cyclic rotation with the same dtype.
    """
    arr = np.asarray(encoded_motif)
    n = len(arr)
    if n == 0:
        return arr.copy()
    if np.all((arr >= 0) & (arr <= 3)):
        canon_str = _core.booth_canonicalize(decode_array_to_seq(arr))
        return encode_seq_to_array(canon_str).astype(arr.dtype, copy=False)

    # Generic fallback for arbitrary non-ACGT integer arrays
    i, j, k = 0, 1, 0
    vals = arr.tolist()
    while i < n and j < n and k < n:
        a = vals[(i + k) % n]
        b = vals[(j + k) % n]
        if a == b:
            k += 1
        elif a > b:
            i = i + k + 1
            if i <= j:
                i = j + 1
            k = 0
        else:
            j = j + k + 1
            if j <= i:
                j = i + 1
            k = 0
    start = i if i < j else j
    return np.roll(arr, -start).copy()


def is_periodic_seq(encoded_seq: np.ndarray) -> Tuple[bool, int]:
    """
    Check if an encoded sequence is strictly periodic (delegated to vampire._core).
    Returns (is_periodic, minimal_period).
    """
    arr = np.asarray(encoded_seq, dtype=np.int8)
    if arr.size == 0:
        return False, 0
    return _core.is_periodic_seq(arr.tolist())
