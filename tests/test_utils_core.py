"""Unit tests for the shared sequence primitives in ``vampire._utils``.

These cover the Rust-core delegation, the 'N' round-trip regression (N used to
be silently decoded as 'T'), and the integer encode/decode boundary guards.
"""

import numpy as np
import pytest

from vampire import _core
from vampire._utils import (
    canonicalize_motif,
    canonicalize_motif_str,
    compress_homopolymers,
    decode_array_to_seq,
    decode_int_to_array,
    decompress_array,
    encode_array_to_int,
    encode_seq_to_array,
    is_periodic_seq,
    rc,
)

_COMPLEMENT = str.maketrans("ACGTacgt", "TGCAtgca")


def _naive_rc(seq: str) -> str:
    return seq.translate(_COMPLEMENT)[::-1]


def _naive_canonical(seq: str) -> str:
    if not seq:
        return seq
    return min(seq[i:] + seq[:i] for i in range(len(seq)))


class TestEncodeDecode:
    def test_n_round_trip(self):
        seq = "ACGTNACGTN"
        encoded = encode_seq_to_array(seq)
        assert encoded.dtype == np.int8
        assert encoded.tolist() == [0, 1, 2, 3, -1, 0, 1, 2, 3, -1]
        assert decode_array_to_seq(encoded) == seq

    def test_decode_single_n_does_not_become_t(self):
        # regression: lut[-1] used to wrap around to 'T'
        assert decode_array_to_seq(np.array([-1])) == "N"

    def test_decode_invalid_values_become_n(self):
        assert decode_array_to_seq(np.array([0, 1, 2, 3, -1, 7, -5])) == "ACGTNNN"

    def test_decode_empty(self):
        assert decode_array_to_seq(np.array([], dtype=np.int8)) == ""

    def test_lowercase_normalized(self):
        assert encode_seq_to_array("acgtn").tolist() == encode_seq_to_array("ACGTN").tolist()

    def test_unknown_character_is_minus_one(self):
        assert encode_seq_to_array("ACGX")[-1] == -1

    @pytest.mark.parametrize("seq", ["A", "ACGT", "ACGTN", "NNNN", "GATTACA" * 3])
    def test_round_trip(self, seq):
        assert decode_array_to_seq(encode_seq_to_array(seq)) == seq


class TestReverseComplement:
    @pytest.mark.parametrize("seq", ["", "A", "ACGTN", "AATTCCGG", "GATTACA", "acgtn", "NNNN"])
    def test_matches_reference_implementation(self, seq):
        assert rc(seq) == _naive_rc(seq)

    def test_delegates_to_rust_core(self):
        assert _core.core_version()
        assert rc("ACGTN") == _core.reverse_complement("ACGTN")
        assert rc("GATTACA") == "TGTAATC"


class TestCanonicalize:
    @pytest.mark.parametrize("motif", ["", "A", "GATTACA", "TTGG", "ATAT", "ACGTACGT", "ggc"])
    def test_matches_naive_min_rotation(self, motif):
        assert canonicalize_motif_str(motif) == _naive_canonical(motif)

    def test_delegates_to_rust_core(self):
        assert canonicalize_motif_str("GATTACA") == _core.booth_canonicalize("GATTACA")
        assert canonicalize_motif_str("") == ""

    @pytest.mark.parametrize("motif", ["GATTACA", "TTGG", "ATAT", "ACGTACGT", "GGC"])
    def test_encoded_array_variant_agrees(self, motif):
        encoded = encode_seq_to_array(motif)
        canonical = canonicalize_motif(encoded)
        assert decode_array_to_seq(canonical) == canonicalize_motif_str(motif)
        assert len(canonical) == len(encoded)

    def test_is_periodic_seq(self):
        assert is_periodic_seq(encode_seq_to_array("ACGTACGT")) == (True, 4)
        assert is_periodic_seq(encode_seq_to_array("ACGTACGG"))[0] is False
        assert is_periodic_seq(encode_seq_to_array("")) == (False, 0)

    def test_homopolymer_compress_decompress_round_trip(self):
        arr = encode_seq_to_array("AAACCGTNNNAA")
        comp, counts = compress_homopolymers(arr)
        assert comp.dtype == np.int8
        assert counts.dtype == np.int32
        assert decompress_array(comp, counts).tolist() == arr.tolist()
        empty_c, empty_n = compress_homopolymers(np.array([], dtype=np.int8))
        assert len(empty_c) == 0 and len(empty_n) == 0


class TestIntegerBounds:
    def test_round_trip_small_k(self):
        arr = encode_seq_to_array("ACGTA")
        value = encode_array_to_int(arr)
        assert isinstance(value, int)
        assert decode_int_to_array(value, len(arr)).tolist() == arr.tolist()

    def test_round_trip_large_k(self):
        arr = (np.arange(40) % 4).astype(np.int8)
        value = encode_array_to_int(arr)
        assert isinstance(value, int)
        assert decode_int_to_array(value, 40).tolist() == arr.tolist()

    def test_encode_rejects_empty_sequence(self):
        with pytest.raises(ValueError, match="k > 0"):
            encode_array_to_int(np.array([], dtype=np.int8))

    def test_encode_invalid_base_returns_none(self):
        assert encode_array_to_int(np.array([0, -1, 2], dtype=np.int8)) is None
        assert encode_array_to_int(np.array([0, 4, 2], dtype=np.int8)) is None

    @pytest.mark.parametrize("k", [0, -1, -3])
    def test_decode_rejects_non_positive_k(self, k):
        with pytest.raises(ValueError, match="k > 0"):
            decode_int_to_array(0, k)

    def test_decode_rejects_negative_value(self):
        with pytest.raises(ValueError, match="non-negative"):
            decode_int_to_array(-1, 3)
        with pytest.raises(ValueError, match="non-negative"):
            decode_int_to_array(-1, 40)


class TestRustScoringValidation:
    def test_core_rejects_negative_penalties(self):
        with pytest.raises(ValueError, match="match_score"):
            _core.scan_sequences([("s1", "ACGT" * 20)], [3], gap_extend_penalty=-1)
        with pytest.raises(ValueError, match="match_score"):
            _core.anno_sequences([("s1", "ACGT" * 20)], [], match_score=0)
