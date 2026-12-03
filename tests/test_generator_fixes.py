"""Regression tests for the ``vampire generator`` fixes.

Covers: mutations are injected using *reference* template coordinates (indels no
longer shift the lookup), copy numbers above 65,504 no longer overflow to inf,
sub-TRs of a multi-motif TR get independent seeds, and lowercase motifs are
accepted.
"""

from pathlib import Path

import polars as pl
import pytest

import vampire._generator as generator_module
from vampire._generator import TR_multiMotif, TR_singleMotif, run_generator


def _mutation_table(rows):
    return pl.DataFrame(
        {
            "position": [int(r[0]) for r in rows],
            "type": [r[1] for r in rows],
            "shift": [int(r[2]) for r in rows],
        },
        schema={"position": pl.Int64, "type": pl.Utf8, "shift": pl.Int64},
    )


class TestIndelCoordinates:
    def test_mutations_are_looked_up_in_reference_coordinates(self, monkeypatch):
        """Two insertions, one before and one inside the fifth copy.

        Reference layout (motif GGC, 5 copies): 0-3 | 3-6 | 6-9 | 9-12 | 12-15.
        The insertion at reference position 7 belongs to copy 3 (local offset 1),
        the one at reference position 12 to copy 5 (local offset 0). A drifted
        cursor would place the second insertion in copy 4 instead.
        """
        table = _mutation_table([(7, "ins", 1), (12, "ins", 1)])
        monkeypatch.setattr(TR_singleMotif, "build_mutation_table", lambda self: table)

        tr = TR_singleMotif("GGC", 15, 0.0, 42)

        assert tr.sequence == "GGC" + "GGC" + "GGGC" + "GGC" + "GG"
        assert len(tr.sequence) == 15
        # copy 3 (reference 6-9) carries the first insertion
        assert tr.annotation["motif"].to_list()[2] == "GGGC"
        # copy 5 (reference 12-15) carries the second, truncated to the length cap
        assert tr.annotation["motif"].to_list()[4] == "GG"

    def test_indel_heavy_sequence_keeps_length_and_annotation(self):
        tr = TR_singleMotif("GGC", 1500, 0.25, 7)
        assert len(tr.sequence) == 1500
        # validate_annotation already ran in __init__; re-assert the contract
        for start, end, motif, _ in tr.annotation.rows():
            assert tr.sequence[int(start):int(end)] == motif

    def test_mutate_uses_local_coordinates(self):
        from vampire._generator import mutate

        assert mutate("ACGT", _mutation_table([(2, "ins", 1)])) == "ACGGT"
        assert mutate("ACGT", _mutation_table([(2, "del", 0)])) == "ACT"


class TestCopyNumberPrecision:
    def test_large_copy_number_does_not_overflow(self):
        tr = TR_singleMotif("A", 70000, 0.0, 1)
        rep = tr.annotation_woMut["rep"][0]
        assert tr.annotation_woMut.schema["rep"] == pl.Float32
        assert rep == pytest.approx(70000.0)
        assert rep == rep  # not NaN
        assert abs(rep) != float("inf")

    def test_multi_motif_frame_uses_float32(self):
        tr = TR_multiMotif(["GGC", "GGA"], 3000, 0.0, 3)
        assert tr.annotation_woMut.schema["rep"] == pl.Float32
        assert tr.annotation_woMut["rep"].to_list()


class TestSubMotifSeeds:
    def test_each_sub_tr_gets_a_derived_seed(self, monkeypatch):
        seeds = []
        real = generator_module.TR_singleMotif

        class Spy(real):
            def __init__(self, motif, length, mutation_rate, seed):
                seeds.append(seed)
                super().__init__(motif, length, mutation_rate, seed)

        monkeypatch.setattr(generator_module, "TR_singleMotif", Spy)
        TR_multiMotif(["GGC", "GGA", "GGT"], 3000, 0.1, 11)

        assert len(seeds) >= 2
        assert seeds == [11 + i for i in range(len(seeds))]
        assert len(set(seeds)) == len(seeds)

    def test_distinct_seeds_produce_distinct_sequences(self):
        first = TR_singleMotif("GGC", 600, 0.3, 11).sequence
        second = TR_singleMotif("GGC", 600, 0.3, 12).sequence
        assert first != second


class TestLowercaseMotifs:
    def test_single_motif_accepts_lowercase(self):
        tr = TR_singleMotif("ggc", 300, 0.0, 1)
        assert tr.motif == "GGC"
        assert set(tr.sequence) <= set("ACGT")

    def test_multi_motif_accepts_lowercase(self):
        tr = TR_multiMotif(["ggc", "gga"], 600, 0.0, 1)
        assert tr.motif_list == ["GGC", "GGA"]

    def test_run_generator_accepts_lowercase(self, tmp_path):
        prefix = str(tmp_path / "lower")
        run_generator(
            {
                "motifs": ["ggc"],
                "length": 300,
                "mutation_rate": 0.0,
                "seed": 1,
                "prefix": prefix,
            }
        )
        sequence = "".join(Path(f"{prefix}.fa").read_text().splitlines()[1:])
        assert sequence == "GGC" * 100
