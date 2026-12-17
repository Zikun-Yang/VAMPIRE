"""Comprehensive verification suite for the upgraded Rust-backed ``vampire generator``.

Covers:
- Exact mathematical & statistical fidelity (sub/ins/del rates, shifted-geometric
  indel lengths, max_indel_len cap, renewal-reward base rates, Ts/Tv, flank GC,
  revcomp probability, motif weights, unbiased 1 bp homopolymer deletions, and
  uniform mutation rate across exact-length sequences without tail padding)
- All 5 multi-motif layout modes (block, ordered, interleaved, hor, pattern)
- Population multi-sequence generation with length_sd / copy_sd and thread-count
  independence
- CLI outputs (FASTA, 0-based/1-based anno.tsv, anno_woMut.tsv, BED6, --skip-anno,
  nested parent dir creation, clean FASTA headers)
- Fail-fast input validation on all invalid parameter combinations
- Performance sanity checks (1 Mb single sequence & 5 Mb multi-sequence batch)
"""

from __future__ import annotations

import math
import re
import subprocess
import sys
import time
from pathlib import Path

import polars as pl
import pytest

from vampire._core import reverse_complement
from vampire._generator import (
    TR_multiMotif,
    TR_singleMotif,
    parse_pattern,
    resolve_mutation_rates,
    run_generator,
    simulate_tr,
)


def _parse_cigar(cigar: str) -> dict[str, int]:
    counts = {"=": 0, "X": 0, "I": 0, "D": 0}
    for num, op in re.findall(r"(\d+)([=XID])", cigar):
        counts[op] += int(num)
    return counts


def _run_cli(args: list[str], cwd: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "vampire.main", *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )


# ---------------------------------------------------------------------------
# 1. Statistical accuracy & parameter-control fidelity
# ---------------------------------------------------------------------------


class TestStatisticalFidelity:
    @pytest.mark.parametrize("indel_ratio", [0.0, 0.2, 0.5, 1.0])
    def test_shortcut_mutation_rate_and_indel_ratio(self, indel_ratio: float):
        r = 0.08
        res = simulate_tr(
            ["ACGTACGTAC"],
            copy_number=40_000,
            mutation_rate=r,
            indel_ratio=indel_ratio,
            seed=101,
            collect_copies=False,
        )
        st = res.stats
        exp_sub = r * (1.0 - indel_ratio)
        exp_ins = r * indel_ratio * 0.5
        exp_del = r * indel_ratio * 0.5

        obs_sub = st.n_sub / st.n_ref_bases
        obs_ins = st.n_ins_bases / st.n_ref_bases
        obs_del = st.n_del_bases / st.n_ref_bases

        assert abs(obs_sub - exp_sub) < 0.0025
        assert abs(obs_ins - exp_ins) < 0.0025
        assert abs(obs_del - exp_del) < 0.0025

    @pytest.mark.parametrize(
        "p_ext,max_len,exp_mean",
        [
            (0.0, None, 1.0),
            (0.5, None, 2.0),
            (0.75, None, 4.0),
            (0.8, 4, (1.0 - 0.8**4) / (1.0 - 0.8)),  # 2.952 bp
        ],
    )
    def test_indel_length_distribution_and_renewal_rates(
        self, p_ext: float, max_len: int | None, exp_mean: float
    ):
        sub_r, ins_r, del_r = 0.04, 0.015, 0.015
        res = simulate_tr(
            ["AACGTTGCAT"],
            copy_number=50_000,  # 500 kb ref
            sub_rate=sub_r,
            ins_rate=ins_r,
            del_rate=del_r,
            indel_ext_prob=p_ext,
            max_indel_len=max_len,
            seed=202,
            collect_copies=True,
        )
        st = res.stats
        denom = 1.0 + del_r * (exp_mean - 1.0)
        exp_sub_bp = sub_r / denom
        exp_ins_bp = ins_r * exp_mean / denom
        exp_del_bp = del_r * exp_mean / denom

        obs_sub_bp = st.n_sub / st.n_ref_bases
        obs_ins_bp = st.n_ins_bases / st.n_ref_bases
        obs_del_bp = st.n_del_bases / st.n_ref_bases
        obs_ins_mean = st.n_ins_bases / st.n_ins_events
        obs_del_mean = st.n_del_bases / st.n_del_events

        assert abs(obs_sub_bp - exp_sub_bp) < 0.0025
        assert abs(obs_ins_bp - exp_ins_bp) < 0.004
        assert abs(obs_del_bp - exp_del_bp) < 0.004
        assert abs(obs_ins_mean - exp_mean) < 0.12
        assert abs(obs_del_mean - exp_mean) < 0.12
        # Length conservation when ins_rate == del_rate
        assert abs(st.tr_length / st.n_ref_bases - 1.0) < 0.01

        if max_len is not None:
            # Verify no single I/D run in CIGAR exceeds max_len when p_ext > 0
            # (Note: adjacent independent insertion events cannot merge because a ref base
            # always separates them; adjacent del runs could touch at very low prob, so check ins.)
            for copy in res.sequences[0].copies[:5000]:
                for num, op in re.findall(r"(\d+)([=XID])", copy.cigar):
                    if op == "I":
                        assert int(num) <= max_len

    def test_asymmetric_ins_del_changes_sequence_length_accurately(self):
        ins_r, del_r, p_ext = 0.06, 0.01, 0.5  # mu = 2.0
        mu = 2.0
        denom = 1.0 + del_r * (mu - 1.0)
        exp_ratio = 1.0 + (ins_r - del_r) * mu / denom

        res = simulate_tr(
            ["ACGTAC"],
            copy_number=50_000,
            ins_rate=ins_r,
            del_rate=del_r,
            indel_ext_prob=p_ext,
            seed=303,
            collect_copies=False,
        )
        obs_ratio = res.stats.tr_length / res.stats.n_ref_bases
        assert abs(obs_ratio - exp_ratio) < 0.01

    @pytest.mark.parametrize("ts_tv,exp_ts_frac", [(0.5, 1 / 3), (1.0, 0.5), (2.0, 2 / 3)])
    def test_ts_tv_ratio_control(self, ts_tv: float, exp_ts_frac: float):
        res = simulate_tr(
            ["ACGTACGT"],
            copy_number=30_000,
            sub_rate=0.1,
            ts_tv=ts_tv,
            seed=404,
            collect_copies=False,
        )
        obs_ts_frac = res.stats.n_ts / res.stats.n_sub
        assert abs(obs_ts_frac - exp_ts_frac) < 0.02

    def test_1bp_homopolymer_unbiased_deletions(self):
        res = simulate_tr(
            ["A"],
            copy_number=100_000,
            ins_rate=0.05,
            del_rate=0.05,
            indel_ext_prob=0.5,
            seed=505,
            collect_copies=False,
        )
        st = res.stats
        assert st.n_empty_copies > 5000
        assert abs(st.tr_length - 100_000) < 2500
        assert abs(st.n_del_bases / st.n_del_events - 2.0) < 0.1

    def test_exact_length_mode_has_no_unmutated_tail_padding(self):
        # Heavy net deletions would force the old generator to pad the tail with 0% mutation copies
        res = simulate_tr(
            ["ACGTAC"],
            length=60_000,
            sub_rate=0.15,
            del_rate=0.15,
            ins_rate=0.0,
            seed=606,
            collect_copies=True,
        )
        seq = res.sequences[0]
        assert len(seq.sequence) == 60_000
        copies = seq.copies
        n = len(copies)
        head = copies[: n // 5]
        tail = copies[-n // 5 :]
        head_sub = sum(c.n_sub for c in head) / sum(len(c.sequence) for c in head)
        tail_sub = sum(c.n_sub for c in tail) / sum(len(c.sequence) for c in tail)
        assert abs(head_sub - tail_sub) < 0.02
        assert tail_sub > 0.10

    def test_keep_nonempty_copy_guarantees_min_1bp(self):
        res = simulate_tr(
            ["AT"],
            copy_number=1000,
            del_rate=0.8,
            keep_nonempty_copy=True,
            seed=707,
            collect_copies=True,
        )
        assert res.stats.n_empty_copies == 0
        assert len(res.sequences[0].copies) == 1000
        assert all(len(c.sequence) >= 1 for c in res.sequences[0].copies)

    @pytest.mark.parametrize("flank_gc", [0.2, 0.5, 0.8])
    def test_flanking_dna_length_and_gc_content(self, flank_gc: float):
        res = simulate_tr(
            ["GGC"],
            copy_number=50,
            flank_left=20_000,
            flank_right=20_000,
            flank_gc=flank_gc,
            seed=808,
            collect_copies=False,
        )
        seq = res.sequences[0]
        assert seq.tr_start == 20_000
        assert seq.tr_end == 20_000 + 150
        assert len(seq.sequence) == 40_150
        flanks = seq.sequence[:20_000] + seq.sequence[seq.tr_end :]
        obs_gc = (flanks.count("G") + flanks.count("C")) / len(flanks)
        assert abs(obs_gc - flank_gc) < 0.015

    def test_revcomp_probability_controls(self):
        # revcomp_prob = 1.0 -> exact reverse complement
        res_rc = simulate_tr(
            ["AACGT"],
            copy_number=10,
            revcomp_prob=1.0,
            seed=909,
        )
        assert res_rc.sequences[0].sequence == reverse_complement("AACGT") * 10
        assert all(c.orientation == "-" for c in res_rc.sequences[0].copies)
        assert all(b.orientation == "-" for b in res_rc.sequences[0].blocks)

        # revcomp_prob = 0.5 over 400 sequences -> ~50% minus
        res_half = simulate_tr(
            ["AACGT"],
            copy_number=5,
            revcomp_prob=0.5,
            num_seqs=400,
            seed=910,
            collect_copies=False,
        )
        minus_frac = sum(1 for s in res_half.sequences if s.blocks[0].orientation == "-") / 400
        assert abs(minus_frac - 0.5) < 0.08


# ---------------------------------------------------------------------------
# 2. Multi-motif layout modes & weights
# ---------------------------------------------------------------------------


class TestLayoutModes:
    def test_ordered_mode_respects_order_and_weights(self):
        res = simulate_tr(
            ["AAA", "CCC", "GGG"],
            copy_number=100,
            mode="ordered",
            weights=[5.0, 3.0, 2.0],
            seed=11,
        )
        blocks = res.sequences[0].blocks
        assert [b.motif for b in blocks] == ["AAA", "CCC", "GGG"]
        assert [round(b.copy_number) for b in blocks] == [50, 30, 20]
        assert res.sequences[0].sequence == "AAA" * 50 + "CCC" * 30 + "GGG" * 20

    def test_block_mode_no_adjacent_same_and_exact_weights_in_expectation(self):
        res = simulate_tr(
            ["AAA", "CCC"],
            copy_number=200,
            mode="block",
            weights=[3.0, 1.0],
            blocks=4,
            min_block_copies=2,
            num_seqs=120,
            seed=22,
            collect_copies=False,
        )
        motif0_copies = 0.0
        motif1_copies = 0.0
        for s in res.sequences:
            assert len(s.blocks) == 4
            for a, b in zip(s.blocks, s.blocks[1:]):
                assert a.motif_id != b.motif_id
            for blk in s.blocks:
                assert blk.copy_number >= 2.0
                if blk.motif_id == 0:
                    motif0_copies += blk.copy_number
                else:
                    motif1_copies += blk.copy_number
        frac0 = motif0_copies / (motif0_copies + motif1_copies)
        assert abs(frac0 - 0.75) < 0.04

    def test_block_mode_length_aligns_non_final_blocks_to_motif_boundary(self):
        res = simulate_tr(
            ["AACG", "TTGC"],
            length=1000,
            mode="block",
            blocks=4,
            seed=33,
        )
        seq = res.sequences[0]
        assert len(seq.sequence) == 1000
        # Non-final blocks must be integer multiples of motif length (4) when mutation_rate = 0
        for blk in seq.blocks[:-1]:
            assert blk.actual_length % 4 == 0
            assert blk.copy_number == float(blk.actual_length // 4)

    def test_interleaved_mode_matches_weights(self):
        res = simulate_tr(
            ["AAAA", "CCCC"],
            copy_number=10_000,
            mode="interleaved",
            weights=[0.8, 0.2],
            seed=44,
        )
        copies = res.sequences[0].copies
        frac0 = sum(1 for c in copies if c.motif_id == 0) / len(copies)
        assert abs(frac0 - 0.8) < 0.02
        # Many switches should occur in interleaved mode
        assert len(res.sequences[0].blocks) > 1000

    def test_hor_mode_forward_and_reverse_complement(self):
        motifs = ["AAAG", "CCCT", "GGGA"]
        res_fwd = simulate_tr(motifs, copy_number=9, mode="hor", revcomp_prob=0.0, seed=55)
        assert res_fwd.sequences[0].sequence == ("AAAG" + "CCCT" + "GGGA") * 3

        res_rc = simulate_tr(motifs, copy_number=9, mode="hor", revcomp_prob=1.0, seed=55)
        expected_rc = reverse_complement(("AAAG" + "CCCT" + "GGGA") * 3)
        assert res_rc.sequences[0].sequence == expected_rc

    def test_pattern_mode_exact_recipe(self):
        res = simulate_tr(
            ["AACG", "TTGG"],
            pattern="0:5,1:3,-0:4",
            seed=66,
        )
        seq = res.sequences[0]
        expected = "AACG" * 5 + "TTGG" * 3 + reverse_complement("AACG") * 4
        assert seq.sequence == expected
        assert [(b.motif_id, b.orientation, b.copy_number) for b in seq.blocks] == [
            (0, "+", 5.0),
            (1, "+", 3.0),
            (0, "-", 4.0),
        ]


# ---------------------------------------------------------------------------
# 3. Population polymorphism, thread determinism, and CIGAR invariants
# ---------------------------------------------------------------------------


class TestPopulationAndDeterminism:
    def test_population_length_sd_and_copy_sd(self):
        res_len = simulate_tr(
            ["GGC"],
            length=1000,
            length_sd=150.0,
            num_seqs=200,
            seed=77,
            threads=4,
            collect_copies=False,
        )
        lengths = [len(s.sequence) for s in res_len.sequences]
        mean_l = sum(lengths) / len(lengths)
        sd_l = math.sqrt(sum((x - mean_l) ** 2 for x in lengths) / len(lengths))
        assert abs(mean_l - 1000.0) < 40.0
        assert abs(sd_l - 150.0) < 35.0
        assert len(set(lengths)) > 50

        res_cp = simulate_tr(
            ["ACGT"],
            copy_number=100.0,
            copy_sd=15.0,
            num_seqs=200,
            seed=78,
            threads=4,
            collect_copies=False,
        )
        copies = [s.blocks[0].copy_number for s in res_cp.sequences]
        mean_c = sum(copies) / len(copies)
        sd_c = math.sqrt(sum((x - mean_c) ** 2 for x in copies) / len(copies))
        assert abs(mean_c - 100.0) < 4.0
        assert abs(sd_c - 15.0) < 3.5

    def test_multithread_bit_exact_determinism(self):
        kwargs = dict(
            motifs=["GGC", "GGT", "GGA"],
            length=2500,
            mode="block",
            sub_rate=0.04,
            ins_rate=0.01,
            del_rate=0.01,
            indel_ext_prob=0.5,
            flank_left=50,
            flank_right=50,
            num_seqs=24,
            length_sd=200.0,
            seed=99,
        )
        r1 = simulate_tr(**kwargs, threads=1)
        r4 = simulate_tr(**kwargs, threads=4)
        for s1, s4 in zip(r1.sequences, r4.sequences):
            assert s1.chrom == s4.chrom
            assert s1.sequence == s4.sequence
            assert [(c.start, c.end, c.cigar) for c in s1.copies] == [
                (c.start, c.end, c.cigar) for c in s4.copies
            ]

    def test_no_seed_collision_across_consecutive_seeds(self):
        s42 = simulate_tr(["GGC", "GGT"], length=1000, mutation_rate=0.1, seed=42)
        s43 = simulate_tr(["GGC", "GGT"], length=1000, mutation_rate=0.1, seed=43)
        assert s42.sequences[0].sequence != s43.sequences[0].sequence
        # Sub-blocks of seed=42 must not equal seed=43's sequence prefix
        assert s42.sequences[0].sequence[200:500] != s43.sequences[0].sequence[200:500]


# ---------------------------------------------------------------------------
# 4. CLI output files, coordinate systems, and clean headers
# ---------------------------------------------------------------------------


class TestCliAndOutputs:
    def test_cli_creates_parent_dirs_clean_headers_and_valid_files(self, tmp_path: Path):
        prefix = tmp_path / "nested" / "sub" / "dataset"
        proc = _run_cli(
            [
                "generator",
                "-m",
                "AACG",
                "TTGC",
                "--mode",
                "ordered",
                "--weights",
                "3",
                "1",
                "-c",
                "40",
                "--sub-rate",
                "0.05",
                "--ins-rate",
                "0.02",
                "--del-rate",
                "0.02",
                "--indel-ext-prob",
                "0.5",
                "--flank-left",
                "100",
                "--flank-right",
                "80",
                "-n",
                "3",
                "-t",
                "2",
                "-s",
                "7",
                "-p",
                str(prefix),
            ],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr

        fa_path = Path(f"{prefix}.fa")
        anno_path = Path(f"{prefix}.anno.tsv")
        womut_path = Path(f"{prefix}.anno_woMut.tsv")
        bed_path = Path(f"{prefix}.bed")
        for p in (fa_path, anno_path, womut_path, bed_path):
            assert p.exists(), f"missing output {p}"

        # Parse FASTA: headers must be clean (no '/') and 60-bp wrapped
        seqs: dict[str, str] = {}
        cur = None
        for line in fa_path.read_text().splitlines():
            if line.startswith(">"):
                cur = line[1:]
                assert "/" not in cur
                seqs[cur] = ""
            else:
                assert len(line) <= 60
                seqs[cur] += line
        assert list(seqs.keys()) == ["dataset_1", "dataset_2", "dataset_3"]

        # Verify anno.tsv schema, slices, and CIGAR invariants (0-based)
        anno = pl.read_csv(anno_path, separator="\t")
        assert anno.columns == [
            "chrom",
            "start",
            "end",
            "motif_id",
            "ref_motif",
            "orientation",
            "sequence",
            "cigar",
            "n_sub",
            "n_ins",
            "n_del",
        ]
        for row in anno.iter_rows(named=True):
            s_slice = seqs[row["chrom"]][row["start"] : row["end"]]
            assert s_slice == row["sequence"]
            cc = _parse_cigar(row["cigar"])
            assert cc["="] + cc["X"] + cc["I"] == len(row["sequence"])
            assert cc["X"] == row["n_sub"]
            assert cc["I"] == row["n_ins"]
            assert cc["D"] == row["n_del"]

        # Verify anno_woMut.tsv
        womut = pl.read_csv(womut_path, separator="\t")
        assert womut.columns == [
            "chrom",
            "start",
            "end",
            "motif_id",
            "motif",
            "orientation",
            "copyNumber",
            "ref_length",
            "actual_length",
        ]
        assert len(womut) == 6  # 3 sequences * 2 ordered blocks

        # Verify BED6 (0-based half-open)
        bed_lines = bed_path.read_text().splitlines()
        assert len(bed_lines) == 3
        for line in bed_lines:
            fields = line.split("\t")
            assert len(fields) == 6
            chrom, start, end = fields[0], int(fields[1]), int(fields[2])
            assert start == 100
            assert end == len(seqs[chrom]) - 80

    def test_cli_1based_coordinates_and_custom_name(self, tmp_path: Path):
        prefix = tmp_path / "onebased"
        proc = _run_cli(
            [
                "generator",
                "-m",
                "ACGT",
                "-c",
                "10",
                "--flank-left",
                "20",
                "--flank-right",
                "20",
                "--name",
                "chr1_TR",
                "--coord-system",
                "1-based",
                "-p",
                str(prefix),
            ],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr

        lines = Path(f"{prefix}.fa").read_text().splitlines()
        assert lines[0] == ">chr1_TR"
        seq = "".join(lines[1:])

        anno = pl.read_csv(f"{prefix}.anno.tsv", separator="\t")
        first = anno.row(0, named=True)
        assert first["start"] == 21
        assert first["end"] == 24
        assert seq[first["start"] - 1 : first["end"]] == first["sequence"]

        # BED must stay 0-based half-open regardless of --coord-system
        bed_fields = Path(f"{prefix}.bed").read_text().strip().split("\t")
        assert int(bed_fields[1]) == 20
        assert int(bed_fields[2]) == 60

    def test_cli_skip_anno_writes_only_fasta(self, tmp_path: Path):
        prefix = tmp_path / "fast_only"
        proc = _run_cli(
            ["generator", "-m", "GGC", "-l", "500", "--skip-anno", "-p", str(prefix)],
            tmp_path,
        )
        assert proc.returncode == 0, proc.stderr
        assert Path(f"{prefix}.fa").exists()
        assert not Path(f"{prefix}.anno.tsv").exists()
        assert not Path(f"{prefix}.anno_woMut.tsv").exists()
        assert not Path(f"{prefix}.bed").exists()


# ---------------------------------------------------------------------------
# 5. Strict parameter validation (fail-fast)
# ---------------------------------------------------------------------------


class TestValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"motifs": []},
            {"motifs": [""]},
            {"motifs": ["ACGN"]},
            {"motifs": ["GGC"], "length": 0},
            {"motifs": ["GGC"], "length": -10},
            {"motifs": ["GGC"], "copy_number": 0},
            {"motifs": ["GGC"], "length": 100, "copy_number": 10},
            {"motifs": ["GGC"], "mutation_rate": -0.1},
            {"motifs": ["GGC"], "mutation_rate": 1.2},
            {"motifs": ["GGC"], "mutation_rate": 0.1, "sub_rate": 0.1},
            {"motifs": ["GGC"], "sub_rate": 0.6, "del_rate": 0.5},
            {"motifs": ["GGC"], "length": 100, "del_rate": 1.0, "ins_rate": 0.0},
            {"motifs": ["GGC"], "indel_ext_prob": -0.1},
            {"motifs": ["GGC"], "indel_ext_prob": 0.95},
            {"motifs": ["GGC"], "max_indel_len": 0},
            {"motifs": ["GGC"], "ts_tv": 0.0},
            {"motifs": ["GGC", "GGT"], "weights": [1.0]},
            {"motifs": ["GGC", "GGT"], "weights": [1.0, 0.0]},
            {"motifs": ["GGC"], "mode": "pattern"},
            {"motifs": ["GGC"], "pattern": "0:10", "length": 100},
            {"motifs": ["GGC"], "pattern": "2:10"},
            {"motifs": ["GGC"], "pattern": "0:-5"},
            {"motifs": ["GGC"], "copy_number": 10, "length_sd": 5.0},
            {"motifs": ["GGC"], "length": 100, "copy_sd": 5.0},
            {"motifs": ["GGC"], "flank_left": -1},
            {"motifs": ["GGC"], "flank_gc": 1.5},
            {"motifs": ["GGC"], "revcomp_prob": 1.5},
            {"motifs": ["GGC"], "seed": -1},
            {"motifs": ["GGC"], "num_seqs": 0},
            {"motifs": ["GGC"], "threads": 0},
        ],
    )
    def test_invalid_inputs_raise_value_error(self, kwargs):
        with pytest.raises(ValueError):
            simulate_tr(**kwargs)

    def test_legacy_classes_validate_inputs(self):
        with pytest.raises(ValueError):
            TR_singleMotif("ACGN", 100, 0.0, 1)
        with pytest.raises(ValueError):
            TR_singleMotif("GGC", 0, 0.0, 1)
        with pytest.raises(ValueError):
            TR_singleMotif("GGC", 100, 1.5, 1)
        with pytest.raises(ValueError):
            TR_multiMotif(["GGC", "ACGN"], 100, 0.0, 1)

    def test_parse_pattern_errors(self):
        with pytest.raises(ValueError):
            parse_pattern("")
        with pytest.raises(ValueError):
            parse_pattern("badtoken")
        with pytest.raises(ValueError):
            parse_pattern("a:10")
        with pytest.raises(ValueError):
            parse_pattern("0:0")

    def test_resolve_mutation_rates_rejects_mixed_mode(self):
        with pytest.raises(ValueError):
            resolve_mutation_rates(mutation_rate=0.05, sub_rate=0.05)


# ---------------------------------------------------------------------------
# 6. Performance sanity checks
# ---------------------------------------------------------------------------


class TestPerformance:
    def test_1mb_single_sequence_fast_streaming_export(self, tmp_path: Path):
        prefix = str(tmp_path / "perf_1mb")
        t0 = time.perf_counter()
        run_generator(
            {
                "motifs": ["GGC"],
                "length": 1_000_000,
                "mutation_rate": 0.05,
                "seed": 42,
                "prefix": prefix,
            }
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 2.0, f"1 Mb generation + full TSV/FASTA export took {elapsed:.3f}s"
        assert Path(f"{prefix}.fa").stat().st_size > 1_000_000

    def test_5mb_population_batch_parallel_export(self, tmp_path: Path):
        prefix = str(tmp_path / "perf_pop")
        t0 = time.perf_counter()
        run_generator(
            {
                "motifs": ["ACGTACGTAC"],
                "length": 50_000,
                "mutation_rate": 0.05,
                "num_seqs": 100,
                "threads": 4,
                "seed": 42,
                "prefix": prefix,
            }
        )
        elapsed = time.perf_counter() - t0
        assert elapsed < 3.0, f"100x50kb generation + full export took {elapsed:.3f}s"
