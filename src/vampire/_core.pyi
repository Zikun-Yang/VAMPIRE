class PyScanHit:
    chrom: str
    start: int
    end: int
    period: int
    copy_number: float
    consensus_size: int
    percent_matches: int
    percent_indels: int
    score: int
    nt_counts: list[int]
    entropy: float
    motif: str
    sequence: str
    cigar: str

class PyScanStats:
    n_raw_trs: int
    n_polished_trs: int
    smoothness_histograms: list[tuple[int, list[int]]]

def core_version() -> str: ...
def encode_seq(seq_str: str) -> list[int]: ...
def decode_seq(encoded: list[int]) -> str: ...
def compress_homopolymers(encoded: list[int]) -> tuple[list[int], list[int]]: ...
def reverse_complement(seq_str: str) -> str: ...
def booth_canonicalize(seq_str: str) -> str: ...
def is_periodic_seq(encoded: list[int]) -> tuple[bool, int]: ...
def compressed_distance_array(seq_str: str, k: int, max_dist: int) -> list[float]: ...
def scan_sequences(
    sequences: list[tuple[str, str]],
    ksizes: list[int],
    max_period: int = 1000,
    rolling_win_size: int = 5,
    min_smoothness: int = 60,
    seq_win_size: int = 5000000,
    seq_ovlp_size: int = 100000,
    match_score: int = 2,
    mismatch_penalty: int = 7,
    gap_open_penalty: int = 7,
    gap_extend_penalty: int = 7,
    min_score: int = 50,
    min_copy: float = 1.5,
    secondary: float = 1.0,
    skip_cigar: bool = False,
    threads: int = 8,
    collect_stats: bool = True,
) -> tuple[list[PyScanHit], PyScanStats]: ...
