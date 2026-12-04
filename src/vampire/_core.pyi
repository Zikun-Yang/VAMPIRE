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
    gpu: bool = False,
    gpu_strict: bool = False,
) -> tuple[list[PyScanHit], PyScanStats]: ...

class PyAnnoMotif:
    id: int
    motif: str
    copy_number: float
    label: str

class PyAnnoDist:
    target: int
    query: int
    distance: int
    is_rc: bool

class PyAnnoRow:
    chrom: str
    length: int
    start: int
    end: int
    motif: str
    orientation: str
    sequence: str
    score: int
    cigar: str

class PyAnnoConciseRow:
    chrom: str
    length: int
    start: int
    end: int
    motif: str
    orientation: str
    copy_number: float
    score: int
    cigar: str

class PyAnnoResult:
    motifs: list[PyAnnoMotif]
    distances: list[PyAnnoDist]
    annotations: list[PyAnnoRow]
    concise: list[PyAnnoConciseRow]
    auto_ksize: int

def cuda_info() -> dict[str, str]: ...
def cyclic_edit_distance(a: str, b: str) -> tuple[int, int]: ...
def phase_difference(a: str, b: str) -> int: ...
def compute_motif_distances(
    motifs: list[tuple[str, float]],
    threads: int = 1,
    gpu: bool = False,
    gpu_strict: bool = False,
) -> list[PyAnnoDist]: ...
def anno_sequences(
    sequences: list[tuple[str, str]],
    ref_motifs: list[tuple[str, str]],
    ksize: int = 9,
    motifnum: int = 100,
    kratio: float = 0.0,
    kmin: int = 1,
    lmin: int | None = None,
    lmax: int | None = None,
    seq_win_size: int = 5000,
    seq_ovlp_size: int = 1000,
    auto: bool = True,
    no_denovo: bool = False,
    force: bool = False,
    reverse: bool = False,
    annotation_min_similarity: float = 0.6,
    finding_min_similarity: float = 0.5,
    match_score: int = 2,
    mismatch_penalty: int = 4,
    gap_open_penalty: int = 7,
    gap_extend_penalty: int = 4,
    threads: int = 1,
    gpu: bool = False,
    gpu_strict: bool = False,
) -> PyAnnoResult: ...
