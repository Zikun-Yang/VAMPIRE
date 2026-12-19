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
    min_smoothness: int = 50,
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
    threads: int = 4,
    gpu: bool = False,
    gpu_strict: bool = False,
) -> PyAnnoResult: ...

class PySimCopy:
    start: int
    end: int
    motif_id: int
    ref_motif: str
    orientation: str
    sequence: str
    cigar: str
    n_sub: int
    n_ins: int
    n_del: int

class PySimBlock:
    start: int
    end: int
    motif_id: int
    motif: str
    orientation: str
    copy_number: float
    ref_length: int
    actual_length: int

class PySimStats:
    total_length: int
    tr_length: int
    n_copies: int
    n_empty_copies: int
    n_ref_bases: int
    n_decisions: int
    n_sub: int
    n_ts: int
    n_tv: int
    n_ins_bases: int
    n_del_bases: int
    n_ins_events: int
    n_del_events: int

class PySimSequence:
    chrom: str
    sequence: str
    tr_start: int
    tr_end: int
    blocks: list[PySimBlock]
    copies: list[PySimCopy]
    stats: PySimStats

class PySimResult:
    sequences: list[PySimSequence]
    stats: PySimStats

def simulate_tr(
    motifs: list[str],
    length: int | None = None,
    copy_number: float | None = None,
    mode: str = "block",
    weights: list[float] | None = None,
    blocks: int | None = None,
    min_block_copies: int = 2,
    pattern: list[tuple[int, bool, float]] | None = None,
    sub_rate: float = 0.0,
    ins_rate: float = 0.0,
    del_rate: float = 0.0,
    indel_ext_prob: float = 0.0,
    max_indel_len: int | None = None,
    ts_tv: float = 0.5,
    keep_nonempty_copy: bool = False,
    revcomp_prob: float = 0.0,
    num_seqs: int = 1,
    length_sd: float = 0.0,
    copy_sd: float = 0.0,
    flank_left: int = 0,
    flank_right: int = 0,
    flank_gc: float = 0.5,
    seed: int = 42,
    name_prefix: str = "sim",
    threads: int = 1,
    collect_copies: bool = True,
) -> PySimResult: ...

def simulate_tr_to_files(
    prefix: str,
    motifs: list[str],
    length: int | None = None,
    copy_number: float | None = None,
    mode: str = "block",
    weights: list[float] | None = None,
    blocks: int | None = None,
    min_block_copies: int = 2,
    pattern: list[tuple[int, bool, float]] | None = None,
    sub_rate: float = 0.0,
    ins_rate: float = 0.0,
    del_rate: float = 0.0,
    indel_ext_prob: float = 0.0,
    max_indel_len: int | None = None,
    ts_tv: float = 0.5,
    keep_nonempty_copy: bool = False,
    revcomp_prob: float = 0.0,
    num_seqs: int = 1,
    length_sd: float = 0.0,
    copy_sd: float = 0.0,
    flank_left: int = 0,
    flank_right: int = 0,
    flank_gc: float = 0.5,
    seed: int = 42,
    name_prefix: str = "sim",
    threads: int = 1,
    one_based: bool = False,
    skip_anno: bool = False,
) -> PySimStats: ...
