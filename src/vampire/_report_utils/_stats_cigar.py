from typing import List, Tuple, Optional
from collections import Counter

def calculate_alignment_metrics(ops: List[str], seq_len: int) -> Tuple[int, int]:
    """
    Calculate the alignment metrics
    Inputs:
        ops : List[str], atomic operations: '=', 'X', 'I', 'D', '/'
        seq_len : int, length of the sequence
    Outputs:
        match_count : int, match percentage
        indel_count : int, indel percentage
    """
    if seq_len <= 0:
        # nothing to express as a percentage; avoid ZeroDivisionError
        return 0, 0

    counts = Counter(ops)
    match_count = float(counts["="]) if "=" in counts else 0.0
    indel_count = 0.0
    if "I" in counts:
        indel_count += counts["I"]
    if "D" in counts:
        indel_count += counts["D"]
    return int(match_count / seq_len * 100), int(indel_count / seq_len * 100)

def ops_to_cigar(ops: List[str], m: int) -> str:
    """
    Convert atomic ops to CIGAR string.
    Inputs:
        ops : List[str]
            atomic operations: '=', 'X', 'I', 'D', '/'
            - '=': match (seq and motif have same base)
            - 'X': mismatch (seq and motif have different bases)
            - 'I': insertion in seq (seq has extra base, motif has gap)
            - 'D': deletion in seq (seq has gap, motif has extra base)
            - '/': motif wrap separator (indicates end of one motif copy)
        m : int, length of the motif
    Outputs:
        cigar : str
            CIGAR string
    Rules:
        '=', 'X', 'I', 'D' are counted independently
        '/' is a standalone separator (motif wrap)
    """
    cigar: List[str] = []
    last_op: Optional[str] = None
    cur_pos: int = 0 # current position in the motif, 0-based
    count: int = 0 # length of the current operation

    for op in ops:
        if last_op is None:
            last_op = op
            if op != 'I':
                cur_pos += 1
            count = 1
        elif op == last_op:
            count += 1
            if op != 'I':
                cur_pos += 1
        else: # a new ops
            cigar.append(f"{count}{last_op}")
            last_op = op
            count = 1
            if op != 'I':
                cur_pos += 1
        # motif wrap
        if cur_pos == m:
            cigar.append(f"{count}{last_op}/")
            last_op = None
            cur_pos = 0
            count = 0
    if last_op is not None:
        cigar.append(f"{count}{last_op}")

    return "".join(cigar)

def get_copy_number(
    cigar: str,
    m: int | None,
    digits: int | None = 1,
) -> float | None:
    """
    Get the copy number of the region
    Inputs:
        cigar : str, CIGAR string with '/' complete-copy separators, '|' partial-copy separators,
            and optional 'H' hard-clipped unaligned motif bases
        m : int | None, length of the motif
        digits : int | None, decimal places to round to (None returns exact float)
    Outputs:
        copy number : float, complete copies + fractional partial copies
    """
    # no motif is annotated here
    if m is None:
        return None

    complete_num: int = 0
    partial_bases: float = 0.0
    cur_bases: float = 0.0
    num: str = ""
    for op in cigar:
        if op.isdigit():
            num += op
        elif op == "/":
            complete_num += 1
            cur_bases = 0.0
            num = ""
        elif op == "|":
            partial_bases += cur_bases
            cur_bases = 0.0
            num = ""
        elif op in ("=", "X", "D"):
            cur_bases += int(num)
            num = ""
        elif op in ("I", "N", "H"):
            num = ""
        else:
            raise ValueError(f"op {op} is invalid!")
    partial_bases += cur_bases

    if m == 0:
        val = float(complete_num)
        return round(val, digits) if digits is not None else val

    val = partial_bases / m + complete_num
    return round(val, digits) if digits is not None else val