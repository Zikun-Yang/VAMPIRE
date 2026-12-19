from __future__ import annotations
from typing import TYPE_CHECKING
import polars as pl
import logging
import numpy as np

from vampire._anno import make_raw

if TYPE_CHECKING:
    import numpy as np
    import pandas as pd
    from pathlib import Path
    import anndata as ad

logger = logging.getLogger(__name__)

###
#
# read bed, bedgraph functions
#
###
BEDGRAPH_COLS = {
    "chrom": pl.Utf8,
    "start": pl.Int64,
    "end": pl.Int64,
    "value": pl.Float64,
}

BED_COLS = {
    "chrom": pl.Utf8,
    "start": pl.Int64,
    "end": pl.Int64,
    "name": pl.Utf8,
    "score": pl.Float64,
    "strand": pl.Utf8,
    "thickStart": pl.Int64,
    "thickEnd": pl.Int64,
    "itemRgb": pl.Utf8,
    "blockCount": pl.Int64,
    "blockSizes": pl.Utf8,
    "blockStarts": pl.Utf8,
}

def read_bedgraph(
    bedgraph_file: str,
    columns: dict[str, pl.DataType] = BEDGRAPH_COLS,
) -> pl.LazyFrame:
    """
    Lazily read a BEDGraph file using Polars.

    This function returns a :class:`polars.LazyFrame` and does **not**
    read or parse the file immediately. The file will only be read
    when the lazy query is executed (e.g. via ``collect()``).

    The input file is assumed to be in BEDGraph format with **at least
    four columns**:

    - ``chrom`` (chromosome name)
    - ``start`` (0-based start position)
    - ``end`` (end position, exclusive)
    - ``value`` (value)

    Any additional columns present in the file are preserved and
    automatically assigned standard BEDGraph column names when possible.

    Parameters
    ----------
    bedgraph_file : str
        Path to the input BEDGraph file. Both uncompressed ``.bedgraph`` and
        gzip-compressed ``.bedgraph.gz`` files are supported.

    columns : dict[str, pl.DataType]
        Column names and data types to read.

    Returns
    -------
    polars.LazyFrame
        A lazily-evaluated Polars LazyFrame representing the BEDGraph file
        contents.

    Raises
    ------
    FileNotFoundError
        If the specified BEDGraph file does not exist.
    """
    import polars as pl
    from pathlib import Path
    import warnings

    # check suffix
    bedgraph_path = Path(bedgraph_file)
    if not str(bedgraph_path).endswith(".bedgraph") and not str(bedgraph_path).endswith(".bedgraph.gz"):
        warnings.warn(f"Invalid file suffix: {bedgraph_path}, read anyway...")

    # check file existence
    if not bedgraph_path.exists():
        raise FileNotFoundError(bedgraph_path)
    bedgraph_file = bedgraph_path

    # read bedgraph file
    lf = pl.scan_csv(
        bedgraph_file,
        separator="\t",
        has_header=False,
        comment_prefix="#",
        null_values=".",
    )

    # standard BEDGraph column names
    bedgraph_cols = list(columns.keys())

    # rename columns safely using actual positional names (Polars 1.x uses column_1.., 2.x uses column_0..)
    orig_cols = list(lf.collect_schema().names())
    lf = lf.rename(
        {
            orig_cols[i]: bedgraph_cols[i]
            for i in range(min(len(bedgraph_cols), len(orig_cols)))
        }
    )

    existing_cols = set(lf.collect_schema().names())

    # build cast expressions for existing columns
    cast_exprs = [
        pl.col(col).cast(dtype)
        for col, dtype in columns.items()
        if col in existing_cols
    ]

    lf = lf.with_columns(cast_exprs)

    return lf

def read_bed(
    bed_file: str,
    columns: dict[str, pl.DataType] = BED_COLS,
) -> pl.LazyFrame:
    """
    Lazily read a BED or BED.GZ file using Polars.

    This function returns a :class:`polars.LazyFrame`.

    The input file is assumed to be in BED format with **at least
    three columns**:

    - ``chrom`` (chromosome name)
    - ``start`` (0-based start position)
    - ``end`` (end position, exclusive)

    Any additional columns present in the file are preserved and
    automatically assigned standard BED column names when possible.

    Parameters
    ----------
    bed_file : str
        Path to the input BED file. Both uncompressed ``.bed`` and
        gzip-compressed ``.bed.gz`` files are supported.

    columns : dict[str, pl.DataType]
        Column names and data types to read.

    Returns
    -------
    polars.LazyFrame
        A lazily-evaluated Polars LazyFrame representing the BED file
        contents.

    Raises
    ------
    FileNotFoundError
        If the specified BED file does not exist.
    """
    import polars as pl
    from pathlib import Path
    import warnings

    # check suffix
    bed_path = Path(bed_file)
    if not str(bed_path).endswith(".bed") and not str(bed_path).endswith(".bed.gz"):
        warnings.warn(f"Invalid file suffix: {bed_path}, read anyway...")

    # check file existence
    if not bed_path.exists():
        raise FileNotFoundError(bed_path)
    bed_file = bed_path

    # read bed file
    lf = pl.scan_csv(
        bed_file,
        separator="\t",
        has_header=False,
        comment_prefix="#",
        null_values=".",
    )

    # standard BED column names
    bed_cols = list(columns.keys())

    # rename columns safely using actual positional names (Polars 1.x uses column_1.., 2.x uses column_0..)
    orig_cols = list(lf.collect_schema().names())
    lf = lf.rename(
        {
            orig_cols[i]: bed_cols[i]
            for i in range(min(len(bed_cols), len(orig_cols)))
        }
    )

    existing_cols = set(lf.collect_schema().names())

    # build cast expressions for existing columns
    cast_exprs = [
        pl.col(col).cast(dtype)
        for col, dtype in columns.items()
        if col in existing_cols
    ]

    lf = lf.with_columns(cast_exprs)

    return lf

def read_indexed_bed(
    bed_file: str,
    chrom: str,
    start: int = 0,
    end: int | None = None,
    columns: dict[str, pl.DataType] = BED_COLS,
) -> pl.LazyFrame:
    """
    Read an indexed BED.GZ file using pysam and polars.

    This function queries the requested genomic interval using
    :class:`pysam.TabixFile`, loads the matching records into memory, and
    returns them wrapped as a :class:`polars.LazyFrame` so downstream
    column casting and filtering can be composed lazily.

    The input file is assumed to be in BED format with **at least
    three columns**:

    - ``chrom`` (chromosome name)
    - ``start`` (0-based start position)
    - ``end`` (end position, exclusive)

    Any additional columns present in the file are preserved and
    automatically assigned standard BED column names when possible.

    Parameters
    ----------
    bed_file : str
        Path to the input BED.GZ file.

    chrom : str
        Chromosome (sequence name) to read.

    start : int
        Start coordinate of a region to read. Default is 0.

    end : int | None
        End coordinate of a region to read. Default is ``None`` (to end of chromosome).

    columns : dict[str, pl.DataType]
        Column names and data types to read.

    Returns
    -------
    polars.LazyFrame
        A lazily-evaluated Polars LazyFrame representing the BED file
        contents.

    Raises
    ------
    FileNotFoundError
        If the specified BED file does not exist.
    """
    import polars as pl
    from pathlib import Path
    import warnings
    import pysam
    
    # check suffix
    bed_path = Path(bed_file)
    if not str(bed_path).endswith(".bed.gz"):
        warnings.warn(f"Invalid file suffix: {bed_path}, read anyway...")

    # check file and index existence
    if not bed_path.exists():
        raise FileNotFoundError(bed_path)
    bed_file = bed_path
    index_file = Path(str(bed_file) + ".tbi")
    if not index_file.exists():
        raise FileNotFoundError(index_file)

    empty_frame = pl.DataFrame(
        {col: pl.Series([], dtype=dtype) for col, dtype in columns.items()}
    ).lazy()

    # Open TabixFile in a context manager so the file descriptor is always closed
    # once rows are materialized into the DataFrame.
    with pysam.TabixFile(str(bed_file)) as bed:
        try:
            records = bed.fetch(chrom, start, end)
            first_line = next(records, None)
        except ValueError:
            # pysam raises for a contig that is not present in the index
            logger.debug(f"No BED records in {bed_file} for {chrom}:{start}-{end}")
            return empty_frame
        if first_line is None:
            logger.debug(f"No BED records in {bed_file} for {chrom}:{start}-{end}")
            return empty_frame

        def _parse_bed_row(raw_line: str) -> tuple[str | None, ...]:
            return tuple(
                None if field == "." else field
                for field in raw_line.rstrip("\r\n").split("\t")
            )

        first_row = _parse_bed_row(first_line)
        num_cols = len(first_row)
        base_cols = list(columns.keys())
        if num_cols <= len(base_cols):
            col_names = base_cols[:num_cols]
        else:
            col_names = base_cols + [
                f"column_{i + 1}" for i in range(len(base_cols), num_cols)
            ]

        rows = [first_row]
        for line in records:
            rows.append(_parse_bed_row(line))

        lf = pl.DataFrame(
            rows,
            schema={col: pl.Utf8 for col in col_names},
            orient="row",
        ).lazy()

    existing_cols = set(lf.collect_schema().names())

    # build cast expressions for existing columns
    cast_exprs = [
        pl.col(col).cast(dtype)
        for col, dtype in columns.items()
        if col in existing_cols
    ]

    lf = lf.with_columns(cast_exprs)

    # collect dataframe
    return lf


###
#
# read vampire annotation result (for single TR locus)
#
###
def read_anno(
    file: str,
    use_raw: bool = False,
    match_score: int = 2,
    mismatch_penalty: int = 4,
    gap_open_penalty: int = 7,
    gap_extend_penalty: int = 4,
) -> ad.AnnData:
    """
    Read a VAMPIRE ``anno`` result set into an :class:`anndata.AnnData` object.

    Parameters
    ----------
    file : str
        Path to the input annotation result file, e.g. ``example.annotation.tsv``.
    use_raw : bool, default=False
        Whether to build the motif catalog from the observed copy sequences
        instead of the canonicalized motifs. This preserves rare variants
        but may substantially increase the number of motifs.
    match_score : int, default=2
        Match score used when computing pairwise distances in ``use_raw=True`` mode.
    mismatch_penalty : int, default=4
        Mismatch penalty used when computing pairwise distances in ``use_raw=True`` mode.
    gap_open_penalty : int, default=7
        Gap opening penalty used when computing pairwise distances in ``use_raw=True`` mode.
    gap_extend_penalty : int, default=4
        Gap extension penalty used when computing pairwise distances in ``use_raw=True`` mode.

    Returns
    -------
    anndata.AnnData
        An AnnData object containing the annotation result.
        Each row (obs) is a sample, each column (var) is a motif.
    
    Notes
    -----
    **Indexing:**
        - obs index corresponds to samples (chrom)
        - var index corresponds to motifs
        - X[i, j] aligns with obs[i] and var[j]

    **Structure:**
    ::

        X:
            (n_obs × n_var) motif abundance / copy-number matrix
            X[i, j] = copy number of motif j in chromosome i

        obs:
            Sample metadata (n_obs × metadata)
            - length : int
            - copy_number : float
            - score : int

        var:
            Motif metadata (n_var × metadata)
            - motif : str
            - motif_length : int
            - copy_number : float
            - label : str

        varp:
            Motif-level pairwise relations (n_var × n_var)
            - motif_distance : float64
            - rc_motif_distance : float64

        uns:
            Unstructured genomic annotations (not aligned to X)
            - sequence : dict[str, str]
            - motif_array : dict[str, list[str]]
            - orientation_array : dict[str, list[str]]
            - block_copy_number : dict[str, np.ndarray] (per-block copy numbers; fractional for partial boundary copies)
    """
    import os
    import numpy as np
    import pandas as pd
    import anndata as ad
    from pathlib import Path
    from vampire._report_utils import(
        get_copy_number
    )

    # accept str or os.PathLike (e.g., pathlib.Path)
    file = os.fspath(file)

    # check file existence
    if not file.endswith(".annotation.tsv"):
        raise ValueError(f"Input file should be *.annotation.tsv, but found: {file}")
    prefix_base = file.removesuffix(".annotation.tsv")
    anno_file = Path(file)
    if not anno_file.exists():
        raise FileNotFoundError(anno_file)
    concise_file = Path(f"{prefix_base}.concise.tsv")
    if not concise_file.exists():
        raise FileNotFoundError(concise_file)
    motif_file = Path(f"{prefix_base}.motif.tsv")
    if not motif_file.exists():
        raise FileNotFoundError(motif_file)
    dist_file = Path(f"{prefix_base}.distance.tsv")
    if not dist_file.exists():
        raise FileNotFoundError(dist_file)
    if match_score < 0:
        raise ValueError("match_score must be positive!")
    if mismatch_penalty < 0:
        raise ValueError("mismatch_penalty must be positive!")
    if gap_open_penalty < 0:
        raise ValueError("gap_open_penalty must be positive!")
    if gap_extend_penalty < 0:
        raise ValueError("gap_extend_penalty must be positive!")

    # Explicit schema_overrides prevent Polars from inferring single-copy motif
    # columns (no commas) or numeric FASTA IDs as integers instead of strings.
    anno_df: pl.DataFrame = pl.read_csv(
        anno_file,
        separator="\t",
        has_header=True,
        null_values=".",
        schema_overrides={
            "chrom": pl.Utf8,
            "motif": pl.Utf8,
            "orientation": pl.Utf8,
            "sequence": pl.Utf8,
            "cigar": pl.Utf8,
        },
    )
    concise_df: pl.DataFrame = pl.read_csv(
        concise_file,
        separator="\t",
        has_header=True,
        null_values=".",
        schema_overrides={
            "chrom": pl.Utf8,
            "motif": pl.Utf8,
            "orientation": pl.Utf8,
            "cigar": pl.Utf8,
        },
    )
    motif_df: pl.DataFrame = pl.read_csv(
        motif_file,
        separator="\t",
        has_header=True,
        null_values=".",
        schema_overrides={
            "id": pl.Int64,
            "motif": pl.Utf8,
            "copyNumber": pl.Float64,
            "label": pl.Utf8,
        },
    )
    dist_df: pl.DataFrame = pl.read_csv(
        dist_file,
        separator="\t",
        has_header=True,
        null_values=".",
        schema_overrides={
            "target": pl.Int64,
            "query": pl.Int64,
            "distance": pl.Int64,
            "is_rc": pl.Boolean,
        },
    )

    # apply use_raw, this need to calculate motifs again
    if use_raw:
        anno_df, concise_df, motif_df, dist_df = make_raw(
            anno_df, concise_df, motif_df, dist_df,
            match_score = match_score,
            mismatch_penalty = mismatch_penalty,
            gap_open_penalty = gap_open_penalty,
            gap_extend_penalty = gap_extend_penalty,
        )
    
    # Preserve full table (including unannotated '.' gap rows) for sample order
    # and verbatim original sequences, then filter to annotated rows for X/motifs.
    full_anno_df = anno_df
    anno_df = anno_df.filter(pl.col("motif").is_not_null())

    chrom_order: list[str] = full_anno_df["chrom"].unique(maintain_order=True).to_list()
    order_df: pl.DataFrame = pl.DataFrame(
        {"chrom": chrom_order, "order": list(range(len(chrom_order)))},
        schema={"chrom": pl.Utf8, "order": pl.Int64},
    )

    # make obs and meta information
    obs: pd.DataFrame = (
        concise_df
        .select([
            pl.col("chrom").alias("sample"),
            pl.col("length"),
            pl.col("copyNumber").alias("copy_number"),
            pl.col("score"),
        ])
        .to_pandas()
        .set_index("sample")
    )
    obs = obs.loc[chrom_order] # sort
    logger.debug("obs dataframe is created")

    # make var and meta information
    var: pd.DataFrame = (
        motif_df.select([
            pl.col("id").cast(pl.Utf8),
            pl.col("motif"),
            pl.col("motif").map_elements(lambda x: len(x), return_dtype=pl.Int64).alias("motif_length"),
            pl.col("copyNumber").alias("copy_number"),
            pl.col("label"),
        ])
        .to_pandas()
        .set_index("id")
    )
    var["label"] = var["label"].astype("category")
    motif_order: list[str] = var.index
    logger.debug("var dataframe is created")

    # make X matrix (represent the count of motif in each sample)
    motif2length: dict[str, int] = dict(zip(var.index, var["motif_length"]))
    anno_df: pl.DataFrame = anno_df.with_columns(
        pl.col("motif")
        .cast(pl.Utf8)
        .replace(motif2length)
        .cast(pl.Int64)
        .alias("motif_length")
    )

    # Compute exact unrounded per-block copy numbers directly from (cigar, motif_length)
    # so X.sum(axis=1) matches concise.tsv copyNumber without cumulative rounding drift
    # (even when _raw.annotation.tsv displays copyNumber rounded to 1 decimal place).
    anno_df: pl.DataFrame = anno_df.with_columns(
        pl.struct(["motif_length", "cigar"])
        .map_elements(
            lambda x: get_copy_number(x["cigar"], x["motif_length"], digits=None),
            return_dtype=pl.Float64,
        )
        .alias("copy_number")
    )
    if anno_df.height > 0:
        pivoted_df: pl.DataFrame = anno_df.pivot(
            values="copy_number",
            index="chrom",
            on="motif",
            aggregate_function="sum",
        )
        X_df: pl.DataFrame = (
            order_df
            .join(pivoted_df, on="chrom", how="left")
            .sort("order")
            .drop("order")
            .fill_null(0.0)
        )
    else:
        X_df = order_df.drop("order")
    # _use_raw or unannotated-only inputs may have motifs with no referencing
    # blocks. Ensure the X matrix has exactly the columns declared in var.
    for col in motif_order:
        if col not in X_df.columns:
            X_df = X_df.with_columns(pl.lit(0.0).alias(col))
    X_df = X_df.select(["chrom"] + list(motif_order))
    X: np.ndarray = (
        X_df.drop("chrom").to_numpy().astype(np.float64, copy=False)
        if len(motif_order) > 0
        else np.zeros((len(chrom_order), 0), dtype=np.float64)
    )
    del chrom_order, order_df
    logger.debug("X matrix is created")

    # make anndata object
    adata = ad.AnnData(X = X, obs = obs, var = var)
    logger.debug("anndata object is created")

    # make uns metadata - sequence (verbatim, preserving any unannotated '.' gap bases)
    seq_df: pl.DataFrame = (
        full_anno_df
        .with_columns(pl.col("sequence").fill_null(""))
        .group_by("chrom", maintain_order=True)
        .agg(
            pl.col("sequence").str.join("")
        )
    )
    seq_dict: dict[str, str] = dict(zip(seq_df["chrom"], seq_df["sequence"]))
    adata.uns["sequence"] = {c: seq_dict.get(c, "") for c in adata.obs.index}
    del seq_dict
    logger.debug("added .uns['sequence']")

    # make uns metadata - motif_array
    raw_motif_map: dict[str, str | None] = dict(zip(concise_df["chrom"], concise_df["motif"]))
    adata.uns["motif_array"] = {
        c: [tok for tok in raw_motif_map[c].split(",") if tok and tok != "."]
        if raw_motif_map.get(c)
        else []
        for c in adata.obs.index
    }
    logger.debug("added .uns['motif_array']")

    # make uns metadata - orientation_array
    raw_orient_map: dict[str, str | None] = dict(zip(concise_df["chrom"], concise_df["orientation"]))
    adata.uns["orientation_array"] = {
        c: [tok for tok in raw_orient_map[c].split(",") if tok and tok != "."]
        if raw_orient_map.get(c)
        else []
        for c in adata.obs.index
    }
    logger.debug("added .uns['orientation_array']")

    # make uns metadata - per-block copy numbers for accurate plotting of partial copies
    block_cn_df = (
        anno_df
        .group_by("chrom")
        .agg(pl.col("copy_number"))
    )
    raw_bcn_map: dict[str, list[float]] = {
        chrom: [float(cn) if cn is not None else float("nan") for cn in cns]
        for chrom, cns in zip(block_cn_df["chrom"].to_list(), block_cn_df["copy_number"].to_list())
    }
    adata.uns["block_copy_number"] = {c: raw_bcn_map.get(c, []) for c in adata.obs.index}
    logger.debug("added .uns['block_copy_number']")

    # make varp (pairwise) - motif distance
    n: int = len(var)
    mat_false: np.ndarray = np.zeros((n, n))
    mat_true: np.ndarray = np.zeros((n, n))
    if dist_df.height > 0:
        target_idx: np.ndarray = dist_df["target"].to_numpy()
        query_idx: np.ndarray = dist_df["query"].to_numpy()
        distance: np.ndarray = dist_df["distance"].to_numpy()
        is_rc: np.ndarray = dist_df["is_rc"].to_numpy()
        mat_false[target_idx[~is_rc], query_idx[~is_rc]] = distance[~is_rc]
        mat_false[query_idx[~is_rc], target_idx[~is_rc]] = distance[~is_rc]
        mat_true[target_idx[is_rc], query_idx[is_rc]] = distance[is_rc]
        mat_true[query_idx[is_rc], target_idx[is_rc]] = distance[is_rc]
    adata.varp["motif_distance"] = mat_false
    adata.varp["rc_motif_distance"] = mat_true
    logger.debug("added .varp['motif_distance'] and .varp['rc_motif_distance']")

    return adata