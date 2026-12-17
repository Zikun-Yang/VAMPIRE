import polars as pl


def read_tr_file(filepath: str) -> pl.DataFrame:
    """
    Read a tr.tsv file and convert to a Polars DataFrame
    Input:
        filepath: str
    Output:
        df: pl.DataFrame
    """
    df = pl.read_csv(
        filepath,
        separator="\t",
        has_header=True,
        schema_overrides={"chrom": pl.Utf8, "motif": pl.Utf8},
    )

    # convert columns
    df = df.with_columns([
        pl.col("start").cast(pl.Int64),
        pl.col("end").cast(pl.Int64),
        pl.col("period").cast(pl.Float64),
        pl.col("copyNumber").cast(pl.Float64),
    ])

    return df