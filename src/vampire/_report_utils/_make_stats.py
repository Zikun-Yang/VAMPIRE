import json
import logging
from pathlib import Path
from datetime import datetime
from importlib.metadata import version
import polars as pl

# plotting
import plotly.graph_objects as go
import vampire as vp

# custom functions
from ._read import (
    read_tr_file,
    read_smoothness_file
)
from ._stats_basic import (
    format_time, 
    get_full_command_line, 
    get_representative_motifs, 
    make_fasta_metainfo, 
    get_number_of_raw_trs, 
    get_number_of_polished_trs, 
    calculate_smoothness_coverage
)
from ._plot import (
    plot_smoothness_score_distribution, 
    plot_tr_distribution, 
    plot_length_period_distribution, 
    plot_entropy_distribution, 
    plot_enriched_motifs_by_tr_count, 
    plot_enriched_motifs_by_copy_number
)
from ._table import (
    prepare_largest_trs_table_data
)

logger = logging.getLogger(__name__)

def make_stats(params: dict) -> dict:
    """
    make stats
    Input:
        params: dict
    Output:
        data: dict
    """
    data: dict[str, object] = {
        "SUBCMD": params["subcommand"],
        "COMMAND": get_full_command_line(),
        "INPUT": params["input"],
        "OUTPUT": params["prefix"],
        "VERSION": version("vampire-tr"),
        "JOB_NAME": params["job_dir"],
        "TIME": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "TOTAL_RUNNING_TIME": format_time(params["time_used"]),
    }
    logger.debug(f"Collected basic information")

    match params["subcommand"]:
        case "scan":
            # read tr annotation results
            scan_tsv = params.get("final_results_path") or f"{params['job_dir']}/final_results.tsv"
            df = read_tr_file(scan_tsv)
            scan_stats = params.get("scan_stats")
            if scan_stats:
                missing_cols = []
                if "entropy" not in df.columns and len(scan_stats.get("entropies", [])) == df.height:
                    missing_cols.append(pl.Series("entropy", scan_stats["entropies"], dtype=pl.Float64))
                if "percentMatches" not in df.columns and len(scan_stats.get("percent_matches", [])) == df.height:
                    missing_cols.append(pl.Series("percentMatches", scan_stats["percent_matches"], dtype=pl.Int64))
                if "percentIndels" not in df.columns and len(scan_stats.get("percent_indels", [])) == df.height:
                    missing_cols.append(pl.Series("percentIndels", scan_stats["percent_indels"], dtype=pl.Int64))
                if missing_cols:
                    df = df.with_columns(missing_cols)
            if "entropy" not in df.columns:
                df = df.with_columns(pl.lit(0.0).alias("entropy"))
            if "percentMatches" not in df.columns:
                df = df.with_columns(pl.lit(100).alias("percentMatches"))
            if "percentIndels" not in df.columns:
                df = df.with_columns(pl.lit(0).alias("percentIndels"))
            df = get_representative_motifs(df)

            if scan_stats and scan_stats.get("smoothness_histograms"):
                smoothness: dict[int, pl.DataFrame] = {}
                for ksize, counts in sorted(scan_stats["smoothness_histograms"].items()):
                    smoothness[int(ksize)] = pl.DataFrame({
                        "score": list(range(len(counts))),
                        "count": [int(c) for c in counts],
                    })
                fasta_metainfo = scan_stats.get("fasta_metainfo") or make_fasta_metainfo(params["input"])
                n_raw_trs = f"{int(scan_stats.get('n_raw_trs', 0)):,}"
                n_polished_trs = f"{int(scan_stats.get('n_polished_trs', 0)):,}"
            else:
                # fallback: read smoothness score from disk (legacy path)
                stats_path = Path(params["job_dir"]) / "stats"
                file_list: list[Path] = list(stats_path.glob("smoothness_distribution_*.txt"))
                ksize_list: list[int] = [int(file.stem.split("_")[-1]) for file in file_list]
                file_ksize_tuple = sorted(zip(file_list, ksize_list), key=lambda x: x[1])
                if not file_ksize_tuple:
                    raise FileNotFoundError(f"No smoothness files found in {stats_path}")
                smoothness = {}
                for file, ksize in file_ksize_tuple:
                    smoothness[ksize] = read_smoothness_file(file)
                fasta_metainfo = make_fasta_metainfo(params["input"])
                n_raw_trs = get_number_of_raw_trs(params["job_dir"])
                n_polished_trs = get_number_of_polished_trs(params["job_dir"])
            logger.debug("Read and processed smoothness score")

            scan_extra = {
                "KSIZES": ", ".join(map(str, params["ksize"])),
                "MAX_PERIOD": params["max_period"],
                "ROLLING_WINDOW_SIZE": params["rolling_win_size"],
                "MIN_SMOOTHNESS_SCORE": params["min_smoothness"],
                "ALIGNMENT_PARAMETERS": f"{params['match_score']}, {params['mismatch_penalty']}, {params['gap_open_penalty']}, {params['gap_extend_penalty']}",
                "MIN_ALIGNMENT_SCORE": params["min_score"],
                "MIN_COPY_NUMBER": params["min_copy"],
                "NUMBER_OF_RAW_TRS": n_raw_trs,
                "NUMBER_OF_POLISHED_TRS": n_polished_trs,
                "NUMBER_OF_FINAL_TRS": f"{df.height:,}",
                "SMOOTHNESS_PLOT": fig_to_html(plot_smoothness_score_distribution(smoothness)),
                "SMOOTHNESS_COVERAGE": calculate_smoothness_coverage(smoothness, params["min_smoothness"]),
                "TR_DISTRIBUTION_PLOT": fig_to_html(plot_tr_distribution(df, fasta_metainfo)),
                "LENGTH_PERIOD_DISTRIBUTION_PLOT": fig_to_html(plot_length_period_distribution(df)),
                "ENTROPY_DISTRIBUTION_PLOT": fig_to_html(plot_entropy_distribution(df)),
                "ENRICHED_MOTIFS_BY_TR_COUNT_PLOT": fig_to_html(plot_enriched_motifs_by_tr_count(df)),
                "ENRICHED_MOTIFS_BY_COPY_NUMBER_PLOT": fig_to_html(plot_enriched_motifs_by_copy_number(df)),
                "LARGEST_TRS_TABLE_DATA": json.dumps(prepare_largest_trs_table_data(df), ensure_ascii=False),
            }
            data.update(scan_extra)
            logger.debug(f"Made scan extra statistics")

        case "anno":
            import anndata as ad
            vp.anno.pl.set_default_plotstyle()
            in_mem = params.get("_adata")
            h5ad_path = Path(f"{params['prefix']}.h5ad")
            if in_mem is not None:
                adata = in_mem
            elif h5ad_path.exists():
                adata = ad.read_h5ad(h5ad_path)
            else:
                # `anno --skip-h5ad` (without `--skip-report`) must still produce
                # a report: rebuild the same AnnData view from the TSV products
                # instead of raising FileNotFoundError on the missing h5ad
                logger.info(
                    f"{h5ad_path} not found (--skip-h5ad); rebuilding stats from TSV products"
                )
                adata = vp.anno.pp.read_anno(f"{params['prefix']}.annotation.tsv")
                adata = vp.anno.pp.markdup(adata)
            sample_order: list[str] = list(adata.obs.sort_values(by="copy_number").index)
            copy_number_list: list[float] = adata.obs["copy_number"]
            anno_extra = {
                "AUTO_MODE": not params["no_auto"],
                "NO_DENOVO_MODE": params["no_denovo"],
                "KSIZE": params["ksize"],
                "KRATIO": params["kratio"],
                "KMIN": params["kmin"],
                "LMIN": params["lmin"],
                "LMAX": params["lmax"],
                "ALIGNMENT_PARAMETERS": f"{params['match_score']}, {params['mismatch_penalty']}, {params['gap_open_penalty']}, {params['gap_extend_penalty']}",
                "REVERSE": params["reverse"],
                "NUMBER_OF_SAMPLES": adata.obs.shape[0],
                "NUMBER_OF_MOTIFS": adata.var.shape[0],
                "MIN_COPY_NUMBER": copy_number_list.min(),
                "MEAN_COPY_NUMBER": round(copy_number_list.mean(), 1),
                "MEDIAN_COPY_NUMBER": round(copy_number_list.median(), 1),
                "MAX_COPY_NUMBER": copy_number_list.max(),
                "WATERFALL_PLOT": fig_to_html(
                    vp.anno.pl.waterfall(
                        adata,
                        sample_order = sample_order,
                        font = dict(size=8),
                        deduplicate = True,
                    )
                ),
            }
            data.update(anno_extra)
            logger.debug(f"Made anno extra statistics")

        case _:
            raise ValueError(f"Invalid subcommand: {params['subcommand']}")
    return data

def fig_to_html(fig: go.Figure) -> str:
    """
    Convert a figure to an HTML string
    Input:
        fig: go.Figure
    Output:
        html_div: str
    """
    fig.update_layout(
        font=dict(
            family="Arial",
            size=14,
            color="black"
        )
    )
    html_div = fig.to_html(full_html=False,
                       include_plotlyjs='cdn',
                       config={"displayModeBar": True,
                               "modeBarButtonsToRemove": ["zoom2d", "pan2d", "select2d", "lasso2d", "zoomIn2d", "zoomOut2d", "autoScale2d"],
                               'toImageButtonOptions': {
                                    'format': 'svg', # one of png, svg, jpeg, webp
                                    'filename': 'report_figure',
                                    'scale': 1 # Multiply title/legend/axis/canvas sizes by this factor
                                },
                               "displaylogo": False,
                               "responsive": True})
    return html_div