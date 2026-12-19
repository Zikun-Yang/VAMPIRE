from __future__ import annotations
from typing import TYPE_CHECKING, Literal, Any
from collections.abc import Callable
import numpy as np
from ..pp._markdup import markdup

if TYPE_CHECKING:
    import anndata as ad

import logging

logger = logging.getLogger(__name__)

Metric = str | Callable[[Any], np.ndarray]


def _structural(
    adata: "ad.AnnData",
    aligned_key: str,
) -> np.ndarray:
    """
    Compute pairwise structural distance from aligned motif arrays.

    Gaps (``-``) are used as block delimiters, so copy-number changes that
    insert or delete whole tandem-repeat copies are handled naturally.  The
    distance blends **block-internal motif mismatches** with a **gap penalty**
    for informative positions that fall outside any block.

    Algorithm
    ---------
    1. Split the alignment into gap-delimited blocks.
    2. For each block compute the average normalised motif distance
       ``motif_distance / max(motif_distance)``.
    3. Compute *coverage* = ``total_block_len / total_informative``.
    4. Compute *continuity* = ``max_block_len / total_block_len``.
       One long block gives continuity ≈ 1 (highly reliable); many short
       scattered blocks give continuity ≪ 1 (less reliable).
    5. Adjust coverage downward when continuity is poor:
       ``coverage_adj = coverage * (0.5 + 0.5 * continuity)``.
    6. Auto-tune ``gap_penalty`` from the data as
       ``median(non-zero motif_distance) / max_dist``.
    7. Final distance:

       .. math::

          D = block_{dist} \times coverage_{adj}
              + gap_{penalty} \times (1 - coverage_{adj})

    8. If no overlapping motifs exist at all, ``D = 1.0``.

    The result is bounded in ``[0, 1]``.

    Parameters
    ----------
    adata
        Annotated data with ``uns[f"{aligned_key}_motif_array"]``.
    aligned_key
        Key prefix for aligned arrays in ``adata.uns``.

    Returns
    -------
    np.ndarray
        ``(n, n)`` symmetric distance matrix aligned to ``adata.obs_names``.
    """
    import numpy as np

    aligned: dict[str, list[str]] = adata.uns[f"{aligned_key}_motif_array"]
    ori_key = f"{aligned_key}_orientation_array"
    aligned_ori: dict[str, list[str]] | None = adata.uns.get(ori_key)
    names: list[str] = list(adata.obs_names)

    motif_distance = np.asarray(adata.varp["motif_distance"], dtype=float)
    rc_motif_distance = (
        np.asarray(adata.varp["rc_motif_distance"], dtype=float)
        if "rc_motif_distance" in adata.varp
        else None
    )

    # Check whether any aligned sample actually has reverse-strand ("-") motifs
    has_minus = False
    if aligned_ori is not None:
        for name in names:
            if name in aligned_ori and "-" in aligned_ori[name]:
                has_minus = True
                break

    if has_minus and rc_motif_distance is not None:
        max_dist = float(max(motif_distance.max(), rc_motif_distance.max()))
    else:
        max_dist = float(motif_distance.max())

    # Auto gap_penalty: median non-zero motif distance / max_dist
    # This means "a gap is penalised as much as an average motif mismatch".
    nonzero = motif_distance[motif_distance > 0]
    gap_penalty = (
        float(np.median(nonzero)) / max_dist
        if (len(nonzero) > 0 and max_dist > 0)
        else 0.5
    )

    n = len(names)
    D = np.zeros((n, n), dtype=float)

    for i in range(n):
        seq_i = aligned[names[i]]
        ori_i = (
            aligned_ori[names[i]]
            if (aligned_ori is not None and names[i] in aligned_ori)
            else ["+" if tok != "-" else "-" for tok in seq_i]
        )
        for j in range(i + 1, n):
            seq_j = aligned[names[j]]
            ori_j = (
                aligned_ori[names[j]]
                if (aligned_ori is not None and names[j] in aligned_ori)
                else ["+" if tok != "-" else "-" for tok in seq_j]
            )

            blocks = []
            current = []
            n_both_gap = 0

            for a, oa, b, ob in zip(seq_i, ori_i, seq_j, ori_j):
                if a == "-" and b == "-":
                    n_both_gap += 1
                    continue
                if a == "-" or b == "-":
                    if current:
                        blocks.append(current)
                        current = []
                    continue
                current.append((a, oa, b, ob))

            if current:
                blocks.append(current)

            total_informative = len(seq_i) - n_both_gap

            if total_informative == 0:
                D[i, j] = D[j, i] = 0.0
                continue

            if not blocks:
                # No overlapping motifs at all — maximum structural distance
                D[i, j] = D[j, i] = 1.0
                continue

            total_block_cost = 0.0
            total_block_len = 0
            max_block_len = 0

            for block in blocks:
                block_len = len(block)
                if block_len == 0:
                    continue
                block_cost = 0.0
                for a, oa, b, ob in block:
                    if oa == ob:
                        if a != b and max_dist > 0:
                            block_cost += motif_distance[int(a), int(b)] / max_dist
                    else:
                        if rc_motif_distance is not None:
                            if max_dist > 0:
                                block_cost += min(
                                    rc_motif_distance[int(a), int(b)] / max_dist,
                                    1.0,
                                )
                        else:
                            block_cost += 1.0
                total_block_cost += block_cost
                total_block_len += block_len
                if block_len > max_block_len:
                    max_block_len = block_len

            block_dist = (
                total_block_cost / total_block_len if total_block_len > 0 else 0.0
            )
            coverage = total_block_len / total_informative

            # Continuity: how concentrated the matches are.
            # One long block  -> continuity ≈ 1  (highly reliable)
            # Many short blocks -> continuity low (scattered, less reliable)
            continuity = (
                max_block_len / total_block_len if total_block_len > 0 else 0.0
            )

            # Adjust coverage down when continuity is poor.
            coverage_adj = coverage * (0.5 + 0.5 * continuity)

            D[i, j] = D[j, i] = (
                block_dist * coverage_adj + gap_penalty * (1.0 - coverage_adj)
            )

    return D


def _cnv(
    adata: "ad.AnnData",
) -> np.ndarray:
    """
    Compute pairwise copy-number variation (CNV) distance.

    Uses the absolute difference between per-sample ``copy_number`` values
    stored in ``adata.obs``.  This is intentionally kept as a raw absolute
    difference rather than a normalised metric, because the CNV distance is
    usually fused with other metrics (structural, composition) downstream and
    normalisation is handled at the graph-fusion stage.

    Parameters
    ----------
    adata
        Annotated data with ``obs['copy_number']``.

    Returns
    -------
    np.ndarray
        ``(n, n)`` symmetric distance matrix aligned to ``adata.obs_names``.
    """
    import numpy as np

    copy_numbers: dict[str, float] = adata.obs['copy_number'].to_dict()
    names: list[str] = list(adata.obs_names)

    n = len(names)
    D = np.zeros((n, n), dtype=float)

    for i in range(n):
        for j in range(i + 1, n):
            cn_i = copy_numbers[names[i]]
            cn_j = copy_numbers[names[j]]

            D[i, j] = D[j, i] = abs(cn_i - cn_j)

    return D


def _composition(
    adata: ad.AnnData,
) -> np.ndarray:
    """
    Compute pairwise Jensen-Shannon distance between motif composition vectors.

    Each sample is first row-normalised to a compositional (percentage) vector
    over motifs, then the Jensen-Shannon distance is computed for every pair.
    The metric is bounded in ``[0, 1]``, symmetric, and naturally handles
    zero-abundance motifs.

    Parameters
    ----------
    adata
        Annotated data with motif counts or abundances in ``X``.

    Returns
    -------
    np.ndarray
        ``(n_obs, n_obs)`` symmetric distance matrix aligned to
        ``adata.obs_names``.
    """
    from scipy.spatial.distance import pdist, squareform

    X = adata.X
    if hasattr(X, "toarray"):
        X = X.toarray()
    X = np.asarray(X, dtype=float)

    # Row-normalise to percentages (compositional vectors)
    row_sums = X.sum(axis=1, keepdims=True)
    P = np.divide(X, row_sums, out=np.zeros_like(X), where=row_sums != 0)

    # Jensen-Shannon distance (bounded, symmetric, robust to zeros)
    D = squareform(pdist(P, metric="jensenshannon"))
    D = np.nan_to_num(D, nan=0.0, posinf=0.0, neginf=0.0)

    return D


def _normalize_distance(D: np.ndarray) -> np.ndarray:
    """Rescale a distance matrix to a dimensionless scale.

    Each matrix is divided by the median of its own non-zero off-diagonal
    entries.  The bias towards the median non-zero value rather than the
    mean or the maximum is deliberate: it is robust to outliers and it is the
    convention already used inside :func:`_structural` (whose gap penalty is
    ``median(non-zero motif_distance) / max_dist``).

    The diagonal is excluded from the statistic, and non-finite entries are
    ignored.  A matrix that is zero everywhere (or whose scale degenerates to
    zero) is returned as zeros: such a metric cannot tell any pair apart, so
    it must contribute *no* difference to the fusion rather than ``NaN`` or a
    maximal value.

    Parameters
    ----------
    D
        ``(n, n)`` distance matrix.

    Returns
    -------
    np.ndarray
        ``(n, n)`` matrix in dimensionless units, or zeros if the scale is
        degenerate.
    """
    D = np.asarray(D, dtype=float)
    off_diagonal = ~np.eye(D.shape[0], dtype=bool)
    values = D[off_diagonal]
    values = values[np.isfinite(values)]
    positive = values[values > 0]
    scale = float(np.median(positive)) if positive.size else 0.0
    return D / scale if scale > 0 else np.zeros_like(D)


def _combine_distances(
    dist_mats: dict[str, np.ndarray],
    method: str = "euclid",
) -> np.ndarray:
    """Combine several distance matrices into a single fused distance matrix.

    The metrics are expressed in different units (tandem-repeat copy numbers,
    Jensen-Shannon distances, normalised edit distances), so they are not
    directly comparable.  Each matrix is therefore rescaled onto a common
    dimensionless scale by :func:`_normalize_distance` before the element-wise
    combination.

    Combining in *distance* space is essential.  The metrics are designed to
    have complementary blind spots, so the fusion rule has to be "a pair is
    different as soon as one metric sees a difference".  Because
    ``exp(-x)`` is monotonically decreasing, that rule corresponds to ``max``
    over distances and to ``min`` over similarities -- it is *not* equivalent
    to fusing similarity graphs, where each metric first divides by its own
    per-node local scale ``sigma`` and thereby loses the magnitude of the
    difference.  A metric that is blind to a pair returns ``D == 0``; after
    ``exp(-D / sigma)`` that becomes a similarity of ``1``, i.e. maximum
    similarity, and it then dominates the fused graph.

    Parameters
    ----------
    dist_mats
        Mapping of metric name to ``(n, n)`` distance matrix, all of the same
        shape and aligned to the same samples.
    method
        How to combine the rescaled distances, read literally in distance
        space:

        - ``"euclid"`` (default) -- the Euclidean norm of the vector of
          rescaled differences, ``sqrt(sum_m D_m ** 2)``.  It equals ``"max"``
          when a single metric dominates the difference and approaches
          ``"mean"`` when several metrics are of comparable size.
        - ``"max"`` -- take the largest difference.  A pair counts as
          different as soon as any single metric sees a difference, which is
          the operator matching the complementary-blind-spot design most
          directly: a metric that cannot see the difference contributes ``0``
          and never vetoes it.
        - ``"mean"`` -- average the evidence of the metrics.
        - ``"min"`` -- take the smallest difference, i.e. a pair counts as
          identical whenever any metric is blind to it.

    Returns
    -------
    np.ndarray
        ``(n, n)`` fused distance matrix.  With a single metric the input is
        returned unchanged, so single-metric results are unaffected by the
        rescaling.

    Raises
    ------
    ValueError
        If ``method`` is not one of ``"euclid"``, ``"max"``, ``"mean"`` or
        ``"min"``.
    """
    if len(dist_mats) == 1:
        return next(iter(dist_mats.values()))
    rescaled = [_normalize_distance(D) for D in dist_mats.values()]
    if method == "euclid":
        # Euclidean norm over the per-metric differences.  Non-finite entries
        # propagate, exactly as they do for max/mean/min; silently ignoring
        # them would hide broken distance matrices.
        return np.sqrt(np.sum(np.square(rescaled), axis=0))
    if method == "max":
        return np.max(rescaled, axis=0)
    if method == "mean":
        return np.mean(rescaled, axis=0)
    if method == "min":
        return np.min(rescaled, axis=0)
    raise ValueError(
        f"Unknown fusion method: '{method}'. "
        "Choose from 'euclid', 'max', 'mean' or 'min'."
    )


BUILTIN_METRICS: dict[str, Callable[..., np.ndarray]] = {
    "structural": _structural,
    "cnv": _cnv,
    "composition": _composition,
}


def _ensure_unique_group(adata: ad.AnnData) -> ad.AnnData:
    """Ensure ``adata.obs['unique_group']`` exists and is contiguous ``0..n_unique-1``."""
    if "unique_group" not in adata.obs.columns:
        logger.warning(
            "unique_group not found in adata.obs. "
            "vp.anno.pp.markdup() has not been run. Running it automatically."
        )
        return markdup(adata)
    groups = adata.obs["unique_group"].to_list()
    if set(groups) != set(range(len(set(groups)))):
        logger.info(
            "unique_group is non-contiguous (e.g. after subsetting); re-running markdup()."
        )
        return markdup(adata)
    return adata


def _compress_adata(
    adata: ad.AnnData,
) -> ad.AnnData:
    """
    Compress adata with duplicates into a compressed adata, 
    where each unique group only have one representative sample

    Parameters
    ----------
    adata: ad.AnnData

    Returns
    -------
    ad.AnnData
    """

    name_to_group: dict[str, int] = adata.obs["unique_group"].to_dict()

    groups: list[int] = list(set(name_to_group.values()))
    n_unique: int = len(groups)
    expected = set(range(n_unique))
    actual = set(groups)
    assert actual == expected, (
        "unique_group encoding is invalid.\n"
        f"Expected groups: {expected}\n"
        f"Found groups: {actual}\n"
        f"n_unique (from compressed_adata): {n_unique}\n"
        "Hint: unique_group must be contiguous integers starting from 0. "
        "Run markdup() to encode groups."
    )

    group_to_name: dict[int, str] = {}
    for name, group in name_to_group.items():
        group_to_name.setdefault(group, name)

    # sort by unique_group id (0...n-1)
    unique_names = [
        group_to_name[g]
        for g in sorted(group_to_name)
    ]

    # subset 
    compressed_adata = adata[unique_names, :].copy()

    return compressed_adata


def _expand_matrix(
    adata: ad.AnnData,
    compressed_matrix: np.ndarray,
) -> np.ndarray:
    """
    Expand an n_unique × n_unique matrix computed on compressed_adata
    back to an n_obs × n_obs matrix.

    Parameters
    ----------
    adata
        Original adata containing ``obs['unique_group']``.

    compressed_matrix
        Matrix computed on compressed_adata.
        Shape = (n_unique, n_unique)

    Returns
    -------
    np.ndarray
        Expanded matrix with shape (n_obs, n_obs).
    """
    groups: list[int] = list(adata.obs["unique_group"].to_numpy())
    n_unique: int = len(set(groups))
    expected = set(range(n_unique))
    actual = set(groups)
    assert actual == expected, (
        "unique_group encoding is invalid.\n"
        f"Expected groups: {expected}\n"
        f"Found groups: {actual}\n"
        f"n_unique (from compressed_adata): {n_unique}\n"
        "Hint: unique_group must be contiguous integers starting from 0. "
        "Run markdup() to encode groups."
    )

    groups = adata.obs["unique_group"].to_numpy()

    n_obs = adata.n_obs
    n_unique = compressed_matrix.shape[0]

    if groups.max() + 1 != n_unique:
        raise ValueError(
            f"Incompatible dimensions: "
            f"found {groups.max()+1} groups but "
            f"compressed matrix has shape {compressed_matrix.shape}."
        )

    expanded = compressed_matrix[
        groups[:, None],
        groups[None, :]
    ]

    return expanded


def haplotype_neighbor(
    adata: ad.AnnData,
    *,
    aligned_key: str = "aligned",
    metrics: list[Metric] | None = None,
    k: int | None = None,
    fusion_method: Literal["euclid", "max", "mean", "min"] = "euclid",
    store_key: str = "haplotype",
) -> ad.AnnData:
    """
    Build a fused kNN graph from aligned motif arrays for haplotype analysis.

    Computes the requested pairwise distance matrices from aligned motif
    arrays, combines them in distance space (after median non-zero rescaling),
    converts the combined distance matrix into an order-invariant adaptive
    kNN similarity graph, and stores the connectivities in ``adata.obsp``.

    Parameters
    ----------
    adata : ad.AnnData
        Annotated data with aligned motif arrays (from ``tl.sample_msa()``).
    aligned_key : str
        Key prefix for aligned arrays in ``adata.uns``.
    metrics : list of str or callables
        Distance metrics to compute and fuse. Supported values are
        ``"structural"``, ``"cnv"`` and ``"composition"`` and callable functions.
        Self-defined callables must take ``adata`` as input and return an ``(n, n)``
        distance matrix aligned to ``adata.obs_names``. If ``None``, defaults to
        ``["structural", "cnv", "composition"]``.
    k : int | None
        Number of neighbours for the kNN graph. If ``None``, set to
        ``max(5, min(15, int(sqrt(n_unique))))``, where ``n_unique`` is
        the number of unique sequences after deduplication, and clamped to
        ``min(k, n_unique - 1)``.
    fusion_method : Literal["euclid", "max", "mean", "min"]
        How to combine the metrics, applied in **distance space** after each
        metric has been rescaled by its own median non-zero value.  All four
        operators are read literally in distance space.

        - ``"euclid"`` (default) — the Euclidean norm of the vector of
          rescaled per-metric differences, ``sqrt(sum_m D_m ** 2)``.  It equals
          ``"max"`` when a single metric dominates the difference and
          approaches ``"mean"`` when several metrics are of comparable size.
        - ``"max"`` — the largest difference: a pair counts as different as
          soon as **any** metric sees a difference.  This is the operator that
          matches the complementary-blind-spot design most directly, because a
          metric that cannot see a difference contributes ``0`` and therefore
          never vetoes it.
        - ``"mean"`` — average the evidence of the metrics.
        - ``"min"`` — the smallest difference: a pair counts as identical as
          soon as **any** metric is blind to it.

        On the simulated benchmark grid both ``"euclid"`` and ``"max"`` are
        competitive but in different regimes.  ``"max"`` is the best operator
        when there are few classes separated by a single axis each, but it
        inherits the false positives of the noisiest metric and degrades as the
        number of classes grows; ``"euclid"`` gives the best average recovery
        and the most stable behaviour across the number of classes, which is
        why it is the default.  ``"max"`` can be preferred deliberately when
        the expected haplotypes are few and clearly separated.

        Note the duality with similarity space: because ``exp(-x)`` is
        monotonically decreasing, taking ``max`` over distances is the same as
        taking ``min`` over similarities.  Fusing the *graphs* (i.e. taking
        ``min`` over the similarities of already exponentiated values) is not
        equivalent, because each metric's per-node local scale ``sigma`` is
        applied before the fusion and destroys the relative magnitude of the
        distances.
    store_key
        Key prefix for storing results.

    Returns
    -------
    adata
        Updated in-place with:

        - ``obsp[f"{store_key}_structural_distance"]`` — if requested
        - ``obsp[f"{store_key}_cnv_distance"]`` — if requested
        - ``obsp[f"{store_key}_composition_distance"]`` — if requested
        - ``obsp[f"{store_key}_{func_name}_distance"]`` — for any custom metric provided as a callable
        - ``obsp[f"{store_key}_connectivities"]`` — fused graph
        - ``uns[store_key]`` — parameters and graph statistics

    Examples
    --------
    >>> import vampire as vp
    >>> vp.anno.pl.set_default_plotstyle()
    >>> adata = vp.datasets.wdr7_hprc()
    >>> vp.anno.tl.sample_msa(adata)
    >>> vp.anno.tl.haplotype_neighbor(adata, metrics=["structural", "composition"])

    .. versionchanged:: 0.5
        The metrics are now combined in distance space *before* the kNN graph is
        built, and the default ``fusion_method`` is ``"euclid"`` rather than
        ``"max"``.  Previously each metric was converted into a similarity
        graph using its own per-node local scale and the graphs were fused
        element-wise, which let a metric that is blind to a pair contribute
        maximum similarity to the fused graph.  The previous behaviour can be
        reproduced by passing a custom callable metric that performs the
        graph-level fusion itself.

    .. versionchanged:: 0.5
        The kNN graph now excludes self-distance by masking the diagonal and
        keeps every neighbour tied with the *k*-th nearest distance.  Previously
        the neighbours were taken from ``argsort(D)[:, 1:k+1]``, so with tied
        distances (e.g. integer copy-number differences) the selection depended
        on the row order of the distance matrix, which made the clustering
        depend on the order of samples in the input.
    """
    import numpy as np
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components

    aligned_motifs: dict[str, list[str]] = adata.uns.get(f"{aligned_key}_motif_array")
    if aligned_motifs is None:
        raise KeyError(
            f"Aligned motif array not found at uns['{aligned_key}_motif_array']. "
            f"Run vp.anno.tl.sample_msa() first."
        )

    names = list(adata.obs_names)
    n_obs = len(names)

    if n_obs == 0:
        logger.warning("No samples found in adata. Skipping graph build.")
        return adata

    missing = [name for name in names if name not in aligned_motifs]
    if missing:
        raise KeyError(
            f"Samples {missing[:5]} from adata.obs_names not found in "
            f"uns['{aligned_key}_motif_array']. Re-run vp.anno.tl.sample_msa()."
        )

    if metrics is None:
        metrics = ["structural", "cnv", "composition"]

    # deduplication
    adata = _ensure_unique_group(adata)

    compressed_adata = _compress_adata(adata)
    n_unique = compressed_adata.n_obs
    if n_unique < n_obs:
        logger.info(
            "%d samples collapsed to %d unique sequences. (%d duplicates removed)",
            n_obs,
            n_unique,
            n_obs - n_unique,
        )

    if n_unique == 1:
        logger.info("Only one unique sample available; building trivial 1-node graph.")
        # Validate and resolve metric names, storing zero distance matrices so
        # downstream consumers (e.g. haplotype_distance_heatmap) always work.
        metric_names: list[str] = []
        for m in metrics:
            if callable(m):
                m_name = getattr(m, "__name__", "custom")
            else:
                m_name = str(m).lower()
                if m_name not in ("structural", "cnv", "composition"):
                    raise ValueError(
                        f"Unknown metric '{m}'. Expected 'structural', 'cnv', 'composition', or a callable."
                    )
            metric_names.append(m_name)
            adata.obsp[f"{store_key}_{m_name}_distance"] = np.zeros(
                (n_obs, n_obs), dtype=float
            )
        adata.obsp[f"{store_key}_connectivities"] = csr_matrix(np.ones((n_obs, n_obs)))
        adata.uns[store_key] = {
            "params": {
                "aligned_key": aligned_key,
                "metrics": metric_names,
                "k": 0,
                "fusion_method": fusion_method,
            },
            "stats": {
                "n_connected_components": 1,
                "n_samples": n_obs,
                "n_unique": n_unique,
            },
        }
        return adata

    if k is not None and k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    if k is None:
        k = max(5, min(15, int(np.sqrt(n_unique))))
    k = min(k, n_unique - 1)

    # Parse metrics: resolve names and compute distance matrices
    dist_mats: dict[str, np.ndarray] = {}
    metric_names: list[str] = []

    # Context passed to custom metric callables so they can access
    # haplotype_neighbor parameters by name.
    _metric_context: dict[str, Any] = {
        "aligned_key": aligned_key,
        "k": k,
        "fusion_method": fusion_method,
        "store_key": store_key,
    }

    for m in metrics:
        if callable(m):
            name = getattr(m, "__name__", "custom")
            # Ensure unique name
            base_name = name
            suffix = 1
            while name in metric_names:
                name = f"{base_name}_{suffix}"
                suffix += 1
            metric_names.append(name)

            import inspect

            sig = inspect.signature(m)
            param_names = list(sig.parameters.keys())
            if len(param_names) == 1:
                compressed_D = m(compressed_adata)
            else:
                kwargs = {p: _metric_context[p] for p in param_names[1:] if p in _metric_context}
                compressed_D = m(compressed_adata, **kwargs)
            if compressed_D.shape[0] != n_unique:
                raise ValueError(
                    f"Custom metric '{name}' returned distance matrix with shape "
                    f"{compressed_D.shape}, expected ({n_unique}, {n_unique}). "
                    f"Custom metrics should compute distances on the provided adata."
                )
            dist_mats[name] = compressed_D
            logger.info("Computed custom metric '%s' from callable", name)
        elif isinstance(m, str):
            m_lower = m.lower()
            if m_lower not in BUILTIN_METRICS:
                valid_names = ", ".join(BUILTIN_METRICS.keys())
                raise ValueError(
                    f"Unknown metric '{m}'. Choose from {valid_names} or provide a callable."
                )
            metric_names.append(m_lower)
            match m_lower:
                case "structural":
                    dist_mats[m_lower] = _structural(compressed_adata, aligned_key)
                case "cnv":
                    dist_mats[m_lower] = _cnv(compressed_adata)
                case "composition":
                    dist_mats[m_lower] = _composition(compressed_adata)
            logger.info("Computed built-in metric '%s'", m_lower)
        else:
            raise TypeError(f"Metric must be str or callable, got {type(m)}")

    # Store individual distance matrices (always expand via unique_group so
    # non-identity permutations stay aligned with adata.obs_names even when n_unique == n_obs)
    for metric, D_compressed in dist_mats.items():
        dist_key = f"{store_key}_{metric}_distance"
        D = _expand_matrix(adata, D_compressed)
        adata.obsp[dist_key] = D
        logger.info("Stored %s distance matrix in obsp['%s']", metric, dist_key)

    # Combine the distances first, then build a single adaptive kNN graph.
    # The fusion has to happen in distance space: converting each metric to a
    # similarity graph with its own per-node local scale exp(-D / sigma) first
    # discards the magnitude of the difference, so a metric that is blind to a
    # pair (D == 0) would contribute *maximum* similarity and dominate.
    compressed_D_fused = _combine_distances(dist_mats, method=fusion_method)
    if len(dist_mats) == 1:
        logger.info(
            "Single metric '%s' requested; no distance fusion",
            next(iter(dist_mats)),
        )
    else:
        logger.info(
            "Combined %d distances in distance space using '%s'",
            len(dist_mats),
            fusion_method,
        )
    compressed_A_fused = _symmetrize_graph(
        _distance_to_knn_graph(compressed_D_fused, k), method="union"
    )
    logger.info(
        "Built adaptive kNN graph (k=%d, n=%d): %d undirected edges",
        k,
        n_unique,
        compressed_A_fused.nnz // 2,
    )

    # Check connectivity
    n_components, _ = connected_components(
        compressed_A_fused, directed=False, return_labels=True
    )
    if n_components > 1:
        logger.warning(
            "Fused graph is disconnected (%d components). "
            "Consider increasing k (currently %d).",
            n_components,
            k,
        )

    A_fused = _expand_matrix(adata, compressed_A_fused)
    adata.obsp[f"{store_key}_connectivities"] = A_fused

    adata.uns[store_key] = {
        "params": {
            "aligned_key": aligned_key,
            "metrics": metric_names,
            "k": k,
            "fusion_method": fusion_method,
        },
        "stats": {
            "n_samples": n_obs,
            "n_unique": n_unique,
            "n_connected_components": int(n_components),
        },
    }

    logger.info(
        "Haplotype neighbour graph ready: %d unique nodes, %d edges, %d component(s)",
        n_unique,
        compressed_A_fused.nnz // 2,
        n_components,
    )

    return adata


def haplotype_leiden(
    adata: ad.AnnData,
    resolution: float = 1.0,
    *,
    random_state: int = 0,
    sort_by: str = "sample_size",
    store_key: str = "haplotype",
) -> ad.AnnData:
    """
    Cluster samples into haplotypes using Leiden on the fused graph.

    Reads the fused connectivities built by :func:`haplotype_neighbor`,
    runs the Leiden algorithm, builds a consensus sequence for each
    detected cluster, and stores haplotype labels in ``adata.obs``.

    Parameters
    ----------
    adata
        Annotated data with fused connectivities.
    resolution
        Leiden resolution parameter. Higher values yield more clusters.
    random_state
        Random seed for Leiden.
    sort_by
        How to order the resulting haplotype labels.
        ``"sample_size"`` (default) sorts by the number of samples in
        each cluster (largest → H1).  ``"copy_number"`` sorts by the
        average non-gap motif count per cluster (largest → H1).
    store_key
        Key prefix. Must match the value used in
        :func:`haplotype_neighbor`.

    Returns
    -------
    adata
        Updated in-place with:

        - ``obs[f"{store_key}"]`` — haplotype labels (category)
        - ``uns[f"{store_key}_consensus"]`` — consensus per haplotype

    Examples
    --------
    >>> import vampire as vp
    >>> vp.anno.pl.set_default_plotstyle()
    >>> adata = vp.datasets.wdr7_hprc()
    >>> vp.anno.tl.sample_msa(adata)
    >>> vp.anno.tl.haplotype_neighbor(adata, metrics=["structural", "composition"])
    >>> vp.anno.tl.haplotype_leiden(
    >>>     adata,
    >>>     resolution = 1.0
    >>> )
    """
    import numpy as np
    import pandas as pd

    connectivities_key = f"{store_key}_connectivities"
    if connectivities_key not in adata.obsp:
        raise KeyError(
            f"Fused graph not found at obsp['{connectivities_key}']. "
            f"Run vp.anno.tl.haplotype_neighbor() first."
        )

    adata = _ensure_unique_group(adata)
    n_obs: int = adata.n_obs
    n_unique: int = len(set(adata.obs["unique_group"].to_list()))
    compressed_adata = _compress_adata(adata)
    compressed_A = compressed_adata.obsp[connectivities_key]

    if n_unique == 1:
        labels_unique = np.array([0])
        logger.info("Single unique sample; assigned to haplotype H1")
    else:
        logger.info(
            "Running Leiden clustering (resolution=%.2f, random_state=%d)",
            resolution,
            random_state,
        )
        labels_unique = _leiden_clustering(
            compressed_A, resolution=resolution, random_state=random_state
        )
        logger.info("Leiden found %d cluster(s)", len(np.unique(labels_unique)))

    # Always expand labels via unique_group so non-identity permutations map
    # back to adata.obs_names accurately even when n_unique == n_obs.
    unique_groups = adata.obs["unique_group"].to_numpy(dtype=int)
    labels = labels_unique[unique_groups]
    n = n_obs

    # Build consensus sequences
    neighbor_meta = adata.uns.get(store_key, {})
    aligned_key = neighbor_meta.get("params", {}).get("aligned_key", "aligned")
    aligned_motifs = adata.uns.get(f"{aligned_key}_motif_array")
    obs_names = list(adata.obs_names)

    # ---- Sort haplotype labels ----
    if sort_by is not None and len(np.unique(labels)) > 1:
        unique_labels = sorted(set(labels))

        match sort_by:
            case "sample_size":
                metric = {ul: sum(labels == ul) for ul in unique_labels}
            case "copy_number":
                if aligned_motifs is not None:
                    metric = {}
                    for ul in unique_labels:
                        members = [
                            obs_names[i]
                            for i in range(len(obs_names))
                            if labels[i] == ul and obs_names[i] in aligned_motifs
                        ]
                        avg_len = sum(
                            len([m for m in aligned_motifs[name] if m != "-"])
                            for name in members
                        ) / max(len(members), 1)
                        metric[ul] = avg_len
                else:
                    logger.warning(
                        "Aligned motifs not found; falling back to sample_size for sorting."
                    )
                    metric = {ul: sum(labels == ul) for ul in unique_labels}
            case _:
                raise ValueError(
                    f"sort_by must be 'sample_size' or 'copy_number', got {sort_by}"
                )

        # Sort by metric descending, then by original label for stability
        sorted_labels = sorted(unique_labels, key=lambda ul: (-metric[ul], ul))
        remap = {old: new for new, old in enumerate(sorted_labels)}
        labels = np.array([remap[l] for l in labels])
        logger.info("Sorted haplotypes by %s", sort_by)

    if aligned_motifs is not None:
        valid_pairs = [
            (obs_names[i], labels[i])
            for i in range(len(obs_names))
            if obs_names[i] in aligned_motifs
        ]
        valid_names = [p[0] for p in valid_pairs]
        valid_labels = np.array([p[1] for p in valid_pairs])

        consensus = _build_haplotype_consensus(
            aligned_motifs, valid_labels, valid_names
        )
        adata.uns[f"{store_key}_consensus"] = consensus
        logger.info("Built consensus for %d haplotype(s)", len(consensus))
    else:
        logger.warning(
            "Aligned motifs not found at uns['%s_motif_array']; "
            "skipping consensus build",
            aligned_key,
        )
        adata.uns[f"{store_key}_consensus"] = {}

    # Store labels (1-indexed for display)
    adata.obs[store_key] = pd.Categorical(
        [f"H{int(l) + 1}" for l in labels]
    )

    # Update metadata
    if store_key not in adata.uns:
        adata.uns[store_key] = {}
    adata.uns[store_key].setdefault("params", {})
    adata.uns[store_key].setdefault("stats", {})
    adata.uns[store_key]["params"]["resolution"] = resolution
    adata.uns[store_key]["params"]["random_state"] = random_state
    adata.uns[store_key]["params"]["sort_by"] = sort_by
    adata.uns[store_key]["stats"]["n_clusters"] = len(np.unique(labels))

    cluster_sizes = dict(adata.obs[store_key].value_counts().sort_index())
    cluster_sizes = {k: int(v) for k, v in cluster_sizes.items()}
    logger.info(
        "Haplotype assignment complete: %d sample(s) → %d cluster(s). "
        "Sizes: %s",
        n,
        len(np.unique(labels)),
        dict(cluster_sizes),
    )

    return adata


def haplotype_leiden_res_scan(
    adata: ad.AnnData,
    resolution_min: float = 0.1,
    resolution_max: float = 2.0,
    resolution_step: float = 0.1,
    *,
    random_state: int = 0,
    store_key: str = "haplotype",
) -> float | None:
    """
    Scan Leiden resolution and record cluster counts + modularity.

    Runs Leiden clustering across a resolution grid, computing modularity
    for each resolution.  Results are stored in
    ``uns[f"{store_key}_evaluation"]`` for downstream plotting.

    Parameters
    ----------
    adata
        Annotated data with fused connectivities from
        :func:`haplotype_neighbor`.
    resolution_min
        Lower bound of the resolution scan.
    resolution_max
        Upper bound of the resolution scan.
    resolution_step
        Step size between consecutive resolution values.
    random_state
        Random seed passed to Leiden.
    store_key
        Key prefix. Must match the value used in
        :func:`haplotype_neighbor`.

    Returns
    -------
    best_resolution : float | None
        The resolution with highest modularity score. If no resolution is found, return None.

    Examples
    --------
    >>> import vampire as vp
    >>> vp.anno.pl.set_default_plotstyle()
    >>> adata = vp.datasets.wdr7_hprc()
    >>> vp.anno.tl.sample_msa(adata)
    >>> vp.anno.tl.haplotype_neighbor(adata, metrics=["structural", "composition"])
    >>> vp.anno.tl.haplotype_leiden_res_scan(
    >>>     adata,
    >>>     resolution_min = 0.1,
    >>>     resolution_max = 2.0,
    >>>     resolution_step = 0.1,
    >>> )
    """
    import numpy as np

    if resolution_step <= 0:
        raise ValueError(f"resolution_step must be > 0, got {resolution_step}")
    if resolution_min > resolution_max:
        raise ValueError(
            f"resolution_min ({resolution_min}) must be <= resolution_max ({resolution_max})"
        )

    # deduplication
    adata = _ensure_unique_group(adata)
    compressed_adata = _compress_adata(adata)

    connectivities_key = f"{store_key}_connectivities"
    if connectivities_key not in compressed_adata.obsp:
        raise KeyError(
            f"Fused graph not found at obsp['{connectivities_key}']. "
            f"Run vp.anno.tl.haplotype_neighbor() first."
        )

    A = compressed_adata.obsp[connectivities_key]
    n = A.shape[0]

    if n <= 1:
        logger.warning("Too few samples (%d) for resolution scan. Skipping.", n)
        adata.uns[f"{store_key}_evaluation"] = {
            "resolution_range": [],
            "n_clusters": [],
            "metric": {},
            "params": {
                "resolution_min": resolution_min,
                "resolution_max": resolution_max,
                "resolution_step": resolution_step,
            },
        }
        return None

    try:
        import leidenalg
        import igraph as ig
    except ImportError:
        raise ImportError(
            "haplotype_leiden_res_scan requires 'leidenalg' and 'igraph'. "
            "Install them via: pip install leidenalg igraph"
        )

    g = ig.Graph.Weighted_Adjacency(
        A.toarray().tolist(), mode="undirected", attr="weight"
    )

    resolutions = np.arange(
        resolution_min,
        resolution_max + resolution_step / 2,
        resolution_step,
    )
    resolutions = np.round(resolutions, 6)

    mod_scores: list[float] = []
    k_values: list[int] = []

    for res in resolutions:
        partition = leidenalg.find_partition(
            g,
            leidenalg.RBConfigurationVertexPartition,
            weights="weight",
            resolution_parameter=float(res),
            seed=random_state,
        )
        labels = np.array(partition.membership)
        k = int(len(np.unique(labels)))
        k_values.append(k)

        # standard modularity (resolution-independent)
        mod = g.modularity(labels.tolist(), weights="weight")
        mod_scores.append(float(mod))

    best_mod_idx = int(np.argmax(mod_scores))
    best_mod_res = float(resolutions[best_mod_idx])
    best_mod_score = float(mod_scores[best_mod_idx])

    adata.uns[f"{store_key}_evaluation"] = {
        "resolution_range": resolutions.tolist(),
        "n_clusters": k_values,
        "metric": {
            "name": "modularity",
            "scores": mod_scores,
            "best_resolution": best_mod_res,
            "best_score": best_mod_score,
        },
        "params": {
            "resolution_min": resolution_min,
            "resolution_max": resolution_max,
            "resolution_step": resolution_step,
        },
    }

    logger.info(
        "Resolution scan complete: %d resolutions → best modularity %.3f at res=%.2f (k=%d)",
        len(resolutions),
        best_mod_score,
        best_mod_res,
        k_values[best_mod_idx],
    )

    return best_mod_res


def _distance_to_knn_graph(
    D: np.ndarray,
    k: int,
) -> np.ndarray:
    """Convert a distance matrix to an adaptive kNN similarity graph.

    For each node the local scale ``sigma`` is set to the distance of its
    *k*-th nearest neighbour.  Similarity is ``exp(-D / sigma)``.

    Self-distance is excluded by masking the diagonal rather than by dropping
    the first column of ``argsort``, and **every** neighbour whose distance is
    tied with the *k*-th nearest one is kept.  Both details matter for
    determinism: distances are frequently tied (for example integer
    copy-number differences produce ``copy-number / median`` values that
    repeat), and ``argsort`` resolves ties by position.  Taking a fixed number
    of neighbours from ``argsort`` therefore picks an arbitrary subset of the
    tied candidates depending on the row order of ``D``, which makes the
    graph -- and hence the clustering -- depend on the order of the samples in
    the input.  Selecting by a threshold keeps every tied neighbour and makes
    the graph invariant to that ordering.

    Non-finite distances are treated as infinitely far away and are never
    selected; a node with fewer than *k* finite neighbours simply ends up with
    fewer edges.  Previously such entries propagated to a ``NaN`` similarity,
    which then contaminated the whole fused graph.

    Returns a directed ``csr_matrix``.  Each node has **at least** ``k``
    edges, and more when ties are present at the *k*-th distance.
    """
    import numpy as np
    from scipy.sparse import csr_matrix

    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    if n == 0:
        return csr_matrix((0, 0))
    k = min(int(k), n - 1)

    masked = np.array(D, copy=True)
    masked[~np.isfinite(masked)] = np.inf      # never selected
    np.fill_diagonal(masked, np.inf)           # self-distance excluded

    # Distance to the k-th nearest neighbour.  Ties do not affect this value,
    # so the order statistic can be taken with any sorting algorithm.
    threshold = np.sort(masked, axis=1)[:, k - 1]

    # A node with fewer than k finite neighbours gets an infinite threshold;
    # fall back to the largest finite distance it does have (or 0, in which
    # case the node ends up isolated).
    largest = np.max(np.where(np.isfinite(masked), masked, 0.0), axis=1)
    sigma = np.where(np.isfinite(threshold), threshold, largest)

    cols = [
        np.flatnonzero(np.isfinite(masked[i]) & (masked[i] <= threshold[i]))
        for i in range(n)
    ]
    rows = np.repeat(np.arange(n), [c.size for c in cols])
    cols = np.concatenate(cols)
    vals = np.exp(-masked[rows, cols] / (sigma[rows] + 1e-10))

    return csr_matrix((vals, (rows, cols)), shape=(n, n))


def _symmetrize_graph(
    A: np.ndarray,
    method: str = "union",
) -> np.ndarray:
    """Symmetrise a directed kNN graph.

    ``"union"`` (default) keeps an edge if *either* direction has it.
    ``"intersection"`` keeps an edge only if *both* directions have it.
    """
    if method == "union":
        return A.maximum(A.T)
    elif method == "intersection":
        return A.minimum(A.T)
    else:
        raise ValueError(
            f"method must be 'union' or 'intersection', got '{method}'"
        )


def _leiden_clustering(
    adjacency: np.ndarray,
    resolution: float = 1.0,
    random_state: int = 0,
) -> np.ndarray:
    """Run Leiden community detection on a weighted adjacency matrix.

    Returns 0-indexed cluster labels.
    """
    try:
        import leidenalg
        import igraph as ig
    except ImportError:
        raise ImportError(
            "haplotype_leiden requires 'leidenalg' and 'igraph'. "
            "Install them via: pip install leidenalg igraph"
        )

    A = adjacency.toarray()
    g = ig.Graph.Weighted_Adjacency(
        A.tolist(), mode="undirected", attr="weight"
    )

    partition = leidenalg.find_partition(
        g,
        leidenalg.RBConfigurationVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=random_state,
    )
    return np.array(partition.membership)


def _build_haplotype_consensus(
    aligned_motifs: dict[str, list[str]],
    labels: np.ndarray,
    names: list[str],
) -> dict[str, list[str]]:
    """Build a consensus sequence for each haplotype cluster.

    At each alignment position the most frequent motif among cluster
    members is chosen. Gaps ``"-"`` participate in the vote; ties are
    resolved in favour of the motif seen first.
    """
    from collections import Counter

    consensus: dict[str, list[str]] = {}
    unique_labels = sorted(set(labels))

    # Defensive check: the alignment must be rectangular (all rows equal
    # length). Ragged rows here would surface as a cryptic IndexError below.
    row_lengths = {name: len(aligned_motifs[name]) for name in names}
    if len(set(row_lengths.values())) > 1:
        shortest = sorted(row_lengths, key=row_lengths.get)[:5]
        raise ValueError(
            "Aligned motif array is not rectangular: row lengths are "
            f"{sorted(set(row_lengths.values()))}. "
            f"Shortest rows: {shortest}. "
            "This usually indicates ragged MSA output from sample_msa() "
            "(e.g. samples with extra VNTR copies vs the consensus). "
            "Re-run vp.anno.tl.sample_msa() and check its warnings."
        )

    for h in unique_labels:
        samples_in_h = [
            names[i] for i in range(len(names)) if labels[i] == h
        ]
        if not samples_in_h:
            continue

        seq_len = len(aligned_motifs[samples_in_h[0]])
        h_consensus: list[str] = []

        for pos in range(seq_len):
            motifs = [aligned_motifs[s][pos] for s in samples_in_h]
            h_consensus.append(Counter(motifs).most_common(1)[0][0])

        consensus[f"H{int(h) + 1}"] = h_consensus

    return consensus
