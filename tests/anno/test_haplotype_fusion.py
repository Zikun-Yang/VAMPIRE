"""Tests for the metric fusion and the kNN graph construction in
``vampire.anno.tl._haplotype``.

Two independent behaviours are covered here.

1. ``_combine_distances`` fuses the metric **distances** (after rescaling each
   one onto a common dimensionless scale) instead of fusing similarity graphs.
   Fusing graphs let a metric that is blind to a pair contribute ``exp(0) = 1``,
   i.e. *maximum* similarity, to the fused result.

2. ``_distance_to_knn_graph`` excludes the self-distance by masking the
   diagonal and keeps every neighbour tied with the *k*-th nearest distance.
   The previous implementation took a fixed number of neighbours from
   ``argsort(D)[:, 1:k+1]``, and since ``argsort`` resolves ties by position the
   selected neighbours -- and therefore the clustering -- depended on the row
   order of the distance matrix.
"""

import warnings

import anndata as ad
import numpy as np
import pytest
from scipy.sparse import csr_matrix

from vampire.anno.tl._haplotype import (
    _combine_distances,
    _cnv,
    _composition,
    _distance_to_knn_graph,
    _normalize_distance,
    _structural,
    _symmetrize_graph,
    haplotype_neighbor,
)


# --------------------------------------------------------------------------- helpers
def _selected(A: csr_matrix) -> list[set[int]]:
    """Column indices selected in each row of a kNN graph, read off the real
    sparsity pattern of the returned matrix."""
    return [
        set(A.indices[A.indptr[i] : A.indptr[i + 1]].tolist())
        for i in range(A.shape[0])
    ]


def _distance_to_knn_graph_legacy(D: np.ndarray, k: int) -> csr_matrix:
    """The pre-0.5 implementation, kept to document the regression it had."""
    D = np.asarray(D, dtype=float)
    n = D.shape[0]
    knn_indices = np.argsort(D, axis=1)[:, 1 : k + 1]
    knn_dists = np.take_along_axis(D, knn_indices, axis=1)
    sigma = knn_dists[:, -1] + 1e-10
    rows = np.repeat(np.arange(n), k)
    vals = np.exp(-knn_dists.ravel() / sigma[rows])
    return csr_matrix((vals, (rows, knn_indices.ravel())), shape=(n, n))


def _is_order_invariant(
    D: np.ndarray, k: int, *, legacy: bool = False, seeds=range(5)
) -> bool:
    """Check that the selected neighbours stay the same, up to a permutation of
    the rows and columns."""
    build = _distance_to_knn_graph_legacy if legacy else _distance_to_knn_graph
    n = D.shape[0]
    base = _selected(build(D, k))
    for seed in seeds:
        p = np.random.default_rng(seed).permutation(n)
        permuted = _selected(build(D[np.ix_(p, p)], k))
        for i in range(n):
            if base[p[i]] != {int(p[j]) for j in permuted[i]}:
                return False
    return True


# --------------------------------------------------------------------------- fixtures
MOTIF_DISTANCE = np.array([[0, 2, 2], [2, 0, 2], [2, 2, 0]], dtype=int)
# All rows must have equal length: `_structural` zips the two motif arrays.
ALIGNED = {
    "s0": ["0", "0", "0", "1", "1", "-"],
    "s1": ["0", "0", "0", "1", "1", "-"],
    "s2": ["0", "0", "0", "0", "1", "-"],
    "s3": ["1", "1", "1", "1", "0", "-"],
    "s4": ["0", "0", "-", "-", "1", "2"],
    "s5": ["2", "2", "2", "0", "0", "0"],
}
COUNTS = np.array(
    [
        [3, 2, 0],
        [3, 2, 0],
        [4, 1, 0],
        [1, 4, 0],
        [2, 1, 1],
        [3, 0, 3],
    ],
    dtype=float,
)


def _toy_adata(unique_group=None) -> ad.AnnData:
    """Small hand-built AnnData holding every field the three built-in metrics
    need.  ``sample_msa`` is deliberately not involved."""
    names = list(ALIGNED)
    n = len(names)
    if unique_group is None:
        unique_group = np.arange(n)
    adata = ad.AnnData(X=COUNTS.copy())
    adata.obs_names = names
    adata.var_names = ["0", "1", "2"]
    adata.obs["copy_number"] = COUNTS.sum(axis=1)
    adata.obs["unique_group"] = np.asarray(unique_group)
    adata.uns["aligned_motif_array"] = {k: list(v) for k, v in ALIGNED.items()}
    adata.varp["motif_distance"] = MOTIF_DISTANCE
    return adata


@pytest.fixture
def toy_adata():
    return _toy_adata()


@pytest.fixture
def tie_free_distance():
    """Continuous symmetric distance matrix without ties: the control case in
    which *every* selection rule is order-invariant."""
    rng = np.random.default_rng(0)
    D = rng.random((12, 12))
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return D


@pytest.fixture
def tied_distance():
    """Symmetric distance matrix with heavy ties, like the integer
    copy-number differences encountered in practice."""
    rng = np.random.default_rng(1)
    D = np.round(rng.random((16, 16)) * 3)
    D = (D + D.T) / 2
    np.fill_diagonal(D, 0.0)
    return D


# --------------------------------------------------------------------- normalisation
class TestNormalizeDistance:
    def test_divides_by_median_non_zero(self):
        D = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, 6.0], [4.0, 6.0, 0.0]])
        out = _normalize_distance(D)
        # non-zero off-diagonal values are {2, 4, 6} -> median 4
        off = ~np.eye(3, dtype=bool)
        assert np.allclose(np.sort(out[off]), [0.5, 0.5, 1.0, 1.0, 1.5, 1.5])
        assert np.allclose(np.diag(out), 0.0)

    def test_identity_when_the_median_is_one(self):
        D = np.array([[0.0, 1.0], [1.0, 0.0]])
        assert np.allclose(_normalize_distance(D), [[0.0, 1.0], [1.0, 0.0]])

    def test_all_zero_returns_zeros_without_warning(self):
        """An all-zero distance matrix means the metric cannot see any pair, so
        it must contribute nothing -- not NaN, and not a maximum."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = _normalize_distance(np.zeros((4, 4)))
        assert out.shape == (4, 4)
        assert np.all(out == 0.0)
        assert np.all(np.isfinite(out))

    def test_non_zero_diagonal_does_not_pollute_the_scale(self):
        """The scale is estimated from off-diagonal entries only, so a custom
        metric with a non-zero diagonal is handled correctly."""
        D = np.array([[100.0, 2.0], [2.0, 100.0]])
        assert np.allclose(_normalize_distance(D), [[50.0, 1.0], [1.0, 50.0]])

    def test_non_finite_entries_are_ignored(self):
        D = np.array([[0.0, 2.0, 4.0], [2.0, 0.0, np.nan], [4.0, np.inf, 0.0]])
        out = _normalize_distance(D)
        assert np.allclose(out[np.isfinite(D)], D[np.isfinite(D)] / 3.0)

    def test_single_pair(self):
        D = np.array([[0.0, 5.0], [5.0, 0.0]])
        assert np.allclose(_normalize_distance(D), [[0.0, 1.0], [1.0, 0.0]])


# --------------------------------------------------------------------------- fusion
class TestCombineDistances:
    @staticmethod
    def _inputs():
        """Two metrics in different units, plus one that is blind everywhere."""
        a = np.array([[0.0, 10.0, 0.0], [10.0, 0.0, 10.0], [0.0, 10.0, 0.0]])
        b = np.array([[0.0, 0.0, 0.2], [0.0, 0.0, 0.2], [0.2, 0.2, 0.0]])
        blind = np.zeros((3, 3))
        return {"a": a, "b": b, "blind": blind}

    def test_max_is_the_element_wise_max_of_the_rescaled_matrices(self):
        out = _combine_distances(self._inputs(), method="max")
        # a / 10 -> {0, 1};  b / 0.2 -> {0, 1};  blind -> 0
        expected = np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
        assert np.allclose(out, expected)

    @staticmethod
    def _overlapping():
        """Two metrics that are both non-zero on the same pair, so that the
        Euclidean norm differs from ``max`` and from ``mean``."""
        a = np.array([[0.0, 2.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        b = np.array([[0.0, 6.0, 0.0], [6.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        return {"a": a, "b": b}

    def test_euclid_is_the_norm_of_the_rescaled_differences(self):
        """Both rescaled metrics give 1 for the (0, 1) pair, so euclid is
        sqrt(2) while max stays at 1 and mean at 1."""
        out = _combine_distances(self._overlapping(), method="euclid")
        assert out[0, 1] == pytest.approx(np.sqrt(2.0))
        assert _combine_distances(self._overlapping(), method="max")[0, 1] == \
            pytest.approx(1.0)
        assert _combine_distances(self._overlapping(), method="mean")[0, 1] == \
            pytest.approx(1.0)

    def test_euclid_equals_max_when_metrics_are_disjoint(self):
        """When at most one metric is non-zero for a pair, no axis is
        reinforced, so the norm collapses onto max."""
        a = np.array([[0.0, 4.0, 0.0], [4.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
        b = np.array([[0.0, 0.0, 8.0], [0.0, 0.0, 0.0], [8.0, 0.0, 0.0]])
        mats = {"a": a, "b": b}
        assert np.allclose(
            _combine_distances(mats, method="euclid"),
            _combine_distances(mats, method="max"),
        )

    def test_euclid_stays_symmetric_non_negative_with_zero_diagonal(self):
        out = _combine_distances(self._inputs(), method="euclid")
        assert np.allclose(out, out.T)
        assert np.all(out >= 0.0)
        assert np.allclose(np.diag(out), 0.0)

    def test_non_finite_entries_propagate_unless_the_whole_metric_is_broken(self):
        """A NaN inside an otherwise usable matrix propagates (broken matrices
        must not be silently repaired).  A metric that is non-finite
        *everywhere* has no usable scale, degenerates to zeros and contributes
        nothing -- the documented behaviour of :func:`_normalize_distance`."""
        partly = {
            "a": np.array([[0.0, np.nan, 2.0], [np.nan, 0.0, 2.0], [2.0, 2.0, 0.0]]),
            "b": np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]]),
        }
        assert np.isnan(_combine_distances(partly, method="euclid")[0, 1])

        hopeless = {
            "a": np.array([[0.0, np.nan], [np.nan, 0.0]]),
            "b": np.array([[0.0, 2.0], [2.0, 0.0]]),
        }
        # `a` degenerates to zeros, so the result is `b` rescaled alone
        assert _combine_distances(hopeless, method="euclid")[0, 1] == pytest.approx(1.0)
        assert _combine_distances(hopeless, method="max")[0, 1] == pytest.approx(1.0)

    def test_blind_metric_never_wins(self):
        """The point of fusing in distance space: a metric with ``D == 0``
        contributes 0 and cannot veto a difference seen by another metric.
        In similarity space the same metric would contribute exp(0) = 1, i.e.
        maximum similarity, and would dominate."""
        out = _combine_distances(self._inputs(), method="max")
        assert out[0, 1] == pytest.approx(1.0)

    def test_mean_and_min(self):
        mats = self._inputs()
        assert _combine_distances(mats, method="mean")[0, 1] == pytest.approx(
            (1.0 + 0.0) / 3.0
        )
        assert _combine_distances(mats, method="min")[0, 1] == pytest.approx(0.0)

    def test_single_metric_returned_unchanged(self):
        D = np.array([[0.0, 7.0], [7.0, 0.0]])
        assert np.array_equal(_combine_distances({"only": D}, method="max"), D)

    def test_unknown_method_raises(self):
        with pytest.raises(ValueError, match="Unknown fusion method"):
            _combine_distances(self._inputs(), method="median")
        # the message must list every accepted value
        with pytest.raises(ValueError, match="euclid.*max.*mean.*min"):
            _combine_distances(self._inputs(), method="median")

    def test_stays_symmetric_with_zero_diagonal(self):
        out = _combine_distances(self._inputs(), method="max")
        assert np.allclose(out, out.T)
        assert np.allclose(np.diag(out), 0.0)


# --------------------------------------------------------------------- kNN graph
class TestDistanceToKnnGraph:
    def test_tie_free_control_is_order_invariant(self, tie_free_distance):
        """Sanity check on the assertion helper itself: with no ties, every
        selection rule is order-invariant."""
        assert _is_order_invariant(tie_free_distance, 4)
        assert _is_order_invariant(tie_free_distance, 4, legacy=True)

    def test_tied_distances_are_order_invariant(self, tied_distance):
        assert _is_order_invariant(tied_distance, 4)

    def test_legacy_selection_was_order_dependent(self, tied_distance):
        """Regression guard documenting why the implementation changed."""
        assert not _is_order_invariant(tied_distance, 4, legacy=True)

    def test_self_is_never_selected(self, toy_adata):
        A = _distance_to_knn_graph(_cnv(toy_adata), 2)
        for i, cols in enumerate(_selected(A)):
            assert i not in cols

    def test_duplicate_rows_do_not_pull_in_self(self):
        """Zero distances to a duplicate tie with the diagonal; the self index
        must still never be selected."""
        A = _distance_to_knn_graph(np.zeros((4, 4)), 2)
        for i, cols in enumerate(_selected(A)):
            assert i not in cols
        assert np.allclose(np.array(A.todense()), 1.0 - np.eye(4))

    def test_ties_grow_the_degree_beyond_k(self):
        """With ties at the k-th distance every tied neighbour is kept, so the
        degree can exceed k."""
        A = _distance_to_knn_graph(np.zeros((5, 5)), 2)
        assert np.all(np.diff(A.indptr) == 4)  # all four non-self nodes

    def test_degree_is_exactly_k_without_ties(self, tie_free_distance):
        A = _distance_to_knn_graph(tie_free_distance, 3)
        assert np.all(np.diff(A.indptr) == 3)

    def test_k_is_clamped_to_n_minus_one(self):
        D = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 1.0], [2.0, 1.0, 0.0]])
        A = _distance_to_knn_graph(D, 99)
        assert A.shape == (3, 3)
        assert np.all(np.diff(A.indptr) == 2)

    def test_two_nodes(self):
        """k is clamped to n-1, so the single pair is connected with
        ``sigma`` equal to their distance."""
        D = np.array([[0.0, 3.0], [3.0, 0.0]])
        A = _distance_to_knn_graph(D, 5)
        assert _selected(A) == [{1}, {0}]
        assert A[0, 1] == pytest.approx(np.exp(-1.0))

    def test_non_finite_entries_do_not_produce_nan(self):
        D = np.array([[0.0, 1.0, np.inf], [1.0, 0.0, 2.0], [np.inf, 2.0, 0.0]])
        A = _distance_to_knn_graph(D, 2)
        assert np.all(np.isfinite(A.data))
        assert _selected(A)[0] == {1}  # only node 1 is reachable from node 0

    @pytest.mark.parametrize(
        "matrix",
        [
            np.full((3, 3), np.inf),  # nothing is reachable
            np.array([[0.0, np.nan], [np.nan, 0.0]]),  # NaN is not reachable
            np.zeros((1, 1)),  # single node
            np.zeros((0, 0)),  # empty input
        ],
        ids=["all_inf", "all_nan", "single_node", "empty"],
    )
    def test_degenerate_inputs_do_not_raise(self, matrix):
        """Degenerate and non-finite inputs must degrade to an empty graph
        instead of raising or producing NaN weights."""
        A = _distance_to_knn_graph(matrix, 3)
        assert A.shape == (matrix.shape[0], matrix.shape[0])
        assert np.all(np.isfinite(A.data))
        assert A.nnz == 0

    def test_knn_graph_is_invariant_to_a_global_scale(self, tie_free_distance):
        """A global factor on the distances must not change the graph.

        This is what makes the absolute scale of ``euclid`` -- which grows with
        the number of metrics, unlike ``max`` -- harmless downstream.
        """
        A1 = _distance_to_knn_graph(tie_free_distance, 3)
        A2 = _distance_to_knn_graph(2.5 * tie_free_distance, 3)
        assert [sorted(s) for s in _selected(A1)] == [
            sorted(s) for s in _selected(A2)
        ]
        assert np.allclose(A1.toarray(), A2.toarray(), atol=1e-6)

    def test_sigma_uses_the_kth_distance(self):
        D = np.array([[0.0, 1.0, 3.0], [1.0, 0.0, 4.0], [3.0, 4.0, 0.0]])
        dense = np.array(_distance_to_knn_graph(D, 2).todense())
        # row 0 has sigma = 3 (the second nearest distance)
        assert dense[0, 1] == pytest.approx(np.exp(-1.0 / 3.0))
        assert dense[0, 2] == pytest.approx(np.exp(-1.0))


# --------------------------------------------------------------------- end to end
class TestHaplotypeNeighbor:
    def test_default_fusion_method_is_euclid(self):
        """Guard against a silent flip of the documented default."""
        import inspect

        default = inspect.signature(haplotype_neighbor).parameters[
            "fusion_method"
        ].default
        assert default == "euclid"

    def test_single_metric_is_unaffected_by_rescaling(self, toy_adata):
        """Rescaling is skipped for a single metric, so its graph is exactly the
        one built from the raw distance matrix, whatever the fusion method."""
        for method in ("euclid", "max", "mean", "min"):
            adata = toy_adata.copy()
            haplotype_neighbor(adata, metrics=["cnv"], k=3, fusion_method=method)

            expected = _symmetrize_graph(
                _distance_to_knn_graph(_cnv(toy_adata), 3), method="union"
            )
            got = np.array(adata.obsp["haplotype_connectivities"].todense())
            assert np.allclose(got, expected.toarray())

    @pytest.mark.parametrize("method", ["euclid", "max", "mean", "min"])
    def test_three_metrics_match_distance_space_fusion(self, toy_adata, method):
        """End-to-end golden value for every operator: rescale each distance by
        its median non-zero value, combine, build one kNN graph."""
        k = 3
        dist_mats = {
            "cnv": _cnv(toy_adata),
            "composition": _composition(toy_adata),
            "structural": _structural(toy_adata, "aligned"),
        }
        fused = _combine_distances(dist_mats, method=method)
        expected = _symmetrize_graph(_distance_to_knn_graph(fused, k), method="union")

        adata = toy_adata.copy()
        haplotype_neighbor(
            adata,
            metrics=["cnv", "composition", "structural"],
            k=k,
            fusion_method=method,
        )
        got = np.array(adata.obsp["haplotype_connectivities"].todense())
        assert np.allclose(got, expected.toarray())

    def test_max_and_min_produce_different_graphs(self, toy_adata):
        """``max`` over distances takes the union of the differences and ``min``
        the intersection; they must not collapse to the same graph."""
        k = 3
        dist_mats = {
            "cnv": _cnv(toy_adata),
            "composition": _composition(toy_adata),
            "structural": _structural(toy_adata, "aligned"),
        }
        graphs = {}
        for method in ("max", "min"):
            fused = _combine_distances(dist_mats, method=method)
            graphs[method] = np.array(
                _symmetrize_graph(
                    _distance_to_knn_graph(fused, k), method="union"
                ).todense()
            )
        assert not np.allclose(graphs["max"], graphs["min"])

    def test_custom_callable_is_accepted(self, toy_adata):
        def identity_cnv(adata):
            return _cnv(adata)

        adata = toy_adata.copy()
        haplotype_neighbor(
            adata, metrics=[identity_cnv], k=3, fusion_method="euclid"
        )
        assert "haplotype_identity_cnv_distance" in adata.obsp
        assert adata.obsp["haplotype_connectivities"].shape == (
            adata.n_obs,
            adata.n_obs,
        )

    def test_duplicate_samples_are_expanded_back(self):
        """A graph built on the unique sequences is expanded to all samples."""
        adata = _toy_adata(unique_group=np.array([0, 0, 1, 2, 3, 4]))
        haplotype_neighbor(
            adata,
            metrics=["cnv", "composition", "structural"],
            k=3,
            fusion_method="euclid",
        )
        conn = adata.obsp["haplotype_connectivities"]
        assert conn.shape == (6, 6)
        dense = np.array(conn.todense())
        # the two duplicates share a unique_group, so their rows must match
        assert np.allclose(dense[0], dense[1])
