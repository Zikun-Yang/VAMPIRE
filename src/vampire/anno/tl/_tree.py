"""
Standalone phylogenetic tree prototype for anno haplotype analysis.

Core (universal, data-agnostic):
    distance matrix + labels -> ete3 tree (NJ / UPGMA), plus structural
    operations (collapse / expand) and read-only exporters
    (leaf order / Newick / scipy linkage).

Derivations included in this prototype:
    - bootstrap support annotation (resampling unit supplied by caller)
    - plotly dendrogram trace generation (horizontal layout)

Deliberately NOT included (phase 2, see prd.md):
    - distance extraction from AnnData (obsp / consensus recompute / varp)
    - parsimony event annotation on branches
    - radial layout, metadata-driven branch colouring
    - wiring into the public tl/pl API and trace-level reuse of
      waterfall/heatmap panels

Design notes
------------
* The core knows nothing about AnnData, motifs or haplotypes; it only
  accepts a square distance matrix and a list of labels. Any caller
  (sample-level, haplotype-consensus-level, motif-level, or an arbitrary
  user matrix) goes through the same entry point ``build_tree``.
* Trees are represented as ``ete3.TreeNode``/``ete3.Tree`` objects.
  Bootstrap support is stored in the conventional ``node.support``
  field; prototype-specific metadata is stored via ``node.add_feature``
  (``collapsed``, ``n_collapsed``, ``subtree_newick``, ``orig_dist``).
* Bootstrap: the core deliberately does NOT invent a resampling unit.
  The caller supplies replicate trees (e.g. built from column-resampled
  MSAs) and ``assign_support`` counts split frequencies. Note that motif
  columns are not i.i.d., so support values are a robustness reference,
  not a statistical confidence level.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Sequence

import numpy as np
from ete3 import Tree, TreeNode

__all__ = [
    "build_tree",
    "neighbor_joining",
    "upgma",
    "collapse_by",
    "expand",
    "iter_splits",
    "assign_support",
    "leaf_order",
    "to_newick",
    "to_linkage",
    "dendrogram_traces",
    "plot_tree",
]


# ---------------------------------------------------------------------------
# core: distance matrix -> tree
# ---------------------------------------------------------------------------


def _validate(D: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    D = np.asarray(D, dtype=float)
    n = len(labels)
    if D.shape != (n, n):
        raise ValueError(f"Distance matrix shape {D.shape} does not match {n} labels")
    if not np.allclose(D, D.T, atol=1e-8):
        raise ValueError("Distance matrix must be symmetric")
    if not np.allclose(np.diag(D), 0, atol=1e-8):
        raise ValueError("Distance matrix diagonal must be zero")
    if len(set(labels)) != n:
        raise ValueError("Labels must be unique")
    return D


def build_tree(
    D: np.ndarray,
    labels: Sequence[str],
    method: str = "nj",
) -> TreeNode:
    """Build a tree from a pairwise distance matrix.

    Parameters
    ----------
    D
        Square, symmetric, zero-diagonal distance matrix.
    labels
        Leaf labels, unique, aligned with rows/columns of ``D``.
    method
        ``"nj"`` (neighbor joining, default) or ``"upgma"``.

    Returns
    -------
    ete3.TreeNode
        Root node of the inferred tree. Branch lengths are distances
        (NJ: additive estimate; UPGMA: ultrametric heights).
    """
    D = _validate(D, labels)
    if len(labels) < 2:
        raise ValueError("Need at least 2 taxa to build a tree")
    if method == "nj":
        return neighbor_joining(D, labels)
    if method == "upgma":
        return upgma(D, labels)
    raise ValueError(f"Unknown method: {method!r} (expected 'nj' or 'upgma')")


def neighbor_joining(D: np.ndarray, labels: Sequence[str]) -> TreeNode:
    """Neighbor-joining tree (Saitou & Nei 1987), rooted at the final trifurcation."""
    D = _validate(D, labels)
    n = len(labels)
    if n == 2:
        root = Tree()
        for i in range(2):
            root.add_child(TreeNode(name=labels[i], dist=float(D[0, 1]) / 2.0))
        return root

    nodes: dict[int, TreeNode] = {i: TreeNode(name=labels[i]) for i in range(n)}
    dist: dict[tuple[int, int], float] = {
        (i, j): float(D[i, j]) for i in range(n) for j in range(i + 1, n)
    }
    active = list(range(n))
    next_id = n

    def d(i: int, j: int) -> float:
        if i == j:
            return 0.0
        return dist[(i, j) if i < j else (j, i)]

    while len(active) > 3:
        m = len(active)
        total = {i: sum(d(i, k) for k in active if k != i) for i in active}
        best_pair, best_q = None, math.inf
        for a in range(m):
            for b in range(a + 1, m):
                i, j = active[a], active[b]
                q = (m - 2) * d(i, j) - total[i] - total[j]
                if q < best_q:
                    best_q, best_pair = q, (i, j)
        i, j = best_pair
        dij = d(i, j)
        limb_i = 0.5 * dij + (total[i] - total[j]) / (2.0 * (m - 2))
        limb_j = dij - limb_i

        u = next_id
        next_id += 1
        node_u = TreeNode()
        child_i, child_j = nodes[i], nodes[j]
        child_i.dist = max(limb_i, 0.0)  # NJ can yield negative limbs; clamp
        child_j.dist = max(limb_j, 0.0)
        node_u.add_child(child_i)
        node_u.add_child(child_j)
        nodes[u] = node_u

        for k in active:
            if k in (i, j):
                continue
            dist[(min(u, k), max(u, k))] = 0.5 * (d(i, k) + d(j, k) - dij)
            for old in (i, j):
                dist.pop((min(old, k), max(old, k)), None)
        active = [a for a in active if a not in (i, j)] + [u]

    # join final three at the root
    i, j, k = active
    root = Tree()
    for a, b, c in ((i, j, k), (j, i, k), (k, i, j)):
        node = nodes[a]
        node.dist = max(0.5 * (d(a, b) + d(a, c) - d(b, c)), 0.0)
        root.add_child(node)
    return root


def upgma(D: np.ndarray, labels: Sequence[str]) -> TreeNode:
    """UPGMA (average-linkage agglomerative) ultrametric tree."""
    D = _validate(D, labels)
    n = len(labels)

    nodes: dict[int, TreeNode] = {i: TreeNode(name=labels[i]) for i in range(n)}
    size: dict[int, int] = {i: 1 for i in range(n)}
    height: dict[int, float] = {i: 0.0 for i in range(n)}
    dist: dict[tuple[int, int], float] = {
        (i, j): float(D[i, j]) for i in range(n) for j in range(i + 1, n)
    }
    active = list(range(n))
    next_id = n

    def d(i: int, j: int) -> float:
        if i == j:
            return 0.0
        return dist[(i, j) if i < j else (j, i)]

    root: TreeNode | None = None
    while len(active) > 1:
        best_pair, best_d = None, math.inf
        for a in range(len(active)):
            for b in range(a + 1, len(active)):
                i, j = active[a], active[b]
                if d(i, j) < best_d:
                    best_d, best_pair = d(i, j), (i, j)
        i, j = best_pair
        h = best_d / 2.0

        u_id = next_id
        next_id += 1
        node_u = TreeNode()
        for c in (i, j):
            child = nodes[c]
            child.dist = max(h - height[c], 0.0)
            node_u.add_child(child)
        nodes[u_id] = node_u
        size[u_id] = size[i] + size[j]
        height[u_id] = h

        for k in active:
            if k in (i, j):
                continue
            duk = (size[i] * d(i, k) + size[j] * d(j, k)) / size[u_id]
            dist[(min(u_id, k), max(u_id, k))] = duk
            for old in (i, j):
                dist.pop((min(old, k), max(old, k)), None)
        active = [a for a in active if a not in (i, j)] + [u_id]
        root = node_u

    t = Tree()
    # iterate over a copy: detach() mutates root.children in place
    for child in list(root.children):
        t.add_child(child.detach())
    return t


# ---------------------------------------------------------------------------
# structural operations: collapse / expand
# ---------------------------------------------------------------------------


def collapse_by(tree: TreeNode, keyfunc: Callable[[str], str]) -> TreeNode:
    """Collapse maximal clades whose leaves all share one key into single leaves.

    ``keyfunc(leaf_name) -> group key``. For every (non-root) node whose
    entire leaf set maps to the same key, the clade is replaced by one
    leaf named after that key. The replacement leaf's branch length is the
    clade root's original length plus the median root-to-leaf depth of the
    clade, so overall tree geometry is approximately preserved.

    The collapsed leaf carries features enabling later reversal:

    - ``collapsed`` (True)
    - ``n_collapsed`` (number of original leaves)
    - ``subtree_newick`` (Newick of the removed clade)
    - ``orig_dist`` (branch length from parent to clade root)
    """
    t = tree.copy(method="deepcopy")
    for node in list(t.get_descendants(strategy="postorder")):
        if node.is_leaf() or node.up is None:
            continue
        leaves = node.get_leaves()
        if len(leaves) <= 1:
            continue
        # A leaf already produced by an earlier collapse maps to its own
        # name, so maximal clades collapse transitively bottom-up.
        keys = {
            leaf.name if getattr(leaf, "collapsed", False) else keyfunc(leaf.name)
            for leaf in leaves
        }
        if len(keys) != 1:
            continue
        key = keys.pop()
        median_depth = float(np.median([node.get_distance(leaf) for leaf in leaves]))
        new_leaf = TreeNode(name=key, dist=node.dist + median_depth)
        new_leaf.add_feature("collapsed", True)
        new_leaf.add_feature("n_collapsed", len(leaves))
        new_leaf.add_feature("subtree_newick", node.write(format=1))
        new_leaf.add_feature("orig_dist", node.dist)
        parent = node.up
        parent.remove_child(node)
        parent.add_child(new_leaf)
    return t


def expand(tree: TreeNode, labels: Iterable[str]) -> TreeNode:
    """Re-expand collapsed leaves whose names are in ``labels``.

    Restores the stored subtree under the collapsed leaf. The restored
    subtree root gets the clade's original parent-to-root branch length
    (``orig_dist``); the median-depth extension added by ``collapse_by``
    is discarded.
    """
    labels = set(labels)
    t = tree.copy(method="deepcopy")
    for leaf in list(t.get_leaves()):
        if not getattr(leaf, "collapsed", False) or leaf.name not in labels:
            continue
        sub = Tree(leaf.subtree_newick, format=1)
        sub.dist = leaf.orig_dist
        parent = leaf.up
        parent.remove_child(leaf)
        parent.add_child(sub)
    return t


# ---------------------------------------------------------------------------
# bootstrap support
# ---------------------------------------------------------------------------


def _canon_split(s: frozenset, all_leaves: frozenset) -> frozenset:
    """Canonical unrooted split: the smaller of (s, complement), tie-broken by names."""
    comp = all_leaves - s
    return min(s, comp, key=lambda x: (len(x), sorted(x)))


def iter_splits(tree: TreeNode) -> dict[frozenset, TreeNode]:
    """Map each internal edge's canonical (unrooted) split to its child node.

    Splits are root-invariant: the leaf set of a node and its complement
    describe the same edge, so the smaller side is used as the key.
    """
    all_leaves = frozenset(tree.get_leaf_names())
    splits = {}
    for node in tree.get_descendants():
        if node.is_leaf():
            continue
        s = frozenset(leaf.name for leaf in node.get_leaves())
        if s == all_leaves:
            continue  # root edge carries no split information
        key = _canon_split(s, all_leaves)
        if len(key) <= 1:
            continue  # trivial split (leaf edge), excluded from comparison
        # a tree cannot contain the same canonical split twice; keep the
        # child node (shallower) if it ever happens on degenerate input
        splits.setdefault(key, node)
    return splits


def assign_support(ref: TreeNode, replicates: Sequence[TreeNode]) -> TreeNode:
    """Annotate ``ref`` nodes with bootstrap support (percent of replicates).

    ``replicates`` are trees built from resampled data with the SAME leaf
    label set. The resampling unit (e.g. MSA columns) is chosen by the
    caller. Support is written to the conventional ``node.support`` field;
    values are a robustness reference, not a statistical confidence level
    (motif columns are not i.i.d.).
    """
    if not replicates:
        raise ValueError("Need at least one replicate tree")
    ref_splits = iter_splits(ref)
    rep_split_sets = [set(iter_splits(rep)) for rep in replicates]
    for split, node in ref_splits.items():
        node.support = (
            100.0 * sum(split in rep for rep in rep_split_sets) / len(rep_split_sets)
        )
        # ete3 defaults node.support to 1.0 even when never computed;
        # mark explicitly annotated nodes so renderers can tell the difference
        node.add_feature("bootstrap_annotated", True)
    return ref


# ---------------------------------------------------------------------------
# exporters
# ---------------------------------------------------------------------------


def leaf_order(tree: TreeNode) -> list[str]:
    """Leaf labels in display (traversal) order.

    This is the object consumed downstream, e.g. passed as
    ``sample_order`` to existing plotting functions.
    """
    return [leaf.name for leaf in tree.get_leaves()]


def to_newick(tree: TreeNode, format: int = 1) -> str:
    """Export tree as Newick string (ete3 ``format=1``: names + branch lengths)."""
    return tree.write(format=format)


def to_linkage(tree: TreeNode, atol: float = 1e-6):
    """Convert an ultrametric tree to a scipy-compatible linkage matrix.

    Returns ``(Z, labels)`` where ``Z`` is the linkage matrix and
    ``labels`` maps row indices to leaf names. Raises ``ValueError`` for
    non-ultrametric trees (e.g. NJ results), which cannot be represented
    as a hierarchy linkage without loss.
    """
    leaf_x = {leaf: tree.get_distance(leaf) for leaf in tree.get_leaves()}
    if max(leaf_x.values()) - min(leaf_x.values()) > atol:
        raise ValueError("Tree is not ultrametric; cannot convert to linkage")
    max_x = max(leaf_x.values())

    rows = []
    labels = leaf_order(tree)
    index = {name: i for i, name in enumerate(labels)}
    internal_id: dict[int, int] = {}  # id(node) -> linkage row id
    next_id = len(labels)

    for node in tree.traverse("postorder"):
        if node.is_leaf():
            continue
        if len(node.children) != 2:
            raise ValueError("Linkage conversion requires a bifurcating tree")
        id1, id2 = (
            index[c.name] if c.is_leaf() else internal_id[id(c)] for c in node.children
        )
        h = max_x - tree.get_distance(node)
        rows.append([id1, id2, h, len(node.get_leaves())])
        internal_id[id(node)] = next_id
        next_id += 1

    Z = np.array(rows, dtype=float)
    return Z, labels


# ---------------------------------------------------------------------------
# rendering: plotly dendrogram traces
# ---------------------------------------------------------------------------


def dendrogram_traces(
    root: TreeNode,
    *,
    orientation: str = "horizontal",
    branch_width_by: str | None = None,
    show_support: bool = True,
    support_threshold: float | None = 100.0,
    color: str = "#444",
) -> tuple[list, dict]:
    """Generate plotly traces for a dendrogram.

    Parameters
    ----------
    root
        Tree root (ete3 TreeNode).
    orientation
        Only ``"horizontal"`` is supported (leaves on the right). Radial
        layout is phase 2.
    branch_width_by
        ``None`` for uniform width, or ``"n_leaves"`` to scale each
        branch's width by sqrt(number of descendant leaves).
    show_support
        Annotate internal nodes that carry a ``support`` feature.
    support_threshold
        Only annotate nodes with support strictly below this value
        (percent). ``None`` annotates all supported nodes.
    color
        Branch colour.

    Returns
    -------
    traces : list of plotly graph objects
    hints : dict
        Layout hints: ``y_tickvals``, ``y_ticktext``, ``x_title``,
        ``y_range``. The future composite entry point consumes these to
        align shared axes with other panels.
    """
    import plotly.graph_objects as go

    if orientation != "horizontal":
        raise NotImplementedError("Only orientation='horizontal' is supported")

    leaves = root.get_leaves()
    y_of = {leaf: i for i, leaf in enumerate(leaves)}
    x_of = {node: root.get_distance(node) for node in root.traverse()}
    node_y: dict[TreeNode, float] = {}
    for node in root.traverse("postorder"):
        if node.is_leaf():
            node_y[node] = float(y_of[node])
        else:
            node_y[node] = float(np.mean([node_y[c] for c in node.children]))

    # --- vertical connectors (uniform width, single trace) ---
    vx, vy = [], []
    for node in root.traverse():
        if node.is_leaf():
            continue
        ys = [node_y[c] for c in node.children]
        if len(ys) > 1:
            vx += [x_of[node], x_of[node], None]
            vy += [min(ys), max(ys), None]
    traces = [
        go.Scatter(
            x=vx, y=vy, mode="lines",
            line=dict(color=color, width=1),
            hoverinfo="skip", showlegend=False,
        )
    ]

    # --- horizontal branches ---
    max_leaves = max(len(node) for node in root.traverse()) or 1

    def _width(node: TreeNode) -> float:
        if branch_width_by == "n_leaves":
            return 1.0 + 5.0 * (math.sqrt(len(node)) - 1.0) / max(math.sqrt(max_leaves) - 1.0, 1.0)
        return 1.5

    if branch_width_by is None:
        hx, hy = [], []
        for node in root.traverse():
            if node.is_root():
                continue
            hx += [x_of[node.up], x_of[node], None]
            hy += [node_y[node], node_y[node], None]
        traces.append(
            go.Scatter(
                x=hx, y=hy, mode="lines",
                line=dict(color=color, width=1.5),
                hoverinfo="skip", showlegend=False,
            )
        )
    else:
        for node in root.traverse():
            if node.is_root():
                continue
            hover = f"n={len(node)}"
            if getattr(node, "collapsed", False):
                hover += f" (collapsed from {node.n_collapsed} leaves)"
            traces.append(
                go.Scatter(
                    x=[x_of[node.up], x_of[node]],
                    y=[node_y[node], node_y[node]],
                    mode="lines",
                    line=dict(color=color, width=_width(node)),
                    hoverinfo="text", hovertext=hover, showlegend=False,
                )
            )

    # --- support labels ---
    if show_support:
        sx, sy, stext = [], [], []
        for node in root.traverse():
            if node.is_leaf() or node.is_root():
                continue
            if not getattr(node, "bootstrap_annotated", False):
                continue  # skip ete3's default support=1.0
            sup = node.support
            if support_threshold is not None and sup >= support_threshold:
                continue
            sx.append(x_of[node])
            sy.append(node_y[node])
            stext.append(f"{sup:.0f}")
        if sx:
            traces.append(
                go.Scatter(
                    x=sx, y=sy, mode="text", text=stext,
                    textposition="middle right",
                    textfont=dict(size=10, color="#888"),
                    hoverinfo="skip", showlegend=False,
                )
            )

    hints = {
        "y_tickvals": [float(y_of[leaf]) for leaf in leaves],
        "y_ticktext": [leaf.name for leaf in leaves],
        "x_title": "distance",
        "y_range": [-0.6, len(leaves) - 0.4],
    }
    return traces, hints


def plot_tree(root: TreeNode, *, width: int | None = None, height: int | None = None, **kwargs):
    """Convenience wrapper: dendrogram traces -> standalone go.Figure.

    For quick visual checks during prototyping. The composite entry point
    (phase 2) will consume ``dendrogram_traces`` directly instead.
    """
    import plotly.graph_objects as go

    traces, hints = dendrogram_traces(root, **kwargs)
    fig = go.Figure(traces)
    fig.update_layout(
        width=width,
        height=height,
        xaxis=dict(title=hints["x_title"], zeroline=False),
        yaxis=dict(
            tickmode="array",
            tickvals=hints["y_tickvals"],
            ticktext=hints["y_ticktext"],
            range=hints["y_range"],
            zeroline=False,
            side="right",  # leaves are on the right; labels belong next to them
        ),
        plot_bgcolor="white",
        margin=dict(l=10, r=10, t=10, b=40),
    )
    fig.update_yaxes(autorange="reversed")  # first leaf on top
    return fig
