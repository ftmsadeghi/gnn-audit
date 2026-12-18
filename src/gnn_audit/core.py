"""Core audit logic for gnn-audit.

The audit works on plain NumPy arrays internally. Inputs may be dicts,
objects with ``x`` / ``edge_index`` / ``y`` / ``*_mask`` attributes (such as
``torch_geometric.data.Data``), or anything convertible to NumPy, including
PyTorch tensors when torch is installed. Neither torch nor PyTorch Geometric
is required.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

LEVELS = ("error", "warning", "info")


@dataclass
class Check:
    id: str
    category: str
    title: str
    level: str  # error | warning | info
    count: int
    message: str
    examples: list = field(default_factory=list)
    suggestion: str = ""

    @property
    def group(self) -> str:
        if self.id in {"empty_graph", "edge_out_of_range", "feature_nan_inf",
                       "empty_train", "empty_val", "empty_test"} or self.id.startswith("mask_overlap_"):
            return "Data integrity"
        if self.category in {"structure", "homophily"} or self.id == "test_without_train_neighbour":
            return "Structural properties"
        return "Statistical diagnostics"

    @property
    def penalty(self) -> int:
        return 25 if self.group == "Data integrity" and self.level == "error" else 0

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
            "group": self.group,
            "penalty": self.penalty,
            "title": self.title,
            "level": self.level,
            "count": int(self.count),
            "message": self.message,
            "examples": self.examples,
            "suggestion": self.suggestion,
        }


def _to_numpy(value: Any) -> Optional[np.ndarray]:
    if value is None:
        return None
    # PyTorch tensor (duck-typed so torch stays optional).
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "numpy"):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def _get(data: Any, name: str) -> Any:
    if isinstance(data, dict):
        return data.get(name)
    return getattr(data, name, None)


def _normalise_mask(mask: Any, num_nodes: int) -> Optional[np.ndarray]:
    arr = _to_numpy(mask)
    if arr is None:
        return None
    if arr.ndim != 1:
        raise ValueError("mask must be one-dimensional; select one split first")
    if arr.dtype == bool:
        if arr.shape[0] != num_nodes:
            raise ValueError(
                f"mask has length {arr.shape[0]}, expected {num_nodes}"
            )
        return arr
    # Index array.
    out = np.zeros(num_nodes, dtype=bool)
    if arr.size and arr.dtype.kind not in "iu":
        raise ValueError("mask indices must be integers")
    if np.any(arr < 0) or np.any(arr >= num_nodes):
        raise ValueError(f"mask index outside [0, {num_nodes})")
    idx = arr.astype(np.intp)
    out[idx] = True
    return out


@dataclass
class GraphData:
    x: Optional[np.ndarray]
    edge_index: np.ndarray  # shape (2, E), int64
    y: Optional[np.ndarray]
    masks: dict  # name -> bool array or None
    num_nodes: int


def normalise(data: Any) -> GraphData:
    x = _to_numpy(_get(data, "x"))
    if x is not None:
        x = np.asarray(x, dtype=float)
        if x.ndim == 1:
            x = x.reshape(-1, 1)

    edge_index = _to_numpy(_get(data, "edge_index"))
    if edge_index is None:
        edge_index = np.zeros((2, 0), dtype=np.int64)
    if edge_index.shape == (0,):
        edge_index = edge_index.reshape(2, 0)
    if edge_index.ndim != 2 or 2 not in edge_index.shape:
        raise ValueError("edge_index must have shape (2, E) or (E, 2)")
    if edge_index.shape[0] != 2:
        edge_index = edge_index.T
    if edge_index.size and (edge_index.dtype.kind not in "iu"
                            or edge_index.max() > np.iinfo(np.int64).max):
        raise ValueError("edge_index must contain integer IDs fitting int64")
    edge_index = edge_index.astype(np.int64, copy=False)

    if x is not None and x.ndim != 2:
        raise ValueError("x must have shape (N,) or (N, F)")
    y = _to_numpy(_get(data, "y"))
    if y is not None:
        if y.ndim == 2 and y.shape[1] == 1:
            y = y[:, 0]
        if y.ndim != 1:
            raise ValueError("y must have shape (N,) or (N, 1)")
        if y.dtype.kind in "fc" and not np.isfinite(y).all():
            raise ValueError("y contains non-finite labels")

    num_nodes = _get(data, "num_nodes")
    if num_nodes is None:
        if x is not None:
            num_nodes = x.shape[0]
        elif y is not None:
            num_nodes = y.shape[0]
        elif edge_index.shape[1]:
            num_nodes = int(edge_index.max()) + 1
        else:
            num_nodes = 0
    if (isinstance(num_nodes, bool) or not isinstance(num_nodes, (int, np.integer))
            or num_nodes < 0):
        raise ValueError("num_nodes must be a non-negative integer")
    num_nodes = int(num_nodes)
    for field, array in (("x", x), ("y", y)):
        if array is not None and len(array) != num_nodes:
            raise ValueError(f"{field} has {len(array)} rows, expected {num_nodes}")

    masks = {
        name: _normalise_mask(_get(data, f"{name}_mask"), num_nodes)
        for name in ("train", "val", "test")
    }
    return GraphData(x=x, edge_index=edge_index, y=y, masks=masks,
                     num_nodes=num_nodes)


def _examples(indices, limit=5):
    return [int(i) for i in list(indices)[:limit]]


def _undirected_neighbours(edge_index: np.ndarray, num_nodes: int):
    neighbours = [set() for _ in range(num_nodes)]
    for u, v in zip(edge_index[0], edge_index[1]):
        if u == v:
            continue
        if 0 <= u < num_nodes and 0 <= v < num_nodes:
            neighbours[u].add(int(v))
            neighbours[v].add(int(u))
    return neighbours


# ---------------------------------------------------------------- structure

def check_structure(g: GraphData) -> list[Check]:
    checks = []
    src, dst = g.edge_index[0], g.edge_index[1]
    n, e = g.num_nodes, g.edge_index.shape[1]
    if n == 0:
        checks.append(Check("empty_graph", "structure", "Empty graph", "error", 1,
                            "No nodes were supplied."))

    out_of_range = int(((src < 0) | (src >= n) | (dst < 0) | (dst >= n)).sum())
    if out_of_range:
        checks.append(Check(
            "edge_out_of_range", "structure", "Edges pointing outside the graph",
            "error", out_of_range,
            f"{out_of_range} edge(s) reference node ids outside [0, {n}).",
            suggestion="Fix the node indexing before training; most GNN layers "
                       "will crash or silently read the wrong rows."))

    valid = (src >= 0) & (src < n) & (dst >= 0) & (dst < n)
    src_v, dst_v = src[valid], dst[valid]

    neighbours = _undirected_neighbours(g.edge_index, n)
    degree = np.fromiter(map(len, neighbours), dtype=int)
    isolated = np.where(degree == 0)[0]
    if not n:
        return checks
    if len(isolated):
        frac = len(isolated) / max(n, 1)
        checks.append(Check(
            "isolated_nodes", "structure", "Isolated nodes",
            "info", len(isolated),
            f"{len(isolated)} of {n} nodes ({frac:.1%}) have no distinct neighbours. "
            "A GNN can only use their own features.",
            _examples(isolated),
            "Check whether these nodes lost their edges during preprocessing, "
            "or drop them if they carry no signal."))
    else:
        checks.append(Check(
            "isolated_nodes", "structure", "Isolated nodes", "info", 0,
            "Every node has a distinct neighbour."))

    self_loops = int((src_v == dst_v).sum())
    checks.append(Check(
        "self_loops", "structure", "Self-loops",
        "info", self_loops,
        f"{self_loops} self-loop(s) present."
        if self_loops else
        "No self-loops. Many layers add them internally, but check that yours does.",
        suggestion="If your layer does not add self-loops itself, node features "
                   "are lost after the first aggregation." if not self_loops else ""))

    pairs = list(zip(src_v.tolist(), dst_v.tolist()))
    dup = sum(c - 1 for c in Counter(pairs).values() if c > 1)
    if dup:
        checks.append(Check(
            "duplicate_edges", "structure", "Duplicate edges", "warning", dup,
            f"{dup} duplicate directed edge(s). Duplicates act as hidden edge "
            "weights during aggregation.",
            suggestion="Deduplicate with a coalesce step unless the multiplicity "
                       "is intentional."))
    else:
        checks.append(Check(
            "duplicate_edges", "structure", "Duplicate edges", "info", 0,
            "No duplicate directed edges."))

    pair_set = set(pairs)
    non_self = [(u, v) for u, v in pair_set if u != v]
    reciprocal = sum(1 for u, v in non_self if (v, u) in pair_set)
    sym_frac = reciprocal / len(non_self) if non_self else 1.0
    if non_self and sym_frac < 1.0:
        checks.append(Check(
            "directedness", "structure", "Graph is directed", "info",
            len(non_self) - reciprocal,
            f"Only {sym_frac:.1%} of edges have a reciprocal counterpart, so "
            "the graph is directed (or edges were dropped in one direction).",
            suggestion="If the underlying relation is symmetric, make the graph "
                       "undirected explicitly; if it is truly directed, make "
                       "sure your layer respects direction."))
    elif non_self:
        checks.append(Check(
            "directedness", "structure", "Graph is undirected", "info", 0,
            "Edges are symmetric."))

    seen = np.zeros(n, dtype=bool)
    components = []
    for start in range(n):
        if seen[start]:
            continue
        size, queue = 0, deque([start])
        seen[start] = True
        while queue:
            u = queue.popleft()
            size += 1
            for w in neighbours[u]:
                if not seen[w]:
                    seen[w] = True
                    queue.append(w)
        components.append(size)
    components.sort(reverse=True)
    largest_frac = components[0] / n if n and components else 0.0
    checks.append(Check(
        "connected_components", "structure", "Connected components",
        "info",
        len(components),
        f"{len(components)} connected component(s); the largest holds "
        f"{components[0] if components else 0} of {n} nodes ({largest_frac:.1%}).",
        suggestion="Nodes outside the main component never exchange information "
                   "with it. That is fine if expected, suspicious if not."
        if len(components) > 1 else ""))

    if n:
        checks.append(Check(
            "degree_distribution", "structure", "Degree distribution", "info", 0,
            f"Distinct neighbours (ignoring direction): min {degree.min()}, median {np.median(degree):g}, "
            f"mean {degree.mean():.2f}, max {degree.max()}."))
    return checks


# ----------------------------------------------------------------- features

def check_features(g: GraphData) -> list[Check]:
    checks = []
    if g.x is None:
        return [Check("no_features", "features", "No node features", "warning", 0,
                      "x is missing. The model will have to rely on structure "
                      "alone (or on learned embeddings).",
                      suggestion="Add node features, or use an embedding layer "
                                 "on purpose rather than by accident.")]
    x = g.x
    if g.num_nodes == 0:
        return checks

    bad = ~np.isfinite(x)
    if bad.any():
        rows = np.where(bad.any(axis=1))[0]
        checks.append(Check(
            "feature_nan_inf", "features", "NaN / Inf in features", "error",
            int(bad.sum()),
            f"{int(bad.sum())} non-finite value(s) in {len(rows)} node row(s). "
            "One NaN is enough to poison the whole training run.",
            _examples(rows),
            "Impute or drop the affected rows/columns before training."))
    else:
        checks.append(Check(
            "feature_nan_inf", "features", "NaN / Inf in features", "info", 0,
            "All feature values are finite."))

    finite = np.where(np.isfinite(x), x, 0.0)
    col_std = finite.std(axis=0)
    constant = np.where((np.ptp(finite, axis=0) == 0) & ~bad.any(axis=0))[0]
    if len(constant):
        checks.append(Check(
            "constant_columns", "features", "Constant feature columns",
            "warning", len(constant),
            f"{len(constant)} feature column(s) never change value and carry "
            "no information.",
            _examples(constant),
            "Drop them; they only add parameters."))

    seen_cols, dup_cols = {}, []
    for j in range(x.shape[1]):
        if bad[:, j].any():
            continue
        key = (x[:, j] + 0.0).tobytes()
        if key in seen_cols:
            dup_cols.append(j)
        else:
            seen_cols[key] = j
    if dup_cols:
        checks.append(Check(
            "duplicate_columns", "features", "Duplicated feature columns",
            "warning", len(dup_cols),
            f"{len(dup_cols)} column(s) are exact copies of an earlier column.",
            _examples(dup_cols),
            "Drop the copies; duplicated features get double weight."))

    nonzero_std = col_std[col_std > 0]
    if len(nonzero_std) > 1:
        ratio = nonzero_std.max() / nonzero_std.min()
        if ratio > 100:
            checks.append(Check(
                "feature_scale", "features", "Feature scales differ wildly",
                "warning", 0,
                f"Column standard deviations span a factor of {ratio:,.0f}. "
                "Large-scale features will dominate aggregation.",
                suggestion="Standardise features (zero mean, unit variance) "
                           "unless the scale itself is meaningful."))

    zero_rows = np.where(~x.any(axis=1))[0]
    if len(zero_rows):
        checks.append(Check(
            "zero_feature_rows", "features", "Nodes with all-zero features",
            "warning", len(zero_rows),
            f"{len(zero_rows)} node(s) have an all-zero feature vector.",
            _examples(zero_rows),
            "Check for missing data that was filled with zeros."))
    return checks


# ------------------------------------------------------------ labels/splits

def _class_distribution(y, mask):
    if mask is None or mask.sum() == 0:
        return {}
    labels, counts = np.unique(y[mask], return_counts=True)
    total = counts.sum()
    return {str(l): float(c / total) for l, c in zip(labels, counts)}


def check_labels_and_splits(g: GraphData) -> list[Check]:
    checks = []
    masks = {k: v for k, v in g.masks.items() if v is not None}

    for name, mask in masks.items():
        if not mask.any():
            checks.append(Check(f"empty_{name}", "splits", f"Empty {name} split",
                                "warning" if name == "val" else "error", 1,
                                f"No nodes assigned to {name}."))
    names = list(masks)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = np.where(masks[a] & masks[b])[0]
            if len(overlap):
                checks.append(Check(
                    f"mask_overlap_{a}_{b}", "splits",
                    f"{a} / {b} masks overlap", "error", len(overlap),
                    f"{len(overlap)} node(s) are in both the {a} and {b} sets. "
                    "Results on such a split are meaningless.",
                    _examples(overlap),
                    "Rebuild the masks so the splits are disjoint."))

    if masks:
        covered = np.zeros(g.num_nodes, dtype=bool)
        for m in masks.values():
            covered |= m
        uncovered = np.where(~covered)[0]
        if len(uncovered):
            checks.append(Check(
                "nodes_without_split", "splits", "Nodes in no split", "info",
                len(uncovered),
                f"{len(uncovered)} node(s) belong to no split. They still take "
                "part in message passing, which is standard in transductive "
                "settings but worth being aware of.",
                _examples(uncovered)))

    if "train" in masks and "test" in masks:
        neighbours = _undirected_neighbours(g.edge_index, g.num_nodes)
        train_set = set(np.where(masks["train"])[0].tolist())
        stranded = [i for i in np.where(masks["test"])[0]
                    if not (neighbours[i] & train_set)]
        if stranded:
            frac = len(stranded) / max(int(masks["test"].sum()), 1)
            checks.append(Check(
                "test_without_train_neighbour", "splits",
                "Test nodes with no train neighbour",
                "info", len(stranded),
                f"{len(stranded)} test node(s) ({frac:.1%} of test) have no "
                "direct neighbour in the training set. Multi-hop paths may "
                "still connect them.",
                _examples(stranded),
                "Interpret this count alongside training coverage, graph density "
                "and the number of message-passing layers."))

    if g.y is None:
        checks.append(Check(
            "no_labels", "labels", "No labels", "info", 0,
            "y is missing, so label-dependent checks were skipped."))
        return checks

    dists = {name: _class_distribution(g.y, m) for name, m in masks.items()}
    all_classes = sorted({c for d in dists.values() for c in d})
    if "train" in dists:
        missing = [c for c in all_classes if dists["train"].get(c, 0) == 0]
        if missing:
            checks.append(Check(
                "class_missing_in_train", "splits", "Classes missing from train",
                "warning", len(missing),
                f"Class(es) {', '.join(missing)} never appear in the training "
                "set, so the model cannot learn to predict them.",
                suggestion="Use a stratified split."))
    if "train" in dists and "test" in dists:
        diffs = {c: abs(dists["train"].get(c, 0) - dists["test"].get(c, 0))
                 for c in all_classes}
        worst = max(diffs, key=diffs.get) if diffs else None
        if worst is not None and diffs[worst] > 0.15:
            checks.append(Check(
                "class_shift", "splits", "Class distribution shift", "warning", 0,
                f"Class {worst} makes up {dists['train'].get(worst, 0):.1%} of "
                f"train but {dists['test'].get(worst, 0):.1%} of test. "
                "Check whether this shift matches the evaluation design.",
                suggestion="Consider a stratified split, or report balanced "
                           "accuracy / macro-F1."))

    return checks


# --------------------------------------------------------------- homophily

def homophily_stats(g: GraphData) -> Optional[dict]:
    if g.y is None:
        return None
    src, dst = g.edge_index[0], g.edge_index[1]
    valid = (src >= 0) & (src < g.num_nodes) & (dst >= 0) & (dst < g.num_nodes) \
        & (src != dst)
    src, dst = src[valid], dst[valid]
    if len(src) == 0:
        return None
    edge_h = float((g.y[src] == g.y[dst]).mean())

    neighbours = _undirected_neighbours(g.edge_index, g.num_nodes)
    node_fracs = []
    for i, nb in enumerate(neighbours):
        if nb:
            node_fracs.append(np.mean([g.y[j] == g.y[i] for j in nb]))
    node_h = float(np.mean(node_fracs)) if node_fracs else float("nan")

    # Independent endpoints preserve source and target class frequencies.
    # On symmetric graphs these are the same degree-weighted distribution.
    _, classes = np.unique(g.y, return_inverse=True)
    out_counts = np.bincount(classes[src], minlength=int(classes.max()) + 1)
    in_counts = np.bincount(classes[dst], minlength=int(classes.max()) + 1)
    expected = float((out_counts / len(src)) @ (in_counts / len(dst)))
    adjusted = (edge_h - expected) / (1 - expected) if expected < 1 else None
    return {"edge": edge_h, "node": node_h, "adjusted": adjusted,
            "expected_by_chance": expected}


def format_adjusted(stats: dict) -> str:
    value = stats["adjusted"]
    return "N/A" if value is None else f"{value:.3f}"


def check_homophily(g: GraphData) -> list[Check]:
    stats = homophily_stats(g)
    if stats is None:
        return []
    level = "info"
    note = ""
    if stats["adjusted"] is None:
        note = " Adjustment is undefined because the chance baseline is one."
    elif stats["adjusted"] < 0:
        level = "info"
        note = (" Neighbours are *less* likely to share a label than chance, so "
                "plain neighbourhood averaging may hurt; look at heterophily-"
                "aware models.")
    elif stats["edge"] > 0.9 and stats["expected_by_chance"] > 0.8:
        note = (" The raw number looks high mostly because one class dominates; "
                "the adjusted value is the honest one.")
    return [Check(
        "homophily", "homophily", "Label homophily", level, 0,
        f"Edge homophily {stats['edge']:.3f}, node homophily "
        f"{stats['node']:.3f}, class-adjusted {format_adjusted(stats)} "
        f"(chance level {stats['expected_by_chance']:.3f}).{note}")]


# ------------------------------------------------------------------ leakage

def check_leakage(g: GraphData) -> list[Check]:
    checks = []
    train, test = g.masks.get("train"), g.masks.get("test")
    if g.x is None or g.y is None or train is None or test is None:
        return checks
    # Compare distinct nodes only. Overlap is reported separately.
    finite = np.isfinite(g.x).all(axis=1)
    def key(i):
        return ((g.x[i] + 0.0).tobytes(), g.y[i])

    train_rows = {}
    for i in np.flatnonzero(train & finite):
        train_rows.setdefault(key(i), []).append(int(i))
    leaked = []
    for i in np.flatnonzero(test & finite):
        matches = train_rows.get(key(i), ())
        match = next((j for j in matches if j != i), None)
        if match is not None:
            leaked.append((int(i), match))
    if leaked:
        checks.append(Check(
            "train_test_duplicates", "leakage",
            "Matching features and labels across splits", "warning", len(leaked),
            f"{len(leaked)} test node(s) match a distinct training node. "
            "This can be legitimate for nodes with different neighbourhoods.",
            [f"test {t} = train {tr}" for t, tr in leaked[:5]],
            "Check node identities and provenance before deduplicating."))
    else:
        checks.append(Check(
            "train_test_duplicates", "leakage",
            "Exact duplicates across train and test", "info", 0,
            "No distinct matches found among finite rows."))
    return checks


# -------------------------------------------------------------------- audit

def collect_stats(g: GraphData) -> dict:
    src, dst = g.edge_index[0], g.edge_index[1]
    neighbours = _undirected_neighbours(g.edge_index, g.num_nodes)
    degree = np.fromiter(map(len, neighbours), dtype=int)
    valid = (src >= 0) & (src < g.num_nodes) & (dst >= 0) & (dst < g.num_nodes)
    incoming = np.bincount(dst[valid], minlength=g.num_nodes)
    outgoing = np.bincount(src[valid], minlength=g.num_nodes)
    stats = {
        "num_nodes": int(g.num_nodes),
        "num_edges": int(g.edge_index.shape[1]),
        "num_features": int(g.x.shape[1]) if g.x is not None else 0,
        "degree": _degree_summary(degree),
        "degree_definition": "Distinct neighbours ignoring direction, loops and multiplicity",
        "in_degree": _degree_summary(incoming),
        "out_degree": _degree_summary(outgoing),
        "splits": {k: int(v.sum()) for k, v in g.masks.items() if v is not None},
        "class_distribution": {},
        "homophily": homophily_stats(g),
    }
    if g.y is not None:
        for name, mask in g.masks.items():
            if mask is not None:
                stats["class_distribution"][name] = _class_distribution(g.y, mask)
    return stats


def _degree_summary(values: np.ndarray) -> dict:
    return {
        "min": int(values.min()) if values.size else 0,
        "median": float(np.median(values)) if values.size else 0.0,
        "mean": float(values.mean()) if values.size else 0.0,
        "max": int(values.max()) if values.size else 0,
        "histogram": _degree_histogram(values),
    }


def _degree_histogram(degree: np.ndarray, bins: int = 12) -> list:
    if not degree.size:
        return [{"label": "0", "count": 0}]
    starts = np.unique(np.quantile(degree, np.arange(bins) / bins).astype(int))
    edges = np.append(starts, degree.max() + 1)
    counts, _ = np.histogram(degree, bins=edges)
    return [{"label": str(lo) if hi == lo + 1 else f"{lo}–{hi - 1}", "count": int(count)}
            for lo, hi, count in zip(edges[:-1], edges[1:], counts)]


def run_checks(g: GraphData, task: str = "node_classification") -> list[Check]:
    checks = []
    if task != "node_classification":
        raise ValueError("Only task='node_classification' is supported")
    checks += check_structure(g)
    checks += check_features(g)
    checks += check_labels_and_splits(g)
    checks += check_homophily(g)
    checks += check_leakage(g)
    order = {"error": 0, "warning": 1, "info": 2}
    checks.sort(key=lambda c: order[c.level])
    return checks
