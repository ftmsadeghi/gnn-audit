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

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "category": self.category,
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
    arr = np.asarray(arr).reshape(-1)
    if arr.dtype == bool:
        if arr.shape[0] != num_nodes:
            raise ValueError(
                f"mask has length {arr.shape[0]}, expected {num_nodes}"
            )
        return arr
    # Index array.
    out = np.zeros(num_nodes, dtype=bool)
    idx = arr.astype(int)
    idx = idx[(idx >= 0) & (idx < num_nodes)]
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
    edge_index = np.asarray(edge_index, dtype=np.int64)
    if edge_index.size == 0:
        edge_index = edge_index.reshape(2, 0)
    elif edge_index.ndim != 2:
        raise ValueError("edge_index must be a 2D array of shape (2, num_edges)")
    elif edge_index.shape[0] != 2 and edge_index.shape[1] == 2:
        edge_index = edge_index.T

    y = _to_numpy(_get(data, "y"))
    if y is not None:
        y = np.asarray(y).reshape(-1)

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
    num_nodes = int(num_nodes)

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

    degree = np.zeros(n, dtype=int)
    np.add.at(degree, src_v, 1)
    np.add.at(degree, dst_v, 1)
    isolated = np.where(degree == 0)[0]
    if len(isolated):
        frac = len(isolated) / max(n, 1)
        checks.append(Check(
            "isolated_nodes", "structure", "Isolated nodes",
            "warning" if frac > 0.01 else "info", len(isolated),
            f"{len(isolated)} of {n} nodes ({frac:.1%}) have no edges at all. "
            "A GNN can only use their own features.",
            _examples(isolated),
            "Check whether these nodes lost their edges during preprocessing, "
            "or drop them if they carry no signal."))
    else:
        checks.append(Check(
            "isolated_nodes", "structure", "Isolated nodes", "info", 0,
            "Every node has at least one edge."))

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
    if non_self and sym_frac < 0.99:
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

    neighbours = _undirected_neighbours(g.edge_index, n)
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
        "warning" if len(components) > 1 and largest_frac < 0.9 else "info",
        len(components),
        f"{len(components)} connected component(s); the largest holds "
        f"{components[0] if components else 0} of {n} nodes ({largest_frac:.1%}).",
        suggestion="Nodes outside the main component never exchange information "
                   "with it. That is fine if expected, suspicious if not."
        if len(components) > 1 else ""))

    if n:
        checks.append(Check(
            "degree_distribution", "structure", "Degree distribution", "info", 0,
            f"Degree: min {degree.min()}, median {np.median(degree):.0f}, "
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
    constant = np.where(np.ptp(finite, axis=0) == 0)[0]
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
        key = np.nan_to_num(x[:, j]).tobytes()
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

    if g.y is None:
        checks.append(Check(
            "no_labels", "labels", "No labels", "info", 0,
            "y is missing, so label and split checks were skipped."))
        return checks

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

    dists = {name: _class_distribution(g.y, m) for name, m in masks.items()}
    all_classes = sorted({c for d in dists.values() for c in d})
    if "train" in dists:
        missing = [c for c in all_classes if dists["train"].get(c, 0) == 0]
        if missing:
            checks.append(Check(
                "class_missing_in_train", "splits", "Classes missing from train",
                "error", len(missing),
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
                "Accuracy comparisons across such splits are misleading.",
                suggestion="Consider a stratified split, or report balanced "
                           "accuracy / macro-F1."))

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
                "warning" if frac > 0.05 else "info", len(stranded),
                f"{len(stranded)} test node(s) ({frac:.1%} of test) have no "
                "neighbour in the training set, so no label information can "
                "reach them through the graph.",
                _examples(stranded),
                "Expected in inductive settings; in transductive benchmarks "
                "it often means the split cut the graph badly."))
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

    _, counts = np.unique(g.y, return_counts=True)
    p = counts / counts.sum()
    expected = float((p ** 2).sum())
    adjusted = (edge_h - expected) / (1 - expected) if expected < 1 else float("nan")
    return {"edge": edge_h, "node": node_h, "adjusted": float(adjusted),
            "expected_by_chance": expected}


def check_homophily(g: GraphData) -> list[Check]:
    stats = homophily_stats(g)
    if stats is None:
        return []
    level = "info"
    note = ""
    if stats["adjusted"] < 0:
        level = "warning"
        note = (" Neighbours are *less* likely to share a label than chance, so "
                "plain neighbourhood averaging will hurt; look at heterophily-"
                "aware models.")
    elif stats["edge"] > 0.9 and stats["expected_by_chance"] > 0.8:
        note = (" The raw number looks high mostly because one class dominates; "
                "the adjusted value is the honest one.")
    return [Check(
        "homophily", "homophily", "Label homophily", level, 0,
        f"Edge homophily {stats['edge']:.3f}, node homophily "
        f"{stats['node']:.3f}, class-adjusted {stats['adjusted']:.3f} "
        f"(chance level {stats['expected_by_chance']:.3f}).{note}")]


# ------------------------------------------------------------------ leakage

def check_leakage(g: GraphData) -> list[Check]:
    checks = []
    train, test = g.masks.get("train"), g.masks.get("test")
    if g.x is None or g.y is None or train is None or test is None:
        return checks
    train_rows = {}
    for i in np.where(train)[0]:
        key = (np.nan_to_num(g.x[i]).tobytes(), str(g.y[i]))
        train_rows.setdefault(key, []).append(int(i))
    leaked = []
    for i in np.where(test)[0]:
        key = (np.nan_to_num(g.x[i]).tobytes(), str(g.y[i]))
        if key in train_rows:
            leaked.append((int(i), train_rows[key][0]))
    if leaked:
        checks.append(Check(
            "train_test_duplicates", "leakage",
            "Exact duplicates across train and test", "error", len(leaked),
            f"{len(leaked)} test node(s) have exactly the same features and "
            "label as a training node. The model has effectively seen them.",
            [f"test {t} = train {tr}" for t, tr in leaked[:5]],
            "Deduplicate nodes before splitting, and split by the deduplicated "
            "identity."))
    else:
        checks.append(Check(
            "train_test_duplicates", "leakage",
            "Exact duplicates across train and test", "info", 0,
            "No exact feature+label duplicates between train and test."))
    return checks


# -------------------------------------------------------------------- audit

def collect_stats(g: GraphData) -> dict:
    src, dst = g.edge_index[0], g.edge_index[1]
    degree = np.zeros(g.num_nodes, dtype=int)
    valid = (src >= 0) & (src < g.num_nodes) & (dst >= 0) & (dst < g.num_nodes)
    np.add.at(degree, src[valid], 1)
    np.add.at(degree, dst[valid], 1)
    stats = {
        "num_nodes": int(g.num_nodes),
        "num_edges": int(g.edge_index.shape[1]),
        "num_features": int(g.x.shape[1]) if g.x is not None else 0,
        "degree": {
            "min": int(degree.min()) if g.num_nodes else 0,
            "median": float(np.median(degree)) if g.num_nodes else 0.0,
            "mean": float(degree.mean()) if g.num_nodes else 0.0,
            "max": int(degree.max()) if g.num_nodes else 0,
            "histogram": _degree_histogram(degree),
        },
        "splits": {k: int(v.sum()) for k, v in g.masks.items() if v is not None},
        "class_distribution": {},
        "homophily": homophily_stats(g),
    }
    if g.y is not None:
        for name, mask in g.masks.items():
            if mask is not None:
                stats["class_distribution"][name] = _class_distribution(g.y, mask)
    return stats


def _degree_histogram(degree: np.ndarray, bins: int = 12) -> list:
    if len(degree) == 0 or degree.max() == 0:
        return [{"label": "0", "count": int(len(degree))}]
    edges = np.unique(np.quantile(degree, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        edges = np.array([degree.min(), degree.max() + 1])
    counts, edges = np.histogram(degree, bins=edges)
    return [{"label": f"{int(edges[i])}–{int(edges[i + 1])}",
             "count": int(counts[i])} for i in range(len(counts))]


def run_checks(g: GraphData, task: str = "node_classification") -> list[Check]:
    checks = []
    checks += check_structure(g)
    checks += check_features(g)
    checks += check_labels_and_splits(g)
    checks += check_homophily(g)
    checks += check_leakage(g)
    order = {"error": 0, "warning": 1, "info": 2}
    checks.sort(key=lambda c: order[c.level])
    return checks
