"""Audit a synthetic graph with a few planted problems.

Run from the repository root:

    python examples/audit_synthetic.py

It prints the terminal summary and writes graph-audit.html / .md / .json
next to this file, so you can see what a report looks like before pointing
the tool at a real dataset.
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_audit import audit  # noqa: E402


def make_graph(seed=42):
    rng = np.random.default_rng(seed)
    n = 300
    y = rng.integers(0, 3, size=n)
    edges = []
    for i in range(n):  # ring backbone so nobody starts out isolated
        j = (i + 1) % n
        edges += [(i, j), (j, i)]
    for i in range(n):
        for _ in range(4):
            j = int(rng.integers(0, n))
            if j != i and (y[j] == y[i] or rng.random() < 0.15):
                edges += [(i, j), (j, i)]
    edge_index = np.array(sorted(set(edges))).T
    x = rng.normal(size=(n, 16)) + y.reshape(-1, 1)

    idx = rng.permutation(n)
    masks = {}
    for name, part in zip(("train", "val", "test"),
                          np.array_split(idx, [180, 240])):
        mask = np.zeros(n, dtype=bool)
        mask[part] = True
        masks[f"{name}_mask"] = mask

    # --- planted problems, the kind that quietly ruin a benchmark ---
    x[7, 3] = np.nan                       # NaN feature
    x[:, 5] = 1.0                          # constant column
    x[:, 6] = x[:, 7]                      # duplicated column
    test_idx = np.where(masks["test_mask"])[0][0]
    train_idx = np.where(masks["train_mask"])[0][0]
    x[test_idx] = x[train_idx]             # exact duplicate across the split
    y[test_idx] = y[train_idx]
    masks["test_mask"][train_idx] = True   # train/test overlap
    edge_index = np.hstack([edge_index, [[0, 1], [1, 0]]])  # duplicate edges

    return {"x": x, "edge_index": edge_index, "y": y, **masks}


if __name__ == "__main__":
    report = audit(make_graph(), task="node_classification")
    report.show()
    here = Path(__file__).resolve().parent
    for name, writer in (("graph-audit.html", report.to_html),
                         ("graph-audit.md", report.to_markdown),
                         ("graph-audit.json", report.to_json)):
        print("wrote", writer(here / name))
