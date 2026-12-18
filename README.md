# gnn-audit

Sanity checks for graph datasets and train/val/test splits — run them before
you train a GNN, not after a reviewer asks why your numbers look too good.

Most graph benchmarks fail quietly. A few test nodes also sit in the training
mask, a NaN hides in the feature matrix, half the test set has no neighbour in
train, or the "high homophily" is just one dominant class. None of this throws
an error; it just makes the results wrong. `gnn-audit` looks for exactly these
traps and writes a short report you can share.

## Install

```bash
python -m pip install .
```

The only hard dependency is NumPy. PyTorch tensors and
`torch_geometric.data.Data` objects are accepted when those libraries are
installed, but neither is required.

## Quick start

```python
from gnn_audit import audit

report = audit(data, task="node_classification")  # PyG Data, or a dict
report.show()                                     # terminal summary
report.to_html("graph-audit.html")                # shareable report
report.to_markdown("graph-audit.md")
report.to_json("graph-audit.json")                # for CI / diffing
```

Plain dicts work too, which is handy for datasets that do not come from PyG:

```python
report = audit({
    "x": x,                    # (num_nodes, num_features)
    "edge_index": edge_index,  # (2, num_edges)
    "y": y,                    # (num_nodes,)
    "train_mask": train_mask,  # bool arrays, or index arrays
    "val_mask": val_mask,
    "test_mask": test_mask,
})
print(report.score, len(report.errors), len(report.warnings))
```

## What it checks

Every finding comes with a level (`error` / `warning` / `info`), a count,
concrete examples and a suggested fix.

**Structure** — isolated nodes, self-loops, duplicate edges, directed vs.
undirected edges, connected components and the size of the largest one,
degree distribution, edges pointing outside the graph.

**Features** — NaN/Inf values, constant columns, duplicated columns,
wildly different feature scales, nodes with an all-zero feature vector.

**Labels and splits** — overlapping train/val/test masks, nodes in no split,
classes missing from train, class-distribution shift between train and test,
test nodes with no neighbour in the training set.

**Homophily** — edge and node homophily, plus a class-adjusted value so a
dominant class cannot make the graph look more homophilic than it is.

**Leakage** — test nodes that are exact feature+label duplicates of training
nodes.

The HTML report includes a health score, the full check table and simple
charts of the degree distribution and the class balance of each split. It is
a single self-contained file with no external assets.

## Example

```bash
python examples/audit_synthetic.py
```

builds a synthetic graph with a few planted problems (a NaN, a constant and a
duplicated feature column, a train/test overlap and a leaked duplicate) and
writes the three report formats next to the script.

## Roadmap

- Link-prediction audits, including test edges left inside the message-passing graph
- `HeteroData` and multi-graph (graph classification) datasets
- Near-duplicate detection, not just exact duplicates
- A GitHub Action that fails CI when a split is broken

## License

MIT

## With PyTorch Geometric

`gnn-audit` also accepts a PyG `Data` object directly (duck-typing, no extra dependency):

```python
from torch_geometric.datasets import Planetoid
from gnn_audit import audit

data = Planetoid(root="/tmp/Cora", name="Cora")[0]
report = audit(data, task="node_classification")
report.show()
```

## 0.1.2 behavior and local verification

Run the install command from the extracted project root, then run
`python -m unittest discover -s tests -v` and `python examples/audit_synthetic.py`.
The example intentionally contains bad data. Expect two errors and four warnings.

Only node_classification is supported. Supply one label per node (N or N by 1)
and one split at a time. Boolean vectors are masks. Integer vectors are node
IDs, including integer 0/1 vectors. Convert binary indicators to bool explicitly.
Malformed shapes, invalid split indices and non-finite numeric labels raise
ValueError. Out-of-range edge IDs are reported as errors. A 2 by 2 edge
array is interpreted as two rows (source, target).

Split overlap is checked even without labels. Matching finite feature rows
and labels across distinct nodes trigger a warning. Inspect their identities
before removing any data. A shared node is counted separately as overlap.

Edge homophily counts valid non-loop edges with multiplicity. Its chance
baseline is the dot product of source and target class proportions over those
edges. For symmetric edges this equals the sum of squared degree shares.
Adjustment uses (observed - baseline) / (1 - baseline). If baseline is one,
the adjusted value is null in JSON and N/A in text. Node homophily averages
over nodes with neighbours using unique undirected neighbours.

## Reading scores in 0.1.2

The integrity score starts at 100. Each failed integrity check at error
level deducts 25 points, down to zero. Examples include an empty graph,
invalid endpoints, non-finite features, empty training or test sets and
overlap between two supplied splits. The weight is a heuristic. Check
report.errors even for high scores. Missing inputs limit the checks performed.
Scores from earlier versions included warnings and are not directly comparable.

Each finding keeps its original category and adds group and penalty.
Statistical diagnostics such as distribution shift and missing classes
remain visible without a penalty. Structural properties such as isolated
nodes, components and one-hop train coverage are informational.

stats["degree"] counts distinct neighbours in either direction, excluding
self-loops and invalid endpoints. stats["in_degree"] and stats["out_degree"]
count valid stored arcs including repeats and loops. num_edges is the raw
column count. A symmetric edge list stores two arcs per non-loop edge.

For optional public split checks install torch and torch-geometric and run
python examples/verify_planetoid.py from the repository root.
