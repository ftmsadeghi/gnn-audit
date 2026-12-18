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
pip install gnn-audit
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
