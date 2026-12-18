"""Integration checks for the standard PyG public splits."""
from pathlib import Path
import json
import numpy as np
from torch_geometric.datasets import Planetoid
from gnn_audit import audit

out = Path("planetoid-results")
out.mkdir(exist_ok=True)
for name in ("Cora", "CiteSeer", "PubMed"):
    data = Planetoid("datasets", name, split="public")[0]
    assert data.is_undirected() and not data.has_self_loops()
    report = audit(data)
    degree = np.bincount(data.edge_index[0].numpy(), minlength=data.num_nodes)
    stats = report.stats["degree"]
    assert np.allclose([stats["min"], stats["median"], stats["mean"], stats["max"]],
                       [degree.min(), np.median(degree), degree.mean(), degree.max()])
    assert sum(row["count"] for row in stats["histogram"]) == data.num_nodes
    assert not report.errors and report.score == 100
    report.to_markdown(out / f"{name}.md")
    report.to_html(out / f"{name}.html")
    report.to_json(out / f"{name}.json")
    assert json.loads((out / f"{name}.json").read_text()) == report.to_dict()
    broken = data.clone()
    broken.test_mask[0] = True
    broken.x[1, 0] = float("nan")
    bad = audit(broken)
    assert {c.id for c in bad.errors} == {"mask_overlap_train_test", "feature_nan_inf"}
    assert bad.score == 50
    print(name, stats["mean"], report.score, len(report.warnings), bad.score)
