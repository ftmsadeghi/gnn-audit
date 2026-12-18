"""Tests for every check, on small synthetic graphs.

Runnable with pytest or plain unittest:
    python -m pytest tests/
    python -m unittest discover tests
"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gnn_audit import audit  # noqa: E402


def clean_graph(n=60, seed=0):
    """Two well-separated communities, stratified split, no traps."""
    rng = np.random.default_rng(seed)
    y = np.array([0] * (n // 2) + [1] * (n - n // 2))
    edges = []
    for i in range(n):
        # ring inside each community: nobody is isolated, one component
        j = (i + 1) % (n // 2) + (n // 2 if y[i] else 0)
        edges += [(i, j), (j, i)]
        for _ in range(3):
            j = int(rng.integers(0, n))
            if y[j] == y[i] and j != i:
                edges += [(i, j), (j, i)]
    edges += [(0, n // 2), (n // 2, 0)]  # bridge between communities
    edge_index = np.array(sorted(set(edges))).T
    x = rng.normal(size=(n, 8)) + y.reshape(-1, 1)
    # stratified split
    masks = {f"{name}_mask": np.zeros(n, dtype=bool)
             for name in ("train", "val", "test")}
    for cls in (0, 1):
        idx = rng.permutation(np.where(y == cls)[0])
        parts = np.array_split(idx, [int(.6 * len(idx)), int(.8 * len(idx))])
        for name, part in zip(("train", "val", "test"), parts):
            masks[f"{name}_mask"][part] = True
    return {"x": x, "edge_index": edge_index, "y": y, **masks}


def by_id(report):
    return {c.id: c for c in report.checks}


class TestCleanGraph(unittest.TestCase):
    def test_clean_graph_has_no_errors(self):
        report = audit(clean_graph())
        self.assertEqual(report.errors, [])
        self.assertGreaterEqual(report.score, 80)

    def test_stats(self):
        report = audit(clean_graph())
        self.assertEqual(report.stats["num_nodes"], 60)
        self.assertEqual(sum(report.stats["splits"].values()), 60)
        self.assertGreater(report.stats["homophily"]["edge"], 0.9)


class TestStructure(unittest.TestCase):
    def test_isolated_and_self_loops_and_duplicates(self):
        data = clean_graph()
        edges = data["edge_index"].tolist()
        edges[0] += [0, 1, 1]      # self-loop on 0, duplicate of an edge
        edges[1] += [0, 2, 2]
        data["edge_index"] = np.array(edges)
        data["x"] = np.vstack([data["x"], np.ones((1, 8))])  # isolated node
        data["y"] = np.append(data["y"], 0)
        for k in ("train_mask", "val_mask", "test_mask"):
            data[k] = np.append(data[k], False)
        checks = by_id(audit(data))
        self.assertEqual(checks["isolated_nodes"].count, 1)
        self.assertGreaterEqual(checks["self_loops"].count, 1)
        self.assertGreaterEqual(checks["duplicate_edges"].count, 1)

    def test_directed_detection(self):
        data = clean_graph()
        data["edge_index"] = data["edge_index"][:, ::2]  # drop reciprocals
        check = by_id(audit(data))["directedness"]
        self.assertIn("directed", check.title)

    def test_components(self):
        data = {"x": np.ones((6, 3)),
                "edge_index": np.array([[0, 1, 3, 4], [1, 0, 4, 3]]),
                "y": np.array([0, 0, 0, 1, 1, 1])}
        check = by_id(audit(data))["connected_components"]
        # {0,1}, {3,4} plus isolated singletons {2} and {5}
        self.assertEqual(check.count, 4)

    def test_out_of_range_edge(self):
        data = clean_graph()
        data["edge_index"] = np.hstack([data["edge_index"], [[0], [999]]])
        check = by_id(audit(data))["edge_out_of_range"]
        self.assertEqual(check.level, "error")


class TestFeatures(unittest.TestCase):
    def test_nan_constant_duplicate_zero_and_scale(self):
        data = clean_graph()
        x = data["x"].copy()
        x[0, 0] = np.nan
        x[:, 1] = 3.14            # constant
        x[:, 2] = x[:, 3]         # duplicate column
        x[:, 4] *= 10000          # wild scale
        data["x"] = x
        checks = by_id(audit(data))
        self.assertEqual(checks["feature_nan_inf"].level, "error")
        self.assertGreaterEqual(checks["constant_columns"].count, 1)
        self.assertGreaterEqual(checks["duplicate_columns"].count, 1)
        self.assertIn("feature_scale", checks)
        x[5] = 0                  # zero row (checked separately: it would
        checks = by_id(audit(data))  # otherwise break the constant column)
        self.assertGreaterEqual(checks["zero_feature_rows"].count, 1)


class TestSplits(unittest.TestCase):
    def test_mask_overlap_is_error(self):
        data = clean_graph()
        data["test_mask"] = data["test_mask"] | data["train_mask"]
        checks = by_id(audit(data))
        overlaps = [c for c in checks.values() if c.id.startswith("mask_overlap")]
        self.assertTrue(overlaps and overlaps[0].level == "error")

    def test_class_missing_in_train(self):
        data = clean_graph()
        train = np.zeros(60, dtype=bool)
        train[:30] = True          # only class 0
        test = np.zeros(60, dtype=bool)
        test[30:] = True
        data.update(train_mask=train, test_mask=test,
                    val_mask=np.zeros(60, dtype=bool))
        check = by_id(audit(data))["class_missing_in_train"]
        self.assertEqual(check.level, "error")

    def test_test_without_train_neighbour(self):
        # Two components; train in one, test in the other.
        n = 20
        edges = [(i, i + 1) for i in range(9)] + [(i, i + 1) for i in range(10, 19)]
        edges += [(b, a) for a, b in edges]
        train = np.zeros(n, dtype=bool); train[:10] = True
        test = np.zeros(n, dtype=bool); test[10:] = True
        data = {"x": np.random.default_rng(1).normal(size=(n, 4)),
                "edge_index": np.array(edges).T,
                "y": np.array([0] * 10 + [1] * 10),
                "train_mask": train, "test_mask": test}
        check = by_id(audit(data))["test_without_train_neighbour"]
        self.assertEqual(check.count, 10)


class TestHomophilyAndLeakage(unittest.TestCase):
    def test_heterophilic_warning(self):
        n = 40
        y = np.array([0, 1] * 20)
        edges = [(i, i + 1) for i in range(n - 1)]  # always opposite label
        edges += [(b, a) for a, b in edges]
        data = {"x": np.ones((n, 3)), "edge_index": np.array(edges).T, "y": y}
        report = audit(data)
        self.assertLess(report.stats["homophily"]["adjusted"], 0)
        self.assertEqual(by_id(report)["homophily"].level, "warning")

    def test_exact_duplicate_leakage(self):
        data = clean_graph()
        train_idx = np.where(data["train_mask"])[0][0]
        test_idx = np.where(data["test_mask"])[0][0]
        data["x"][test_idx] = data["x"][train_idx]
        data["y"][test_idx] = data["y"][train_idx]
        check = by_id(audit(data))["train_test_duplicates"]
        self.assertEqual(check.level, "error")
        self.assertGreaterEqual(check.count, 1)


class TestInputsAndOutputs(unittest.TestCase):
    def test_object_input_like_pyg_data(self):
        class FakeData:
            pass
        data = clean_graph()
        obj = FakeData()
        for k, v in data.items():
            setattr(obj, k, v)
        obj.num_nodes = 60
        self.assertEqual(audit(obj).stats["num_nodes"], 60)

    def test_list_input_and_index_masks(self):
        data = clean_graph()
        data["edge_index"] = data["edge_index"].tolist()
        data["train_mask"] = np.where(data["train_mask"])[0]
        report = audit(data)
        self.assertGreater(report.stats["splits"]["train"], 0)

    def test_report_files(self):
        report = audit(clean_graph())
        with tempfile.TemporaryDirectory() as tmp:
            html = report.to_html(Path(tmp) / "r.html").read_text()
            md = report.to_markdown(Path(tmp) / "r.md").read_text()
            payload = json.loads(report.to_json(Path(tmp) / "r.json").read_text())
        self.assertIn("Graph audit report", html)
        self.assertIn("<svg", html)
        self.assertIn("health score", md.lower())
        self.assertEqual(payload["score"], report.score)
        self.assertTrue(payload["checks"])


if __name__ == "__main__":
    unittest.main()
