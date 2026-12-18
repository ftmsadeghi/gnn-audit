import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from gnn_audit import audit


def findings(**data):
    return {c.id: c for c in audit(data).checks}


class RegressionTests(unittest.TestCase):
    def test_unlabelled(self):
        checks = findings(num_nodes=2, train_mask=[0], test_mask=[0])
        self.assertEqual(checks["mask_overlap_train_test"].level, "error")

    def test_bad_inputs(self):
        for data in (dict(y=[1]), dict(x=[[1]]), dict(y=[[1, 2], [3, 4]]),
                     dict(train_mask=[-1]), dict(test_mask=[2]), dict(val_mask=[0.5]),
                     dict(train_mask=[[True], [False]]), dict(y=[0, np.nan]),
                     dict(edge_index=np.zeros((3, 3), int)), dict(edge_index=[[0.3], [1]])):
            with self.subTest(data=data), self.assertRaises(ValueError):
                audit(dict(num_nodes=2, **data))

    def test_empty(self):
        self.assertEqual(findings(x=[])["empty_graph"].level, "error")
        self.assertEqual(findings(num_nodes=2, train_mask=[])["empty_train"].level, "error")

    def test_task(self):
        with self.assertRaises(ValueError):
            audit({}, task="link_prediction")

    def test_overlap_is_separate(self):
        checks = findings(x=[1, 2], y=[1, 1], train_mask=[0], test_mask=[0])
        self.assertEqual(checks["train_test_duplicates"].count, 0)

    def test_nonfinite(self):
        checks = findings(x=[[np.nan, 0], [0, 0]], y=[1, 1],
                          train_mask=[0], test_mask=[1])
        self.assertEqual(checks["train_test_duplicates"].count, 0)
        self.assertNotIn("duplicate_columns", checks)

    def test_single_class_exports(self):
        r = audit(dict(y=[1, 1], edge_index=[[0], [1]]))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "report"
            r.to_json(path)
            data = json.loads(path.read_text(encoding="utf8"), parse_constant=self.fail)
            self.assertIsNone(data["stats"]["homophily"]["adjusted"])
            for export in (r.to_html, r.to_markdown):
                export(path)
                self.assertIn("N/A", path.read_text(encoding="utf8"))

    def test_degree_baseline(self):
        h = audit(dict(y=[0, 1, 1, 1],
                       edge_index=[[0, 0, 0, 1, 2, 3], [1, 2, 3, 0, 0, 0]])).stats["homophily"]
        self.assertAlmostEqual(h["expected_by_chance"], 0.5)
        self.assertAlmostEqual(h["adjusted"], -1)

    def test_directed_baseline(self):
        h = audit(dict(y=[0, 1, 1], edge_index=[[0, 0, 1], [1, 2, 2]])).stats["homophily"]
        self.assertAlmostEqual(h["expected_by_chance"], 1 / 3)
        self.assertAlmostEqual(h["adjusted"], 0)
