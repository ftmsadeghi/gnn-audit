import unittest
from gnn_audit import audit


class IntegrityTests(unittest.TestCase):
    def test_reciprocal_and_repeated_edges(self):
        s = audit(dict(num_nodes=3, edge_index=[[0, 1, 1, 1], [1, 0, 2, 2]])).stats
        self.assertAlmostEqual(s["degree"]["mean"], 4 / 3)
        self.assertEqual(s["degree"]["max"], 2)
        self.assertEqual(s["in_degree"]["max"], 2)
        self.assertEqual(s["out_degree"]["max"], 3)

    def test_loop_and_out_of_bounds(self):
        r = audit(dict(num_nodes=2, edge_index=[[0, 1], [0, 2]]))
        self.assertEqual(r.stats["degree"]["mean"], 0)
        self.assertEqual(r.stats["in_degree"]["mean"], 0.5)
        self.assertEqual(r.score, 75)

    def test_diagnostics_do_not_penalize(self):
        r = audit(dict(x=[1, 1, 1], y=[0, 1, 1], train_mask=[0], test_mask=[1]))
        self.assertTrue(r.warnings)
        self.assertEqual(r.score, 100)
        self.assertEqual({c.group for c in r.checks},
                         {"Data integrity", "Statistical diagnostics", "Structural properties"})

    def test_two_errors(self):
        r = audit(dict(x=[float("nan"), 1], train_mask=[0], test_mask=[0]))
        self.assertEqual(r.score, 50)
        self.assertEqual(sum(c["penalty"] for c in r.to_dict()["checks"]), 50)

    def test_histogram(self):
        r = audit(dict(num_nodes=2, edge_index=[[0, 1], [1, 0]]))
        self.assertEqual(r.stats["degree"]["histogram"], [{"label": "1", "count": 2}])
