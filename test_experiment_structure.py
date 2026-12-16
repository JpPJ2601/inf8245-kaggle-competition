import unittest

import numpy as np
import pandas as pd

from experiment_structure import adaptive_predictions, inner_mask, tensor_completion


class StructureTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.genes = ["a", "b", "c", "d", "e"]
        rows = []
        for line in ("A", "B", "C"):
            for i in range(60 if line != "A" else 59):
                rows.append(dict(id=f"{line}_t{i}", line=line, target_gene=f"t{i}",
                                 n_cells=100 + i, **dict(zip(self.genes, rng.normal(size=5)))))
        self.observed = pd.DataFrame(rows)
        self.query = pd.DataFrame([dict(id="A_t59", line="A", target_gene="t59")])

    def test_tensor_predicts_missing_line_and_rejects_leakage(self):
        pred = tensor_completion(self.observed, self.query, self.genes, rank=3, iterations=4)
        self.assertEqual(pred.shape, (1, 5))
        self.assertTrue(np.isfinite(pred).all())
        np.testing.assert_allclose(pred, tensor_completion(self.observed, self.query, self.genes, rank=3, iterations=4))
        with self.assertRaisesRegex(ValueError, "already observed"):
            tensor_completion(self.observed, self.query.assign(target_gene="t1"), self.genes, rank=3)

    def test_adaptive_prediction_handles_sources_and_rejects_leakage(self):
        self.assertTrue(inner_mask(["x", "x"])[0] == inner_mask(["x", "x"])[1])
        result = adaptive_predictions(self.observed, self.query, self.genes)
        self.assertEqual(set(result), {"adaptive_2", "adaptive_5", "adaptive_10"})
        self.assertTrue(all(v.shape == (1, 5) and np.isfinite(v).all() for v in result.values()))
        with self.assertRaisesRegex(ValueError, "already observed"):
            adaptive_predictions(self.observed, self.query.assign(target_gene="t1"), self.genes)


if __name__ == "__main__":
    unittest.main()
