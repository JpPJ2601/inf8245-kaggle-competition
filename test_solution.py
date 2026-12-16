import unittest

import numpy as np
import pandas as pd

from solution import pearson_rows, predict_candidates, response_matrix, selection_mask


class MetricTests(unittest.TestCase):
    def test_excludes_target_and_scores_constant_as_zero(self):
        truth = np.array([[1.0, 2.0, np.nan, 4.0], [1.0, 2.0, 3.0, 4.0]])
        pred = np.array([[1.0, 2.0, -100.0, 4.0], [5.0, 5.0, 5.0, 5.0]])
        actual = pearson_rows(pred, truth, ["c", "outside"], ["a", "b", "c", "d"])
        np.testing.assert_allclose(actual, [1.0, 0.0])

    def test_rejects_nonfinite_scored_value(self):
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            pearson_rows(np.array([[1.0, np.nan]]), np.array([[1.0, 2.0]]), ["x"], ["a", "b"])

    def test_rejects_unexpected_missing_and_infinite_responses(self):
        with self.assertRaisesRegex(ValueError, "Unexpected missing"):
            response_matrix(pd.DataFrame({"target_gene": ["b"], "a": [np.nan]}), ["a"])
        with self.assertRaisesRegex(ValueError, "Infinite"):
            response_matrix(pd.DataFrame({"target_gene": ["a"], "a": [np.inf]}), ["a"])


class PredictionTests(unittest.TestCase):
    def setUp(self):
        self.genes = ["a", "b", "c"]
        self.observed = pd.DataFrame([
            {"id": "A_t1", "line": "A", "target_gene": "t1", "a": 1.0, "b": 2.0, "c": 3.0},
            {"id": "A_t2", "line": "A", "target_gene": "t2", "a": 2.0, "b": 3.0, "c": 5.0},
            {"id": "B_t1", "line": "B", "target_gene": "t1", "a": 2.0, "b": 3.0, "c": 4.0},
            {"id": "B_t2", "line": "B", "target_gene": "t2", "a": 3.0, "b": 5.0, "c": 7.0},
            {"id": "B_t3", "line": "B", "target_gene": "t3", "a": 4.0, "b": 6.0, "c": 8.0},
        ])
        self.observed["n_cells"] = 100

    def test_mean_uses_other_line_and_mappings_are_finite(self):
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        predictions = predict_candidates(self.observed, query, self.genes)
        np.testing.assert_allclose(predictions["mean"], [[4.0, 6.0, 8.0]])
        for result in predictions.values():
            self.assertTrue(np.isfinite(result).all())

    def test_rejects_query_present_in_training(self):
        query = pd.DataFrame([{"id": "A_t1", "line": "A", "target_gene": "t1"}])
        with self.assertRaisesRegex(ValueError, "already in observed"):
            predict_candidates(self.observed, query, self.genes)

    def test_gene_split_is_deterministic(self):
        split = selection_mask(["gene1", "gene2", "gene1"])
        self.assertEqual(split[0], split[2])
        np.testing.assert_array_equal(split, selection_mask(["gene1", "gene2", "gene1"]))

    def test_cell_weighting_uses_relative_source_counts(self):
        extra = self.observed.loc[self.observed["line"] == "B"].copy()
        extra["line"] = "C"
        extra["id"] = extra["id"].str.replace("B_", "C_", regex=False)
        extra[["a", "b", "c"]] *= 2
        observed = pd.concat([self.observed, extra], ignore_index=True)
        observed.loc[observed["id"] == "B_t3", "n_cells"] = 400
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        weighted = predict_candidates(observed, query, self.genes)["ridge_a1_cells0.5"]
        b_only = predict_candidates(observed[observed["id"] != "C_t3"], query, self.genes)["ridge_a1_b1"]
        c_only = predict_candidates(observed[observed["id"] != "B_t3"], query, self.genes)["ridge_a1_b1"]
        np.testing.assert_allclose(weighted, (2 * b_only + c_only) / 3)

    def test_invalid_cell_counts_fail(self):
        self.observed.loc[0, "n_cells"] = 0
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        with self.assertRaisesRegex(ValueError, "Cell counts"):
            predict_candidates(self.observed, query, self.genes)


if __name__ == "__main__":
    unittest.main()
