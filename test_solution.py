import unittest
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from solution import advanced_predictions, nonlinear_predictions, normalized_ensemble, pearson_rows, predict_candidates, predict_extended, residual_kernel, response_matrix, run, selection_mask
from experiment_kernel import fresh_split, kernel_variants, predict_kernels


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
        predictions = predict_candidates(self.observed, query, self.genes, include_advanced=False)
        np.testing.assert_allclose(predictions["mean"], [[4.0, 6.0, 8.0]])
        for result in predictions.values():
            self.assertTrue(np.isfinite(result).all())

    def test_rejects_query_present_in_training(self):
        query = pd.DataFrame([{"id": "A_t1", "line": "A", "target_gene": "t1"}])
        with self.assertRaisesRegex(ValueError, "already in observed"):
            predict_candidates(self.observed, query, self.genes, include_advanced=False)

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
        weighted = predict_candidates(observed, query, self.genes, include_advanced=False)["ridge_a1_cells0.5"]
        b_only = predict_candidates(observed[observed["id"] != "C_t3"], query, self.genes, include_advanced=False)["ridge_a1_b1"]
        c_only = predict_candidates(observed[observed["id"] != "B_t3"], query, self.genes, include_advanced=False)["ridge_a1_b1"]
        np.testing.assert_allclose(weighted, (2 * b_only + c_only) / 3)

    def test_invalid_cell_counts_fail(self):
        self.observed.loc[0, "n_cells"] = 0
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        with self.assertRaisesRegex(ValueError, "Cell counts"):
            predict_candidates(self.observed, query, self.genes, include_advanced=False)

    def test_pearson_ridge_matches_normalized_target_reference(self):
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        actual = predict_candidates(self.observed, query, self.genes, include_advanced=False)
        x = self.observed.loc[self.observed["id"].isin(["B_t1", "B_t2"]), self.genes].to_numpy(dtype=float)
        y = self.observed.loc[self.observed["id"].isin(["A_t1", "A_t2"]), self.genes].to_numpy(dtype=float)
        xq = self.observed.loc[self.observed["id"] == "B_t3", self.genes].to_numpy(dtype=float)
        y = y - y.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(y, axis=1)
        y /= np.maximum(norms, 0.1 * np.median(norms))[:, None] ** 0.25
        xm, ym = x.mean(axis=0), y.mean(axis=0)
        z = x - xm
        gram = z.T @ z
        scale = np.trace(gram) / len(self.genes)
        expected = (xq - xm) @ np.linalg.solve(gram + scale * np.eye(len(self.genes)), z.T @ (y - ym)) + ym
        np.testing.assert_allclose(actual["ridge_pearson025"], expected, atol=1e-10)

    def test_residual_ridge_matches_direct_solution(self):
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        actual = predict_candidates(self.observed, query, self.genes, include_advanced=False)
        x = self.observed.loc[self.observed["id"].isin(["B_t1", "B_t2"]), self.genes].to_numpy(dtype=float)
        y = self.observed.loc[self.observed["id"].isin(["A_t1", "A_t2"]), self.genes].to_numpy(dtype=float)
        q = self.observed.loc[self.observed["id"] == "B_t3", self.genes].to_numpy(dtype=float)
        xc = x - x.mean(axis=1, keepdims=True)
        qc = q - q.mean(axis=1, keepdims=True)
        xn = np.linalg.norm(xc, axis=1)
        floor = 0.1 * np.median(xn)
        xc = xc / np.maximum(xn, floor)[:, None] ** 0.25
        qc = qc / np.maximum(np.linalg.norm(qc, axis=1), floor)[:, None] ** 0.25
        yc = y - y.mean(axis=1, keepdims=True)
        yn = np.linalg.norm(yc, axis=1)
        yc = yc / np.maximum(yn, 0.1 * np.median(yn))[:, None] ** 0.25
        residual = yc - 0.25 * xc
        xm, rm = xc.mean(axis=0), residual.mean(axis=0)
        z = xc - xm
        gram = z.T @ z
        scale = np.trace(gram) / len(self.genes)
        expected = (qc - xm) @ np.linalg.solve(gram + scale * np.eye(len(self.genes)), z.T @ (residual - rm)) + rm + 0.25 * qc
        np.testing.assert_allclose(actual["ridge_residual025"], expected, atol=1e-10)

    def test_extended_model_fits_training_and_handles_structural_missingness(self):
        observed = self.observed.rename(columns={"a": "ENSGa", "b": "ENSGb", "c": "ENSGc"})
        observed["ENSGextra"] = [np.nan, np.nan, 1.0, 3.0, 2.0]
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        genes = ["ENSGa", "ENSGb", "ENSGc"]
        result = predict_extended(observed, query, genes)
        self.assertEqual(result.shape, (1, 3))
        self.assertTrue(np.isfinite(result).all())
        np.testing.assert_allclose(result, predict_extended(observed, query, genes, ridge_alpha=10))
        alternative = predict_extended(observed, query, genes, ridge_alpha=3)
        self.assertFalse(np.allclose(result, alternative))
        with self.assertRaisesRegex(ValueError, "Ridge alpha"):
            predict_extended(observed, query, genes, ridge_alpha=0)
        observed.loc[2, "ENSGextra"] = np.nan
        with self.assertRaisesRegex(ValueError, "Unexpected missing response"):
            predict_extended(observed, query, genes)

    def test_advanced_models_are_reproducible_and_predict_multiple_outputs(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(80, 5))
        y = np.column_stack((x[:, 0] ** 2, np.sin(x[:, 1])))
        first = advanced_predictions(x, y, x[:4])
        second = advanced_predictions(x, y, x[:4])
        self.assertEqual(set(first), {"mlp_128_64"})
        for name in first:
            self.assertEqual(first[name].shape, (4, 2))
            self.assertTrue(np.isfinite(first[name]).all())
            np.testing.assert_array_equal(first[name], second[name])

    def test_nonlinear_predictions_match_reference(self):
        x = np.arange(12.0).reshape(-1, 1)
        y = np.column_stack([x[:, 0] ** 2, x[:, 0]])
        query = np.array([[0.1]])
        result = nonlinear_predictions(x, y, query)
        np.testing.assert_allclose(result["knn_k10"], y[:10].mean(axis=0)[None, :])
        distance = (x - x.T) ** 2
        bandwidth = np.median(distance[distance > 1e-12])
        kernel = np.exp(-distance / bandwidth)
        query_kernel = np.exp(-(query - x.T) ** 2 / bandwidth)
        mean = y.mean(axis=0)
        expected = query_kernel @ np.linalg.solve(kernel + 0.01 * len(x) * np.eye(len(x)), y - mean) + mean
        np.testing.assert_allclose(result["rbf_a0.01"], expected, atol=1e-10)

    def test_nonlinear_identical_inputs_fail_explicitly(self):
        with self.assertRaisesRegex(ValueError, "identical paired inputs"):
            nonlinear_predictions(np.ones((3, 2)), np.ones((3, 2)), np.ones((1, 2)))

    def test_residual_kernel_matches_direct_solution(self):
        x = np.array([[0., 1.], [1., 2.], [2., 0.], [3., 1.]])
        y = np.array([[1., 2.], [3., 1.], [0., 2.], [2., 3.]])
        q = np.array([[0.5, 1.5]])
        dist = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        qdist = ((q[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        bandwidth = np.median(dist[dist > 1e-12])
        k = np.exp(-dist / bandwidth)
        kq = np.exp(-qdist / bandwidth)
        residual = y - 0.25 * x
        mean = residual.mean(axis=0)
        expected = kq @ np.linalg.solve(k + 0.001 * len(x) * np.eye(len(x)), residual - mean) + mean + 0.25 * q
        np.testing.assert_allclose(residual_kernel(x, y, q), expected, atol=1e-10)

    def test_experimental_kernel_matches_baseline(self):
        x = np.array([[0., 1.], [1., 2.], [2., 0.], [3., 1.]])
        y = np.array([[1., 2.], [3., 1.], [0., 2.], [2., 3.]])
        q = np.array([[0.5, 1.5]])
        variants = kernel_variants(x, y, q)
        np.testing.assert_allclose(variants[(1.0, 0.001)], residual_kernel(x, y, q), atol=1e-10)
        self.assertEqual(len(variants), 9)
        distance = ((x[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        q_distance = ((q[:, None, :] - x[None, :, :]) ** 2).sum(axis=2)
        bandwidth = 2 * np.median(distance[distance > 1e-12])
        residual = y - 0.25 * x
        mean = residual.mean(axis=0)
        kernel = np.exp(-distance / bandwidth)
        expected = (np.exp(-q_distance / bandwidth) @
                    np.linalg.solve(kernel + 0.003 * len(x) * np.eye(len(x)), residual - mean)
                    + mean + 0.25 * q)
        np.testing.assert_allclose(variants[(2.0, 0.003)], expected, atol=1e-10)

    def test_experimental_pipeline_matches_baseline_and_rejects_leakage(self):
        query = pd.DataFrame([{"id": "A_t3", "line": "A", "target_gene": "t3"}])
        actual = predict_kernels(self.observed, query, self.genes)[(1.0, 0.001)]
        expected = predict_candidates(self.observed, query, self.genes, include_advanced=False)["kernel_residual"]
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        single = predict_kernels(self.observed, query, self.genes, (0.5,), (0.003,))
        self.assertEqual(list(single), [(0.5, 0.003)])
        query.loc[0, "target_gene"] = "t1"
        with self.assertRaisesRegex(ValueError, "already observed"):
            predict_kernels(self.observed, query, self.genes)

    def test_fresh_split_excludes_prior_validation_genes_and_masks_one_row(self):
        train = self.observed.copy()
        train["fold"] = "train"
        train["extra_line"] = False
        train.loc[train["target_gene"] == "t1", "fold"] = "val"
        observed, validation = fresh_split(train)
        self.assertEqual(validation["target_gene"].tolist(), ["t2"])
        self.assertEqual(len(train), len(observed) + len(validation))
        self.assertFalse(((observed["line"] == validation.loc[0, "line"]) &
                          (observed["target_gene"] == "t2")).any())

    def test_ensemble_is_scale_invariant_and_handles_constant_rows(self):
        x = np.array([[1., 2., 4.], [2., 2., 2.]])
        y = np.array([[4., 1., 2.], [1., 3., 2.]])
        result = normalized_ensemble(x, y)
        np.testing.assert_allclose(result, normalized_ensemble(12 * x + 7, 3 * y - 4))
        centered = y[1] - y[1].mean()
        np.testing.assert_allclose(result[1], 0.25 * centered / np.linalg.norm(centered))
        with self.assertRaisesRegex(ValueError, "Non-finite"):
            normalized_ensemble(np.array([[np.nan]]), np.array([[1.]]))

    def test_run_uses_configured_model_not_selection_winner(self):
        genes = ["a", "b", "c"]
        train = pd.DataFrame([
            {"fold": "train", "target_gene": "t0", "a": 1., "b": 2., "c": 3.},
            {"fold": "val", "target_gene": "t1", "a": 1., "b": 2., "c": 3.},
            {"fold": "val", "target_gene": "t2", "a": 1., "b": 2., "c": 3.},
        ])
        test = pd.DataFrame({"id": ["test1"]})
        validation = {
            "ridge_a1_cells0.5": np.array([[1., 2., 3.], [1., 2., 3.]]),
            "kernel_residual": np.array([[3., 2., 1.], [3., 2., 1.]]),
        }
        test_predictions = {
            "ridge_a1_cells0.5": np.array([[1., 2., 3.]]),
            "kernel_residual": np.array([[1., 2., 3.]]),
        }
        train["line"] = "A"
        with tempfile.TemporaryDirectory() as temp:
            data_dir = Path(temp)
            pd.DataFrame({"id": ["test1"]}).to_csv(data_dir / "sample_submission.csv", index=False)
            with patch("solution.load_data", return_value=(train, test, genes)), \
                 patch("solution.predict_candidates", side_effect=[validation, test_predictions]), \
                 patch("solution.predict_extended", side_effect=[np.array([[3., 2., 1.], [3., 2., 1.]]), np.array([[3., 1., 2.]])]), \
                 patch("solution.selection_mask", return_value=np.array([True, False])):
                run(data_dir, data_dir / "out")
            results = json.loads((data_dir / "out" / "validation.json").read_text())
            self.assertEqual(results["selection_best_model"], "ridge_a1_cells0.5")
            self.assertEqual(results["selected_model"], "ensemble_kernel_all")
            output = pd.read_csv(data_dir / "out" / "submission.csv")
            expected = normalized_ensemble(test_predictions["kernel_residual"], np.array([[3., 1., 2.]]))
            np.testing.assert_allclose(output[genes].to_numpy(dtype=float), expected, rtol=1e-9)


if __name__ == "__main__":
    unittest.main()
