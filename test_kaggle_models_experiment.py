import unittest
from unittest.mock import patch
import sys
import types

import numpy as np
import pandas as pd

from kaggle_models_experiment import component_predictions, evaluate, make_predictions, pairwise_components, pooled_ridge
from solution import selection_mask


class ModelExperimentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.genes = ["a", "b", "c"]
        rows = []
        for line in ("A", "B", "C"):
            for i in range(25 if line != "A" else 24):
                values = rng.normal(size=3)
                rows.append(dict(id=f"{line}_t{i}", line=line, target_gene=f"t{i}",
                                 n_cells=100, **dict(zip(self.genes, values))))
        self.observed = pd.DataFrame(rows)
        self.query = pd.DataFrame([dict(id="A_t24", line="A", target_gene="t24")])

    def test_components_are_weighted_and_leakage_is_rejected(self):
        def fake(x, y, q):
            return {"fake": q}

        with patch("kaggle_models_experiment.component_predictions", side_effect=fake):
            result = pairwise_components(self.observed, self.query, self.genes)
            self.assertEqual(result["fake"].shape, (1, 3))
            self.assertTrue(np.isfinite(result["fake"]).all())
            bad = self.query.assign(target_gene="t1")
            with self.assertRaisesRegex(ValueError, "already"):
                pairwise_components(self.observed, bad, self.genes)

    def test_global_and_destination_models_are_finite_and_reject_leakage(self):
        for by_destination in (False, True):
            result = pooled_ridge(self.observed, self.query, self.genes, by_destination)
            self.assertEqual(result.shape, (1, 3))
            self.assertTrue(np.isfinite(result).all())
            with self.assertRaisesRegex(ValueError, "already"):
                pooled_ridge(self.observed, self.query.assign(target_gene="t1"), self.genes, by_destination)

    def test_candidate_grid_and_ensemble_use_expected_names(self):
        names = {gene: "ENSG" + gene for gene in self.genes}
        observed = self.observed.rename(columns=names)
        genes = [names[gene] for gene in self.genes]
        with patch("kaggle_models_experiment.component_predictions", side_effect=lambda x, y, q: {"fake": q}):
            predictions = make_predictions(observed, self.query, genes)
        self.assertIn("kernel_b1_a0.001_ridgealpha10_weight0.25", predictions)
        self.assertIn("kernel_b0.5_a0.001_ridgealpha3_weight0.4", predictions)
        self.assertIn("current_plus_fake_0.1", predictions)
        self.assertIn("global_ridge", predictions)
        self.assertIn("destination_ridge", predictions)
        self.assertEqual(len([name for name in predictions if name.startswith("kernel_")]), 81)
        self.assertTrue(all(np.isfinite(pred).all() for pred in predictions.values()))

    def test_selection_per_line_is_based_on_selection_not_reporting(self):
        targets = [f"gene{i}" for i in range(100)]
        yes = [gene for gene in targets if selection_mask([gene])[0]][:2]
        no = [gene for gene in targets if not selection_mask([gene])[0]][:2]
        validation = pd.DataFrame({
            "line": ["A", "B", "A", "B"],
            "target_gene": [*yes, *no],
            "a": [1.] * 4, "b": [2.] * 4, "c": [3.] * 4,
        })
        positive = np.tile([1., 2., 3.], (4, 1))
        negative = -positive
        candidates = {"first": np.array([positive[0], negative[1], negative[2], positive[3]]),
                      "second": np.array([negative[0], positive[1], positive[2], negative[3]])}
        results, chosen, scores = evaluate(candidates, validation, self.genes)
        self.assertEqual(chosen, {"A": "first", "B": "second"})
        self.assertAlmostEqual(scores["selection"], 1.)
        self.assertAlmostEqual(scores["reporting"], -1.)
        self.assertEqual(len(results), 2)

    def test_components_produce_finite_multioutput_predictions(self):
        class FakePCA:
            def __init__(self, n_components, **kwargs):
                self.n_components = n_components

            def fit_transform(self, x):
                self.n_features = x.shape[1]
                return x[:, :self.n_components]

            def transform(self, x):
                return x[:, :self.n_components]

            def inverse_transform(self, x):
                return np.pad(x, ((0, 0), (0, self.n_features - x.shape[1])))

        class FakeRegressor:
            def __init__(self, **kwargs):
                pass

            def fit(self, x, y):
                self.mean = y.mean(axis=0)

            def predict(self, x):
                return np.broadcast_to(self.mean, (len(x), *np.shape(self.mean))).copy()

        class FakeLightGBM(FakeRegressor):
            def fit(self, x, y):
                if not isinstance(x, pd.DataFrame):
                    raise AssertionError("LightGBM training features must be named.")
                self.columns = x.columns
                super().fit(x, y)

            def predict(self, x):
                if not isinstance(x, pd.DataFrame) or not x.columns.equals(self.columns):
                    raise AssertionError("LightGBM prediction feature names must match training.")
                return super().predict(x)

        modules = {}
        for name in ("sklearn", "sklearn.decomposition", "sklearn.gaussian_process",
                     "sklearn.gaussian_process.kernels", "sklearn.linear_model", "lightgbm", "xgboost"):
            modules[name] = types.ModuleType(name)
        modules["sklearn.decomposition"].PCA = FakePCA
        modules["sklearn.gaussian_process"].GaussianProcessRegressor = FakeRegressor
        modules["sklearn.gaussian_process.kernels"].RBF = FakeRegressor
        modules["sklearn.linear_model"].BayesianRidge = FakeRegressor
        modules["lightgbm"].LGBMRegressor = FakeLightGBM
        modules["xgboost"].XGBRegressor = FakeRegressor
        rng = np.random.default_rng(42)
        x, y, q = rng.normal(size=(25, 3)), rng.normal(size=(25, 3)), rng.normal(size=(2, 3))
        with patch.dict(sys.modules, modules), patch("kaggle_models_experiment.mlp_prediction", return_value=np.zeros((2, 3))):
            predictions = component_predictions(x, y, q)
        self.assertEqual(set(predictions), {"mlp", "gaussian_process", "bayesian_ridge_pca",
                                           "lightgbm_shallow", "lightgbm_regularized",
                                           "xgboost_shallow", "xgboost_regularized"})
        for prediction in predictions.values():
            self.assertEqual(prediction.shape, (2, 3))
            self.assertTrue(np.isfinite(prediction).all())


if __name__ == "__main__":
    unittest.main()
