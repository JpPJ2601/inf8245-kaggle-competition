import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from kaggle_new_models import apply_stack, fit_stack, gene_folds, multitask_models, pair_models, pairwise_models, validation_stack
from solution import pearson_rows, selection_mask


class NewModelTests(unittest.TestCase):
    def test_real_pair_models_predict_finite_multioutput(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(45, 6))
        y = 0.6 * x + rng.normal(size=(45, 6)) * 0.1
        result = pair_models(x, y, x[:3], [f"gene{i}" for i in range(len(x))])
        self.assertEqual(set(result), {"pls16", "reduced_rank_ridge16", "multitask_elasticnet",
                                      "svr_rbf_pca16", "autoencoder_ridge32"})
        for prediction in result.values():
            self.assertEqual(prediction.shape, (3, 6))
            self.assertTrue(np.isfinite(prediction).all())

    def test_pairwise_models_do_not_fit_held_out_target(self):
        rng = np.random.default_rng(2)
        rows = []
        genes = ["a", "b", "c"]
        for line in ("A", "B"):
            for i in range(41 if line == "B" else 40):
                rows.append(dict(id=f"{line}_t{i}", line=line, target_gene=f"t{i}", n_cells=100,
                                 **dict(zip(genes, rng.normal(size=3)))))
        observed = pd.DataFrame(rows)
        query = pd.DataFrame([dict(id="A_t40", line="A", target_gene="t40")])
        with patch("kaggle_new_models.pair_models", side_effect=lambda x, y, q, groups: {"fake": q}):
            output = pairwise_models(observed, query, genes)
        self.assertEqual(set(output), {"fake", "adaptive_sources"})
        self.assertTrue(all(np.isfinite(p).all() for p in output.values()))
        with self.assertRaisesRegex(ValueError, "already observed"):
            pairwise_models(observed, query.assign(target_gene="t1"), genes)

    def test_multitask_with_real_network_and_basal_data(self):
        rng = np.random.default_rng(5)
        genes = ["a", "b", "c"]
        rows = []
        for line in ("A", "B", "C"):
            for i in range(35 if line != "A" else 34):
                rows.append(dict(id=f"{line}_t{i}", line=line, target_gene=f"t{i}", n_cells=100,
                                 **dict(zip(genes, rng.normal(size=3)))))
        observed = pd.DataFrame(rows)
        basal = pd.DataFrame({"line": ["A", "B", "C"], "a": [1., 2., 4.],
                              "b": [3., 1., 2.], "c": [2., 3., 1.]})
        query = pd.DataFrame([dict(id="A_t34", line="A", target_gene="t34")])
        outputs = multitask_models(observed, query, genes, basal)
        self.assertEqual(set(outputs), {"multitask_onehot", "multitask_basal"})
        self.assertTrue(all(p.shape == (1, 3) and np.isfinite(p).all() for p in outputs.values()))
        single = multitask_models(observed, query, genes, basal, modes=("multitask_onehot",))
        np.testing.assert_allclose(single["multitask_onehot"], outputs["multitask_onehot"], atol=1e-8)
        with self.assertRaisesRegex(ValueError, "modes"):
            multitask_models(observed, query, genes, basal, modes=("invalid",))
        with self.assertRaisesRegex(ValueError, "basal"):
            multitask_models(observed, query, genes, basal.iloc[:2])

    def test_stack_ignores_target_and_crossfits_by_gene(self):
        rng = np.random.default_rng(9)
        genes = ["a", "b", "c", "d"]
        n = 48
        targets = [f"t{i}" for i in range(n)]
        truth = rng.normal(size=(n, 4))
        truth[0, 0] = np.nan
        targets[0] = "a"
        baseline = np.nan_to_num(truth) + rng.normal(scale=0.1, size=(n, 4))
        extra = rng.normal(size=(n, 4))
        predictions = {"best_kernel_ridge": baseline, "other": extra}
        validation = pd.DataFrame(truth, columns=genes)
        validation["target_gene"] = targets
        stack, names, weights = validation_stack(predictions, validation, genes)
        self.assertEqual(stack.shape, (n, 4))
        self.assertTrue(np.isfinite(stack).all())
        select = selection_mask(targets)
        score = pearson_rows(stack, truth, targets, genes)
        self.assertTrue(np.isfinite(score).all())
        one = np.array(targets) == "a"
        altered = truth.copy()
        altered[one, 0] = 123456
        _, weights2 = fit_stack({k: v[select] for k, v in predictions.items()},
                                 altered[select], np.array(targets)[select], genes)
        np.testing.assert_allclose(weights, weights2)
        self.assertEqual(apply_stack(predictions, names, weights).shape, (n, 4))
        self.assertEqual(gene_folds(["x", "x"], "stack").tolist()[0],
                         gene_folds(["x", "x"], "stack").tolist()[1])


if __name__ == "__main__":
    unittest.main()
