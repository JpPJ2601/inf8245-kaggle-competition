import unittest

import numpy as np
import pandas as pd

from experiment_error_stack import apply_weights, crossfit_stack, error_analysis, fit_weights, meta_folds


class StackTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.genes = ["a", "b", "c", "d"]
        self.targets = [f"target{i}" for i in range(120)]
        truth = rng.normal(size=(120, 4))
        self.validation = pd.DataFrame(truth, columns=self.genes)
        self.validation["target_gene"] = self.targets
        self.validation["line"] = ["A", "B"] * 60
        self.components = {"baseline": truth + rng.normal(size=truth.shape) * 0.3,
                           "alternative": truth + rng.normal(size=truth.shape) * 0.5}

    def test_crossfit_weights_do_not_use_heldout_targets(self):
        pred, weights, folds = crossfit_stack(self.components, self.validation, self.genes)
        self.assertEqual(pred.shape, (120, 4))
        self.assertAlmostEqual(sum(weights.values()), 1)
        changed = self.validation.copy()
        held = meta_folds(self.targets) == 0
        changed.loc[held, self.genes] *= -1
        _, _, new_folds = crossfit_stack(self.components, changed, self.genes)
        self.assertEqual(folds["0"], new_folds["0"])
        self.assertTrue(all(weight >= 0 for weight in weights.values()))

    def test_masked_target_does_not_affect_weights(self):
        truth = self.validation[self.genes].to_numpy(copy=True)
        targets = self.targets.copy()
        targets[0] = "a"
        truth[0, 0] = np.nan
        weights = fit_weights(self.components, truth, targets, self.genes)
        truth[0, 0] = 100000
        self.assertEqual(weights, fit_weights(self.components, truth, targets, self.genes))
        self.assertTrue(np.isfinite(apply_weights(self.components, weights)).all())

    def test_error_analysis_has_magnitude_and_gene_stats(self):
        analysis, genes, targets = error_analysis(self.components, self.validation, self.genes, np.ones(120, dtype=bool))
        self.assertEqual(set(analysis["by_line"]), {"A", "B"})
        self.assertEqual(sum(row["n"] for row in analysis["by_magnitude"]), 120)
        self.assertEqual(len(genes), 4)
        self.assertEqual(len(targets), 120)
        self.assertAlmostEqual(analysis["error_correlations"]["baseline"]["baseline"], 1.)

    def test_removes_identical_error_component(self):
        copies = dict(self.components)
        copies["duplicate"] = copies["baseline"].copy()
        truth = self.validation[self.genes].to_numpy()
        weights = fit_weights(copies, truth, self.targets, self.genes)
        self.assertEqual(weights["duplicate"], 0.)


if __name__ == "__main__":
    unittest.main()
