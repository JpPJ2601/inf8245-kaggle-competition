import unittest

import numpy as np
import pandas as pd

from experiment_svr_parameters import (
    BASELINE, SVR_CONFIGS, candidate_predictions, pairwise_svr_variants,
)
from solution import normalized_ensemble


class SvrParameterTests(unittest.TestCase):
    def test_candidate_blends_match_requested_direction_weights(self):
        rng = np.random.default_rng(42)
        baseline = rng.normal(size=(4, 6))
        svr = rng.normal(size=(4, 6))
        candidates = candidate_predictions(
            baseline, {
                ("pca16_c1_e005", 0.1): svr,
                ("pca32_c1_e005", 0.15): svr,
            }
        )
        self.assertIn(BASELINE, candidates)
        np.testing.assert_array_equal(candidates["kernel_ridge_only"], baseline)
        np.testing.assert_allclose(
            candidates["pca16_c1_e005_blend0.1"],
            normalized_ensemble(baseline, svr, 0.1),
        )
        np.testing.assert_array_equal(
            candidates[BASELINE], candidates["pca16_c1_e005_blend0.1"]
        )

    def test_candidate_grid_covers_rank_and_regularization_variants(self):
        self.assertEqual(len(SVR_CONFIGS), 5)
        self.assertIn("pca8_c1_e005", SVR_CONFIGS)
        self.assertIn("pca32_c1_e005", SVR_CONFIGS)
        self.assertEqual(SVR_CONFIGS["pca16_c3_e005"][1], 3.0)

    def test_selected_configuration_and_blend_weight_can_run_alone(self):
        rng = np.random.default_rng(42)
        genes = ["g1", "g2", "g3", "g4", "g5"]
        rows = []
        for line in ("A", "B", "C"):
            for i in range(41 if line != "A" else 40):
                rows.append({
                    "id": f"{line}_t{i}", "line": line, "target_gene": f"t{i}",
                    "n_cells": 100 + i,
                    **dict(zip(genes, rng.normal(size=len(genes)))),
                })
        observed = pd.DataFrame(rows)
        query = pd.DataFrame([
            {"id": "A_t40", "line": "A", "target_gene": "t40"}
        ])
        predictions = pairwise_svr_variants(
            observed, query, genes,
            config_names=("pca8_c1_e005",), blend_weights=(0.1,),
        )
        self.assertEqual(set(predictions), {("pca8_c1_e005", 0.1)})
        self.assertEqual(predictions[("pca8_c1_e005", 0.1)].shape, (1, len(genes)))


if __name__ == "__main__":
    unittest.main()
