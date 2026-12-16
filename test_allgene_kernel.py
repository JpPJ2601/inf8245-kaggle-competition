import unittest

import numpy as np
import pandas as pd

from experiment_allgene_kernel import (
    _kernel_pair,
    _normalize,
    fresh_split,
    score_candidates,
)
from solution import residual_kernel


class AllGeneKernelTests(unittest.TestCase):
    def test_scored_feature_variant_matches_existing_residual_kernel(self):
        rng = np.random.default_rng(42)
        x = rng.normal(size=(20, 5))
        y = rng.normal(size=(20, 5))
        query = rng.normal(size=(3, 5))
        outputs = _kernel_pair(x, y, x, query, query)
        normalized_x, _ = _normalize(x, None, 0.25)
        normalized_y, _ = _normalize(y, None, 0.25)
        _, normalized_query = _normalize(x, query, 0.25)
        np.testing.assert_allclose(
            outputs["x0.25_y0.25_bw1_a0.001"],
            residual_kernel(normalized_x, normalized_y, normalized_query),
            atol=1e-10,
        )

    def test_fresh_split_excludes_original_validation_genes(self):
        frame = pd.DataFrame([
            {"id": f"{line}_{gene}", "line": line, "target_gene": gene,
             "fold": fold, "extra_line": extra}
            for line, gene, fold, extra in [
                ("A", "old", "val", False),
                ("A", "fresh", "train", False),
                ("B", "fresh", "train", False),
                ("C", "other", "train", True),
            ]
        ])
        observed, heldout = fresh_split(frame)
        self.assertEqual(heldout["target_gene"].tolist(), ["fresh"])
        self.assertEqual(len(observed) + len(heldout), len(frame))
        self.assertNotIn("old", set(heldout["target_gene"]))
        self.assertTrue(observed["extra_line"].any())

    def test_per_line_selection_uses_selection_subset_only(self):
        from solution import selection_mask
        targets = [f"gene{i}" for i in range(100)]
        selected = [g for g in targets if selection_mask([g])[0]][:2]
        reported = [g for g in targets if not selection_mask([g])[0]][:2]
        validation = pd.DataFrame({
            "line": ["A", "B", "A", "B"],
            "target_gene": selected + reported,
            "a": [1., 1., 1., 1.], "b": [2., 2., 2., 2.],
        })
        good = np.tile([1., 2.], (4, 1))
        bad = -good
        candidates = {
            "A_good_B_bad": np.array([good[0], bad[1], good[2], bad[3]]),
            "A_bad_B_good": np.array([bad[0], good[1], bad[2], good[3]]),
        }
        table, per_line, adaptive = score_candidates(candidates, validation, ["a", "b"])
        self.assertEqual(per_line, {"A": "A_good_B_bad", "B": "A_bad_B_good"})
        self.assertAlmostEqual(adaptive["selection"], 1.)
        self.assertAlmostEqual(table.iloc[0]["selection"], 0.)


if __name__ == "__main__":
    unittest.main()
