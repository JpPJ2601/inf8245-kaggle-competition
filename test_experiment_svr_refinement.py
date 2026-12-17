import unittest

import numpy as np
import pandas as pd

from experiment_svr_refinement import (
    BASELINE, alternate_split, candidate_parameters, filter_predictions,
    fit_output_filters, make_candidate,
)
from solution import normalized_ensemble


class SvrRefinementTests(unittest.TestCase):
    def test_baseline_matches_submitted_ensemble(self):
        rng = np.random.default_rng(42)
        kernel, ridge, svr = [rng.normal(size=(3, 5)) for _ in range(3)]
        components = ({(0.5, 0.001): kernel}, ridge, svr, {})
        prediction = make_candidate(components, pd.DataFrame({"line": ["a"] * 3}),
                                    candidate_parameters()[BASELINE])
        expected = normalized_ensemble(normalized_ensemble(kernel, ridge, 0.4), svr, 0.1)
        np.testing.assert_allclose(prediction, expected)

    def test_output_filter_is_fitted_per_line_and_rejects_missing_line(self):
        observed = pd.DataFrame([
            {"line": "a", "target_gene": "x", "g1": 1., "g2": -1., "g3": 0.},
            {"line": "a", "target_gene": "y", "g1": 2., "g2": -2., "g3": 0.},
            {"line": "b", "target_gene": "x", "g1": 0., "g2": 1., "g3": -1.},
            {"line": "b", "target_gene": "y", "g1": 0., "g2": 2., "g3": -2.},
        ])
        filters = fit_output_filters(observed, ["g1", "g2", "g3"], ["a", "b"])
        self.assertFalse(np.allclose(filters["a"], filters["b"]))
        prediction = np.ones((1, 3))
        with self.assertRaisesRegex(ValueError, "Missing output filter"):
            filter_predictions(prediction, pd.DataFrame({"line": ["c"]}), filters)

    def test_diagnostic_masks_only_one_nonofficial_entry_per_gene(self):
        rows = []
        for gene in ("a", "b", "c"):
            for line in ("x", "y"):
                rows.append({"target_gene": gene, "line": line, "extra_line": False,
                             "fold": "val" if gene == "a" and line == "x" else "train"})
        observed, held_out = alternate_split(pd.DataFrame(rows))
        self.assertEqual(set(held_out.target_gene), {"b", "c"})
        self.assertEqual(len(held_out), 2)
        for row in held_out.itertuples():
            self.assertFalse(((observed.target_gene == row.target_gene)
                              & (observed.line == row.line)).any())
            self.assertTrue((observed.target_gene == row.target_gene).any())


if __name__ == "__main__":
    unittest.main()
