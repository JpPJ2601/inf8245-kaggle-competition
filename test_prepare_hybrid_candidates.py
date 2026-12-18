import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from prepare_hybrid_candidates import read_prediction, recover_svr30
from solution import normalized_ensemble


class HybridCandidateTests(unittest.TestCase):
    def test_reweight_matches_direct_ensemble(self):
        rng = np.random.default_rng(42)
        baseline = rng.normal(size=(8, 20))
        svr = rng.normal(size=(8, 20))
        saved = normalized_ensemble(baseline, svr, 0.15)
        recovered, error = recover_svr30(saved, baseline)
        self.assertLess(error, 1e-10)
        np.testing.assert_allclose(recovered, normalized_ensemble(baseline, svr, 0.30), atol=1e-12)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            recover_svr30(saved, rng.normal(size=baseline.shape))

    def test_prediction_validation_and_alignment(self):
        queries = pd.DataFrame({"id": ["b", "a"]})
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "pred.csv"
            pd.DataFrame({"id": ["a", "b"], "g1": [1., 2.], "g2": [3., 4.]}).to_csv(path, index=False)
            np.testing.assert_array_equal(read_prediction(path, queries, ["g1", "g2"]), [[2, 4], [1, 3]])
            with self.assertRaisesRegex(ValueError, "columns or IDs"):
                read_prediction(path, queries, ["g2", "g1"])
            with self.assertRaisesRegex(ValueError, "columns or IDs"):
                read_prediction(path, pd.DataFrame({"id": ["b", "z"]}), ["g1", "g2"])


if __name__ == "__main__":
    unittest.main()
