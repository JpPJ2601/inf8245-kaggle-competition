import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from kaggle_new_models import pairwise_models, svr_prediction
from prepare_final_candidates import pairwise_svr, write_submission


class FinalCandidateTests(unittest.TestCase):
    def test_svr_only_matches_original_pairwise_pipeline(self):
        rng = np.random.default_rng(42)
        genes = ["a", "b", "c", "d"]
        rows = []
        for line in ("A", "B", "C"):
            for i in range(41 if line != "A" else 40):
                rows.append(dict(id=f"{line}_t{i}", line=line, target_gene=f"t{i}",
                                 n_cells=100 + i, **dict(zip(genes, rng.normal(size=4)))))
        observed = pd.DataFrame(rows)
        query = pd.DataFrame([dict(id="A_t40", line="A", target_gene="t40")])
        def only_svr(x, y, q, groups):
            return {"svr_rbf_pca16": svr_prediction(x, y - 0.25 * x, q)}
        with patch("kaggle_new_models.pair_models", side_effect=only_svr):
            expected = pairwise_models(observed, query, genes)["svr_rbf_pca16"]
        np.testing.assert_allclose(pairwise_svr(observed, query, genes), expected, atol=1e-10)
        with self.assertRaisesRegex(ValueError, "already"):
            pairwise_svr(observed, query.assign(target_gene="t1"), genes)

    def test_submission_uses_sample_order_and_rejects_nonfinite(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pd.DataFrame({"id": ["b", "a"], "g1": [0, 0], "g2": [0, 0]}).to_csv(
                root / "sample_submission.csv", index=False
            )
            test = pd.DataFrame({"id": ["a", "b"]})
            output = root / "out.csv"
            write_submission(np.array([[1., 2.], [3., 4.]]), test, ["g1", "g2"], root, output)
            saved = pd.read_csv(output)
            self.assertEqual(saved.id.tolist(), ["b", "a"])
            np.testing.assert_allclose(saved[["g1", "g2"]], [[3., 4.], [1., 2.]])
            with self.assertRaisesRegex(ValueError, "Invalid"):
                write_submission(np.array([[1., np.nan], [3., 4.]]), test, ["g1", "g2"], root, output)


if __name__ == "__main__":
    unittest.main()
