import ast
import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_joint_sources import (
    JointSourceModel,
    _interaction_features,
    _observed_for_validation,
    _ridge_coefficients,
    _scores,
    grouped_gene_folds,
    test_like_entry_mask,
)

ROOT = Path(__file__).resolve().parent


class JointSourceExperimentTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.genes = ["a", "b", "c"]
        rows = []
        for line in ("K562", "RPE1", "Jurkat", "HepG2"):
            for i in range(20):
                row = {
                    "id": f"{line}_g{i}",
                    "line": line,
                    "target_gene": f"g{i}",
                    "target_symbol": f"g{i}",
                    "n_cells": 100 + i,
                    "fold": "train",
                    "extra_line": False,
                }
                row.update(dict(zip(self.genes, rng.normal(size=3))))
                rows.append(row)
        self.train = pd.DataFrame(rows)

    def test_interactions_learn_joint_signal_from_two_sources(self):
        rng = np.random.default_rng(17)
        examples = []
        labels = []
        for mask in ((True, True), (True, False), (False, True)):
            for _ in range(50):
                values = rng.uniform(-2, 2, size=2)
                examples.append((values, mask))
                labels.append(values[0] * values[1] if all(mask) else 0.0)
        projected = np.array([
            [[values[0]], [values[1]]] for values, _ in examples
        ])
        masks = np.array([mask for _, mask in examples])
        counts = masks.astype(float)
        destinations = np.ones((len(examples), 1))
        features = _interaction_features(projected, masks, counts, destinations)
        mean, scale = features.mean(axis=0), features.std(axis=0)
        scale[scale < 1e-8] = 1.0
        standardized = (features - mean) / scale
        truth = np.asarray(labels)[:, None]
        y_mean, y_scale = truth.mean(axis=0), truth.std(axis=0)
        coefficients = _ridge_coefficients(
            standardized, (truth - y_mean) / y_scale, 1e-8
        )

        def predict(a, b, availability):
            source = np.array([[[a], [b]]])
            mask = np.array([availability], dtype=bool)
            x = _interaction_features(
                source, mask, mask.astype(float), np.ones((1, 1))
            )
            return float((((x - mean) / scale) @ coefficients * y_scale + y_mean)[0, 0])

        joint = predict(1.5, 1.2, (True, True))
        one_source = predict(1.5, 0.0, (True, False))
        other_source = predict(0.0, 1.2, (False, True))
        self.assertAlmostEqual(joint, 1.8, delta=0.03)
        self.assertAlmostEqual(one_source, 0.0, delta=0.03)
        self.assertAlmostEqual(other_source, 0.0, delta=0.03)
        self.assertGreater(abs(joint - one_source - other_source), 1.0)

    def test_exact_entry_mask_preserves_other_sources_without_excluding_gene(self):
        validation = self.train.loc[self.train.id.eq("K562_g0")].reset_index(drop=True)
        observed = _observed_for_validation(self.train, validation)
        self.assertNotIn("K562_g0", set(observed.id))
        remaining_gene_rows = observed.loc[observed.target_gene.eq("g0")]
        self.assertEqual(len(remaining_gene_rows), 3)

        model = JointSourceModel().fit(observed, self.genes)
        prediction = model.predict(observed, validation)
        self.assertEqual(prediction.shape, (1, len(self.genes)))
        self.assertTrue(np.isfinite(prediction).all())
        self.assertIn("g0", model.training_targets)
        self.assertFalse(set(validation.id) & model.training_ids)

        with self.assertRaisesRegex(ValueError, "already observed"):
            model.predict(self.train, validation)

    def test_grouped_folds_are_gene_disjoint_and_leave_query_sources(self):
        folds = grouped_gene_folds(self.train, n_folds=3)
        self.assertEqual(len(folds), 3)
        validation = pd.concat(folds, ignore_index=True)
        self.assertEqual(validation.target_gene.nunique(), len(validation))
        for fold in folds:
            observed = _observed_for_validation(self.train, fold)
            for row in fold.itertuples():
                sources = observed.loc[
                    observed.target_gene.eq(row.target_gene)
                    & ~observed.line.eq(row.line)
                ]
                self.assertGreater(len(sources), 0)
                self.assertNotIn(row.id, set(observed.id))

    def test_metric_ignores_the_knocked_down_gene(self):
        validation = pd.DataFrame({
            "line": ["K562"],
            "target_gene": ["a"],
            "a": [1000.0],
            "b": [1.0],
            "c": [2.0],
        })
        score = _scores(np.array([[-500.0, 2.0, 4.0]]), validation, self.genes)
        self.assertAlmostEqual(score["overall"], 1.0)

    def test_mask_drops_candidate_strata_absent_from_test_before_weighting(self):
        test = pd.DataFrame([
            {"id": "K562_test0", "line": "K562", "target_gene": "g0"},
            {"id": "K562_test1", "line": "K562", "target_gene": "g1"},
        ])
        masked = test_like_entry_mask(self.train, test)
        self.assertEqual(set(masked.line), {"K562"})
        self.assertTrue(np.isfinite(masked.evaluation_weight).all())
        self.assertTrue((masked.evaluation_weight > 0).all())
        self.assertEqual(masked.target_gene.nunique(), len(masked))

    def test_notebook_baseline_snapshots_match_repository_sources_exactly(self):
        notebook = json.loads((ROOT / "kaggle_joint_sources.ipynb").read_text(
            encoding="utf-8"
        ))
        snapshot_cell = next(
            "".join(cell["source"])
            for cell in notebook["cells"]
            if cell["cell_type"] == "code" and "SNAPSHOT_SHA256" in "".join(cell["source"])
        )
        assignments = {}
        for node in ast.parse(snapshot_cell).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1:
                target = node.targets[0]
                if isinstance(target, ast.Name):
                    try:
                        assignments[target.id] = ast.literal_eval(node.value)
                    except (ValueError, TypeError):
                        pass
        self.assertEqual(
            assignments["SOLUTION_SOURCE"],
            (ROOT / "solution.py").read_text(encoding="utf-8"),
        )
        self.assertEqual(
            assignments["KERNEL_SOURCE"],
            (ROOT / "experiment_kernel.py").read_text(encoding="utf-8"),
        )
        self.assertEqual(
            assignments["JOINT_SOURCE"],
            (ROOT / "experiment_joint_sources.py").read_text(encoding="utf-8"),
        )

        def exact_nodes(path, wanted):
            source = path.read_text(encoding="utf-8")
            lines = source.splitlines()
            nodes = []
            for node in ast.parse(source).body:
                name = node.name if isinstance(node, ast.FunctionDef) else None
                if isinstance(node, ast.Assign):
                    name = next(
                        (target.id for target in node.targets if isinstance(target, ast.Name)),
                        None,
                    )
                if name in wanted:
                    nodes.append((node.lineno, "\n".join(lines[node.lineno - 1:node.end_lineno])))
            return "\n\n".join(text for _, text in sorted(nodes))

        normalize = exact_nodes(ROOT / "kaggle_models_experiment.py", {"normalize"})
        svr = exact_nodes(
            ROOT / "experiment_svr_parameters.py",
            {"SVR_CONFIGS", "BLEND_WEIGHTS", "pairwise_svr_variants"},
        )
        self.assertEqual(assignments["SVR_NORMALIZE_SOURCE"], normalize)
        self.assertEqual(assignments["SVR_PARAMETERS_SOURCE"], svr)
        for key, value in {
            "solution.py": assignments["SOLUTION_SOURCE"],
            "experiment_kernel.py": assignments["KERNEL_SOURCE"],
            "experiment_joint_sources.py": assignments["JOINT_SOURCE"],
            "svr_normalize": assignments["SVR_NORMALIZE_SOURCE"],
            "svr_parameters": assignments["SVR_PARAMETERS_SOURCE"],
        }.items():
            self.assertEqual(
                assignments["SNAPSHOT_SHA256"][key],
                hashlib.sha256(value.encode("utf-8")).hexdigest(),
            )


if __name__ == "__main__":
    unittest.main()
