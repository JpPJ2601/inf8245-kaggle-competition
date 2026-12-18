"""Leakage-safe evaluation of one jointly pooled source-to-destination ridge."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from experiment_kernel import predict_kernels
from solution import (
    DEFAULT_DATA,
    ROOT,
    load_data,
    normalized_ensemble,
    pearson_rows,
    predict_extended,
    response_matrix,
)


SCORED_LINES = ("HepG2", "Jurkat", "K562", "RPE1")
SVR_CONFIG = "pca32_c1_e005"
SVR_WEIGHT = 0.15


def _stable_number(value, salt):
    digest = hashlib.sha256((salt + str(value)).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _one_entry_per_gene(train, salt):
    official_validation = set(train.loc[train.fold.eq("val"), "target_gene"])
    eligible = train.loc[
        train.line.isin(SCORED_LINES)
        & ~train.extra_line
        & ~train.target_gene.isin(official_validation)
    ].copy()
    eligible["_choice"] = eligible.apply(
        lambda row: _stable_number(row["id"], salt), axis=1
    )
    rows = eligible.sort_values(["target_gene", "_choice"]).drop_duplicates(
        "target_gene", keep="first"
    )
    line_counts = train.groupby("target_gene").line.nunique()
    rows = rows.loc[rows.target_gene.map(line_counts).fillna(0).gt(1)].copy()
    rows["source_count"] = rows.target_gene.map(line_counts) - 1
    return rows.drop(columns="_choice").reset_index(drop=True)


def grouped_gene_folds(train, n_folds=3):
    """Partition target genes; keep their other-line rows available as queries."""
    if n_folds < 2:
        raise ValueError("At least two grouped folds are required.")
    entries = _one_entry_per_gene(train, "joint-source-destination")
    folds = np.array([_stable_number(gene, "joint-source-fold") % n_folds
                      for gene in entries.target_gene])
    return [
        entries.loc[folds == fold].drop(columns="source_count").reset_index(drop=True)
        for fold in range(n_folds)
        if np.any(folds == fold)
    ]


def test_like_entry_mask(train, test):
    """Create unique-gene masks with importance weights matching test strata."""
    entries = _one_entry_per_gene(train, "joint-source-mask")
    available_lines = train.groupby("target_gene").line.apply(set).to_dict()
    test_counts = test.apply(
        lambda row: len(available_lines.get(row.target_gene, set()) - {row.line}),
        axis=1,
    )
    test_strata = pd.DataFrame({
        "line": test.line.to_numpy(),
        "source_count": test_counts.to_numpy(),
    }).dropna()
    proportions = test_strata.value_counts(normalize=True).to_dict()
    entries = entries.loc[entries.source_count.gt(0)].copy()
    if entries.empty or not proportions:
        raise ValueError("No entries match the test source-availability schema.")
    entry_strata = list(zip(entries.line, entries.source_count))
    entries = entries.loc[
        [stratum in proportions for stratum in entry_strata]
    ].copy()
    if entries.empty:
        raise ValueError("No candidate masks share a test line/source-count stratum.")
    candidate_proportions = entries.groupby(
        ["line", "source_count"]
    ).size().div(len(entries)).to_dict()
    missing = set(proportions) - set(candidate_proportions)
    if missing:
        raise ValueError(f"No validation support for test strata: {sorted(missing)}")
    entries["evaluation_weight"] = [
        proportions[(line, source_count)]
        / candidate_proportions[(line, source_count)]
        for line, source_count in zip(entries.line, entries.source_count)
    ]
    return entries.reset_index(drop=True)


def _row_normalize(values, floor=None):
    centered = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    if floor is None:
        floor = 0.1 * np.median(norms)
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Invalid training response normalization floor.")
    return centered / np.maximum(norms, floor)[:, None] ** 0.25, floor


def _source_examples(observed, genes, line_order, line_medians, queries=None):
    """Build one row per destination, with every other observed line as a slot."""
    observed = observed.reset_index(drop=True)
    training_examples = queries is None
    queries = observed if training_examples else queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {
        line: dict(zip(group.target_gene, group.index))
        for line, group in observed.groupby("line")
    }
    cells = observed.n_cells.to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Invalid cell counts.")
    line_ids = {line: i for i, line in enumerate(line_order)}
    sources = np.zeros((len(queries), len(line_order), len(genes)))
    masks = np.zeros((len(queries), len(line_order)), dtype=bool)
    counts = np.zeros((len(queries), len(line_order)))
    destinations = np.zeros((len(queries), len(line_order)))
    labels = np.zeros((len(queries), len(genes)))
    targets = queries.target_gene.to_numpy()
    ids = queries.id.to_numpy()

    for row_index, query in queries.iterrows():
        destination = query.line
        if destination not in line_ids:
            raise ValueError(f"Unknown destination line {destination}.")
        destination_slot = line_ids[destination]
        destinations[row_index, destination_slot] = 1.0
        if not training_examples and query.target_gene in indexes.get(destination, {}):
            raise ValueError(f"Query {query.id} is already observed.")
        if training_examples:
            labels[row_index] = values[row_index]
        for source_slot, source in enumerate(line_order):
            if source == destination:
                continue
            source_index = indexes.get(source, {}).get(query.target_gene)
            if source_index is None:
                continue
            masks[row_index, source_slot] = True
            sources[row_index, source_slot] = values[source_index]
            counts[row_index, source_slot] = np.log1p(
                cells[source_index] / line_medians[source]
            )
    return sources, masks, counts, destinations, labels, targets, ids


def _interaction_features(projected, masks, counts, destinations):
    """Concatenate all source embeddings and their pairwise interactions."""
    interactions = []
    for left in range(projected.shape[1]):
        for right in range(left + 1, projected.shape[1]):
            pair_mask = masks[:, left] & masks[:, right]
            product = projected[:, left] * projected[:, right]
            interactions.append(product * pair_mask[:, None])
    pieces = [
        projected.reshape(len(projected), -1),
        *interactions,
        masks.astype(float),
        counts,
        destinations,
    ]
    return np.concatenate(pieces, axis=1)


def _fit_source_projection(sources, masks, rank):
    present = sources[masks]
    normalized, floor = _row_normalize(present)
    mean = normalized.mean(axis=0)
    _, _, vectors = np.linalg.svd(normalized - mean, full_matrices=False)
    components = vectors[:min(rank, len(vectors), len(mean) - 1)]
    if not len(components):
        raise ValueError("Too few independent source responses for projection.")
    return floor, mean, components


def _project_sources(sources, masks, floor, mean, components):
    flat = sources.reshape(-1, sources.shape[-1])
    normalized, _ = _row_normalize(flat, floor)
    projected = ((normalized - mean) @ components.T).reshape(
        len(sources), sources.shape[1], len(components)
    )
    projected[~masks] = 0.0
    return projected


def _ridge_coefficients(features, targets, alpha):
    gram = features.T @ features
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    eigenvalues = np.maximum(eigenvalues, 0)
    projected = eigenvectors.T @ (features.T @ targets)
    return eigenvectors @ (projected / (eigenvalues[:, None] + alpha))


class JointSourceModel:
    """Train one multi-source, mask-aware, destination-conditioned ridge."""

    ALPHAS = (0.1, 1.0, 10.0)
    SOURCE_RANK = 16

    def __init__(self):
        self.alpha = None

    def _fit_transform(self, sources, masks, counts, destinations, labels):
        self.source_floor, self.source_mean, self.source_components = (
            _fit_source_projection(sources, masks, self.SOURCE_RANK)
        )
        projected = _project_sources(
            sources, masks, self.source_floor, self.source_mean,
            self.source_components,
        )
        features = _interaction_features(projected, masks, counts, destinations)
        self.feature_mean = features.mean(axis=0)
        self.feature_scale = features.std(axis=0)
        self.feature_scale = np.where(self.feature_scale > 1e-8, self.feature_scale, 1.0)
        standardized = (features - self.feature_mean) / self.feature_scale
        labels, self.label_floor = _row_normalize(labels)
        self.label_mean = labels.mean(axis=0)
        self.label_scale = labels.std(axis=0)
        self.label_scale = np.where(self.label_scale > 1e-8, self.label_scale, 1.0)
        standardized_labels = (labels - self.label_mean) / self.label_scale
        return standardized, standardized_labels

    def fit(self, observed, genes):
        observed = observed.reset_index(drop=True)
        if observed.line.nunique() < 2:
            raise ValueError("At least two source lines are required.")
        self.genes = list(genes)
        self.line_order = sorted(observed.line.unique())
        self.line_medians = observed.groupby("line").n_cells.median().to_dict()
        sources, masks, counts, destinations, labels, targets, _ = _source_examples(
            observed, self.genes, self.line_order, self.line_medians
        )
        usable = masks.any(axis=1)
        sources, masks, counts = sources[usable], masks[usable], counts[usable]
        destinations, labels, targets = (
            destinations[usable], labels[usable], targets[usable]
        )
        if len(labels) < 4:
            raise ValueError("Too few multi-source training examples.")
        fold_ids = np.array([
            _stable_number(gene, "joint-source-inner-fold") % 5
            for gene in targets
        ])
        fit_rows, validation_rows = np.flatnonzero(fold_ids != 0), np.flatnonzero(fold_ids == 0)
        if len(validation_rows) < 2 or len(fit_rows) < 2:
            unique = sorted(set(targets))
            validation_genes = set(unique[::5]) or {unique[-1]}
            validation_rows = np.flatnonzero(np.isin(targets, list(validation_genes)))
            fit_rows = np.flatnonzero(~np.isin(targets, list(validation_genes)))
        if len(validation_rows) < 2 or len(fit_rows) < 2:
            raise ValueError("Insufficient gene groups for inner regularization.")

        validation_scores = {}
        inner = JointSourceModel()
        x_fit, y_fit = inner._fit_transform(
            sources[fit_rows], masks[fit_rows], counts[fit_rows],
            destinations[fit_rows], labels[fit_rows],
        )
        inner_validation_features = _interaction_features(
            _project_sources(
                sources[validation_rows], masks[validation_rows],
                inner.source_floor, inner.source_mean, inner.source_components,
            ),
            masks[validation_rows], counts[validation_rows],
            destinations[validation_rows],
        )
        x_validation = (
            inner_validation_features - inner.feature_mean
        ) / inner.feature_scale
        validation_truth, _ = _row_normalize(labels[validation_rows], inner.label_floor)
        gram = x_fit.T @ x_fit
        eigenvalues, eigenvectors = np.linalg.eigh(gram)
        eigenvalues = np.maximum(eigenvalues, 0)
        projected_labels = eigenvectors.T @ (x_fit.T @ y_fit)
        for alpha in self.ALPHAS:
            coefficients = eigenvectors @ (
                projected_labels / (eigenvalues[:, None] + alpha)
            )
            predicted = x_validation @ coefficients
            predicted = predicted * inner.label_scale + inner.label_mean
            validation_scores[alpha] = float(
                pearson_rows(
                    predicted,
                    validation_truth,
                    targets[validation_rows],
                    self.genes,
                ).mean()
            )
        self.alpha = max(self.ALPHAS, key=lambda alpha: validation_scores[alpha])
        self.inner_scores = validation_scores
        x, y = self._fit_transform(sources, masks, counts, destinations, labels)
        self.coefficients = _ridge_coefficients(x, y, self.alpha)
        self.training_ids = set(observed.id)
        self.training_targets = set(targets)
        return self

    def predict(self, observed, queries):
        observed = observed.reset_index(drop=True)
        queries = queries.reset_index(drop=True)
        sources, masks, counts, destinations, _, _, _ = _source_examples(
            observed, self.genes, self.line_order, self.line_medians, queries
        )
        if np.any(~masks.any(axis=1)):
            raise ValueError("A query has no available sources.")
        projected = _project_sources(
            sources, masks, self.source_floor, self.source_mean,
            self.source_components,
        )
        features = _interaction_features(projected, masks, counts, destinations)
        standardized = (features - self.feature_mean) / self.feature_scale
        predicted = standardized @ self.coefficients
        return predicted * self.label_scale + self.label_mean


def _scores(prediction, validation, genes, weights=None):
    scores = pearson_rows(
        prediction,
        validation[genes].to_numpy(dtype=float),
        validation.target_gene.to_numpy(),
        genes,
    )
    weights = np.ones(len(scores)) if weights is None else np.asarray(weights, dtype=float)
    if weights.shape != scores.shape or not np.isfinite(weights).all() or np.any(weights <= 0):
        raise ValueError("Invalid evaluation weights.")
    result = {"overall": float(np.average(scores, weights=weights)), "n": int(len(scores))}
    for line in sorted(validation.line.unique()):
        mask = validation.line.eq(line).to_numpy()
        result[line] = float(np.average(scores[mask], weights=weights[mask]))
    return result


def _observed_for_validation(train, validation):
    """Use one identical entry mask for both the champion and joint model."""
    masked_ids = set(validation.id)
    if not masked_ids.issubset(set(train.id)):
        raise ValueError("Validation entries are not a subset of training data.")
    return train.loc[~train.id.isin(masked_ids)].reset_index(drop=True)


def evaluate_split(train, validation, genes, label, evaluation_weights=None):
    """Compare the exact current champion with a leakage-safe joint ridge."""
    try:
        from experiment_svr_parameters import pairwise_svr_variants
    except ImportError as exc:
        raise RuntimeError(
            "The champion comparison needs scikit-learn for its PCA32 SVR. "
            "Run this experiment in the prepared Kaggle notebook; do not bypass "
            "local execution controls."
        ) from exc

    observed = _observed_for_validation(train, validation)
    kernel = predict_kernels(observed, validation, genes, (0.5,), (0.001,))[
        (0.5, 0.001)
    ]
    ridge = predict_extended(observed, validation, genes, ridge_alpha=3.0)
    champion_base = normalized_ensemble(kernel, ridge, 0.4)
    svr = pairwise_svr_variants(
        observed,
        validation,
        genes,
        config_names=(SVR_CONFIG,),
        blend_weights=(SVR_WEIGHT,),
    )[(SVR_CONFIG, SVR_WEIGHT)]
    champion = normalized_ensemble(champion_base, svr, SVR_WEIGHT)
    joint_model = JointSourceModel().fit(observed, genes)
    joint = joint_model.predict(observed, validation)
    return {
        "schema": label,
        "validation_entries": len(validation),
        "masked_genes": int(validation.target_gene.nunique()),
        "champion": _scores(champion, validation, genes, evaluation_weights),
        "joint_multisource": _scores(joint, validation, genes, evaluation_weights),
    }


def run(data_dir=DEFAULT_DATA, n_folds=3):
    train, test, genes = load_data(data_dir)
    results = []
    for fold, validation in enumerate(grouped_gene_folds(train, n_folds), start=1):
        print(f"Grouped-gene fold {fold}/{n_folds}", flush=True)
        results.append(evaluate_split(train, validation, genes, f"grouped_fold_{fold}"))
    masked = test_like_entry_mask(train, test)
    print("Test-like entry mask", flush=True)
    results.append(evaluate_split(
        train,
        masked,
        genes,
        "test_like_entry_mask",
        evaluation_weights=masked.evaluation_weight.to_numpy(),
    ))
    return {
        "champion": "kernel_bw0.5_penalty0.001 + ridge_alpha3_weight0.4 + "
                    "SVR_PCA32_weight0.15",
        "folds": n_folds,
        "results": results,
        "note": (
            "Exploratory only. In each split, every masked target is excluded "
            "from the outer training rows in both models; other measured rows "
            "of a validation gene remain usable as source inputs. "
            "The entry mask is importance-weighted to the test line/source-count distribution."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--folds", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "joint_source_experiment.json")
    args = parser.parse_args()
    results = run(args.data_dir, args.folds)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    print(f"Saved results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
