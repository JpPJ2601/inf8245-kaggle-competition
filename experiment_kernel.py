"""Explore residual kernel parameters without changing the submission model."""

import argparse
import hashlib
import json
from pathlib import Path

from solution import (
    DEFAULT_DATA,
    ROOT,
    load_data,
    normalized_ensemble,
    pearson_rows,
    predict_extended,
    response_matrix,
    selection_mask,
)

import numpy as np
import pandas as pd

BANDWIDTHS = (0.5, 1.0, 2.0)
PENALTIES = (0.0003, 0.001, 0.003)
LINEAR_WEIGHTS = (0.1, 0.25, 0.4)


def kernel_variants(x, y, query, bandwidths=BANDWIDTHS, penalties=PENALTIES):
    """Fit the same residual model for each bandwidth and regularization."""
    x_norm = np.einsum("ij,ij->i", x, x)
    q_norm = np.einsum("ij,ij->i", query, query)
    distance = np.maximum(x_norm[:, None] + x_norm[None, :] - 2 * x @ x.T, 0)
    q_distance = np.maximum(q_norm[:, None] + x_norm[None, :] - 2 * query @ x.T, 0)
    positive = distance[distance > 1e-12]
    if not positive.size:
        raise ValueError("Cannot fit residual kernel on identical inputs.")
    median = np.median(positive)
    residual = y - 0.25 * x
    mean = residual.mean(axis=0)
    results = {}
    for bandwidth in bandwidths:
        kernel = np.exp(-distance / (median * bandwidth))
        q_kernel = np.exp(-q_distance / (median * bandwidth))
        eigenvalues, eigenvectors = np.linalg.eigh(kernel)
        eigenvalues = np.maximum(eigenvalues, 0)
        projected = eigenvectors.T @ (residual - mean)
        q_projected = q_kernel @ eigenvectors
        for penalty in penalties:
            results[(bandwidth, penalty)] = (
                q_projected @ (projected / (eigenvalues[:, None] + penalty * len(x)))
                + mean + 0.25 * query
            )
    return results


def predict_kernels(observed, queries, genes, bandwidths=BANDWIDTHS, penalties=PENALTIES):
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {
        line: dict(zip(group["target_gene"], group.index))
        for line, group in observed.groupby("line")
    }
    cells = observed["n_cells"].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Cell counts must be finite and positive.")
    medians = observed.groupby("line")["n_cells"].median().to_dict()
    sums = {
        (b, p): np.zeros((len(queries), len(genes)))
        for b in bandwidths for p in penalties
    }
    weights = np.zeros(len(queries))

    def normalize(x, query=None):
        centered = x - x.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1)
        floor = 0.1 * np.median(norms)
        if floor <= 0:
            raise ValueError("Zero median response norm.")
        normalized = centered / np.maximum(norms, floor)[:, None] ** 0.25
        if query is None:
            return normalized
        centered_query = query - query.mean(axis=1, keepdims=True)
        query_norm = np.linalg.norm(centered_query, axis=1)
        return normalized, centered_query / np.maximum(query_norm, floor)[:, None] ** 0.25

    for destination in sorted(queries["line"].unique()):
        if destination not in indexes:
            raise ValueError(f"No training data for destination line {destination}.")
        query_rows = np.flatnonzero(queries["line"].to_numpy() == destination)
        for i in query_rows:
            if queries.at[i, "target_gene"] in indexes[destination]:
                raise ValueError(f"Query {queries.at[i, 'id']} is already observed.")
        for source in sorted(indexes):
            if source == destination:
                continue
            available = [
                (i, indexes[source][queries.at[i, "target_gene"]])
                for i in query_rows if queries.at[i, "target_gene"] in indexes[source]
            ]
            if not available:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*available))
            shared = sorted(set(indexes[source]) & set(indexes[destination]))
            if len(shared) < 2:
                raise ValueError(f"Insufficient paired targets for {source} -> {destination}.")
            x = values[[indexes[source][gene] for gene in shared]]
            y = values[[indexes[destination][gene] for gene in shared]]
            x, q = normalize(x, values[si])
            y = normalize(y)
            weight = np.sqrt(cells[si] / medians[source])
            for key, prediction in kernel_variants(x, y, q, bandwidths, penalties).items():
                sums[key][qi] += weight[:, None] * prediction
            weights[qi] += weight
        print(f"Concluído: {destination}", flush=True)
    if np.any(weights == 0):
        raise ValueError("Missing other-line observations for some queries.")
    return {key: value / weights[:, None] for key, value in sums.items()}


def fresh_split(train):
    prior_genes = set(train.loc[train["fold"].eq("val"), "target_gene"])
    eligible = train.loc[~train["target_gene"].isin(prior_genes) & ~train["extra_line"]]
    counts = train.groupby("target_gene").size()
    rows = []
    for gene, group in eligible.groupby("target_gene"):
        if counts[gene] < 2:
            continue
        indices = group.index.tolist()
        digest = hashlib.sha256(("fresh" + gene).encode()).hexdigest()
        rows.append(indices[int(digest[:8], 16) % len(indices)])
    return train.drop(index=rows).reset_index(drop=True), train.loc[rows].reset_index(drop=True)


def evaluate(observed, validation, genes):
    kernels = predict_kernels(observed, validation, genes)
    linear = predict_extended(observed, validation, genes)
    targets = validation["target_gene"].to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    selection = selection_mask(targets)
    if not selection.any() or selection.all():
        raise ValueError("Gene-based validation split is empty.")
    scores = {}
    for (bandwidth, penalty), kernel in kernels.items():
        for weight in LINEAR_WEIGHTS:
            name = f"bandwidth{bandwidth:g}_penalty{penalty:g}_linear{weight:g}"
            prediction = normalized_ensemble(kernel, linear, weight)
            row_scores = pearson_rows(prediction, truth, targets, genes)
            scores[name] = {
                "selection": float(row_scores[selection].mean()),
                "reporting": float(row_scores[~selection].mean()),
                "overall": float(row_scores.mean()),
            }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "kernel_experiment.json")
    parser.add_argument("--submit", nargs=3, type=float, metavar=("BANDWIDTH", "PENALTY", "WEIGHT"),
                        help="Generate an experimental submission with the given parameters.")
    args = parser.parse_args()
    train, test, genes = load_data(args.data_dir)
    if args.submit:
        bandwidth, penalty, weight = args.submit
        if bandwidth not in BANDWIDTHS or penalty not in PENALTIES or weight not in LINEAR_WEIGHTS:
            parser.error("--submit parameters must belong to the tested grid")
        print("Gerando submissão experimental...", flush=True)
        kernel = predict_kernels(train, test, genes, (bandwidth,), (penalty,))[(bandwidth, penalty)]
        linear = predict_extended(train, test, genes)
        predictions = normalized_ensemble(kernel, linear, weight)
        sample_ids = pd.read_csv(args.data_dir / "sample_submission.csv", usecols=["id"])["id"]
        if (test["id"].duplicated().any() or sample_ids.duplicated().any()
                or set(test["id"]) != set(sample_ids)):
            raise ValueError("Test IDs do not match the sample submission.")
        if not np.isfinite(predictions).all():
            raise ValueError("Predictions contain non-finite values.")
        submission = pd.DataFrame(predictions, columns=genes, index=test["id"])
        submission.index.name = "id"
        submission = submission.loc[sample_ids]
        output = args.output.parent / "submission_kernel_experiment.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        submission.to_csv(output)
        print(f"Salvas {len(submission)} previsões em {output}", flush=True)
        return
    observed = train.loc[train["fold"] == "train"].copy()
    validation = train.loc[train["fold"] == "val"].copy().reset_index(drop=True)
    print("Experimento na validação oficial...", flush=True)
    official = evaluate(observed, validation, genes)
    del observed, validation
    print("Experimento no diagnóstico adicional...", flush=True)
    observed, validation = fresh_split(train)
    fresh = evaluate(observed, validation, genes)
    selected = max(official, key=lambda name: official[name]["selection"])
    results = {
        "selection_rule": "maximum official selection score",
        "selected": selected,
        "baseline": "bandwidth1_penalty0.001_linear0.25",
        "candidates": {
            name: {"official": official[name], "diagnostic": fresh[name]}
            for name in official
        },
        "note": "All splits have informed prior development and are exploratory, not independent.",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
