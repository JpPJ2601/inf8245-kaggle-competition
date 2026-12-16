"""Reproducible cross-cell-line knockdown prediction and validation."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "data"
ALPHAS = (0.1, 1.0, 10.0)
BLENDS = (0.0, 0.5, 1.0)
CELL_POWERS = (0.5, 1.0)
NEIGHBORS = (10, 30)
KERNEL_PENALTIES = (0.01, 0.1)
PCR_RANKS = (32, 128)
SUBMISSION_MODEL = "ensemble_kernel_all"


def load_data(data_dir):
    genes = pd.read_csv(data_dir / "genes.csv")
    scored = genes.loc[genes["scored"] == True, "gene_id"].tolist()
    sample = pd.read_csv(data_dir / "sample_submission.csv", nrows=0)
    if len(scored) != 500 or set(sample.columns[1:]) != set(scored):
        raise ValueError("The scored genes and sample submission columns disagree.")
    scored = sample.columns[1:].tolist()
    metadata = ["id", "line", "target_gene", "n_cells", "fold", "extra_line"]
    train = pd.read_parquet(data_dir / "train.parquet", columns=metadata + genes["gene_id"].tolist())
    test = pd.read_csv(data_dir / "test.csv")
    if train.duplicated(["line", "target_gene"]).any():
        raise ValueError("Duplicate training line/target pairs.")
    if not train["fold"].isin(["train", "val"]).all():
        raise ValueError("Unexpected fold in training data.")
    return train, test, scored


def response_matrix(frame, genes):
    values = frame[genes].to_numpy(dtype=np.float64, copy=True)
    targets = frame["target_gene"].to_numpy()
    for j, gene in enumerate(genes):
        if np.isinf(values[:, j]).any():
            raise ValueError(f"Infinite response for {gene}.")
        missing = ~np.isfinite(values[:, j])
        if np.any(missing & (targets != gene)):
            raise ValueError(f"Unexpected missing or infinite response for {gene}.")
    return np.nan_to_num(values, nan=0.0)


def pearson_rows(predictions, truth, targets, genes):
    """Competition metric, excluding the target and assigning zero to constants."""
    truth = truth.copy()
    predictions = predictions.copy()
    gene_index = {gene: i for i, gene in enumerate(genes)}
    for i, target in enumerate(targets):
        j = gene_index.get(target)
        if j is not None:
            truth[i, j] = np.nan
            predictions[i, j] = np.nan
    expected = np.ones_like(truth, dtype=bool)
    for i, target in enumerate(targets):
        j = gene_index.get(target)
        if j is not None:
            expected[i, j] = False
    if not np.isfinite(truth[expected]).all() or not np.isfinite(predictions[expected]).all():
        raise ValueError("Non-finite score input outside the knocked-down gene.")
    valid = np.isfinite(truth) & np.isfinite(predictions)
    count = valid.sum(axis=1)
    if np.any(count < 2):
        raise ValueError("Not enough finite values to compute correlation.")
    truth_mean = np.where(valid, truth, 0).sum(axis=1) / count
    pred_mean = np.where(valid, predictions, 0).sum(axis=1) / count
    y = np.where(valid, truth - truth_mean[:, None], 0)
    p = np.where(valid, predictions - pred_mean[:, None], 0)
    numerator = np.sum(y * p, axis=1)
    denominator = np.linalg.norm(y, axis=1) * np.linalg.norm(p, axis=1)
    return np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0)


def nonlinear_predictions(x, y, x_query):
    """Fit RBF kernel ridge and nearest-neighbor regressors on paired targets."""
    x_norm = np.einsum("ij,ij->i", x, x)
    query_norm = np.einsum("ij,ij->i", x_query, x_query)
    distances = np.maximum(x_norm[:, None] + x_norm[None, :] - 2 * x @ x.T, 0)
    query_distances = np.maximum(query_norm[:, None] + x_norm[None, :] - 2 * x_query @ x.T, 0)
    positive = distances[distances > 1e-12]
    if positive.size == 0:
        raise ValueError("Cannot fit nonlinear models on identical paired inputs.")
    bandwidth = np.median(positive)
    result = {}
    for k in NEIGHBORS:
        n = min(k, len(x))
        indices = np.argsort(query_distances, axis=1, kind="stable")[:, :n]
        result[f"knn_k{k}"] = y[indices].mean(axis=1)
    kernel = np.exp(-distances / bandwidth)
    query_kernel = np.exp(-query_distances / bandwidth)
    y_mean = y.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    eigenvalues = np.maximum(eigenvalues, 0)
    projection = eigenvectors.T @ (y - y_mean)
    query_projection = query_kernel @ eigenvectors
    for penalty in KERNEL_PENALTIES:
        result[f"rbf_a{penalty:g}"] = (
            query_projection @ (projection / (eigenvalues[:, None] + penalty * len(x)))
            + y_mean
        )
    return result


def residual_kernel(x, y, query):
    """Predict normalized residuals with an RBF kernel ridge mapping."""
    x_norm = np.einsum("ij,ij->i", x, x)
    query_norm = np.einsum("ij,ij->i", query, query)
    distance = np.maximum(x_norm[:, None] + x_norm[None, :] - 2 * x @ x.T, 0)
    query_distance = np.maximum(query_norm[:, None] + x_norm[None, :] - 2 * query @ x.T, 0)
    positive = distance[distance > 1e-12]
    if positive.size == 0:
        raise ValueError("Cannot fit residual kernel on identical inputs.")
    bandwidth = np.median(positive)
    kernel = np.exp(-distance / bandwidth)
    query_kernel = np.exp(-query_distance / bandwidth)
    residual = y - 0.25 * x
    mean = residual.mean(axis=0)
    eigenvalues, eigenvectors = np.linalg.eigh(kernel)
    eigenvalues = np.maximum(eigenvalues, 0)
    return (
        (query_kernel @ eigenvectors)
        @ ((eigenvectors.T @ (residual - mean)) / (eigenvalues[:, None] + 0.001 * len(x)))
        + mean + 0.25 * query
    )


def normalized_ensemble(kernel, linear, linear_weight=0.25):
    """Combine response directions without letting their scales dominate."""
    if kernel.shape != linear.shape or not 0 <= linear_weight <= 1:
        raise ValueError("Invalid ensemble predictions or weight.")
    if not np.isfinite(kernel).all() or not np.isfinite(linear).all():
        raise ValueError("Non-finite ensemble predictions.")

    def direction(values):
        centered = values - values.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)

    return (1 - linear_weight) * direction(kernel) + linear_weight * direction(linear)


def advanced_predictions(x, y, x_query):
    """Train an MLP with a training-only early-stopping split."""
    if len(x) < 10:
        raise ValueError("At least 10 paired training targets are needed for the neural network.")
    rng = np.random.default_rng(42)
    order = rng.permutation(len(x))
    n_val = max(2, int(len(x) * 0.15))
    fit, val = order[n_val:], order[:n_val]
    x_mean = x[fit].mean(axis=0)
    x_scale = np.sqrt(np.mean((x[fit] - x_mean) ** 2))
    y_mean = y[fit].mean(axis=0)
    y_scale = np.sqrt(np.mean((y[fit] - y_mean) ** 2))
    if x_scale <= 0 or y_scale <= 0:
        raise ValueError("Cannot fit a neural network to constant training data.")
    inputs = (x - x_mean) / x_scale
    labels = (y - y_mean) / y_scale
    dims = (x.shape[1], 128, 64, y.shape[1])
    weights = [rng.normal(0, np.sqrt(2 / dims[i]), (dims[i], dims[i + 1])) for i in range(3)]
    biases = [np.zeros(dims[i + 1]) for i in range(3)]
    parameters = weights + biases
    momentum = [np.zeros_like(p) for p in parameters]
    variance = [np.zeros_like(p) for p in parameters]
    best_loss = np.inf
    best = None
    stale = 0
    step = 0
    for epoch in range(150):
        for batch in np.array_split(rng.permutation(fit), max(1, int(np.ceil(len(fit) / 128)))):
            a0 = inputs[batch]
            a1 = np.maximum(0, a0 @ weights[0] + biases[0])
            a2 = np.maximum(0, a1 @ weights[1] + biases[1])
            out = a2 @ weights[2] + biases[2]
            d3 = 2 * (out - labels[batch]) / out.size
            d2 = (d3 @ weights[2].T) * (a2 > 0)
            d1 = (d2 @ weights[1].T) * (a1 > 0)
            gradients = [
                a0.T @ d1 + 1e-4 * weights[0],
                a1.T @ d2 + 1e-4 * weights[1],
                a2.T @ d3 + 1e-4 * weights[2],
                d1.sum(axis=0), d2.sum(axis=0), d3.sum(axis=0),
            ]
            step += 1
            for i, (parameter, gradient) in enumerate(zip(parameters, gradients)):
                momentum[i] = 0.9 * momentum[i] + 0.1 * gradient
                variance[i] = 0.999 * variance[i] + 0.001 * gradient ** 2
                parameter -= 0.001 * (momentum[i] / (1 - 0.9 ** step)) / (
                    np.sqrt(variance[i] / (1 - 0.999 ** step)) + 1e-8
                )
        h1 = np.maximum(0, inputs[val] @ weights[0] + biases[0])
        h2 = np.maximum(0, h1 @ weights[1] + biases[1])
        loss = np.mean((h2 @ weights[2] + biases[2] - labels[val]) ** 2)
        if not np.isfinite(loss):
            raise ValueError("Neural-network training produced a non-finite loss.")
        if loss < best_loss - 1e-5:
            best_loss = loss
            best = [p.copy() for p in parameters]
            stale = 0
        else:
            stale += 1
            if stale >= 12:
                break
    w1, w2, w3, b1, b2, b3 = best
    h1 = np.maximum(0, ((x_query - x_mean) / x_scale) @ w1 + b1)
    h2 = np.maximum(0, h1 @ w2 + b2)
    return {"mlp_128_64": (h2 @ w3 + b3) * y_scale + y_mean}


def predict_candidates(observed, queries, genes, include_advanced=True):
    """Predict from observed lines with linear and nonlinear pairwise models."""
    values = response_matrix(observed, genes)
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    lines = sorted(observed["line"].unique())
    by_line = {
        line: observed.index[observed["line"] == line].to_numpy()
        for line in lines
    }
    indexes = {
        line: {observed.at[i, "target_gene"]: i for i in indices}
        for line, indices in by_line.items()
    }
    for line, target in zip(queries["line"], queries["target_gene"]):
        if line in indexes and target in indexes[line]:
            raise ValueError(f"Query {line}/{target} is already in observed data.")
    raw_sum = np.zeros((len(queries), len(genes)))
    ridge_sum = {alpha: np.zeros_like(raw_sum) for alpha in ALPHAS}
    cell_sum = {power: np.zeros_like(raw_sum) for power in CELL_POWERS}
    cell_counts = {power: np.zeros(len(queries)) for power in cell_sum}
    pearson_sum = np.zeros_like(raw_sum)
    residual_sum = np.zeros_like(raw_sum)
    kernel_residual_sum = np.zeros_like(raw_sum)
    alternatives = {
        **{f"knn_k{k}": np.zeros_like(raw_sum) for k in NEIGHBORS},
        **{f"rbf_a{penalty:g}": np.zeros_like(raw_sum) for penalty in KERNEL_PENALTIES},
        **{f"pcr_r{rank}": np.zeros_like(raw_sum) for rank in PCR_RANKS},
    }
    if include_advanced:
        alternatives["mlp_128_64"] = np.zeros_like(raw_sum)
    alternative_counts = np.zeros(len(queries))
    cells = observed["n_cells"].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Cell counts must be finite and positive.")
    cell_medians = observed.groupby("line")["n_cells"].median().to_dict()
    counts = np.zeros(len(queries), dtype=int)

    for destination in sorted(queries["line"].unique()):
        if destination not in indexes:
            raise ValueError(f"No training data for destination line {destination}.")
        query_rows = np.flatnonzero(queries["line"].to_numpy() == destination)
        for source in lines:
            if source == destination:
                continue
            available = [
                (i, indexes[source][queries.at[i, "target_gene"]])
                for i in query_rows
                if queries.at[i, "target_gene"] in indexes[source]
            ]
            if not available:
                continue
            query_idx, source_idx = (np.array(x, dtype=int) for x in zip(*available))
            x_query = values[source_idx]
            raw_sum[query_idx] += x_query
            counts[query_idx] += 1

            shared = sorted(set(indexes[source]) & set(indexes[destination]))
            if len(shared) < 2:
                raise ValueError(f"Insufficient paired targets for {source} -> {destination}.")
            x = values[[indexes[source][gene] for gene in shared]]
            y = values[[indexes[destination][gene] for gene in shared]]
            x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
            x_centered = x - x_mean
            y_centered = y - y_mean
            gram = x_centered.T @ x_centered
            scale = np.trace(gram) / len(genes)
            if scale <= 0:
                raise ValueError(f"Zero variance for {source} -> {destination}.")
            eigenvalues, eigenvectors = np.linalg.eigh(gram)
            eigenvalues = np.maximum(eigenvalues, 0)
            projection = eigenvectors.T @ (x_centered.T @ y_centered)
            query_projection = (x_query - x_mean) @ eigenvectors
            w = np.sqrt(cells[source_idx] / cell_medians[source])
            alternative_counts[query_idx] += w
            centered_y = y - y.mean(axis=1, keepdims=True)
            row_norm = np.linalg.norm(centered_y, axis=1)
            floor = 0.1 * np.median(row_norm)
            if floor <= 0:
                raise ValueError(f"Zero median response norm for {source} -> {destination}.")
            normalized_y = centered_y / np.maximum(row_norm, floor)[:, None] ** 0.25
            normalized_mean = normalized_y.mean(axis=0)
            normalized_projection = eigenvectors.T @ (x_centered.T @ (normalized_y - normalized_mean))
            pearson_prediction = (
                query_projection @ (normalized_projection / (eigenvalues[:, None] + scale))
                + normalized_mean
            )
            pearson_sum[query_idx] += w[:, None] * pearson_prediction
            centered_x = x - x.mean(axis=1, keepdims=True)
            centered_query = x_query - x_query.mean(axis=1, keepdims=True)
            x_norms = np.linalg.norm(centered_x, axis=1)
            x_floor = 0.1 * np.median(x_norms)
            if x_floor <= 0:
                raise ValueError(f"Zero median input norm for {source} -> {destination}.")
            normalized_x = centered_x / np.maximum(x_norms, x_floor)[:, None] ** 0.25
            normalized_query = centered_query / np.maximum(
                np.linalg.norm(centered_query, axis=1), x_floor
            )[:, None] ** 0.25
            kernel_residual_sum[query_idx] += w[:, None] * residual_kernel(
                normalized_x, normalized_y, normalized_query
            )
            residual = normalized_y - 0.25 * normalized_x
            input_mean, residual_mean = normalized_x.mean(axis=0), residual.mean(axis=0)
            centered_input = normalized_x - input_mean
            residual_gram = centered_input.T @ centered_input
            residual_scale = np.trace(residual_gram) / len(genes)
            if residual_scale <= 0:
                raise ValueError(f"Zero normalized input variance for {source} -> {destination}.")
            residual_eigenvalues, residual_eigenvectors = np.linalg.eigh(residual_gram)
            residual_eigenvalues = np.maximum(residual_eigenvalues, 0)
            residual_projection = residual_eigenvectors.T @ (
                centered_input.T @ (residual - residual_mean)
            )
            residual_prediction = (
                (normalized_query - input_mean) @ residual_eigenvectors
                @ (residual_projection / (residual_eigenvalues[:, None] + residual_scale))
                + residual_mean + 0.25 * normalized_query
            )
            residual_sum[query_idx] += w[:, None] * residual_prediction
            for name, prediction in nonlinear_predictions(x, y, x_query).items():
                alternatives[name][query_idx] += w[:, None] * prediction
            if include_advanced:
                for name, prediction in advanced_predictions(x, y, x_query).items():
                    alternatives[name][query_idx] += w[:, None] * prediction
            for rank in PCR_RANKS:
                n = min(rank, len(eigenvalues))
                prediction = (
                    query_projection[:, -n:]
                    @ (projection[-n:] / (eigenvalues[-n:, None] + scale))
                    + y_mean
                )
                alternatives[f"pcr_r{rank}"][query_idx] += w[:, None] * prediction
            for alpha in ALPHAS:
                mapped = (
                    query_projection @ (projection / (eigenvalues[:, None] + alpha * scale))
                    + y_mean
                )
                ridge_sum[alpha][query_idx] += mapped
                if alpha == 1.0:
                    for power in cell_sum:
                        w = (cells[source_idx] / cell_medians[source]) ** power
                        cell_sum[power][query_idx] += w[:, None] * mapped
                        cell_counts[power][query_idx] += w
    if np.any(counts == 0):
        missing = queries.loc[counts == 0, "id"].tolist()
        raise ValueError(f"No other-line observations for: {missing[:5]}")
    baseline = raw_sum / counts[:, None]
    candidates = {"mean": baseline}
    for alpha in ALPHAS:
        mapped = ridge_sum[alpha] / counts[:, None]
        for blend in BLENDS[1:]:
            candidates[f"ridge_a{alpha:g}_b{blend:g}"] = (
                (1 - blend) * baseline + blend * mapped
            )
    for power in cell_sum:
        candidates[f"ridge_a1_cells{power:g}"] = cell_sum[power] / cell_counts[power][:, None]
    candidates["ridge_pearson025"] = pearson_sum / alternative_counts[:, None]
    candidates["ridge_residual025"] = residual_sum / alternative_counts[:, None]
    candidates["kernel_residual"] = kernel_residual_sum / alternative_counts[:, None]
    for name, total in alternatives.items():
        candidates[name] = total / alternative_counts[:, None]
    if include_advanced:
        for weight in (0.25, 0.5):
            candidates[f"ridge_mlp{weight:g}"] = (
                (1 - weight) * candidates["ridge_a1_cells0.5"] + weight * candidates["mlp_128_64"]
            )
    return candidates


def predict_extended(observed, queries, genes, ridge_alpha=10.0):
    """Fit residual ridge using all measured source genes."""
    if not np.isfinite(ridge_alpha) or ridge_alpha <= 0:
        raise ValueError("Ridge alpha must be finite and positive.")
    measured = [name for name in observed.columns if name.startswith("ENSG")]
    if not set(genes).issubset(measured):
        raise ValueError("Measured genes do not contain all scored genes.")
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    values = observed[measured].to_numpy(dtype=np.float64, copy=True)
    if np.isinf(values).any():
        raise ValueError("Infinite response in measured genes.")
    targets = observed["target_gene"].to_numpy()
    for line, group in observed.groupby("line"):
        rows = group.index.to_numpy()
        missing = np.isnan(values[rows])
        structural = missing.all(axis=0)
        for col in np.flatnonzero(missing.any(axis=0) & ~structural):
            if np.any(missing[:, col] & (targets[rows] != measured[col])):
                raise ValueError(f"Unexpected missing response for {measured[col]} in {line}.")
    values = np.nan_to_num(values, nan=0.0)
    positions = {gene: i for i, gene in enumerate(measured)}
    scored = [positions[gene] for gene in genes]
    indexes = {
        line: dict(zip(group["target_gene"], group.index))
        for line, group in observed.groupby("line")
    }
    cells = observed["n_cells"].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Cell counts must be finite and positive.")
    medians = observed.groupby("line")["n_cells"].median().to_dict()
    sums = np.zeros((len(queries), len(genes)))
    weights = np.zeros(len(queries))

    def normalize(x, query=None):
        x = x - x.mean(axis=1, keepdims=True)
        norms = np.linalg.norm(x, axis=1)
        floor = 0.1 * np.median(norms)
        if floor <= 0:
            raise ValueError("Zero median response norm in extended model.")
        x = x / np.maximum(norms, floor)[:, None] ** 0.25
        if query is None:
            return x
        query = query - query.mean(axis=1, keepdims=True)
        query = query / np.maximum(np.linalg.norm(query, axis=1), floor)[:, None] ** 0.25
        return x, query

    for destination in sorted(queries["line"].unique()):
        if destination not in indexes:
            raise ValueError(f"No training data for destination line {destination}.")
        query_rows = np.flatnonzero(queries["line"].to_numpy() == destination)
        for row in query_rows:
            if queries.at[row, "target_gene"] in indexes[destination]:
                raise ValueError(f"Query {queries.at[row, 'id']} is already in observed data.")
        for source in sorted(indexes):
            if source == destination:
                continue
            available = [
                (i, indexes[source][queries.at[i, "target_gene"]])
                for i in query_rows
                if queries.at[i, "target_gene"] in indexes[source]
            ]
            if not available:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*available))
            shared = sorted(set(indexes[source]) & set(indexes[destination]))
            if len(shared) < 2:
                raise ValueError(f"Insufficient paired targets for {source} -> {destination}.")
            source_rows = [indexes[source][gene] for gene in shared]
            destination_rows = [indexes[destination][gene] for gene in shared]
            x_all, q_all = values[source_rows], values[si]
            y = normalize(values[destination_rows][:, scored])
            base, query_base = normalize(x_all[:, scored], q_all[:, scored])
            residual = y - 0.25 * base
            y_mean = residual.mean(axis=0)
            x, x_query = normalize(x_all, q_all)
            x_mean = x.mean(axis=0)
            x = x - x_mean
            x_query = x_query - x_mean
            gram = x @ x.T
            scale = np.trace(gram) / len(measured)
            if scale <= 0:
                raise ValueError(f"Zero variance for {source} -> {destination}.")
            eigenvalues, eigenvectors = np.linalg.eigh(gram)
            eigenvalues = np.maximum(eigenvalues, 0)
            prediction = (
                ((x_query @ x.T) @ eigenvectors)
                @ ((eigenvectors.T @ (residual - y_mean)) / (eigenvalues[:, None] + ridge_alpha * scale))
                + y_mean + 0.25 * query_base
            )
            weight = np.sqrt(cells[si] / medians[source])
            sums[qi] += weight[:, None] * prediction
            weights[qi] += weight
    if np.any(weights == 0):
        raise ValueError("Missing other-line observations for some queries.")
    return sums / weights[:, None]


def selection_mask(targets):
    """Separate model selection and reporting by knocked-down gene."""
    return np.array([
        int(hashlib.sha256(gene.encode("utf-8")).hexdigest()[:8], 16) % 2 == 0
        for gene in targets
    ])


def run(data_dir, output_dir):
    train, test, genes = load_data(data_dir)
    observed = train.loc[train["fold"] == "train"].copy()
    validation = train.loc[train["fold"] == "val"].copy().reset_index(drop=True)
    if validation.empty:
        raise ValueError("The suggested validation fold is empty.")
    print("Computing validation predictions...", flush=True)
    candidates = predict_candidates(observed, validation, genes)
    candidates["ridge_residual_all"] = predict_extended(observed, validation, genes)
    candidates["ensemble_kernel_all"] = normalized_ensemble(
        candidates["kernel_residual"], candidates["ridge_residual_all"]
    )
    truth = validation[genes].to_numpy(dtype=np.float64)
    targets = validation["target_gene"].to_numpy()
    select = selection_mask(targets)
    if not select.any() or select.all():
        raise ValueError("Gene-based validation split is empty.")
    scores = {
        name: pearson_rows(pred, truth, targets, genes)
        for name, pred in candidates.items()
    }
    selection_scores = {name: float(score[select].mean()) for name, score in scores.items()}
    best_selection = max(selection_scores, key=selection_scores.get)
    chosen = SUBMISSION_MODEL
    if chosen not in candidates:
        raise ValueError(f"Configured submission model is unavailable: {chosen}")
    results = {
        "validation_rows": len(validation),
        "selection_rows": int(select.sum()),
        "holdout_rows": int((~select).sum()),
        "selection_genes": int(validation.loc[select, "target_gene"].nunique()),
        "holdout_genes": int(validation.loc[~select, "target_gene"].nunique()),
        "selected_model": chosen,
        "selection_best_model": best_selection,
        "models": {
            name: {
                "selection_pearson": selection_scores[name],
                "holdout_pearson": float(score[~select].mean()),
            }
            for name, score in scores.items()
        },
        "selected_holdout_by_line": {
            line: float(scores[chosen][(~select) & validation["line"].eq(line).to_numpy()].mean())
            for line in sorted(validation["line"].unique())
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    print("Fitting on all released data and predicting test rows...", flush=True)
    if chosen == "ensemble_kernel_all":
        kernel = predict_candidates(train, test, genes, include_advanced=False)["kernel_residual"]
        linear = predict_extended(train, test, genes)
        predictions = normalized_ensemble(kernel, linear)
    elif chosen == "ridge_residual_all":
        predictions = predict_extended(train, test, genes)
    else:
        predictions = predict_candidates(train, test, genes, include_advanced=chosen in {
            "mlp_128_64", "ridge_mlp0.25", "ridge_mlp0.5",
        })[chosen]
    if not np.isfinite(predictions).all():
        raise ValueError("Predictions contain non-finite values.")
    sample_ids = pd.read_csv(data_dir / "sample_submission.csv", usecols=["id"])["id"]
    if test["id"].duplicated().any() or sample_ids.duplicated().any() or set(test["id"]) != set(sample_ids):
        raise ValueError("Test IDs do not match the sample submission.")
    submission = pd.DataFrame(predictions, columns=genes)
    submission.insert(0, "id", test["id"])
    submission = submission.set_index("id").loc[sample_ids].reset_index()
    submission.to_csv(output_dir / "submission.csv", index=False, float_format="%.10g")
    print(f"Saved {len(submission)} predictions to {output_dir / 'submission.csv'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
