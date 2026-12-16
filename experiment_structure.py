"""Explore adaptive source weights and low-rank tensor completion."""

import hashlib
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from solution import DEFAULT_DATA, ROOT, load_data, normalized_ensemble, pearson_rows, predict_extended, residual_kernel, response_matrix
from experiment_kernel import predict_kernels
from experiment_allgene_kernel import fresh_split, score_candidates


def inner_mask(genes):
    return np.array([int(hashlib.sha256(("source-calibration-" + g).encode()).hexdigest()[:8], 16) % 4 == 0 for g in genes])


def normalize(x, q=None):
    x_center = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(x_center, axis=1)
    floor = 0.1 * np.median(norms)
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Invalid training response magnitude.")
    x_norm = x_center / np.maximum(norms, floor)[:, None] ** 0.25
    if q is None:
        return x_norm
    q_center = q - q.mean(axis=1, keepdims=True)
    q_norm = np.linalg.norm(q_center, axis=1)
    return x_norm, q_center / np.maximum(q_norm, floor)[:, None] ** 0.25


def reliability_features(x, cells, median):
    centered = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    if np.any(norms <= 0) or not np.isfinite(norms).all() or np.any(cells <= 0):
        raise ValueError("Invalid source norm or cell count.")
    return np.column_stack((np.log(norms), np.log(cells / median)))


def adaptive_predictions(observed, queries, genes):
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {line: dict(zip(group.target_gene, group.index)) for line, group in observed.groupby("line")}
    cells = observed.n_cells.to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Cell counts must be finite and positive.")
    medians = observed.groupby("line").n_cells.median().to_dict()
    sums = {strength: np.zeros((len(queries), len(genes))) for strength in (2, 5, 10)}
    totals = {strength: np.zeros(len(queries)) for strength in sums}
    for dest in sorted(queries.line.unique()):
        if dest not in indexes:
            raise ValueError(f"No training data for destination {dest}")
        rows = np.flatnonzero(queries.line.to_numpy() == dest)
        if any(queries.at[i, "target_gene"] in indexes[dest] for i in rows):
            raise ValueError("Query already observed.")
        for source in sorted(indexes):
            if source == dest:
                continue
            available = [(i, indexes[source][queries.at[i, "target_gene"]]) for i in rows
                         if queries.at[i, "target_gene"] in indexes[source]]
            if not available:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*available))
            shared = sorted(set(indexes[source]) & set(indexes[dest]))
            hold = inner_mask(shared)
            if hold.sum() < 5 or (~hold).sum() < 10:
                raise ValueError(f"Insufficient calibration pairs: {source} -> {dest}")
            src = np.array([indexes[source][gene] for gene in shared])
            dst = np.array([indexes[dest][gene] for gene in shared])
            x, y = values[src], values[dst]
            ix, iq = normalize(x[~hold], x[hold])
            iy = normalize(y[~hold])
            internal = residual_kernel(ix, iy, iq)
            quality = pearson_rows(internal, y[hold], np.array(shared)[hold], genes)
            features = reliability_features(x[hold], cells[src[hold]], medians[source])
            mean, scale = features.mean(axis=0), features.std(axis=0)
            scale = np.maximum(scale, 0.1)
            z = (features - mean) / scale
            intercept = quality.mean()
            coef = np.linalg.solve(z.T @ z + 50 * np.eye(z.shape[1]), z.T @ (quality - intercept))
            qfeatures = reliability_features(values[si], cells[si], medians[source])
            predicted_quality = np.clip(intercept + np.clip((qfeatures - mean) / scale, -3, 3) @ coef, 0, 1)
            xx, qq = normalize(x, values[si])
            pred = residual_kernel(xx, normalize(y), qq)
            for strength in sums:
                w = np.sqrt(cells[si] / medians[source]) * np.exp(strength * predicted_quality)
                sums[strength][qi] += w[:, None] * pred
                totals[strength][qi] += w
        print(f"Pesos adaptativos: {dest}", flush=True)
    if any(np.any(weight == 0) for weight in totals.values()):
        raise ValueError("Missing source observations.")
    return {f"adaptive_{strength}": sums[strength] / totals[strength][:, None] for strength in sums}


def tensor_completion(observed, queries, genes, rank, iterations=12, regularization=5.0):
    """Block-weighted ALS of target x line x response, with line intercepts."""
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    lines = sorted(observed.line.unique())
    targets = sorted(observed.target_gene.unique())
    target_index = {target: i for i, target in enumerate(targets)}
    indexes = {line: dict(zip(group.target_gene, group.index)) for line, group in observed.groupby("line")}
    for row in queries.itertuples():
        if row.line not in indexes or row.target_gene not in target_index:
            raise ValueError(f"Unknown query line or target: {row.line}/{row.target_gene}")
        if row.target_gene in indexes[row.line]:
            raise ValueError("Query already observed.")
    rng = np.random.default_rng(42)
    u = rng.normal(scale=0.1, size=(len(targets), rank))
    line_factors, line_means, line_rows = {}, {}, {}
    for line in lines:
        rows = observed.index[observed.line == line].to_numpy()
        matrix = normalize(values[rows])
        line_means[line] = matrix.mean(axis=0)
        line_rows[line] = (np.array([target_index[t] for t in observed.loc[rows, "target_gene"]]),
                           matrix - line_means[line])
    eye = np.eye(rank)
    for _ in range(iterations):
        for line, (ids, matrix) in line_rows.items():
            ul = u[ids]
            line_factors[line] = np.linalg.solve(ul.T @ ul + regularization * eye, ul.T @ matrix)
        gram = np.zeros((len(targets), rank, rank))
        rhs = np.zeros((len(targets), rank))
        for line, (ids, matrix) in line_rows.items():
            factor = line_factors[line]
            gram[ids] += factor @ factor.T / len(genes)
            rhs[ids] += matrix @ factor.T / len(genes)
        u = np.linalg.solve(gram + (regularization / len(genes)) * eye, rhs[..., None])[..., 0]
    result = np.stack([line_means[row.line] + u[target_index[row.target_gene]] @ line_factors[row.line]
                       for row in queries.itertuples()])
    if not np.isfinite(result).all():
        raise ValueError("Non-finite tensor predictions.")
    return result


def candidates(observed, queries, genes):
    kernel = predict_kernels(observed, queries, genes, (0.5,), (0.001,))[(0.5, 0.001)]
    ridge = predict_extended(observed, queries, genes, ridge_alpha=3.0)
    baseline = normalized_ensemble(kernel, ridge, 0.4)
    results = {"baseline": baseline}
    others = adaptive_predictions(observed, queries, genes)
    for rank in (8, 24, 48):
        print(f"Fatoração ALS posto {rank}", flush=True)
        others[f"tensor_als_rank{rank}"] = tensor_completion(observed, queries, genes, rank)
    for name, prediction in others.items():
        results[name] = prediction
        for weight in (0.1, 0.25, 0.5):
            results[f"baseline_plus_{name}_{weight:g}"] = normalized_ensemble(baseline, prediction, weight)
    return results


def run():
    train, _, genes = load_data(DEFAULT_DATA)
    observed = train.loc[train.fold == "train"].copy()
    validation = train.loc[train.fold == "val"].copy().reset_index(drop=True)
    print("Validacao oficial", flush=True)
    predictions = candidates(observed, validation, genes)
    table, _, _ = score_candidates(predictions, validation, genes)
    selected = table.iloc[0]["model"]
    baseline = table.loc[table.model == "baseline"].iloc[0].to_dict()
    rows = table.to_dict(orient="records")
    del predictions, observed, validation
    fresh_observed, fresh_validation = fresh_split(train)
    print("Diagnostico adicional", flush=True)
    fresh = candidates(fresh_observed, fresh_validation, genes)
    truth = fresh_validation[genes].to_numpy(dtype=float)
    targets = fresh_validation.target_gene.to_numpy()
    fresh_scores = {name: float(pearson_rows(p, truth, targets, genes).mean())
                    for name, p in fresh.items()}
    for row in rows:
        row["diagnostic"] = fresh_scores[row["model"]]
        row["threshold_met"] = bool(row["selection"] >= 0.634 and
                                     row["reporting"] >= baseline["reporting"] and
                                     row["diagnostic"] >= fresh_scores["baseline"])
    result = {"selected_on_selection": selected, "results": rows,
              "diagnostic_rows": len(fresh_validation),
              "note": "The reused validation and diagnostic are exploratory; not leaderboard scores."}
    path = ROOT / "outputs" / "structure_experiment.json"
    path.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    run()
