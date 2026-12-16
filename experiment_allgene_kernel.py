"""Test RBF kernels using all measured genes as inputs."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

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
    selection_mask,
)

INPUT_POWERS = (0.25, 0.5)
OUTPUT_POWERS = (0.25, 0.5)
BANDWIDTH_FACTORS = (0.5, 1.0)
PENALTIES = (0.0003, 0.001, 0.003)
BLEND_WEIGHTS = (0.1, 0.25)


def _normalize(train, query, power):
    centered = train - train.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    floor = 0.1 * np.median(norms)
    if not np.isfinite(floor) or floor <= 0:
        raise ValueError("Invalid training response norm.")
    normalized = centered / np.maximum(norms, floor)[:, None] ** power
    if query is None:
        return normalized, floor
    centered_query = query - query.mean(axis=1, keepdims=True)
    query_norms = np.linalg.norm(centered_query, axis=1)
    return normalized, centered_query / np.maximum(query_norms, floor)[:, None] ** power


def _kernel_pair(x, y, x_scored, query, query_scored):
    """Return all normalization, bandwidth and penalty variants for one pair."""
    outputs = {}
    n = len(x)
    if n < 2:
        raise ValueError("At least two paired training targets are required.")
    for input_power in INPUT_POWERS:
        x_norm, _ = _normalize(x, None, input_power)
        _, q_norm = _normalize(x, query, input_power)
        x_norm_sq = np.einsum("ij,ij->i", x_norm, x_norm)
        q_norm_sq = np.einsum("ij,ij->i", q_norm, q_norm)
        distances = np.maximum(x_norm_sq[:, None] + x_norm_sq[None, :] - 2 * x_norm @ x_norm.T, 0)
        query_distances = np.maximum(q_norm_sq[:, None] + x_norm_sq[None, :] - 2 * q_norm @ x_norm.T, 0)
        positive = distances[distances > 1e-12]
        if not positive.size:
            raise ValueError("Cannot fit kernel to identical paired inputs.")
        median_distance = np.median(positive)
        for output_power in OUTPUT_POWERS:
            y_norm, _ = _normalize(y, None, output_power)
            source_scored, _ = _normalize(x_scored, None, output_power)
            _, query_scored_norm = _normalize(x_scored, query_scored, output_power)
            residual = y_norm - 0.25 * source_scored
            residual_mean = residual.mean(axis=0)
            centered_residual = residual - residual_mean
            for bandwidth_factor in BANDWIDTH_FACTORS:
                kernel = np.exp(-distances / (median_distance * bandwidth_factor))
                query_kernel = np.exp(-query_distances / (median_distance * bandwidth_factor))
                eigenvalues, eigenvectors = np.linalg.eigh(kernel)
                eigenvalues = np.maximum(eigenvalues, 0)
                query_projection = query_kernel @ eigenvectors
                target_projection = eigenvectors.T @ centered_residual
                for penalty in PENALTIES:
                    pred = (
                        query_projection
                        @ (target_projection / (eigenvalues[:, None] + penalty * n))
                        + residual_mean + 0.25 * query_scored_norm
                    )
                    name = (
                        f"x{input_power:g}_y{output_power:g}_"
                        f"bw{bandwidth_factor:g}_a{penalty:g}"
                    )
                    outputs[name] = pred
    return outputs


def predict_allgene_kernel(observed, queries, genes):
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    measured = [column for column in observed.columns if column.startswith("ENSG")]
    if not set(genes).issubset(measured):
        raise ValueError("Measured genes do not contain all scored genes.")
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
    position = {gene: i for i, gene in enumerate(measured)}
    scored_indices = np.array([position[gene] for gene in genes])
    indexes = {
        line: dict(zip(group["target_gene"], group.index))
        for line, group in observed.groupby("line")
    }
    cells = observed["n_cells"].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Cell counts must be finite and positive.")
    cell_medians = observed.groupby("line")["n_cells"].median().to_dict()
    names = [
        f"x{x:g}_y{y:g}_bw{bw:g}_a{alpha:g}"
        for x in INPUT_POWERS for y in OUTPUT_POWERS
        for bw in BANDWIDTH_FACTORS for alpha in PENALTIES
    ]
    totals = {name: np.zeros((len(queries), len(genes))) for name in names}
    weight_totals = np.zeros(len(queries))

    for destination in sorted(queries["line"].unique()):
        if destination not in indexes:
            raise ValueError(f"No training data for destination {destination}.")
        query_rows = np.flatnonzero(queries["line"].to_numpy() == destination)
        for qi in query_rows:
            if queries.at[qi, "target_gene"] in indexes[destination]:
                raise ValueError(f"Query {queries.at[qi, 'id']} is already observed.")
        for source in sorted(indexes):
            if source == destination:
                continue
            available = [
                (qi, indexes[source][queries.at[qi, "target_gene"]])
                for qi in query_rows if queries.at[qi, "target_gene"] in indexes[source]
            ]
            if not available:
                continue
            query_indices, source_indices = (
                np.array(values, dtype=int) for values in zip(*available)
            )
            shared = sorted(set(indexes[source]) & set(indexes[destination]))
            if len(shared) < 2:
                raise ValueError(f"Insufficient paired targets for {source} -> {destination}.")
            source_train_rows = np.array([indexes[source][gene] for gene in shared], dtype=int)
            destination_train_rows = np.array([indexes[destination][gene] for gene in shared], dtype=int)
            predictions = _kernel_pair(
                values[source_train_rows],
                values[destination_train_rows][:, scored_indices],
                values[source_train_rows][:, scored_indices],
                values[source_indices],
                values[source_indices][:, scored_indices],
            )
            row_weights = np.sqrt(cells[source_indices] / cell_medians[source])
            weight_totals[query_indices] += row_weights
            for name, prediction in predictions.items():
                totals[name][query_indices] += row_weights[:, None] * prediction
        print(f"Kernel all-gene concluído: {destination}", flush=True)
    if np.any(weight_totals == 0):
        raise ValueError("Some queries lack observations in other lines.")
    return {name: value / weight_totals[:, None] for name, value in totals.items()}


def fresh_split(train):
    prior = set(train.loc[train["fold"].eq("val"), "target_gene"])
    eligible = train.loc[~train["target_gene"].isin(prior) & ~train["extra_line"]]
    counts = train.groupby("target_gene").size()
    rows = []
    for gene, group in eligible.groupby("target_gene"):
        if counts[gene] < 2:
            continue
        indices = group.index.tolist()
        digest = hashlib.sha256(("allgene-kernel-fresh" + gene).encode()).hexdigest()
        rows.append(indices[int(digest[:8], 16) % len(indices)])
    if not rows:
        raise ValueError("No eligible fresh-validation rows.")
    return train.drop(index=rows).reset_index(drop=True), train.loc[rows].reset_index(drop=True)


def build_candidates(observed, queries, genes):
    allgene = predict_allgene_kernel(observed, queries, genes)
    scored = predict_kernels(observed, queries, genes, (0.5, 1.0), (0.001,))[
        (0.5, 0.001)
    ]
    linear = predict_extended(observed, queries, genes, ridge_alpha=3.0)
    baseline = normalized_ensemble(scored, linear, 0.4)
    candidates = {"baseline_scored_kernel_ridge3_w0.4": baseline}
    for name, prediction in allgene.items():
        candidates[f"allgene_{name}"] = prediction
        for weight in BLEND_WEIGHTS:
            candidates[f"baseline_plus_allgene_{name}_w{weight:g}"] = normalized_ensemble(
                baseline, prediction, weight
            )
    return candidates


def score_candidates(candidates, validation, genes):
    targets = validation["target_gene"].to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    select = selection_mask(targets)
    if not select.any() or select.all():
        raise ValueError("Empty selection or reporting set.")
    scores = {
        name: pearson_rows(prediction, truth, targets, genes)
        for name, prediction in candidates.items()
    }
    lines = validation["line"].to_numpy()
    rows = []
    for name, values in scores.items():
        row = {
            "model": name,
            "selection": float(values[select].mean()),
            "reporting": float(values[~select].mean()),
        }
        for line in sorted(set(lines)):
            mask = lines == line
            row[f"{line}_selection"] = float(values[mask & select].mean())
            row[f"{line}_reporting"] = float(values[mask & ~select].mean())
        rows.append(row)
    table = pd.DataFrame(rows).sort_values("selection", ascending=False).reset_index(drop=True)
    per_line = {
        line: max(scores, key=lambda name: scores[name][(lines == line) & select].mean())
        for line in sorted(set(lines))
    }
    adaptive = np.empty_like(next(iter(candidates.values())))
    for line, model in per_line.items():
        adaptive[lines == line] = candidates[model][lines == line]
    adaptive_score = pearson_rows(adaptive, truth, targets, genes)
    return table, per_line, {
        "selection": float(adaptive_score[select].mean()),
        "reporting": float(adaptive_score[~select].mean()),
        "by_line_selection_models": per_line,
    }


def run(data_dir, output_dir):
    train, _, genes = load_data(data_dir)
    observed = train.loc[train["fold"] == "train"].copy()
    validation = train.loc[train["fold"] == "val"].copy().reset_index(drop=True)
    print("Avaliação na validação oficial...", flush=True)
    official = build_candidates(observed, validation, genes)
    official_table, per_line_model, adaptive_score = score_candidates(
        official, validation, genes
    )
    selected_global = str(official_table.iloc[0]["model"])
    selected_per_line = per_line_model
    selected_global_score = {
        "selection": float(official_table.iloc[0]["selection"]),
        "reporting": float(official_table.iloc[0]["reporting"]),
    }
    allgene_only = official_table.loc[official_table["model"].str.startswith("allgene_")]
    allgene_blends = official_table.loc[
        official_table["model"].str.startswith("baseline_plus_allgene_")
    ]
    best_allgene_only = allgene_only.iloc[0].to_dict()
    best_allgene_blend = allgene_blends.iloc[0].to_dict()
    official_top_20 = official_table.head(20).to_dict(orient="records")

    del official, official_table
    fresh_observed, fresh_validation = fresh_split(train)
    print("Avaliação em genes novos...", flush=True)
    fresh = build_candidates(fresh_observed, fresh_validation, genes)
    fresh_truth = fresh_validation[genes].to_numpy(dtype=float)
    fresh_targets = fresh_validation["target_gene"].to_numpy()
    fresh_lines = fresh_validation["line"].to_numpy()
    fresh_scores = {
        name: pearson_rows(pred, fresh_truth, fresh_targets, genes)
        for name, pred in fresh.items()
    }
    fresh_table_rows = []
    for name, values in fresh_scores.items():
        row = {"model": name, "pearson": float(values.mean())}
        for line in sorted(set(fresh_lines)):
            row[line] = float(values[fresh_lines == line].mean())
        fresh_table_rows.append(row)
    fresh_table = pd.DataFrame(fresh_table_rows).sort_values(
        "pearson", ascending=False
    ).reset_index(drop=True)
    baseline_name = "baseline_scored_kernel_ridge3_w0.4"
    fresh_per_line = {}
    fresh_per_line_score = np.empty_like(fresh[baseline_name])
    for line in sorted(set(fresh_lines)):
        fresh_per_line[line] = selected_per_line[line]
        mask = fresh_lines == line
        fresh_per_line_score[mask] = fresh[selected_per_line[line]][mask]
    fresh_per_line_rows = pearson_rows(
        fresh_per_line_score, fresh_truth, fresh_targets, genes
    )
    results = {
        "features": "all measured genes (6,546) as RBF inputs; 500 scored genes as outputs",
        "grid": {
            "input_norm_power": INPUT_POWERS,
            "output_norm_power": OUTPUT_POWERS,
            "bandwidth_multipliers": BANDWIDTH_FACTORS,
            "ridge_penalties_times_n": PENALTIES,
            "baseline_blend_weights": BLEND_WEIGHTS,
        },
        "official_validation": {
            "global_model_selected_on_selection": selected_global,
            "best_by_destination_line_selected_on_selection": selected_per_line,
            "per_line_selection_model_combination": adaptive_score,
            "selected_global_score": selected_global_score,
            "best_allgene_kernel_only": best_allgene_only,
            "best_allgene_blend": best_allgene_blend,
            "top_20": official_top_20,
        },
        "fresh_gene_diagnostic": {
            "rows": len(fresh_validation),
            "genes": int(fresh_validation["target_gene"].nunique()),
            "global_selected_from_official_validation": {
                "model": selected_global,
                "pearson": float(fresh_scores[selected_global].mean()),
                "by_line": {
                    line: float(fresh_scores[selected_global][fresh_lines == line].mean())
                    for line in sorted(set(fresh_lines))
                },
            },
            "per_line_selected_from_official_validation": {
                "models": fresh_per_line,
                "pearson": float(fresh_per_line_rows.mean()),
                "by_line": {
                    line: float(fresh_per_line_rows[fresh_lines == line].mean())
                    for line in sorted(set(fresh_lines))
                },
            },
            "baseline_pearson": float(fresh_scores[baseline_name].mean()),
            "best_allgene_kernel_only": fresh_table.loc[
                fresh_table["model"].str.startswith("allgene_")
            ].iloc[0].to_dict(),
            "best_allgene_blend": fresh_table.loc[
                fresh_table["model"].str.startswith("baseline_plus_allgene_")
            ].iloc[0].to_dict(),
            "top_10": fresh_table.head(10).to_dict(orient="records"),
        },
        "warning": "Validation splits have been used in prior development; results are exploratory.",
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "allgene_kernel_experiment.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    print("Saved:", path, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir)
