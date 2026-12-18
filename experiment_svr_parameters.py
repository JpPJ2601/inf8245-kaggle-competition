"""Tune SVR output rank and regularization against the current public blend."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.svm import SVR

from experiment_kernel import predict_kernels
from kaggle_models_experiment import normalize
from prepare_final_candidates import write_submission
from solution import (
    DEFAULT_DATA, ROOT, load_data, normalized_ensemble, pearson_rows,
    predict_extended, response_matrix, selection_mask,
)

SVR_CONFIGS = {
    "pca8_c1_e005": (8, 1.0, 0.05),
    "pca16_c03_e005": (16, 0.3, 0.05),
    "pca16_c1_e005": (16, 1.0, 0.05),
    "pca16_c3_e005": (16, 3.0, 0.05),
    "pca32_c1_e005": (32, 1.0, 0.05),
}
BLEND_WEIGHTS = (0.05, 0.1, 0.15)
BASELINE = "public_svr_blend"


def pairwise_svr_variants(observed, queries, genes, config_names=None,
                          blend_weights=BLEND_WEIGHTS):
    observed, queries = observed.reset_index(drop=True), queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {
        line: dict(zip(group.target_gene, group.index))
        for line, group in observed.groupby("line")
    }
    cells = observed.n_cells.to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Invalid training cell counts.")
    medians = observed.groupby("line").n_cells.median().to_dict()
    configs = SVR_CONFIGS if config_names is None else {
        name: SVR_CONFIGS[name] for name in config_names
    }
    if not configs or not blend_weights or any(
        weight not in BLEND_WEIGHTS for weight in blend_weights
    ):
        raise ValueError("Invalid SVR configurations or blend weights.")
    sums = {
        (name, weight): np.zeros((len(queries), len(genes)))
        for name in configs for weight in blend_weights
    }
    totals = np.zeros(len(queries))
    for destination in sorted(queries.line.unique()):
        if destination not in indexes:
            raise ValueError(f"No training data for destination {destination}.")
        query_rows = np.flatnonzero(queries.line.to_numpy() == destination)
        if any(queries.at[i, "target_gene"] in indexes[destination] for i in query_rows):
            raise ValueError("Query already present in observed data.")
        for source in sorted(indexes):
            if source == destination:
                continue
            pairs = [
                (i, indexes[source][queries.at[i, "target_gene"]])
                for i in query_rows if queries.at[i, "target_gene"] in indexes[source]
            ]
            if not pairs:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*pairs))
            shared = sorted(set(indexes[source]) & set(indexes[destination]))
            if len(shared) < 30:
                raise ValueError(f"Too few pairs for {source} -> {destination}.")
            x = values[[indexes[source][gene] for gene in shared]]
            y = values[[indexes[destination][gene] for gene in shared]]
            x, q = normalize(x, values[si])
            y = normalize(y)
            residual = y - 0.25 * x
            by_rank = {}
            for rank in sorted({config[0] for config in configs.values()}):
                components = min(rank, len(x) - 1, residual.shape[1])
                pca = PCA(n_components=components, svd_solver="randomized", random_state=42)
                latent = pca.fit_transform(residual)
                for name, (requested_rank, c_value, epsilon) in configs.items():
                    if requested_rank != rank:
                        continue
                    latent_prediction = np.column_stack([
                        SVR(kernel="rbf", C=c_value, epsilon=epsilon, gamma="scale")
                        .fit(x, latent[:, j]).predict(q)
                        for j in range(components)
                    ])
                    by_rank[name] = pca.inverse_transform(latent_prediction) + 0.25 * q
            row_weights = np.sqrt(cells[si] / medians[source])
            totals[qi] += row_weights
            for name, prediction in by_rank.items():
                for blend_weight in blend_weights:
                    sums[(name, blend_weight)][qi] += row_weights[:, None] * prediction
        print(f"SVR variações concluídas: {destination}", flush=True)
    if np.any(totals == 0):
        raise ValueError("Some queries lack source observations.")
    return {key: value / totals[:, None] for key, value in sums.items()}


def candidate_predictions(baseline, svr_variants):
    result = {"kernel_ridge_only": baseline}
    for (name, weight), prediction in svr_variants.items():
        result[f"{name}_blend{weight:g}"] = normalized_ensemble(baseline, prediction, weight)
    if "pca16_c1_e005_blend0.1" in result:
        result[BASELINE] = result["pca16_c1_e005_blend0.1"]
    return result


def evaluate(predictions, validation, genes):
    targets = validation.target_gene.to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    selection = selection_mask(targets)
    scores = {}
    for name, prediction in predictions.items():
        row_scores = pearson_rows(prediction, truth, targets, genes)
        scores[name] = {
            "overall": float(row_scores.mean()),
            "selection": float(row_scores[selection].mean()),
            "reporting": float(row_scores[~selection].mean()),
        }
    return scores


def alternate_split(train):
    official = set(train.loc[train.fold == "val", "target_gene"])
    eligible = train.loc[~train.target_gene.isin(official) & ~train.extra_line]
    counts = train.groupby("target_gene").size()
    rows = []
    for gene, group in eligible.groupby("target_gene"):
        if counts[gene] < 2:
            continue
        digest = hashlib.sha256(("svr_parameters_2026" + gene).encode()).hexdigest()
        rows.append(group.index[int(digest[:8], 16) % len(group)])
    if not rows:
        raise ValueError("Empty alternate diagnostic split.")
    return train.drop(index=rows).reset_index(drop=True), train.loc[rows].reset_index(drop=True)


def make_predictions(observed, queries, genes, config_names=None,
                     blend_weights=BLEND_WEIGHTS):
    kernels = predict_kernels(observed, queries, genes, (0.5,), (0.001,))
    ridge = predict_extended(observed, queries, genes, ridge_alpha=3)
    baseline = normalized_ensemble(kernels[(0.5, 0.001)], ridge, 0.4)
    svr = pairwise_svr_variants(observed, queries, genes, config_names, blend_weights)
    return baseline, candidate_predictions(baseline, svr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--submit", choices=[
        f"{name}_blend{weight:g}" for name in SVR_CONFIGS for weight in BLEND_WEIGHTS
    ])
    args = parser.parse_args()
    train, test, genes = load_data(args.data_dir)
    if args.submit:
        config, weight = args.submit.rsplit("_blend", 1)
        _, predictions = make_predictions(
            train, test, genes, config_names=(config,), blend_weights=(float(weight),)
        )
        prediction = predictions[args.submit]
        write_submission(prediction, test, genes, args.data_dir,
                         ROOT / "outputs" / f"submission_svr_tuned_{args.submit}.csv")
        return
    observed = train.loc[train.fold == "train"].reset_index(drop=True)
    validation = train.loc[train.fold == "val"].reset_index(drop=True)
    print("Validação oficial...", flush=True)
    _, official_predictions = make_predictions(observed, validation, genes)
    official = evaluate(official_predictions, validation, genes)
    del observed, validation
    observed, validation = alternate_split(train)
    print("Diagnóstico alternativo...", flush=True)
    _, diagnostic_predictions = make_predictions(observed, validation, genes)
    diagnostic = evaluate(diagnostic_predictions, validation, genes)
    results = {
        "baseline": BASELINE,
        "configs": SVR_CONFIGS,
        "blend_weights": BLEND_WEIGHTS,
        "candidates": {
            name: {"official": official[name], "diagnostic": diagnostic[name]}
            for name in official
        },
        "note": "All validation groups have informed previous work; these are exploratory scores.",
    }
    output = ROOT / "outputs" / "svr_parameter_experiment.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    ranked = sorted(
        (name for name in official if name != BASELINE),
        key=lambda name: official[name]["selection"], reverse=True,
    )
    for name in [BASELINE, *ranked[:10]]:
        print(f"{name}: seleção={official[name]['selection']:.6f}, "
              f"reporting={official[name]['reporting']:.6f}, "
              f"diagnóstico={diagnostic[name]['overall']:.6f}", flush=True)
    print(f"Resultados: {output}", flush=True)


if __name__ == "__main__":
    main()
