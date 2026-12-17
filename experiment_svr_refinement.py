"""Explore refinements of the public SVR blend without modifying submissions."""

import argparse
import hashlib
import json
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

from experiment_kernel import predict_kernels
from kaggle_new_models import directions
from prepare_final_candidates import pairwise_svr, write_submission
from solution import (
    DEFAULT_DATA, ROOT, load_data, normalized_ensemble, pearson_rows,
    predict_extended, response_matrix, selection_mask,
)

BANDWIDTHS = (0.25, 0.5, 0.75)
RIDGE_WEIGHTS = (0.3, 0.4, 0.5)
SVR_WEIGHTS = (0.05, 0.1, 0.2)
FILTER_WEIGHTS = (0.0, 0.1, 0.25)
BASELINE = "b0.5_r0.4_s0.1_f0"


def candidate_name(bandwidth, ridge_weight, svr_weight, filter_weight):
    return f"b{bandwidth:g}_r{ridge_weight:g}_s{svr_weight:g}_f{filter_weight:g}"


def candidate_parameters():
    return {
        candidate_name(b, r, s, f): (b, r, s, f)
        for b in BANDWIDTHS for r in RIDGE_WEIGHTS
        for s in SVR_WEIGHTS for f in FILTER_WEIGHTS
    }


def fit_output_filters(observed, genes, lines):
    """Estimate a regularized output covariance separately per destination."""
    filters = {}
    for line in lines:
        rows = observed.loc[observed.line == line]
        if len(rows) < 2:
            raise ValueError(f"Too few observations for {line}.")
        x = directions(response_matrix(rows, genes))
        covariance = x.T @ x / len(x)
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0)
        scale = np.trace(covariance) / len(genes)
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"Zero response variance for {line}.")
        filters[line] = (eigenvectors * (eigenvalues / (eigenvalues + scale))) @ eigenvectors.T
    return filters


def filter_predictions(prediction, queries, filters):
    filtered = np.empty_like(prediction)
    if len(prediction) != len(queries):
        raise ValueError("Prediction and query lengths differ.")
    for line in queries.line.unique():
        if line not in filters:
            raise ValueError(f"Missing output filter for {line}.")
        rows = queries.line.to_numpy() == line
        filtered[rows] = prediction[rows] @ filters[line]
    return filtered


def predict_components(observed, queries, genes):
    kernels = predict_kernels(observed, queries, genes, BANDWIDTHS, (0.001,))
    print("Treinando ridge...", flush=True)
    ridge = predict_extended(observed, queries, genes, ridge_alpha=3)
    print("Treinando SVR...", flush=True)
    svr = pairwise_svr(observed, queries, genes)
    filters = fit_output_filters(observed, genes, queries.line.unique())
    return kernels, ridge, svr, filters


def make_candidate(components, queries, parameters):
    kernels, ridge, svr, filters = components
    b, r, s, f = parameters
    base = normalized_ensemble(kernels[(b, 0.001)], ridge, r)
    prediction = normalized_ensemble(base, svr, s)
    if f:
        prediction = normalized_ensemble(
            prediction, filter_predictions(prediction, queries, filters), f
        )
    return prediction


def alternate_split(train):
    """Mask a new deterministic entry for genes outside the official val fold."""
    official = set(train.loc[train.fold == "val", "target_gene"])
    eligible = train.loc[~train.target_gene.isin(official) & ~train.extra_line]
    counts = train.groupby("target_gene").size()
    rows = []
    for gene, group in eligible.groupby("target_gene"):
        if counts[gene] < 2:
            continue
        digest = hashlib.sha256(("svr_refinement_2026" + gene).encode()).hexdigest()
        rows.append(group.index[int(digest[:8], 16) % len(group)])
    if not rows:
        raise ValueError("Empty alternate diagnostic split.")
    return train.drop(index=rows).reset_index(drop=True), train.loc[rows].reset_index(drop=True)


def score_candidates(components, validation, genes):
    targets = validation.target_gene.to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    split = selection_mask(targets)
    scores = {}
    for name, parameters in candidate_parameters().items():
        row_scores = pearson_rows(make_candidate(components, validation, parameters), truth, targets, genes)
        scores[name] = {
            "overall": float(row_scores.mean()),
            "selection": float(row_scores[split].mean()),
            "reporting": float(row_scores[~split].mean()),
        }
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--submit", choices=sorted(candidate_parameters()))
    args = parser.parse_args()
    train, test, genes = load_data(args.data_dir)
    if args.submit:
        components = predict_components(train, test, genes)
        prediction = make_candidate(components, test, candidate_parameters()[args.submit])
        output = ROOT / "outputs" / f"submission_svr_refinement_{args.submit}.csv"
        write_submission(prediction, test, genes, args.data_dir, output)
        return
    observed = train.loc[train.fold == "train"].reset_index(drop=True)
    validation = train.loc[train.fold == "val"].reset_index(drop=True)
    print("Validação oficial...", flush=True)
    official = score_candidates(predict_components(observed, validation, genes), validation, genes)
    del observed, validation
    print("Diagnóstico alternativo...", flush=True)
    observed, validation = alternate_split(train)
    diagnostic = score_candidates(predict_components(observed, validation, genes), validation, genes)
    results = {
        "baseline": BASELINE,
        "candidates": {
            name: {"official": official[name], "diagnostic": diagnostic[name]}
            for name in official
        },
        "note": (
            "Both official subsets and diagnostic genes have informed prior work; "
            "none is an independent test. Diagnostic masks use a new seed."
        ),
    }
    output = ROOT / "outputs" / "svr_refinement_experiment.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    ordered = sorted(official, key=lambda n: official[n]["selection"], reverse=True)
    for name in [BASELINE, *[n for n in ordered[:10] if n != BASELINE]]:
        print(f"{name}: seleção={official[name]['selection']:.6f}, "
              f"reporting={official[name]['reporting']:.6f}, "
              f"diagnóstico={diagnostic[name]['overall']:.6f}", flush=True)
    print(f"Resultados: {output}", flush=True)


if __name__ == "__main__":
    main()
