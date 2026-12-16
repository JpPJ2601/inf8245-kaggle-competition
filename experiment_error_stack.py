"""Analyze errors and evaluate a gene-grouped out-of-fold ensemble."""

import hashlib
import json
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from experiment_allgene_kernel import fresh_split, predict_allgene_kernel
from experiment_kernel import predict_kernels
from experiment_structure import adaptive_predictions, tensor_completion
from solution import DEFAULT_DATA, ROOT, load_data, normalized_ensemble, pearson_rows, predict_extended, selection_mask


def make_components(observed, queries, genes):
    kernel = predict_kernels(observed, queries, genes, (0.5,), (0.001,))[(0.5, 0.001)]
    ridge = predict_extended(observed, queries, genes, ridge_alpha=3)
    baseline = normalized_ensemble(kernel, ridge, 0.4)
    adaptive = adaptive_predictions(observed, queries, genes)["adaptive_10"]
    tensor = tensor_completion(observed, queries, genes, rank=48)
    allgene = predict_allgene_kernel(observed, queries, genes)["x0.5_y0.5_bw1_a0.0003"]
    return {"baseline": baseline, "adaptive": adaptive, "tensor48": tensor, "allgene": allgene}


def masked_directions(values, mask):
    if values.shape != mask.shape or not np.isfinite(values[mask]).all():
        raise ValueError("Invalid predictions or response values outside target gene.")
    count = mask.sum(axis=1)
    if np.any(count < 2):
        raise ValueError("At least two scored genes per row are required.")
    mean = np.where(mask, values, 0).sum(axis=1) / count
    centered = np.where(mask, values - mean[:, None], 0)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)


def metric_mask(targets, genes):
    valid = np.ones((len(targets), len(genes)), dtype=bool)
    positions = {gene: i for i, gene in enumerate(genes)}
    for row, target in enumerate(targets):
        if target in positions:
            valid[row, positions[target]] = False
    return valid


def unmasked_directions(values):
    centered = values - values.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)


def simplex(v):
    ordered = np.sort(v)[::-1]
    offsets = (np.cumsum(ordered) - 1) / np.arange(1, len(v) + 1)
    index = np.flatnonzero(ordered > offsets)[-1]
    return np.maximum(v - offsets[index], 0)


def fit_weights(components, truth, targets, genes):
    """Regularized normalized-direction least squares with simplex constraints."""
    if "baseline" not in components:
        raise ValueError("Missing baseline for stacking.")
    mask = metric_mask(targets, genes)
    expected = masked_directions(truth, mask)
    directions = {name: masked_directions(pred, mask) for name, pred in components.items()}
    names = ["baseline"]
    for name in components:
        if name == "baseline":
            continue
        error = (directions[name] - expected)[mask]
        if np.std(error) == 0:
            raise ValueError(f"Constant errors for {name}.")
        correlations = []
        for selected in names:
            previous = (directions[selected] - expected)[mask]
            if np.std(previous) == 0:
                raise ValueError(f"Constant errors for {selected}.")
            correlations.append(np.corrcoef(error, previous)[0, 1])
        if max(correlations) < 0.98:
            names.append(name)
    vectors = np.stack([directions[name] for name in names], axis=2)
    gram = np.einsum("ijk,ijl->kl", vectors, vectors) / len(truth)
    rhs = np.einsum("ijk,ij->k", vectors, expected) / len(truth)
    prior = np.zeros(len(names))
    prior[names.index("baseline")] = 1
    regularization = 0.02
    gram += regularization * np.eye(len(names))
    rhs += regularization * prior
    step = 1 / np.linalg.eigvalsh(gram).max()
    weights = prior.copy()
    for _ in range(5000):
        updated = simplex(weights - step * (gram @ weights - rhs))
        if np.max(np.abs(updated - weights)) < 1e-10:
            break
        weights = updated
    else:
        raise RuntimeError("Stack weight optimization did not converge.")
    result = dict.fromkeys(components, 0.0)
    result.update(zip(names, map(float, updated)))
    return result


def apply_weights(components, weights):
    return sum(weight * unmasked_directions(components[name]) for name, weight in weights.items())


def meta_folds(targets):
    return np.array([int(hashlib.sha256(("error-stack-" + g).encode()).hexdigest()[:8], 16) % 3
                     for g in targets])


def crossfit_stack(components, validation, genes):
    targets = validation.target_gene.to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    select = selection_mask(targets)
    folds = meta_folds(targets)
    stacked = np.empty_like(next(iter(components.values())))
    fold_weights = {}
    for fold in range(3):
        fit, hold = select & (folds != fold), select & (folds == fold)
        if fit.sum() < 2 or not hold.any():
            raise ValueError("Empty stacking cross-validation fold.")
        weights = fit_weights({k: v[fit] for k, v in components.items()}, truth[fit], targets[fit], genes)
        stacked[hold] = apply_weights({k: v[hold] for k, v in components.items()}, weights)
        fold_weights[str(fold)] = weights
    weights = fit_weights({k: v[select] for k, v in components.items()}, truth[select], targets[select], genes)
    stacked[~select] = apply_weights({k: v[~select] for k, v in components.items()}, weights)
    return stacked, weights, fold_weights


def error_analysis(components, validation, genes, group):
    targets = validation.target_gene.to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    mask = metric_mask(targets, genes)
    expected = masked_directions(truth, mask)
    errors = {name: masked_directions(pred, mask) - expected for name, pred in components.items()}
    if not group.any():
        raise ValueError("Empty error-analysis group.")
    flattened = {name: err[group][mask[group]] for name, err in errors.items()}
    correlations = {
        first: {second: float(np.corrcoef(flattened[first], flattened[second])[0, 1])
                for second in components} for first in components
    }
    if not np.isfinite(np.array([v for row in correlations.values() for v in row.values()])).all():
        raise ValueError("Cannot calculate error correlation for constant errors.")
    per_gene = pd.DataFrame({
        "gene": genes,
        "n": mask[group].sum(axis=0),
        **{f"{name}_mse": np.divide(np.square(err[group]).sum(axis=0), mask[group].sum(axis=0),
                                     out=np.full(len(genes), np.nan), where=mask[group].sum(axis=0) > 0)
           for name, err in errors.items()},
    })
    targets_values = np.where(mask, truth, 0)
    count = mask.sum(axis=1)
    means = targets_values.sum(axis=1) / count
    magnitude = np.linalg.norm(np.where(mask, truth - means[:, None], 0), axis=1)
    if not np.isfinite(magnitude).all():
        raise ValueError("Non-finite response magnitude.")
    scores = {name: pearson_rows(pred, truth, targets, genes) for name, pred in components.items()}
    per_target = pd.DataFrame({"target_gene": targets[group]})
    for name, values in scores.items():
        per_target[name] = values[group]
    per_target = per_target.groupby("target_gene").agg(
        n=("baseline", "size"),
        **{f"{name}_pearson": (name, "mean") for name in scores},
    ).reset_index()
    by_line = {}
    for line in sorted(validation.line.unique()):
        subset = group & validation.line.eq(line).to_numpy()
        if subset.any():
            by_line[line] = {"n": int(subset.sum()),
                             **{name: float(values[subset].mean()) for name, values in scores.items()}}
    boundaries = np.quantile(magnitude[group], [1 / 3, 2 / 3])
    bins = np.searchsorted(boundaries, magnitude, side="right")
    by_magnitude = []
    for label in range(3):
        subset = group & (bins == label)
        if not subset.any():
            raise ValueError("Empty response magnitude bin.")
        by_magnitude.append({"bin": label + 1, "n": int(subset.sum()),
                             "min_norm": float(magnitude[subset].min()),
                             "max_norm": float(magnitude[subset].max()),
                             **{name: float(values[subset].mean()) for name, values in scores.items()}})
    return {"by_line": by_line, "magnitude_is_truth_not_available_at_prediction": True,
            "by_magnitude": by_magnitude, "error_correlations": correlations}, per_gene, per_target


def run():
    train, _, genes = load_data(DEFAULT_DATA)
    observed = train.loc[train.fold == "train"].copy()
    validation = train.loc[train.fold == "val"].copy().reset_index(drop=True)
    print("Componentes na validacao", flush=True)
    components = make_components(observed, validation, genes)
    stacked, weights, fold_weights = crossfit_stack(components, validation, genes)
    components["stack_oof"] = stacked
    targets = validation.target_gene.to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    select = selection_mask(targets)
    results = {name: {"selection": float(pearson_rows(pred, truth, targets, genes)[select].mean()),
                      "reporting": float(pearson_rows(pred, truth, targets, genes)[~select].mean())}
               for name, pred in components.items()}
    analysis, gene_errors, target_errors = error_analysis(components, validation, genes, select)
    out = ROOT / "outputs"
    out.mkdir(exist_ok=True)
    gene_errors.to_csv(out / "structure_gene_errors_selection.csv", index=False)
    target_errors.to_csv(out / "structure_target_errors_selection.csv", index=False)
    del components, stacked, observed
    print("Componentes no diagnostico", flush=True)
    observed, diagnostic = fresh_split(train)
    components = make_components(observed, diagnostic, genes)
    components["stack_oof"] = apply_weights(components, weights)
    dtruth = diagnostic[genes].to_numpy(dtype=float)
    dtargets = diagnostic.target_gene.to_numpy()
    for name, pred in components.items():
        results[name]["diagnostic"] = float(pearson_rows(pred, dtruth, dtargets, genes).mean())
    output = {"results": results, "selection_error_analysis": analysis,
              "stack_weights_trained_on_selection": weights, "selection_crossfit_weights": fold_weights,
              "notes": ["Base models train on fold=train; meta weights are cross-fitted by gene within selection.",
                        "Candidates with error correlation >= 0.98 to an already selected component are removed within each meta-training fold.",
                        "Reporting and diagnostic were previously used and are not independent.",
                        "Component choices were informed by earlier results; correlations are descriptive.",
                        "Magnitude bins use ground truth and cannot be used as prediction features."]}
    (out / "error_stack_experiment.json").write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2), flush=True)


if __name__ == "__main__":
    run()
