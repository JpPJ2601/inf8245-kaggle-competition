"""Generate the previously validated multitask and SVR blend submissions."""

import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from experiment_kernel import predict_kernels
from kaggle_models_experiment import normalize
from kaggle_new_models import multitask_models, svr_prediction
from solution import DEFAULT_DATA, ROOT, load_data, normalized_ensemble, predict_extended, response_matrix


def pairwise_svr(observed, queries, genes):
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {line: dict(zip(group.target_gene, group.index))
               for line, group in observed.groupby("line")}
    cells = observed.n_cells.to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Invalid training cell counts.")
    medians = observed.groupby("line").n_cells.median().to_dict()
    sums = np.zeros((len(queries), len(genes)))
    weights = np.zeros(len(queries))
    for destination in sorted(queries.line.unique()):
        if destination not in indexes:
            raise ValueError(f"No training data for destination {destination}")
        rows = np.flatnonzero(queries.line.to_numpy() == destination)
        if any(queries.at[i, "target_gene"] in indexes[destination] for i in rows):
            raise ValueError("Query already present in observed data.")
        for source in sorted(indexes):
            if source == destination:
                continue
            available = [(i, indexes[source][queries.at[i, "target_gene"]])
                         for i in rows if queries.at[i, "target_gene"] in indexes[source]]
            if not available:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*available))
            shared = sorted(set(indexes[source]) & set(indexes[destination]))
            if len(shared) < 30:
                raise ValueError(f"Too few pairs for {source} -> {destination}")
            x = values[[indexes[source][gene] for gene in shared]]
            y = values[[indexes[destination][gene] for gene in shared]]
            x, q = normalize(x, values[si])
            y = normalize(y)
            pred = svr_prediction(x, y - 0.25 * x, q)
            w = np.sqrt(cells[si] / medians[source])
            sums[qi] += w[:, None] * pred
            weights[qi] += w
        print(f"SVR concluído: {destination}", flush=True)
    if np.any(weights == 0):
        raise ValueError("Some queries lack source observations.")
    return sums / weights[:, None]


def write_submission(prediction, test, genes, data_dir, output):
    ids = pd.read_csv(data_dir / "sample_submission.csv", usecols=["id"])["id"]
    if (prediction.shape != (len(test), len(genes)) or not np.isfinite(prediction).all()
            or test.id.duplicated().any() or ids.duplicated().any()
            or set(test.id) != set(ids)):
        raise ValueError("Invalid submission predictions or identifiers.")
    frame = pd.DataFrame(prediction, columns=genes)
    frame.insert(0, "id", test.id.to_numpy())
    frame = frame.set_index("id").loc[ids].reset_index()
    output.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(output, index=False, float_format="%.10g")
    saved = pd.read_csv(output)
    if (saved.shape != (len(ids), len(genes) + 1)
            or list(saved.columns) != ["id", *genes]
            or not saved.id.equals(ids)
            or not np.isfinite(saved.iloc[:, 1:].to_numpy()).all()):
        raise ValueError(f"Saved submission failed validation: {output}")
    print(f"Validado: {output} ({len(saved)} linhas)", flush=True)


def main():
    import torch

    torch.set_num_threads(1)
    train, test, genes = load_data(DEFAULT_DATA)
    basal = pd.read_csv(DEFAULT_DATA / "baseline_expression.csv")
    print(f"PyTorch {torch.__version__}; dispositivo: {'GPU' if torch.cuda.is_available() else 'CPU'}", flush=True)
    print("Treinando ensemble base...", flush=True)
    kernel = predict_kernels(train, test, genes, (0.5,), (0.001,))[(0.5, 0.001)]
    ridge = predict_extended(train, test, genes, ridge_alpha=3)
    baseline = normalized_ensemble(kernel, ridge, 0.4)
    del kernel, ridge
    print("Treinando rede multitarefa...", flush=True)
    multitask = multitask_models(train, test, genes, basal, modes=("multitask_onehot",))["multitask_onehot"]
    write_submission(normalized_ensemble(baseline, multitask, 0.1), test, genes, DEFAULT_DATA,
                     ROOT / "outputs" / "submission_multitask_blend.csv")
    del multitask
    print("Treinando SVR...", flush=True)
    svr = pairwise_svr(train, test, genes)
    write_submission(normalized_ensemble(baseline, svr, 0.1), test, genes, DEFAULT_DATA,
                     ROOT / "outputs" / "submission_svr_blend.csv")


if __name__ == "__main__":
    main()
