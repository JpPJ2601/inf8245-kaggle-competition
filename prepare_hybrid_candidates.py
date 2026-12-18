"""Prepare two experimental blends without modifying existing submissions."""

import argparse
import os
from pathlib import Path

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np
import pandas as pd

from experiment_kernel import predict_kernels
from prepare_final_candidates import write_submission
from solution import DEFAULT_DATA, ROOT, load_data, normalized_ensemble, predict_extended

CHAMPION = "submission_svr_tuned_pca32_c1_e005_blend0.15.csv"
MULTITASK = "submission_multitask_blend.csv"


def read_prediction(path, queries, genes):
    frame = pd.read_csv(path)
    if (list(frame.columns) != ["id", *genes] or frame.id.duplicated().any()
            or queries.id.duplicated().any() or set(frame.id) != set(queries.id)):
        raise ValueError(f"Invalid submission columns or IDs: {path}")
    values = frame.set_index("id").loc[queries.id, genes].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Non-finite predictions: {path}")
    return values


def recover_svr30(champion, baseline):
    """Reweight the saved 85/15 directions when their original baseline matches."""
    if champion.shape != baseline.shape or not np.isfinite(champion).all():
        raise ValueError("Invalid champion predictions.")
    baseline_direction = normalized_ensemble(baseline, baseline, 0)
    if np.any(np.linalg.norm(baseline_direction, axis=1) < 1 - 1e-10):
        raise ValueError("Cannot recover SVR direction from a constant baseline row.")
    svr_direction = (champion - 0.85 * baseline_direction) / 0.15
    norm_error = np.max(np.abs(np.linalg.norm(svr_direction, axis=1) - 1))
    center_error = np.max(np.abs(svr_direction.mean(axis=1)))
    if norm_error > 1e-5 or center_error > 1e-7:
        raise ValueError(
            "Recomputed baseline is inconsistent with saved 85/15 blend: "
            f"SVR norm error={norm_error:.3g}, mean error={center_error:.3g}"
        )
    return 0.7 * baseline_direction + 0.3 * svr_direction, float(norm_error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=("mean", "svr30"))
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    train, test, genes = load_data(args.data_dir)
    output = ROOT / "outputs"
    champion = read_prediction(output / CHAMPION, test, genes)
    if args.candidate == "mean":
        multitask = read_prediction(output / MULTITASK, test, genes)
        prediction = normalized_ensemble(champion, multitask, 0.5)
        filename = "submission_mean_pca32_multitask.csv"
    else:
        print("Recriando a base do campeão...", flush=True)
        kernel = predict_kernels(train, test, genes, (0.5,), (0.001,))[(0.5, 0.001)]
        ridge = predict_extended(train, test, genes, ridge_alpha=3)
        baseline = normalized_ensemble(kernel, ridge, 0.4)
        prediction, error = recover_svr30(champion, baseline)
        print(f"Erro máximo da norma da direção SVR recuperada: {error:.3g}", flush=True)
        filename = "submission_svr_pca32_blend0.30.csv"
    write_submission(prediction, test, genes, args.data_dir, output / filename)


if __name__ == "__main__":
    main()
