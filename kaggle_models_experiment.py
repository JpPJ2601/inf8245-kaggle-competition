"""Model comparison helpers, embedded in kaggle_models.ipynb."""

import numpy as np
import pandas as pd

from solution import normalized_ensemble, pearson_rows, predict_extended, response_matrix, selection_mask
from experiment_kernel import predict_kernels


def normalize(x, query=None):
    centered = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    floor = 0.1 * np.median(norms)
    if floor <= 0:
        raise ValueError("Zero median response norm.")
    normalized = centered / np.maximum(norms, floor)[:, None] ** 0.25
    if query is None:
        return normalized
    q = query - query.mean(axis=1, keepdims=True)
    return normalized, q / np.maximum(np.linalg.norm(q, axis=1), floor)[:, None] ** 0.25


def mlp_prediction(x, y, q, seed=42):
    import torch

    if len(x) < 20:
        raise ValueError("MLP requires at least 20 paired training genes.")
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    n_val = max(2, int(len(x) * 0.15))
    fit, val = order[n_val:], order[:n_val]
    x_mean = x[fit].mean(axis=0)
    x_scale = np.sqrt(np.mean((x[fit] - x_mean) ** 2))
    y_mean = y[fit].mean(axis=0)
    y_scale = np.sqrt(np.mean((y[fit] - y_mean) ** 2))
    if x_scale <= 0 or y_scale <= 0:
        raise ValueError("Cannot fit MLP on constant data.")
    xt = torch.as_tensor((x - x_mean) / x_scale, dtype=torch.float32, device=device)
    yt = torch.as_tensor((y - y_mean) / y_scale, dtype=torch.float32, device=device)
    qt = torch.as_tensor((q - x_mean) / x_scale, dtype=torch.float32, device=device)
    model = torch.nn.Sequential(
        torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(),
        torch.nn.Linear(128, 64), torch.nn.ReLU(),
        torch.nn.Linear(64, y.shape[1]),
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    best_loss, best, stale = float("inf"), None, 0
    for _ in range(100):
        model.train()
        for batch in np.array_split(rng.permutation(fit), max(1, int(np.ceil(len(fit) / 128)))):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xt[batch]), yt[batch])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite MLP training loss.")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = torch.nn.functional.mse_loss(model(xt[val]), yt[val]).item()
        if not np.isfinite(val_loss):
            raise ValueError("Non-finite MLP validation loss.")
        if val_loss < best_loss - 1e-5:
            best_loss, stale = val_loss, 0
            best = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 12:
                break
    model.load_state_dict(best)
    with torch.no_grad():
        return model(qt).cpu().numpy() * y_scale + y_mean


def component_predictions(x, y, q):
    """Train diverse regressors on paired, row-normalized responses."""
    from sklearn.decomposition import PCA
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF
    from sklearn.linear_model import BayesianRidge
    from lightgbm import LGBMRegressor
    from xgboost import XGBRegressor

    residual = y - 0.25 * x
    result = {"mlp": mlp_prediction(x, residual, q) + 0.25 * q}

    norms = np.einsum("ij,ij->i", x, x)
    distances = np.maximum(norms[:, None] + norms[None, :] - 2 * x @ x.T, 0)
    positive = distances[distances > 1e-12]
    if not positive.size:
        raise ValueError("Identical inputs cannot be used for Gaussian process.")
    bandwidth = np.median(positive)
    mean = residual.mean(axis=0)
    gp = GaussianProcessRegressor(
        kernel=RBF(length_scale=np.sqrt(bandwidth / 2), length_scale_bounds="fixed"),
        alpha=0.001 * len(x), optimizer=None,
    )
    gp.fit(x, residual - mean)
    result["gaussian_process"] = gp.predict(q) + mean + 0.25 * q

    n_inputs = min(32, len(x) - 1, x.shape[1])
    n_outputs = min(8, len(x) - 1, residual.shape[1])
    if n_inputs < 1 or n_outputs < 1:
        raise ValueError("Insufficient data for PCA-based models.")
    input_pca = PCA(n_components=n_inputs, svd_solver="randomized", random_state=42)
    output_pca = PCA(n_components=n_outputs, svd_solver="randomized", random_state=42)
    xp = input_pca.fit_transform(x)
    qp = input_pca.transform(q)
    feature_names = [f"pca_{i}" for i in range(n_inputs)]
    xp_named = pd.DataFrame(xp, columns=feature_names)
    qp_named = pd.DataFrame(qp, columns=feature_names)
    yp = output_pca.fit_transform(residual)
    models = {
        "bayesian_ridge_pca": lambda: BayesianRidge(),
        "lightgbm_shallow": lambda: LGBMRegressor(
            n_estimators=100, learning_rate=0.04, num_leaves=7, max_depth=3,
            min_child_samples=20, reg_lambda=10, verbosity=-1, n_jobs=2, random_state=42,
        ),
        "lightgbm_regularized": lambda: LGBMRegressor(
            n_estimators=150, learning_rate=0.03, num_leaves=15, max_depth=4,
            min_child_samples=40, reg_lambda=30, verbosity=-1, n_jobs=2, random_state=42,
        ),
        "xgboost_shallow": lambda: XGBRegressor(
            n_estimators=100, learning_rate=0.04, max_depth=2, min_child_weight=10,
            reg_lambda=10, subsample=0.8, colsample_bytree=0.8,
            n_jobs=2, random_state=42, tree_method="hist",
        ),
        "xgboost_regularized": lambda: XGBRegressor(
            n_estimators=150, learning_rate=0.03, max_depth=3, min_child_weight=20,
            reg_lambda=30, subsample=0.8, colsample_bytree=0.8,
            n_jobs=2, random_state=42, tree_method="hist",
        ),
    }
    for name, factory in models.items():
        projected = np.empty((len(q), n_outputs))
        fit_inputs, predict_inputs = (xp_named, qp_named) if name.startswith("lightgbm_") else (xp, qp)
        for j in range(n_outputs):
            model = factory()
            model.fit(fit_inputs, yp[:, j])
            projected[:, j] = model.predict(predict_inputs)
        result[name] = output_pca.inverse_transform(projected) + 0.25 * q
    return result


def pairwise_components(observed, queries, genes):
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {line: dict(zip(group["target_gene"], group.index))
               for line, group in observed.groupby("line")}
    cells = observed["n_cells"].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Cell counts must be finite and positive.")
    medians = observed.groupby("line")["n_cells"].median().to_dict()
    sums = {}
    weights = np.zeros(len(queries))
    for dest in sorted(queries["line"].unique()):
        if dest not in indexes:
            raise ValueError(f"No training data for destination {dest}.")
        rows = np.flatnonzero(queries["line"].to_numpy() == dest)
        if any(queries.at[i, "target_gene"] in indexes[dest] for i in rows):
            raise ValueError("A query is already in observed data.")
        for source in sorted(indexes):
            if source == dest:
                continue
            available = [(i, indexes[source][queries.at[i, "target_gene"]])
                         for i in rows if queries.at[i, "target_gene"] in indexes[source]]
            if not available:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*available))
            shared = sorted(set(indexes[source]) & set(indexes[dest]))
            if len(shared) < 20:
                raise ValueError(f"Too few paired targets for {source} -> {dest}.")
            x = values[[indexes[source][gene] for gene in shared]]
            y = values[[indexes[dest][gene] for gene in shared]]
            x, q = normalize(x, values[si])
            y = normalize(y)
            weight = np.sqrt(cells[si] / medians[source])
            weights[qi] += weight
            for name, prediction in component_predictions(x, y, q).items():
                if prediction.shape != (len(qi), len(genes)) or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid predictions from {name}.")
                if name not in sums:
                    sums[name] = np.zeros((len(queries), len(genes)))
                sums[name][qi] += weight[:, None] * prediction
        print(f"Componentes concluídos: {dest}", flush=True)
    if np.any(weights == 0):
        raise ValueError("No other-line observations for some queries.")
    return {name: total / weights[:, None] for name, total in sums.items()}


def pooled_ridge(observed, queries, genes, by_destination):
    """Fit one shared ridge or one pooled-source ridge per destination."""
    observed = observed.reset_index(drop=True)
    queries = queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {line: dict(zip(group["target_gene"], group.index))
               for line, group in observed.groupby("line")}
    cells = observed["n_cells"].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Cell counts must be finite and positive.")
    medians = observed.groupby("line")["n_cells"].median().to_dict()
    destinations = sorted(queries["line"].unique())
    for i, row in queries.iterrows():
        if row["line"] not in indexes:
            raise ValueError(f"No training data for destination {row['line']}.")
        if row["target_gene"] in indexes[row["line"]]:
            raise ValueError(f"Query {row['id']} is already observed.")
    pairs = {}
    for dest in destinations:
        pairs[dest] = []
        for source in sorted(indexes):
            if source == dest:
                continue
            shared = sorted(set(indexes[source]) & set(indexes[dest]))
            pairs[dest].extend((indexes[source][gene], indexes[dest][gene]) for gene in shared)
        if len(pairs[dest]) < 2:
            raise ValueError(f"Too few paired targets for destination {dest}.")
    sums = np.zeros((len(queries), len(genes)))
    weights = np.zeros(len(queries))
    for dest in destinations:
        training = pairs[dest] if by_destination else [pair for group in pairs.values() for pair in group]
        source_rows, dest_rows = (np.array(items, dtype=int) for items in zip(*training))
        x = normalize(values[source_rows])
        y = normalize(values[dest_rows])
        residual = y - 0.25 * x
        mean_x, mean_y = x.mean(axis=0), residual.mean(axis=0)
        centered = x - mean_x
        gram = centered.T @ centered
        scale = np.trace(gram) / len(genes)
        if scale <= 0:
            raise ValueError("Zero variance in pooled ridge.")
        coefficients = np.linalg.solve(gram + scale * np.eye(len(genes)), centered.T @ (residual - mean_y))
        rows = np.flatnonzero(queries["line"].to_numpy() == dest)
        for source in sorted(indexes):
            if source == dest:
                continue
            available = [(i, indexes[source][queries.at[i, "target_gene"]])
                         for i in rows if queries.at[i, "target_gene"] in indexes[source]]
            if not available:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*available))
            # Use the training-derived input normalization floor for every query.
            _, q = normalize(values[source_rows], values[si])
            pred = (q - mean_x) @ coefficients + mean_y + 0.25 * q
            weight = np.sqrt(cells[si] / medians[source])
            sums[qi] += weight[:, None] * pred
            weights[qi] += weight
    if np.any(weights == 0):
        raise ValueError("No other-line observations for some queries.")
    return sums / weights[:, None]


def make_predictions(observed, queries, genes):
    kernels = predict_kernels(observed, queries, genes, (0.5, 1.0, 2.0), (0.0003, 0.001, 0.003))
    ridges = {alpha: predict_extended(observed, queries, genes, ridge_alpha=alpha)
              for alpha in (3.0, 10.0, 30.0)}
    candidates = {}
    for (bandwidth, penalty), kernel in kernels.items():
        for alpha, ridge in ridges.items():
            for weight in (0.1, 0.25, 0.4):
                name = f"kernel_b{bandwidth:g}_a{penalty:g}_ridgealpha{alpha:g}_weight{weight:g}"
                candidates[name] = normalized_ensemble(kernel, ridge, weight)
    current = candidates["kernel_b1_a0.001_ridgealpha10_weight0.25"]
    components = pairwise_components(observed, queries, genes)
    components["global_ridge"] = pooled_ridge(observed, queries, genes, False)
    components["destination_ridge"] = pooled_ridge(observed, queries, genes, True)
    for name, pred in components.items():
        candidates[name] = pred
        for weight in (0.1, 0.25):
            candidates[f"current_plus_{name}_{weight:g}"] = normalized_ensemble(current, pred, weight)
    return candidates


def evaluate(candidates, validation, genes):
    targets = validation["target_gene"].to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    select = selection_mask(targets)
    if not select.any() or select.all():
        raise ValueError("Empty selection or reporting group.")
    scores = {name: pearson_rows(pred, truth, targets, genes) for name, pred in candidates.items()}
    lines = validation["line"].to_numpy()
    rows = []
    for name, score in scores.items():
        row = {"model": name, "selection": float(score[select].mean()),
               "reporting": float(score[~select].mean())}
        for line in sorted(set(lines)):
            mask = lines == line
            if not (mask & select).any() or not (mask & ~select).any():
                raise ValueError(f"Empty selection or reporting group for {line}.")
            row[f"{line}_selection"] = float(score[mask & select].mean())
            row[f"{line}_reporting"] = float(score[mask & ~select].mean())
        rows.append(row)
    results = pd.DataFrame(rows).sort_values("selection", ascending=False).reset_index(drop=True)
    chosen_by_line = {
        line: max(scores, key=lambda name: scores[name][(lines == line) & select].mean())
        for line in sorted(set(lines))
    }
    per_line = np.empty_like(next(iter(candidates.values())))
    for line, name in chosen_by_line.items():
        per_line[lines == line] = candidates[name][lines == line]
    per_line_score = pearson_rows(per_line, truth, targets, genes)
    return results, chosen_by_line, {
        "selection": float(per_line_score[select].mean()),
        "reporting": float(per_line_score[~select].mean()),
    }
