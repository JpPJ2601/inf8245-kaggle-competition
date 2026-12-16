"""Additional Kaggle experiments; no external data or pretrained models."""

import hashlib

import numpy as np
import pandas as pd

from solution import normalized_ensemble, pearson_rows, predict_extended, residual_kernel, response_matrix, selection_mask
from experiment_kernel import predict_kernels
from kaggle_models_experiment import normalize


def gene_folds(genes, prefix):
    return np.array([int(hashlib.sha256((prefix + g).encode()).hexdigest()[:8], 16) % 2 for g in genes])


def directions(x):
    centered = x - x.mean(axis=1, keepdims=True)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)


def train_network(x, y, x_query, groups, autoencoder=False):
    import torch

    torch.manual_seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    order = gene_folds(groups, "network")
    fit, val = np.flatnonzero(order == 0), np.flatnonzero(order == 1)
    if len(fit) < 10 or len(val) < 2:
        raise ValueError("Insufficient independent genes for network early stopping.")
    xm, ym = x[fit].mean(axis=0), y[fit].mean(axis=0)
    xs = np.sqrt(np.mean((x[fit] - xm) ** 2))
    ys = np.sqrt(np.mean((y[fit] - ym) ** 2))
    if xs <= 0 or ys <= 0:
        raise ValueError("Network training data have zero variance.")
    xt = torch.tensor((x - xm) / xs, dtype=torch.float32, device=device)
    yt = torch.tensor((y - ym) / ys, dtype=torch.float32, device=device)
    qt = torch.tensor((x_query - xm) / xs, dtype=torch.float32, device=device)
    if autoencoder:
        encoder = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(),
                                      torch.nn.Linear(128, 32))
        model = torch.nn.Sequential(encoder, torch.nn.ReLU(), torch.nn.Linear(32, y.shape[1]))
    else:
        model = torch.nn.Sequential(torch.nn.Linear(x.shape[1], 128), torch.nn.ReLU(),
                                    torch.nn.Linear(128, 64), torch.nn.ReLU(),
                                    torch.nn.Linear(64, y.shape[1]))
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    rng = np.random.default_rng(42)
    best_loss, best, stale = np.inf, None, 0
    for epoch in range(80):
        model.train()
        for batch in np.array_split(rng.permutation(fit), max(1, int(np.ceil(len(fit) / 128)))):
            optimizer.zero_grad()
            loss = torch.nn.functional.mse_loss(model(xt[batch]), yt[batch])
            if not torch.isfinite(loss):
                raise ValueError("Non-finite network training loss.")
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val_loss = torch.nn.functional.mse_loss(model(xt[val]), yt[val]).item()
        if not np.isfinite(val_loss):
            raise ValueError("Non-finite network validation loss.")
        if val_loss < best_loss - 1e-5:
            best_loss, stale = val_loss, 0
            best = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= 10:
                break
    model.load_state_dict(best)
    with torch.no_grad():
        if autoencoder:
            return (encoder(xt).cpu().numpy(), encoder(qt).cpu().numpy(), fit)
        return model(qt).cpu().numpy() * ys + ym


def svr_prediction(x, residual, q):
    from sklearn.decomposition import PCA
    from sklearn.svm import SVR

    output_components = min(16, len(x) - 1, residual.shape[1])
    if output_components < 1:
        raise ValueError("Insufficient samples for SVR.")
    pca = PCA(n_components=output_components, svd_solver="randomized", random_state=42)
    latent = pca.fit_transform(residual)
    latent_pred = np.column_stack([
        SVR(kernel="rbf", C=1, epsilon=0.05, gamma="scale").fit(x, latent[:, j]).predict(q)
        for j in range(output_components)
    ])
    return pca.inverse_transform(latent_pred) + 0.25 * q


def pair_models(x, y, q, groups):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.linear_model import MultiTaskElasticNet

    residual = y - 0.25 * x
    components = min(16, len(x) - 1, x.shape[1], y.shape[1])
    if components < 1:
        raise ValueError("Insufficient samples for pair models.")
    result = {}
    pls = PLSRegression(n_components=components, scale=False, max_iter=500, tol=1e-5)
    pls.fit(x, residual)
    result["pls16"] = pls.predict(q) + 0.25 * q

    xm, ym = x.mean(axis=0), residual.mean(axis=0)
    xc = x - xm
    gram = xc.T @ xc
    alpha = np.trace(gram) / len(xm)
    if alpha <= 0:
        raise ValueError("Zero paired input variance.")
    coefficients = np.linalg.solve(gram + alpha * np.eye(len(xm)), xc.T @ (residual - ym))
    _, _, vt = np.linalg.svd(xc @ coefficients, full_matrices=False)
    basis = vt[:components].T
    result["reduced_rank_ridge16"] = (q - xm) @ coefficients @ basis @ basis.T + ym + 0.25 * q

    predictor = MultiTaskElasticNet(alpha=0.001, l1_ratio=0.5, max_iter=3000, tol=1e-4)
    predictor.fit(x, residual)
    result["multitask_elasticnet"] = predictor.predict(q) + 0.25 * q

    result["svr_rbf_pca16"] = svr_prediction(x, residual, q)

    latent_x, latent_q, fit = train_network(x, x, q, groups, autoencoder=True)
    # Keep the encoder's early-stopping labels out of the downstream ridge fit.
    z, zq = latent_x[fit], latent_q
    zm, rm = z.mean(axis=0), residual[fit].mean(axis=0)
    z = z - zm
    gram = z.T @ z
    alpha = np.trace(gram) / len(zm)
    if alpha <= 0:
        raise ValueError("Zero autoencoder latent variance.")
    coef = np.linalg.solve(gram + alpha * np.eye(len(zm)), z.T @ (residual[fit] - rm))
    result["autoencoder_ridge32"] = (zq - zm) @ coef + rm + 0.25 * q
    return result


def pairwise_models(observed, queries, genes):
    observed, queries = observed.reset_index(drop=True), queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {line: dict(zip(group.target_gene, group.index)) for line, group in observed.groupby("line")}
    cells = observed.n_cells.to_numpy(dtype=float)
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Invalid cell counts.")
    medians = observed.groupby("line").n_cells.median().to_dict()
    sums, counts = {}, {}
    for dest in sorted(queries.line.unique()):
        if dest not in indexes:
            raise ValueError(f"No training data for destination {dest}")
        rows = np.flatnonzero(queries.line.to_numpy() == dest)
        if any(queries.at[i, "target_gene"] in indexes[dest] for i in rows):
            raise ValueError("Query already observed.")
        for source in sorted(indexes):
            if source == dest:
                continue
            pairs = [(i, indexes[source][queries.at[i, "target_gene"]])
                     for i in rows if queries.at[i, "target_gene"] in indexes[source]]
            if not pairs:
                continue
            qi, si = (np.array(items, dtype=int) for items in zip(*pairs))
            shared = sorted(set(indexes[source]) & set(indexes[dest]))
            if len(shared) < 30:
                raise ValueError(f"Too few pairs for {source} -> {dest}")
            x = values[[indexes[source][g] for g in shared]]
            y = values[[indexes[dest][g] for g in shared]]
            x, q = normalize(x, values[si])
            y = normalize(y)
            weight = np.sqrt(cells[si] / medians[source])
            predictions = pair_models(x, y, q, shared)
            folds = gene_folds(shared, "source_quality")
            fit, val = folds == 0, folds == 1
            if fit.sum() < 2 or val.sum() < 2:
                raise ValueError("Too few genes for source reliability.")
            # Use training-only normalization in the internal evaluation.
            raw_x = values[[indexes[source][g] for g in shared]]
            raw_y = values[[indexes[dest][g] for g in shared]]
            inner_x, inner_q = normalize(raw_x[fit], raw_x[val])
            inner_y = normalize(raw_y[fit])
            internal = residual_kernel(inner_x, inner_y, inner_q)
            quality = pearson_rows(internal, raw_y[val], np.array(shared)[val], genes).mean()
            predictions["adaptive_sources"] = residual_kernel(x, y, q)
            for name, prediction in predictions.items():
                if prediction.shape != (len(qi), len(genes)) or not np.isfinite(prediction).all():
                    raise ValueError(f"Invalid predictions for {name}")
                if name not in sums:
                    sums[name] = np.zeros((len(queries), len(genes)))
                    counts[name] = np.zeros(len(queries))
                w = weight * np.exp(5 * quality) if name == "adaptive_sources" else weight
                sums[name][qi] += w[:, None] * prediction
                counts[name][qi] += w
        print(f"Novos modelos concluídos: {dest}", flush=True)
    if not sums or any(np.any(v == 0) for v in counts.values()):
        raise ValueError("Missing source predictions.")
    return {name: value / counts[name][:, None] for name, value in sums.items()}


def multitask_models(observed, queries, genes, basal, modes=("multitask_onehot", "multitask_basal")):
    if not modes or any(mode not in ("multitask_onehot", "multitask_basal") for mode in modes):
        raise ValueError("Invalid multitask modes.")
    observed, queries = observed.reset_index(drop=True), queries.reset_index(drop=True)
    values = response_matrix(observed, genes)
    indexes = {line: dict(zip(group.target_gene, group.index)) for line, group in observed.groupby("line")}
    lines = sorted(indexes)
    basal = basal.set_index("line")
    if basal.index.duplicated().any() or not set(lines).issubset(basal.index) or not set(genes).issubset(basal.columns):
        raise ValueError("Missing or duplicate basal expression data.")
    expression = np.log1p(basal.loc[lines, genes].to_numpy(dtype=float))
    if not np.isfinite(expression).all():
        raise ValueError("Invalid basal expression.")
    # Compact unsupervised descriptors of the official line-level control data.
    expression -= expression.mean(axis=0)
    u, s, _ = np.linalg.svd(expression, full_matrices=False)
    descriptors = u[:, :min(4, len(lines) - 1)] * s[:min(4, len(lines) - 1)]
    scale = np.std(descriptors, axis=0)
    descriptors = descriptors / np.where(scale > 1e-12, scale, 1)
    line_ids = {line: i for i, line in enumerate(lines)}
    train_pairs = []
    for dest in sorted(queries.line.unique()):
        if dest not in indexes:
            raise ValueError(f"No destination {dest}")
        for source in lines:
            if source != dest:
                for gene in sorted(set(indexes[source]) & set(indexes[dest])):
                    train_pairs.append((source, dest, gene, indexes[source][gene], indexes[dest][gene]))
    if not train_pairs:
        raise ValueError("No training pairs.")
    source_rows = np.array([p[3] for p in train_pairs])
    dest_rows = np.array([p[4] for p in train_pairs])
    x = normalize(values[source_rows])
    y = normalize(values[dest_rows]) - 0.25 * x
    query_rows, query_source = [], []
    for i, row in queries.iterrows():
        if row.target_gene in indexes[row.line]:
            raise ValueError("Query already observed.")
        for source in lines:
            if source != row.line and row.target_gene in indexes[source]:
                query_rows.append((i, source, row.line))
                query_source.append(indexes[source][row.target_gene])
    if not query_rows:
        raise ValueError("No source observations.")
    _, q = normalize(values[source_rows], values[query_source])
    groups = [p[2] for p in train_pairs]
    cells = observed.n_cells.to_numpy(dtype=float)
    medians = observed.groupby("line").n_cells.median().to_dict()
    if not np.isfinite(cells).all() or np.any(cells <= 0):
        raise ValueError("Invalid cell counts.")
    weights = np.array([np.sqrt(cells[idx] / medians[entry[1]])
                        for idx, entry in zip(query_source, query_rows)])
    result = {}
    for mode in modes:
        def features(entries):
            if mode == "multitask_onehot":
                eye = np.eye(len(lines))
                return np.array([np.concatenate((eye[line_ids[src]], eye[line_ids[dst]]))
                                 for src, dst in entries])
            return np.array([np.concatenate((descriptors[line_ids[src]], descriptors[line_ids[dst]]))
                             for src, dst in entries])
        tr_features = features([(p[0], p[1]) for p in train_pairs])
        q_features = features([(entry[1], entry[2]) for entry in query_rows])
        pred = train_network(np.column_stack((x, tr_features)), y,
                             np.column_stack((q, q_features)), groups) + 0.25 * q
        sums = np.zeros((len(queries), len(genes)))
        totals = np.zeros(len(queries))
        for j, (i, _, _) in enumerate(query_rows):
            sums[i] += weights[j] * pred[j]
            totals[i] += weights[j]
        if np.any(totals == 0):
            raise ValueError("Missing source observations.")
        result[mode] = sums / totals[:, None]
    return result


def predict_new(observed, queries, genes, basal):
    kernel = predict_kernels(observed, queries, genes, (0.5,), (0.001,))[(0.5, 0.001)]
    ridge = predict_extended(observed, queries, genes, ridge_alpha=3)
    baseline = normalized_ensemble(kernel, ridge, 0.4)
    candidates = {"best_kernel_ridge": baseline}
    components = pairwise_models(observed, queries, genes)
    components.update(multitask_models(observed, queries, genes, basal))
    for name, pred in components.items():
        candidates[name] = pred
        for weight in (0.1, 0.25):
            candidates[f"baseline_plus_{name}_{weight:g}"] = normalized_ensemble(baseline, pred, weight)
    return candidates


def fit_stack(predictions, truth, targets, genes):
    if len(truth) < 2:
        raise ValueError("Not enough rows to fit stacking.")
    names = list(predictions)
    n, m = truth.shape
    valid = np.ones((n, m), dtype=bool)
    positions = {gene: i for i, gene in enumerate(genes)}
    for i, target in enumerate(targets):
        if target in positions:
            valid[i, positions[target]] = False
    if not np.isfinite(truth[valid]).all():
        raise ValueError("Invalid stacking targets.")
    def masked_direction(x):
        if not np.isfinite(x[valid]).all():
            raise ValueError("Invalid stacking prediction.")
        count = valid.sum(axis=1)
        means = np.where(valid, x, 0).sum(axis=1) / count
        centered = np.where(valid, x - means[:, None], 0)
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        return np.divide(centered, norms, out=np.zeros_like(centered), where=norms > 0)
    design = np.stack([masked_direction(predictions[name]) for name in names], axis=2).reshape(-1, len(names))
    label = masked_direction(truth).reshape(-1)
    gram = design.T @ design
    # Shrink towards the already-selected baseline.
    prior = np.zeros(len(names))
    prior[names.index("best_kernel_ridge")] = 1
    reg = 0.1 * n
    return names, np.linalg.solve(gram + reg * np.eye(len(names)), design.T @ label + reg * prior)


def apply_stack(predictions, names, weights):
    return sum(weight * directions(predictions[name]) for name, weight in zip(names, weights))


def validation_stack(predictions, validation, genes):
    select = selection_mask(validation.target_gene.to_numpy())
    split = gene_folds(validation.target_gene.to_numpy(), "stack")
    truth = validation[genes].to_numpy(dtype=float)
    targets = validation.target_gene.to_numpy()
    result = np.empty_like(next(iter(predictions.values())))
    for held_out in (0, 1):
        fit = select & (split != held_out)
        held = select & (split == held_out)
        if not fit.any() or not held.any():
            raise ValueError("Empty stacking selection fold.")
        names, weights = fit_stack({name: pred[fit] for name, pred in predictions.items()},
                                   truth[fit], targets[fit], genes)
        result[held] = apply_stack({name: pred[held] for name, pred in predictions.items()}, names, weights)
    names, weights = fit_stack({name: pred[select] for name, pred in predictions.items()},
                               truth[select], targets[select], genes)
    result[~select] = apply_stack({name: pred[~select] for name, pred in predictions.items()}, names, weights)
    return result, names, weights
