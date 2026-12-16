"""Compare fixed models on genes absent from the suggested validation fold."""

import hashlib
import json

from solution import DEFAULT_DATA, ROOT, load_data, normalized_ensemble, pearson_rows, predict_candidates, predict_extended


def main():
    train, _, genes = load_data(DEFAULT_DATA)
    prior_genes = set(train.loc[train["fold"].eq("val"), "target_gene"])
    eligible = train.loc[~train["target_gene"].isin(prior_genes) & ~train["extra_line"]]
    rows = []
    for gene, group in eligible.groupby("target_gene"):
        if train["target_gene"].eq(gene).sum() < 2:
            continue
        indices = group.index.tolist()
        digest = hashlib.sha256(("fresh" + gene).encode()).hexdigest()
        rows.append(indices[int(digest[:8], 16) % len(indices)])
    validation = train.loc[rows].reset_index(drop=True)
    observed = train.drop(index=rows).reset_index(drop=True)
    predictions = predict_candidates(observed, validation, genes)
    predictions["ridge_residual_all"] = predict_extended(observed, validation, genes)
    predictions["ensemble_kernel_all"] = normalized_ensemble(
        predictions["kernel_residual"], predictions["ridge_residual_all"]
    )
    targets = validation["target_gene"].to_numpy()
    truth = validation[genes].to_numpy(dtype=float)
    names = ("ridge_mlp0.25", "ridge_a1_cells0.5", "ridge_pearson025", "ridge_residual025", "ridge_residual_all", "kernel_residual", "ensemble_kernel_all")
    scores = {
        name: pearson_rows(predictions[name], truth, targets, genes)
        for name in names
    }
    results = {
        "rows": len(validation),
        "genes": int(validation["target_gene"].nunique()),
        "models": {
            name: {
                "pearson": float(score.mean()),
                "by_line": {
                    line: float(score[validation["line"].eq(line).to_numpy()].mean())
                    for line in sorted(validation["line"].unique())
                },
            }
            for name, score in scores.items()
        },
    }
    output = ROOT / "outputs"
    output.mkdir(exist_ok=True)
    (output / "fresh_validation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
