"""Build a standalone Kaggle notebook for evaluating the two quick blends."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCES = (
    "solution.py", "experiment_kernel.py", "kaggle_models_experiment.py",
    "kaggle_new_models.py", "prepare_final_candidates.py", "experiment_svr_parameters.py",
)


def markdown(text):
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text):
    return {
        "cell_type": "code", "execution_count": None, "metadata": {},
        "outputs": [], "source": text.splitlines(keepends=True),
    }


def main():
    snapshots = {name: (ROOT / name).read_text(encoding="utf-8") for name in SOURCES}
    notebook = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "cells": [
            markdown("""# Validação dos blends rápidos

Anexe os arquivos oficiais da competição em **Add Input** e execute todas as células.
Habilite GPU para a rede multitarefa se disponível. O notebook compara o campeão
PCA-32/SVR 15%, a média 50/50 das direções dos blends PCA-32 e multitarefa, e o
PCA-32/SVR 30%. Não cria nem envia submissões. Pode levar bastante tempo.

Os dois conjuntos foram utilizados em experimentos anteriores: são avaliações
exploratórias, não testes independentes. As previsões são recalculadas para cada
divisão, sem usar as respostas escondidas como treino ou entrada.
"""),
            code("""import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd
import torch
torch.set_num_threads(1)
print("PyTorch:", torch.__version__, "GPU:", torch.cuda.is_available())

candidates = [p.parent for p in Path("/kaggle/input").rglob("train.parquet")
              if (p.parent / "sample_submission.csv").exists()
              and (p.parent / "baseline_expression.csv").exists()
              and (p.parent / "genes.csv").exists()]
if len(candidates) != 1:
    raise ValueError(f"Esperada uma pasta de dados oficial; encontradas: {candidates}")
DATA_DIR = candidates[0]
print("Dados:", DATA_DIR)
"""),
            code("SNAPSHOTS = " + repr(snapshots) + """
code_dir = Path("/kaggle/working/hybrid_validation_code")
code_dir.mkdir(parents=True, exist_ok=True)
for name, text in SNAPSHOTS.items():
    (code_dir / name).write_text(text, encoding="utf-8")
sys.path.insert(0, str(code_dir))
"""),
            code("""from solution import load_data, normalized_ensemble, pearson_rows, predict_extended, selection_mask
from experiment_kernel import predict_kernels
from experiment_svr_parameters import alternate_split, pairwise_svr_variants
from kaggle_new_models import multitask_models

train, test, genes = load_data(DATA_DIR)
basal = pd.read_csv(DATA_DIR / "baseline_expression.csv")

def predict(observed, queries):
    kernels = predict_kernels(observed, queries, genes, (0.5,), (0.001,))
    ridge = predict_extended(observed, queries, genes, ridge_alpha=3)
    base = normalized_ensemble(kernels[(0.5, 0.001)], ridge, 0.4)
    svr = pairwise_svr_variants(
        observed, queries, genes, config_names=("pca32_c1_e005",), blend_weights=(0.15,)
    )[("pca32_c1_e005", 0.15)]
    champion = normalized_ensemble(base, svr, 0.15)
    multitask = multitask_models(
        observed, queries, genes, basal, modes=("multitask_onehot",)
    )["multitask_onehot"]
    multitask_blend = normalized_ensemble(base, multitask, 0.1)
    return {
        "champion_svr15": champion,
        "mean_champion_multitask": normalized_ensemble(champion, multitask_blend, 0.5),
        "svr30": normalized_ensemble(base, svr, 0.30),
    }

def score(predictions, queries):
    truth = queries[genes].to_numpy(dtype=float)
    targets = queries.target_gene.to_numpy()
    selection = selection_mask(targets)
    results = []
    for model, prediction in predictions.items():
        scores = pearson_rows(prediction, truth, targets, genes)
        for split, mask in (("all", np.ones(len(queries), dtype=bool)),
                            ("selection", selection), ("reporting", ~selection)):
            for line in ["ALL", *sorted(queries.line.unique())]:
                subset = mask if line == "ALL" else mask & queries.line.eq(line).to_numpy()
                if subset.any():
                    results.append({"model": model, "split": split, "line": line,
                                    "rows": int(subset.sum()), "pearson": float(scores[subset].mean())})
    return results
"""),
            code("""print("Validando fold oficial...")
observed = train.loc[train.fold == "train"].reset_index(drop=True)
queries = train.loc[train.fold == "val"].reset_index(drop=True)
assert not set(observed.id) & set(queries.id)
results = [{"scheme": "official", **row} for row in score(predict(observed, queries), queries)]

print("Validando diagnóstico alternativo...")
observed, queries = alternate_split(train)
assert not set(observed.id) & set(queries.id)
results += [{"scheme": "alternate", **row} for row in score(predict(observed, queries), queries)]
table = pd.DataFrame(results)
table.to_csv("/kaggle/working/hybrid_validation_scores.csv", index=False)
display(table.loc[table.line.eq("ALL")].sort_values(["scheme", "split", "pearson"], ascending=[True, True, False]))
print("Detalhes por linhagem: /kaggle/working/hybrid_validation_scores.csv")
"""),
        ],
    }
    for i, cell in enumerate(notebook["cells"]):
        cell["id"] = f"cell-{i}"
    path = ROOT / "kaggle_hybrid_validation.ipynb"
    path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"Notebook: {path}")


if __name__ == "__main__":
    main()
