# INF8245AE: knockdown response prediction

Predict the 500 scored gene responses in a cell line from measurements of the
same knockdown in other lines. Only the competition files are used. The data are
distributed for this course under CC BY-NC-SA 4.0; see `data/ATTRIBUTION.md`.
Confirm the course's sharing rules before publishing the data. The `outputs`
directory contains the generated submission and validation results and is
versioned in Git.

## Setup

The competition files are in the repository's `data` directory:

```text
inf8245-kaggle-competition/
  data/
    train.parquet
    test.csv
    genes.csv
    sample_submission.csv
    ATTRIBUTION.md
    ...
```

`data/train.parquet` is configured for Git LFS because it exceeds GitHub's
regular file size limit. Install Git LFS before adding or cloning the data:

```powershell
git lfs install
git lfs pull
```

Git LFS storage and bandwidth may be subject to GitHub quotas or charges.

In the repository directory, create an isolated Python environment and install
the dependencies. For Windows PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m unittest -v
.\.venv\Scripts\python.exe solution.py
```

Alternatively, open `final.ipynb` in VS Code, select the environment containing
these dependencies and Jupyter kernel support, and run all cells. The notebook
uses the same default data location and invokes exactly the same pipeline.
The output is `outputs/submission.csv`; `outputs/validation.json` contains the
validation results. To use another data location from the terminal:

```powershell
.\.venv\Scripts\python.exe solution.py --data-dir C:\path\to\data
```

### Experimental Kaggle tree notebook

`kaggle_trees.ipynb` is a standalone experiment: import it into a Kaggle
notebook, add the official competition files through **Add Input**, and run
all cells in a Kaggle environment with `scikit-learn` installed. It compares
ExtraTrees and tree/ensemble blends against the existing ensemble using the
same gene-based validation split. It selects by the selection subset and
writes `submission_trees_experiment.csv` and `trees_validation.csv` in the
Kaggle output directory. The reporting subset has already been used during
development and is not an independent test. Results and successful execution
on Kaggle are not known until the notebook is run there.

The notebook embeds a snapshot of `solution.py`; update the snapshot if the
main pipeline changes. It is an experiment and does not replace the required
`final.ipynb` or guarantee exact reproduction of a submitted file.

### Kaggle multi-model notebook

Import `kaggle_models.ipynb`, attach the official files through **Add Input**
and run all cells. Choose a GPU in Kaggle settings to accelerate the PyTorch
MLP; the other models run on CPU. The notebook requires the Kaggle environment
to provide PyTorch, scikit-learn, LightGBM and XGBoost. It compares kernel and
ridge hyperparameters and ensemble weights, global versus destination-specific
pooled ridge, an MLP, a fixed-kernel Gaussian process, Bayesian ridge and two
shallow configurations each of LightGBM and XGBoost. Boosting and Bayesian
ridge use training-only input/output PCA to limit runtime; the GP mean is
equivalent to a particular kernel ridge prediction. Candidate components are
also blended into the existing ensemble. Selection by destination is reported
separately and has greater overfitting risk.

The notebook writes `models_validation.csv` and `models_selection.json` in
`/kaggle/working`. To generate a submission after reviewing results, set
`GERAR_SUBMISSAO = True` in the last cell and execute that cell. Model training
is repeated using all released data, which can take substantial time; the
submission is experimental and does not replace `final.ipynb`. Selection and
reporting genes have both previously informed development, so the scores are
exploratory rather than independent or leaderboard results. The notebook
embeds snapshots of `solution.py`, `experiment_kernel.py` and
`kaggle_models_experiment.py`; refresh those cells after changing the sources.

### Additional Kaggle candidates

`kaggle_new_models.ipynb` tests PLS, reduced-rank ridge, multitask elastic net,
RBF SVR on PCA-compressed outputs, a learned autoencoder plus ridge, shared
neural networks with line identifiers or official basal expression, and
training-only adaptive source weights. It also compares blends with the
previously selected kernel/ridge ensemble and regularized stacking. Stacking
is cross-fitted by gene within selection and trained on selection for reporting.
Attach the official files, including `baseline_expression.csv`, enable a GPU
if available and run the notebook. Training can be lengthy; SVR uses 16 PCA
outputs rather than one model for each of the 500 genes. Optional submission
generation retrains all candidates and writes `submission_new_models.csv`.
Validation groups have already informed development, so results are
exploratory, not independent. The notebook embeds source snapshots; update
them when their corresponding Python files change.

For the two previously evaluated 10% multitask-onehot and 10% SVR blends,
run `python prepare_final_candidates.py` in an environment with PyTorch and
scikit-learn available. This trains both candidates on all released data and
writes `outputs/submission_multitask_blend.csv` and
`outputs/submission_svr_blend.csv`, verifying the saved files against the
sample submission. Scores may differ across numerical platforms; public
leaderboard results and any final selection must be checked on Kaggle. If the
course requires notebook reproduction, update `final.ipynb` accordingly.

### SVR blend refinement experiment

Run `python experiment_svr_refinement.py` to compare the submitted SVR blend
with a grid of kernel bandwidths, ridge and SVR weights, and an optional
destination-specific output covariance filter fitted only on observed training
responses. It reports selection, reporting and a new masked-entry diagnostic
and writes `outputs/svr_refinement_experiment.json`. These genes and splits
have informed earlier experiments, so none is an independent test and small
improvements after searching many candidates may not generalize. The baseline
matches the submitted SVR blend's parameters.

To retrain a specific candidate and create a separate CSV, run for example
`python experiment_svr_refinement.py --submit b0.5_r0.4_s0.1_f0`.
This does not overwrite existing submissions. Reproduction requires the same
data, numerical platform and package versions; `final.ipynb` does not yet
reproduce these experimental candidates.

### SVR hyperparameter experiment

Run `python experiment_svr_parameters.py` to test five SVR configurations
(output PCA rank 8, 16 or 32; RBF `C` 0.3, 1 or 3) and blend weights 0.05,
0.1 or 0.15 against the current kernel/ridge baseline. It evaluates the
selection and reporting subsets plus a newly seeded masked-entry diagnostic,
writing `outputs/svr_parameter_experiment.json`. These are exploratory
comparisons, not independent estimates. A specific candidate can be retrained
as a separate file, for example:
`python experiment_svr_parameters.py --submit pca16_c1_e005_blend0.1`.
Existing submissions are not overwritten.

### Hybrid quick candidates

`python prepare_hybrid_candidates.py mean` averages the row-centered, unit-length
directions of the saved PCA-32 champion and multitask-blend CSVs, with equal
weight. `python prepare_hybrid_candidates.py svr30` recomputes the original
kernel/ridge base and algebraically recovers the SVR direction from the saved
85/15 champion; it checks that recovered directions are centered and have unit
norm before constructing the 70/30 blend. The existing submissions are not
overwritten. Both CSVs are checked against the sample format. Recovery assumes
the same training data and numerical platform as the champion; the direction
check is a consistency check, not an independent training run.

For exploratory local scores of both quick blends, import
`kaggle_hybrid_validation.ipynb` into Kaggle, attach the official data and run
all cells (GPU is optional for the multitask network). It saves per-line,
per-split results to `hybrid_validation_scores.csv`; it does not submit files.
The notebook embeds snapshots of the Python sources; regenerate it with
`python build_hybrid_validation_notebook.py` after changes to those sources.
Both validation partitions have informed prior work and are not independent.

### Joint-source model experiment

Import `kaggle_joint_sources.ipynb` into Kaggle, attach the official data and
run all cells. It compares the PCA-32/SVR champion with a model that uses all
available source profiles together, their presence, cell counts, destination,
and pairwise source interactions. The initial experiment projects the 500
scored inputs and uses regularized ridge, not all 6,546 inputs.

The notebook evaluates three gene-grouped folds and a separate entry mask
weighted to match test destination and source-count strata. Both models use
the same masked entries; other observations of each target remain available.
Scores are exploratory because these genes were previously used in model
development. It reports overall and per-line scores without generating or
submitting a CSV. A 90-minute budget is checked between phases; a running
phase is not interrupted and may overrun. Repeat the final cell in the same
kernel to continue pending phases. Partial results are retained in memory, not
across kernel restarts.

### Residual kernel experiment

Run `python experiment_kernel.py` to compare 27 combinations of residual RBF
bandwidth (0.5, 1 or 2 times the training median distance), regularization
(0.0003, 0.001 or 0.003 times the paired sample count), and all-gene ridge
ensemble weight (0.1, 0.25 or 0.4). The existing ensemble is the
1 / 0.001 / 0.25 combination. Results are saved to
`outputs/kernel_experiment.json`; the script does not change the submission.
It selects by the official selection split and also reports the prior reporting
split and the additional masked-entry diagnostic. All of these splits have
already informed development and are exploratory, not independent evidence
or Kaggle leaderboard scores.

### All-gene RBF kernel experiment

Run `python experiment_allgene_kernel.py` to test an RBF residual kernel whose
inputs use all measured genes (6,546), while its outputs remain the 500 scored
genes. It compares two input and output row-normalization powers, two kernel
bandwidth multipliers and three regularization strengths, both alone and
blended with the current scored-gene kernel/all-gene ridge baseline. It reports
global and per-destination-line selection scores on the suggested validation
fold, then evaluates the globally and per-line selected candidates on a
separate deterministic masked-entry diagnostic built from genes absent from
the suggested validation fold. Results are saved to
`outputs/allgene_kernel_experiment.json`. These validation sets have informed
prior development, so their results remain exploratory rather than
independent or leaderboard scores.

### Structural experiments

Run `python experiment_structure.py` to compare a source-weighting model
calibrated on training-only held-out pairs (using response magnitude and
relative cell count) with a block-masked low-rank tensor factorization.
Three weighting strengths and tensor ranks 8, 24 and 48 are tested alone and
in blends with the kernel/ridge baseline. The factorization uses 500 scored
outputs and imputes missing target entries as zero like the existing pipeline.
Selection uses the suggested validation split, followed by a masked-entry
diagnostic on genes absent from that split. Both sets have been reused during
development and are not independent. The 0.634 threshold is a screening rule,
not a guarantee of leaderboard performance. Results are saved to
`outputs/structure_experiment.json`; the script does not change submissions.

Run `python experiment_error_stack.py` to analyze the baseline, the
target-dependent source-weighting candidate, tensor factorization and an
all-gene kernel. It saves response-gene squared directional errors and
knockdown-gene Pearson scores for the selection set, as well as scores by
destination line and truth-magnitude tercile and pairwise directional-error
correlations. Truth magnitude is used only for analysis. The stack filters
components with error correlation at least 0.98 within each meta-training
fold and learns nonnegative simplex weights by regularized least squares.
Selection scores use three-fold gene-grouped cross-fitting; reporting and the
additional diagnostic use weights trained on all selection genes. All these
splits have informed development, and the candidate family was preselected
using earlier results, so none is an untouched evaluation. Outputs are
`outputs/error_stack_experiment.json`, `outputs/structure_gene_errors_selection.csv`
and `outputs/structure_target_errors_selection.csv`.

To generate a separate experimental submission using the parameters selected
in this experiment, run:

```powershell
.\.venv\Scripts\python.exe experiment_kernel.py --submit 0.5 0.001 0.4
```

This writes `outputs/submission_kernel_experiment.csv`, without changing the
main submission. `final.ipynb` reproduces the main pipeline, not this
experimental CSV; update the final notebook if this candidate is submitted.

Validation gene groups are assigned by SHA-256. The neural network uses a
fixed random seed (42) and linear algebra runs with one BLAS thread. To reproduce an existing
CSV byte-for-byte, use the same Python, package versions, and numerical platform;
floating-point libraries can differ across platforms.

## Method and validation

For each destination line and each other source line, fit a multi-output ridge
regression from source responses to destination responses for genes observed in
both lines. The earlier models use the 500 scored genes as inputs and outputs;
the current model uses all measured input genes as described below. The knocked-down
gene's missing input/output is replaced with zero. Features and outputs are
centered using the paired training data. The ridge penalty is a multiple of the
mean diagonal of the centered feature Gram matrix. At prediction time average
the available source-line predictions; optionally blend with the unweighted
mean of their untransformed responses. For the ridge penalty 1, also test
weighting each prediction by `(n_cells / median_n_cells_in_source_line)^p`,
with p = 0.5 or 1. Medians are calculated from the observed training fold
only during validation and from all released observations for test prediction.
All six lines may provide measurements.

Model selection considers the mean baseline, ridge penalties 0.1, 1, and 10
with mapping weights 0.5 and 1, and the two cell-count-weighted candidates.
It also compares three model families fitted separately for each pair of lines:

- k-nearest-neighbor regression (k=10 or 30, capped by available training
  samples), using Euclidean distance on the 500 source responses.
- RBF kernel ridge (regularization 0.01 or 0.1 times the number of paired
  samples). Its bandwidth is the median positive squared distance between
  paired training inputs; destination outputs are centered.
- Principal-component regression using 32 or 128 leading source components,
  retaining the same regularization as ridge penalty 1.

The pipeline also tests a two-hidden-layer neural network (128 and 64 ReLU
units) trained separately for each pair, using Adam, an L2 penalty and
early stopping on 15% of the paired training targets. Each network uses the
remaining 85% for gradient updates and is not refit after early stopping.
The early-stopping split, scaling and model fitting never use validation
entries. It also compares blends of 25% and 50% neural predictions with
the cell-weighted ridge predictions.

The alternative models average source-line predictions using the same
square-root relative cell-count weights described above. All fitting,
bandwidth estimation, and neighbor searches use only observed training
entries, not held-out validation entries.
The suggested `fold=train` entries alone are
used to fit models during validation; only `fold=val` entries are scored.
Validation knockdown genes are deterministically split into selection and
holdout groups, so no gene appears in both groups. Other-line training
measurements of a validation gene remain available, as in the actual task.
The pipeline records the best model on the selection scores, but currently
uses `ensemble_kernel_all` for submission: 75% kernel residual and 25%
all-gene residual ridge, after centering and L2-normalizing each prediction
row separately. A constant prediction contributes a zero vector. For each
source/destination pair in the kernel model, the
500 scored input and output genes are row-centered and divided by their L2
norm to the power 0.25, with separate input and output floors of 10% of the
respective training median. The model learns the normalized output minus
0.25 times the normalized input using RBF kernel ridge, then adds the input
component back. Kernel bandwidth is the median positive pairwise squared
distance between normalized training inputs; regularization is 0.001 times
the number of paired training targets. Predictions from available source lines
are averaged using square-root relative cell-count weights.

The compared `ridge_residual_all` model uses all measured input genes. For
each pair of lines, this model
normalizes input responses across all 6,546 measured genes, and separately
normalizes source and destination responses across the 500 scored genes.
Normalization centers each row and divides by its L2 norm to the power 0.25,
with a floor of 10% of the training median norm. It fits ridge with penalty
10 times the mean Gram diagonal to predict the residual between the normalized
destination and 0.25 times the normalized scored source; the same source
component is then added back. Structurally missing genes (missing throughout
a line) and the target-gene response are set to zero; other missing values
and infinities are rejected. All model choices were informed by observed validation
results, so the reporting scores are not an independent estimate of
performance. The models are fit using
the released entries for test prediction (with the network's internal
early-stopping split described above). These data are already centered by the dataset provider, including
the provider's preprocessing of the released data.

The metric averages per-row Pearson correlations, excluding the knocked-down
gene when scored; constant rows receive zero. Unexpected missing values and
missing other-line measurements fail explicitly. Submission columns and IDs
follow the provided sample file; non-finite predictions are rejected.

## Local results

On the supplied dataset, the split contained 560 selection and 613 held-out
entries (480 and 522 distinct genes). The previously used ridge model with
penalty 1 and square-root cell-count weighting had selection Pearson
0.6041 and reporting Pearson was 0.6041,
compared with 0.6017 and 0.6013 for the previous unweighted ridge model, and
0.4248 and 0.4329 for the mean baseline. These are local
validation results, **not** Kaggle leaderboard scores. The JSON file reports
all candidate scores and held-out scores per cell line. The validation data
were used to design and select this approach, so an independent leaderboard
result is still necessary to assess generalization. For the weighted versus
unweighted ridge comparison, a paired bootstrap resampling validation genes
(10,000 resamples, seed 20261215) gave a 95% interval of approximately
[-0.0006, 0.0066] for the held-out improvement. This interval does not
account for experimentation or guarantee an improvement on the test set.
The best selection and holdout scores in each added family were respectively
0.5415 and 0.5289 for kNN (k=10), 0.5831 and 0.5881 for RBF kernel ridge
(0.01), and 0.6040 and 0.6006 for principal-component regression (128).
The neural network scored 0.5251 and 0.5301, while the 25% blend with
ridge scored 0.6038 and 0.6060. The previous Pearson-aligned ridge scored
0.6082 and 0.6064. The previous residual model scored 0.6162 and 0.6186;
the all-gene residual model scored 0.6207 and 0.6257. The current kernel
residual model scored 0.6270 and 0.6285. The ensemble scored 0.6293 and
0.6320 on selection and reporting respectively.
Its choice was made after observing reporting scores.
The reporting split has now been observed across experiments and is no longer
a strictly untouched final assessment.

An additional diagnostic masks one scored-line entry per target gene absent
from the suggested validation fold, retaining all other released entries. Run
`python validate_fresh.py` to reproduce `outputs/fresh_validation.json`.
On 1,018 targets the ensemble scored 0.6103, compared with 0.6076 for the
kernel model, 0.6020 for the all-gene residual model and 0.5968 for the
previous residual model.
This set also informed the current choice, differs from the competition
split, and is not an untouched test set. The previous residual ridge
received 0.63098 on the public leaderboard; the new model has not yet been
evaluated there.

