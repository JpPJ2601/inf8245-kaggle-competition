# INF8245AE: knockdown response prediction

Predict the 500 scored gene responses in a cell line from measurements of the
same knockdown in other lines. Only the competition files are used. The data are
distributed for this course under CC BY-NC-SA 4.0; see `data/ATTRIBUTION.md`.
Confirm the course's sharing rules before publishing the data. Trained outputs
and submissions are excluded from Git.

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

The pipeline uses no random sampling: validation gene groups are assigned by
SHA-256 and linear algebra runs with one BLAS thread. To reproduce an existing
CSV byte-for-byte, use the same Python, package versions, and numerical platform;
floating-point libraries can differ across platforms.

## Method and validation

For each destination line and each other source line, fit a multi-output ridge
regression from source responses to destination responses for genes observed in
both lines. The inputs and outputs are the 500 scored genes; the knocked-down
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
The suggested `fold=train` entries alone are
used to fit models during validation; only `fold=val` entries are scored.
Validation knockdown genes are deterministically split into selection and
holdout groups, so no gene appears in both groups. Other-line training
measurements of a validation gene remain available, as in the actual task.
Model choice uses only selection scores. The chosen model is evaluated on the
held-out validation genes, then refit on all released entries for test
prediction. These data are already centered by the dataset provider, including
the provider's preprocessing of the released data.

The metric averages per-row Pearson correlations, excluding the knocked-down
gene when scored; constant rows receive zero. Missing values elsewhere and
missing other-line measurements fail explicitly. Submission columns and IDs
follow the provided sample file; non-finite predictions are rejected.

## Local results

On the supplied dataset, the split contained 560 selection and 613 held-out
entries (480 and 522 distinct genes). The selected model was ridge penalty 1 with square-root cell-count
weighting. Its selection Pearson was 0.6041 and held-out Pearson was 0.6041,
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

The course also requires a short report and presentation, including actual
Kaggle results and team contributions. These cannot be inferred from local
validation. `report_draft.md` and `presentation_draft.md` are starting points;
complete them with the team's verified information and use the required report
format.
