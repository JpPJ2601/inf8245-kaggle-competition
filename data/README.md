# Data description

Each entry of the data is one experiment: a gene is knocked down by CRISPR interference (CRISPRi) in one cell line, and the expression of every other measured gene is read out by single-cell RNA sequencing (Perturb-seq). The cells that received the same knockdown are pooled into one profile (pseudobulk).

The task is to predict, for a knocked-down gene and a cell line, how the expression of 500 scored genes changes. Every knocked-down gene in the test set has been measured in at least one other cell line, and that measurement is in the training data.

## Response

The response of an entry is a vector over the 6,546 measured genes. For gene *j* it is

    log(1 + CP10K of gene j in the knockdown cells) − log(1 + CP10K of gene j in the control cells),

minus the average of this quantity over all training entries of the same cell line. CP10K means counts per 10,000 counts in the cell. The subtraction removes the part of the response that is common to all knockdowns in a line (a generic stress response). It leaves the part that is specific to the knocked-down gene, and that is what is scored. `line_mean_response.csv` holds the subtracted averages if you want the uncentred values.

The value of the knocked-down gene itself is missing (it measures the knockdown, not its consequences).

## Files

- `train.parquet`: one row per released entry. Columns:
  - `id`: `<line>_<knocked-down gene>`.
  - `line`, `target_gene` (Ensembl id), `target_symbol`.
  - `n_cells`: number of cells pooled into the entry.
  - `fold`: `train` or `val`. A suggested validation set, drawn the same way as the test set. You may ignore it.
  - `extra_line`: `True` for the two lines (HCT116, HEK293T) that come from a different laboratory and are never scored. You may use or drop them.
  - one column per measured gene (Ensembl id): the response.
- `test.csv`: the entries to predict (`id`, `line`, `target_gene`, `target_symbol`). Only K562, RPE1, Jurkat and HepG2 are scored.
- `baseline_expression.csv`: for each line, the average expression (CP10K) of every measured gene in unperturbed control cells, with the number of control cells and the data source. This is the only description of a cell line you may use.
- `genes.csv`: the measured genes (`gene_id`, `symbol`), and `scored = True` for the 500 genes in the submission.
- `line_mean_response.csv`: the per-line averages subtracted from the responses.
- `sample_submission.csv`: the submission format. It predicts, for each test entry, the average response of the same knockdown in the other lines where it was measured.

## Submission and metric

Submit one row per test `id` and one column per scored gene, with the predicted response. The score of an entry is the Pearson correlation between your predicted response and the true response over the 500 scored genes, skipping the knocked-down gene if it is among them. The leaderboard score is the mean over entries. A row with the same value in every column has no correlation and scores 0.

The public leaderboard uses about half of the test entries. The other half decides the final ranking. The two halves contain different knocked-down genes.

## Rules for the data

Use only the files above. Do not download other perturbation, expression or gene-annotation data, and do not use pretrained biological models or gene embeddings.

## Sources and licence

See `ATTRIBUTION.md`. The data are distributed under CC BY-NC-SA 4.0 for this course only.
