# Cross-line prediction of knockdown responses

**Draft, not a final submission.** The team must add its Kaggle name, member
names, email addresses and student IDs, its actual leaderboard results, and an
accurate statement of each member's contributions. Transfer this text to the
required ICLR format and check the page limit and course rules before submission.

## Data and task

Each observation is a pseudobulk expression response to a gene knockdown in a
cell line. The objective is to predict 500 scored gene responses for a
line/knockdown pair using measurements of that knockdown in other lines. The
released training data contain 8,497 entries across six lines and 2,050
knockdown targets; 3,278 test entries belong to four scored lines. Responses
are preprocessed and centered by line by the data provider. We use only the
released competition files and no external biological models or annotations.

## Features and validation

We use the 6,546 measured responses in each observed source line as features
and predict the 500 scored responses in the destination line. A missing
response for the knocked-down gene is set to zero for fitting and prediction.
The evaluation excludes that gene when present among the scored genes. The
source data include the two extra lines; the test destination lines do not.

We fit candidate models only on entries with `fold=train` and predict the
suggested `fold=val` entries. We partition validation target genes using a
deterministic SHA-256 rule: the selection subset contains 560 entries for 480
genes and the reporting subset contains 613 entries for 522 different genes.
Training measurements of a validation target in other lines remain available,
matching the competition setting. The released responses were already
centered by the provider, so this split does not undo that preprocessing.

We report mean per-entry Pearson correlation over scored genes, excluding the
knocked-down gene; a constant prediction scores zero. The selection subset
is used to compare candidates. The current model was manually chosen after
the reporting scores were observed, so the reporting subset is not an
independent assessment or a substitute for test-set results.

## Method

For each source-destination line pair, align training observations by
knockdown target. Let X and Y be the matrices of centered source and
destination responses for these shared targets. We fit a multi-output ridge
mapping with an intercept using

`B = (XᵀX + λI)⁻¹XᵀY`, where `λ = α × trace(XᵀX)/500`.

The implementation uses an eigendecomposition, not an explicit inverse. It
averages predictions from the available source lines for each test entry. We
compare the mean of raw source responses to ridge penalties α in {0.1, 1, 10},
with mapping weights 0.5 or 1 and the remaining weight on the raw mean.
For α=1, we also consider weighting each source by the square root or first
power of its pooled cell count divided by that source line's median training
cell count. This gives higher relative weight to larger pseudobulks without
automatically favoring lines with systematically larger cell counts.
We also compare k-nearest-neighbor regression (10 or 30 neighbors), RBF
kernel ridge (two regularization strengths, with bandwidth determined by
median training-set squared distance), and regularized principal-component
regression (32 or 128 components). Each alternative is fitted per
source-destination pair and combined with square-root cell-count weights.
We additionally compare a 128-64 ReLU neural network fitted with Adam and
training-only early stopping, and blends of 25% or 50% network predictions
with cell-weighted ridge. The fixed-seed early-stopping split withholds 15%
of paired training targets; its chosen network is not subsequently refit.
The previous all-gene model normalizes source responses across all 6,546 measured genes,
and separately normalizes both source and destination responses across the
500 scored genes. Each normalization centers the row and divides by its L2
norm to the power 0.25, with a floor at 10% of the respective training median.
It fits ridge on all measured source genes to the scored destination residual
after subtracting 0.25 times the normalized scored source, then adds that
source component back to predictions. The relative ridge penalty is 10.
Genes absent throughout a line and target-gene values are imputed as zero.
This retains a direct response signal while downweighting large responses. The current model instead fits RBF kernel
ridge to the residual using normalized responses of the 500 scored genes.
Its kernel bandwidth is the median positive squared training distance and
its regularization is 0.001 times the number of paired samples. The current
submission combines 75% of this kernel's prediction direction with 25%
of the all-gene ridge prediction direction, after independently centering and
L2-normalizing each predicted row. For test
prediction, pairwise mappings are fitted from released entries.
Reproduction instructions and the notebook
are in `README.md` and `final.ipynb`.

## Local results

| Method | Selection Pearson | Reporting Pearson |
|---|---:|---:|
| Mean | 0.4248 | 0.4329 |
| Ridge α=0.1, weight 0.5 | 0.5614 | 0.5725 |
| Ridge α=0.1, weight 1 | 0.5553 | 0.5636 |
| Ridge α=1, weight 0.5 | 0.5670 | 0.5742 |
| Ridge α=1, weight 1 | 0.6017 | 0.6013 |
| Ridge α=1, square-root cell weighting | 0.6041 | 0.6041 |
| Ridge α=1, linear cell weighting | 0.6010 | 0.6031 |
| Ridge α=10, weight 0.5 | 0.5397 | 0.5492 |
| Ridge α=10, weight 1 | 0.5709 | 0.5748 |
| kNN, k=10 | 0.5415 | 0.5289 |
| kNN, k=30 | 0.5129 | 0.4905 |
| RBF kernel ridge, α=0.01 | 0.5831 | 0.5881 |
| RBF kernel ridge, α=0.1 | 0.4941 | 0.4927 |
| Regularized PCR, 32 components | 0.5844 | 0.5868 |
| Regularized PCR, 128 components | 0.6040 | 0.6006 |
| Neural network, 128-64 | 0.5251 | 0.5301 |
| Ridge + 25% neural network | 0.6038 | 0.6060 |
| Ridge + 50% neural network | 0.5904 | 0.5946 |
| Pearson-aligned ridge, exponent 0.25 | 0.6082 | 0.6064 |
| Normalized residual ridge | 0.6162 | 0.6186 |
| All-gene normalized residual ridge | 0.6207 | 0.6257 |
| RBF kernel residual | 0.6270 | 0.6285 |
| Kernel + 25% all-gene ridge ensemble | **0.6293** | 0.6320 |

The previous residual ridge obtained 0.63098 on the public leaderboard.
The current model has not yet been evaluated there. In a separate diagnostic
on 1,018 genes outside the original validation fold, the current model scored
0.6103 versus 0.6076 for kernel residual alone. This diagnostic helped choose
the model and is not an independent final assessment. All other values in
the table are local validation measurements, not leaderboard scores.
The reporting improvement over unweighted ridge was 0.0027; a paired bootstrap
resampling target genes (10,000 resamples, seed 20261215) gave a 95% interval
of approximately [-0.0006, 0.0066]. This interval does not account for
experiment selection and includes zero.

## Discussion

Learning a mapping for each pair captures systematic differences between
source and destination lines while exploiting measurements of the same target.
Ridge regularization limits overfitting in a 500-dimensional feature space.
Limitations include heuristic cell-count weighting across source lines, zero imputation for
the target gene, the restricted hyperparameter search, and potentially noisy
pairwise fits where few targets overlap. Future work could assess line-specific
weighting, baseline-expression features, and robustness across additional
gene-grouped validation splits, using only permitted data.

## Contributions and references

The team must provide a truthful contribution statement and the declaration
required by the course, after reviewing the work and any applicable rules on
AI assistance. Cite the competition data sources and licences from the
provided `ATTRIBUTION.md`; add any other sources actually used.
