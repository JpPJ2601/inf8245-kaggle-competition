# Presentation draft: cross-line knockdown response prediction

Replace placeholders with verified team details and actual leaderboard results.
Target: 10 minutes, followed by questions.

## 1. Problem and motivation

- Predict the response of 500 genes to a knockdown in a target cell line.
- Use measurements of that same knockdown in other cell lines.
- Evaluate mean per-entry Pearson correlation, excluding the target gene.

## 2. Data and constraints

- 8,497 released training entries, six lines, 2,050 knockdown targets.
- 3,278 test entries in four lines; two additional lines are training-only.
- Responses are already centered per line; use only the competition data.

## 3. Validation

- Train on the suggested training fold; evaluate the suggested validation fold.
- Split validation by target gene: 560 selection and 613 reporting entries.
- Other-line measurements for each target remain available, as in the task.
- Reporting scores were visible during development; leaderboard results are
  still needed to evaluate generalization.

## 4. Approach

- Train ridge mappings between each source and destination line on shared
  knockdowns, using 500 response values as features.
- Average source predictions, testing weights based on the relative number of
  cells in each source-line pseudobulk.
- Compare three relative regularization strengths and two blending weights
  against the raw source-line mean.
- Compare k-nearest neighbors, RBF kernel ridge and regularized
  principal-component regression using the same gene split.
- Test a 128-64 neural network and ridge/network blends.
- Test ridge with normalized training responses to better match Pearson correlation.

## 5. Results

- Raw mean: selection 0.4248; reporting 0.4329.
- Unweighted ridge: selection 0.6017; reporting 0.6013.
- Cell-weighted ridge: selection 0.6041; reporting 0.6041.
- Best kNN: 0.5415 / 0.5289; RBF kernel: 0.5831 / 0.5881;
  principal-component regression: 0.6040 / 0.6006.
- Neural network: 0.5251 / 0.5301; ridge + 25% network: 0.6038 / 0.6060.
- Pearson-aligned ridge: 0.6082 / 0.6064.
- Previous normalized residual ridge: 0.6162 / 0.6186.
- All-gene residual ridge: 0.6207 / 0.6257.
- RBF kernel residual: 0.6270 / 0.6285.
- Current kernel/all-gene ridge ensemble: 0.6293 / 0.6320; chosen after seeing results.
- Reporting by line for ridge alone: HepG2 0.6284, Jurkat 0.5694, K562 0.6445, RPE1 0.5780.
- Previous residual ridge's public leaderboard: 0.63098. New model: **to be measured**.
  Private leaderboard: **not yet known**.

## 6. Limitations and next steps

- Pairs with few shared knockdowns can be noisy; cell-count weighting is heuristic.
- Explore source-line weighting and permitted baseline-expression features.
- Assess stability across other gene-grouped splits and explain any
  differences from the final leaderboard.
