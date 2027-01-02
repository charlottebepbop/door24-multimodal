# Door 24: Multimodal TabPFN, compressing text and image columns

**Adding the text or image columns helps on all three datasets. Adding a few supervised out-of-fold features to PCA-30 lowers the mean error slightly on all three datasets, by 0.3% to 0.7%, and wins 12 of 18 splits. At the same feature count, the supervised PLS-8 compression beats PCA-8.** I ran hosted TabPFN-4 on three MulTaBench datasets with one fixed recipe and five setups: drop the rich columns, add 30 PCA components per rich column, add 8 PCA components per rich column, add 8 PLS components per rich column, or add 30 PCA components plus out-of-fold linear predictions per rich column (PCA-30 + OOF).

PLS-8 keeps 84.7% of the PCA-30 improvement on Product Sentiment, 86.8% on Book Price and 85.1% on CBIS-DDSM, measured as the share of the error reduction from dropping the columns to PCA-30. PCA-8 keeps 68.7%, 83.3% and 72.6% on the same measure. PLS-8 uses 8 embedding components per rich column instead of 30, which is 73.3% fewer.

- Door: [Door 24, Multimodal TabPFN](https://platform.priorlabs.ai/advent/day/24)
- Demo video (2:49): [YouTube](https://youtu.be/NdJlzmUOG7Y)
- Benchmark: [MulTaBench](https://github.com/alanarazi7/MulTaBench) (package `multabench` 0.2.4), cached frozen embeddings

**Headline results** (mean over the 6 MulTaBench splits, lower is better):
- Product Sentiment, log loss: 0.4574 dropped, 0.3581 with PCA-30, 0.3892 with PCA-8, 0.3733 with PLS-8, **0.3572 with PCA-30 + OOF**.
- Book Price, RMSE: 0.2913 dropped, 0.2046 with PCA-30, 0.2191 with PCA-8, 0.2161 with PLS-8, **0.2039 with PCA-30 + OOF**.
- CBIS-DDSM, log loss: 1.0487 dropped, 0.6863 with PCA-30, 0.7856 with PCA-8, 0.7403 with PLS-8, **0.6817 with PCA-30 + OOF**.
- PCA-30 + OOF beats PCA-30 on 4 of 6 splits on Product Sentiment, 5 of 6 on Book Price and 3 of 6 on CBIS-DDSM, 12 of 18 in total.
- PCA-30, PCA-8, PLS-8 and PCA-30 + OOF each beat dropping the columns on 18 of 18 paired splits.
- PLS-8 beat PCA-30 on 0 of 18 splits. PLS-8 beat PCA-8, at the same feature count, on 14 of 18 splits, and on the mean of every dataset.

## The idea
TabPFN reads numbers and categories. A product description or a mammogram has to become a handful of numeric columns first. MulTaBench ships frozen embeddings for this: e5-small-v2 for text and DINOv3-small for images, 384 numbers per column. The benchmark default squeezes each embedding column to 30 PCA components. PCA keeps the directions with the most variance, and variance has no reason to line up with the target.

PLS (partial least squares) picks directions that covary with the training target. The hypothesis: 8 target-aware PLS components carry more useful signal than 30 variance-ranked PCA components, and fewer features leave more room under TabPFN's feature budget.

A later add-on tests a different way to add supervision. PCA-30 + OOF keeps the 30 PCA components and adds a few supervised features per rich column, so the PCA signal stays and the supervised signal comes on top.

## Setup
| Dataset | Modality | Target | Rows | Metric | Rich columns | Tabular columns kept |
|---|---|---|---:|---|---|---|
| Product Sentiment | text | 4-class sentiment | 5,091 | log loss | Product_Description | Product_Type |
| Book Price | text | log-transformed price in USD | 4,989 | RMSE | Title, Author, Edition, Synopsis, Genre | Reviews, Ratings, BookCategory |
| CBIS-DDSM | image | 4-class BI-RADS breast density | 1,696 | log loss | image file path | 8 clinical and view columns |

Target definitions follow the [MulTaBench paper](https://arxiv.org/html/2605.10616v4). CBIS-DDSM predicts breast density, not cancer. Book Price uses log-transformed prices.

Splits are the benchmark's 6 per dataset (3 folds x 2 repeats, 67/33). Across the three datasets that is 18 paired splits. These are repeated cross-validation splits, so they share rows and are not independent trials. Metrics are the benchmark's `multabench.score`.

Five setups, same recipe on every dataset:
1. **Drop columns.** Tabular columns only.
2. **PCA-30 per column.** Each rich column: standardize, then 30 PCA components. This is the MulTaBench default.
3. **PCA-8 per column.** The first 8 components of the same PCA-30 fit. This is the ablation for PLS-8 at equal feature count.
4. **PLS-8 per column.** Each rich column: standardize, then 8 PLS components fitted on the training target. Classification targets are one-hot encoded.
5. **PCA-30 + OOF per column.** The same 30 PCA components as setup 2, plus supervised features from a linear model on the full 384-d embedding of that column. Classification uses logistic regression and keeps 3 of the 4 class probabilities, since they sum to 1. Regression uses ridge regression and adds 1 prediction. Training rows get out-of-fold predictions from inner 5-fold cross-validation on the training rows. Test rows get predictions from the model fit on all training rows. The inner folds are stratified for classification, shuffled, and use `random_state=0`. Logistic regression uses the `newton-cg` solver with `tol=1e-8`, which matches `lbfgs` at the same tolerance and runs faster.

PCA-8 reuses the PCA-30 fit because sklearn's default randomized SVD returns slightly different leading components when asked for 8 instead of 30. Reusing the fit makes PCA-8 exactly the first 8 columns of PCA-30.

Every reducer is fit on the training rows of its split only. Categorical columns are passed to TabPFN-4 as categorical features. TabPFN-4 runs through `tabpfn-client` 0.11.6 with `create_default_for_version("v4")` and `random_state=0`.

## Results
Mean +/- SD over 6 splits. All values are recomputed from the saved predictions by `scripts/verify_numbers.py`.

| Dataset | Metric | Drop columns | PCA-30 | PCA-8 | PLS-8 | PCA-30 + OOF |
|---|---|---:|---:|---:|---:|---:|
| Product Sentiment | log loss | 0.4574 +/- 0.0145 | 0.3581 +/- 0.0064 | 0.3892 +/- 0.0084 | 0.3733 +/- 0.0132 | **0.3572** +/- 0.0079 |
| Book Price | RMSE | 0.2913 +/- 0.0062 | 0.2046 +/- 0.0075 | 0.2191 +/- 0.0066 | 0.2161 +/- 0.0048 | **0.2039** +/- 0.0067 |
| CBIS-DDSM | log loss | 1.0487 +/- 0.0099 | 0.6863 +/- 0.0192 | 0.7856 +/- 0.0358 | 0.7403 +/- 0.0229 | **0.6817** +/- 0.0133 |

The bold value is the best of the five setups tested on that dataset.

| Dataset | Features, drop / PCA-30 / PCA-8 / PLS-8 | PCA-30 vs drop | PLS-8 vs drop | PLS-8 vs PCA-8 | PLS-8 beats PCA-8 |
|---|---|---:|---:|---:|---:|
| Product Sentiment | 1 / 31 / 9 / 9 | -21.7% | -18.4% | -4.1% | 5/6 splits |
| Book Price | 3 / 153 / 43 / 43 | -29.8% | -25.8% | -1.4% | 4/6 splits |
| CBIS-DDSM | 8 / 38 / 16 / 16 | -34.6% | -29.4% | -5.8% | 5/6 splits |

PCA-8 vs drop: -14.9% on Product Sentiment, -24.8% on Book Price, -25.1% on CBIS-DDSM. PLS-8 vs PCA-30: +4.2%, +5.6%, +7.9%.

## Add-on: PCA-30 plus supervised out-of-fold features
| Dataset | Features, PCA-30 / PCA-30 + OOF | PCA-30 + OOF vs PCA-30 | Paired difference +/- SD | PCA-30 + OOF beats PCA-30 |
|---|---|---:|---:|---:|
| Product Sentiment | 31 / 34 | -0.3% | -0.0009 +/- 0.0017 | 4/6 splits |
| Book Price | 153 / 158 | -0.3% | -0.0007 +/- 0.0019 | 5/6 splits |
| CBIS-DDSM | 38 / 41 | -0.7% | -0.0046 +/- 0.0072 | 3/6 splits |

PCA-30 + OOF has a lower mean error than PCA-30 on all three datasets. It wins 12 of 18 paired splits. The gains are small: on every dataset the mean paired difference is smaller than its SD across splits. On CBIS-DDSM it wins 3 of 6 splits, so the lower mean there comes from larger wins on the splits it wins.

![Comparison](results/comparison.png)

Per-split scores are in `results/fold_scores.csv`.

## Published MulTaBench results
The MulTaBench authors also published target-aware reductions of the frozen embeddings. One of them is LightTAR, described in [arXiv 2611.17600](https://arxiv.org/abs/2611.17600), and it ships in `multabench` 0.2.4. The table shows the published TabPFN-4 results from `multabench.load_published_results()` for the same three datasets and the same 6 splits. Frozen-S uses the same small frozen encoders as this entry.

| Dataset | Metric | Our PCA-30 | Our PCA-30 + OOF | Published TabPFN-4 Frozen-S | Published TabPFN-4 LightTAR |
|---|---|---:|---:|---:|---:|
| Product Sentiment | log loss | 0.3581 | 0.3572 | 0.3576 | 0.3472 |
| Book Price | RMSE | 0.2046 | 0.2039 | 0.2050 | 0.2015 |
| CBIS-DDSM | log loss | 0.6863 | 0.6817 | 0.6832 | 0.6402 |

Our PCA-30 matches the published Frozen-S means within 0.5%. Published TabPFN-4 LightTAR has a lower error than our PCA-30 on 17 of 18 splits. The one exception is Book Price fold 0. Published TabPFN-4 LightTAR also has a lower error than our PCA-30 + OOF on 18 of 18 splits. PCA-30 + OOF is 2.9% above published LightTAR on Product Sentiment, 1.2% on Book Price and 6.5% on CBIS-DDSM. So PCA-30 + OOF is the best of the five setups tested here, and the published LightTAR results are lower on every split.

## Ablation: supervision at the same feature count
PLS-8 and PCA-30 differ in two ways: PLS uses the training target, and PLS keeps fewer components. PCA-8 holds the feature count fixed, so PLS-8 against PCA-8 tests supervised versus unsupervised compression at equal dimensionality. The two methods also differ in their optimization objectives.

- **At equal feature count, supervision helps.** PLS-8 has a lower mean error than PCA-8 on all three datasets: -4.1% on Product Sentiment, -1.4% on Book Price, -5.8% on CBIS-DDSM. It wins 14 of 18 paired splits.
- **The margin is modest.** The paired PLS-8 minus PCA-8 difference is -0.0160 +/- 0.0084 (SD) on Product Sentiment, -0.0030 +/- 0.0044 on Book Price, and -0.0453 +/- 0.0366 on CBIS-DDSM.
- **In these runs, the gap from 8 to 30 components is larger than the PLS-8 gain over PCA-8.** PCA-8 is worse than PCA-30 by 8.7% on Product Sentiment, 7.1% on Book Price and 14.5% on CBIS-DDSM. Keeping 30 unsupervised components beats keeping 8 supervised ones on every dataset. Without PLS-30, this does not fully separate the compression method from the number of components.

## Why PLS-8 trails PCA-30
One offline check on the embeddings alone, no TabPFN credits (`results/diagnostics.csv`).

**A linear probe likes PLS-8. TabPFN prefers more components.** Probe trained on the embedding features only, mean over 6 splits, lower is better:

| Dataset | PCA-30 | PCA-8 | PLS-8 |
|---|---:|---:|---:|
| Product Sentiment | 0.7573 | 0.8397 | 0.7496 |
| Book Price | 0.2582 | 0.2855 | 0.2538 |
| CBIS-DDSM | 0.8735 | 0.9722 | 0.8767 |

For a linear model, PLS-8 is slightly better than PCA-30 on Product Sentiment and Book Price, and slightly worse on CBIS-DDSM. PLS-8 beats PCA-8 on the probe for all three datasets, which matches the TabPFN-4 ablation. Among the first four setups, TabPFN-4 ranks PCA-30 first on every dataset, so the extra components carry useful signal for it.


## Limitations
- **Ablation result.** The first comparison, PLS-8 against PCA-30, mixed supervision with feature count. The PCA-8 ablation separates them: at equal feature count PLS-8 is better on all three dataset means and on 14 of 18 splits, and the PCA-30 lead over PLS-8 comes from keeping more components. With 6 splits per dataset, the per-dataset margins are small, especially on Book Price. The splits are repeated cross-validation splits, so the 18 paired splits are not independent trials.
- **Three datasets.** One image dataset. Results on the full benchmark could differ.
- **Per-column reduction.** Book Price has 5 text columns, so PLS-8 and PCA-8 give it 40 components. A joint reduction over all columns was not tested.
- **Fixed counts.** 30 and 8 were chosen in advance. No tuning. A supervised reduction with 30 components was not tested. The PCA-30 + OOF add-on keeps 30 components and adds supervised features instead.
- **Add-on result.** PCA-30 + OOF was added after the first four setups, following a review suggestion. Its mean error is lower than PCA-30 on all three datasets, but the margins are 0.3% to 0.7%, and the paired differences vary more across splits than their means. It was run once with fixed settings for the linear models and the inner folds.
- **PLS is fitted on the rows TabPFN uses as context.** PLS learns its directions from the training rows of each split. TabPFN-4 later sees those same rows as its context, so the PLS features of the context rows can line up with the target more closely than the PLS features of test rows. The test rows are never used to fit PLS.
- **Repeated entities across splits.** The benchmark splits rows at random. On CBIS-DDSM, images of the same patient can land in both the training and the test rows of a split. On Book Price, the same book can appear in both. Gains measured on new patients or new books could be smaller than the gains reported here.
- **Published results.** The published TabPFN-4 LightTAR results have a lower error than our PCA-30 on 17 of 18 splits, and a lower error than our PCA-30 + OOF on 18 of 18 splits. This entry compares five setups of its own and does not rerun LightTAR.

## Reproduce
Tested with Python 3.12.16. Loading MulTaBench data and cached embeddings needs internet access on the first run.

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# Check every quoted number from the saved predictions (offline, no credits, no downloads)
.venv/bin/python scripts/verify_numbers.py

# Rebuild tables, diagnostics and chart (offline, no credits)
.venv/bin/python analyze.py

# Full rerun with hosted TabPFN-4 (90 calls: 54 for the first three setups, 18 for PCA-8, 18 for PCA-30 + OOF)
TABPFN_TOKEN=... .venv/bin/python -u run_experiments.py
```
Completed runs are cached in `results/preds/`, so a rerun only calls the API for missing runs.

**Credits.** `get_api_usage()` reads, out of 20,000,000:
- First run (54 calls): 18,935,661 used before (1,064,339 left), 19,583,661 after (416,339 left). 648,000 credits.
- PCA-8 ablation (18 calls): 19,583,661 used before (416,339 left), 19,799,661 after (200,339 left). 216,000 credits.
- PCA-30 + OOF add-on (18 calls): 66,225 used before (19,933,775 left), 282,225 after (19,717,775 left). 216,000 credits.

Each call used 12,000 credits.

## Files
- `data.py`: loads splits, cached embeddings and column types
- `features.py`: the five setups
- `run_experiments.py`: hosted TabPFN-4 runs with usage logging
- `analyze.py`: tables, diagnostics, chart
- `scripts/verify_numbers.py`: offline number check
- `results/`: `runs.jsonl`, `preds/`, `comparison.csv`, `comparison.md`, `fold_scores.csv`, `diagnostics.csv`, `comparison.png`, `usage_log.jsonl`

## License
MIT. See `LICENSE`.
