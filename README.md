# Door 24: Multimodal TabPFN, compressing text and image columns

**About 85% of the gain with 73% fewer embedding features.** Across three multimodal datasets, PLS-8 beats PCA-8 at the same eight-component budget on 14 of 18 splits. PCA-30 remains the best choice when the feature budget allows. Adding the text or image columns helps on all three datasets. I ran hosted TabPFN-4 on three MulTaBench datasets with one fixed recipe and four setups: drop the rich columns, add 30 PCA components per rich column, add 8 PCA components per rich column, or add 8 PLS components per rich column.

PLS-8 keeps 84.7% of the PCA-30 improvement on Product Sentiment, 86.7% on Book Price and 85.1% on CBIS-DDSM, measured as the share of the error reduction from dropping the columns to PCA-30. It uses 8 embedding components per rich column instead of 30, which is 73.3% fewer.

- Door: [Door 24, Multimodal TabPFN](https://platform.priorlabs.ai/advent/day/24)
- Benchmark: [MulTaBench](https://github.com/alanarazi7/MulTaBench) (package `multabench` 0.2.4), cached frozen embeddings

**Headline results** (mean over the 6 MulTaBench splits, lower is better):
- Product Sentiment, log loss: 0.4574 dropped, **0.3581 with PCA-30**, 0.3892 with PCA-8, 0.3733 with PLS-8.
- Book Price, RMSE: 0.2913 dropped, **0.2046 with PCA-30**, 0.2191 with PCA-8, 0.2161 with PLS-8.
- CBIS-DDSM, log loss: 1.0487 dropped, **0.6863 with PCA-30**, 0.7856 with PCA-8, 0.7403 with PLS-8.
- PCA-30, PCA-8 and PLS-8 each beat dropping the columns on 18 of 18 paired splits.
- PLS-8 beat PCA-30 on 0 of 18 splits. PLS-8 beat PCA-8, at the same feature count, on 14 of 18 splits, and on the mean of every dataset.

## The idea
TabPFN reads numbers and categories. A product description or a mammogram has to become a handful of numeric columns first. MulTaBench ships frozen embeddings for this: e5-small-v2 for text and DINOv3-small for images, 384 numbers per column. The benchmark default squeezes each embedding column to 30 PCA components. PCA keeps the directions with the most variance, and variance has no reason to line up with the target.

PLS (partial least squares) picks directions that covary with the training target. The hypothesis: 8 target-aware PLS components carry more useful signal than 30 variance-ranked PCA components, and fewer features leave more room under TabPFN's feature budget.

## Setup
| Dataset | Modality | Target | Rows | Metric | Rich columns | Tabular columns kept |
|---|---|---|---:|---|---|---|
| Product Sentiment | text | 4-class sentiment | 5,091 | log loss | Product_Description | Product_Type |
| Book Price | text | log-transformed price in USD | 4,989 | RMSE | Title, Author, Edition, Synopsis, Genre | Reviews, Ratings, BookCategory |
| CBIS-DDSM | image | 4-class BI-RADS breast density | 1,696 | log loss | image file path | 8 clinical and view columns |

Target definitions follow the [MulTaBench paper](https://arxiv.org/html/2605.10616v4). CBIS-DDSM predicts breast density, not cancer. Book Price uses log-transformed prices.

Splits are the benchmark's 6 per dataset (3 folds x 2 repeats, 67/33). Across the three datasets that is 18 paired splits. These are repeated cross-validation splits, so they share rows and are not independent trials. Metrics are the benchmark's `multabench.score`.

Four setups, same recipe on every dataset:
1. **Drop columns.** Tabular columns only.
2. **PCA-30 per column.** Each rich column: standardize, then 30 PCA components. This is the MulTaBench default.
3. **PCA-8 per column.** The first 8 components of the same PCA-30 fit. This is the ablation for PLS-8 at equal feature count.
4. **PLS-8 per column.** Each rich column: standardize, then 8 PLS components fitted on the training target. Classification targets are one-hot encoded.

PCA-8 reuses the PCA-30 fit because sklearn's default randomized SVD returns slightly different leading components when asked for 8 instead of 30. Reusing the fit makes PCA-8 exactly the first 8 columns of PCA-30.

Every reducer is fit on the training rows of its split only. Categorical columns are passed to TabPFN-4 as categorical features. TabPFN-4 runs through `tabpfn-client` 0.11.6 with `create_default_for_version("v4")` and `random_state=0`.

## Results
Mean +/- SD over 6 splits. All values are recomputed from the saved predictions by `scripts/verify_numbers.py`.

| Dataset | Metric | Drop columns | PCA-30 | PCA-8 | PLS-8 |
|---|---|---:|---:|---:|---:|
| Product Sentiment | log loss | 0.4574 +/- 0.0145 | **0.3581** +/- 0.0064 | 0.3892 +/- 0.0084 | 0.3733 +/- 0.0132 |
| Book Price | RMSE | 0.2913 +/- 0.0062 | **0.2046** +/- 0.0075 | 0.2191 +/- 0.0066 | 0.2161 +/- 0.0048 |
| CBIS-DDSM | log loss | 1.0487 +/- 0.0099 | **0.6863** +/- 0.0192 | 0.7856 +/- 0.0358 | 0.7403 +/- 0.0229 |

The bold value is the best setup on that dataset.

| Dataset | Features, drop / PCA-30 / PCA-8 / PLS-8 | PCA-30 vs drop | PLS-8 vs drop | PLS-8 vs PCA-8 | PLS-8 beats PCA-8 |
|---|---|---:|---:|---:|---:|
| Product Sentiment | 1 / 31 / 9 / 9 | -21.7% | -18.4% | -4.1% | 5/6 splits |
| Book Price | 3 / 153 / 43 / 43 | -29.8% | -25.8% | -1.4% | 4/6 splits |
| CBIS-DDSM | 8 / 38 / 16 / 16 | -34.6% | -29.4% | -5.8% | 5/6 splits |

PCA-8 vs drop: -14.9% on Product Sentiment, -24.8% on Book Price, -25.1% on CBIS-DDSM. PLS-8 vs PCA-30: +4.2%, +5.6%, +7.9%.

![Comparison](results/comparison.png)

Per-split scores are in `results/fold_scores.csv`.

## Ablation: supervision at the same feature count
PLS-8 and PCA-30 differ in two ways: PLS uses the training target, and PLS keeps fewer components. PCA-8 holds the feature count fixed, so PLS-8 against PCA-8 tests supervised versus unsupervised compression at equal dimensionality. The two methods also differ in their optimization objectives.

- **At equal feature count, supervision helps.** PLS-8 has a lower mean error than PCA-8 on all three datasets: -4.1% on Product Sentiment, -1.4% on Book Price, -5.8% on CBIS-DDSM. It wins 14 of 18 paired splits.
- **The margin is modest.** The paired PLS-8 minus PCA-8 difference is -0.0160 +/- 0.0084 (SD) on Product Sentiment, -0.0030 +/- 0.0044 on Book Price, and -0.0453 +/- 0.0366 on CBIS-DDSM.
- **In our experiments, feature count matters more.** PCA-8 is worse than PCA-30 by 8.7% on Product Sentiment, 7.1% on Book Price and 14.5% on CBIS-DDSM. Keeping 30 unsupervised components beats keeping 8 supervised ones on every dataset. Without PLS-30, this does not fully separate the compression method from the number of components.

## Why PLS-8 trails PCA-30
Two offline checks on the embeddings alone, no TabPFN credits (`results/diagnostics.csv`).

**1. A linear probe likes PLS-8. TabPFN prefers more components.** Probe trained on the embedding features only, mean over 6 splits, lower is better:

| Dataset | Raw 384 per column | PCA-30 | PCA-8 | PLS-8 |
|---|---:|---:|---:|---:|
| Product Sentiment | 1.2647 | 0.7573 | 0.8397 | 0.7496 |
| Book Price | 0.3342 | 0.2582 | 0.2855 | 0.2538 |
| CBIS-DDSM | 1.9851 | 0.8735 | 0.9722 | 0.8767 |

For a linear model, PLS-8 is slightly better than PCA-30 on Product Sentiment and Book Price, and slightly worse on CBIS-DDSM. PLS-8 beats PCA-8 on the probe for all three datasets, which matches the TabPFN-4 ablation. TabPFN-4 still ranks PCA-30 first on every dataset, so the extra components carry useful signal for it.

**2. Target signal is spread across the PCA spectrum.** Share of linear target signal by PCA direction, measured on training rows. For regression, the signal of a PCA direction is its squared correlation with the target. For classification, it is the share of that direction's variance explained by the class. The shares add these values over the directions in each band and over the rich columns, then divide by the total.

| Dataset | PCA 1-8 | PCA 9-30 | PCA 31+ |
|---|---:|---:|---:|
| Product Sentiment | 22.8% | 24.6% | 52.7% |
| Book Price | 25.8% | 16.6% | 57.6% |
| CBIS-DDSM | 27.8% | 12.8% | 59.3% |

The leading PCA directions hold only about a quarter of the signal. Much of it sits past component 30. PCA-30 and PCA-8 drop those directions. PLS is not limited to the leading PCA directions: on average, 13.6% of the PLS-8 variance on Product Sentiment, 18.9% on Book Price and 12.0% on CBIS-DDSM lies outside the first 30 principal components.

## Limitations
- **Ablation result.** The first comparison, PLS-8 against PCA-30, mixed supervision with feature count. The PCA-8 ablation separates them: at equal feature count PLS-8 is better on all three dataset means and on 14 of 18 splits, and the PCA-30 lead over PLS-8 comes from keeping more components. With 6 splits per dataset, the per-dataset margins are small, especially on Book Price. The splits are repeated cross-validation splits, so the 18 paired splits are not independent trials.
- **Three datasets.** One image dataset. Results on the full benchmark could differ.
- **Per-column reduction.** Book Price has 5 text columns, so PLS-8 and PCA-8 give it 40 components. A joint reduction over all columns was not tested.
- **Fixed counts.** 30 and 8 were chosen in advance. No tuning. A supervised reduction with 30 components was not tested.

## Reproduce
Tested with Python 3.12.16. Loading MulTaBench data and cached embeddings needs internet access on the first run.

```bash
uv venv --python 3.12 .venv
uv pip install -r requirements.txt

# Check every quoted number from the saved predictions (offline, no credits)
.venv/bin/python scripts/verify_numbers.py

# Rebuild tables, diagnostics and chart (offline, no credits)
.venv/bin/python analyze.py

# Full rerun with hosted TabPFN-4 (72 calls: 54 for the first three setups, 18 for PCA-8)
TABPFN_TOKEN=... .venv/bin/python -u run_experiments.py
```
Completed runs are cached in `results/preds/`, so a rerun only calls the API for missing runs.

**Credits.** 72 hosted TabPFN-4 calls, 864,000 credits in total.

## Files
- `data.py`: loads splits, cached embeddings and column types
- `features.py`: the four setups
- `run_experiments.py`: hosted TabPFN-4 runs with usage logging
- `analyze.py`: tables, diagnostics, chart
- `scripts/verify_numbers.py`: offline number check
- `results/`: `runs.jsonl`, `preds/`, `comparison.csv`, `comparison.md`, `fold_scores.csv`, `diagnostics.csv`, `comparison.png`, `usage_log.jsonl`
