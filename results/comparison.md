| Dataset | Metric | Drop columns | PCA-30 per column | PCA-8 per column | PLS-8 per column |
|---|---|---:|---:|---:|---:|
| product_sentiment | log loss | 0.4574 +/- 0.0145 | 0.3581 +/- 0.0064 | 0.3892 +/- 0.0084 | 0.3733 +/- 0.0132 |
| book_price | RMSE | 0.2913 +/- 0.0062 | 0.2046 +/- 0.0075 | 0.2191 +/- 0.0066 | 0.2161 +/- 0.0048 |
| cbis_ddsm | log loss | 1.0487 +/- 0.0099 | 0.6863 +/- 0.0192 | 0.7856 +/- 0.0358 | 0.7403 +/- 0.0229 |

| Dataset | Features: drop / PCA-30 / PCA-8 / PLS-8 | PCA-30 vs drop | PCA-8 vs drop | PLS-8 vs drop | PLS-8 vs PCA-30 | PLS-8 vs PCA-8 | PLS-8 beats PCA-8 (splits) |
|---|---|---:|---:|---:|---:|---:|---:|
| product_sentiment | 1 / 31 / 9 / 9 | -21.7% | -14.9% | -18.4% | +4.2% | -4.1% | 5/6 |
| book_price | 3 / 153 / 43 / 43 | -29.8% | -24.8% | -25.8% | +5.6% | -1.4% | 4/6 |
| cbis_ddsm | 8 / 38 / 16 / 16 | -34.6% | -25.1% | -29.4% | +7.9% | -5.8% | 5/6 |

Splits beating drop columns (of 18): PCA-30 18, PCA-8 18, PLS-8 18. PLS-8 beats PCA-8 on 14 of 18 paired splits.

Embedding-only linear probe (mean over 6 splits, lower is better):

| Dataset | Raw 384 per column | PCA-30 | PCA-8 | PLS-8 |
|---|---:|---:|---:|---:|
| product_sentiment | 1.2647 | 0.7573 | 0.8397 | 0.7496 |
| book_price | 0.3342 | 0.2582 | 0.2855 | 0.2538 |
| cbis_ddsm | 1.9851 | 0.8735 | 0.9722 | 0.8767 |

Share of linear target signal across PCA directions (training rows, mean over 6 splits):

| Dataset | PCA 1-8 | PCA 9-30 | PCA 31+ |
|---|---:|---:|---:|
| product_sentiment | 22.8% | 24.6% | 52.7% |
| book_price | 25.8% | 16.6% | 57.6% |
| cbis_ddsm | 27.8% | 12.8% | 59.3% |
