| Dataset | Metric | Drop columns | PCA-30 per column | PCA-8 per column | PLS-8 per column | PCA-30 + OOF per column |
|---|---|---:|---:|---:|---:|---:|
| product_sentiment | log loss | 0.4574 +/- 0.0145 | 0.3581 +/- 0.0064 | 0.3892 +/- 0.0084 | 0.3733 +/- 0.0132 | 0.3572 +/- 0.0079 |
| book_price | RMSE | 0.2913 +/- 0.0062 | 0.2046 +/- 0.0075 | 0.2191 +/- 0.0066 | 0.2161 +/- 0.0048 | 0.2039 +/- 0.0067 |
| cbis_ddsm | log loss | 1.0487 +/- 0.0099 | 0.6863 +/- 0.0192 | 0.7856 +/- 0.0358 | 0.7403 +/- 0.0229 | 0.6817 +/- 0.0133 |

| Dataset | Features: drop / PCA-30 / PCA-8 / PLS-8 | PCA-30 vs drop | PCA-8 vs drop | PLS-8 vs drop | PLS-8 vs PCA-30 | PLS-8 vs PCA-8 | PLS-8 beats PCA-8 (splits) |
|---|---|---:|---:|---:|---:|---:|---:|
| product_sentiment | 1 / 31 / 9 / 9 | -21.7% | -14.9% | -18.4% | +4.2% | -4.1% | 5/6 |
| book_price | 3 / 153 / 43 / 43 | -29.8% | -24.8% | -25.8% | +5.6% | -1.4% | 4/6 |
| cbis_ddsm | 8 / 38 / 16 / 16 | -34.6% | -25.1% | -29.4% | +7.9% | -5.8% | 5/6 |

| Dataset | Features: PCA-30 / PCA-30 + OOF | PCA-30 + OOF vs drop | PCA-30 + OOF vs PCA-30 | Paired difference +/- SD | PCA-30 + OOF beats PCA-30 (splits) |
|---|---|---:|---:|---:|---:|
| product_sentiment | 31 / 34 | -21.9% | -0.3% | -0.0009 +/- 0.0017 | 4/6 |
| book_price | 153 / 158 | -30.0% | -0.3% | -0.0007 +/- 0.0019 | 5/6 |
| cbis_ddsm | 38 / 41 | -35.0% | -0.7% | -0.0046 +/- 0.0072 | 3/6 |

Published TabPFN-4 results from multabench.load_published_results(), same datasets and splits:

| Dataset | PCA-30 | PCA-30 + OOF | Published Frozen-S | Published LightTAR | PCA-30 + OOF lower than LightTAR (splits) |
|---|---:|---:|---:|---:|---:|
| product_sentiment | 0.3581 | 0.3572 | 0.3576 | 0.3472 | 0/6 |
| book_price | 0.2046 | 0.2039 | 0.2050 | 0.2015 | 0/6 |
| cbis_ddsm | 0.6863 | 0.6817 | 0.6832 | 0.6402 | 0/6 |

Splits beating drop columns (of 18): PCA-30 18, PCA-8 18, PLS-8 18, PCA-30 + OOF 18. PLS-8 beats PCA-8 on 14 of 18 paired splits. PCA-30 + OOF beats PCA-30 on 12 of 18 paired splits. PCA-30 + OOF is lower than published TabPFN-4 LightTAR on 0 of 18 splits.

Embedding-only linear probe (mean over 6 splits, lower is better):

| Dataset | PCA-30 | PCA-8 | PLS-8 |
|---|---:|---:|---:|
| product_sentiment | 0.7573 | 0.8397 | 0.7496 |
| book_price | 0.2582 | 0.2855 | 0.2538 |
| cbis_ddsm | 0.8735 | 0.9722 | 0.8767 |
