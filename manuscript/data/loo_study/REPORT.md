# Closed-form LOO selection in CS-LOO-RVFL (49 datasets, 10-fold CV, 100 hidden units)

## 1-2. Selection quality and cost (test G-mean; regret = oracle - method)

| method                                   |   gmean1 |   roc_auc |   regret_vs_oracle |   median_regret |   gain_vs_default |   select_time_s |
|:-----------------------------------------|---------:|----------:|-------------------:|----------------:|------------------:|----------------:|
| LOO selection                            |   0.8342 |    0.9106 |             0.0244 |          0.0172 |            0.0239 |          0.0582 |
| 3-fold CV selection                      |   0.8254 |    0.9093 |             0.0332 |          0.0198 |            0.0151 |          1.1129 |
| 10-fold CV selection                     |   0.8271 |    0.9142 |             0.0315 |          0.0184 |            0.0168 |          4.8822 |
| oracle fixed setting (per dataset)       |   0.8586 |    0.9155 |             0      |          0      |          nan      |        nan      |
| default fixed setting (lam=0.1, alpha=1) |   0.8103 |    0.891  |             0.0483 |        nan      |          nan      |        nan      |

LOO minus 3-fold CV selection: mean +0.0088, wins/ties/losses 26/3/20, Wilcoxon p = 0.2119

LOO minus 10-fold CV selection: mean +0.0070, wins/ties/losses 27/4/18, Wilcoxon p = 0.1745

## 3. Ensemble size (mean over datasets)

|   n |   gmean1 |   roc_auc_minority |   select_time |
|----:|---------:|-------------------:|--------------:|
|   1 |   0.8342 |             0.9106 |        0.0584 |
|   2 |   0.8406 |             0.9135 |        0.1168 |
|   3 |   0.8377 |             0.9126 |        0.1748 |
|   5 |   0.8409 |             0.9134 |        0.2925 |
|  10 |   0.8393 |             0.9131 |        0.5858 |
|  20 |   0.8369 |             0.9145 |        1.195  |