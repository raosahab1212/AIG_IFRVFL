# Results (34 datasets, 6800 successful outer tasks, 0 errors)

## Mean over datasets

| model                   |   accuracy |    auc |   f_measure |   gmean1 |   gmean2 |   pr_auc_minority |   roc_auc_minority |   fit_time |   tune_time |
|:------------------------|-----------:|-------:|------------:|---------:|---------:|------------------:|-------------------:|-----------:|------------:|
| AIG tuned - IF          |     0.8544 | 0.8217 |      0.5121 |   0.7934 |   0.5528 |            0.6267 |             0.8819 |     0.1574 |     10.3933 |
| AIG tuned - consistency |     0.8555 | 0.819  |      0.5089 |   0.7872 |   0.5494 |            0.6275 |             0.8819 |     0.1803 |      9.873  |
| AIG tuned + threshold   |     0.8476 | 0.824  |      0.5094 |   0.7954 |   0.5521 |            0.6283 |             0.8848 |     0.1814 |      7.9643 |
| AIG tuned - reliability |     0.8509 | 0.8189 |      0.5061 |   0.7899 |   0.5472 |            0.623  |             0.8813 |     0.1708 |     10.4481 |
| CW-RVFL                 |     0.8457 | 0.8141 |      0.505  |   0.7839 |   0.5468 |            0.6243 |             0.8789 |     0.0405 |      2.4275 |
| AIG tuned - bias        |     0.8507 | 0.817  |      0.5024 |   0.7869 |   0.5442 |            0.6221 |             0.88   |     0.1868 |      9.8086 |
| AIG-IFRVFL (tuned)      |     0.8507 | 0.817  |      0.5024 |   0.7869 |   0.5442 |            0.6221 |             0.88   |     0.1892 |      7.9455 |
| CatBoost                |     0.9314 | 0.7296 |      0.5162 |   0.5746 |   0.5263 |            0.6576 |             0.888  |     1.317  |    134.112  |
| SVM-RBF                 |     0.9264 | 0.7414 |      0.5255 |   0.6063 |   0.5336 |            0.6294 |             0.8536 |     0.1251 |      5.6341 |
| Extra Trees             |     0.9314 | 0.7128 |      0.4873 |   0.5317 |   0.4986 |            0.6724 |             0.8962 |     0.8672 |     91.3946 |
| GE-IFRVFL-CIL           |     0.8957 | 0.7817 |      0.5219 |   0.6983 |   0.5424 |            0.6124 |             0.8332 |     0.1284 |     37.5287 |
| LightGBM                |     0.9286 | 0.7271 |      0.5081 |   0.5704 |   0.5161 |            0.6457 |             0.8738 |     0.1232 |     22.3252 |
| RF                      |     0.9301 | 0.7081 |      0.4767 |   0.5243 |   0.4881 |            0.658  |             0.8846 |     1.28   |    128.905  |
| AdaBoost                |     0.9279 | 0.7244 |      0.4976 |   0.5614 |   0.5088 |            0.617  |             0.8588 |     0.931  |     86.0933 |
| XGBoost                 |     0.9266 | 0.7082 |      0.4761 |   0.5327 |   0.4859 |            0.6298 |             0.8761 |     0.565  |     82.2202 |
| RVFL                    |     0.9293 | 0.6863 |      0.4298 |   0.4743 |   0.4429 |            0.6237 |             0.8659 |     0.0416 |     34.997  |
| LR                      |     0.9223 | 0.6933 |      0.4449 |   0.501  |   0.4585 |            0.6296 |             0.8653 |     0.0152 |      0.6241 |
| IF-RVFL                 |     0.915  | 0.7158 |      0.4509 |   0.5341 |   0.4621 |            0.5753 |             0.8069 |     0.1251 |      4.0222 |
| AIG tuned - samples     |     0.6959 | 0.7583 |      0.3819 |   0.7276 |   0.45   |            0.5125 |             0.8282 |     0.1952 |      9.7799 |
| GB-RVFL                 |     0.8881 | 0.7203 |      0.449  |   0.59   |   0.4642 |            0.5473 |             0.8197 |     0.2939 |     40.1086 |

## Average ranks (lower = better)

| model                   |   Accuracy |   AUC |   F-measure |   G-mean1 |   G-mean2 |   Minority PR-AUC |   Minority ROC-AUC |   mean rank |
|:------------------------|-----------:|------:|------------:|----------:|----------:|------------------:|-------------------:|------------:|
| AIG tuned - IF          |      13.44 |  5.16 |        8.29 |      5.18 |      7.59 |              8.96 |               7.74 |        8.05 |
| AIG tuned - consistency |      12.99 |  5.29 |        8.44 |      5.31 |      7.63 |              9.16 |               8.24 |        8.15 |
| AIG tuned + threshold   |      13.84 |  5.35 |        9.12 |      5.66 |      8.01 |              9.49 |               8.74 |        8.6  |
| AIG tuned - reliability |      14.34 |  5.13 |        9.22 |      5.13 |      8.26 |              9.72 |               8.57 |        8.63 |
| CW-RVFL                 |      14.26 |  5.88 |        8.76 |      5.6  |      7.84 |              9.59 |               8.69 |        8.66 |
| AIG tuned - bias        |      14.25 |  5.26 |        9.35 |      5.25 |      7.84 |              9.54 |               9.41 |        8.7  |
| AIG-IFRVFL (tuned)      |      14.31 |  5.29 |        9.38 |      5.28 |      7.87 |              9.6  |               9.47 |        8.74 |
| CatBoost                |       5.35 | 12.25 |        8.44 |     12.57 |      9.41 |              7.53 |               7.84 |        9.06 |
| SVM-RBF                 |       7.07 | 11.25 |        7.25 |     11.51 |      9.16 |              9.43 |              11.31 |        9.57 |
| Extra Trees             |       4.76 | 13.84 |       10.68 |     14.31 |     11.16 |              6.54 |               6.37 |        9.67 |
| GE-IFRVFL-CIL           |      11.37 |  8.5  |        7.74 |      8.37 |      8.15 |             12.18 |              12.35 |        9.81 |
| LightGBM                |       7.01 | 13.01 |        8.85 |     12.81 |     10.29 |             10.21 |              10.15 |       10.33 |
| RF                      |       4.91 | 14.4  |       11.03 |     14.76 |     11.47 |              8    |               9.28 |       10.55 |
| AdaBoost                |       7.4  | 13.01 |       10.96 |     13.28 |     11.46 |             12.28 |              12.04 |       11.49 |
| XGBoost                 |       7.6  | 14.46 |       11.43 |     14.22 |     12.24 |             10.18 |              10.82 |       11.56 |
| RVFL                    |       5.29 | 15.18 |       13.91 |     16.03 |     14.09 |              9.87 |               9.31 |       11.95 |
| LR                      |       7.47 | 16.12 |       13.53 |     16.28 |     14.07 |              9.91 |               9.56 |       12.42 |
| IF-RVFL                 |       9.87 | 14.56 |       13.5  |     14.53 |     13.78 |             14.62 |              16.29 |       13.88 |
| AIG tuned - samples     |      19.97 | 11.32 |       16.09 |      9.65 |     14.68 |             16.68 |              16.79 |       15.03 |
| GB-RVFL                 |      14.49 | 14.72 |       14.03 |     14.26 |     15    |             16.53 |              17.03 |       15.15 |

## Friedman / Iman-Davenport / Nemenyi

|    | metric           |   N |   k |    chi2 |   p_chi2 |    F_ID |   p_ID |     CD | best                    |
|---:|:-----------------|----:|----:|--------:|---------:|--------:|-------:|-------:|:------------------------|
|  0 | Accuracy         |  34 |  20 | 353.542 |        0 | 39.8926 |      0 | 5.0849 | Extra Trees             |
|  1 | AUC              |  34 |  20 | 331.412 |        0 | 34.7648 |      0 | 5.0849 | AIG tuned - reliability |
|  2 | F-measure        |  34 |  20 | 116.547 |        0 |  7.2642 |      0 | 5.0849 | SVM-RBF                 |
|  3 | G-mean1          |  34 |  20 | 345.648 |        0 | 37.9768 |      0 | 5.0849 | AIG tuned - reliability |
|  4 | G-mean2          |  34 |  20 | 134.902 |        0 |  8.7102 |      0 | 5.0849 | AIG tuned - IF          |
|  5 | Minority PR-AUC  |  34 |  20 | 136.855 |        0 |  8.8702 |      0 | 5.0849 | Extra Trees             |
|  6 | Minority ROC-AUC |  34 |  20 | 173.339 |        0 | 12.102  |      0 | 5.0849 | Extra Trees             |

## Wilcoxon: AIG-IFRVFL (tuned) vs each model, AUC (Holm)

| competitor              | removed / differs by                                                      |   mean_diff |   wins |   ties |   losses |      p |   p_holm | significant@0.05   |
|:------------------------|:--------------------------------------------------------------------------|------------:|-------:|-------:|---------:|-------:|---------:|:-------------------|
| GB-RVFL                 |                                                                           |      0.0967 |     34 |      0 |        0 | 0      |   0      | True               |
| LR                      |                                                                           |      0.1237 |     32 |      0 |        2 | 0      |   0      | True               |
| AIG tuned - samples     | RVFL trained on ball centres instead of samples                           |      0.0587 |     32 |      0 |        2 | 0      |   0      | True               |
| IF-RVFL                 |                                                                           |      0.1012 |     32 |      0 |        2 | 0      |   0      | True               |
| XGBoost                 |                                                                           |      0.1088 |     31 |      0 |        3 | 0      |   0      | True               |
| SVM-RBF                 |                                                                           |      0.0756 |     29 |      0 |        5 | 0      |   0      | True               |
| RVFL                    |                                                                           |      0.1307 |     30 |      1 |        3 | 0      |   0      | True               |
| AdaBoost                |                                                                           |      0.0926 |     29 |      0 |        5 | 0      |   0      | True               |
| RF                      |                                                                           |      0.1089 |     30 |      1 |        3 | 0      |   0      | True               |
| Extra Trees             |                                                                           |      0.1042 |     30 |      1 |        3 | 0      |   0      | True               |
| LightGBM                |                                                                           |      0.0899 |     29 |      1 |        4 | 0      |   0      | True               |
| CatBoost                |                                                                           |      0.0874 |     30 |      1 |        3 | 0      |   0.0001 | True               |
| GE-IFRVFL-CIL           |                                                                           |      0.0353 |     25 |      0 |        9 | 0.0003 |   0.0019 | True               |
| CW-RVFL                 |                                                                           |      0.0029 |     15 |      1 |       18 | 0.7324 |   1      | False              |
| AIG tuned - bias        | no output-layer intercept                                                 |     -0      |      0 |     33 |        1 | 0.7423 |   1      | False              |
| AIG tuned + threshold   | LOO G-mean threshold added to the search                                  |     -0.007  |     19 |      1 |       14 | 0.9455 |   1      | False              |
| AIG tuned - consistency | gamma = 0 (no label-consistency weight)                                   |     -0.002  |     18 |      2 |       14 | 0.9455 |   1      | False              |
| AIG tuned - reliability | beta = 0 (no IF reliability Q)                                            |     -0.0019 |     16 |      2 |       16 | 0.7583 |   1      | False              |
| AIG tuned - IF          | beta = gamma = 0 (no intuitionistic-fuzzy weighting; rarity weights only) |     -0.0047 |     16 |      2 |       16 | 0.374  |   1      | False              |

## Wilcoxon: AIG-IFRVFL (tuned) vs each model, G-mean1 (Holm)

| competitor              | removed / differs by                                                      |   mean_diff |   wins |   ties |   losses |      p |   p_holm | significant@0.05   |
|:------------------------|:--------------------------------------------------------------------------|------------:|-------:|-------:|---------:|-------:|---------:|:-------------------|
| GB-RVFL                 |                                                                           |      0.1969 |     34 |      0 |        0 | 0      |   0      | True               |
| LR                      |                                                                           |      0.2859 |     32 |      0 |        2 | 0      |   0      | True               |
| IF-RVFL                 |                                                                           |      0.2528 |     32 |      0 |        2 | 0      |   0      | True               |
| SVM-RBF                 |                                                                           |      0.1806 |     29 |      0 |        5 | 0      |   0      | True               |
| XGBoost                 |                                                                           |      0.2543 |     31 |      0 |        3 | 0      |   0      | True               |
| RVFL                    |                                                                           |      0.3126 |     31 |      1 |        2 | 0      |   0      | True               |
| AdaBoost                |                                                                           |      0.2255 |     29 |      0 |        5 | 0      |   0      | True               |
| RF                      |                                                                           |      0.2627 |     30 |      1 |        3 | 0      |   0      | True               |
| AIG tuned - samples     | RVFL trained on ball centres instead of samples                           |      0.0593 |     30 |      0 |        4 | 0      |   0      | True               |
| Extra Trees             |                                                                           |      0.2553 |     30 |      1 |        3 | 0      |   0      | True               |
| CatBoost                |                                                                           |      0.2124 |     30 |      1 |        3 | 0      |   0      | True               |
| LightGBM                |                                                                           |      0.2165 |     29 |      1 |        4 | 0      |   0      | True               |
| GE-IFRVFL-CIL           |                                                                           |      0.0886 |     25 |      0 |        9 | 0.0001 |   0.0009 | True               |
| CW-RVFL                 |                                                                           |      0.003  |     17 |      1 |       16 | 0.9455 |   1      | False              |
| AIG tuned - bias        | no output-layer intercept                                                 |     -0      |      0 |     33 |        1 | 0.7423 |   1      | False              |
| AIG tuned + threshold   | LOO G-mean threshold added to the search                                  |     -0.0085 |     20 |      1 |       13 | 0.6816 |   1      | False              |
| AIG tuned - consistency | gamma = 0 (no label-consistency weight)                                   |     -0.0003 |     17 |      2 |       15 | 0.7324 |   1      | False              |
| AIG tuned - reliability | beta = 0 (no IF reliability Q)                                            |     -0.003  |     16 |      1 |       17 | 0.5726 |   1      | False              |
| AIG tuned - IF          | beta = gamma = 0 (no intuitionistic-fuzzy weighting; rarity weights only) |     -0.0065 |     16 |      2 |       16 | 0.5843 |   1      | False              |

## Hyper-parameters selected for AIG-IFRVFL (tuned)

* `n_max`: {'50.0': 186, 'nan': 154}
* `lam`: {'100.0': 120, '10.0': 102, '1.0': 50, '0.01': 35, '0.1': 33}
* `hidden_units`: {'200': 148, '100': 108, '50': 84}
* `consistency`: {'0.0': 213, '1.0': 127}
* `beta`: {'1.0': 170, '0.0': 170}