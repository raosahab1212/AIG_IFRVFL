# Results (49 datasets, 63686 successful outer tasks, 14 errors)

## Mean over datasets

| model                   |   accuracy |    auc |   f_measure |   gmean1 |   gmean2 |   pr_auc_minority |   roc_auc_minority |   fit_time |   tune_time |
|:------------------------|-----------:|-------:|------------:|---------:|---------:|------------------:|-------------------:|-----------:|------------:|
| CatBoost (balanced)     |     0.9028 | 0.8544 |      0.6095 |   0.8237 |   0.6383 |            0.7003 |             0.9181 |     0.2357 |     23.0287 |
| Extra Trees (balanced)  |     0.9207 | 0.831  |      0.6062 |   0.7729 |   0.6251 |            0.7016 |             0.9156 |     0.474  |     26.1445 |
| CS-LOO-RVFL             |     0.8815 | 0.8583 |      0.5869 |   0.8368 |   0.6239 |            0.6906 |             0.9128 |     0.8816 |      7.1197 |
| CS-LOO + granular IF    |     0.8799 | 0.8579 |      0.5842 |   0.8355 |   0.6215 |            0.6897 |             0.9131 |    10.4148 |    303.996  |
| Balanced RF             |     0.8872 | 0.8486 |      0.5548 |   0.8229 |   0.5916 |            0.6795 |             0.9124 |     0.7856 |     42.5335 |
| CS-LOO - threshold      |     0.8794 | 0.854  |      0.5663 |   0.8321 |   0.606  |            0.6822 |             0.911  |     0.8307 |      6.4693 |
| CS-LOO - cost selection |     0.8747 | 0.8564 |      0.5729 |   0.8358 |   0.6124 |            0.6905 |             0.9127 |     0.5403 |      4.2412 |
| RF (balanced)           |     0.9412 | 0.779  |      0.5735 |   0.65   |   0.5798 |            0.6996 |             0.9161 |     0.8551 |     42.1605 |
| CS-LOO - class cost     |     0.8732 | 0.8557 |      0.5625 |   0.8347 |   0.6038 |            0.6874 |             0.9114 |     0.5471 |      4.2488 |
| SVM-RBF (balanced)      |     0.8793 | 0.8532 |      0.5734 |   0.8286 |   0.6112 |            0.6819 |             0.9102 |     0.0852 |      6.1062 |
| XGBoost (balanced)      |     0.9172 | 0.8163 |      0.5842 |   0.7496 |   0.6028 |            0.676  |             0.903  |     0.0634 |      5.3972 |
| CS-LOO - ensemble       |     0.8782 | 0.8534 |      0.5749 |   0.829  |   0.6126 |            0.684  |             0.9105 |     0.1876 |      1.5233 |
| CS-LOO - LOO selection  |     0.8713 | 0.858  |      0.5637 |   0.8376 |   0.6059 |            0.6838 |             0.9111 |     0.6235 |     18.5932 |
| SMOTE-SVM               |     0.8792 | 0.8507 |      0.5812 |   0.8264 |   0.6171 |            0.6821 |             0.9077 |     0.2511 |     16.301  |
| SMOTE-LightGBM          |     0.9303 | 0.8099 |      0.604  |   0.7351 |   0.6156 |            0.686  |             0.9049 |     0.1308 |     10.0688 |
| LightGBM (balanced)     |     0.9311 | 0.8004 |      0.5865 |   0.7093 |   0.5973 |            0.6808 |             0.8968 |     0.0657 |      5.4893 |
| AIG-IFRVFL (GIF)        |     0.8767 | 0.8545 |      0.5597 |   0.833  |   0.6005 |            0.6797 |             0.9098 |     0.1704 |      6.7604 |
| CW-RVFL                 |     0.8726 | 0.8499 |      0.5546 |   0.8273 |   0.5957 |            0.6749 |             0.9078 |     0.0391 |      1.8009 |
| EasyEnsemble            |     0.831  | 0.8395 |      0.4967 |   0.8232 |   0.5489 |            0.6471 |             0.8973 |     2.1452 |     20.1384 |
| RUSBoost                |     0.8634 | 0.8402 |      0.534  |   0.8164 |   0.5756 |            0.6385 |             0.8956 |     0.453  |      9.8606 |
| LR (balanced)           |     0.8568 | 0.833  |      0.5281 |   0.8082 |   0.5692 |            0.637  |             0.8864 |     0.0118 |      0.4464 |
| AdaBoost (balanced)     |     0.8583 | 0.8276 |      0.5331 |   0.7967 |   0.5714 |            0.6123 |             0.8843 |     0.6435 |     23.1715 |
| RVFL                    |     0.944  | 0.7113 |      0.477  |   0.517  |   0.493  |            0.6715 |             0.8952 |     0.0401 |      1.3595 |
| GE-IFRVFL-CIL           |     0.9032 | 0.8075 |      0.5505 |   0.7343 |   0.5743 |            0.6493 |             0.8671 |     0.1081 |      3.3663 |
| IF-RVFL                 |     0.931  | 0.7349 |      0.4929 |   0.5734 |   0.5044 |            0.6086 |             0.8429 |     0.1047 |      3.1964 |
| GB-RVFL                 |     0.8931 | 0.7434 |      0.4599 |   0.6314 |   0.4808 |            0.5478 |             0.8395 |     0.2015 |      3.9629 |

## Average ranks (lower = better)

| model                   |   Accuracy |   BAcc |   F-measure |   G-mean1 |   G-mean2 |   Minority PR-AUC |   ROC-AUC |   mean rank |
|:------------------------|-----------:|-------:|------------:|----------:|----------:|------------------:|----------:|------------:|
| CatBoost (balanced)     |       8.93 |   8.4  |        7.05 |      9.3  |      7.48 |              8.58 |      7.29 |        8.15 |
| Extra Trees (balanced)  |       8.2  |  11.46 |        7.64 |     11.97 |      8.74 |              7.74 |      7.87 |        9.09 |
| CS-LOO-RVFL             |      13.22 |   8.62 |       11.19 |      8.66 |     10.32 |              9.78 |      9.47 |       10.18 |
| CS-LOO + granular IF    |      13.99 |   8.78 |       11.5  |      8.83 |     10.44 |              9.96 |      9.35 |       10.41 |
| Balanced RF             |      13.91 |   9.04 |       11.53 |      8.98 |     11.27 |             11.27 |      9.28 |       10.75 |
| CS-LOO - threshold      |      13.68 |   9.81 |       11.67 |      9.45 |     11.18 |             11.34 |     10.51 |       11.09 |
| CS-LOO - cost selection |      15.84 |   9.28 |       13.44 |      9.28 |     12.09 |             10.13 |      9.27 |       11.33 |
| RF (balanced)           |       5.6  |  17.13 |       10.67 |     17.66 |     12.3  |              8.99 |      9.58 |       11.71 |
| CS-LOO - class cost     |      16.01 |   9.95 |       13.48 |      9.85 |     12.13 |             10.48 |     10.64 |       11.79 |
| SVM-RBF (balanced)      |      15.43 |  10.44 |       13.4  |     10.42 |     12.46 |             12.71 |     12.62 |       12.5  |
| XGBoost (balanced)      |       9.05 |  15.6  |        9.05 |     15.97 |     11.46 |             13.01 |     13.67 |       12.55 |
| CS-LOO - ensemble       |      15.22 |  11.17 |       13.4  |     11.26 |     12.44 |             12.5  |     12.15 |       12.59 |
| CS-LOO - LOO selection  |      17.4  |   9.95 |       14.31 |      9.56 |     13.05 |             12.97 |     12.42 |       12.81 |
| SMOTE-SVM               |      14.82 |  11.93 |       12.71 |     11.81 |     12.18 |             13.47 |     14.02 |       12.99 |
| SMOTE-LightGBM          |       7.38 |  17.91 |        9.09 |     18.4  |     11.5  |             12.57 |     14.64 |       13.07 |
| LightGBM (balanced)     |       7.85 |  17.53 |        9.65 |     18.04 |     11.96 |             11.77 |     15.03 |       13.12 |
| AIG-IFRVFL (GIF)        |      16.51 |  11.2  |       14    |     11.04 |     13.22 |             13.99 |     13.5  |       13.35 |
| CW-RVFL                 |      17.01 |  12.52 |       14.94 |     12.07 |     14.24 |             14.47 |     13.89 |       14.16 |
| EasyEnsemble            |      21.65 |  11.76 |       18.55 |     10.41 |     16.69 |             14.4  |     13.26 |       15.24 |
| RUSBoost                |      18.67 |  12.71 |       16.41 |     11.88 |     15.65 |             17.82 |     15.88 |       15.57 |
| LR (balanced)           |      18.3  |  13.81 |       17.13 |     13.58 |     16.52 |             16.19 |     15.97 |       15.93 |
| AdaBoost (balanced)     |      17.37 |  14.31 |       15.32 |     14.19 |     14.97 |             19.55 |     17.04 |       16.11 |
| RVFL                    |       5.28 |  22.88 |       19.17 |     23.19 |     19.46 |             13.34 |     15.42 |       16.96 |
| GE-IFRVFL-CIL           |      13.45 |  18.59 |       14.29 |     18.63 |     15.65 |             18.58 |     20.56 |       17.11 |
| IF-RVFL                 |      10.09 |  22.79 |       19.83 |     23.01 |     20.87 |             21.52 |     23.5  |       20.23 |
| GB-RVFL                 |      16.14 |  23.45 |       21.57 |     23.57 |     22.71 |             23.88 |     24.18 |       22.22 |

## Friedman / Iman-Davenport / Nemenyi

|    | metric          |   N |   k |    chi2 |   p_chi2 |    F_ID |   p_ID |     CD | best                   |
|---:|:----------------|----:|----:|--------:|---------:|--------:|-------:|-------:|:-----------------------|
|  0 | Accuracy        |  49 |  26 | 399.065 |        0 | 23.192  |      0 | 5.6827 | RVFL                   |
|  1 | BAcc            |  49 |  26 | 447.427 |        0 | 27.6199 |      0 | 5.6827 | CatBoost (balanced)    |
|  2 | F-measure       |  49 |  26 | 290.777 |        0 | 14.94   |      0 | 5.6827 | CatBoost (balanced)    |
|  3 | G-mean1         |  49 |  26 | 475.988 |        0 | 30.5034 |      0 | 5.6827 | CS-LOO-RVFL            |
|  4 | G-mean2         |  49 |  26 | 264.162 |        0 | 13.1966 |      0 | 5.6827 | CatBoost (balanced)    |
|  5 | Minority PR-AUC |  49 |  26 | 341.765 |        0 | 18.5734 |      0 | 5.6827 | Extra Trees (balanced) |
|  6 | ROC-AUC         |  49 |  26 | 400.688 |        0 | 23.3322 |      0 | 5.6827 | CatBoost (balanced)    |

## Wilcoxon: CS-LOO-RVFL vs each model, G-mean1 (Holm)

| competitor              | removed / differs by                                                                  |   mean_diff |   wins |   ties |   losses |      p |   p_holm | significant@0.05   |
|:------------------------|:--------------------------------------------------------------------------------------|------------:|-------:|-------:|---------:|-------:|---------:|:-------------------|
| GB-RVFL                 |                                                                                       |      0.2054 |     49 |      0 |        0 | 0      |   0      | True               |
| RVFL                    |                                                                                       |      0.3197 |     46 |      0 |        3 | 0      |   0      | True               |
| IF-RVFL                 |                                                                                       |      0.2634 |     46 |      0 |        3 | 0      |   0      | True               |
| SMOTE-LightGBM          |                                                                                       |      0.1017 |     42 |      0 |        7 | 0      |   0      | True               |
| GE-IFRVFL-CIL           |                                                                                       |      0.1025 |     41 |      0 |        8 | 0      |   0      | True               |
| LightGBM (balanced)     |                                                                                       |      0.1275 |     42 |      0 |        7 | 0      |   0      | True               |
| XGBoost (balanced)      |                                                                                       |      0.0872 |     42 |      0 |        7 | 0      |   0      | True               |
| RF (balanced)           |                                                                                       |      0.1868 |     38 |      0 |       11 | 0      |   0      | True               |
| CS-LOO - ensemble       | single network instead of the five-seed ensemble                                      |      0.0077 |     37 |      1 |       11 | 0.0004 |   0.007  | True               |
| AdaBoost (balanced)     |                                                                                       |      0.0401 |     35 |      0 |       14 | 0.0007 |   0.0115 | True               |
| CW-RVFL                 |                                                                                       |      0.0095 |     34 |      0 |       15 | 0.0014 |   0.0209 | True               |
| LR (balanced)           |                                                                                       |      0.0286 |     32 |      1 |       16 | 0.0038 |   0.0531 | False              |
| Extra Trees (balanced)  |                                                                                       |      0.0638 |     30 |      0 |       19 | 0.0065 |   0.084  | False              |
| RUSBoost                |                                                                                       |      0.022  |     33 |      0 |       16 | 0.017  |   0.2036 | False              |
| SMOTE-SVM               |                                                                                       |      0.0104 |     30 |      0 |       19 | 0.0799 |   0.8793 | False              |
| CS-LOO + granular IF    | granular-ball intuitionistic-fuzzy trust weights added (the earlier AIG-IFRVFL layer) |      0.0013 |     23 |      3 |       23 | 0.9168 |   1      | False              |
| SVM-RBF (balanced)      |                                                                                       |      0.0082 |     30 |      0 |       19 | 0.1809 |   1      | False              |
| CS-LOO - class cost     | no class cost (alpha = 0); imbalance handled by the LOO threshold only                |      0.002  |     28 |      2 |       19 | 0.3868 |   1      | False              |
| CS-LOO - threshold      | argmax decision (LOO selects lam and alpha only)                                      |      0.0047 |     28 |      3 |       18 | 0.2083 |   1      | False              |
| CS-LOO - LOO selection  | lam, alpha and threshold tuned by the inner 3-fold random search instead of exact LOO |     -0.0008 |     28 |      0 |       21 | 0.9764 |   1      | False              |
| CS-LOO - cost selection | class-cost exponent fixed at alpha = 1 (inverse class frequency)                      |      0.001  |     26 |      1 |       22 | 0.5912 |   1      | False              |
| AIG-IFRVFL (GIF)        |                                                                                       |      0.0038 |     30 |      0 |       19 | 0.1651 |   1      | False              |
| EasyEnsemble            |                                                                                       |      0.0135 |     25 |      0 |       24 | 0.7524 |   1      | False              |
| CatBoost (balanced)     |                                                                                       |      0.013  |     25 |      0 |       24 | 0.2121 |   1      | False              |
| Balanced RF             |                                                                                       |      0.0138 |     24 |      0 |       25 | 0.4896 |   1      | False              |

## Wilcoxon: CS-LOO-RVFL vs each model, ROC-AUC (Holm)

| competitor              | removed / differs by                                                                  |   mean_diff |   wins |   ties |   losses |      p |   p_holm | significant@0.05   |
|:------------------------|:--------------------------------------------------------------------------------------|------------:|-------:|-------:|---------:|-------:|---------:|:-------------------|
| GB-RVFL                 |                                                                                       |      0.0727 |     47 |      0 |        2 | 0      |   0      | True               |
| IF-RVFL                 |                                                                                       |      0.07   |     46 |      0 |        3 | 0      |   0      | True               |
| GE-IFRVFL-CIL           |                                                                                       |      0.0458 |     44 |      0 |        5 | 0      |   0      | True               |
| LR (balanced)           |                                                                                       |      0.0259 |     39 |      0 |       10 | 0      |   0.0006 | True               |
| RVFL                    |                                                                                       |      0.0173 |     39 |      1 |        9 | 0.0001 |   0.0011 | True               |
| CW-RVFL                 |                                                                                       |      0.0049 |     37 |      2 |       10 | 0.0001 |   0.0024 | True               |
| CS-LOO - LOO selection  | lam, alpha and threshold tuned by the inner 3-fold random search instead of exact LOO |      0.0018 |     38 |      1 |       10 | 0.0007 |   0.0132 | True               |
| AdaBoost (balanced)     |                                                                                       |      0.0281 |     34 |      0 |       15 | 0.0014 |   0.0261 | True               |
| CS-LOO - ensemble       | single network instead of the five-seed ensemble                                      |      0.0023 |     32 |      3 |       14 | 0.0021 |   0.0353 | True               |
| AIG-IFRVFL (GIF)        |                                                                                       |      0.0027 |     34 |      3 |       12 | 0.0048 |   0.0768 | False              |
| SMOTE-SVM               |                                                                                       |      0.005  |     33 |      1 |       15 | 0.0086 |   0.1296 | False              |
| RUSBoost                |                                                                                       |      0.0182 |     34 |      1 |       14 | 0.0133 |   0.1856 | False              |
| LightGBM (balanced)     |                                                                                       |      0.0163 |     32 |      1 |       16 | 0.0194 |   0.2523 | False              |
| SMOTE-LightGBM          |                                                                                       |      0.0081 |     33 |      0 |       16 | 0.0324 |   0.3891 | False              |
| SVM-RBF (balanced)      |                                                                                       |      0.0026 |     32 |      1 |       16 | 0.0629 |   0.6915 | False              |
| CS-LOO - threshold      | argmax decision (LOO selects lam and alpha only)                                      |      0.0018 |     24 |      4 |       21 | 0.1977 |   1      | False              |
| Extra Trees (balanced)  |                                                                                       |     -0.0029 |     16 |      3 |       30 | 0.1942 |   1      | False              |
| RF (balanced)           |                                                                                       |     -0.0032 |     24 |      1 |       24 | 0.5573 |   1      | False              |
| CS-LOO + granular IF    | granular-ball intuitionistic-fuzzy trust weights added (the earlier AIG-IFRVFL layer) |     -0.0003 |     25 |      3 |       21 | 0.4647 |   1      | False              |
| CS-LOO - class cost     | no class cost (alpha = 0); imbalance handled by the LOO threshold only                |      0.0012 |     27 |      2 |       20 | 0.7578 |   1      | False              |
| CS-LOO - cost selection | class-cost exponent fixed at alpha = 1 (inverse class frequency)                      |     -0.0001 |     23 |      4 |       22 | 0.8853 |   1      | False              |
| CatBoost (balanced)     |                                                                                       |     -0.0054 |     19 |      1 |       29 | 0.1698 |   1      | False              |
| EasyEnsemble            |                                                                                       |      0.0151 |     28 |      0 |       21 | 0.2158 |   1      | False              |
| XGBoost (balanced)      |                                                                                       |      0.0096 |     30 |      1 |       18 | 0.116  |   1      | False              |
| Balanced RF             |                                                                                       |      0      |     23 |      1 |       25 | 0.6473 |   1      | False              |

## Wilcoxon: CS-LOO-RVFL vs each model, BAcc (Holm)

| competitor              | removed / differs by                                                                  |   mean_diff |   wins |   ties |   losses |      p |   p_holm | significant@0.05   |
|:------------------------|:--------------------------------------------------------------------------------------|------------:|-------:|-------:|---------:|-------:|---------:|:-------------------|
| GB-RVFL                 |                                                                                       |      0.1149 |     47 |      0 |        2 | 0      |   0      | True               |
| RVFL                    |                                                                                       |      0.147  |     46 |      0 |        3 | 0      |   0      | True               |
| IF-RVFL                 |                                                                                       |      0.1234 |     45 |      0 |        4 | 0      |   0      | True               |
| GE-IFRVFL-CIL           |                                                                                       |      0.0508 |     42 |      0 |        7 | 0      |   0      | True               |
| SMOTE-LightGBM          |                                                                                       |      0.0484 |     43 |      0 |        6 | 0      |   0      | True               |
| LightGBM (balanced)     |                                                                                       |      0.0579 |     42 |      0 |        7 | 0      |   0      | True               |
| RF (balanced)           |                                                                                       |      0.0793 |     38 |      0 |       11 | 0      |   0      | True               |
| XGBoost (balanced)      |                                                                                       |      0.042  |     40 |      1 |        8 | 0      |   0.0001 | True               |
| CW-RVFL                 |                                                                                       |      0.0084 |     36 |      0 |       13 | 0.0004 |   0.0071 | True               |
| CS-LOO - ensemble       | single network instead of the five-seed ensemble                                      |      0.0049 |     36 |      1 |       12 | 0.0009 |   0.0143 | True               |
| AdaBoost (balanced)     |                                                                                       |      0.0307 |     33 |      0 |       16 | 0.0013 |   0.0201 | True               |
| LR (balanced)           |                                                                                       |      0.0253 |     34 |      1 |       14 | 0.0017 |   0.0234 | True               |
| RUSBoost                |                                                                                       |      0.0192 |     33 |      0 |       16 | 0.0076 |   0.0985 | False              |
| SMOTE-SVM               |                                                                                       |      0.0076 |     30 |      0 |       19 | 0.03   |   0.36   | False              |
| Extra Trees (balanced)  |                                                                                       |      0.0273 |     29 |      0 |       20 | 0.0359 |   0.3949 | False              |
| AIG-IFRVFL (GIF)        |                                                                                       |      0.0038 |     33 |      0 |       16 | 0.0639 |   0.6393 | False              |
| SVM-RBF (balanced)      |                                                                                       |      0.0051 |     31 |      0 |       18 | 0.2636 |   1      | False              |
| CS-LOO - threshold      | argmax decision (LOO selects lam and alpha only)                                      |      0.0043 |     28 |      3 |       18 | 0.1243 |   1      | False              |
| CS-LOO + granular IF    | granular-ball intuitionistic-fuzzy trust weights added (the earlier AIG-IFRVFL layer) |      0.0004 |     21 |      3 |       25 | 0.7998 |   1      | False              |
| CS-LOO - LOO selection  | lam, alpha and threshold tuned by the inner 3-fold random search instead of exact LOO |      0.0003 |     30 |      0 |       19 | 0.4471 |   1      | False              |
| CS-LOO - cost selection | class-cost exponent fixed at alpha = 1 (inverse class frequency)                      |      0.0019 |     24 |      1 |       24 | 0.544  |   1      | False              |
| CS-LOO - class cost     | no class cost (alpha = 0); imbalance handled by the LOO threshold only                |      0.0026 |     29 |      2 |       18 | 0.2568 |   1      | False              |
| EasyEnsemble            |                                                                                       |      0.0189 |     30 |      0 |       19 | 0.1238 |   1      | False              |
| CatBoost (balanced)     |                                                                                       |      0.0039 |     23 |      0 |       26 | 0.6643 |   1      | False              |
| Balanced RF             |                                                                                       |      0.0097 |     23 |      0 |       26 | 0.6011 |   1      | False              |

## Wilcoxon: CS-LOO-RVFL vs each model, F-measure (Holm)

| competitor              | removed / differs by                                                                  |   mean_diff |   wins |   ties |   losses |      p |   p_holm | significant@0.05   |
|:------------------------|:--------------------------------------------------------------------------------------|------------:|-------:|-------:|---------:|-------:|---------:|:-------------------|
| GB-RVFL                 |                                                                                       |      0.127  |     41 |      0 |        8 | 0      |   0      | True               |
| RVFL                    |                                                                                       |      0.1099 |     39 |      0 |       10 | 0      |   0      | True               |
| IF-RVFL                 |                                                                                       |      0.094  |     37 |      0 |       12 | 0      |   0.0004 | True               |
| CS-LOO - ensemble       | single network instead of the five-seed ensemble                                      |      0.012  |     38 |      1 |       10 | 0      |   0.0008 | True               |
| EasyEnsemble            |                                                                                       |      0.0903 |     33 |      0 |       16 | 0      |   0.0008 | True               |
| CS-LOO - LOO selection  | lam, alpha and threshold tuned by the inner 3-fold random search instead of exact LOO |      0.0232 |     35 |      0 |       14 | 0.0001 |   0.0014 | True               |
| CS-LOO - cost selection | class-cost exponent fixed at alpha = 1 (inverse class frequency)                      |      0.014  |     33 |      0 |       16 | 0.0002 |   0.0041 | True               |
| LR (balanced)           |                                                                                       |      0.0588 |     32 |      1 |       16 | 0.0002 |   0.0041 | True               |
| CW-RVFL                 |                                                                                       |      0.0323 |     34 |      1 |       14 | 0.0012 |   0.0201 | True               |
| RUSBoost                |                                                                                       |      0.0554 |     35 |      0 |       14 | 0.0019 |   0.0301 | True               |
| AIG-IFRVFL (GIF)        |                                                                                       |      0.0272 |     31 |      0 |       18 | 0.0086 |   0.1288 | False              |
| CS-LOO - class cost     | no class cost (alpha = 0); imbalance handled by the LOO threshold only                |      0.0244 |     31 |      2 |       16 | 0.0118 |   0.1659 | False              |
| AdaBoost (balanced)     |                                                                                       |      0.0538 |     30 |      0 |       19 | 0.0131 |   0.1702 | False              |
| CatBoost (balanced)     |                                                                                       |     -0.0226 |     15 |      0 |       34 | 0.0316 |   0.3792 | False              |
| GE-IFRVFL-CIL           |                                                                                       |      0.0364 |     29 |      0 |       20 | 0.0471 |   0.5182 | False              |
| CS-LOO - threshold      | argmax decision (LOO selects lam and alpha only)                                      |      0.0206 |     26 |      3 |       20 | 0.0495 |   0.5182 | False              |
| Extra Trees (balanced)  |                                                                                       |     -0.0192 |     18 |      0 |       31 | 0.0506 |   0.5182 | False              |
| SVM-RBF (balanced)      |                                                                                       |      0.0135 |     30 |      0 |       19 | 0.0799 |   0.6395 | False              |
| SMOTE-LightGBM          |                                                                                       |     -0.0171 |     18 |      0 |       31 | 0.1166 |   0.8164 | False              |
| CS-LOO + granular IF    | granular-ball intuitionistic-fuzzy trust weights added (the earlier AIG-IFRVFL layer) |      0.0027 |     23 |      3 |       23 | 0.5606 |   1      | False              |
| RF (balanced)           |                                                                                       |      0.0134 |     23 |      0 |       26 | 0.9371 |   1      | False              |
| LightGBM (balanced)     |                                                                                       |      0.0004 |     20 |      0 |       29 | 0.2429 |   1      | False              |
| Balanced RF             |                                                                                       |      0.0321 |     24 |      0 |       25 | 0.3739 |   1      | False              |
| XGBoost (balanced)      |                                                                                       |      0.0028 |     18 |      0 |       31 | 0.3132 |   1      | False              |
| SMOTE-SVM               |                                                                                       |      0.0057 |     27 |      0 |       22 | 0.2899 |   1      | False              |

## Hyper-parameters selected for CS-LOO-RVFL

* `estimator__hidden_units`: {'50': 706, '500': 654, '200': 556, '100': 534}