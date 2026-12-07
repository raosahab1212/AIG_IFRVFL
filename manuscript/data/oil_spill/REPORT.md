# Real-world study: oil spill detection in satellite radar images, 26 models

937 radar image patches, 49 features, 41 oil slicks (minority, positive class), IR 21.9. Outer folds: 50; tasks: 1300 successful, 0 failed. Same models, tuning, preprocessing and metrics as the main study.

## Summary

* CS-LOO-RVFL: mean G-mean 85.73% (rank 1 of 26 by mean; average per-fold rank 10.16), ROC-AUC 93.71%.
* G-mean: significantly better than 1 and significantly worse than 0 of 19 competitors (corrected resampled t-test, Holm, alpha = 0.05).
* BAcc: significantly better than 3 and significantly worse than 0 of 19 competitors (corrected resampled t-test, Holm, alpha = 0.05).
* ROC-AUC: significantly better than 0 and significantly worse than 0 of 19 competitors (corrected resampled t-test, Holm, alpha = 0.05).
* PR-AUC: significantly better than 0 and significantly worse than 0 of 19 competitors (corrected resampled t-test, Holm, alpha = 0.05).
* F-measure: significantly better than 0 and significantly worse than 0 of 19 competitors (corrected resampled t-test, Holm, alpha = 0.05).

## 5 x 10-fold CV: mean +- SD over the outer folds (%), sorted by mean G-mean

| model                   |   rank G-mean |   rank ROC-AUC | G-mean         | BAcc           | ROC-AUC        | PR-AUC         | F-measure      | MCC            | Recall        | Specificity   |   time (s) |
|:------------------------|--------------:|---------------:|:---------------|:---------------|:---------------|:---------------|:---------------|:---------------|:--------------|:--------------|-----------:|
| CS-LOO-RVFL             |         10.16 |          11.9  | 85.73 +- 9.33  | 86.28 +- 8.75  | 93.71 +- 5.5   | 61.13 +- 19.28 | 40.22 +- 10.53 | 43.27 +- 11.5  | 84.0 +- 17.23 | 88.57 +- 4.46 |        6.3 |
| CS-LOO - class cost     |         10.62 |          10.01 | 85.53 +- 9.37  | 86.13 +- 8.71  | 94.38 +- 5.37  | 66.62 +- 19.23 | 37.72 +- 9.46  | 41.28 +- 10.7  | 85.0 +- 17.67 | 87.25 +- 4.5  |        3.5 |
| CS-LOO + granular IF    |         10.65 |          11.49 | 85.15 +- 10.93 | 85.87 +- 9.8   | 93.93 +- 5.35  | 63.08 +- 19.88 | 39.11 +- 11.04 | 42.22 +- 12.46 | 83.6 +- 19.19 | 88.15 +- 4.36 |      211.3 |
| CS-LOO - cost selection |         11.38 |          11.07 | 85.07 +- 10.65 | 85.87 +- 9.33  | 93.78 +- 5.47  | 61.31 +- 19.86 | 38.42 +- 9.74  | 41.71 +- 11.14 | 83.7 +- 19.35 | 88.04 +- 4.2  |        3.2 |
| CS-LOO - ensemble       |         10.51 |          13.09 | 84.7 +- 10.77  | 85.58 +- 9.5   | 93.39 +- 5.79  | 58.94 +- 19.67 | 39.2 +- 11.44  | 42.23 +- 12.27 | 83.1 +- 19.74 | 88.06 +- 5.57 |        1.5 |
| CS-LOO - LOO selection  |         11.16 |          11.59 | 84.34 +- 11.31 | 85.16 +- 10.12 | 93.27 +- 6.26  | 59.81 +- 21.87 | 38.2 +- 12.9   | 41.24 +- 13.92 | 82.9 +- 20.03 | 87.43 +- 5.36 |       13.2 |
| EasyEnsemble            |         13.37 |          14.3  | 84.2 +- 9.67   | 84.72 +- 9.29  | 92.85 +- 6.31  | 58.0 +- 21.68  | 33.02 +- 8.46  | 37.02 +- 10.52 | 85.1 +- 17.83 | 84.33 +- 4.03 |       21.8 |
| CS-LOO - threshold      |         10.83 |          12.67 | 83.31 +- 12.68 | 84.52 +- 10.61 | 93.18 +- 6.41  | 58.34 +- 20.81 | 41.93 +- 13.25 | 43.79 +- 14.52 | 78.6 +- 21.36 | 90.44 +- 4.12 |        5.6 |
| AIG-IFRVFL (GIF)        |         10.09 |          12.33 | 83.26 +- 13.19 | 84.56 +- 11.09 | 93.65 +- 5.58  | 62.09 +- 19.13 | 44.73 +- 13.56 | 46.01 +- 15.16 | 77.2 +- 21.65 | 91.92 +- 3.3  |        5.4 |
| AdaBoost (balanced)     |         12.34 |          15.49 | 83.11 +- 11.79 | 84.15 +- 10.15 | 91.87 +- 7.13  | 56.48 +- 21.43 | 38.88 +- 10.9  | 41.28 +- 12.45 | 79.3 +- 20.5  | 89.0 +- 4.41  |       39.9 |
| LR (balanced)           |         11.8  |          14.38 | 82.32 +- 12.4  | 83.53 +- 10.68 | 92.89 +- 5.84  | 55.38 +- 20.17 | 41.31 +- 12.79 | 42.88 +- 14.28 | 76.5 +- 21.0  | 90.56 +- 3.8  |        0.8 |
| Balanced RF             |         12.15 |          13.7  | 82.29 +- 12.45 | 83.42 +- 10.31 | 93.26 +- 5.09  | 59.12 +- 19.22 | 37.47 +- 10.91 | 39.77 +- 12.77 | 78.1 +- 20.58 | 88.73 +- 3.88 |       36.5 |
| CW-RVFL                 |         11.86 |          13.62 | 82.26 +- 13.57 | 83.74 +- 11.41 | 93.0 +- 6.42   | 56.87 +- 19.63 | 39.71 +- 14.63 | 41.85 +- 15.66 | 78.8 +- 23.57 | 88.68 +- 7.04 |        1.3 |
| RUSBoost                |         14.75 |          16.42 | 81.34 +- 11.96 | 82.36 +- 10.47 | 90.96 +- 8.36  | 55.44 +- 21.0  | 33.14 +- 9.49  | 35.95 +- 11.83 | 78.7 +- 21.14 | 86.02 +- 4.37 |        9.4 |
| SMOTE-SVM               |         11.94 |          14.42 | 81.16 +- 14.25 | 82.86 +- 11.8  | 92.52 +- 7.06  | 57.2 +- 19.26  | 42.74 +- 14.35 | 43.87 +- 15.84 | 74.3 +- 23.45 | 91.43 +- 4.5  |        4.1 |
| SVM-RBF (balanced)      |         13.08 |          16.81 | 80.36 +- 13.44 | 82.0 +- 11.05  | 91.28 +- 6.82  | 55.15 +- 19.77 | 40.55 +- 13.68 | 41.64 +- 15.06 | 73.2 +- 22.26 | 90.8 +- 4.14  |        1.9 |
| GE-IFRVFL-CIL           |         12.42 |          12.05 | 77.37 +- 18.37 | 81.1 +- 12.32  | 92.69 +- 7.09  | 64.95 +- 18.59 | 54.82 +- 17.11 | 54.36 +- 17.96 | 65.4 +- 25.17 | 96.81 +- 2.01 |        1.3 |
| CatBoost (balanced)     |         13.84 |          12.38 | 77.36 +- 17.73 | 80.82 +- 11.48 | 93.64 +- 5.52  | 64.53 +- 19.09 | 49.9 +- 16.03  | 49.79 +- 16.82 | 66.1 +- 23.78 | 95.54 +- 2.61 |      116.2 |
| XGBoost (balanced)      |         13.21 |          13.03 | 75.8 +- 19.61  | 80.13 +- 13.02 | 93.17 +- 6.11  | 64.63 +- 19.5  | 51.58 +- 16.72 | 51.86 +- 17.48 | 63.9 +- 27.24 | 96.36 +- 2.53 |       12.8 |
| Extra Trees (balanced)  |         15.57 |           8.32 | 72.6 +- 20.25  | 78.0 +- 11.61  | 94.87 +- 4.87  | 67.31 +- 21.02 | 56.51 +- 19.56 | 55.9 +- 20.05  | 57.9 +- 23.52 | 98.1 +- 1.32  |       27.8 |
| LightGBM (balanced)     |         15.74 |          17.36 | 69.94 +- 23.32 | 76.68 +- 13.12 | 89.84 +- 9.53  | 58.47 +- 21.07 | 52.46 +- 20.96 | 51.68 +- 21.89 | 55.6 +- 26.62 | 97.77 +- 1.44 |       12.2 |
| GB-RVFL                 |         15.22 |          19.13 | 68.99 +- 26.82 | 75.68 +- 14.91 | 84.98 +- 13.36 | 45.31 +- 25.07 | 38.27 +- 23.1  | 38.1 +- 24.27  | 60.8 +- 29.58 | 90.56 +- 9.89 |        1.9 |
| SMOTE-LightGBM          |         15.99 |          12.24 | 67.69 +- 24.7  | 75.4 +- 14.86  | 92.59 +- 7.28  | 61.42 +- 22.89 | 49.98 +- 22.89 | 49.93 +- 23.62 | 53.1 +- 29.95 | 97.7 +- 1.68  |       20.1 |
| RVFL                    |         19.88 |          12.4  | 59.15 +- 27.12 | 70.97 +- 12.14 | 92.0 +- 8.36   | 66.73 +- 21.34 | 51.92 +- 26.0  | 53.87 +- 26.21 | 42.4 +- 24.27 | 99.53 +- 0.6  |        1   |
| RF (balanced)           |         20.46 |          13.11 | 58.58 +- 25.82 | 70.1 +- 12.31  | 93.38 +- 5.58  | 62.34 +- 19.17 | 46.83 +- 23.61 | 47.73 +- 24.45 | 41.4 +- 24.79 | 98.79 +- 1.21 |       56   |
| IF-RVFL                 |         21.98 |          17.69 | 54.34 +- 25.22 | 67.69 +- 10.76 | 89.17 +- 9.92  | 59.67 +- 18.76 | 45.23 +- 24.46 | 47.27 +- 25.36 | 36.0 +- 21.55 | 99.38 +- 0.93 |        1.1 |

### CS-LOO-RVFL vs the 19 competitors


G-mean: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                  |   mean_diff |   wins |   ties |   losses |    t |   p_holm |   p_wilcoxon_holm |
|:-----------------------|------------:|-------:|-------:|---------:|-----:|---------:|------------------:|
| EasyEnsemble           |        1.52 |     34 |      4 |       12 | 0.51 |   1      |            0.1386 |
| AIG-IFRVFL (GIF)       |        2.47 |     21 |      2 |       27 | 0.77 |   1      |            0.4457 |
| AdaBoost (balanced)    |        2.62 |     29 |      5 |       16 | 0.79 |   1      |            0.178  |
| LR (balanced)          |        3.4  |     21 |      2 |       27 | 1.13 |   1      |            0.3409 |
| Balanced RF            |        3.44 |     30 |      1 |       19 | 0.8  |   1      |            0.1957 |
| CW-RVFL                |        3.47 |     24 |      3 |       23 | 1.04 |   1      |            0.2494 |
| RUSBoost               |        4.39 |     38 |      1 |       11 | 1.3  |   1      |            0.0014 |
| SMOTE-SVM              |        4.56 |     26 |      3 |       21 | 1.26 |   1      |            0.178  |
| SVM-RBF (balanced)     |        5.37 |     25 |      7 |       18 | 1.4  |   1      |            0.178  |
| GE-IFRVFL-CIL          |        8.36 |     28 |      0 |       22 | 1.51 |   1      |            0.0027 |
| CatBoost (balanced)    |        8.37 |     31 |      2 |       17 | 1.57 |   1      |            0.0005 |
| XGBoost (balanced)     |        9.92 |     32 |      0 |       18 | 1.61 |   1      |            0.0008 |
| Extra Trees (balanced) |       13.13 |     37 |      0 |       13 | 2.06 |   0.6284 |            0      |
| LightGBM (balanced)    |       15.79 |     36 |      0 |       14 | 2.11 |   0.6037 |            0      |
| GB-RVFL                |       16.73 |     34 |      1 |       15 | 1.81 |   0.9847 |            0.0001 |
| SMOTE-LightGBM         |       18.04 |     34 |      1 |       15 | 2.14 |   0.5973 |            0.0001 |
| RVFL                   |       26.57 |     42 |      0 |        8 | 2.81 |   0.1199 |            0      |
| RF (balanced)          |       27.14 |     45 |      0 |        5 | 3.08 |   0.0611 |            0      |
| IF-RVFL                |       31.39 |     47 |      0 |        3 | 3.56 |   0.0159 |            0      |

BAcc: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                  |   mean_diff |   wins |   ties |   losses |    t |   p_holm |   p_wilcoxon_holm |
|:-----------------------|------------:|-------:|-------:|---------:|-----:|---------:|------------------:|
| EasyEnsemble           |        1.57 |     34 |      4 |       12 | 0.56 |   1      |            0.1479 |
| AIG-IFRVFL (GIF)       |        1.73 |     21 |      2 |       27 | 0.66 |   1      |            0.4961 |
| AdaBoost (balanced)    |        2.14 |     29 |      5 |       16 | 0.72 |   1      |            0.1988 |
| CW-RVFL                |        2.54 |     24 |      3 |       23 | 0.93 |   1      |            0.3638 |
| LR (balanced)          |        2.75 |     21 |      2 |       27 | 1.03 |   1      |            0.4295 |
| Balanced RF            |        2.87 |     30 |      1 |       19 | 0.81 |   1      |            0.239  |
| SMOTE-SVM              |        3.42 |     26 |      3 |       21 | 1.17 |   1      |            0.1988 |
| RUSBoost               |        3.92 |     38 |      1 |       11 | 1.33 |   1      |            0.0015 |
| SVM-RBF (balanced)     |        4.28 |     25 |      7 |       18 | 1.36 |   1      |            0.1988 |
| GE-IFRVFL-CIL          |        5.18 |     28 |      0 |       22 | 1.49 |   1      |            0.0072 |
| CatBoost (balanced)    |        5.47 |     31 |      2 |       17 | 1.68 |   1      |            0.0011 |
| XGBoost (balanced)     |        6.15 |     32 |      0 |       18 | 1.56 |   1      |            0.0041 |
| Extra Trees (balanced) |        8.28 |     37 |      0 |       13 | 2.23 |   0.452  |            0      |
| LightGBM (balanced)    |        9.6  |     36 |      0 |       14 | 2.29 |   0.4246 |            0      |
| GB-RVFL                |       10.6  |     34 |      1 |       15 | 2.1  |   0.5314 |            0.0001 |
| SMOTE-LightGBM         |       10.88 |     34 |      1 |       15 | 2.16 |   0.4983 |            0.0002 |
| RVFL                   |       15.32 |     42 |      0 |        8 | 3.23 |   0.0377 |            0      |
| RF (balanced)          |       16.19 |     45 |      0 |        5 | 3.63 |   0.0121 |            0      |
| IF-RVFL                |       18.6  |     47 |      0 |        3 | 4.36 |   0.0012 |            0      |

ROC-AUC: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                  |   mean_diff |   wins |   ties |   losses |     t |   p_holm |   p_wilcoxon_holm |
|:-----------------------|------------:|-------:|-------:|---------:|------:|---------:|------------------:|
| Extra Trees (balanced) |       -1.16 |     15 |      3 |       32 | -0.83 |        1 |            0.3184 |
| AIG-IFRVFL (GIF)       |        0.06 |     19 |      7 |       24 |  0.06 |        1 |            1      |
| CatBoost (balanced)    |        0.07 |     25 |      3 |       22 |  0.05 |        1 |            1      |
| RF (balanced)          |        0.33 |     24 |      1 |       25 |  0.2  |        1 |            1      |
| Balanced RF            |        0.45 |     29 |      2 |       19 |  0.26 |        1 |            1      |
| XGBoost (balanced)     |        0.54 |     24 |      7 |       19 |  0.32 |        1 |            1      |
| CW-RVFL                |        0.71 |     27 |      7 |       16 |  0.68 |        1 |            0.4931 |
| LR (balanced)          |        0.82 |     30 |      3 |       17 |  0.54 |        1 |            1      |
| EasyEnsemble           |        0.86 |     28 |      2 |       20 |  0.5  |        1 |            1      |
| GE-IFRVFL-CIL          |        1.02 |     24 |      2 |       24 |  0.51 |        1 |            1      |
| SMOTE-LightGBM         |        1.12 |     25 |      1 |       24 |  0.55 |        1 |            1      |
| SMOTE-SVM              |        1.19 |     30 |      4 |       16 |  0.77 |        1 |            0.5318 |
| RVFL                   |        1.71 |     22 |      3 |       25 |  0.75 |        1 |            1      |
| AdaBoost (balanced)    |        1.84 |     29 |      2 |       19 |  0.95 |        1 |            0.2799 |
| SVM-RBF (balanced)     |        2.42 |     33 |      2 |       15 |  1.76 |        1 |            0.0028 |
| RUSBoost               |        2.75 |     32 |      1 |       17 |  1.07 |        1 |            0.2466 |
| LightGBM (balanced)    |        3.87 |     37 |      1 |       12 |  1.46 |        1 |            0.0025 |
| IF-RVFL                |        4.54 |     35 |      2 |       13 |  1.48 |        1 |            0.0032 |
| GB-RVFL                |        8.73 |     37 |      3 |       10 |  1.97 |        1 |            0.0001 |

PR-AUC: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                  |   mean_diff |   wins |   ties |   losses |     t |   p_holm |   p_wilcoxon_holm |
|:-----------------------|------------:|-------:|-------:|---------:|------:|---------:|------------------:|
| Extra Trees (balanced) |       -6.19 |     17 |      0 |       33 | -1.38 |        1 |            0.0467 |
| RVFL                   |       -5.6  |     19 |      1 |       30 | -1.02 |        1 |            0.3348 |
| GE-IFRVFL-CIL          |       -3.83 |     20 |      1 |       29 | -0.91 |        1 |            0.4837 |
| XGBoost (balanced)     |       -3.51 |     16 |      1 |       33 | -0.65 |        1 |            0.4837 |
| CatBoost (balanced)    |       -3.4  |     19 |      1 |       30 | -0.66 |        1 |            0.5388 |
| RF (balanced)          |       -1.22 |     23 |      0 |       27 | -0.22 |        1 |            1      |
| AIG-IFRVFL (GIF)       |       -0.96 |     24 |      1 |       25 | -0.26 |        1 |            1      |
| SMOTE-LightGBM         |       -0.29 |     22 |      1 |       27 | -0.04 |        1 |            1      |
| IF-RVFL                |        1.46 |     31 |      0 |       19 |  0.26 |        1 |            1      |
| Balanced RF            |        2.01 |     28 |      0 |       22 |  0.36 |        1 |            1      |
| LightGBM (balanced)    |        2.66 |     31 |      0 |       19 |  0.49 |        1 |            1      |
| EasyEnsemble           |        3.13 |     29 |      0 |       21 |  0.56 |        1 |            0.8092 |
| SMOTE-SVM              |        3.93 |     32 |      1 |       17 |  0.93 |        1 |            0.3348 |
| CW-RVFL                |        4.26 |     31 |      3 |       16 |  1.21 |        1 |            0.1243 |
| AdaBoost (balanced)    |        4.64 |     32 |      0 |       18 |  0.94 |        1 |            0.2947 |
| RUSBoost               |        5.69 |     30 |      0 |       20 |  0.86 |        1 |            0.4837 |
| LR (balanced)          |        5.75 |     32 |      2 |       16 |  1.17 |        1 |            0.1022 |
| SVM-RBF (balanced)     |        5.98 |     35 |      0 |       15 |  1.17 |        1 |            0.098  |
| GB-RVFL                |       15.81 |     40 |      0 |       10 |  1.74 |        1 |            0.0012 |

F-measure: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                  |   mean_diff |   wins |   ties |   losses |     t |   p_holm |   p_wilcoxon_holm |
|:-----------------------|------------:|-------:|-------:|---------:|------:|---------:|------------------:|
| Extra Trees (balanced) |      -16.29 |      7 |      2 |       41 | -2.62 |   0.2084 |            0      |
| GE-IFRVFL-CIL          |      -14.6  |      5 |      2 |       43 | -2.8  |   0.1391 |            0      |
| LightGBM (balanced)    |      -12.24 |     14 |      2 |       34 | -1.73 |   1      |            0.0019 |
| RVFL                   |      -11.7  |     14 |      0 |       36 | -1.26 |   1      |            0.0403 |
| XGBoost (balanced)     |      -11.36 |     10 |      3 |       37 | -2.02 |   0.7363 |            0.0001 |
| SMOTE-LightGBM         |       -9.76 |     16 |      3 |       31 | -1.26 |   1      |            0.0307 |
| CatBoost (balanced)    |       -9.68 |      9 |      3 |       38 | -1.8  |   1      |            0.0012 |
| RF (balanced)          |       -6.61 |     18 |      2 |       30 | -0.81 |   1      |            0.4353 |
| IF-RVFL                |       -5.01 |     20 |      0 |       30 | -0.55 |   1      |            0.8856 |
| AIG-IFRVFL (GIF)       |       -4.51 |     17 |      2 |       31 | -1.21 |   1      |            0.0576 |
| SMOTE-SVM              |       -2.52 |     16 |      4 |       30 | -0.63 |   1      |            0.6582 |
| LR (balanced)          |       -1.09 |     18 |      2 |       30 | -0.34 |   1      |            1      |
| SVM-RBF (balanced)     |       -0.33 |     21 |      7 |       22 | -0.08 |   1      |            1      |
| CW-RVFL                |        0.51 |     22 |      3 |       25 |  0.14 |   1      |            1      |
| AdaBoost (balanced)    |        1.34 |     23 |      5 |       22 |  0.34 |   1      |            1      |
| GB-RVFL                |        1.95 |     23 |      2 |       25 |  0.25 |   1      |            1      |
| Balanced RF            |        2.75 |     31 |      2 |       17 |  0.69 |   1      |            0.7196 |
| RUSBoost               |        7.08 |     40 |      1 |        9 |  2.21 |   0.5347 |            0      |
| EasyEnsemble           |        7.2  |     38 |      4 |        8 |  2.21 |   0.5347 |            0      |

### CS-LOO-RVFL vs its 6 ablations (positive = the removed ingredient helps)


G-mean: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                   |   mean_diff |   wins |   ties |   losses |    t |   p_holm |   p_wilcoxon_holm |
|:------------------------|------------:|-------:|-------:|---------:|-----:|---------:|------------------:|
| CS-LOO - class cost     |        0.19 |     26 |      4 |       20 | 0.09 |        1 |            1      |
| CS-LOO + granular IF    |        0.58 |     24 |      9 |       17 | 0.27 |        1 |            1      |
| CS-LOO - cost selection |        0.66 |     29 |      7 |       14 | 0.3  |        1 |            0.3823 |
| CS-LOO - ensemble       |        1.02 |     23 |      7 |       20 | 0.47 |        1 |            1      |
| CS-LOO - LOO selection  |        1.39 |     23 |      4 |       23 | 0.54 |        1 |            1      |
| CS-LOO - threshold      |        2.42 |     16 |     11 |       23 | 0.92 |        1 |            1      |

BAcc: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                   |   mean_diff |   wins |   ties |   losses |    t |   p_holm |   p_wilcoxon_holm |
|:------------------------|------------:|-------:|-------:|---------:|-----:|---------:|------------------:|
| CS-LOO - class cost     |        0.16 |     26 |      4 |       20 | 0.08 |        1 |            1      |
| CS-LOO + granular IF    |        0.41 |     24 |      9 |       17 | 0.23 |        1 |            0.9688 |
| CS-LOO - cost selection |        0.42 |     29 |      7 |       14 | 0.22 |        1 |            0.557  |
| CS-LOO - ensemble       |        0.71 |     23 |      7 |       20 | 0.37 |        1 |            1      |
| CS-LOO - LOO selection  |        1.12 |     23 |      4 |       23 | 0.48 |        1 |            1      |
| CS-LOO - threshold      |        1.76 |     16 |     11 |       23 | 0.86 |        1 |            1      |

ROC-AUC: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                   |   mean_diff |   wins |   ties |   losses |     t |   p_holm |   p_wilcoxon_holm |
|:------------------------|------------:|-------:|-------:|---------:|------:|---------:|------------------:|
| CS-LOO - class cost     |       -0.67 |     20 |      4 |       26 | -0.54 |        1 |                 1 |
| CS-LOO + granular IF    |       -0.22 |     24 |      5 |       21 | -0.4  |        1 |                 1 |
| CS-LOO - cost selection |       -0.07 |     15 |     12 |       23 | -0.1  |        1 |                 1 |
| CS-LOO - ensemble       |        0.32 |     26 |      6 |       18 |  0.3  |        1 |                 1 |
| CS-LOO - LOO selection  |        0.44 |     20 |      4 |       26 |  0.35 |        1 |                 1 |
| CS-LOO - threshold      |        0.52 |     27 |      7 |       16 |  0.45 |        1 |                 1 |

PR-AUC: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                   |   mean_diff |   wins |   ties |   losses |     t |   p_holm |   p_wilcoxon_holm |
|:------------------------|------------:|-------:|-------:|---------:|------:|---------:|------------------:|
| CS-LOO - class cost     |       -5.49 |     16 |      2 |       32 | -1.19 |        1 |            0.0401 |
| CS-LOO + granular IF    |       -1.96 |     22 |      4 |       24 | -0.55 |        1 |            0.8781 |
| CS-LOO - cost selection |       -0.18 |     18 |      7 |       25 | -0.06 |        1 |            0.8781 |
| CS-LOO - LOO selection  |        1.31 |     27 |      3 |       20 |  0.28 |        1 |            0.8781 |
| CS-LOO - ensemble       |        2.18 |     27 |      3 |       20 |  0.59 |        1 |            0.8035 |
| CS-LOO - threshold      |        2.78 |     26 |      5 |       19 |  0.73 |        1 |            0.4889 |

F-measure: CS-LOO-RVFL minus model (points), folds won/tied/lost of 50, corrected resampled t-test (Holm); Wilcoxon over folds (Holm) is descriptive

| model                   |   mean_diff |   wins |   ties |   losses |     t |   p_holm |   p_wilcoxon_holm |
|:------------------------|------------:|-------:|-------:|---------:|------:|---------:|------------------:|
| CS-LOO - threshold      |       -1.71 |     13 |     11 |       26 | -0.57 |        1 |            0.4267 |
| CS-LOO - ensemble       |        1.02 |     24 |      7 |       19 |  0.35 |        1 |            0.4929 |
| CS-LOO + granular IF    |        1.11 |     23 |      9 |       18 |  0.56 |        1 |            0.4535 |
| CS-LOO - cost selection |        1.8  |     29 |      7 |       14 |  0.72 |        1 |            0.2091 |
| CS-LOO - LOO selection  |        2.02 |     27 |      4 |       19 |  0.55 |        1 |            0.4535 |
| CS-LOO - class cost     |        2.5  |     27 |      4 |       19 |  0.8  |        1 |            0.4535 |