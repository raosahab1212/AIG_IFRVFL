<!-- extracted from the merge job log of GitHub Actions run 47634495712 (branch claude/case-study, commit 38bf525) -->
# Results of CS-LOO-RVFL

CS-LOO-RVFL: cost-sensitive RVFL whose ridge constant, class-cost exponent and decision threshold are selected inside the model by the exact closed-form leave-one-out G-mean, averaged over five random hidden layers; no over- or under-sampling.  The earlier granular-ball model is reported as `AIG-IFRVFL (GIF)` and as the ablation `CS-LOO + granular IF`.

Metrics (minority class = positive): G-mean = sqrt(TPR x TNR); ROC-AUC and PR-AUC are threshold-free; BAcc = (1 + TPR - FPR) / 2 (the single-threshold 'AUC' of earlier drafts).


## Main study: 49 datasets, 5 x stratified 10-fold CV, 26 models, 63686 successful outer tasks, 14 failed

Failed tasks per model (excluded):

| model    |   failed tasks |
|:---------|---------------:|
| RUSBoost |             14 |
### Mean over datasets, % (average rank)

| model                   | G-mean1       | ROC-AUC       | BAcc          | F-measure     | Minority PR-AUC   |   Accuracy |   mean rank |
|:------------------------|:--------------|:--------------|:--------------|:--------------|:------------------|-----------:|------------:|
| CatBoost (balanced)     | 82.37 (9.3)   | 91.85 (7.29)  | 85.44 (8.4)   | 60.95 (7.05)  | 70.18 (8.58)      |      90.28 |        8.12 |
| Extra Trees (balanced)  | 77.29 (11.97) | 91.6 (7.87)   | 83.1 (11.46)  | 60.62 (7.64)  | 70.3 (7.74)       |      92.07 |        9.34 |
| CS-LOO-RVFL             | 83.68 (8.66)  | 91.31 (9.47)  | 85.83 (8.62)  | 58.69 (11.19) | 69.03 (9.78)      |      88.15 |        9.54 |
| CS-LOO + granular IF    | 83.55 (8.83)  | 91.35 (9.35)  | 85.79 (8.78)  | 58.42 (11.5)  | 68.95 (9.96)      |      87.99 |        9.68 |
| Balanced RF             | 82.29 (8.98)  | 91.31 (9.28)  | 84.86 (9.04)  | 55.48 (11.53) | 68.16 (11.27)     |      88.72 |       10.02 |
| CS-LOO - cost selection | 83.58 (9.28)  | 91.32 (9.27)  | 85.64 (9.28)  | 57.29 (13.44) | 69.18 (10.13)     |      87.47 |       10.28 |
| CS-LOO - threshold      | 83.21 (9.45)  | 91.13 (10.51) | 85.4 (9.81)   | 56.63 (11.67) | 68.17 (11.34)     |      87.94 |       10.56 |
| CS-LOO - class cost     | 83.47 (9.85)  | 91.19 (10.64) | 85.57 (9.95)  | 56.25 (13.48) | 68.89 (10.48)     |      87.32 |       10.88 |
| CS-LOO - LOO selection  | 83.76 (9.56)  | 91.14 (12.42) | 85.8 (9.95)   | 56.37 (14.31) | 68.4 (12.97)      |      87.13 |       11.84 |
| SVM-RBF (balanced)      | 82.86 (10.42) | 91.06 (12.62) | 85.32 (10.44) | 57.34 (13.4)  | 68.23 (12.71)     |      87.93 |       11.92 |
| CS-LOO - ensemble       | 82.9 (11.26)  | 91.09 (12.15) | 85.34 (11.17) | 57.49 (13.4)  | 68.37 (12.5)      |      87.82 |       12.1  |
| AIG-IFRVFL (GIF)        | 83.3 (11.04)  | 91.04 (13.5)  | 85.45 (11.2)  | 55.97 (14.0)  | 68.13 (13.99)     |      87.67 |       12.75 |
| SMOTE-SVM               | 82.64 (11.81) | 90.81 (14.02) | 85.07 (11.93) | 58.12 (12.71) | 68.34 (13.47)     |      87.92 |       12.79 |
| RF (balanced)           | 65.0 (17.66)  | 91.64 (9.58)  | 77.9 (17.13)  | 57.35 (10.67) | 70.11 (8.99)      |      94.12 |       12.81 |
| XGBoost (balanced)      | 74.96 (15.97) | 90.36 (13.67) | 81.63 (15.6)  | 58.42 (9.05)  | 67.74 (13.01)     |      91.72 |       13.46 |
| CW-RVFL                 | 82.73 (12.07) | 90.82 (13.89) | 84.99 (12.52) | 55.46 (14.94) | 67.48 (14.47)     |      87.26 |       13.58 |
| EasyEnsemble            | 82.32 (10.41) | 89.8 (13.26)  | 83.95 (11.76) | 49.67 (18.55) | 64.83 (14.4)      |      83.1  |       13.67 |
| LightGBM (balanced)     | 70.93 (18.04) | 89.69 (15.03) | 80.04 (17.53) | 58.65 (9.65)  | 68.18 (11.77)     |      93.11 |       14.4  |
| SMOTE-LightGBM          | 73.51 (18.4)  | 90.5 (14.64)  | 80.99 (17.91) | 60.4 (9.09)   | 68.72 (12.57)     |      93.03 |       14.52 |
| RUSBoost                | 81.48 (11.88) | 89.49 (15.88) | 83.91 (12.71) | 53.15 (16.41) | 63.63 (17.82)     |      86.25 |       14.94 |
| LR (balanced)           | 80.82 (13.58) | 88.72 (15.97) | 83.3 (13.81)  | 52.81 (17.13) | 63.96 (16.19)     |      85.68 |       15.34 |
| AdaBoost (balanced)     | 79.67 (14.19) | 88.5 (17.04)  | 82.76 (14.31) | 53.31 (15.32) | 61.36 (19.55)     |      85.83 |       16.08 |
| GE-IFRVFL-CIL           | 73.43 (18.63) | 86.73 (20.56) | 80.75 (18.59) | 55.05 (14.29) | 65.03 (18.58)     |      90.32 |       18.13 |
| RVFL                    | 51.7 (23.19)  | 89.59 (15.42) | 71.13 (22.88) | 47.7 (19.17)  | 67.29 (13.34)     |      94.4  |       18.8  |
| IF-RVFL                 | 57.34 (23.01) | 84.31 (23.5)  | 73.49 (22.79) | 49.29 (19.83) | 60.99 (21.52)     |      93.1  |       22.13 |
| GB-RVFL                 | 63.14 (23.57) | 84.04 (24.18) | 74.34 (23.45) | 45.99 (21.57) | 54.94 (23.88)     |      89.31 |       23.33 |

### Friedman / Iman-Davenport and Nemenyi critical difference

| metric          |   N |   k |   chi2 |           p |   F_ID |         p_ID |    CD | best                   |
|:----------------|----:|----:|-------:|------------:|-------:|-------------:|------:|:-----------------------|
| G-mean1         |  49 |  26 | 475.99 | 7.1819e-85  |  30.5  | 9.287e-110   | 5.683 | CS-LOO-RVFL            |
| ROC-AUC         |  49 |  26 | 400.69 | 2.24663e-69 |  23.33 | 1.18504e-85  | 5.683 | CatBoost (balanced)    |
| BAcc            |  49 |  26 | 447.43 | 5.62909e-79 |  27.62 | 2.57942e-100 | 5.683 | CatBoost (balanced)    |
| F-measure       |  49 |  26 | 290.78 | 4.2361e-47  |  14.94 | 1.25214e-54  | 5.683 | CatBoost (balanced)    |
| Minority PR-AUC |  49 |  26 | 341.76 | 2.27289e-57 |  18.57 | 1.88187e-68  | 5.683 | Extra Trees (balanced) |

### CS-LOO-RVFL vs the competing models (Wilcoxon signed-rank, Holm within the 19 competing models)

| competitor             | G-mean1                      | ROC-AUC                     | BAcc                        | F-measure                    | Minority PR-AUC             |
|:-----------------------|:-----------------------------|:----------------------------|:----------------------------|:-----------------------------|:----------------------------|
| AIG-IFRVFL (GIF)       | +0.38 (30/0/19) p=0.826      | +0.27 (34/3/12) p=0.0576    | +0.38 (33/0/16) p=0.32      | +2.72 (31/0/18) p=0.103      | +0.90 (38/3/8) p=0.00024*   |
| AdaBoost (balanced)    | +4.01 (35/0/14) p=0.0079*    | +2.81 (34/0/15) p=0.0188*   | +3.07 (33/0/16) p=0.0134*   | +5.38 (30/0/19) p=0.144      | +7.68 (40/0/9) p=4.79e-05*  |
| Balanced RF            | +1.38 (24/0/25) p=0.979      | +0.00 (23/1/25) p=1         | +0.97 (23/0/26) p=1         | +3.21 (24/0/25) p=1          | +0.88 (26/1/22) p=1         |
| CW-RVFL                | +0.95 (34/0/15) p=0.0139*    | +0.49 (37/2/10) p=0.00166*  | +0.84 (36/0/13) p=0.00462*  | +3.23 (34/1/14) p=0.0166*    | +1.55 (37/2/10) p=0.000212* |
| CatBoost (balanced)    | +1.30 (25/0/24) p=0.826      | -0.54 (19/1/29) p=0.849     | +0.39 (23/0/26) p=1         | -2.26 (15/0/34) p=0.316      | -1.14 (19/1/29) p=0.947     |
| EasyEnsemble           | +1.35 (25/0/24) p=0.979      | +1.51 (28/0/21) p=0.849     | +1.89 (30/0/19) p=0.495     | +9.03 (33/0/16) p=0.000628*  | +4.20 (32/0/17) p=0.263     |
| Extra Trees (balanced) | +6.38 (30/0/19) p=0.0517     | -0.29 (16/3/30) p=0.849     | +2.73 (29/0/20) p=0.215     | -1.92 (18/0/31) p=0.424      | -1.27 (15/4/30) p=0.497     |
| GB-RVFL                | +20.54 (49/0/0) p=6.75e-14*  | +7.27 (47/0/2) p=4.73e-13*  | +11.49 (47/0/2) p=6.75e-13* | +12.70 (41/0/8) p=1.86e-06*  | +14.09 (47/0/2) p=7.68e-10* |
| GE-IFRVFL-CIL          | +10.25 (41/0/8) p=1.89e-07*  | +4.58 (44/0/5) p=2.46e-08*  | +5.08 (42/0/7) p=7.12e-07*  | +3.64 (29/0/20) p=0.424      | +4.00 (42/0/7) p=9.46e-06*  |
| IF-RVFL                | +26.34 (46/0/3) p=2.7e-11*   | +7.00 (46/0/3) p=1.32e-11*  | +12.34 (45/0/4) p=1.43e-10* | +9.40 (37/0/12) p=0.000287*  | +8.04 (43/0/6) p=5.2e-08*   |
| LR (balanced)          | +2.86 (32/1/16) p=0.0342*    | +2.59 (39/0/10) p=0.000415* | +2.53 (34/1/14) p=0.015*    | +5.88 (32/1/16) p=0.00323*   | +5.08 (37/0/12) p=0.000146* |
| LightGBM (balanced)    | +12.75 (42/0/7) p=3.5e-07*   | +1.63 (32/1/16) p=0.175     | +5.79 (42/0/7) p=2e-06*     | +0.04 (20/0/29) p=1          | +0.85 (24/1/24) p=1         |
| RF (balanced)          | +18.68 (38/0/11) p=7.15e-06* | -0.32 (24/1/24) p=1         | +7.93 (38/0/11) p=1.24e-05* | +1.34 (23/0/26) p=1          | -1.08 (23/1/25) p=1         |
| RUSBoost               | +2.20 (33/0/16) p=0.119      | +1.82 (34/1/14) p=0.133     | +1.92 (33/0/16) p=0.0606    | +5.54 (35/0/14) p=0.0244*    | +5.40 (36/1/12) p=0.0115*   |
| RVFL                   | +31.97 (46/0/3) p=1.62e-11*  | +1.73 (39/1/9) p=0.000773*  | +14.70 (46/0/3) p=6.84e-11* | +10.99 (39/0/10) p=2.38e-05* | +1.74 (31/1/17) p=0.497     |
| SMOTE-LightGBM         | +10.17 (42/0/7) p=9.84e-08*  | +0.81 (33/0/16) p=0.259     | +4.84 (43/0/6) p=1.26e-06*  | -1.71 (18/0/31) p=0.7        | +0.31 (29/0/20) p=1         |
| SMOTE-SVM              | +1.04 (30/0/19) p=0.48       | +0.50 (33/1/15) p=0.095     | +0.76 (30/0/19) p=0.21      | +0.57 (27/0/22) p=1          | +0.69 (34/1/14) p=0.0896    |
| SVM-RBF (balanced)     | +0.82 (30/0/19) p=0.826      | +0.26 (32/1/16) p=0.44      | +0.51 (31/0/18) p=0.791     | +1.35 (30/0/19) p=0.56       | +0.80 (32/1/16) p=0.097     |
| XGBoost (balanced)     | +8.72 (42/0/7) p=2.32e-06*   | +0.96 (30/1/18) p=0.696     | +4.20 (40/1/8) p=6.55e-05*  | +0.28 (18/0/31) p=1          | +1.29 (28/1/20) p=1         |

### CS-LOO-RVFL vs the ablations (Wilcoxon signed-rank, Holm within the 6 ablations)

| competitor              | removed / changed                                                                     | G-mean1                    | ROC-AUC                    | BAcc                       | F-measure                   | Minority PR-AUC            |
|:------------------------|:--------------------------------------------------------------------------------------|:---------------------------|:---------------------------|:---------------------------|:----------------------------|:---------------------------|
| CS-LOO + granular IF    | granular-ball intuitionistic-fuzzy trust weights added (the earlier AIG-IFRVFL layer) | +0.13 (23/3/23) p=1        | -0.03 (25/3/21) p=1        | +0.04 (21/3/25) p=1        | +0.27 (23/3/23) p=0.561     | +0.08 (24/3/22) p=1        |
| CS-LOO - LOO selection  | lam, alpha and threshold tuned by the inner 3-fold random search instead of exact LOO | -0.08 (28/0/21) p=1        | +0.18 (38/1/10) p=0.00416* | +0.03 (30/0/19) p=1        | +2.32 (35/0/14) p=0.00034*  | +0.63 (38/1/10) p=0.00514* |
| CS-LOO - class cost     | no class cost (alpha = 0); imbalance handled by the LOO threshold only                | +0.20 (28/2/19) p=1        | +0.12 (27/2/20) p=1        | +0.26 (29/2/18) p=1        | +2.44 (31/2/16) p=0.0355*   | +0.14 (24/2/23) p=1        |
| CS-LOO - cost selection | class-cost exponent fixed at alpha = 1 (inverse class frequency)                      | +0.10 (26/1/22) p=1        | -0.01 (23/4/22) p=1        | +0.19 (24/1/24) p=1        | +1.40 (33/0/16) p=0.000877* | -0.15 (24/3/22) p=0.789    |
| CS-LOO - ensemble       | single network instead of the five-seed ensemble                                      | +0.77 (37/1/11) p=0.00248* | +0.23 (32/3/14) p=0.0104*  | +0.49 (36/1/12) p=0.00535* | +1.20 (38/1/10) p=0.000229* | +0.67 (33/3/13) p=0.00353* |
| CS-LOO - threshold      | argmax decision (LOO selects lam and alpha only)                                      | +0.47 (28/3/18) p=1        | +0.18 (24/4/21) p=0.791    | +0.43 (28/3/18) p=0.622    | +2.06 (26/3/20) p=0.0989    | +0.86 (22/4/23) p=0.278    |

Entries: mean difference in percentage points (wins/ties/losses over datasets), Holm-adjusted p; * = significant at 0.05.

### Stability over the repeats (G-mean)

|   repeat |   rank_of_proposed | best_model           |   proposed_gmean |
|---------:|-------------------:|:---------------------|-----------------:|
|        0 |              9.388 | CS-LOO + granular IF |           84.184 |
|        1 |              8.776 | CS-LOO-RVFL          |           83.516 |
|        2 |              9.582 | CatBoost (balanced)  |           83.551 |
|        3 |              8.571 | CS-LOO-RVFL          |           83.494 |
|        4 |              9.316 | CS-LOO + granular IF |           83.638 |

### Hidden-layer width selected for CS-LOO-RVFL by the inner CV

* `estimator__hidden_units`: {'50': 706, '500': 654, '200': 556, '100': 534}

## Label-noise study: 49 datasets, training labels flipped inside the training folds, clean test folds


### G-mean1, mean over datasets (%)

| model                  |   clean |   minority 5% |   minority 10% |   minority 20% |   random 5% |   random 10% |   random 20% |
|:-----------------------|--------:|--------------:|---------------:|---------------:|------------:|-------------:|-------------:|
| CS-LOO-RVFL            |   84.18 |         83.79 |          83.22 |          83.36 |       79.14 |        75.83 |        70.81 |
| CS-LOO - ensemble      |   83.19 |         83.1  |          82.62 |          82.36 |       78.46 |        75.6  |        70.44 |
| CS-LOO - LOO selection |   83.75 |         83.67 |          82.72 |          82.49 |       79.58 |        75.48 |        70.89 |
| CS-LOO + granular IF   |   84.01 |         83.47 |          84.07 |          83.12 |       79.48 |        76.84 |        71.02 |
| AIG-IFRVFL (GIF)       |   82.67 |         82.75 |          82.61 |          81.85 |       79.23 |        76.31 |        72.2  |
| RVFL                   |   51.85 |         49.62 |          46.93 |          40.3  |       51.16 |        51.66 |        52.92 |
| CW-RVFL                |   82.41 |         81.91 |          81.88 |          81.49 |       78.17 |        76.3  |        71.1  |
| GB-RVFL                |   63.66 |         62.57 |          59.52 |          57.11 |       61.78 |        57.65 |        58.94 |
| IF-RVFL                |   57.12 |         55.82 |          52.52 |          49.31 |       54.88 |        53.31 |        52.31 |
| GE-IFRVFL-CIL          |   73.81 |         72.46 |          72.35 |          70.73 |       72.78 |        69.83 |        66.35 |
| LightGBM (balanced)    |   70.79 |         69.23 |          67.64 |          66.33 |       74.26 |        70.59 |        67.08 |
| Balanced RF            |   82.02 |         82.16 |          81.8  |          80.78 |       78.71 |        77.04 |        72.95 |
| EasyEnsemble           |   82.66 |         81.91 |          81.94 |          81.88 |       76.85 |        74.42 |        70.54 |
| RUSBoost               |   81.56 |         81.54 |          80.53 |          79.97 |       76.19 |        72.78 |        68.11 |
| SMOTE-SVM              |   82.15 |         82.38 |          80.96 |          80.57 |       76.81 |        72.48 |        67.57 |

### ROC-AUC, mean over datasets (%)

| model                  |   clean |   minority 5% |   minority 10% |   minority 20% |   random 5% |   random 10% |   random 20% |
|:-----------------------|--------:|--------------:|---------------:|---------------:|------------:|-------------:|-------------:|
| CS-LOO-RVFL            |   91.31 |         91.17 |          91.19 |          91.16 |       88.65 |        86.66 |        83.35 |
| CS-LOO - ensemble      |   91.1  |         90.97 |          90.91 |          90.7  |       87.88 |        86.21 |        83.27 |
| CS-LOO - LOO selection |   91.04 |         90.95 |          90.75 |          90.66 |       88.25 |        86.12 |        83.09 |
| CS-LOO + granular IF   |   91.3  |         91.09 |          91.08 |          90.76 |       88.44 |        86.77 |        83.7  |
| AIG-IFRVFL (GIF)       |   90.76 |         90.65 |          90.76 |          90.3  |       87.78 |        85.81 |        82.53 |
| RVFL                   |   89.54 |         89.2  |          88.87 |          87.97 |       87.75 |        86.52 |        83.44 |
| CW-RVFL                |   90.49 |         90.58 |          90.57 |          90.3  |       87.27 |        85.98 |        81.79 |
| GB-RVFL                |   84.25 |         83.65 |          82.29 |          81.26 |       81.3  |        77.46 |        72.15 |
| IF-RVFL                |   84.02 |         83.68 |          81.85 |          81.79 |       82.65 |        82    |        74.87 |
| GE-IFRVFL-CIL          |   86.87 |         86.42 |          87.09 |          85.1  |       84.62 |        81.13 |        76.51 |
| LightGBM (balanced)    |   89.34 |         89.09 |          88.86 |          88.33 |       86.5  |        83.8  |        78.88 |
| Balanced RF            |   91.44 |         91.38 |          90.97 |          90.33 |       88.5  |        86.94 |        83.57 |
| EasyEnsemble           |   89.88 |         89.64 |          89.33 |          89.14 |       86.71 |        85.14 |        81.69 |
| RUSBoost               |   89.5  |         89.21 |          88.02 |          88.05 |       84.74 |        81.68 |        77.97 |
| SMOTE-SVM              |   90.86 |         90.64 |          90.06 |          90.13 |       85.72 |        82.1  |        77.59 |

### Per condition (G-mean; Holm over all models of the condition)

| condition    |   rank_of_proposed | best                 |   sig_wins_vs_competitors |   sig_losses_vs_competitors |   n_competitors |
|:-------------|-------------------:|:---------------------|--------------------------:|----------------------------:|----------------:|
| clean        |               5.16 | CS-LOO + granular IF |                         6 |                           0 |              11 |
| minority 5%  |               4.86 | CS-LOO-RVFL          |                         6 |                           0 |              11 |
| minority 10% |               4.94 | CS-LOO + granular IF |                         6 |                           0 |              11 |
| minority 20% |               4.74 | CS-LOO-RVFL          |                         8 |                           0 |              11 |
| random 5%    |               5.64 | CS-LOO + granular IF |                         5 |                           0 |              11 |
| random 10%   |               5.92 | Balanced RF          |                         6 |                           0 |              11 |
| random 20%   |               6.96 | Balanced RF          |                         3 |                           1 |              11 |

## Heart-failure mortality (UCI 519): mean +- SD over 10 folds, %

| model                  | G-mean1        | ROC-AUC        | BAcc           | F-measure      | Minority PR-AUC   |
|:-----------------------|:---------------|:---------------|:---------------|:---------------|:------------------|
| Extra Trees (balanced) | 82.29 +- 7.94  | 89.57 +- 7.34  | 82.92 +- 7.0   | 76.09 +- 9.48  | 83.85 +- 9.24     |
| RF (balanced)          | 81.86 +- 9.4   | 91.49 +- 5.04  | 82.63 +- 8.5   | 75.61 +- 11.62 | 85.05 +- 9.14     |
| RUSBoost               | 81.27 +- 8.48  | 89.73 +- 5.47  | 81.63 +- 8.1   | 74.17 +- 10.66 | 83.22 +- 7.6      |
| LightGBM (balanced)    | 81.21 +- 7.85  | 90.28 +- 4.65  | 81.67 +- 7.1   | 74.27 +- 9.56  | 84.32 +- 7.73     |
| Balanced RF            | 80.45 +- 7.79  | 90.61 +- 4.89  | 81.18 +- 7.1   | 72.98 +- 9.13  | 83.39 +- 9.38     |
| EasyEnsemble           | 80.35 +- 9.87  | 89.39 +- 6.71  | 81.19 +- 8.91  | 73.04 +- 11.76 | 84.08 +- 8.13     |
| XGBoost                | 79.83 +- 10.78 | 90.42 +- 6.31  | 80.99 +- 9.36  | 73.83 +- 13.12 | 84.47 +- 8.93     |
| CatBoost (balanced)    | 79.81 +- 8.7   | 90.72 +- 5.47  | 80.58 +- 7.97  | 73.16 +- 11.25 | 84.14 +- 8.02     |
| RF                     | 79.7 +- 9.45   | 91.05 +- 4.44  | 80.97 +- 7.83  | 73.54 +- 10.89 | 84.19 +- 7.92     |
| AdaBoost (balanced)    | 78.91 +- 9.11  | 88.56 +- 6.09  | 80.25 +- 7.58  | 72.03 +- 10.28 | 82.78 +- 7.13     |
| LightGBM               | 78.86 +- 8.72  | 90.13 +- 4.14  | 79.96 +- 7.78  | 72.69 +- 10.82 | 83.94 +- 7.43     |
| CatBoost               | 78.83 +- 7.1   | 90.96 +- 4.88  | 80.29 +- 5.29  | 73.13 +- 7.68  | 84.5 +- 7.95      |
| SMOTE-LightGBM         | 78.59 +- 7.27  | 90.09 +- 5.63  | 79.06 +- 6.82  | 71.1 +- 9.07   | 83.29 +- 8.38     |
| XGBoost (balanced)     | 78.45 +- 9.6   | 89.11 +- 6.45  | 79.68 +- 8.16  | 71.52 +- 11.33 | 81.24 +- 9.35     |
| AdaBoost               | 78.28 +- 11.2  | 88.69 +- 7.06  | 79.95 +- 8.85  | 72.44 +- 13.54 | 82.31 +- 8.02     |
| CS-LOO-RVFL            | 77.98 +- 8.76  | 85.62 +- 8.12  | 78.8 +- 8.1    | 70.48 +- 10.21 | 80.26 +- 8.39     |
| SVM-RBF (balanced)     | 77.9 +- 9.93   | 85.19 +- 8.04  | 78.71 +- 9.55  | 69.6 +- 11.3   | 79.33 +- 7.6      |
| Extra Trees            | 77.63 +- 8.92  | 90.94 +- 5.94  | 79.43 +- 7.15  | 71.85 +- 10.37 | 83.38 +- 10.18    |
| AIG-IFRVFL (GIF)       | 77.02 +- 11.46 | 84.03 +- 9.32  | 77.71 +- 10.86 | 68.47 +- 13.58 | 76.93 +- 9.98     |
| AIG-IFRVFL (tuned)     | 76.89 +- 9.56  | 85.41 +- 8.66  | 77.5 +- 9.26   | 68.12 +- 11.1  | 78.88 +- 9.43     |
| LR                     | 76.7 +- 8.9    | 86.64 +- 7.09  | 78.43 +- 7.26  | 70.38 +- 10.23 | 80.66 +- 7.28     |
| LR (balanced)          | 76.69 +- 9.45  | 86.08 +- 8.16  | 77.22 +- 9.34  | 68.18 +- 11.17 | 80.03 +- 9.22     |
| GB-RVFL                | 76.68 +- 6.29  | 84.61 +- 6.22  | 77.51 +- 5.47  | 69.08 +- 7.58  | 77.41 +- 6.3      |
| CW-RVFL                | 76.33 +- 12.54 | 84.86 +- 8.41  | 77.06 +- 12.15 | 68.09 +- 14.91 | 77.96 +- 8.48     |
| SVM-RBF                | 76.07 +- 12.08 | 84.98 +- 11.47 | 78.25 +- 9.32  | 69.06 +- 13.74 | 77.72 +- 13.02    |
| RVFL                   | 75.63 +- 12.41 | 86.04 +- 8.11  | 77.69 +- 10.18 | 68.86 +- 15.09 | 78.75 +- 9.07     |
| SMOTE-SVM              | 74.62 +- 9.74  | 85.12 +- 8.31  | 74.95 +- 9.63  | 65.44 +- 11.56 | 79.05 +- 9.3      |
| GE-IFRVFL-CIL          | 71.9 +- 9.51   | 82.87 +- 8.78  | 73.58 +- 8.55  | 63.68 +- 12.36 | 76.42 +- 9.39     |
| IF-RVFL                | 61.54 +- 13.9  | 78.29 +- 9.97  | 67.05 +- 9.83  | 51.66 +- 16.63 | 68.56 +- 11.16    |

## Case study: TYLCV virulence

The case-study section of this run used the misaligned ARFF labels and is discarded; see the corrected run 47664130579.

## Pre-registered novelty gate (reported as run; the full study was started after C3(a) failed, with the LOO claim restricted to 'equal accuracy at much lower cost')

### Novelty gate of CS-LOO-RVFL: **FAIL**

Repeat 0 of the outer 10-fold CV, 49 datasets, 26 models; LOO study on 49 datasets.  Criteria pre-registered in `novelty_gate.py`.

## C1 beats the recent RVFL methods (G-mean): PASS

* vs GB-RVFL: +20.53 pp, 48/0/1, p_Holm = 1.35e-13 -> PASS
* vs GE-IFRVFL-CIL: +10.37 pp, 41/1/7, p_Holm = 2.7e-05 -> PASS

## C2 state-of-the-art level without resampling: PASS

* best average G-mean rank: CS-LOO-RVFL (6.48); CS-LOO-RVFL: 6.48
* competitors significantly better on G-mean: none
* competitors significantly better on ROC-AUC: none

| competitor | G-mean | ROC-AUC |
|---|---|---|
| GB-RVFL | +20.53 pp, 48/0/1, p_Holm = 1.35e-13 | +7.06 pp, 46/0/3, p_Holm = 1.17e-10 |
| RVFL | +32.33 pp, 45/1/3, p_Holm = 6.21e-08 | +1.77 pp, 36/3/10, p_Holm = 0.00419 |
| IF-RVFL | +27.06 pp, 43/1/5, p_Holm = 2.29e-07 | +7.29 pp, 45/0/4, p_Holm = 8.31e-10 |
| SMOTE-LightGBM | +11.04 pp, 42/0/7, p_Holm = 3.38e-07 | +0.97 pp, 31/1/17, p_Holm = 0.42 |
| RF (balanced) | +18.87 pp, 38/0/11, p_Holm = 2.7e-05 | -0.37 pp, 22/2/25, p_Holm = 1 |
| GE-IFRVFL-CIL | +10.37 pp, 41/1/7, p_Holm = 2.7e-05 | +4.44 pp, 33/3/13, p_Holm = 0.00209 |
| LightGBM (balanced) | +13.40 pp, 37/1/11, p_Holm = 8.19e-05 | +1.97 pp, 31/1/17, p_Holm = 0.138 |
| XGBoost (balanced) | +8.99 pp, 35/1/13, p_Holm = 0.000478 | +0.92 pp, 28/1/20, p_Holm = 1 |
| LR (balanced) | +3.40 pp, 33/1/15, p_Holm = 0.019 | +2.58 pp, 36/1/12, p_Holm = 0.00265 |
| CW-RVFL | +1.78 pp, 34/2/13, p_Holm = 0.0404 | +0.82 pp, 34/6/9, p_Holm = 0.002 |
| AdaBoost (balanced) | +3.90 pp, 33/0/16, p_Holm = 0.0582 | +2.54 pp, 32/1/16, p_Holm = 0.21 |
| AIG-IFRVFL (GIF) | +1.52 pp, 33/2/14, p_Holm = 0.106 | +0.55 pp, 32/5/12, p_Holm = 0.0394 |
| SMOTE-SVM | +2.03 pp, 30/1/18, p_Holm = 0.14 | +0.45 pp, 31/2/16, p_Holm = 0.192 |
| RUSBoost | +2.76 pp, 33/0/16, p_Holm = 0.276 | +1.88 pp, 28/3/18, p_Holm = 0.734 |
| Extra Trees (balanced) | +6.38 pp, 25/1/23, p_Holm = 0.276 | -0.37 pp, 16/3/30, p_Holm = 1 |
| CatBoost (balanced) | +1.61 pp, 26/1/22, p_Holm = 0.371 | -0.45 pp, 19/2/28, p_Holm = 1 |
| EasyEnsemble | +1.52 pp, 29/0/20, p_Holm = 0.856 | +1.42 pp, 25/1/23, p_Holm = 1 |
| Balanced RF | +2.17 pp, 26/0/23, p_Holm = 0.856 | -0.13 pp, 22/2/25, p_Holm = 1 |
| SVM-RBF (balanced) | +1.08 pp, 24/2/23, p_Holm = 0.856 | +0.16 pp, 28/2/19, p_Holm = 1 |

## C3 the exact-LOO selection matters: FAIL

* (a) LOO vs 3-fold CV selection: +0.88 pp, wins/losses 26/20, p = 0.212 -> FAIL
* (b) LOO vs 10-fold CV selection: +0.70 pp, wins/losses 27/18, p = 0.174 -> PASS
* (c) speed-up over 10-fold CV selection: 83.9x -> PASS

## M mathematical claims verified numerically (unit tests): PASS


**The full study is not started.**  Failed: C3

## Closed-form LOO selection in CS-LOO-RVFL (49 datasets, 10-fold CV, 100 hidden units)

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
