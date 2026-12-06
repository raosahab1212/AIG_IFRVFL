# Novelty gate of CS-LOO-RVFL: **FAIL**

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