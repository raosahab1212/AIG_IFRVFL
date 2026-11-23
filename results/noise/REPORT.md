# Label-noise robustness (34 datasets, 12240 successful outer tasks, 0 errors)

Training labels flipped inside each outer training fold before tuning; test folds clean. `random` = a random fraction `rate` of all training labels is flipped.

## Realised noise (mean per training fold)

|                  |   flipped_min |   flipped_maj |   noisy_frac |
|:-----------------|--------------:|--------------:|-------------:|
| ('clean', 0.0)   |         0     |         0     |         0    |
| ('random', 0.05) |         3.359 |        34.465 |         0.05 |
| ('random', 0.1)  |         6.676 |        68.665 |         0.1  |
| ('random', 0.2)  |        13.309 |       137.5   |         0.2  |


## Accuracy: mean over datasets

| model                   |   clean |   random 5% |   random 10% |   random 20% |
|:------------------------|--------:|------------:|-------------:|-------------:|
| AIG-IFRVFL (tuned)      |  0.8507 |      0.7668 |       0.7286 |       0.6765 |
| AIG tuned - IF          |  0.8544 |      0.7674 |       0.7244 |       0.6717 |
| AIG tuned - consistency |  0.8555 |      0.7682 |       0.7298 |       0.6744 |
| AIG tuned - reliability |  0.8509 |      0.7674 |       0.7284 |       0.6727 |
| RVFL                    |  0.9293 |      0.927  |       0.9245 |       0.9122 |
| CW-RVFL                 |  0.8457 |      0.7672 |       0.7278 |       0.6758 |
| GB-RVFL                 |  0.8881 |      0.882  |       0.8633 |       0.8018 |
| IF-RVFL                 |  0.915  |      0.9116 |       0.9029 |       0.8748 |
| GE-IFRVFL-CIL           |  0.8957 |      0.847  |       0.8096 |       0.7475 |

## AUC: mean over datasets

| model                   |   clean |   random 5% |   random 10% |   random 20% |
|:------------------------|--------:|------------:|-------------:|-------------:|
| AIG-IFRVFL (tuned)      |  0.817  |      0.787  |       0.7664 |       0.7318 |
| AIG tuned - IF          |  0.8217 |      0.7894 |       0.7694 |       0.7311 |
| AIG tuned - consistency |  0.819  |      0.7864 |       0.7725 |       0.7297 |
| AIG tuned - reliability |  0.8189 |      0.7902 |       0.772  |       0.7295 |
| RVFL                    |  0.6863 |      0.6816 |       0.6843 |       0.6842 |
| CW-RVFL                 |  0.8141 |      0.7833 |       0.7659 |       0.7288 |
| GB-RVFL                 |  0.7203 |      0.7085 |       0.6902 |       0.6736 |
| IF-RVFL                 |  0.7158 |      0.7055 |       0.6863 |       0.6725 |
| GE-IFRVFL-CIL           |  0.7817 |      0.7738 |       0.7459 |       0.702  |

## G-mean1: mean over datasets

| model                   |   clean |   random 5% |   random 10% |   random 20% |
|:------------------------|--------:|------------:|-------------:|-------------:|
| AIG-IFRVFL (tuned)      |  0.7869 |      0.7626 |       0.7391 |       0.7027 |
| AIG tuned - IF          |  0.7934 |      0.764  |       0.7449 |       0.7021 |
| AIG tuned - consistency |  0.7872 |      0.7577 |       0.7486 |       0.6975 |
| AIG tuned - reliability |  0.7899 |      0.7653 |       0.7485 |       0.6985 |
| RVFL                    |  0.4743 |      0.4656 |       0.471  |       0.4886 |
| CW-RVFL                 |  0.7839 |      0.7535 |       0.7415 |       0.6983 |
| GB-RVFL                 |  0.59   |      0.5734 |       0.547  |       0.5746 |
| IF-RVFL                 |  0.5341 |      0.521  |       0.4963 |       0.4971 |
| GE-IFRVFL-CIL           |  0.6983 |      0.7019 |       0.6711 |       0.6421 |

## Wilcoxon, Accuracy: AIG-IFRVFL (tuned) minus competitor (Holm p within condition)

| competitor              | clean              | random 5%          | random 10%         | random 20%         |
|:------------------------|:-------------------|:-------------------|:-------------------|:-------------------|
| AIG tuned - IF          | -0.0037 (p=0.213)  | -0.0006 (p=1.000)  | +0.0042 (p=1.000)  | +0.0048 (p=0.280)  |
| AIG tuned - consistency | -0.0049 (p=0.115)  | -0.0014 (p=1.000)  | -0.0012 (p=1.000)  | +0.0021 (p=0.945)  |
| AIG tuned - reliability | -0.0002 (p=1.000)  | -0.0007 (p=1.000)  | +0.0002 (p=1.000)  | +0.0038 (p=0.590)  |
| CW-RVFL                 | +0.0050 (p=1.000)  | -0.0005 (p=1.000)  | +0.0008 (p=1.000)  | +0.0007 (p=0.980)  |
| GB-RVFL                 | -0.0374 (p=0.248)  | -0.1152 (p=0.000*) | -0.1347 (p=0.000*) | -0.1253 (p=0.000*) |
| GE-IFRVFL-CIL           | -0.0450 (p=0.000*) | -0.0803 (p=0.000*) | -0.0810 (p=0.000*) | -0.0710 (p=0.000*) |
| IF-RVFL                 | -0.0643 (p=0.000*) | -0.1448 (p=0.000*) | -0.1743 (p=0.000*) | -0.1984 (p=0.000*) |
| RVFL                    | -0.0786 (p=0.000*) | -0.1603 (p=0.000*) | -0.1958 (p=0.000*) | -0.2358 (p=0.000*) |

## Wilcoxon, AUC: AIG-IFRVFL (tuned) minus competitor (Holm p within condition)

| competitor              | clean              | random 5%          | random 10%         | random 20%         |
|:------------------------|:-------------------|:-------------------|:-------------------|:-------------------|
| AIG tuned - IF          | -0.0047 (p=1.000)  | -0.0024 (p=1.000)  | -0.0030 (p=1.000)  | +0.0007 (p=1.000)  |
| AIG tuned - consistency | -0.0020 (p=1.000)  | +0.0006 (p=1.000)  | -0.0061 (p=0.823)  | +0.0021 (p=1.000)  |
| AIG tuned - reliability | -0.0019 (p=1.000)  | -0.0033 (p=1.000)  | -0.0057 (p=0.989)  | +0.0023 (p=1.000)  |
| CW-RVFL                 | +0.0029 (p=1.000)  | +0.0037 (p=0.715)  | +0.0005 (p=1.000)  | +0.0031 (p=1.000)  |
| GB-RVFL                 | +0.0967 (p=0.000*) | +0.0785 (p=0.000*) | +0.0762 (p=0.000*) | +0.0582 (p=0.000*) |
| GE-IFRVFL-CIL           | +0.0353 (p=0.001*) | +0.0132 (p=1.000)  | +0.0205 (p=0.437)  | +0.0298 (p=0.026*) |
| IF-RVFL                 | +0.1012 (p=0.000*) | +0.0815 (p=0.000*) | +0.0801 (p=0.000*) | +0.0593 (p=0.000*) |
| RVFL                    | +0.1307 (p=0.000*) | +0.1054 (p=0.000*) | +0.0821 (p=0.000*) | +0.0476 (p=0.001*) |

## Wilcoxon, G-mean1: AIG-IFRVFL (tuned) minus competitor (Holm p within condition)

| competitor              | clean              | random 5%          | random 10%         | random 20%         |
|:------------------------|:-------------------|:-------------------|:-------------------|:-------------------|
| AIG tuned - IF          | -0.0065 (p=1.000)  | -0.0015 (p=1.000)  | -0.0058 (p=0.757)  | +0.0006 (p=1.000)  |
| AIG tuned - consistency | -0.0003 (p=1.000)  | +0.0049 (p=1.000)  | -0.0095 (p=0.247)  | +0.0052 (p=1.000)  |
| AIG tuned - reliability | -0.0030 (p=1.000)  | -0.0027 (p=1.000)  | -0.0094 (p=0.564)  | +0.0042 (p=1.000)  |
| CW-RVFL                 | +0.0030 (p=1.000)  | +0.0091 (p=0.337)  | -0.0024 (p=0.757)  | +0.0044 (p=1.000)  |
| GB-RVFL                 | +0.1969 (p=0.000*) | +0.1891 (p=0.000*) | +0.1921 (p=0.000*) | +0.1281 (p=0.000*) |
| GE-IFRVFL-CIL           | +0.0886 (p=0.001*) | +0.0606 (p=0.093)  | +0.0680 (p=0.062)  | +0.0606 (p=0.007*) |
| IF-RVFL                 | +0.2528 (p=0.000*) | +0.2416 (p=0.000*) | +0.2428 (p=0.000*) | +0.2056 (p=0.000*) |
| RVFL                    | +0.3126 (p=0.000*) | +0.2970 (p=0.000*) | +0.2681 (p=0.000*) | +0.2141 (p=0.000*) |

## Robustness, AUC: (drop of reference) minus (drop of competitor) relative to clean, positive = reference degrades less (Holm p)

| competitor              | random 5%          | random 10%         | random 20%         |
|:------------------------|:-------------------|:-------------------|:-------------------|
| AIG tuned - IF          | +0.0023 (p=1.000)  | +0.0017 (p=1.000)  | +0.0055 (p=1.000)  |
| AIG tuned - consistency | +0.0026 (p=1.000)  | -0.0041 (p=1.000)  | +0.0041 (p=1.000)  |
| AIG tuned - reliability | -0.0014 (p=1.000)  | -0.0037 (p=0.980)  | +0.0042 (p=1.000)  |
| CW-RVFL                 | +0.0007 (p=1.000)  | -0.0025 (p=1.000)  | +0.0001 (p=1.000)  |
| GB-RVFL                 | -0.0183 (p=0.322)  | -0.0205 (p=0.060)  | -0.0385 (p=0.012*) |
| GE-IFRVFL-CIL           | -0.0221 (p=0.046*) | -0.0148 (p=0.297)  | -0.0055 (p=1.000)  |
| IF-RVFL                 | -0.0197 (p=0.056)  | -0.0212 (p=0.102)  | -0.0420 (p=0.004*) |
| RVFL                    | -0.0253 (p=0.002*) | -0.0486 (p=0.000*) | -0.0830 (p=0.000*) |

## AIG-IFRVFL (tuned): fraction of outer folds selecting beta > 0 / consistency > 0

| cond       |   beta |   consistency |
|:-----------|-------:|--------------:|
| clean      |  0.5   |         0.374 |
| random 5%  |  0.429 |         0.488 |
| random 10% |  0.426 |         0.509 |
| random 20% |  0.388 |         0.509 |

## Models

* `AIG-IFRVFL (tuned)`: reference; beta and consistency (gamma) each tuned in {0, 1}
* `AIG tuned - IF`: beta = gamma = 0 (no intuitionistic-fuzzy weighting; rarity weights only)
* `AIG tuned - consistency`: gamma = 0 (no label-consistency weight)
* `AIG tuned - reliability`: beta = 0 (no IF reliability Q)
* `RVFL`: RVFL
* `CW-RVFL`: class-weighted RVFL
* `GB-RVFL`: granular-ball RVFL
* `IF-RVFL`: intuitionistic fuzzy RVFL
* `GE-IFRVFL-CIL`: graph-embedded IF-RVFL for class imbalance (LDA)