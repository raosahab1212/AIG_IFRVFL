# Case study data: TYLCV virulence (severe vs mild strains)

`tylcv_train.arff.gz` (1,896 ORFs: 1,706 severe = `Protein-A`, 190 mild = `Protein-B`) and `tylcv_test.arff.gz`
(474 ORFs: 439 severe, 35 mild) hold 450 numeric sequence descriptors per open reading frame of tomato yellow leaf
curl virus genomes. The split is the group-aware training / independent test split of

> N. Bupi, H. Sangaraju, D. T. Tran, V. K. Sangaraju, H. Im, M. Kim, S. Lee, B. Manavalan, "DeepTYLCV: an
> interpretable and experimentally validated AI model for predicting virulence of different tomato yellow leaf curl
> virus strains", Plant Communications 7 (2026) 101877, doi:10.1016/j.xplc.2026.101877 (CC BY 4.0).

The task is imbalanced: the mild class (the minority, IR = 8.98 in training and 12.54 in the test set) is treated
as the positive class, as in every other study of this repository. The files are used unchanged (gzip-compressed
only). If you redistribute them, cite the article above.
