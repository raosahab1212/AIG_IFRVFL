# Case study data: TYLCV virulence (severe vs mild strains)

`tylcv_train.fasta.gz` (1,896 ORFs: 1,706 severe, 190 mild) and `tylcv_test.fasta.gz` (474 ORFs: 439 severe,
35 mild) hold the ORF protein sequences of tomato yellow leaf curl virus genomes, labelled in the header
(`Severe_<ORF>_<accession>_<ORF>` / `Mild_...`). `tylcv_train.arff.gz` and `tylcv_test.arff.gz` hold 450 numeric
sequence descriptors per ORF, in the same row order.

**Label correction.** The class column of the ARFF files is not aligned with its rows: it lists all `Protein-A`
(severe) rows first and all `Protein-B` (mild) rows last, whereas the mild ORFs are interleaved in the row order.
That mislabels 18.2% of the training and 13.5% of the test ORFs and leaves no detectable signal (all models at
chance level). `run_case_study.py` therefore takes the labels from the FASTA headers and verifies the row order by
recomputing each sequence's amino-acid composition (it must equal the first 20 descriptor columns).

The split is the group-aware training / independent test split of

> N. Bupi, H. Sangaraju, D. T. Tran, V. K. Sangaraju, H. Im, M. Kim, S. Lee, B. Manavalan, "DeepTYLCV: an
> interpretable and experimentally validated AI model for predicting virulence of different tomato yellow leaf curl
> virus strains", Plant Communications 7 (2026) 101877, doi:10.1016/j.xplc.2026.101877 (CC BY 4.0).

The task is imbalanced: the mild class (the minority, IR = 8.98 in training and 12.54 in the test set) is treated
as the positive class, as in every other study of this repository. The files are used unchanged (gzip-compressed
only). If you redistribute them, cite the article above.
