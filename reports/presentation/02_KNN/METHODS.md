# PCA-KNN methods

PCA-KNN uses similar training subjects as references. It gives a flexible prediction rule without fitting a separate regression for every CpG. Its working assumption is that proximity between partially observed profiles identifies neighbors with useful values at the missing targets.

Training-derived centering and the PCA basis are fitted inside each training fold. At inference, a missing CpG contributes zero on the centered scale, as it would under training-mean completion. Each query is projected into the training PCA space. The selected estimator finds the 40 closest training scores by Euclidean distance and uses an inverse-distance-weighted average of their beta values. The raw KNN alternative uses Euclidean distances normalized by the number of observed query features. A training subject is eligible as a reference only if it belongs to the fitting split.

Mean completion during projection can shrink incomplete profiles toward the center. The leading PCs can also emphasize cohort variation unrelated to a particular target. Distance and weighting choices therefore need validation.

Validation used the frozen 99-subject split, the top-10k targets, and identical masks across methods. Results are pooled over masked observed beta values. [Shared protocol](../00_Introduction/README.md)
