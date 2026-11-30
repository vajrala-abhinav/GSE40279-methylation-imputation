# DAE methods

A denoising autoencoder learns to reconstruct profiles from corrupted inputs through a nonlinear bottleneck. It can represent dependencies that a linear PCA basis would miss. The actual model ties its input and output weights and uses dropout and AdamW regularization.

Each training batch starts from training-centered beta values. Natural missingness and artificial masking have distinct indicator projections. Both are zero in the centered-value channel. The loss is calculated only on artificially hidden values that were originally observed. Training corruption emphasizes the top-10k targets, with a minority of 75k batches also masking context CpGs. During the controlled 75k evaluation, the observed extra 65k CpGs remain available.

A small training cohort and a bounded architecture search limit how far these results generalize. Performance must be compared on the same masked validation cells as the CPU methods.

Validation used the frozen 99-subject split, the top-10k targets, and identical masks across methods. Results are pooled over masked observed beta values. [Shared protocol](../00_Introduction/README.md)
