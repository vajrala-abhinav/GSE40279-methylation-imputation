# Experiment rules

1. Training data only for feature ranking and learned preprocessing.
2. Validation data may be used for model/feature-count/hyperparameter selection.
3. Final test remains untouched until configurations are frozen.
4. Use identical subject splits and paired masks for fair model comparisons.
5. Feature count may be tuned per method; do not let SVD alone choose a universal scale.
6. Report both controlled comparisons at common feature scales and optimized comparisons.
7. Age remains downstream metadata, not an imputation predictor.
