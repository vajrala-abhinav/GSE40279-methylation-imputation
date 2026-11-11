# Data layout

Do not commit the full GSE40279 methylation matrix to Git.

Expected local files may include:

- `raw/` — untouched source files
- `processed/` — cleaned master methylation matrix and subject metadata
- `feature_sets/` — frozen ordered CpG ID lists for nested feature scales
- `masks/` — frozen artificial-missingness masks

Recommended metadata columns:

`sample_id, age, split`

Keep age separate from the CpG predictor matrix.
