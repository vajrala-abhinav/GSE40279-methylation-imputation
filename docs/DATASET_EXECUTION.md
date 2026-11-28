# GSE40279 execution report

The official processed average-beta supplement and GEO series matrix were downloaded and processed in Codex Cloud on November 28, 2026. The official supplement was tab-delimited with an `ID_REF` field, 656 sample columns, and 473,034 probe rows. Every column matched an exact GEO source code and one GSM accession. Every sample had a chronological age and recorded sex. GEO did not provide separate donor identifiers, so the pipeline froze the split using the unique GSM accessions as subject keys.

| Frozen partition | Subjects | Female | Male |
| --- | ---: | ---: | ---: |
| Training | 459 | 236 | 223 |
| Validation | 99 | 52 | 47 |
| Held-out test | 98 | 50 | 48 |
| Total | 656 | 338 | 318 |

The selected split stratified by five age quantiles crossed with sex. The master retained all 473,034 probes. Import found zero invalid beta cells and zero natural missing values. All 470,043 CpGs passed the configured training QC thresholds. The master also includes 2,991 other probes. The four nested CpG contexts contain 10,000, 75,000, 235,021, and 470,043 features.

## Generated artifacts and storage

| Contents | Bytes |
| --- | ---: |
| Original GEO average-beta supplement | 1,223,258,643 |
| Original GEO series matrix | 1,237,679,628 |
| 127 generated artifacts tracked by the run manifest | 1,364,599,417 |
| Originals and generated artifacts combined | 3,825,537,688 |

The outputs include the memory-mapped float32 master matrix and ordered identifiers, metadata and split assignments, the training QC table and ranking, four ordered feature files, 40 validation masks with manifests, the on-demand control specification, and 11 QC figures each with a PNG, PDF, and underlying CSV. The complete run manifest is in `../GSE40279-data/dataset_manifest.json`. The [repository manifest](../dataset_manifest.json) records official source URLs, SHA-256 digests, and hashes for key frozen artifacts.

## Verification

- All 13 automated tests passed in the pinned CPython 3.12 environment. They cover GEO acquisition and partial transfers, subject and matrix alignment, metadata validation, split isolation, training-only ranking, feature nesting, beta validity and missingness, masks, controls, report generation, and corruption recovery.
- Real-data checks verified disjoint subject keys, exact feature prefixes, all 40 masks against the observed validation cells, and paired 10k targets across all four contexts at the primary rate. The ground-truth values matched the masked coordinates. Top-10k control columns preserved their observed-value marginals and missingness locations in both training and validation.
- All 11 real figure triplets were generated and checked. A second full setup invocation verified the recorded digests and reused all six pipeline stages.
- The held-out methylation loader rejected access by default. The dataset run generated validation masks and descriptive QC. Model training and final-test evaluation remain future tasks.
- Installation and execution were verified on Linux. Package resolution was also checked for CPython 3.12 on 64-bit Windows. Use the [Windows setup instructions](../README.md) to reproduce the external directory locally.
