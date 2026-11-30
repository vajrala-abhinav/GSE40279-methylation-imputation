# GSE40279 methylation imputation

Dataset infrastructure for **Evaluating Predictive Structure for DNA Methylation Imputation Using Statistical and Machine-Learning Methods**. It prepares shared subject partitions, nested CpG contexts, and paired validation masks for KNN, low-rank SVD, regularized regression, and denoising autoencoders. Model training and final evaluation are separate tasks.

## Prepare the dataset on Windows

Run these PowerShell commands from the repository root with 64-bit CPython 3.12 installed.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/setup_dataset.py
```

On macOS or Linux, create the venv with `python3.12 -m venv .venv` and use `.venv/bin/python` for the last two commands. The setup command downloads directly from GEO, checks originals, and builds the dataset. The verified run used 3.83 GB (3.56 GiB) for the two originals and generated artifacts. Plan for about 5 GB of free disk as a working allowance. The master matrix uses four bytes per sample–probe pair plus its NPY header.

The default data root is `../GSE40279-data`, relative to the checkout. Use `$env:METHYLATION_DATA_ROOT = 'D:\Research\GSE40279-data'` in PowerShell or pass `--data-root "D:\Research\GSE40279-data"`. Relative overrides are resolved from the checkout. Data roots inside the repository are rejected.

If a computer blocks GEO, allow HTTPS access to `ftp.ncbi.nlm.nih.gov` for the downloads and `www.ncbi.nlm.nih.gov` for the accession page. You can also transfer the two unmodified GEO originals and run the same setup command with `--local-beta "D:\Downloads\GSE40279_average_beta.txt.gz" --local-metadata "D:\Downloads\GSE40279_series_matrix.txt.gz"`. The manifest records these as local copies.

The configuration pins the complete GSE40279 average-beta supplement and the GEO series matrix. The four sample-range supplements are slices of the full download. The script matches the supplement's sample-code headers (for example, `X1001`) to the exact GEO source names, then joins them to GSM accessions. Unknown or ambiguous column names stop processing with an error.

## Artifacts and restart

| External path | Contents |
| --- | --- |
| `raw/` | Original processed beta supplement and series matrix, with download audit records |
| `processed/` | Sample-by-probe `methylation.npy` and ordered `sample_ids.txt` and `probe_ids.txt` |
| `metadata/` | Continuous age, reported sex, subject/sample identifiers, matrix column names, and exact frozen split assignments |
| `features/` | Training ranking with mean, variance and missingness, four ordered lists, and feature definitions |
| `masks/` | Forty bit-packed validation masks with exact axis references, hashes, and cell counts |
| `controls/` | Parameters for regenerating independent within-split shuffles on demand |
| `model_outputs/` | Future model artifacts |
| `qc/` | Training probe QC, split balance table, and diagnostic figures in PNG and PDF with matching CSVs |
| `dataset_manifest.json` | Measured counts, processing decisions, software versions, and SHA-256 integrity records |

Setup verifies existing originals and stage outputs by hash. It resumes or rebuilds generated stages when an artifact is missing or invalid, and reuses downstream stages when their inputs are byte-identical. If an original differs from its saved hash, review and move the suspect file aside before rerunning. Close open dataset readers before rebuilding on Windows. Keep the external directory and the completed manifest together when moving a prepared dataset.

## Load data

Run Python from the repository root. The loader keeps a read-only memory map and materializes only the requested slice. Metadata is a separate table, and the returned methylation object carries its ordered axes. The master includes probes excluded from the imputation feature sets.

```python
from src.data.controls import load_control
from src.data.loaders import Dataset
from src.data.masks import masked_truth

with Dataset() as dataset:
    train = dataset.load_methylation("train", "top10k")
    validation_metadata = dataset.load_metadata("validation")
    validation_input = dataset.load_masked_validation("top75k", "target10k", 0.20, 40279)
    # In evaluation code only
    mask = dataset.load_mask("validation", "target10k", 0.20, 40279)
    truth = masked_truth(dataset.load_methylation("validation", "top10k"), mask)
    shuffled_train = load_control(dataset, "train", "top10k")
```

Valid feature names are `top10k`, `top75k`, `top50pct`, `full` (eligible), and `master` (all source probes). Use `load_columns` for custom ordered subsets. The 10k target panel pairs all four contexts. The 75k panel supports the three contexts large enough to contain it. Use the same validation seed, rate, and panel for every paired comparison. Natural missingness stays as NaN. A model that mean-fills must use training-only means. The default API locks test methylation. The later evaluation task must explicitly opt in and freeze its own evaluation protocol. The lock is an API guard on a local file.

## Integrity checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```

The suite generates isolated synthetic fixtures and covers parsing, identity, splits, QC, paired masked-cell evaluation, controls, reports, cache reuse and corruption recovery. The official sources, measured counts, and hashes of key frozen artifacts are recorded in [the tracked manifest](dataset_manifest.json) and [dataset configuration](config/dataset.yaml). See [dataset methods](docs/DATASET_METHODS.md) for QC rationale and experimental boundaries. See [execution report](docs/DATASET_EXECUTION.md) for what was verified on the cloud machine.

## Run the CPU experiments

With the prepared dataset and virtual environment, run the complete CPU workflow from the checkout.

```powershell
.\.venv\Scripts\python.exe run_project.py --stage cpu-all
```

On Linux, use `.venv/bin/python`. The command verifies the frozen dataset, runs training-only CV and model selection, evaluates fixed configurations on validation, runs the shuffled controls, and exports tables and figures. It uses at most the four numerical threads configured in [config/cpu.yaml](config/cpu.yaml). Allow about 2.1 GB of additional disk for the verified CPU run and working space for future runs.

For individual steps, use `--stage verify`, `baseline`, `screen`, `tune`, `confirm`, `validation`, `sensitivity`, `controls`, or `report`. Run screening before tuning and tuning before the confirmation or validation stages. Repeat the same command to verify and reuse completed jobs. Reports can be regenerated separately. Outputs are under `model_outputs/cpu/<run-signature>/` within the external data root. The `latest.json` pointer identifies the last accessed run. The source data, code, and configuration determine the run signature.

See [CPU methods](docs/CPU_METHODS.md) and the [real-data execution report](docs/CPU_EXECUTION.md) for the paired design, selected configurations, numerical results, and artifact layout.

The [CPU handoff](docs/CPU_HANDOFF.md) links the preserved summary tables, figures, manifests, and audit, and documents how to restore the external data and prediction archives.

## Train the denoising autoencoder in Colab

The [Colab notebook](notebooks/GSE40279_DAE_Colab.ipynb) runs the 10k and 75k denoising autoencoders with the same 10k targets and shared validation masks. The [Colab setup and methods guide](docs/DAE_COLAB.md) covers preparing the data from GEO directly in Colab or with GitHub Desktop, and resuming a GPU run.
