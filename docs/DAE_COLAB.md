# Google Colab denoising autoencoder

## Start in Colab without a prepared dataset

1. Sign in to GitHub. If the repository is private, [download the `colab-dae` source ZIP](https://github.com/vajrala-abhinav/GSE40279-methylation-imputation/archive/refs/heads/colab-dae.zip) and put it in **My Drive → GSE40279-DAE** as `GSE40279-DAE-Code.zip`. The notebook can clone a publicly accessible branch directly.
2. Open [the notebook](https://colab.research.google.com/github/vajrala-abhinav/GSE40279-methylation-imputation/blob/colab-dae/notebooks/GSE40279_DAE_Colab.ipynb). If that link needs GitHub permission, download the notebook from the branch in your browser and upload it in Colab.
3. Run through the **Prepare and verify data** cell and grant Drive access. If the data ZIP is missing, this cell streams the public GEO supplement and creates `My Drive/GSE40279-DAE/GSE40279-DAE-Colab.zip`. The source download is approximately 1.22 GB. The final ZIP is approximately 162 MB and is reused in later sessions.
4. Select a GPU runtime and run all cells to train. The notebook installs the pinned dependencies into a local package folder and reuses Colab's Python and CUDA-enabled PyTorch. The notebook runs a synthetic GPU check first.

The small repository recipe stores frozen train/validation IDs, ordered CpGs, fold maps, masks, and checksums. Preparation verifies the public GEO source checksum and every output payload against the reference manifest. It parses beta values only at train/validation coordinates and does not retain the original matrix. Supplemental CV columns are read only for the training cohort. Age and sex are recovered for the exported subjects from the GEO series header.

## Create the ZIP locally with GitHub Desktop

Fetch and pull the `colab-dae` branch in GitHub Desktop. Open PowerShell in the checkout and run:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts/export_dae_colab.py --from-geo --zip ..\GSE40279-DAE-Colab.zip
```

This writes the data ZIP one folder above the checkout. Upload it to **My Drive → GSE40279-DAE** to reuse it in Colab. If you already have a prepared external `GSE40279-data` directory, omit `--from-geo` or point the command at that folder with `--data-root`. Use `.venv/bin/python` on Linux. Either route produces the same verified training/validation payloads.

## Methods

The network ties the input-to-hidden and hidden-to-output weights to limit the parameter count. A nonlinear encoder maps the input to a bottleneck, and the decoder reconstructs a beta profile. Dropout and AdamW regularize the network. Fit-subject means center observed beta values. Natural and artificial missingness have distinct indicator projections. Both are zeroed in the centered-value channel, and naturally missing entries are excluded from the loss. Models score only artificially hidden, originally observed values.

Training corrupts primarily the top-10k target panel across the four frozen rates. For the 75k context, a minority of training batches also corrupt the full profile to train reconstruction in the extra context columns. Independent validation corrupts only the identical top-10k targets, leaving the observed 65k additional CpGs available to the 75k network.

The three age-balanced outer folds reproduce the CPU fold assignments, feature rankings, target IDs, and 20% mask seeds. Within each outer fit set, a seeded inner holdout selects the epoch count by masked RMSE. The inner fit learns its own feature means. Fold rankings use the full outer fit set. Each candidate then refits from scratch on that full fit set for its selected epoch count before scoring the outer held-out subjects. Architecture selection uses pooled outer-fold masked RMSE separately at each context. Final fits use all training subjects and the median selected epoch. All selection precedes independent validation scoring.

Validation uses the shared scoring code, the same five masks at each of 10%, 20%, 25%, and 50%, and clipped beta predictions. Refitted shuffled controls use the original selected architecture and epoch count, independent split-specific CpG permutations, the five shared 20% masks, and the matching shuffled mean. Relative RMSE and paired subject-level intervals use the existing CPU definitions. Comparisons with CPU results use the matching context and the same 10k target panel. The bounded three-fold search supports model selection. Independent validation provides the separate assessment, conditional on the selected fits.

## Results and resuming

Drive results appear in `GSE40279-DAE/results/dae-<signature>/`. They include per-fold and pooled CV metrics, tuning and feature-scale tables, feature-wise and subject-wise metrics, predicted and true beta values with IDs, selected settings, checkpointed weights, training history, and the real-data `DAE_RESULTS.md`. Figures are PNG and PDF with a CSV for each. The training-loss figure uses the inner stopping subjects, with the number of contributing folds recorded for each epoch. The held-out outer fold and independent validation play separate roles.

Rerun the training cell after an interruption. Progress checkpoints include optimizer state and history. Periodic checkpoints are verified by the ability to restore them, and completed fits and prediction outputs are checked by file hash. Epoch seeds are deterministic. A changed data package, configuration, code, or numerical software environment may create a new run. GPU hardware is recorded and can change between sessions. Numerical results across hardware may differ slightly. Keep the same code, package, and PyTorch/CUDA build for resuming.

The Codex check runs the same training and evaluation logic with synthetic data. Only an executed Colab GPU run produces reportable GSE40279 DAE results.

## Verified handoff

The Codex export contains 459 training subjects, 99 validation subjects, and 6,373 supplemental training-only CpGs. All three 75k fold rankings and the held-out fold target IDs, coordinates, and truth matched the archived CPU cases exactly. All 20 validation mask files and their manifests matched the source bytes.

The original 161,722,081-byte cloud ZIP has SHA-256 `3dec2bd91b6d30d366f2a099862519c75741dd5cf013d2959a45581efbc5dadd`. The real GPU run is pending execution in a user-authorized Colab session.

All 26 automated tests passed in Codex Cloud, including four DAE tests. The synthetic end-to-end run covered both contexts, architecture selection, validation, sensitivity, shuffled controls, and all report formats. A simulated interruption resumed with identical learned weights and loss history in the CPU smoke test.

The GEO-only rebuild was run without a prepared dataset. All 52 member files matched the original export byte for byte. All 28 tests passed after the update. The outer ZIP checksum can vary with ZIP metadata. The notebook verifies the member hashes.
