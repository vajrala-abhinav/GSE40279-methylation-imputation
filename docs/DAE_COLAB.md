# Google Colab denoising autoencoder

## Prepare the two files for Drive

Use a machine with the prepared external `GSE40279-data` directory. The export utility writes one ZIP containing the frozen train and validation profiles and 20 shared validation masks. The 10k profiles are the first 10,000 columns of the 75k profiles. Ordered IDs and age/sex metadata accompany each split. Age and sex stay outside model inputs. Age is used to reproduce the previously frozen outer fold assignments. The package includes the union of extra **training-only** CpGs needed to reproduce individual fold rankings. It contains only the train and validation partitions.

From the checkout on Windows:

```powershell
.\.venv\Scripts\python.exe scripts/export_dae_colab.py --zip ..\GSE40279-DAE-Colab.zip
```

Use `.venv/bin/python` on Linux. The exporter accepts `--data-root` or `METHYLATION_DATA_ROOT`. Upload the resulting ZIP to **My Drive → GSE40279-DAE**. The completed cloud export is also staged as `/workspace/shared/downloads/GSE40279-dae/GSE40279-DAE-Colab.zip`. The notebook reads from your authorized Drive. A cloud-to-Drive copy requires an authorized transfer route.

For a private repository, sign in to GitHub and download the `colab-dae` branch as a ZIP. Rename that small source ZIP to `GSE40279-DAE-Code.zip` and put it next to the data export. The notebook can alternatively clone the branch when the Colab runtime has unauthenticated read access. Credentials stay in the GitHub and Drive sign-in flows.

Open [the notebook](../notebooks/GSE40279_DAE_Colab.ipynb) in Colab, select a GPU runtime, and run all cells. It validates the export and runs a small synthetic GPU check before training. Code dependencies are installed into a separate environment that reuses Colab's CUDA-enabled PyTorch.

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

The 161,722,081-byte data ZIP has SHA-256 `3dec2bd91b6d30d366f2a099862519c75741dd5cf013d2959a45581efbc5dadd`. The real GPU run is pending execution in a user-authorized Colab session.

All 26 automated tests passed in Codex Cloud, including four DAE tests. The synthetic end-to-end run covered both contexts, architecture selection, validation, sensitivity, shuffled controls, and all report formats. A simulated interruption resumed with identical learned weights and loss history in the CPU smoke test.
