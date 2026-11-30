# Frozen GSE40279 held-out evaluation

The protocol was committed as `bddd08f` before opening test profiles. The complete test comparison uses 98 reserved subjects, training means and CPU estimators fitted on the original 459 training subjects, frozen supplied DAE weights, and the same top-10k targets for both contexts. Each of five deterministic masks hides 196,000 observed target cells at 20%. Metrics pool 980,000 masked cell-events per model/context.

| Method | 10k optimized RMSE | Gain over mean | 75k controlled RMSE | Gain over mean |
| --- | ---: | ---: | ---: | ---: |
| Training mean | 0.155154 | 0.00% | 0.155154 | 0.00% |
| PCA-KNN | 0.150498 | 3.00% | 0.150571 | 2.95% |
| Inductive SVD | **0.147455** | **4.96%** | **0.147307** | **5.06%** |
| PC ridge | 0.147687 | 4.81% | 0.147904 | 4.67% |
| DAE | 0.150361 | 3.09% | 0.150228 | 3.17% |

SVD had the lowest observed test RMSE. Its paired SVD-minus-ridge RMSE difference was **−0.000231 (95% interval [−0.000278, −0.000181])** for 10k and **−0.000597 (95% interval [−0.000770, −0.000458])** for 75k. The 1,000-draw paired subject-bootstrap intervals condition on the frozen fits and the evaluated cohort. They retain all masks per sampled subject and are unadjusted for multiplicity.

The two DAE model files matched the SHA-256 and size in their fit records. Checkpoint architecture, refit seed, target count and ordered CpGs matched the archived run configuration. Each 20-epoch loss history matched the corresponding archived normal refit. Stored centering means exactly matched the frozen training profiles. We loaded the state dictionaries on CPU in inference mode. The archived DAE validation inference used a GPU, so small cross-platform numerical differences are possible.

CPU fitting completed before the test matrix was opened. No settings were selected on test data. Independent checks recovered the exact five mask coordinate sets and reproduced all 50 saved score rows and 20 model-pair intervals. The prepared matrix matched the frozen source digest.

[Protocol and checkpoint hashes](protocol.json) · [Completion and mask hashes](completion.json) · [Full metrics](comparison.csv) · [Per-seed metrics](results_by_seed.csv) · [All model-pair intervals](paired_comparisons.csv)

[RMSE figure](final_test_rmse.pdf) · [Improvement figure](final_test_improvement.pdf) · [Paired differences](final_test_paired.pdf)

The protocol preserves the SHA-256 of the exact evaluation code used for this completed run. The archived script is available at the preregistration commit. Per-cell predictions, paired mask truth, and subject/CpG sufficient statistics were saved under the external data root at `model_outputs/final_test/frozen_20pct/`. [Archived evaluation script](https://github.com/vajrala-abhinav/GSE40279-methylation-imputation/blob/bddd08f/scripts/run_final_eval.py)

[Supplementary comparisons](../README.md) · [Presentation hub](../../README.md)
