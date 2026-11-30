# GSE40279 · Statistical Machine Learning presentation

**20 minutes · five presenters.** Open your section for two suggested slides, figure files, source tables, and speaking notes. The PCA presenter can give the introduction and the DAE presenter can give the conclusion. Adjust those assignments within the team.

| Time | Section | Suggested owner |
| --- | --- | --- |
| 0:00–2:00 | [Introduction and shared protocol](00_Introduction/README.md) | PCA presenter |
| 2:00–5:00 | [PCA and latent structure](01_PCA/README.md) | PCA presenter |
| 5:00–8:00 | [PCA-KNN](02_KNN/README.md) | KNN presenter |
| 8:00–11:00 | [Inductive SVD](03_SVD/README.md) | SVD presenter |
| 11:00–14:00 | [PC ridge](04_Ridge/README.md) | Ridge presenter |
| 14:00–17:00 | [Denoising autoencoder](05_DAE/README.md) | DAE presenter |
| 17:00–20:00 | [Conclusion and cross-method results](06_Conclusion/README.md) | DAE presenter |

Explain the shared protocol once in the introduction. The central comparison uses **99 independent validation subjects**, the same **top-10k target CpGs**, and **five masks at 20%**. The 10k and 75k settings refer to context size. Three-fold CV selected settings, and the CPU methods also have five-fold confirmation. The separate **98-subject held-out test** uses the same targets and two contexts, with five newly frozen masks at 20%. Keep test and validation scores separate in slides.

**Headline.** Original methylation profiles concentrate more variance in their leading PCs than independently shuffled profiles, while hundreds of PCs still contribute materially. The larger context gives little additional predictive gain for the evaluated configurations. SVD had the lowest observed RMSE in both contexts on independent validation and the final held-out test, with PC ridge close behind.

[Final held-out evaluation](07_Supplementary/final_test/README.md) · [All comparison plots and CSVs](07_Supplementary/README.md) · [Compatibility audit and final-test status](07_Supplementary/AUDIT.md)

[Download the presentation ZIP](https://github.com/vajrala-abhinav/GSE40279-methylation-imputation/blob/main/reports/presentation/presentation-handoff.zip?raw=true)
