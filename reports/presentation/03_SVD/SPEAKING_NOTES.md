# Inductive SVD · three minutes

- **0:00–0:55, slide 1.** Show how the observed coordinates determine a low-rank score vector.
- **0:55–1:40, slide 1.** Explain the rank and penalty grid. PCA variance motivated the method, and masked RMSE selected the rank.
- **1:40–3:00, slide 2.** Say “The 10k model scored 0.148221 versus the training mean of 0.157790, a 6.06% reduction. The 75k model scored 0.148156 on the same targets.” SVD had the lowest observed RMSE in both contexts. Quantify the gap to PC ridge and keep the claim conditional on the 99 validation subjects.

The introduction covers the shared split, masking, and RMSE formula. Use the time here for the method and results.
