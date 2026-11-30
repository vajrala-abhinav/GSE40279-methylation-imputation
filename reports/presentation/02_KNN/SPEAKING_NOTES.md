# PCA-KNN · three minutes

- **0:00–0:55, slide 1.** Explain the weighted-neighbor intuition and what projection does to missing inputs.
- **0:55–1:40, slide 1.** Show the k grid. Both contexts selected 40 neighbors and 20 PCs. Explain why the nearby references come from the fitting partition.
- **1:40–3:00, slide 2.** Say “The 10k model scored 0.151819 versus the training mean of 0.157790, a 3.78% reduction. The 75k model scored 0.151822 on the same targets.” Changes in missingness change the geometry available to a query. A flat 10k-versus-75k result limits the case for paying for the larger input here.

The introduction covers the shared split, masking, and RMSE formula. Use the time here for the method and results.
