# PCA visual laboratory

Live site: https://trangle1912.github.io/pca-3d/

- `index.html`: original geometric 3D simulation.
- `student.html`: Student Performance Factors case study, using the four numeric features from ML Labs 2–4: Hours_Studied, Attendance, Previous_Scores, Sleep_Hours.
- `student-data.js`: all 6,607 source rows, restricted to those four features, source row number, and Exam_Score metadata. No generated or synthetic samples.
- `pca-math.js`: symmetric eigendecomposition, population covariance, PCA scores and inverse reconstruction.
- `student-app.js`: interactive projections and teaching sequence. No external runtime dependencies for the student case study.

## Data provenance

The source is the exact CSV URL used by the Lab 2 downloader:
https://github.com/hsmanik/Student_performance_factors/blob/main/StudentPerformanceFactors.csv

Source blob SHA at import: `21bbfa398bd29ab2c08600b90bc22db24666e80a`.
The five retained data fields are numeric and complete in all 6,607 rows. Row number is a source-file reference, not a student identifier.
Exam_Score is excluded from PCA. Needs_Support is computed solely for post-hoc coloring using the teaching threshold Exam_Score < 65.

## Interpretation

The left plot shows PC1–PC3 from a single four-dimensional PCA and discards PC4. The right shows PC1–PC2 and discards PC3 and PC4. The full spectrum and coefficient matrix include all four PCs. Changing point display count does not change the fitted model.

With Z-score, the first two PCs retain approximately 51.4056% variance, three retain 76.1396%, and 95% requires all four. Without Z-score these are approximately 89.9641%, 99.4314%, and k=3. This is an exploratory full-dataset illustration. Fit scaler and PCA on training data only when assessing a predictive model.

The case study is framed as "when PCA does not help":

- The four features are almost uncorrelated (max |r| ≈ 0.025). With Z-score the eigenvalues (1.037, 1.019, 0.989, 0.954) all lie inside the Marchenko–Pastur noise band for N = 6,607, d = 4 ([0.951, 1.050]), so PC directions are essentially arbitrary. The page shows the correlation matrix and a seeded 200-replicate bootstrap of PC direction angles, and warns against interpreting unstable coefficients.
- Without Z-score each PC is nearly one original feature (PC1 ≈ Previous_Scores, PC2 ≈ Attendance, PC3 ≈ Hours_Studied, PC4 ≈ Sleep_Hours): the high retained variance comes from measurement scale.
- Pearson correlation between each PC score and Exam_Score is shown post hoc; with Z-score PC3 has r ≈ 0.70 while PC1 has r ≈ −0.07, illustrating that variance ranking is not label relevance.
- The 2D score plot uses equal scaling on both axes; the Exam_Score colour scale is clipped at the 1st–99th percentiles (one source row has Exam_Score = 101).

Covariance and reconstruction SSE/N use population (1/N) normalization. Standard deviation matches StandardScaler's population convention; sklearn PCA explained_variance_ uses 1/(N-1), which does not alter explained variance ratios.

## Numerical checks

Run `node tests/pca-math.test.cjs` (no package install required). Eigenvalues are checked against independent NumPy eigvalsh results for centered and standardized data; tests also verify orthonormality, reconstruction residuals for k=1..4, full-dimensional recovery and constant-input behavior.

## Preview

Run `python3 -m http.server 8765` in this directory and open http://localhost:8765/student.html.
