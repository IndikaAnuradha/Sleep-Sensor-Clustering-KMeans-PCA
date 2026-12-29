# Packaging validation

Completed in a Python 3.12 environment using NumPy 2.3.5, pandas 2.2.3,
scikit-learn 1.8.0 and Matplotlib 3.10.8:

- Compiled all project Python files and notebook code cells.
- Passed 12 automated tests on synthetic data.
- Confirmed the default clustering labels match a direct feature-space
  KMeans(n_clusters=4, random_state=0, n_init=5) fit in the test environment.
- Ran the CLI end to end with 400 artificial records (four clusters).
- Verified the CSV exports, metadata, cluster means and static plots.
- Built and installed the Python package wheel locally and ran the notebook
  code cells sequentially using the installed package and artificial data.
- Cleared notebook outputs and removed saved research data, local paths,
  notebook installation logs and cached interactive visualization payloads.

Not verified: the original `Data_File_3.csv` was not supplied; no original
research results were reproduced. Optional Plotly is not installed in the
validation environment, and its interactive 3D function was not run.
The GitHub Actions configuration has not been executed on GitHub.

## Changes from the original notebook

- Retained the original three input feature names, four clusters, seed 0,
  five initializations and no scaling as the feature-space defaults.
- Explicitly select features before adding output labels, and reuse fitted
  transforms for later predictions to prevent extra-feature mismatches.
- PCA no longer includes cluster labels. PCA-space clustering remains an
  explicit alternative rather than overwriting the original model.
- Added optional standard scaling, numeric-data validation, consistent
  seeded plotting, cluster counts and sampled silhouette score.
- Replaced unlabeled 3D axes with named feature axes and color-coded clusters.
- Removed the triangulated surface: independent observations do not
  establish a continuous surface or meaningful ordering. Removed Mayavi
  because the original saved output showed a VTK/TVTK incompatibility;
  retained optional Plotly interactive scatter and standard Matplotlib plots.
- The repository carries only artificial example measurements. No license
  or author list is selected without verification.
