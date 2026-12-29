# Sleep Sensor Clustering with K-means and PCA

An exploratory machine-learning workflow for clustering sleep-related sensor
records using respiration, movement and sleep-stage values. Implements
reproducible K-means clustering, principal component analysis (PCA),
cluster summaries, CSV export, and 2D/3D visualization.

**Research prototype, not a clinical tool.** Clusters are unsupervised
groups, not clinically validated sleep stages or diagnoses. The original
dataset is not included.

## Method

```mermaid
flowchart TD
    A[CSV records] --> B[Select numeric input features]
    B --> C[Optional standard scaling]
    C --> D[Feature-space K-means]
    C --> P[Two-component PCA]
    P --> E[Optional PCA-space K-means]
    D --> V[PCA projection of assigned clusters]
    E --> V
    V --> Z[Cluster summaries, CSV and charts]
```

The supplied notebook's main experiment fits K-means using the three named
features; the package preserves those default settings:

| Parameter | Default |
|---|---|
| Features | Respiration, Movement, Sleepstage |
| Time | Excluded |
| Clusters | 4 |
| Initialization seed | 0 |
| Number of initializations | 5 |
| Scaling | None (explicit opt-in standardization) |
| Fitting space | Original features |
| PCA dimensions | 2 |

PCA is fitted only to the selected features. By default it visualizes the
same feature-space K-means assignments. Alternatively, choose PCA-space
K-means to perform a separate experiment using the two principal components.
Both modes use an explicit seed and initialization count.

### Important interpretation

With the default feature set, sleep-stage codes are treated as numerical
inputs, as in the original notebook. If they are externally assigned labels
and you want to discover or evaluate sleep stages from sensor readings, use
only **Respiration and Movement** for fitting (see the feature-selection
example below). Do not interpret cluster IDs as sleep-stage labels, or use
an included sleep-stage feature as independent ground truth. K-means is
sensitive to units, scaling and outliers; try standard scaling as a separate
configuration and report your choice. The workflow ignores temporal order
and does not perform time-series clustering.

## Installation

From the extracted repository root, create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

On Linux/macOS:

```bash
source .venv/bin/activate
```

Install the project and notebook dependencies:

```bash
python -m pip install -r requirements.txt
```

Optional interactive 3D plots:

```bash
python -m pip install -e ".[interactive]"
```

## Quick start

The demonstration uses **synthetic**, randomly generated groups to illustrate
the software workflow. These are NOT real sensor measurements, validated
physiological ranges or scientific evaluation results.

```bash
python -m sleep_cluster --demo --output-dir results/demo
```

To run the original feature-space configuration against your authorized CSV:

```bash
python -m sleep_cluster --input data/Data_File_3.csv --output-dir results/experiment_1
```

For a separate standardized PCA-space experiment:

```bash
python -m sleep_cluster --input data/Data_File_3.csv --scale --cluster-space pca --output-dir results/pca_experiment
```

To exclude stage codes from the clustering features:

```bash
python -m sleep_cluster --input data/Data_File_3.csv --features Respiration Movement --scale --output-dir results/sensors_only
```

A 3D feature plot is generated when exactly three features are selected.
Add `--interactive` (with Plotly installed) to generate a standalone HTML
3D scatterplot. Use `python -m sleep_cluster --help` for all parameters.

### Jupyter Notebook

Launch Jupyter in the same environment where the project is installed:

```bash
jupyter lab
```

Open `notebooks/sleep_sensor_clustering.ipynb`. The default notebook demonstrates
the method with synthetic data; set `USE_DEMO = False` and update `DATA_FILE`
to analyze your own data. Select the features, scaling and fitting space
before running.

### Python API

```python
from sleep_cluster.clustering import Config, read_dataset, fit_clustering
from sleep_cluster.workflow import export_results

data = read_dataset("data/Data_File_3.csv")
cfg = Config(n_clusters=4, random_state=0, n_init=5)
result = fit_clustering(data, cfg)
export_results(result, "results/experiment_1")
```

## Output files

| File | Content |
|---|---|
| `cluster_labels.csv` | Selected input features and exactly one Cluster_Labels column |
| `cluster_centers.csv` | Cluster means in original feature units and record counts |
| `pca_coordinates.csv` | Two PCA coordinates and cluster IDs |
| `run_metadata.json` | Parameters, dependency versions, inertia, sample silhouette and explained variance |
| `pca_clusters.png` | Two-dimensional PCA scatterplot with projected cluster means |
| `feature_clusters_3d.png` | Three-feature scatterplot (if applicable) |
| `feature_clusters_3d.html` | Optional interactive Plotly scatterplot |

All models fit the entire input dataset. Plots may show a deterministic
sample (maximum 10,000 records by default). Cluster means use all records.
Inertia and silhouette are calculated in the K-means fitting space;
the silhouette is sampled at up to 2,000 records and may be unavailable.
Do not compare inertia across different feature scales or dimensions as if
they were directly equivalent.

## Illustrative visualization

These figures were generated from the synthetic demonstration, not from the
original research measurements.

![Synthetic demonstration of K-means clusters projected into PCA space](examples/synthetic_pca.png)

![Synthetic three-feature cluster visualization](examples/synthetic_3d.png)

## Repository structure

```text
src/sleep_cluster/          Clustering, data handling, visualization, CLI
notebooks/                  Interactive workflow
tests/                      Automated tests
data/                       Authorized datasets (ignored)
results/                    Generated outputs (ignored)
examples/                   Synthetic demonstration data and figures
pyproject.toml              Package configuration
requirements.txt            Notebook installation
PUBLISHING.md               GitHub publishing checklist
VALIDATION.md               Validation scope and original-notebook changes
```

## Testing

```bash
python -m unittest discover -s tests -v
```

Tests cover feature selection, label exclusion, seeded clustering, scaling,
PCA, prediction, missing data, export and plotting on artificial inputs.
See VALIDATION.md for details and the environment used during packaging.

## Scientific limitations

- K-means uses Euclidean distance; numerical scales, categorical encodings and
  initializations can affect cluster assignments.
- Sleep-stage codes may be categorical or ordinal. No meaning or clinical
  validity is assumed for them in this repository.
- PCA maximizes explained variance, not cluster separation.
- Static clustering ignores time dependencies and does not estimate
  transitions between sleep stages or diagnose any condition.
- Cluster labels are arbitrary identifiers, not an ordering or ground truth.
- Results on synthetic data are only software demonstrations. No performance
  claim is made for the original dataset.
- Only authorized data should be used; exported CSV files and interactive
  HTML can contain underlying sensitive values. Never publish them without
  an appropriate data-sharing review.

## Attribution and licensing

Confirm the full author/contributor list and rights to release the code
before making the repository public. No software license is selected in
this package; once authorized, add the chosen license and verified citation
metadata. Third-party dependencies retain their own licenses.
