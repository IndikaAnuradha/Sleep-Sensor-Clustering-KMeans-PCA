# Publishing on GitHub

Suggested repository name: `Sleep-Sensor-Clustering-KMeans-PCA`

Suggested description (under 200 characters):

> Exploratory clustering of respiration, movement and sleep-stage data using K-means and PCA, with configurable preprocessing, cluster summaries, CSV export and 2D/3D visualization.

Suggested topics: `kmeans`, `pca`, `clustering`, `unsupervised-learning`,
`sleep-data`, `scikit-learn`, `data-visualization`, `jupyter-notebook`.

Before publishing, verify authorship and permission, choose a license if
authorized, and complete citation information. Confirm that no original
participant data, local paths or private results have been added.

Extract the ZIP and upload the contents of the project folder (including
hidden files and directories) into the new repository. Alternatively, create
an empty GitHub repository and run the following commands from the extracted
project root. Replace YOUR_USERNAME with your GitHub account name.

```bash
git init
git add .
git status
git commit -m "Initial release of sleep sensor clustering workflow"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/Sleep-Sensor-Clustering-KMeans-PCA.git
git push -u origin main
```

Do not store your GitHub credentials in the repository. After publishing,
check the README, notebook preview and automated test workflow.
