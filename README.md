# GMM Clustering with EM Algorithm

This project implements **Gaussian Mixture Model (GMM)** clustering using the **Expectation-Maximization (EM)** algorithm for model-based clustering on multi-dimensional datasets. It automatically selects the optimal number of components using **BIC/AIC** information criteria and provides probabilistic cluster assignments.

---

## 📊 Dataset

**Recommended Dataset: Iris Dataset**

Download the Iris dataset (4 numeric features: sepal length, sepal width, petal length, petal width):

**Download Link:**
```
https://raw.githubusercontent.com/uiuc-cse/data-fa14/gh-pages/data/iris.csv
```

**Steps:**
1. Right-click the link above and select "Save Link As..."
2. Save the file as `iris.csv` in the project folder: `c:\Users\ASUS\Desktop\New folder\eda-mbc-em\`

**Alternative datasets** (also work):
- Wine Quality: https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv
- Mall Customers: https://raw.githubusercontent.com/SteffiPeTaffy/machineLearningAZ/master/Machine%20Learning%20A-Z%20Template%20Folder/Part%204%20-%20Clustering/Section%2025%20-%20Hierarchical%20Clustering/Mall_Customers.csv

---

## 🛠️ Installation

### Prerequisites
- Python 3.7 or higher
- pip package manager

### Install Required Packages

Open a terminal/command prompt and run:

```bash
pip install numpy pandas scikit-learn matplotlib seaborn openpyxl
```

Or use the requirements file (create one if needed):

```bash
pip install -r requirements.txt
```

**requirements.txt:**
```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
seaborn>=0.11.0
openpyxl>=3.0.0
```

---

## 🚀 How to Run

### Basic Usage

Navigate to the project folder and run:

```bash
cd "c:\Users\ASUS\Desktop\New folder\eda-mbc-em"
python gmm_em_clustering.py --input iris.csv
```

### Advanced Usage

Specify maximum number of components and output directory:

```bash
python gmm_em_clustering.py --input iris.csv --max-components 8 --outdir results
```

### Command-Line Arguments

| Argument | Short | Required | Default | Description |
|----------|-------|----------|---------|-------------|
| `--input` | `-i` | Yes | - | Path to CSV or XLSX file |
| `--max-components` | `-k` | No | 6 | Maximum number of components to try (K) |
| `--outdir` | `-o` | No | `.` | Output directory for results |

### Example Commands

```bash
# Run with default settings
python gmm_em_clustering.py -i iris.csv

# Try up to 10 components
python gmm_em_clustering.py -i iris.csv -k 10

# Save results to 'output' folder
python gmm_em_clustering.py -i iris.csv -o output

# Use Excel file
python gmm_em_clustering.py -i data.xlsx -k 5
```

---

## 📈 Output Files

The script generates the following outputs:

### 1. Console Output
- **Model Selection Summary**: AIC, BIC, and Silhouette scores for each K
- **Optimal K**: Selected by minimum BIC
- **Cluster Statistics**: Size, means, and covariance matrices

### 2. CSV File
**`gmm_clustered_output.csv`**
- Original data with cluster assignments
- Posterior probabilities for each component
- Columns: `gmm_label`, `prob_comp_0`, `prob_comp_1`, etc.

### 3. Plots

**`aic_bic.png`**
- AIC and BIC values across different K
- Lower values indicate better fit

**`silhouette.png`**
- Silhouette scores for K ≥ 2
- Higher values indicate better-defined clusters

**`clusters_pca.png`**
- 2D PCA projection of clusters
- Color-coded by cluster assignment

**`gmm_ellipses_pca.png`**
- Gaussian component ellipses in PCA space
- Shows cluster centers and spread

---

## 🧠 Interpretation Guide

### Model Selection
- **BIC (Bayesian Information Criterion)**: Penalizes model complexity; select K with minimum BIC
- **AIC (Akaike Information Criterion)**: Less penalty than BIC; may favor more components
- **Silhouette Score**: Measures cluster separation; higher is better (range: -1 to 1)

### Probabilistic Results
- **Posterior Probabilities**: Soft assignments showing uncertainty
  - Values near 1.0: High confidence
  - Values near 0.5: Uncertain (point is between clusters)
- **Cluster Means**: Centroid of each Gaussian component in original feature space
- **Covariance Matrices**: Shape and orientation of each cluster
  - Diagonal values: Variance in each dimension
  - Off-diagonal: Correlation between features

### Example Interpretation (Iris Dataset)
If optimal K = 3:
- **Component 0**: Setosa species (small petals)
- **Component 1**: Versicolor species (medium petals)
- **Component 2**: Virginica species (large petals)

Check posterior probabilities to identify borderline samples between species.

---

## 📝 Example Output

```
Tried K = [1, 2, 3, 4, 5, 6]
AIC: [561.4 234.5 189.2 201.7 215.8 230.3]
BIC: [576.9 258.7 222.1 243.2 266.0 289.1]
Silhouette (K>=2): [nan 0.681 0.726 0.645 0.589 0.541]
Selected K by BIC: 3

Cluster sizes:
  Cluster 0: 50 points
  Cluster 1: 62 points
  Cluster 2: 38 points

Cluster means (original feature space):
   sepal_length  sepal_width  petal_length  petal_width
0          5.01         3.42          1.46         0.24
1          5.89         2.76          4.21         1.31
2          6.85         3.08          5.72         2.05
```

---

## 🔧 Troubleshooting

**Error: No numeric columns found**
- Ensure your dataset has at least one numeric column
- Remove or handle non-numeric columns (e.g., 'species' labels)

**Error: Unsupported file type**
- Use CSV or XLSX format
- Check file extension matches actual format

**Poor clustering results**
- Try different `--max-components` values
- Check if data needs preprocessing (e.g., remove outliers)
- Consider feature scaling (automatically done by script)

**Plots not showing**
- Check that matplotlib backend is configured
- Plots are saved as PNG files even if not displayed

---

## 📚 References

- Scikit-learn GMM: https://scikit-learn.org/stable/modules/mixture.html
- EM Algorithm: Dempster, Laird, Rubin (1977)
- BIC: Schwarz (1978), AIC: Akaike (1974)

---

## 📄 License

This project is provided as-is for educational purposes.

---

## 👤 Author

Generated for multi-dimensional clustering analysis with probabilistic interpretation.
