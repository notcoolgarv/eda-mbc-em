"""
GMM clustering with EM, model selection by BIC/AIC, and outputs.

Usage:
  python gmm_em_clustering.py --input iris.csv --max-components 6

Requires:
  pip install numpy pandas scikit-learn matplotlib seaborn openpyxl
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import seaborn as sns

def load_data(path):
    ext = os.path.splitext(path)[1].lower()
    if ext in ('.csv',):
        df = pd.read_csv(path)
    elif ext in ('.xls', '.xlsx'):
        df = pd.read_excel(path)
    else:
        raise ValueError("Unsupported file type: " + ext)
    return df

def select_numeric(df):
    numeric = df.select_dtypes(include=[np.number])
    if numeric.shape[1] == 0:
        raise ValueError("No numeric columns found for clustering.")
    return numeric

def fit_gmms(X, k_range, covariance_type='full', random_state=0, n_init=5):
    models = {}
    aics = []
    bics = []
    silhouettes = []
    for k in k_range:
        gm = GaussianMixture(n_components=k, covariance_type=covariance_type,
                             random_state=random_state, n_init=n_init)
        gm.fit(X)
        models[k] = gm
        aics.append(gm.aic(X))
        bics.append(gm.bic(X))
        if k >= 2:
            labels = gm.predict(X)
            silhouettes.append(silhouette_score(X, labels))
        else:
            silhouettes.append(np.nan)
    return models, np.array(aics), np.array(bics), np.array(silhouettes)

def plot_model_selection(k_range, aics, bics, silhouettes, outdir):
    plt.figure(figsize=(8,5))
    plt.plot(k_range, aics, marker='o', label='AIC')
    plt.plot(k_range, bics, marker='o', label='BIC')
    plt.xlabel('Number of components (K)')
    plt.ylabel('Information Criterion')
    plt.title('Model selection (AIC / BIC)')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'aic_bic.png'), dpi=150)
    plt.close()

    plt.figure(figsize=(8,4))
    plt.plot(k_range, silhouettes, marker='o', color='C2')
    plt.xlabel('Number of components (K)')
    plt.ylabel('Silhouette score (K>=2)')
    plt.title('Silhouette score by K')
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'silhouette.png'), dpi=150)
    plt.close()

def plot_clusters_pca(X, df_orig, gm, outdir):
    pca = PCA(n_components=2, random_state=0)
    X2 = pca.fit_transform(X)
    labels = gm.predict(X)
    probs = gm.predict_proba(X)
    df_vis = pd.DataFrame(X2, columns=['PC1','PC2'])
    df_vis['cluster'] = labels.astype(str)
    plt.figure(figsize=(8,6))
    sns.scatterplot(data=df_vis, x='PC1', y='PC2', hue='cluster', palette='tab10', s=50, alpha=0.8)
    plt.title('GMM clusters (PCA projection)')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'clusters_pca.png'), dpi=150)
    plt.close()

    # draw ellipses for components in PCA space
    from matplotlib.patches import Ellipse
    means = pca.transform(gm.means_)
    covs = []
    for k in range(gm.n_components):
        cov = gm.covariances_[k]
        # project covariance into PCA space: P * cov * P^T
        cov2 = pca.components_.dot(cov).dot(pca.components_.T)
        covs.append(cov2)
    plt.figure(figsize=(8,6))
    ax = plt.gca()
    sns.scatterplot(x=X2[:,0], y=X2[:,1], hue=labels, palette='tab10', s=40, alpha=0.6, legend=False)
    for k, (mu, cov) in enumerate(zip(means, covs)):
        vals, vecs = np.linalg.eigh(cov)
        order = vals.argsort()[::-1]
        vals = vals[order]
        vecs = vecs[:, order]
        angle = np.degrees(np.arctan2(vecs[1,0], vecs[0,0]))
        width, height = 2 * np.sqrt(vals)  # 1 std dev
        ell = Ellipse(xy=mu, width=width, height=height, angle=angle, edgecolor='k', fc='none', lw=1.5)
        ax.add_patch(ell)
        ax.text(mu[0], mu[1], str(k), fontsize=12, weight='bold')
    plt.title('GMM component ellipses (PCA)')
    plt.tight_layout()
    plt.savefig(os.path.join(outdir, 'gmm_ellipses_pca.png'), dpi=150)
    plt.close()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', '-i', required=True, help='Input CSV or XLSX file (e.g., iris.csv)')
    parser.add_argument('--outdir', '-o', default='.', help='Output directory')
    parser.add_argument('--max-components', '-k', type=int, default=6, help='Max K to try (>=1)')
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    df = load_data(args.input)
    numeric = select_numeric(df)
    X_raw = numeric.values
    scaler = StandardScaler()
    X = scaler.fit_transform(X_raw)

    k_range = list(range(1, max(2, args.max_components + 1)))
    models, aics, bics, silhouettes = fit_gmms(X, k_range, n_init=10, random_state=42)

    # Select best by BIC
    best_idx = np.argmin(bics)
    best_k = k_range[best_idx]
    best_gm = models[best_k]

    # Print summary
    print("Tried K =", k_range)
    print("AIC:", np.round(aics, 1))
    print("BIC:", np.round(bics, 1))
    print("Silhouette (K>=2):", np.round(silhouettes, 3))
    print(f"Selected K by BIC: {best_k}")

    # Fit final and compute responsibilities
    responsibilities = best_gm.predict_proba(X)
    labels = responsibilities.argmax(axis=1)
    df_out = df.copy()
    df_out['gmm_label'] = labels
    # add posterior prob columns
    for j in range(best_k):
        df_out[f'prob_comp_{j}'] = responsibilities[:, j]
    out_csv = os.path.join(args.outdir, 'gmm_clustered_output.csv')
    df_out.to_csv(out_csv, index=False)
    print("Saved clustered output to:", out_csv)

    # Print cluster stats
    print("\nCluster sizes:")
    unique, counts = np.unique(labels, return_counts=True)
    for u,c in zip(unique, counts):
        print(f"  Cluster {u}: {c} points")
    print("\nCluster means (original feature space):")
    means_orig = scaler.inverse_transform(best_gm.means_)
    # show as DataFrame
    means_df = pd.DataFrame(means_orig, columns=numeric.columns)
    means_df.index.name = 'component'
    print(means_df)

    print("\nCovariance matrices (per component, in original feature space):")
    for k in range(best_k):
        # cov in standardized space -> convert to original space: S^{-1} * cov * S^{-1} where S is diag(std)
        s = scaler.scale_
        cov_std = best_gm.covariances_[k]
        cov_orig = np.diag(s).dot(cov_std).dot(np.diag(s))
        print(f"\nComponent {k} covariance:\n", np.round(cov_orig, 4))

    # Plot model selection and clusters
    plot_model_selection(k_range, aics, bics, silhouettes, args.outdir)
    plot_clusters_pca(X, df, best_gm, args.outdir)
    print("Saved plots to", os.path.abspath(args.outdir))
    print("Done.")

if __name__ == '__main__':
    main()
