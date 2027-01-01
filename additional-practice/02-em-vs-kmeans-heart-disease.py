"""
Aim: Cluster Heart Disease data with the EM algorithm (Gaussian Mixture)
     and k-Means, and comment on the quality of the clustering.
Course: 241AI005 Machine Learning (Aditya University, CSE) - Additional

Data: ../datasets/heart_disease.csv (150 rows; features age, trestbps,
chol, thalach, oldpeak; target 1 = heart disease, 0 = no disease).
It is a deterministically generated (seed 42), realistic synthetic dataset
in the style of the UCI Heart Disease dataset -- suitable for a lab
exercise, NOT for clinical use. The target is used only AFTER clustering
to judge cluster quality; clustering itself is unsupervised.

EM (GaussianMixture): fits soft, elliptical Gaussian clusters via
Expectation-Maximization. k-Means: hard assignment to nearest centroid,
assumes roughly spherical, equal-sized clusters.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, confusion_matrix

# 1. Load data (path relative to this script)
DATA = Path(__file__).resolve().parent.parent / "datasets" / "heart_disease.csv"
df = pd.read_csv(DATA)
features = ["age", "trestbps", "chol", "thalach", "oldpeak"]
X, y_true = df[features].values, df["target"].values
print("Dataset:", DATA.name, "| rows:", len(df), "| features:", features)
print("Actual target counts (0=no disease, 1=disease):",
      {int(k): int(v) for k, v in zip(*np.unique(y_true, return_counts=True))})

# 2. Scale features -- both algorithms use distances/probabilities in
#    feature space, so e.g. chol (~250) must not dominate oldpeak (~1).
X_scaled = StandardScaler().fit_transform(X)

# 3. Choosing k: silhouette score (higher = better separated, -1..1)
print("\nSilhouette score by k:")
for k in range(2, 7):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X_scaled)
    gm = GaussianMixture(n_components=k, random_state=42).fit(X_scaled)
    print(f"  k={k}: k-Means={silhouette_score(X_scaled, km.labels_):.4f}  "
          f"EM={silhouette_score(X_scaled, gm.predict(X_scaled)):.4f}")
print("k=2 is used below because the medical question is binary "
      "(disease / no disease), even if another k scores slightly higher.")

def evaluate(name, labels):
    """Silhouette, cluster sizes, and agreement with true target.
    Cluster ids are arbitrary, so try both label alignments and keep the
    better one (purity/accuracy after alignment)."""
    sil = silhouette_score(X_scaled, labels)
    sizes = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    acc_direct = (labels == y_true).mean()
    acc_flipped = ((1 - labels) == y_true).mean()
    aligned = labels if acc_direct >= acc_flipped else 1 - labels
    acc = max(acc_direct, acc_flipped)
    print(f"\n{name}")
    print(f"  Silhouette score      : {sil:.4f}")
    print(f"  Cluster sizes         : {sizes}")
    print(f"  Agreement with target : {acc:.4f} (after label alignment)")
    print("  Confusion matrix (rows=actual target, cols=aligned cluster):")
    print(confusion_matrix(y_true, aligned))
    return sil, acc

# 4. Cluster with k=2 using both algorithms
kmeans = KMeans(n_clusters=2, n_init=10, random_state=42).fit(X_scaled)
em = GaussianMixture(n_components=2, covariance_type="full",
                     random_state=42).fit(X_scaled)
km_sil, km_acc = evaluate("k-Means (k=2)", kmeans.labels_)
em_labels = em.predict(X_scaled)
em_sil, em_acc = evaluate("EM / GaussianMixture (k=2)", em_labels)

# EM also gives soft membership probabilities -- a key advantage.
proba = em.predict_proba(X_scaled)
print(f"\nEM soft assignments: mean max-probability = {proba.max(axis=1).mean():.4f} "
      f"({(proba.max(axis=1) < 0.7).sum()} of {len(df)} patients are uncertain, "
      "max-prob < 0.70) -- k-Means cannot express this uncertainty.")

# 5. What do the clusters look like medically? (original units, EM clusters)
df["em_cluster"] = em_labels
print("\nMean feature values per EM cluster:")
print(df.groupby("em_cluster")[features + ["target"]].mean().round(2).to_string())

# 6. Comment on quality (generated from the measured numbers above)
better = "EM (GaussianMixture)" if (em_acc, em_sil) >= (km_acc, km_sil) else "k-Means"
print("\nCOMMENT ON QUALITY OF CLUSTERING:")
print(f"  Both methods recover a meaningful disease-like grouping without "
      f"using the label (agreement: k-Means {km_acc:.2%}, EM {em_acc:.2%}; "
      f"silhouette: k-Means {km_sil:.3f}, EM {em_sil:.3f}). Silhouette values "
      "are modest because healthy and diseased patients overlap in feature "
      "space -- there is no clean gap, so no clustering can separate them "
      f"perfectly. On these measures {better} performs better here. "
      "EM additionally models elliptical clusters of different sizes/"
      "orientations and gives soft probabilities (useful for borderline "
      "patients), while k-Means is simpler, faster and assumes spherical "
      "equal clusters. For supervised diagnosis a classifier (e.g. Random "
      "Forest / Logistic Regression) trained on labelled data would be "
      "preferred; clustering is for discovering structure without labels.")
