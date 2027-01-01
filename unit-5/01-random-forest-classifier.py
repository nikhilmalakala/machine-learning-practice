"""
Aim: Implement a Random Forest classifier and study feature importances
     and the effect of the number of trees (n_estimators).
Course: 241AI005 Machine Learning (Aditya University, CSE) - Unit V

Dataset choice: sklearn Wine dataset (178 samples, 13 chemical features,
3 wine cultivars). It is small, clean, multi-class and its named features
make feature-importance interpretation meaningful for a lab record --
unlike Digits (64 pixel features, hard to interpret). No download needed.
"""
from sklearn.datasets import load_wine
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# 1. Load data
wine = load_wine()
X, y = wine.data, wine.target
print("Dataset: Wine | samples:", X.shape[0], "| features:", X.shape[1])
print("Classes:", [str(c) for c in wine.target_names])

# 2. Train/test split (stratified keeps class proportions in both sets)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y)

# 3. Effect of n_estimators: more trees -> usually steadier/better accuracy,
#    at the cost of training time. Random Forest needs no feature scaling.
print("\nEffect of n_estimators:")
for n in [1, 10, 50, 100, 300]:
    m = RandomForestClassifier(n_estimators=n, random_state=42)
    m.fit(X_train, y_train)
    print(f"  n_estimators={n:4d}  test accuracy = {accuracy_score(y_test, m.predict(X_test)):.4f}")

# 4. Final model with 100 trees
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("\nFinal model (n_estimators=100)")
print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
print("\nClassification report:\n",
      classification_report(y_test, y_pred, target_names=wine.target_names))
print("Confusion matrix (rows=actual, cols=predicted):\n",
      confusion_matrix(y_test, y_pred))

# 5. Feature importances: how much each feature reduced impurity, averaged
#    over all trees. Sorted most -> least important.
print("\nFeature importances (sorted):")
for name, imp in sorted(zip(wine.feature_names, model.feature_importances_),
                        key=lambda t: t[1], reverse=True):
    print(f"  {name:30s} {imp:.4f}  {'#' * int(imp * 100)}")

# 6. Sample prediction
print("\nSample prediction for first test sample:")
print("  Actual:", wine.target_names[y_test[0]],
      "| Predicted:", wine.target_names[y_pred[0]])
print("\nConclusion: Random Forest (bagged decision trees + random feature "
      "subsets) gives high accuracy without scaling, and feature importances "
      "show which chemical properties best separate the cultivars.")
