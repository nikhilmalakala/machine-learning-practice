"""
Aim:
    To demonstrate (a) bias and variance using polynomial degrees and
    decision-tree depth, (b) removing duplicate records from a dataset,
    and (c) K-fold cross validation for reliable model evaluation.

Course : 241AI005 - Machine Learning (Unit IV)
Student: Nikhil, Aditya University, CSE

Theory:
    Total error = Bias^2 + Variance + Irreducible noise
      - High bias  -> model too simple -> UNDERFITTING
                      (poor on both train and test data)
      - High variance -> model too complex -> OVERFITTING
                      (great on train, poor on unseen test data)
    Cross validation estimates test performance more reliably than a
    single train/test split by rotating which fold is used for testing.
"""

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(42)

# ======================================================================
# PART A: Bias vs Variance with polynomial regression
# ======================================================================
print("=" * 68)
print("PART A: BIAS vs VARIANCE (polynomial regression on y = sin(x))")
print("=" * 68)

# True pattern is a sine curve; we only see noisy samples of it.
# Only 30 points, so a very flexible model can memorise the noise.
X = np.sort(rng.uniform(0, 10, 30)).reshape(-1, 1)
y = np.sin(X).ravel() + rng.normal(0, 0.3, 30)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

print(f"{'Degree':<8}{'Train MSE':<14}{'Test MSE':<14}Diagnosis")
print("-" * 68)
for degree in [1, 3, 5, 15]:
    # StandardScaler keeps high-degree polynomial terms numerically stable.
    model = make_pipeline(PolynomialFeatures(degree), StandardScaler(),
                          LinearRegression())
    model.fit(X_train, y_train)
    train_mse = mean_squared_error(y_train, model.predict(X_train))
    test_mse = mean_squared_error(y_test, model.predict(X_test))

    if degree == 1:
        diagnosis = "UNDERFIT - high bias (straight line cannot follow sin curve)"
    elif degree == 15:
        diagnosis = "OVERFIT - high variance (memorises noise)"
    else:
        diagnosis = "Good balance of bias and variance"
    print(f"{degree:<8}{train_mse:<14.4f}{test_mse:<14.4f}{diagnosis}")

print("\nObservation: as degree grows, train error keeps falling, but test")
print("error first falls (less bias) and then rises sharply (more variance).")

# Same idea with decision-tree depth
print("\nSame demonstration with Decision Tree depth:")
print(f"{'Max depth':<12}{'Train MSE':<14}{'Test MSE':<14}Diagnosis")
print("-" * 68)
for depth in [1, 3, None]:
    tree = DecisionTreeRegressor(max_depth=depth, random_state=42)
    tree.fit(X_train, y_train)
    train_mse = mean_squared_error(y_train, tree.predict(X_train))
    test_mse = mean_squared_error(y_test, tree.predict(X_test))
    label = str(depth) if depth is not None else "None (full)"
    if depth == 1:
        diagnosis = "UNDERFIT - high bias"
    elif depth is None:
        diagnosis = "OVERFIT - train MSE = 0 (memorised), test MSE much higher"
    else:
        diagnosis = "Reasonable depth"
    print(f"{label:<12}{train_mse:<14.4f}{test_mse:<14.4f}{diagnosis}")

# ======================================================================
# PART B: Removing duplicate records
# ======================================================================
print("\n" + "=" * 68)
print("PART B: REMOVING DUPLICATES")
print("=" * 68)

students = pd.DataFrame({
    "roll_no": [101, 102, 103, 102, 104, 105, 101, 106],
    "name": ["Asha", "Ravi", "Meena", "Ravi", "Kiran", "Divya", "Asha", "Arun"],
    "branch": ["CSE", "ECE", "CSE", "ECE", "MECH", "CSE", "CSE", "EEE"],
    "marks": [88, 76, 92, 76, 64, 81, 88, 73],
})
print("Original data (note rows 1=3 and 0=6 are exact duplicates):")
print(students.to_string(index=False))
print(f"\nRows before: {len(students)}, "
      f"duplicated rows: {students.duplicated().sum()}")

cleaned = students.drop_duplicates().reset_index(drop=True)
print("\nAfter drop_duplicates() (keeps the first occurrence):")
print(cleaned.to_string(index=False))
print(f"\nRows after: {len(cleaned)}")

# Duplicates can also be judged on a subset of columns only
by_roll = students.drop_duplicates(subset=["roll_no"], keep="first")
print(f"\nRows after drop_duplicates(subset=['roll_no']): {len(by_roll)}")
print("(Useful when the same student appears twice with slightly")
print(" different details - the roll number alone identifies a duplicate.)")
print("\nWhy it matters: duplicates leak the same record into train and test")
print("sets, inflate accuracy, and bias the model towards repeated rows.")

# ======================================================================
# PART C: K-fold cross validation
# ======================================================================
print("\n" + "=" * 68)
print("PART C: CROSS VALIDATION (5-fold, Iris dataset)")
print("=" * 68)

iris = load_iris()
X_iris, y_iris = iris.data, iris.target

classifier = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)

scores = cross_val_score(classifier, X_iris, y_iris, cv=5, scoring="accuracy")
print("Accuracy on each of the 5 folds:")
for i, score in enumerate(scores, start=1):
    print(f"  Fold {i}: {score:.4f}")
print(f"\nMean CV accuracy: {scores.mean():.4f}")
print(f"Std deviation   : {scores.std():.4f}  (small std = stable model)")
print(f"\nReported as: {scores.mean():.4f} +/- {scores.std():.4f}")

print("\nWhy cross validation? A single train/test split can be lucky or")
print("unlucky depending on which rows land in the test set. Averaging")
print("over 5 folds uses every row for testing exactly once, giving a")
print("more trustworthy estimate - important for small datasets.")
