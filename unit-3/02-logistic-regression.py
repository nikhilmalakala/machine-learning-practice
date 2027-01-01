"""
Aim:
    To implement Logistic Regression for a real-world binary classification
    problem (predicting whether a student will pass or fail), and evaluate
    it using accuracy, precision, recall, F1-score and a confusion matrix.

Course : 241AI005 - Machine Learning (Unit III)
Student: Nikhil, Aditya University, CSE

Theory:
    Logistic regression passes a linear combination of features through the
    sigmoid function, giving a probability between 0 and 1:
        P(pass) = 1 / (1 + exp(-(b0 + b1*x1 + b2*x2 + ...)))
    If the probability is >= 0.5 the student is predicted to pass.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ----------------------------------------------------------------------
# 1. Create a realistic student dataset (deterministic)
# ----------------------------------------------------------------------
rng = np.random.default_rng(42)
n = 400

study_hours = np.round(rng.uniform(0.5, 10.0, n), 1)      # hours per day
attendance_pct = np.round(rng.uniform(35, 100, n), 1)     # attendance %
previous_score = np.round(rng.uniform(20, 98, n), 1)     # last exam %
sleep_hours = np.round(rng.uniform(4.0, 9.5, n), 1)      # hours per night
assignments_done = rng.integers(0, 11, n)                 # out of 10

# Hidden "true" pass probability: more study/attendance/marks -> more likely
log_odds = (
    -9.0
    + 0.55 * study_hours
    + 0.045 * attendance_pct
    + 0.035 * previous_score
    + 0.25 * sleep_hours
    + 0.30 * assignments_done
)
pass_probability = 1 / (1 + np.exp(-log_odds))
passed = (rng.uniform(0, 1, n) < pass_probability).astype(int)  # 1 = pass, 0 = fail

df = pd.DataFrame({
    "study_hours": study_hours,
    "attendance_pct": attendance_pct,
    "previous_score": previous_score,
    "sleep_hours": sleep_hours,
    "assignments_done": assignments_done,
    "passed": passed,
})

print("Student dataset (first 5 rows):")
print(df.head().to_string(index=False))
print(f"\nDataset shape: {df.shape}")
print("Class distribution (0 = fail, 1 = pass):")
print(df["passed"].value_counts().to_string())

# ----------------------------------------------------------------------
# 2. Train / test split (stratify keeps the pass:fail ratio in both sets)
# ----------------------------------------------------------------------
X = df.drop(columns=["passed"])
y = df["passed"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ----------------------------------------------------------------------
# 3. Train Logistic Regression
#    StandardScaler puts features on the same scale, which helps the
#    optimiser converge. A Pipeline applies the same scaling at test time.
# ----------------------------------------------------------------------
model = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=1000, random_state=42),
)
model.fit(X_train, y_train)

# ----------------------------------------------------------------------
# 4. Evaluate on the test set
# ----------------------------------------------------------------------
y_pred = model.predict(X_test)

print("\nTest-set performance:")
print(f"  Accuracy : {accuracy_score(y_test, y_pred):.4f}")
print(f"  Precision: {precision_score(y_test, y_pred):.4f}  "
      "(of predicted-pass, how many really passed)")
print(f"  Recall   : {recall_score(y_test, y_pred):.4f}  "
      "(of really-passed, how many we caught)")
print(f"  F1-score : {f1_score(y_test, y_pred):.4f}  "
      "(harmonic mean of precision and recall)")

print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=["Fail", "Pass"]))

# ----------------------------------------------------------------------
# 5. Predict for new students, with probability
# ----------------------------------------------------------------------
new_students = pd.DataFrame([
    {"study_hours": 7.0, "attendance_pct": 92, "previous_score": 78,
     "sleep_hours": 7.5, "assignments_done": 9},
    {"study_hours": 1.5, "attendance_pct": 48, "previous_score": 35,
     "sleep_hours": 5.0, "assignments_done": 2},
    {"study_hours": 4.0, "attendance_pct": 70, "previous_score": 55,
     "sleep_hours": 6.5, "assignments_done": 5},
])

probabilities = model.predict_proba(new_students)[:, 1]  # P(pass)
predictions = model.predict(new_students)

print("Predictions for new students:")
for i, (_, row) in enumerate(new_students.iterrows()):
    label = "PASS" if predictions[i] == 1 else "FAIL"
    print(f"  Student {i + 1}: study={row['study_hours']}h, "
          f"attendance={row['attendance_pct']}%, "
          f"previous={row['previous_score']}%  ->  {label} "
          f"(P(pass) = {probabilities[i]:.2%})")
