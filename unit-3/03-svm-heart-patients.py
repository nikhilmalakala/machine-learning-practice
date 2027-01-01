"""
Aim:
    To implement a Support Vector Machine (SVM) classifier on a patient
    dataset to identify heart patients, evaluate its accuracy, and find
    the rate (percentage) of patients predicted as heart patients.

Course : 241AI005 - Machine Learning (Unit III)
Student: Nikhil, Aditya University, CSE

Dataset: ../datasets/heart_patients.csv (303 patients, heart-disease style
         features). Columns:
           age, sex (1=male, 0=female), chest_pain_type (0-3),
           resting_bp, cholesterol, fasting_bs (1 if > 120 mg/dl),
           max_heart_rate, exercise_angina (1=yes), oldpeak,
           heart_disease (target: 1 = heart patient, 0 = healthy)

Theory:
    SVM finds the hyperplane that separates the two classes with the
    maximum margin. The data points closest to the hyperplane are the
    support vectors. Feature scaling is essential because SVM is based
    on distances - without it, cholesterol (~250) would dominate
    oldpeak (~1) just because of its larger units.
"""

from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# ----------------------------------------------------------------------
# 1. Load the patient dataset (path relative to this script file)
# ----------------------------------------------------------------------
DATA_PATH = Path(__file__).resolve().parent.parent / "datasets" / "heart_patients.csv"
df = pd.read_csv(DATA_PATH)

print("Patient dataset (first 5 rows):")
print(df.head().to_string(index=False))
print(f"\nDataset shape: {df.shape}")
print("\nActual class distribution (0 = healthy, 1 = heart patient):")
counts = df["heart_disease"].value_counts()
for label, count in counts.items():
    print(f"  Class {label}: {count} patients ({count / len(df):.1%})")
print(f"\nMissing values per column:\n{df.isna().sum().to_string()}")

# ----------------------------------------------------------------------
# 2. Features / target and train-test split
# ----------------------------------------------------------------------
X = df.drop(columns=["heart_disease"])
y = df["heart_disease"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)
print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ----------------------------------------------------------------------
# 3. Train a linear SVM (with scaling inside a Pipeline)
# ----------------------------------------------------------------------
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="linear", C=1.0, random_state=42),
)
model.fit(X_train, y_train)

svc = model.named_steps["svc"]
print(f"\nNumber of support vectors: {svc.n_support_.sum()} "
      f"(per class: {svc.n_support_})")

# ----------------------------------------------------------------------
# 4. Evaluate on the test set
# ----------------------------------------------------------------------
y_pred = model.predict(X_test)

print(f"\nTest accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
print(confusion_matrix(y_test, y_pred))
print("\nClassification report:")
print(classification_report(y_test, y_pred,
                            target_names=["Healthy", "Heart patient"]))

# ----------------------------------------------------------------------
# 5. Rate of heart patients (the key question)
# ----------------------------------------------------------------------
predicted_heart = int((y_pred == 1).sum())
total_test = len(y_test)
actual_heart = int((y_test == 1).sum())

print("Rate of heart patients:")
print(f"  Predicted as heart patients : {predicted_heart} out of "
      f"{total_test} test patients = {predicted_heart / total_test:.2%}")
print(f"  Actually heart patients     : {actual_heart} out of "
      f"{total_test} test patients = {actual_heart / total_test:.2%}")
print(f"  In the full dataset         : {int(y.sum())} out of {len(y)} "
      f"patients = {y.mean():.2%}")

# ----------------------------------------------------------------------
# 6. Predict for one new patient
# ----------------------------------------------------------------------
new_patient = pd.DataFrame([{
    "age": 58, "sex": 1, "chest_pain_type": 3, "resting_bp": 150,
    "cholesterol": 290, "fasting_bs": 1, "max_heart_rate": 120,
    "exercise_angina": 1, "oldpeak": 2.4,
}])
prediction = model.predict(new_patient)[0]
label = "HEART PATIENT" if prediction == 1 else "HEALTHY"
print(f"\nNew patient: {new_patient.to_dict(orient='records')[0]}")
print(f"Prediction : {label}")
