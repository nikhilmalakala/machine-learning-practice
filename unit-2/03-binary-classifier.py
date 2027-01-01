"""
Aim:
    To build a binary classifier for a real-world problem -- predicting
    whether a patient has diabetes (1) or not (0) from medical
    measurements -- and evaluate it using accuracy, precision, recall,
    F1-score and a confusion matrix.

Course : 241AI005 Machine Learning
Unit   : II
Student: Nikhil, CSE, Aditya University
Dataset: ../datasets/diabetes.csv (300 records; features modelled on the
         well-known Pima diabetes dataset -- pregnancies, glucose,
         blood pressure, insulin, BMI, diabetes pedigree, age.
         The records are synthetically generated with a fixed seed for
         lab practice, not real patient data.)

Model: Logistic Regression (a standard first binary classifier).
"""

from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "diabetes.csv"


def main():
    # Step 1: Load the dataset and look at it
    df = pd.read_csv(DATASET)
    print("Dataset shape (rows, columns):", df.shape)
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))
    print("\nClass distribution (0 = No diabetes, 1 = Diabetes):")
    print(df["diabetes"].value_counts().sort_index().to_string())
    print("\nMissing values:", int(df.isnull().sum().sum()))

    # Step 2: Split into features (X) and target (y)
    X = df.drop(columns=["diabetes"])
    y = df["diabetes"]
    print("\nFeatures:", list(X.columns))

    # Step 3: Train-test split (80% train, 20% test, stratified so both
    # sets keep the same class ratio; fixed seed = reproducible)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Training samples: {len(X_train)}, Testing samples: {len(X_test)}")

    # Step 4: Scale features (fit on train only to avoid data leakage)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Step 5: Train the Logistic Regression model
    model = LogisticRegression(random_state=42, max_iter=1000)
    model.fit(X_train_scaled, y_train)
    print("\nModel trained: Logistic Regression")

    # Which features push the prediction towards diabetes (1)?
    coefficients = pd.Series(model.coef_[0], index=X.columns).sort_values(
        ascending=False)
    print("\nFeature coefficients (positive -> more likely diabetes):")
    print(coefficients.round(3).to_string())

    # Step 6: Predict on the unseen test set
    y_pred = model.predict(X_test_scaled)
    comparison = pd.DataFrame({
        "actual": y_test.values,
        "predicted": y_pred,
        "correct": y_test.values == y_pred,
    })
    print("\nFirst 10 test predictions:")
    print(comparison.head(10).to_string(index=False))

    # Step 7: Evaluate the classifier
    print("\n=== Evaluation on Test Set ===")
    print(f"Accuracy : {accuracy_score(y_test, y_pred):.4f}")
    print(f"Precision: {precision_score(y_test, y_pred):.4f} "
          "(of predicted diabetes cases, how many were correct)")
    print(f"Recall   : {recall_score(y_test, y_pred):.4f} "
          "(of actual diabetes cases, how many were found)")
    print(f"F1-score : {f1_score(y_test, y_pred):.4f} "
          "(harmonic mean of precision and recall)")

    matrix = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = matrix.ravel()
    print("\nConfusion matrix [[TN, FP], [FN, TP]]:")
    print(matrix)
    print(f"True Negatives (TN) : {tn}  -- correctly predicted no diabetes")
    print(f"False Positives (FP): {fp}  -- predicted diabetes, actually no")
    print(f"False Negatives (FN): {fn}  -- predicted no, actually diabetes")
    print(f"True Positives (TP) : {tp}  -- correctly predicted diabetes")

    print("\nClassification report:")
    print(classification_report(y_test, y_pred,
                                target_names=["No diabetes", "Diabetes"]))


if __name__ == "__main__":
    main()
