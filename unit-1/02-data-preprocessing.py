"""
Aim:
    To load a dataset, perform Exploratory Data Analysis (EDA) and apply
    data preprocessing: handling missing values, removing duplicates,
    encoding categorical variables, scaling numeric features and
    splitting the data into training and testing sets.

Course : 241AI005 Machine Learning
Unit   : I
Student: Nikhil, CSE, Aditya University
Dataset: ../datasets/students.csv (student records with missing values,
         categorical columns and duplicate rows, kept intentionally
         so that each preprocessing step has something to fix)
"""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Resolve the dataset relative to this script, so the program runs
# from any current working directory.
DATASET = Path(__file__).resolve().parent.parent / "datasets" / "students.csv"


def main():
    # ---------------------------------------------------------------
    # Step 1: Load the dataset
    # ---------------------------------------------------------------
    df = pd.read_csv(DATASET)
    print("Dataset:", DATASET.name)
    print("\nFirst 5 rows:")
    print(df.head().to_string(index=False))

    # ---------------------------------------------------------------
    # Step 2: Exploratory Data Analysis (EDA)
    # ---------------------------------------------------------------
    print("\n=== EDA: Before Preprocessing ===")
    print("Shape (rows, columns):", df.shape)
    print("\nData types:")
    print(df.dtypes.to_string())
    print("\nMissing values per column:")
    print(df.isnull().sum().to_string())
    print("\nDuplicate rows:", df.duplicated().sum())
    print("\nSummary statistics (numeric columns):")
    print(df.describe().round(2).to_string())
    for col in ["gender", "branch", "extracurricular", "passed"]:
        print(f"\nValue counts of '{col}':")
        print(df[col].value_counts(dropna=False).to_string())

    # ---------------------------------------------------------------
    # Step 3: Remove duplicate rows
    # ---------------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    print(f"\n=== Preprocessing ===")
    print(f"Duplicates removed: {before - len(df)} (rows {before} -> {len(df)})")

    # ---------------------------------------------------------------
    # Step 4: Handle missing values
    #   Numeric columns     -> fill with median (robust to outliers)
    #   Categorical columns -> fill with mode (most frequent value)
    # ---------------------------------------------------------------
    numeric_cols = ["age", "study_hours", "attendance_pct", "previous_gpa"]
    categorical_cols = ["gender", "branch", "extracurricular"]

    for col in numeric_cols:
        median = df[col].median()
        filled = df[col].isnull().sum()
        df[col] = df[col].fillna(median)
        print(f"Missing in '{col}': filled {filled} value(s) with median {median}")

    for col in categorical_cols:
        mode = df[col].mode()[0]
        filled = df[col].isnull().sum()
        df[col] = df[col].fillna(mode)
        print(f"Missing in '{col}': filled {filled} value(s) with mode '{mode}'")

    print("Missing values remaining:", int(df.isnull().sum().sum()))

    # ---------------------------------------------------------------
    # Step 5: Encode categorical variables
    #   gender / extracurricular / passed -> Label Encoding (0/1)
    #   branch (CSE/ECE/EEE/MECH, no order) -> One-Hot Encoding
    # ---------------------------------------------------------------
    label_encoder = LabelEncoder()
    for col in ["gender", "extracurricular", "passed"]:
        df[col] = label_encoder.fit_transform(df[col])
        print(f"Label-encoded '{col}': {list(label_encoder.classes_)} -> "
              f"{list(range(len(label_encoder.classes_)))}")

    df = pd.get_dummies(df, columns=["branch"], prefix="branch", dtype=int)
    print("One-hot encoded 'branch' into:",
          [c for c in df.columns if c.startswith("branch_")])

    # student_id and name only identify a student; they are not features.
    df = df.drop(columns=["student_id", "name"])

    # ---------------------------------------------------------------
    # Step 6: Split into features (X) and target (y), then
    #         train-test split (80% train, 20% test)
    # ---------------------------------------------------------------
    X = df.drop(columns=["passed"])
    y = df["passed"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\nTrain-test split: X_train {X_train.shape}, X_test {X_test.shape}, "
          f"y_train {y_train.shape}, y_test {y_test.shape}")

    # ---------------------------------------------------------------
    # Step 7: Scale numeric features (StandardScaler: mean 0, std 1)
    #   Fit the scaler on training data only, then transform both
    #   sets -- fitting on the test set would leak test information.
    # ---------------------------------------------------------------
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    print("\nNumeric columns before scaling (train, first 5 rows):")
    print(X_train[numeric_cols].head().round(2).to_string(index=False))
    print("\nNumeric columns after scaling (train, first 5 rows):")
    print(X_train_scaled[numeric_cols].head().round(2).to_string(index=False))
    print("\nScaled train means (should be ~0):",
          X_train_scaled[numeric_cols].mean().round(3).to_dict())
    print("Scaled train stds  (should be ~1):",
          X_train_scaled[numeric_cols].std(ddof=0).round(3).to_dict())

    # ---------------------------------------------------------------
    # Step 8: Final preprocessed data
    # ---------------------------------------------------------------
    print("\n=== After Preprocessing ===")
    print("Final shape:", df.shape)
    print("Final columns:", list(df.columns))
    print("\nPreprocessed data (first 5 rows, before scaling):")
    print(df.head().to_string(index=False))
    print("\nTarget distribution (passed: 0=No, 1=Yes):")
    print(y.value_counts().sort_index().to_string())
    print("\nPreprocessing completed successfully. "
          "The scaled train/test sets are ready for a model.")


if __name__ == "__main__":
    main()
