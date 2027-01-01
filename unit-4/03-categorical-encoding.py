"""
Aim:
    To implement and compare four categorical encoding techniques -
    Label Encoding, Ordinal Encoding, Frequency Encoding and Target
    Encoding - on the same sample data.

Course : 241AI005 - Machine Learning (Unit IV)
Student: Nikhil, Aditya University, CSE

Theory:
    Categorical features must become numbers before most models can use
    them. The right encoding depends on the type of category:
      - Nominal (no order, e.g. city)     -> one-hot / frequency / target
      - Ordinal (has order, e.g. education level) -> ordinal encoding
    Label encoding a nominal feature invents a false order
    (Chennai=0 < Hyderabad=1), which can mislead linear models.
"""

import pandas as pd
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder

# ----------------------------------------------------------------------
# Same sample data for every technique
#   city      : nominal  (no natural order)
#   education : ordinal  (Diploma < BTech < MTech < PhD)
#   placed    : target   (1 = got placed, 0 = not placed)
# ----------------------------------------------------------------------
df = pd.DataFrame({
    "name": ["Asha", "Ravi", "Meena", "Kiran", "Divya",
             "Arun", "Sneha", "Vikram", "Priya", "Rahul"],
    "city": ["Hyderabad", "Chennai", "Hyderabad", "Bengaluru", "Chennai",
             "Hyderabad", "Bengaluru", "Hyderabad", "Chennai", "Bengaluru"],
    "education": ["BTech", "Diploma", "MTech", "BTech", "BTech",
                  "PhD", "MTech", "Diploma", "BTech", "MTech"],
    "placed": [1, 0, 1, 1, 0, 1, 1, 0, 1, 0],
})
print("Original data:")
print(df.to_string(index=False))

# ======================================================================
# 1. LABEL ENCODING (sklearn LabelEncoder)
#    Assigns 0, 1, 2, ... in alphabetical order. Best used for the
#    TARGET column, not for nominal features.
# ======================================================================
print("\n" + "=" * 68)
print("1. LABEL ENCODING (city)")
print("=" * 68)

label_encoder = LabelEncoder()
df["city_label"] = label_encoder.fit_transform(df["city"])
print("Mapping:", {label: int(code) for label, code in
                   zip(label_encoder.classes_,
                       label_encoder.transform(label_encoder.classes_))})
print(df[["name", "city", "city_label"]].to_string(index=False))
print("\nCaution: this implies Bengaluru(0) < Chennai(1) < Hyderabad(2),")
print("an order that does not exist. Fine for tree models and for")
print("encoding the target; risky for linear models on nominal data.")

# ======================================================================
# 2. ORDINAL ENCODING (sklearn OrdinalEncoder)
#    Like label encoding, but WE specify the meaningful order.
# ======================================================================
print("\n" + "=" * 68)
print("2. ORDINAL ENCODING (education: Diploma < BTech < MTech < PhD)")
print("=" * 68)

ordinal_encoder = OrdinalEncoder(
    categories=[["Diploma", "BTech", "MTech", "PhD"]]
)
df["education_ordinal"] = ordinal_encoder.fit_transform(
    df[["education"]]
).astype(int)
print(df[["name", "education", "education_ordinal"]].to_string(index=False))
print("\nThe numbers now respect the real order, so 'higher education'")
print("genuinely means a larger value - correct for ordinal features.")

# ======================================================================
# 3. FREQUENCY ENCODING (manual, with pandas)
#    Replace each category by how often it occurs (count or proportion).
#    Keeps one column even for high-cardinality features.
# ======================================================================
print("\n" + "=" * 68)
print("3. FREQUENCY ENCODING (city)")
print("=" * 68)

frequency = df["city"].value_counts(normalize=True)  # proportion
df["city_frequency"] = df["city"].map(frequency).round(2)
print("City frequencies:", frequency.round(2).to_dict())
print(df[["name", "city", "city_frequency"]].to_string(index=False))
print("\nCaution: two different cities with the same frequency become")
print("indistinguishable to the model.")

# ======================================================================
# 4. TARGET ENCODING (manual, with pandas)
#    Replace each category by the mean of the target for that category
#    (here: placement rate of that city). Very powerful for
#    high-cardinality features.
# ======================================================================
print("\n" + "=" * 68)
print("4. TARGET ENCODING (city -> placement rate)")
print("=" * 68)

target_means = df.groupby("city")["placed"].mean()
df["city_target"] = df["city"].map(target_means).round(3)
print("Placement rate per city:", target_means.round(3).to_dict())
print(df[["name", "city", "placed", "city_target"]].to_string(index=False))

print("\nLEAKAGE CAUTION: the encoding above was computed on the same rows")
print("it encodes, so each row's own target leaks into its feature - the")
print("model looks great in training and fails on new data. In practice:")
print("  - compute target means on TRAINING data only, apply to test data")
print("  - better: K-fold target encoding (encode each fold using the")
print("    other folds), and smooth rare categories towards the global mean")

# ======================================================================
# Comparison of all encodings side by side
# ======================================================================
print("\n" + "=" * 68)
print("COMPARISON (all encodings on the same data)")
print("=" * 68)
print(df[["name", "city", "city_label", "city_frequency", "city_target",
          "education", "education_ordinal", "placed"]].to_string(index=False))

print("""
When to use which:
  Label encoding   -> target column; tree models
  Ordinal encoding -> categories with a real order (education, rating)
  One-hot encoding -> nominal, few categories (see 02-one-hot-encoding.py)
  Frequency        -> nominal, many categories, quick baseline
  Target encoding  -> nominal, many categories, strong signal
                      (only with leakage protection)""")
