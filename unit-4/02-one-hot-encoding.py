"""
Aim:
    To implement One-Hot Encoding of categorical features using both
    pandas get_dummies() and sklearn OneHotEncoder, and to understand
    the dummy variable trap.

Course : 241AI005 - Machine Learning (Unit IV)
Student: Nikhil, Aditya University, CSE

Theory:
    Most ML models need numeric input, but a category like city =
    {Hyderabad, Chennai, Bengaluru} has no natural order. One-hot
    encoding creates one binary (0/1) column per category; exactly one
    column is 1 ("hot") for each row.

    Dummy variable trap: with k categories, the k dummy columns always
    sum to 1, so one column is perfectly predictable from the others
    (multicollinearity). Dropping one column (drop_first / drop='first')
    removes the redundancy - important for linear models, harmless for
    tree-based models.
"""

import pandas as pd
from sklearn.preprocessing import OneHotEncoder

# ----------------------------------------------------------------------
# Sample data: students with two categorical columns
# ----------------------------------------------------------------------
df = pd.DataFrame({
    "name": ["Asha", "Ravi", "Meena", "Kiran", "Divya", "Arun"],
    "city": ["Hyderabad", "Chennai", "Hyderabad",
             "Bengaluru", "Chennai", "Hyderabad"],
    "branch": ["CSE", "ECE", "CSE", "MECH", "ECE", "CSE"],
    "marks": [88, 76, 92, 64, 81, 73],
})
print("Original data:")
print(df.to_string(index=False))

# ======================================================================
# METHOD 1: pandas get_dummies()
# ======================================================================
print("\n" + "=" * 68)
print("METHOD 1: pandas get_dummies()")
print("=" * 68)

encoded = pd.get_dummies(df, columns=["city", "branch"], dtype=int)
print("\nAll dummy columns kept:")
print(encoded.to_string(index=False))
print("\nNote: city_Hyderabad + city_Chennai + city_Bengaluru = 1 for every")
print("row - this redundancy is the dummy variable trap.")

encoded_drop = pd.get_dummies(df, columns=["city", "branch"],
                              drop_first=True, dtype=int)
print("\nWith drop_first=True (one column dropped per category):")
print(encoded_drop.to_string(index=False))
print("\nThe dropped category (Bengaluru / CSE, alphabetically first) is")
print("the reference: it is represented by all zeros in its group.")

# ======================================================================
# METHOD 2: sklearn OneHotEncoder
# ======================================================================
print("\n" + "=" * 68)
print("METHOD 2: sklearn OneHotEncoder")
print("=" * 68)

# handle_unknown='ignore' -> an unseen category at test time becomes
# all zeros instead of crashing. sparse_output=False -> plain array.
encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
encoded_array = encoder.fit_transform(df[["city", "branch"]])

print("\nCategories learned:", encoder.categories_)
print("Feature names     :", list(encoder.get_feature_names_out(["city", "branch"])))
print("\nEncoded array:")
print(pd.DataFrame(
    encoded_array.astype(int),
    columns=encoder.get_feature_names_out(["city", "branch"]),
).to_string(index=False))

# drop='first' is the sklearn equivalent of drop_first=True
encoder_drop = OneHotEncoder(sparse_output=False, drop="first",
                             handle_unknown="ignore")
encoded_drop_array = encoder_drop.fit_transform(df[["city", "branch"]])
print("\nWith drop='first':")
print(pd.DataFrame(
    encoded_drop_array.astype(int),
    columns=encoder_drop.get_feature_names_out(["city", "branch"]),
).to_string(index=False))

# ----------------------------------------------------------------------
# Why sklearn is preferred in a real pipeline: it remembers the
# categories seen during training, so test data gets exactly the
# same columns (get_dummies on test data alone can produce different
# columns if a category is missing there).
# ----------------------------------------------------------------------
new_student = pd.DataFrame([{"city": "Hyderabad", "branch": "CSE"},
                            {"city": "Pune", "branch": "EEE"}])  # unseen!
print("\nEncoding new (test) data, including unseen city 'Pune':")
print(pd.DataFrame(
    encoder.transform(new_student).astype(int),
    columns=encoder.get_feature_names_out(["city", "branch"]),
).to_string(index=False))
print("\n'Pune'/'EEE' were never seen in training, so their groups are all")
print("zeros (handle_unknown='ignore') instead of raising an error.")

print("\nSummary:")
print("  - get_dummies   : quick, for exploration / one-off DataFrames")
print("  - OneHotEncoder : for train/test pipelines (consistent columns,")
print("                    handles unseen categories)")
print("  - drop_first    : avoids the dummy variable trap in linear models")
