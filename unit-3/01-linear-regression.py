"""
Aim:
    To implement Linear Regression for a real-world house-price prediction
    problem, evaluate it with R2 / MAE / RMSE, and predict the price of a
    new house.

Course : 241AI005 - Machine Learning (Unit III)
Student: Nikhil, Aditya University, CSE

Theory:
    Linear regression models the target as a weighted sum of features:
        price = b0 + b1*area + b2*bedrooms + ... 
    The coefficients (b1, b2, ...) are learned by minimising the sum of
    squared errors on the training data (least squares).
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

# ----------------------------------------------------------------------
# 1. Create a realistic house-price dataset (deterministic)
#    In a real project this data would come from a CSV / database.
#    Price is in lakh rupees (1 lakh = 100,000 INR).
# ----------------------------------------------------------------------
rng = np.random.default_rng(42)
n = 300

area_sqft = rng.integers(600, 3501, n)          # carpet area
bedrooms = rng.integers(1, 6, n)                # 1 to 5 BHK
bathrooms = rng.integers(1, 5, n)
age_years = rng.integers(0, 31, n)              # age of the house
distance_km = np.round(rng.uniform(0.5, 25.0, n), 1)  # distance from city centre

# True (hidden) price formula + random noise, like real market variation
price_lakh = (
    10
    + 0.035 * area_sqft
    + 4.0 * bedrooms
    + 2.5 * bathrooms
    - 0.6 * age_years
    - 0.8 * distance_km
    + rng.normal(0, 5, n)                       # noise
)
price_lakh = np.round(np.maximum(price_lakh, 12), 2)  # no house below 12 lakh

df = pd.DataFrame({
    "area_sqft": area_sqft,
    "bedrooms": bedrooms,
    "bathrooms": bathrooms,
    "age_years": age_years,
    "distance_km": distance_km,
    "price_lakh": price_lakh,
})

print("House-price dataset (first 5 rows):")
print(df.head().to_string(index=False))
print(f"\nDataset shape: {df.shape}")
print("\nSummary statistics:")
print(df.describe().round(2).to_string())

# ----------------------------------------------------------------------
# 2. Split into features (X) and target (y), then train / test
# ----------------------------------------------------------------------
X = df.drop(columns=["price_lakh"])
y = df["price_lakh"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")

# ----------------------------------------------------------------------
# 3. Train the Linear Regression model
# ----------------------------------------------------------------------
model = LinearRegression()
model.fit(X_train, y_train)

print("\nLearned coefficients (effect of a 1-unit increase on price):")
for feature, coef in zip(X.columns, model.coef_):
    print(f"  {feature:<14}: {coef:+.4f} lakh")
print(f"  {'intercept':<14}: {model.intercept_:+.4f} lakh")

# ----------------------------------------------------------------------
# 4. Evaluate on the unseen test set
# ----------------------------------------------------------------------
y_pred = model.predict(X_test)

r2 = r2_score(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
rmse = np.sqrt(mean_squared_error(y_test, y_pred))

print("\nTest-set performance:")
print(f"  R2 score : {r2:.4f}   (1.0 = perfect, 0 = as bad as predicting the mean)")
print(f"  MAE      : {mae:.2f} lakh  (average absolute error)")
print(f"  RMSE     : {rmse:.2f} lakh  (penalises large errors more than MAE)")

print("\nActual vs Predicted price (first 10 test houses):")
comparison = pd.DataFrame({
    "actual_lakh": y_test.values[:10],
    "predicted_lakh": np.round(y_pred[:10], 2),
})
comparison["error_lakh"] = (comparison["predicted_lakh"]
                            - comparison["actual_lakh"]).round(2)
print(comparison.to_string(index=False))

# ----------------------------------------------------------------------
# 5. Predict the price of a new house
# ----------------------------------------------------------------------
new_house = pd.DataFrame([{
    "area_sqft": 1500,
    "bedrooms": 3,
    "bathrooms": 2,
    "age_years": 5,
    "distance_km": 4.0,
}])
predicted = model.predict(new_house)[0]
print("\nNew house:", new_house.to_dict(orient="records")[0])
print(f"Predicted price: {predicted:.2f} lakh rupees "
      f"(approx. Rs. {predicted * 100000:,.0f})")
