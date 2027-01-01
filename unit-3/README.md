# Unit III — Supervised Learning: Regression & Classification

**Course:** 241AI005 — Machine Learning · **Student:** Nikhil, Aditya University, CSE

## Programs

| # | Program | Aim |
|---|---------|-----|
| 1 | `01-linear-regression.py` | Linear Regression on a house-price problem; coefficients, R²/MAE/RMSE, sample prediction |
| 2 | `02-logistic-regression.py` | Logistic Regression for student pass/fail prediction; accuracy/precision/recall/F1/confusion matrix, prediction with probability |
| 3 | `03-svm-heart-patients.py` | Linear SVM on `../datasets/heart_patients.csv` (303 patients) to identify heart patients and find the rate (%) predicted as heart patients |

## How to run

From the repository root (requires `numpy`, `pandas`, `scikit-learn`):

```bash
python unit-3/01-linear-regression.py
python unit-3/02-logistic-regression.py
python unit-3/03-svm-heart-patients.py
```

All programs are deterministic (`random_state=42`) and need no input. The SVM
program resolves the dataset path relative to the script file, so it can be
run from any working directory.

## Verified sample output

Outputs below were captured by actually running each program
(scikit-learn 1.10.0, pandas 3.1.2, numpy 2.6.0).

### 1. Linear Regression — house prices

```text
House-price dataset (first 5 rows):
 area_sqft  bedrooms  bathrooms  age_years  distance_km  price_lakh
       858         2          3          0         12.2       42.85
      2845         5          4          1         19.2      123.38
      2498         1          3          6         22.6       88.64
      1873         5          1         27         18.2       62.26
      1856         3          4         14         24.1       72.90

Dataset shape: (300, 6)

Summary statistics:
       area_sqft  bedrooms  bathrooms  age_years  distance_km  price_lakh
count     300.00    300.00     300.00     300.00       300.00      300.00
mean     2047.58      3.00       2.55      15.05        12.68       80.90
std       790.18      1.51       1.15       8.51         7.31       30.65
min       621.00      1.00       1.00       0.00         0.50       18.60
25%      1402.00      2.00       1.00       8.75         6.38       56.98
50%      2031.00      3.00       3.00      15.00        12.80       80.90
75%      2704.75      4.25       4.00      22.00        19.02      105.26
max      3489.00      5.00       4.00      30.00        25.00      151.53

Training samples: 240, Testing samples: 60

Learned coefficients (effect of a 1-unit increase on price):
  area_sqft     : +0.0350 lakh
  bedrooms      : +3.9569 lakh
  bathrooms     : +3.0358 lakh
  age_years     : -0.5462 lakh
  distance_km   : -0.8446 lakh
  intercept     : +8.6597 lakh

Test-set performance:
  R2 score : 0.9773   (1.0 = perfect, 0 = as bad as predicting the mean)
  MAE      : 3.49 lakh  (average absolute error)
  RMSE     : 4.38 lakh  (penalises large errors more than MAE)

Actual vs Predicted price (first 10 test houses):
 actual_lakh  predicted_lakh  error_lakh
      112.04          117.66        5.62
       76.18           76.69        0.51
      126.25          124.03       -2.22
       43.21           44.65        1.44
       94.09           90.51       -3.58
      109.61          113.57        3.96
       60.73           65.96        5.23
       90.15           92.13        1.98
      101.61          101.66        0.05
       84.25           83.63       -0.62

New house: {'area_sqft': 1500, 'bedrooms': 3, 'bathrooms': 2, 'age_years': 5, 'distance_km': 4.0}
Predicted price: 72.94 lakh rupees (approx. Rs. 7,294,336)
```

### 2. Logistic Regression — student pass/fail

```text
Student dataset (first 5 rows):
 study_hours  attendance_pct  previous_score  sleep_hours  assignments_done  passed
         7.9            54.6            77.6          7.1                10       1
         4.7            94.7            44.7          7.0                10       1
         8.7            85.8            89.4          8.6                 8       1
         7.1            42.2            66.3          7.9                 1       1
         1.4            99.8            29.8          4.1                 3       0

Dataset shape: (400, 6)
Class distribution (0 = fail, 1 = pass):
passed
1    312
0     88

Training samples: 300, Testing samples: 100

Test-set performance:
  Accuracy : 0.9000
  Precision: 0.9146  (of predicted-pass, how many really passed)
  Recall   : 0.9615  (of really-passed, how many we caught)
  F1-score : 0.9375  (harmonic mean of precision and recall)

Confusion matrix [[TN, FP], [FN, TP]]:
[[15  7]
 [ 3 75]]

Classification report:
              precision    recall  f1-score   support

        Fail       0.83      0.68      0.75        22
        Pass       0.91      0.96      0.94        78

    accuracy                           0.90       100
   macro avg       0.87      0.82      0.84       100
weighted avg       0.90      0.90      0.90       100

Predictions for new students:
  Student 1: study=7.0h, attendance=92.0%, previous=78.0%  ->  PASS (P(pass) = 99.65%)
  Student 2: study=1.5h, attendance=48.0%, previous=35.0%  ->  FAIL (P(pass) = 8.00%)
  Student 3: study=4.0h, attendance=70.0%, previous=55.0%  ->  PASS (P(pass) = 79.44%)
```

### 3. SVM — heart patients

```text
Patient dataset (first 5 rows):
 age  sex  chest_pain_type  resting_bp  cholesterol  fasting_bs  max_heart_rate  exercise_angina  oldpeak  heart_disease
  33    1                1         122          129           0             176                1      0.0              0
  66    1                2         113          298           0             143                0      0.6              1
  61    0                3         120          308           0             133                0      0.0              0
  50    0                3         140          193           0             135                0      0.2              0
  50    1                3         129          149           0             189                0      0.0              0

Dataset shape: (303, 10)

Actual class distribution (0 = healthy, 1 = heart patient):
  Class 0: 163 patients (53.8%)
  Class 1: 140 patients (46.2%)

Missing values per column:
age                0
sex                0
chest_pain_type    0
resting_bp         0
cholesterol        0
fasting_bs         0
max_heart_rate     0
exercise_angina    0
oldpeak            0
heart_disease      0

Training samples: 227, Testing samples: 76

Number of support vectors: 87 (per class: [43 44])

Test accuracy: 0.8421

Confusion matrix [[TN, FP], [FN, TP]]:
[[34  7]
 [ 5 30]]

Classification report:
               precision    recall  f1-score   support

      Healthy       0.87      0.83      0.85        41
Heart patient       0.81      0.86      0.83        35

     accuracy                           0.84        76
    macro avg       0.84      0.84      0.84        76
 weighted avg       0.84      0.84      0.84        76

Rate of heart patients:
  Predicted as heart patients : 37 out of 76 test patients = 48.68%
  Actually heart patients     : 35 out of 76 test patients = 46.05%
  In the full dataset         : 140 out of 303 patients = 46.20%

New patient: {'age': 58, 'sex': 1, 'chest_pain_type': 3, 'resting_bp': 150, 'cholesterol': 290, 'fasting_bs': 1, 'max_heart_rate': 120, 'exercise_angina': 1, 'oldpeak': 2.4}
Prediction : HEART PATIENT
```

## Key results

- **Linear Regression:** R² = 0.9773, MAE = 3.49 lakh, RMSE = 4.38 lakh; a
  1500 sq ft, 3 BHK, 5-year-old house 4 km from the centre is predicted at
  **72.94 lakh**.
- **Logistic Regression:** accuracy = 0.9000, precision = 0.9146,
  recall = 0.9615, F1 = 0.9375.
- **SVM (linear):** test accuracy = 0.8421; **37 of 76 test patients
  (48.68%) predicted as heart patients**, vs 46.05% actually heart patients
  in the test set (46.20% in the full 303-patient dataset).
