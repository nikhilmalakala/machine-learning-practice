# Unit IV — Model Evaluation & Categorical Encoding

**Course:** 241AI005 — Machine Learning · **Student:** Nikhil, Aditya University, CSE

## Programs

| # | Program | Aim |
|---|---------|-----|
| 1 | `01-bias-variance-cross-validation.py` | Bias vs variance (polynomial degree + tree depth), removing duplicates, 5-fold cross validation |
| 2 | `02-one-hot-encoding.py` | One-hot encoding with pandas `get_dummies` and sklearn `OneHotEncoder`; dummy variable trap / `drop_first` |
| 3 | `03-categorical-encoding.py` | Label, ordinal, frequency and target encoding compared on the same data (with target-leakage caution) |

## How to run

From the repository root (requires `numpy`, `pandas`, `scikit-learn`):

```bash
python unit-4/01-bias-variance-cross-validation.py
python unit-4/02-one-hot-encoding.py
python unit-4/03-categorical-encoding.py
```

All programs are deterministic (`random_state=42`) and need no input.

## Verified sample output

Outputs below were captured by actually running each program
(scikit-learn 1.10.0, pandas 3.1.2, numpy 2.6.0).

### 1. Bias–variance, duplicates & cross validation

```text
====================================================================
PART A: BIAS vs VARIANCE (polynomial regression on y = sin(x))
====================================================================
Degree  Train MSE     Test MSE      Diagnosis
--------------------------------------------------------------------
1       0.4431        0.8164        UNDERFIT - high bias (straight line cannot follow sin curve)
3       0.2850        0.3279        Good balance of bias and variance
5       0.0836        0.0607        Good balance of bias and variance
15      0.0238        0.1931        OVERFIT - high variance (memorises noise)

Observation: as degree grows, train error keeps falling, but test
error first falls (less bias) and then rises sharply (more variance).

Same demonstration with Decision Tree depth:
Max depth   Train MSE     Test MSE      Diagnosis
--------------------------------------------------------------------
1           0.3682        0.6558        UNDERFIT - high bias
3           0.0563        0.2158        Reasonable depth
None (full) 0.0000        0.0692        OVERFIT - train MSE = 0 (memorised), test MSE much higher

====================================================================
PART B: REMOVING DUPLICATES
====================================================================
Original data (note rows 1=3 and 0=6 are exact duplicates):
 roll_no  name branch  marks
     101  Asha    CSE     88
     102  Ravi    ECE     76
     103 Meena    CSE     92
     102  Ravi    ECE     76
     104 Kiran   MECH     64
     105 Divya    CSE     81
     101  Asha    CSE     88
     106  Arun    EEE     73

Rows before: 8, duplicated rows: 2

After drop_duplicates() (keeps the first occurrence):
 roll_no  name branch  marks
     101  Asha    CSE     88
     102  Ravi    ECE     76
     103 Meena    CSE     92
     104 Kiran   MECH     64
     105 Divya    CSE     81
     106  Arun    EEE     73

Rows after: 6

Rows after drop_duplicates(subset=['roll_no']): 6
(Useful when the same student appears twice with slightly
 different details - the roll number alone identifies a duplicate.)

Why it matters: duplicates leak the same record into train and test
sets, inflate accuracy, and bias the model towards repeated rows.

====================================================================
PART C: CROSS VALIDATION (5-fold, Iris dataset)
====================================================================
Accuracy on each of the 5 folds:
  Fold 1: 0.9667
  Fold 2: 1.0000
  Fold 3: 0.9333
  Fold 4: 0.9000
  Fold 5: 1.0000

Mean CV accuracy: 0.9600
Std deviation   : 0.0389  (small std = stable model)

Reported as: 0.9600 +/- 0.0389

Why cross validation? A single train/test split can be lucky or
unlucky depending on which rows land in the test set. Averaging
over 5 folds uses every row for testing exactly once, giving a
more trustworthy estimate - important for small datasets.
```

### 2. One-hot encoding

```text
Original data:
 name      city branch  marks
 Asha Hyderabad    CSE     88
 Ravi   Chennai    ECE     76
Meena Hyderabad    CSE     92
Kiran Bengaluru   MECH     64
Divya   Chennai    ECE     81
 Arun Hyderabad    CSE     73

====================================================================
METHOD 1: pandas get_dummies()
====================================================================

All dummy columns kept:
 name  marks  city_Bengaluru  city_Chennai  city_Hyderabad  branch_CSE  branch_ECE  branch_MECH
 Asha     88               0             0               1           1           0            0
 Ravi     76               0             1               0           0           1            0
Meena     92               0             0               1           1           0            0
Kiran     64               1             0               0           0           0            1
Divya     81               0             1               0           0           1            0
 Arun     73               0             0               1           1           0            0

Note: city_Hyderabad + city_Chennai + city_Bengaluru = 1 for every
row - this redundancy is the dummy variable trap.

With drop_first=True (one column dropped per category):
 name  marks  city_Chennai  city_Hyderabad  branch_ECE  branch_MECH
 Asha     88             0               1           0            0
 Ravi     76             1               0           1            0
Meena     92             0               1           0            0
Kiran     64             0               0           0            1
Divya     81             1               0           1            0
 Arun     73             0               1           0            0

The dropped category (Bengaluru / CSE, alphabetically first) is
the reference: it is represented by all zeros in its group.

====================================================================
METHOD 2: sklearn OneHotEncoder
====================================================================

Categories learned: [array(['Bengaluru', 'Chennai', 'Hyderabad'], dtype=object), array(['CSE', 'ECE', 'MECH'], dtype=object)]
Feature names     : ['city_Bengaluru', 'city_Chennai', 'city_Hyderabad', 'branch_CSE', 'branch_ECE', 'branch_MECH']

Encoded array:
 city_Bengaluru  city_Chennai  city_Hyderabad  branch_CSE  branch_ECE  branch_MECH
              0             0               1           1           0            0
              0             1               0           0           1            0
              0             0               1           1           0            0
              1             0               0           0           0            1
              0             1               0           0           1            0
              0             0               1           1           0            0

With drop='first':
 city_Chennai  city_Hyderabad  branch_ECE  branch_MECH
            0               1           0            0
            1               0           1            0
            0               1           0            0
            0               0           0            1
            1               0           1            0
            0               1           0            0

Encoding new (test) data, including unseen city 'Pune':
 city_Bengaluru  city_Chennai  city_Hyderabad  branch_CSE  branch_ECE  branch_MECH
              0             0               1           1           0            0
              0             0               0           0           0            0

'Pune'/'EEE' were never seen in training, so their groups are all
zeros (handle_unknown='ignore') instead of raising an error.

Summary:
  - get_dummies   : quick, for exploration / one-off DataFrames
  - OneHotEncoder : for train/test pipelines (consistent columns,
                    handles unseen categories)
  - drop_first    : avoids the dummy variable trap in linear models
```

### 3. Categorical encoding compared

```text
Original data:
  name      city education  placed
  Asha Hyderabad     BTech       1
  Ravi   Chennai   Diploma       0
 Meena Hyderabad     MTech       1
 Kiran Bengaluru     BTech       1
 Divya   Chennai     BTech       0
  Arun Hyderabad       PhD       1
 Sneha Bengaluru     MTech       1
Vikram Hyderabad   Diploma       0
 Priya   Chennai     BTech       1
 Rahul Bengaluru     MTech       0

====================================================================
1. LABEL ENCODING (city)
====================================================================
Mapping: {'Bengaluru': 0, 'Chennai': 1, 'Hyderabad': 2}
  name      city  city_label
  Asha Hyderabad           2
  Ravi   Chennai           1
 Meena Hyderabad           2
 Kiran Bengaluru           0
 Divya   Chennai           1
  Arun Hyderabad           2
 Sneha Bengaluru           0
Vikram Hyderabad           2
 Priya   Chennai           1
 Rahul Bengaluru           0

Caution: this implies Bengaluru(0) < Chennai(1) < Hyderabad(2),
an order that does not exist. Fine for tree models and for
encoding the target; risky for linear models on nominal data.

====================================================================
2. ORDINAL ENCODING (education: Diploma < BTech < MTech < PhD)
====================================================================
  name education  education_ordinal
  Asha     BTech                  1
  Ravi   Diploma                  0
 Meena     MTech                  2
 Kiran     BTech                  1
 Divya     BTech                  1
  Arun       PhD                  3
 Sneha     MTech                  2
Vikram   Diploma                  0
 Priya     BTech                  1
 Rahul     MTech                  2

The numbers now respect the real order, so 'higher education'
genuinely means a larger value - correct for ordinal features.

====================================================================
3. FREQUENCY ENCODING (city)
====================================================================
City frequencies: {'Hyderabad': 0.4, 'Chennai': 0.3, 'Bengaluru': 0.3}
  name      city  city_frequency
  Asha Hyderabad             0.4
  Ravi   Chennai             0.3
 Meena Hyderabad             0.4
 Kiran Bengaluru             0.3
 Divya   Chennai             0.3
  Arun Hyderabad             0.4
 Sneha Bengaluru             0.3
Vikram Hyderabad             0.4
 Priya   Chennai             0.3
 Rahul Bengaluru             0.3

Caution: two different cities with the same frequency become
indistinguishable to the model.

====================================================================
4. TARGET ENCODING (city -> placement rate)
====================================================================
Placement rate per city: {'Bengaluru': 0.667, 'Chennai': 0.333, 'Hyderabad': 0.75}
  name      city  placed  city_target
  Asha Hyderabad       1        0.750
  Ravi   Chennai       0        0.333
 Meena Hyderabad       1        0.750
 Kiran Bengaluru       1        0.667
 Divya   Chennai       0        0.333
  Arun Hyderabad       1        0.750
 Sneha Bengaluru       1        0.667
Vikram Hyderabad       0        0.750
 Priya   Chennai       1        0.333
 Rahul Bengaluru       0        0.667

LEAKAGE CAUTION: the encoding above was computed on the same rows
it encodes, so each row's own target leaks into its feature - the
model looks great in training and fails on new data. In practice:
  - compute target means on TRAINING data only, apply to test data
  - better: K-fold target encoding (encode each fold using the
    other folds), and smooth rare categories towards the global mean

====================================================================
COMPARISON (all encodings on the same data)
====================================================================
  name      city  city_label  city_frequency  city_target education  education_ordinal  placed
  Asha Hyderabad           2             0.4        0.750     BTech                  1       1
  Ravi   Chennai           1             0.3        0.333   Diploma                  0       0
 Meena Hyderabad           2             0.4        0.750     MTech                  2       1
 Kiran Bengaluru           0             0.3        0.667     BTech                  1       1
 Divya   Chennai           1             0.3        0.333     BTech                  1       0
  Arun Hyderabad           2             0.4        0.750       PhD                  3       1
 Sneha Bengaluru           0             0.3        0.667     MTech                  2       1
Vikram Hyderabad           2             0.4        0.750   Diploma                  0       0
 Priya   Chennai           1             0.3        0.333     BTech                  1       1
 Rahul Bengaluru           0             0.3        0.667     MTech                  2       0

When to use which:
  Label encoding   -> target column; tree models
  Ordinal encoding -> categories with a real order (education, rating)
  One-hot encoding -> nominal, few categories (see 02-one-hot-encoding.py)
  Frequency        -> nominal, many categories, quick baseline
  Target encoding  -> nominal, many categories, strong signal
                      (only with leakage protection)
```

## Key results

- **Bias–variance:** degree 1 underfits (test MSE 0.8164), degree 5 is best
  (test MSE 0.0607), degree 15 overfits (train MSE 0.0238 but test MSE
  0.1931). A full-depth tree memorises the training data (train MSE 0).
- **Duplicates:** 8 rows → 6 rows after `drop_duplicates()`.
- **Cross validation:** 5-fold accuracy on Iris = **0.9600 ± 0.0389**.
- **Encoding:** one-hot via both `get_dummies` and `OneHotEncoder`
  (incl. `drop_first`/`drop='first'` and unseen-category handling);
  label/ordinal/frequency/target encodings compared side by side, with the
  target-encoding leakage warning.
