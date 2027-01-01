# Unit-I — Machine Learning Practice Programs

**Course:** 241AI005 Machine Learning  
**Student:** Nikhil, CSE, Aditya University

## Programs

| # | File | Aim |
|---|---|---|
| 1 | `01-jupyter-spyder-basic-commands.md` | Install Jupyter Notebook & Spyder (pip/Anaconda), launch commands and shortcuts |
| 1 | `01-basic-commands.py` / `01-basic-commands.ipynb` | Practise basic Python, NumPy and Pandas commands (script + notebook versions) |
| 2 | `02-data-preprocessing.py` | Load a dataset, do EDA, handle missing values/duplicates, encode categoricals, scale numerics, train-test split |

Dataset: [`../datasets/students.csv`](../datasets/students.csv) — 32 student records
(including 2 duplicate rows, missing values and categorical columns, kept
intentionally so each preprocessing step has something to fix).

## How to Run

From this folder (or anywhere — dataset paths are resolved relative to each script):

```bash
python 01-basic-commands.py
python 02-data-preprocessing.py
jupyter notebook 01-basic-commands.ipynb   # notebook version of program 1
```

Requires: `numpy`, `pandas`, `scikit-learn` (see install guide in program 1).

---

## Program 1: Basic Commands — Verified Sample Output

Output of `python 01-basic-commands.py` (run and verified):

```text
=== 1. Basic Python ===
a = 10, b = 3
a + b = 13, a - b = 7, a * b = 30
a / b = 3.33, a // b = 3, a % b = 1, a ** b = 1000

marks list: [78, 85, 92, 66, 88]
first mark: 78 | last mark: 88
slice marks[1:4]: [85, 92, 66]
length: 5 | max: 92 | min: 66
sorted marks: [66, 78, 85, 88, 92]

student dictionary: {'name': 'Nikhil', 'branch': 'CSE', 'gpa': 8.4}
student['name']: Nikhil

Marks >= 80:
  85
  92
  88

squares of 1..5: [1, 4, 9, 16, 25]

=== 2. NumPy Basics ===
1-D array: [10 20 30 40 50]
shape: (5,) | dtype: int64
mean: 30.0 | median: 30.0
std deviation: 14.14
sum: 150 | min: 10 | max: 50
arr * 2: [ 20  40  60  80 100]
arr[arr > 25]: [30 40 50]

2-D array (matrix):
 [[1 2 3]
 [4 5 6]]
shape (rows, columns): (2, 3)
transpose:
 [[1 4]
 [2 5]
 [3 6]]
column-wise mean: [2.5 3.5 4.5]
row-wise sum: [ 6 15]

np.arange(0, 10, 2): [0 2 4 6 8]
np.linspace(0, 1, 5): [0.   0.25 0.5  0.75 1.  ]
np.zeros(3): [0. 0. 0.] | np.ones(3): [1. 1. 1.]
random integers (seed=42): [ 9 77 65 44 43]

=== 3. Pandas Basics ===
Series:
 Maths    78
ML       85
DBMS     92
dtype: int64

DataFrame:
     name branch  marks  attendance
0  Aarav    CSE     88          92
1   Diya    CSE     94          95
2  Rohan    ECE     67          68
3  Sneha    EEE     82          88
4  Kiran   MECH     59          55

shape (rows, columns): (5, 4)
columns: ['name', 'branch', 'marks', 'attendance']

df.head(3):
     name branch  marks  attendance
0  Aarav    CSE     88          92
1   Diya    CSE     94          95
2  Rohan    ECE     67          68

df.describe():
        marks  attendance
count   5.00        5.00
mean   78.00       79.60
std    14.61       17.33
min    59.00       55.00
25%    67.00       68.00
50%    82.00       88.00
75%    88.00       92.00
max    94.00       95.00

df.info():
<class 'pandas.DataFrame'>
RangeIndex: 5 entries, 0 to 4
Data columns (total 4 columns):
 #   Column      Non-Null Count  Dtype
---  ------      --------------  -----
 0   name        5 non-null      str  
 1   branch      5 non-null      str  
 2   marks       5 non-null      int64
 3   attendance  5 non-null      int64
dtypes: int64(2), str(2)
memory usage: 292.0 bytes

One column df['marks']:
 [88, 94, 67, 82, 59]

Rows with marks >= 80:
     name branch  marks  attendance
0  Aarav    CSE     88          92
1   Diya    CSE     94          95
3  Sneha    EEE     82          88

Branch counts:
 branch
CSE     2
ECE     1
EEE     1
MECH    1
Name: count, dtype: int64

Average marks per branch:
 branch
CSE     91.0
ECE     67.0
EEE     82.0
MECH    59.0
Name: marks, dtype: float64

Sorted by marks (descending):
     name branch  marks  attendance
1   Diya    CSE     94          95
0  Aarav    CSE     88          92
3  Sneha    EEE     82          88
2  Rohan    ECE     67          68
4  Kiran   MECH     59          55

Done: basic Python, NumPy and Pandas commands executed successfully.
```

## Program 2: Data Preprocessing — Verified Sample Output

Output of `python 02-data-preprocessing.py` (run and verified):

```text
Dataset: students.csv

First 5 rows:
 student_id         name  age gender branch  study_hours  attendance_pct  previous_gpa extracurricular passed
          1 Aarav Sharma   20   Male    CSE          6.5            92.0           8.7             Yes    Yes
          2   Diya Patel   19 Female    CSE          7.0            95.0           9.1             Yes    Yes
          3  Rohan Verma   21   Male    ECE          3.5            68.0           6.4              No     No
          4  Sneha Reddy   20 Female    EEE          5.5            88.0           8.2             Yes    Yes
          5  Kiran Kumar   22   Male   MECH          2.5            55.0           5.8              No     No

=== EDA: Before Preprocessing ===
Shape (rows, columns): (32, 10)

Data types:
student_id           int64
name                   str
age                  int64
gender                 str
branch                 str
study_hours        float64
attendance_pct     float64
previous_gpa       float64
extracurricular        str
passed                 str

Missing values per column:
student_id         0
name               0
age                0
gender             0
branch             0
study_hours        3
attendance_pct     2
previous_gpa       2
extracurricular    0
passed             0

Duplicate rows: 2

Summary statistics (numeric columns):
       student_id    age  study_hours  attendance_pct  previous_gpa
count       32.00  32.00        29.00           30.00         30.00
mean        14.94  20.22         5.23           80.67          7.71
std          8.84   1.01         1.76           13.11          1.17
min          1.00  19.00         2.00           50.00          5.50
25%          7.75  19.00         3.80           71.00          6.93
50%         14.50  20.00         5.20           84.00          7.75
75%         22.25  21.00         6.80           91.75          8.78
max         30.00  22.00         8.00           97.00          9.40

Value counts of 'gender':
gender
Male      16
Female    16

Value counts of 'branch':
branch
CSE     12
ECE     10
EEE      5
MECH     5

Value counts of 'extracurricular':
extracurricular
Yes    18
No     14

Value counts of 'passed':
passed
Yes    22
No     10

=== Preprocessing ===
Duplicates removed: 2 (rows 32 -> 30)
Missing in 'age': filled 0 value(s) with median 20.0
Missing in 'study_hours': filled 3 value(s) with median 5.2
Missing in 'attendance_pct': filled 2 value(s) with median 84.0
Missing in 'previous_gpa': filled 2 value(s) with median 7.75
Missing in 'gender': filled 0 value(s) with mode 'Female'
Missing in 'branch': filled 0 value(s) with mode 'CSE'
Missing in 'extracurricular': filled 0 value(s) with mode 'Yes'
Missing values remaining: 0
Label-encoded 'gender': ['Female', 'Male'] -> [0, 1]
Label-encoded 'extracurricular': ['No', 'Yes'] -> [0, 1]
Label-encoded 'passed': ['No', 'Yes'] -> [0, 1]
One-hot encoded 'branch' into: ['branch_CSE', 'branch_ECE', 'branch_EEE', 'branch_MECH']

Train-test split: X_train (24, 10), X_test (6, 10), y_train (24,), y_test (6,)

Numeric columns before scaling (train, first 5 rows):
 age  study_hours  attendance_pct  previous_gpa
  19          7.0            95.0           9.1
  19          7.5            93.0           8.9
  19          4.5            78.0           7.3
  19          7.2            94.0           9.0
  20          5.5            88.0           8.2

Numeric columns after scaling (train, first 5 rows):
  age  study_hours  attendance_pct  previous_gpa
-1.30         1.10            1.14          1.26
-1.30         1.42            0.98          1.08
-1.30        -0.49           -0.19         -0.35
-1.30         1.23            1.06          1.17
-0.32         0.15            0.59          0.45

Scaled train means (should be ~0): {'age': 0.0, 'study_hours': 0.0, 'attendance_pct': 0.0, 'previous_gpa': 0.0}
Scaled train stds  (should be ~1): {'age': 1.0, 'study_hours': 1.0, 'attendance_pct': 1.0, 'previous_gpa': 1.0}

=== After Preprocessing ===
Final shape: (30, 11)
Final columns: ['age', 'gender', 'study_hours', 'attendance_pct', 'previous_gpa', 'extracurricular', 'passed', 'branch_CSE', 'branch_ECE', 'branch_EEE', 'branch_MECH']

Preprocessed data (first 5 rows, before scaling):
 age  gender  study_hours  attendance_pct  previous_gpa  extracurricular  passed  branch_CSE  branch_ECE  branch_EEE  branch_MECH
  20       1          6.5            92.0           8.7                1       1           1           0           0            0
  19       0          7.0            95.0           9.1                1       1           1           0           0            0
  21       1          3.5            68.0           6.4                0       0           0           1           0            0
  20       0          5.5            88.0           8.2                1       1           0           0           1            0
  22       1          2.5            55.0           5.8                0       0           0           0           0            1

Target distribution (passed: 0=No, 1=Yes):
passed
0     9
1    21

Preprocessing completed successfully. The scaled train/test sets are ready for a model.
```
