# Unit-II — Machine Learning Practice Programs

**Course:** 241AI005 Machine Learning  
**Student:** Nikhil, CSE, Aditya University

## Programs

| # | File | Aim |
|---|---|---|
| 1 | `01-find-s-algorithm.py` | FIND-S: most specific hypothesis from the EnjoySport training data, step by step |
| 2 | `02-candidate-elimination.py` | Candidate-Elimination: S and G boundaries of the version space, step by step |
| 3 | `03-binary-classifier.py` | Binary classification (diabetes prediction, Logistic Regression) with accuracy/precision/recall/F1/confusion matrix |
| 4 | `04-knn-iris.py` | k-NN on the Iris dataset: correct & wrong predictions, accuracy for different k |

Datasets: [`../datasets/enjoysport.csv`](../datasets/enjoysport.csv) (classic
EnjoySport, programs 1–2) and [`../datasets/diabetes.csv`](../datasets/diabetes.csv)
(300 records modelled on the Pima diabetes features, synthetically generated
with a fixed seed for lab practice, program 3). Program 4 uses scikit-learn's
built-in Iris dataset.

## How to Run

From this folder (or anywhere — dataset paths are resolved relative to each script):

```bash
python 01-find-s-algorithm.py
python 02-candidate-elimination.py
python 03-binary-classifier.py
python 04-knn-iris.py
```

Requires: `numpy`, `pandas`, `scikit-learn`.

---

## Program 1: FIND-S Algorithm — Verified Sample Output

```text
Training data (EnjoySport):
  Attributes: ['Sky', 'AirTemp', 'Humidity', 'Wind', 'Water', 'Forecast']
  ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same'] -> Yes
  ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same'] -> Yes
  ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change'] -> No
  ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change'] -> Yes

Initial hypothesis h = ['0', '0', '0', '0', '0', '0']

Example 1: ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same'] -> EnjoySport = Yes
  Positive example: h updated to ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']

Example 2: ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same'] -> EnjoySport = Yes
  Positive example: h updated to ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']

Example 3: ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change'] -> EnjoySport = No
  Negative example: FIND-S ignores it, h is unchanged.
  h = ['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']

Example 4: ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change'] -> EnjoySport = Yes
  Positive example: h updated to ['Sunny', 'Warm', '?', 'Strong', '?', '?']

=== Result ===
Most specific hypothesis h = ['Sunny', 'Warm', '?', 'Strong', '?', '?']
Meaning: EnjoySport = Yes when Sky = Sunny AND AirTemp = Warm AND Wind = Strong
('?' means the attribute can take any value.)
```

## Program 2: Candidate-Elimination — Verified Sample Output

```text
Training data (EnjoySport):
  Attributes: ['Sky', 'AirTemp', 'Humidity', 'Wind', 'Water', 'Forecast']
  ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same'] -> Yes
  ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same'] -> Yes
  ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change'] -> No
  ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change'] -> Yes

Initial S = [['0', '0', '0', '0', '0', '0']]
Initial G = [['?', '?', '?', '?', '?', '?']]

Example 1: ['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same'] -> EnjoySport = Yes
  S = [['Sunny', 'Warm', 'Normal', 'Strong', 'Warm', 'Same']]
  G = [['?', '?', '?', '?', '?', '?']]

Example 2: ['Sunny', 'Warm', 'High', 'Strong', 'Warm', 'Same'] -> EnjoySport = Yes
  S = [['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']]
  G = [['?', '?', '?', '?', '?', '?']]

Example 3: ['Rainy', 'Cold', 'High', 'Strong', 'Warm', 'Change'] -> EnjoySport = No
  S = [['Sunny', 'Warm', '?', 'Strong', 'Warm', 'Same']]
  G = [['Sunny', '?', '?', '?', '?', '?'], ['?', 'Warm', '?', '?', '?', '?'], ['?', '?', '?', '?', '?', 'Same']]

Example 4: ['Sunny', 'Warm', 'High', 'Strong', 'Cool', 'Change'] -> EnjoySport = Yes
  S = [['Sunny', 'Warm', '?', 'Strong', '?', '?']]
  G = [['Sunny', '?', '?', '?', '?', '?'], ['?', 'Warm', '?', '?', '?', '?']]

=== Result: Version Space Boundaries ===
S boundary (most specific): [['Sunny', 'Warm', '?', 'Strong', '?', '?']]
G boundary (most general) : [['Sunny', '?', '?', '?', '?', '?'], ['?', 'Warm', '?', '?', '?', '?']]

Every hypothesis between S and G is consistent with all training examples.
```

## Program 3: Binary Classifier (Diabetes) — Verified Sample Output

```text
Dataset shape (rows, columns): (300, 8)

First 5 rows:
 pregnancies  glucose  blood_pressure  insulin  bmi  diabetes_pedigree  age  diabetes
           4      112              45      119 27.2              0.605   26         0
           9      171              57       77 28.4              0.557   66         1
           0       82              66      169 27.5              0.303   59         1
          10      124              66      140 29.9              0.493   46         1
           6      181              67       71 37.8              0.301   46         1

Class distribution (0 = No diabetes, 1 = Diabetes):
diabetes
0    178
1    122

Missing values: 0

Features: ['pregnancies', 'glucose', 'blood_pressure', 'insulin', 'bmi', 'diabetes_pedigree', 'age']
Training samples: 240, Testing samples: 60

Model trained: Logistic Regression

Feature coefficients (positive -> more likely diabetes):
bmi                  1.015
age                  0.962
glucose              0.920
diabetes_pedigree    0.298
insulin              0.131
blood_pressure       0.058
pregnancies         -0.025

First 10 test predictions:
 actual  predicted  correct
      0          0     True
      0          0     True
      0          1    False
      0          0     True
      0          0     True
      0          0     True
      0          0     True
      0          0     True
      1          0    False
      0          1    False

=== Evaluation on Test Set ===
Accuracy : 0.7167
Precision: 0.6842 (of predicted diabetes cases, how many were correct)
Recall   : 0.5417 (of actual diabetes cases, how many were found)
F1-score : 0.6047 (harmonic mean of precision and recall)

Confusion matrix [[TN, FP], [FN, TP]]:
[[30  6]
 [11 13]]
True Negatives (TN) : 30  -- correctly predicted no diabetes
False Positives (FP): 6  -- predicted diabetes, actually no
False Negatives (FN): 11  -- predicted no, actually diabetes
True Positives (TP) : 13  -- correctly predicted diabetes

Classification report:
              precision    recall  f1-score   support

 No diabetes       0.73      0.83      0.78        36
    Diabetes       0.68      0.54      0.60        24

    accuracy                           0.72        60
   macro avg       0.71      0.69      0.69        60
weighted avg       0.71      0.72      0.71        60
```

## Program 4: k-NN on Iris — Verified Sample Output

```text
Dataset shape (rows, columns): (150, 4)
Features: ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']
Species: {0: 'setosa', 1: 'versicolor', 2: 'virginica'}

First 5 rows:
 sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm) species
               5.1               3.5                1.4               0.2  setosa
               4.9               3.0                1.4               0.2  setosa
               4.7               3.2                1.3               0.2  setosa
               4.6               3.1                1.5               0.2  setosa
               5.0               3.6                1.4               0.2  setosa

Samples per species: {'setosa': 50, 'versicolor': 50, 'virginica': 50}

Training samples: 105, Testing samples: 45

Model trained: k-NN with k = 5
Test accuracy (k=5): 0.9111 (41/45 correct)

=== Correct Predictions (41 of 45; first 10) ===
 sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)     actual  predicted
               7.3               2.9                6.3               1.8  virginica  virginica
               6.1               2.9                4.7               1.4 versicolor versicolor
               6.3               3.3                4.7               1.6 versicolor versicolor
               6.1               3.0                4.9               1.8  virginica  virginica
               6.7               3.1                5.6               2.4  virginica  virginica
               5.5               2.3                4.0               1.3 versicolor versicolor
               5.6               2.5                3.9               1.1 versicolor versicolor
               5.4               3.4                1.7               0.2     setosa     setosa
               6.9               3.1                5.1               2.3  virginica  virginica
               5.8               4.0                1.2               0.2     setosa     setosa

=== Wrong Predictions / Misclassified (4 of 45) ===
 sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)    actual  predicted
               6.3               2.8                5.1               1.5 virginica versicolor
               6.0               3.0                4.8               1.8 virginica versicolor
               6.1               2.6                5.6               1.4 virginica versicolor
               4.9               2.5                4.5               1.7 virginica versicolor

Misclassified summary (actual -> predicted):
  actual = virginica    predicted = versicolor
  actual = virginica    predicted = versicolor
  actual = virginica    predicted = versicolor
  actual = virginica    predicted = versicolor

Confusion matrix (rows = actual, columns = predicted; order = ['setosa', 'versicolor', 'virginica']):
[[15  0  0]
 [ 0 15  0]
 [ 0  4 11]]

=== Accuracy for Different Values of k ===
   k   accuracy   correct   wrong
   1     0.9333        42       3
   3     0.9111        41       4
   5     0.9111        41       4
   7     0.9333        42       3
   9     0.9556        43       2
  11     0.9556        43       2
  15     0.9333        42       3

Best k in this trial: k = 9 with accuracy 0.9556
Note: a very small k is sensitive to noise, while a very large k can blur class boundaries, so k is chosen by testing.
```
