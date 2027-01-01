# Additional Practice — Machine Learning (241AI005)

Aditya University, CSE. Python programs using scikit-learn; deterministic
(`random_state=42`), no interactive input.

## Programs

### 1. `01-naive-bayes-document-classification.py`
**Aim:** Document classification using Naive Bayes (`MultinomialNB` +
`CountVectorizer`) over a hand-written 90-document corpus
(sports / technology / politics, 30 each), reporting per-class and macro
precision / recall / F1 plus sample predictions.

**Java note:** the question mentions Java classes / a Java API. This is
implemented in Python with scikit-learn, the direct equivalent. In Java
the same task is typically done with Weka
(`weka.classifiers.bayes.NaiveBayesMultinomial` + `StringToWordVector`
filter) or Apache Mahout / Smile — algorithm, word-count features and
metrics are identical.

### 2. `02-em-vs-kmeans-heart-disease.py`
**Aim:** Cluster Heart Disease data with the EM algorithm
(`GaussianMixture`) vs k-Means (k=2), comparing silhouette score, cluster
sizes and agreement with the actual target after label alignment, with a
printed comment on clustering quality.
Data: `../datasets/heart_disease.csv` — 150 rows (age, trestbps, chol,
thalach, oldpeak, target), deterministically generated (seed 42)
realistic synthetic data in the style of the UCI Heart Disease dataset;
for lab practice only, not clinical use. The target is used only after
clustering to judge quality.

## How to run
```bash
cd additional-practice
python 01-naive-bayes-document-classification.py
python 02-em-vs-kmeans-heart-disease.py
```
Requires: numpy, pandas, scikit-learn.

## Verified sample output

### 01-naive-bayes-document-classification.py
```text
Corpus: 90 documents | classes: ['politics', 'sports', 'technology']
Train: 60 | Test: 30 | vocabulary: 227 words

Accuracy: 0.9667

Classification report (per class + macro avg):
               precision    recall  f1-score   support

    politics       0.91      1.00      0.95        10
      sports       1.00      1.00      1.00        10
  technology       1.00      0.90      0.95        10

    accuracy                           0.97        30
   macro avg       0.97      0.97      0.97        30
weighted avg       0.97      0.97      0.97        30

Confusion matrix, class order: ['politics', 'sports', 'technology']
[[10  0  0]
 [ 0 10  0]
 [ 1  0  9]]

Top words per class:
  politics    : policy, government, political, election, leaders
  sports      : won, team, race, final, match
  technology  : software, data, online, processor, computer

Sample predictions:
  sports       <- 'The team scored a goal and won the football tournament'
  technology   <- 'New software update improves phone battery and security'
  politics     <- 'Parliament passed the budget bill after a long debate'
```

### 02-em-vs-kmeans-heart-disease.py
```text
Dataset: heart_disease.csv | rows: 150 | features: ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
Actual target counts (0=no disease, 1=disease): {0: 75, 1: 75}

Silhouette score by k:
  k=2: k-Means=0.2355  EM=0.2142
  k=3: k-Means=0.1818  EM=0.1457
  k=4: k-Means=0.1817  EM=0.1485
  k=5: k-Means=0.1745  EM=0.1263
  k=6: k-Means=0.1800  EM=0.1471
k=2 is used below because the medical question is binary (disease / no disease), even if another k scores slightly higher.

k-Means (k=2)
  Silhouette score      : 0.2355
  Cluster sizes         : {0: 77, 1: 73}
  Agreement with target : 0.8933 (after label alignment)
  Confusion matrix (rows=actual target, cols=aligned cluster):
[[66  9]
 [ 7 68]]

EM / GaussianMixture (k=2)
  Silhouette score      : 0.2142
  Cluster sizes         : {0: 70, 1: 80}
  Agreement with target : 0.8600 (after label alignment)
  Confusion matrix (rows=actual target, cols=aligned cluster):
[[67  8]
 [13 62]]

EM soft assignments: mean max-probability = 0.9336 (14 of 150 patients are uncertain, max-prob < 0.70) -- k-Means cannot express this uncertainty.

Mean feature values per EM cluster:
              age  trestbps    chol  thalach  oldpeak  target
em_cluster                                                   
0           53.67    142.50  273.97   133.51     1.89    0.89
1           52.24    127.62  233.24   160.66     0.69    0.16

COMMENT ON QUALITY OF CLUSTERING:
  Both methods recover a meaningful disease-like grouping without using the label (agreement: k-Means 89.33%, EM 86.00%; silhouette: k-Means 0.236, EM 0.214). Silhouette values are modest because healthy and diseased patients overlap in feature space -- there is no clean gap, so no clustering can separate them perfectly. On these measures k-Means performs better here. EM additionally models elliptical clusters of different sizes/orientations and gives soft probabilities (useful for borderline patients), while k-Means is simpler, faster and assumes spherical equal clusters. For supervised diagnosis a classifier (e.g. Random Forest / Logistic Regression) trained on labelled data would be preferred; clustering is for discovering structure without labels.
```

## Conclusion
Naive Bayes classified documents with 0.9667 accuracy (macro F1 0.97) —
its word-independence assumption works well for text. For clustering,
k-Means (agreement 89.33%, silhouette 0.2355) slightly beat EM
(86.00%, 0.2142) on this data, and k=2 gave the best silhouette for both;
but EM's soft membership probabilities (14/150 patients uncertain) are
valuable for borderline cases. Modest silhouette scores reflect genuine
overlap between healthy and diseased patients.
