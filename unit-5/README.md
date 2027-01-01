# Unit V — Machine Learning Practice (241AI005)

Aditya University, CSE. Python programs using scikit-learn; deterministic
(`random_state=42`), no interactive input.

## Programs

### 1. `01-random-forest-classifier.py`
**Aim:** Implement a Random Forest classifier, study feature importances,
and observe the effect of `n_estimators`.
Uses sklearn's Wine dataset (178 samples, 13 named chemical features, 3
cultivars) — chosen because its interpretable feature names make feature
importance meaningful in a lab record, unlike Digits' 64 pixel features.

### 2. `02-sentiment-bagging-boosting.py`
**Aim:** Sentiment analysis of social-media (tweet-like) text comparing
Bagging vs Boosting (AdaBoost and GradientBoosting) on TF-IDF features,
with accuracy / precision / recall / F1 compared in a table.
Data: `../datasets/tweets_sentiment.csv` — 72 hand-written tweet-like
texts (36 positive / 36 negative). Small teaching dataset, so treat the
perfect AdaBoost score as illustrative, not a real-world claim.

**Swapping in a Kaggle dataset:** download e.g. *Twitter US Airline
Sentiment* or *Sentiment140* from kaggle.com, rename its text column to
`text` and label column to `label` with values `positive`/`negative`,
and save it over `../datasets/tweets_sentiment.csv`. The program then
works unchanged (subsample very large files such as Sentiment140).

## How to run
```bash
cd unit-5
python 01-random-forest-classifier.py
python 02-sentiment-bagging-boosting.py
```
Requires: numpy, pandas, scikit-learn (matplotlib not needed here).

## Verified sample output

### 01-random-forest-classifier.py
```text
Dataset: Wine | samples: 178 | features: 13
Classes: ['class_0', 'class_1', 'class_2']

Effect of n_estimators:
  n_estimators=   1  test accuracy = 0.8667
  n_estimators=  10  test accuracy = 0.9778
  n_estimators=  50  test accuracy = 1.0000
  n_estimators= 100  test accuracy = 1.0000
  n_estimators= 300  test accuracy = 1.0000

Final model (n_estimators=100)
Accuracy: 1.0

Classification report:
               precision    recall  f1-score   support

     class_0       1.00      1.00      1.00        15
     class_1       1.00      1.00      1.00        18
     class_2       1.00      1.00      1.00        12

    accuracy                           1.00        45
   macro avg       1.00      1.00      1.00        45
weighted avg       1.00      1.00      1.00        45

Confusion matrix (rows=actual, cols=predicted):
 [[15  0  0]
 [ 0 18  0]
 [ 0  0 12]]

Feature importances (sorted):
  color_intensity                0.1764  #################
  flavanoids                     0.1741  #################
  alcohol                        0.1378  #############
  proline                        0.1361  #############
  hue                            0.1049  ##########
  od280/od315_of_diluted_wines   0.0853  ########
  total_phenols                  0.0372  ###
  malic_acid                     0.0334  ###
  proanthocyanins                0.0312  ###
  magnesium                      0.0308  ###
  alcalinity_of_ash              0.0241  ##
  ash                            0.0168  #
  nonflavanoid_phenols           0.0118  #

Sample prediction for first test sample:
  Actual: class_0 | Predicted: class_0

Conclusion: Random Forest (bagged decision trees + random feature subsets) gives high accuracy without scaling, and feature importances show which chemical properties best separate the cultivars.
```

### 02-sentiment-bagging-boosting.py
```text
Dataset: tweets_sentiment.csv | rows: 72
label
positive    36
negative    36

Train: 54 tweets | Test: 18 tweets | TF-IDF features: 160

Bagging (DecisionTree)
               precision    recall  f1-score   support

    negative       0.82      1.00      0.90         9
    positive       1.00      0.78      0.88         9

    accuracy                           0.89        18
   macro avg       0.91      0.89      0.89        18
weighted avg       0.91      0.89      0.89        18


Boosting (AdaBoost)
               precision    recall  f1-score   support

    negative       1.00      1.00      1.00         9
    positive       1.00      1.00      1.00         9

    accuracy                           1.00        18
   macro avg       1.00      1.00      1.00        18
weighted avg       1.00      1.00      1.00        18


Boosting (GradientBoosting)
               precision    recall  f1-score   support

    negative       0.75      1.00      0.86         9
    positive       1.00      0.67      0.80         9

    accuracy                           0.83        18
   macro avg       0.88      0.83      0.83        18
weighted avg       0.88      0.83      0.83        18

Comparison table (positive class):
Model                             Accuracy  Precision   Recall       F1
Bagging (DecisionTree)              0.8889     1.0000   0.7778   0.8750
Boosting (AdaBoost)                 1.0000     1.0000   1.0000   1.0000
Boosting (GradientBoosting)         0.8333     1.0000   0.6667   0.8000

Best by F1-score: Boosting (AdaBoost) (F1 = 1.0000)
  positive  <- 'I love this amazing new update great work'
  negative  <- 'This service is terrible and I am very disappointed'
```

## Conclusion
Random Forest reached 1.0000 test accuracy on Wine (accuracy rose with
`n_estimators`: 0.8667 at 1 tree → 1.0000 from 50 trees); most important
features were `color_intensity` and `flavanoids`. For sentiment, AdaBoost
(F1 1.0000) beat Bagging (F1 0.8750) and GradientBoosting (F1 0.8000) on
this small dataset — boosting's sequential error correction helped here,
while bagging mainly reduces variance.
