# Machine Learning — Practice Programs

**Course Code:** 241AI005
**Course Name:** Machine Learning
**Author:** Nikhil Malakala, CSE, Aditya University

Practice programs for every question in the syllabus, written in Python
(NumPy, Pandas, scikit-learn). Each program is commented for lab record /
viva understanding and prints clear results and metrics. Sample outputs
verified by actually running each program are given in the README inside
each unit folder.

## Setup

```bash
# 1. Install Python 3.10+ from https://www.python.org/downloads/
# 2. Install the libraries used in this repository
pip install -r requirements.txt

# 3. Run any program, for example:
python unit-2/04-knn-iris.py

# 4. For Jupyter Notebook (Unit I):
jupyter notebook unit-1/01-basic-commands.ipynb
```

Datasets used by the programs are in the [`datasets/`](datasets/) folder.
Programs locate them relative to their own file, so they run from any
working directory.

## Practice Questions

### Unit I — Introduction & Data Preprocessing

| # | Question | Program |
|---|----------|---------|
| 1 | Installation of Jupyter/Spyder notebook and working on basic commands | [Guide](unit-1/01-jupyter-spyder-basic-commands.md) · [Demo script](unit-1/01-basic-commands.py) · [Notebook](unit-1/01-basic-commands.ipynb) |
| 2 | Loading and applying key preprocessing techniques on the dataset and analysing the dataset | [02-data-preprocessing.py](unit-1/02-data-preprocessing.py) |

### Unit II — Concept Learning & Instance-Based Learning

| # | Question | Program |
|---|----------|---------|
| 1 | FIND-S algorithm for the most specific hypothesis (training data from CSV) | [01-find-s-algorithm.py](unit-2/01-find-s-algorithm.py) |
| 2 | Candidate Elimination algorithm — all hypotheses consistent with the training examples (CSV) | [02-candidate-elimination.py](unit-2/02-candidate-elimination.py) |
| 3 | Real-world problem using a Binary Classifier | [03-binary-classifier.py](unit-2/03-binary-classifier.py) |
| 4 | k-Nearest Neighbour to classify the Iris dataset — print correct and wrong predictions | [04-knn-iris.py](unit-2/04-knn-iris.py) |

### Unit III — Regression & Linear Classification

| # | Question | Program |
|---|----------|---------|
| 1 | Real-world problem using Linear Regression | [01-linear-regression.py](unit-3/01-linear-regression.py) |
| 2 | Real-world problem using Logistic Regression | [02-logistic-regression.py](unit-3/02-logistic-regression.py) |
| 3 | Patient dataset — linear classification (SVM) to identify the rate of heart patients | [03-svm-heart-patients.py](unit-3/03-svm-heart-patients.py) |

### Unit IV — Model Evaluation & Encoding

| # | Question | Program |
|---|----------|---------|
| 1 | Bias, Variance, Remove duplicates, Cross Validation | [01-bias-variance-cross-validation.py](unit-4/01-bias-variance-cross-validation.py) |
| 2 | One-hot Encoding | [02-one-hot-encoding.py](unit-4/02-one-hot-encoding.py) |
| 3 | Categorical Encoding | [03-categorical-encoding.py](unit-4/03-categorical-encoding.py) |

### Unit V — Ensemble Learning

| # | Question | Program |
|---|----------|---------|
| 1 | Random Forest classifier on an appropriate dataset | [01-random-forest-classifier.py](unit-5/01-random-forest-classifier.py) |
| 2 | Sentiment analysis (Twitter/social media style dataset) with bagging and boosting | [02-sentiment-bagging-boosting.py](unit-5/02-sentiment-bagging-boosting.py) |

### Additional Practice

| # | Question | Program |
|---|----------|---------|
| 1 | Naïve Bayes document classification — accuracy, precision, recall | [01-naive-bayes-document-classification.py](additional-practice/01-naive-bayes-document-classification.py) |
| 2 | EM algorithm vs k-Means clustering on Heart Disease dataset — compare and comment | [02-em-vs-kmeans-heart-disease.py](additional-practice/02-em-vs-kmeans-heart-disease.py) |

## Datasets

| File | Used by |
|------|---------|
| `datasets/students.csv` | Unit I — preprocessing & analysis |
| `datasets/enjoysport.csv` | Unit II — FIND-S, Candidate Elimination |
| `datasets/diabetes.csv` | Unit II — binary classifier (synthetic, Pima-style) |
| `datasets/heart_patients.csv` | Unit III — SVM heart patients |
| `datasets/tweets_sentiment.csv` | Unit V — sentiment bagging vs boosting |
| `datasets/heart_disease.csv` | Additional — EM vs k-Means |

Other programs use scikit-learn built-in datasets (Iris, Wine) or data
generated in code with a fixed `random_state` so results are reproducible.
