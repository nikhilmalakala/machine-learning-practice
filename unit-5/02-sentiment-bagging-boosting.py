"""
Aim: Sentiment analysis of social-media (tweet-like) text using ensemble
     methods -- Bagging vs Boosting -- and compare their performance.
Course: 241AI005 Machine Learning (Aditya University, CSE) - Unit V

Data: ../datasets/tweets_sentiment.csv (72 hand-written tweet-like texts,
36 positive / 36 negative). To use a real Kaggle Twitter sentiment dataset
instead, download e.g. "Twitter US Airline Sentiment" or "Sentiment140"
from kaggle.com, keep/rename its text column to 'text' and its label column
to 'label' (values positive/negative), save as the same CSV path -- the
rest of this program works unchanged (use a larger test split / subsample
for very large files such as Sentiment140's 1.6M rows).

Bagging = many models trained in parallel on bootstrap samples, majority
vote (reduces variance). Boosting = models trained sequentially, each
focusing on previous mistakes (reduces bias).
"""
from pathlib import Path
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import (BaggingClassifier, AdaBoostClassifier,
                              GradientBoostingClassifier)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report)

# 1. Load data (path relative to this script, so it runs from any folder)
DATA = Path(__file__).resolve().parent.parent / "datasets" / "tweets_sentiment.csv"
df = pd.read_csv(DATA)
print("Dataset:", DATA.name, "| rows:", len(df))
print(df["label"].value_counts().to_string())

# 2. TF-IDF turns text into numeric features (word importance weights).
#    Fit the vectorizer on TRAINING text only to avoid data leakage.
X_train_txt, X_test_txt, y_train, y_test = train_test_split(
    df["text"], df["label"], test_size=0.25, random_state=42, stratify=df["label"])
vec = TfidfVectorizer(stop_words="english", max_features=500)
X_train = vec.fit_transform(X_train_txt)
X_test = vec.transform(X_test_txt)
print(f"\nTrain: {X_train.shape[0]} tweets | Test: {X_test.shape[0]} tweets "
      f"| TF-IDF features: {X_train.shape[1]}")

# 3. Three ensemble models on the same TF-IDF features.
#    Note: GradientBoosting needs dense input, hence .toarray() for it.
models = {
    "Bagging (DecisionTree)": (BaggingClassifier(
        estimator=DecisionTreeClassifier(random_state=42),
        n_estimators=50, random_state=42), X_train, X_test),
    "Boosting (AdaBoost)": (AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
        n_estimators=100, random_state=42), X_train, X_test),
    "Boosting (GradientBoosting)": (GradientBoostingClassifier(random_state=42),
                                    X_train.toarray(), X_test.toarray()),
}

# 4. Train, predict, and compare (positive class = 'positive')
rows = []
for name, (model, Xtr, Xte) in models.items():
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    rows.append([name,
                 accuracy_score(y_test, pred),
                 precision_score(y_test, pred, pos_label="positive", zero_division=0),
                 recall_score(y_test, pred, pos_label="positive", zero_division=0),
                 f1_score(y_test, pred, pos_label="positive", zero_division=0)])
    print(f"\n{name}\n", classification_report(y_test, pred, zero_division=0))

print("Comparison table (positive class):")
print(f"{'Model':32s} {'Accuracy':>9s} {'Precision':>10s} {'Recall':>8s} {'F1':>8s}")
for r in rows:
    print(f"{r[0]:32s} {r[1]:9.4f} {r[2]:10.4f} {r[3]:8.4f} {r[4]:8.4f}")

best = max(rows, key=lambda r: r[4])
print(f"\nBest by F1-score: {best[0]} (F1 = {best[4]:.4f})")

# 5. Try the best model on new tweet-like sentences
samples = ["I love this amazing new update great work",
           "This service is terrible and I am very disappointed"]
# Refit vectorizer view: transform samples with the same vocabulary
best_model, _, _ = models[best[0]]
Xs = vec.transform(samples)
if "GradientBoosting" in best[0]:
    Xs = Xs.toarray()
for text, p in zip(samples, best_model.predict(Xs)):
    print(f"  {p:9s} <- {text!r}")
