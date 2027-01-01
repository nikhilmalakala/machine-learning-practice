"""
Aim:
    To implement the k-Nearest Neighbours (k-NN) classifier on the Iris
    dataset, print correct and wrong (misclassified) predictions, and
    compare accuracy for different values of k.

Course : 241AI005 Machine Learning
Unit   : II
Student: Nikhil, CSE, Aditya University
Dataset: Iris dataset built into scikit-learn (sklearn.datasets.load_iris)
         150 flowers, 4 measurements each, 3 species:
         setosa, versicolor and virginica.

Theory (short):
    k-NN stores the training data. To classify a new flower it finds
    the k training flowers closest to it (Euclidean distance) and
    predicts the majority species among those neighbours.
"""

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler


def main():
    # Step 1: Load the Iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    species = [str(name) for name in iris.target_names]

    print("Dataset shape (rows, columns):", X.shape)
    print("Features:", list(X.columns))
    print("Species:", {int(i): name for i, name in enumerate(species)})
    print("\nFirst 5 rows:")
    print(X.head().assign(species=[species[i] for i in y[:5]]).to_string(index=False))
    print("\nSamples per species:",
          {species[i]: int((y == i).sum()) for i in range(len(species))})

    # Step 2: Train-test split (70% train, 30% test, stratified)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"\nTraining samples: {len(X_train)}, Testing samples: {len(X_test)}")

    # Step 3: Scale features -- k-NN uses distances, so every feature
    # should contribute on the same scale (fit on train only).
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Step 4: Train k-NN with k = 5 and predict the test set
    k = 5
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nModel trained: k-NN with k = {k}")
    print(f"Test accuracy (k={k}): {accuracy:.4f} "
          f"({int((y_pred == y_test).sum())}/{len(y_test)} correct)")

    # Step 5: Show correct and wrong predictions separately
    results = X_test.copy()
    results["actual"] = [species[i] for i in y_test]
    results["predicted"] = [species[i] for i in y_pred]
    correct = results[results["actual"] == results["predicted"]]
    wrong = results[results["actual"] != results["predicted"]]

    print(f"\n=== Correct Predictions ({len(correct)} of {len(results)}; first 10) ===")
    print(correct.head(10).round(2).to_string(index=False))

    print(f"\n=== Wrong Predictions / Misclassified ({len(wrong)} of {len(results)}) ===")
    if wrong.empty:
        print("No misclassifications -- every test flower was classified correctly.")
    else:
        print(wrong.round(2).to_string(index=False))
        print("\nMisclassified summary (actual -> predicted):")
        for _, row in wrong.iterrows():
            print(f"  actual = {row['actual']:<12} predicted = {row['predicted']}")

    print("\nConfusion matrix (rows = actual, columns = predicted; "
          f"order = {list(species)}):")
    print(confusion_matrix(y_test, y_pred))

    # Step 6: Try different values of k and compare accuracy
    print("\n=== Accuracy for Different Values of k ===")
    print(f"{'k':>4} {'accuracy':>10} {'correct':>9} {'wrong':>7}")
    best_k, best_accuracy = None, -1.0
    for k_value in [1, 3, 5, 7, 9, 11, 15]:
        knn = KNeighborsClassifier(n_neighbors=k_value)
        knn.fit(X_train_scaled, y_train)
        predictions = knn.predict(X_test_scaled)
        acc = accuracy_score(y_test, predictions)
        print(f"{k_value:>4} {acc:>10.4f} "
              f"{int((predictions == y_test).sum()):>9} "
              f"{int((predictions != y_test).sum()):>7}")
        if acc > best_accuracy:
            best_k, best_accuracy = k_value, acc

    print(f"\nBest k in this trial: k = {best_k} "
          f"with accuracy {best_accuracy:.4f}")
    print("Note: a very small k is sensitive to noise, while a very "
          "large k can blur class boundaries, so k is chosen by testing.")


if __name__ == "__main__":
    main()
