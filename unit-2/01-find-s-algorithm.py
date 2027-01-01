"""
Aim:
    To implement the FIND-S algorithm, which finds the most specific
    hypothesis consistent with all positive training examples.

Course : 241AI005 Machine Learning
Unit   : II
Student: Nikhil, CSE, Aditya University
Dataset: ../datasets/enjoysport.csv (classic EnjoySport example)

Theory (short):
    Start with the most specific hypothesis h = [0, 0, 0, 0, 0, 0]
    ('0' = null, matches nothing). For each positive example, generalise
    h just enough to cover it: an attribute that is still '0' takes the
    example's value; an attribute with a different value becomes '?'
    (wildcard, matches anything). Negative examples are ignored.
"""

import csv
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "enjoysport.csv"


def find_s(attributes, examples):
    """Return the most specific hypothesis covering all positive examples."""
    # Step 1: initialise h to the most specific hypothesis
    hypothesis = ["0"] * len(attributes)
    print(f"Initial hypothesis h = {hypothesis}")

    # Step 2: examine each training example one by one
    for i, (values, label) in enumerate(examples, start=1):
        print(f"\nExample {i}: {values} -> EnjoySport = {label}")
        if label != "Yes":
            print("  Negative example: FIND-S ignores it, h is unchanged.")
            print(f"  h = {hypothesis}")
            continue

        # Positive example: generalise h attribute by attribute
        for j, value in enumerate(values):
            if hypothesis[j] == "0":
                hypothesis[j] = value          # first value seen: take it
            elif hypothesis[j] != value:
                hypothesis[j] = "?"            # conflict: generalise to '?'
            # if hypothesis[j] == value or '?', it already covers the value
        print(f"  Positive example: h updated to {hypothesis}")

    return hypothesis


def main():
    with open(DATASET, newline="") as f:
        rows = list(csv.reader(f))

    attributes, data = rows[0][:-1], rows[1:]
    examples = [(row[:-1], row[-1]) for row in data]

    print("Training data (EnjoySport):")
    print("  Attributes:", attributes)
    for values, label in examples:
        print(f"  {values} -> {label}")
    print()

    hypothesis = find_s(attributes, examples)

    print("\n=== Result ===")
    print("Most specific hypothesis h =", hypothesis)
    print("Meaning: EnjoySport = Yes when", end=" ")
    conditions = [f"{attr} = {val}" for attr, val in zip(attributes, hypothesis)
                  if val != "?"]
    print(" AND ".join(conditions) if conditions else "any values ('?' = anything)")
    print("('?' means the attribute can take any value.)")


if __name__ == "__main__":
    main()
