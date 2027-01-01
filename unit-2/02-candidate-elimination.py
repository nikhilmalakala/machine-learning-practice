"""
Aim:
    To implement the Candidate-Elimination algorithm, which finds the
    version space (all hypotheses consistent with the training data),
    represented by its S boundary (most specific hypotheses) and
    G boundary (most general hypotheses).

Course : 241AI005 Machine Learning
Unit   : II
Student: Nikhil, CSE, Aditya University
Dataset: ../datasets/enjoysport.csv (classic EnjoySport example)

Theory (short):
    S starts as the most specific hypothesis [0, 0, 0, 0, 0, 0] and
    G as the most general [?, ?, ?, ?, ?, ?] ('?' = any value).
    Positive example: remove G members that do not cover it, and
    generalise S minimally so that it covers it.
    Negative example: remove S members that cover it, and specialise
    G minimally so that it no longer covers it, while staying more
    general than S.
"""

import csv
from pathlib import Path

DATASET = Path(__file__).resolve().parent.parent / "datasets" / "enjoysport.csv"


def covers(hypothesis, example):
    """True if the hypothesis matches (covers) the example."""
    return all(h == "?" or h == value for h, value in zip(hypothesis, example))


def more_general_or_equal(g, s):
    """True if hypothesis g is more general than or equal to s."""
    return all(gi == "?" or gi == si for gi, si in zip(g, s))


def generalise_s(s, example):
    """Minimally generalise S so that it covers a positive example."""
    s = list(s)
    for i, value in enumerate(example):
        if s[i] == "0":
            s[i] = value
        elif s[i] != value:
            s[i] = "?"
    return s


def specialise_g(g, s, example, domains):
    """Minimal specialisations of g that exclude a negative example.

    One attribute at a time is fixed to the corresponding value in S
    (which differs from the negative example), keeping the result more
    general than or equal to S.
    """
    results = []
    for i in range(len(g)):
        if g[i] != "?":
            continue
        if s[i] not in ("?", "0") and s[i] != example[i]:
            candidate = list(g)
            candidate[i] = s[i]
            results.append(candidate)
        elif s[i] == "0":
            # S not initialised yet: try every other value in the domain
            for value in domains[i]:
                if value != example[i]:
                    candidate = list(g)
                    candidate[i] = value
                    results.append(candidate)
    return [c for c in results
            if not covers(c, example) and more_general_or_equal(c, s)]


def prune_g(g_boundary):
    """Remove duplicates and hypotheses subsumed by a more general one."""
    unique = []
    for g in g_boundary:
        if g not in unique:
            unique.append(g)
    return [g for g in unique
            if not any(other != g and more_general_or_equal(other, g)
                       for other in unique)]


def candidate_elimination(attributes, examples, domains):
    s_boundary = [["0"] * len(attributes)]   # most specific
    g_boundary = [["?"] * len(attributes)]   # most general
    print(f"Initial S = {s_boundary}")
    print(f"Initial G = {g_boundary}")

    for i, (values, label) in enumerate(examples, start=1):
        print(f"\nExample {i}: {values} -> EnjoySport = {label}")
        if label == "Yes":  # positive example
            # Remove G hypotheses inconsistent with the example
            g_boundary = [g for g in g_boundary if covers(g, values)]
            # Generalise S minimally to cover the example
            s_boundary = [generalise_s(s, values) if not covers(s, values) else s
                          for s in s_boundary]
            # Keep only G members still more general than S
            g_boundary = [g for g in g_boundary
                          if any(more_general_or_equal(g, s) for s in s_boundary)]
        else:               # negative example
            # Remove S hypotheses that cover the example
            s_boundary = [s for s in s_boundary if not covers(s, values)]
            # Specialise G hypotheses that cover the example
            new_g = []
            for g in g_boundary:
                if covers(g, values):
                    for s in s_boundary:
                        new_g.extend(specialise_g(g, s, values, domains))
                else:
                    new_g.append(g)
            g_boundary = prune_g(new_g)

        print(f"  S = {s_boundary}")
        print(f"  G = {g_boundary}")

    return s_boundary, g_boundary


def main():
    with open(DATASET, newline="") as f:
        rows = list(csv.reader(f))

    attributes, data = rows[0][:-1], rows[1:]
    examples = [(row[:-1], row[-1]) for row in data]
    # All values each attribute takes in the data (used to specialise G)
    domains = [sorted({row[i] for row in data}) for i in range(len(attributes))]

    print("Training data (EnjoySport):")
    print("  Attributes:", attributes)
    for values, label in examples:
        print(f"  {values} -> {label}")
    print()

    s_boundary, g_boundary = candidate_elimination(attributes, examples, domains)

    print("\n=== Result: Version Space Boundaries ===")
    print("S boundary (most specific):", s_boundary)
    print("G boundary (most general) :", g_boundary)
    print("\nEvery hypothesis between S and G is consistent with all "
          "training examples.")


if __name__ == "__main__":
    main()
