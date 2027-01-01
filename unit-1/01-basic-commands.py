"""
Aim:
    To install Jupyter Notebook and Spyder and practise basic Python,
    NumPy and Pandas commands used in Machine Learning programs.

Course : 241AI005 Machine Learning
Unit   : I
Student: Nikhil, CSE, Aditya University

Note:
    Installation steps, launch commands and shortcuts are given in
    01-jupyter-spyder-basic-commands.md in this folder.
    The same demo is available as a notebook: 01-basic-commands.ipynb
"""

import numpy as np
import pandas as pd


def python_basics():
    """Basic Python: variables, list, dictionary, loop and function."""
    print("=== 1. Basic Python ===")

    # Variables and arithmetic
    a, b = 10, 3
    print(f"a = {a}, b = {b}")
    print(f"a + b = {a + b}, a - b = {a - b}, a * b = {a * b}")
    print(f"a / b = {a / b:.2f}, a // b = {a // b}, a % b = {a % b}, a ** b = {a ** b}")

    # List and its common operations
    marks = [78, 85, 92, 66, 88]
    print("\nmarks list:", marks)
    print("first mark:", marks[0], "| last mark:", marks[-1])
    print("slice marks[1:4]:", marks[1:4])
    print("length:", len(marks), "| max:", max(marks), "| min:", min(marks))
    print("sorted marks:", sorted(marks))

    # Dictionary (key-value pairs)
    student = {"name": "Nikhil", "branch": "CSE", "gpa": 8.4}
    print("\nstudent dictionary:", student)
    print("student['name']:", student["name"])

    # Loop with condition
    print("\nMarks >= 80:")
    for mark in marks:
        if mark >= 80:
            print(" ", mark)

    # List comprehension: one-line loop that builds a list
    squares = [x * x for x in range(1, 6)]
    print("\nsquares of 1..5:", squares)


def numpy_basics():
    """NumPy: arrays, shape, statistics and matrix operations."""
    print("\n=== 2. NumPy Basics ===")

    arr = np.array([10, 20, 30, 40, 50])
    print("1-D array:", arr)
    print("shape:", arr.shape, "| dtype:", arr.dtype)
    print("mean:", arr.mean(), "| median:", np.median(arr))
    print("std deviation:", round(float(arr.std()), 2))
    print("sum:", arr.sum(), "| min:", arr.min(), "| max:", arr.max())
    print("arr * 2:", arr * 2)          # vectorised operation (no loop needed)
    print("arr[arr > 25]:", arr[arr > 25])  # boolean indexing

    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    print("\n2-D array (matrix):\n", matrix)
    print("shape (rows, columns):", matrix.shape)
    print("transpose:\n", matrix.T)
    print("column-wise mean:", matrix.mean(axis=0))
    print("row-wise sum:", matrix.sum(axis=1))

    print("\nnp.arange(0, 10, 2):", np.arange(0, 10, 2))
    print("np.linspace(0, 1, 5):", np.linspace(0, 1, 5))
    print("np.zeros(3):", np.zeros(3), "| np.ones(3):", np.ones(3))

    # Fixed seed makes random numbers reproducible
    rng = np.random.default_rng(42)
    print("random integers (seed=42):", rng.integers(1, 100, size=5))


def pandas_basics():
    """Pandas: Series, DataFrame, selection, filtering and summary."""
    print("\n=== 3. Pandas Basics ===")

    # Series: a labelled 1-D array
    series = pd.Series([78, 85, 92], index=["Maths", "ML", "DBMS"])
    print("Series:\n", series)

    # DataFrame: a table of rows and columns (like an Excel sheet)
    data = {
        "name": ["Aarav", "Diya", "Rohan", "Sneha", "Kiran"],
        "branch": ["CSE", "CSE", "ECE", "EEE", "MECH"],
        "marks": [88, 94, 67, 82, 59],
        "attendance": [92, 95, 68, 88, 55],
    }
    df = pd.DataFrame(data)
    print("\nDataFrame:\n", df)
    print("\nshape (rows, columns):", df.shape)
    print("columns:", list(df.columns))
    print("\ndf.head(3):\n", df.head(3))
    print("\ndf.describe():\n", df.describe().round(2))
    print("\ndf.info():")
    df.info()

    print("\nOne column df['marks']:\n", df["marks"].tolist())
    print("\nRows with marks >= 80:\n", df[df["marks"] >= 80])
    print("\nBranch counts:\n", df["branch"].value_counts())
    print("\nAverage marks per branch:\n", df.groupby("branch")["marks"].mean().round(2))
    print("\nSorted by marks (descending):\n", df.sort_values("marks", ascending=False))


if __name__ == "__main__":
    python_basics()
    numpy_basics()
    pandas_basics()
    print("\nDone: basic Python, NumPy and Pandas commands executed successfully.")
