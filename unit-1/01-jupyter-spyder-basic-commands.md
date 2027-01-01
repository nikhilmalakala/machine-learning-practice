# Unit-I, Program 1: Jupyter Notebook & Spyder — Installation and Basic Commands

**Course:** 241AI005 Machine Learning  
**Student:** Nikhil, CSE, Aditya University

## Aim

To install Jupyter Notebook and Spyder IDE, learn how to launch them, and
practise the basic Python, NumPy and Pandas commands used throughout this
Machine Learning lab.

Companion files in this folder:

- `01-basic-commands.py` — runnable demo script (basic Python, NumPy, Pandas)
- `01-basic-commands.ipynb` — the same demo as a Jupyter notebook

---

## 1. Option A — Install with pip (any Python 3.10+)

First check Python is installed:

```bash
python --version        # on some systems: python3 --version
pip --version
```

Create a virtual environment (recommended, keeps lab packages separate):

```bash
# Windows (Command Prompt / PowerShell)
python -m venv ml-env
ml-env\Scripts\activate

# macOS / Linux
python3 -m venv ml-env
source ml-env/bin/activate
```

Install Jupyter, Spyder and the ML libraries used in this course:

```bash
pip install --upgrade pip
pip install jupyter notebook spyder numpy pandas scikit-learn matplotlib
```

Verify the installation:

```bash
python -c "import numpy, pandas, sklearn, matplotlib; print('ML libraries OK')"
jupyter --version
spyder --version
```

## 2. Option B — Install with Anaconda

1. Download Anaconda from <https://www.anaconda.com/download> and install it
   (Jupyter Notebook and Spyder are included by default).
2. Or, if Anaconda/Miniconda is already installed, create an environment:

```bash
conda create -n ml-env python=3.11
conda activate ml-env
conda install jupyter notebook spyder numpy pandas scikit-learn matplotlib
```

You can also launch both tools from the **Anaconda Navigator** GUI
(click *Launch* under Jupyter Notebook / Spyder).

## 3. Launch commands

```bash
jupyter notebook        # classic notebook interface (opens in browser)
jupyter lab             # JupyterLab interface, if installed
spyder                  # Spyder IDE
```

- Jupyter prints a local URL such as `http://localhost:8888/?token=...` and
  usually opens it in the browser automatically. Keep that terminal open
  while you work; press `Ctrl + C` in the terminal to stop the server.
- In Jupyter, create/open a `.ipynb` file, write code in a cell and run it
  with `Shift + Enter`. Try opening `01-basic-commands.ipynb` from this folder.
- In Spyder, open a `.py` file (e.g. `01-basic-commands.py`) and press
  `F5` (Run) or `F9` to run only the selected lines. Variables appear in the
  *Variable Explorer* pane; plots appear in the *Plots* pane.

## 4. Useful shortcuts

### Jupyter Notebook

| Shortcut | Action |
|---|---|
| `Shift + Enter` | Run cell and move to next cell |
| `Ctrl + Enter` | Run cell in place |
| `Esc` then `A` / `B` | Insert cell above / below |
| `Esc` then `M` / `Y` | Change cell to Markdown / Code |
| `Esc` then `D, D` | Delete cell |
| `Tab` | Code completion |
| `Shift + Tab` | Show function signature/docstring |

### Spyder

| Shortcut | Action |
|---|---|
| `F5` | Run whole file |
| `F9` | Run selected lines / current line |
| `Ctrl + Enter` | Run current cell (`# %%` sections) |
| `Ctrl + 1` | Comment / uncomment lines |
| `Ctrl + I` | Show help for the object under cursor |
| `Ctrl + Space` | Code completion |

## 5. Basic commands practised in the demo

- **Python:** variables, arithmetic (`+ - * / // % **`), lists and slicing,
  dictionaries, `for` loops with `if`, list comprehensions.
- **NumPy:** `np.array`, `shape`, `mean`, `median`, `std`, boolean indexing,
  transpose (`.T`), `axis=0/1` operations, `arange`, `linspace`,
  `zeros`/`ones`, reproducible random numbers with a fixed seed.
- **Pandas:** `Series`, `DataFrame`, `head()`, `describe()`, `info()`,
  column selection, row filtering, `value_counts()`, `groupby()`,
  `sort_values()`.

Run the demo from a terminal:

```bash
python 01-basic-commands.py
```

## Conclusion

Jupyter Notebook is best for step-by-step experiments with mixed notes,
code and output in one document, while Spyder is a full IDE suited to
writing and debugging `.py` programs. Both use the same Python libraries
(NumPy, Pandas, scikit-learn, Matplotlib) used in the remaining programs.
