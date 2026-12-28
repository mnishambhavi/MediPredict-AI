"""Generate and execute exploratory_analysis.ipynb.

    python notebooks/build_notebook.py
"""
from pathlib import Path

import nbformat
from nbclient import NotebookClient
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

HERE = Path(__file__).resolve().parent

cells = [
    new_markdown_cell(
        "# Exploratory data analysis\n\n"
        "A look at both datasets before modelling: size, balance, missing values, "
        "distributions and correlations. Educational use only."),
    new_code_cell(
        "import sys\nfrom pathlib import Path\n"
        "ROOT = Path.cwd() if (Path.cwd() / 'src').exists() else Path.cwd().parent\n"
        "sys.path.insert(0, str(ROOT))\n\n"
        "import matplotlib.pyplot as plt\nimport pandas as pd\nimport seaborn as sns\n\n"
        "from src.config import DISEASES, TARGET\n"
        "from src.data_preprocessing import load_clean, load_raw\n\n"
        "sns.set_theme(style='whitegrid')\n"
        "COLORS = {0: '#2a78d6', 1: '#eb6834'}"),
]
for key, title, note in [
    ("diabetes", "Diabetes (Pima)",
     "Zeros in glucose, blood pressure, skin thickness, insulin and BMI cannot be real "
     "measurements, so cleaning marks them as missing. Zero pregnancies is valid."),
    ("heart", "Heart disease (Cleveland)",
     "Only six values are missing. The original 0-4 severity score is reduced to "
     "no disease (0) or disease (1)."),
]:
    cells += [
        new_markdown_cell(f"## {title}\n\n{note}"),
        new_code_cell(
            f"d = DISEASES['{key}']\nraw, df = load_raw(d), load_clean(d)\n"
            "print(f'{len(df)} rows, {raw.duplicated().sum()} duplicates, "
            "{df[TARGET].mean():.1%} positive')\n"
            "pd.DataFrame({'zeros in raw data': (raw[d.feature_names] == 0).sum(),\n"
            "              'missing after cleaning': df[d.feature_names].isna().sum()})"),
        new_code_cell("df[d.numeric].describe().T.round(2)"),
        new_code_cell(
            "cols = 4\nrows = -(-len(d.numeric) // cols)\n"
            "fig, axes = plt.subplots(rows, cols, figsize=(15, 3.2 * rows), squeeze=False)\n"
            "for ax in axes.flat[len(d.numeric):]:\n    ax.remove()\n"
            "for ax, name in zip(axes.flat, d.numeric):\n"
            "    sns.histplot(df, x=name, hue=TARGET, palette=COLORS, element='step',\n"
            "                 stat='density', common_norm=False, ax=ax)\n"
            "    ax.set_xlabel(d.feature(name).display)\n"
            "fig.suptitle('Distributions by outcome (0 = no disease, 1 = disease)')\n"
            "fig.tight_layout()"),
        new_code_cell(
            "corr = df[d.numeric + [TARGET]].corr()\n"
            "plt.figure(figsize=(8, 6))\n"
            "sns.heatmap(corr, annot=True, fmt='.2f', cmap='RdBu_r', vmin=-1, vmax=1)\n"
            "plt.title('Correlation between numeric features')\n"
            "corr[TARGET].drop(TARGET).sort_values(ascending=False).round(2)"),
    ]
cells.append(new_markdown_cell(
    "## Takeaways\n\n"
    "- Both datasets are small, so results carry real uncertainty.\n"
    "- Glucose has the strongest correlation with the diabetes label.\n"
    "- Nearly half the insulin values are missing, so it should be interpreted carefully.\n"
    "- For heart disease, maximum heart rate is lower, and ST depression and vessel count "
    "higher, in the disease group.\n"
    "- Correlation does not show cause."))

if __name__ == "__main__":
    notebook = new_notebook(cells=cells, metadata={
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}})
    NotebookClient(notebook, timeout=120, kernel_name="python3",
                   resources={"metadata": {"path": str(HERE)}}).execute()
    nbformat.write(notebook, HERE / "exploratory_analysis.ipynb")
    print("Notebook built and executed")
