# MediPredict AI

A machine-learning web app that estimates diabetes and heart disease risk from
health measurements, explains each estimate, and shows how reliable the models are.

**[Open the live app](https://medipredict-ai-glnba8pfd74rvehrwfe8nj.streamlit.app/)** (it may take a moment to wake up)

> **Educational demonstration only.** This is not a medical diagnosis and must not be
> used to make health decisions. Consult a qualified medical professional.

## Screenshots

**Prediction with risk gauge and explanation** (example values)

![Diabetes prediction page showing an 81% estimate on a risk gauge, with a chart of the inputs that raised or lowered it](docs/images/prediction.png)

**Home**

![Home page with a card for each disease showing test scores and data source](docs/images/home.png)

**Model performance**

![Model performance page with test metrics and a comparison of five algorithms](docs/images/performance.png)

## Features

- Risk estimates for diabetes and heart disease, with input validation
- A "Why this result?" chart for every prediction
- Five algorithms compared, tuned with cross-validation
- A decision threshold chosen to miss fewer real cases
- Interactive performance and data charts
- Downloadable reports and session-only prediction history

## Results on held-out test data

| | Model | Recall | Precision | ROC-AUC (95% interval) |
|---|---|---|---|---|
| Diabetes | Support Vector Machine | 0.815 | 0.557 | 0.805 (0.732-0.868) |
| Heart disease | Logistic Regression | 0.929 | 0.839 | 0.961 (0.902-0.999) |

The test sets are small (154 and 61 records). See
[result analysis](docs/result_analysis.md) for what these numbers do and don't show.

## Setup

Developed with Python 3.13 on Windows.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate with `source .venv/bin/activate`. The app opens at
http://localhost:8501. Trained models are included, so training is optional.

## Other commands

```powershell
python -m src.train_model                      # retrain both models (about 2 minutes)
python -m src.train_model --disease diabetes   # retrain one
python -m pytest                               # run the tests
python notebooks/build_notebook.py             # rebuild the analysis notebook
```

## Project structure

```text
app.py            Streamlit app
assets/           stylesheet (theme colours are in .streamlit/config.toml)
src/              config, preprocessing, training, tuning, evaluation, prediction
data/raw/         original datasets
data/processed/   cleaned datasets
models/           saved pipelines (preprocessing and model together)
results/          metrics, comparison tables, confusion matrices, reports
notebooks/        exploratory analysis
docs/             problem definition, methodology, result analysis
tests/            model and app tests
```

## Data

- **Diabetes:** Pima Indians Diabetes Database,
  [OpenML 37](https://www.openml.org/d/37), listed as "Public".
- **Heart disease:** Janosi, Steinbrunn, Pfisterer and Detrano (1988),
  [UCI Heart Disease](https://archive.ics.uci.edu/dataset/45/heart+disease), CC BY 4.0.
  The target was converted from a 0-4 severity score to yes/no.

## Privacy

Inputs are processed by the machine running the app. The app does not save them to
disk or send them to other services. The live app runs on Streamlit Community Cloud, so
values entered there are sent to that server. Use example values, not real health data.

## Troubleshooting

- **"No trained model was found":** run `python -m src.train_model`.
- **"An Application Control policy has blocked this file" (Windows):** Smart App
  Control can block very new package releases. Install the pinned versions in
  `requirements.txt`; scikit-learn 1.10.0 was blocked during development, 1.9.1 was not.
- **Model files:** only load `.joblib` files you trust, because they can run code.

## Licence

The code is under the [MIT Licence](LICENSE). The datasets keep their own terms.
