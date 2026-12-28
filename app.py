"""MediPredict AI - Streamlit application.   Run with: streamlit run app.py"""
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import DISCLAIMER, DISEASES, RESULTS_DIR, TARGET, Disease
from src.data_preprocessing import load_clean
from src.predict import ModelUnavailableError, explain, load_model, predict, validate

BLUE, ORANGE, RED, GRAY = "#2a78d6", "#eb6834", "#e34948", "#94a3b8"
SEQUENTIAL = [[0, "#eef5fd"], [1, "#2a78d6"]]
DIVERGING = [[0, BLUE], [0.5, "#f0efec"], [1, RED]]
METRICS = {"accuracy": "Accuracy", "precision": "Precision", "recall": "Recall",
           "f1": "F1-score", "roc_auc": "ROC-AUC"}

# Form sections: heading -> feature names, in display order.
FORM_GROUPS = {
    "diabetes": {
        "Personal details": ["age", "pregnancies", "pedigree"],
        "Measurements": ["glucose", "blood_pressure", "bmi", "skin_thickness", "insulin"],
    },
    "heart": {
        "Personal details and symptoms": ["age", "sex", "cp"],
        "Resting tests": ["trestbps", "chol", "fbs", "restecg"],
        "Exercise and imaging tests": ["thalach", "exang", "oldpeak", "slope", "ca", "thal"],
    },
}

st.set_page_config(page_title="MediPredict AI", page_icon=":material/stethoscope:",
                   layout="wide")
st.html(Path(__file__).parent / "assets" / "style.css")


# ---------- cached loading ----------
@st.cache_resource
def get_model(key: str) -> dict:
    return load_model(DISEASES[key])


@st.cache_data
def get_data(key: str) -> pd.DataFrame:
    return load_clean(DISEASES[key])


@st.cache_data
def get_summary(key: str) -> dict:
    path = RESULTS_DIR / f"{key}_metrics.json"
    if not path.exists():
        raise ModelUnavailableError(
            f"No evaluation results were found for {DISEASES[key].name.lower()}. Run this in "
            f"the project folder: python -m src.train_model --disease {key}")
    return json.loads(path.read_text(encoding="utf-8"))


# ---------- helpers ----------
def show(fig: go.Figure, height: int = 360) -> None:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      font=dict(color="#0f2a33", size=13),
                      legend=dict(orientation="h", y=1.12, x=0))
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


def disclaimer() -> None:
    st.warning(DISCLAIMER, icon=":material/info:")


def risk_gauge(probability: float, threshold: float, label: str) -> None:
    """A 0-100% scale with the cutoff marked. The same facts are given as text."""
    value, cutoff = probability * 100, threshold * 100
    st.html(f"""
    <div class="gauge" role="img" aria-label="Model estimate {value:.0f}%. {label}.
         The cutoff for higher risk is {cutoff:.0f}%.">
      <div class="gauge-value">{value:.0f}%</div>
      <div class="gauge-label">{label}</div>
      <div class="gauge-track">
        <div class="gauge-low" style="width:{cutoff:.1f}%"></div>
        <div class="gauge-high"></div>
        <div class="gauge-marker" style="left:{min(max(value, 1), 99):.1f}%"></div>
      </div>
      <div class="gauge-scale">
        <span style="left:0">0%</span>
        <span class="cutoff" style="left:{cutoff:.1f}%">Cutoff {cutoff:.0f}%</span>
        <span style="right:0">100%</span>
      </div>
    </div>""")


def open_prediction(key: str) -> None:
    st.session_state["page"], st.session_state["disease"] = "Disease prediction", key


# ---------- pages ----------
def home(disease: Disease) -> None:
    with st.container(key="hero"):
        st.title("MediPredict AI", anchor=False)
        st.write("An educational app that shows how machine learning turns health measurements "
                 "into a risk estimate, and how far that estimate can be trusted.")
    disclaimer()
    for column, d in zip(st.columns(len(DISEASES)), DISEASES.values()):
        with column.container(border=True, height="stretch"):
            st.subheader(d.name)
            try:
                summary = get_summary(d.key)
            except ModelUnavailableError as error:
                st.error(str(error))
                continue
            a, b = st.columns(2)
            a.metric("Test ROC-AUC", f"{summary['test_metrics']['roc_auc']:.2f}")
            b.metric("Test recall", f"{summary['test_metrics']['recall']:.0%}")
            st.write(f"**Model:** {summary['best_model']}")
            st.write(f"**Data:** [{d.source}]({d.source_url})")
            st.caption(d.population)
            st.button(f"Try {d.name.lower()} prediction", key=f"try_{d.key}", type="primary",
                      on_click=open_prediction, args=(d.key,))
    st.subheader("What you can do here")
    st.markdown(
        "- **Disease prediction:** enter values and see an estimate with its main drivers\n"
        "- **Model performance:** compare five algorithms and check the selected one\n"
        "- **Data analytics:** explore the data the models learned from\n"
        "- **Reports:** download results and this session's predictions\n\n"
        "Choose the disease and page in the sidebar.")


def input_widget(f, key: str):
    if f.categorical:
        return st.selectbox(f.display, list(f.options), format_func=f.options.get,
                            index=list(f.options).index(f.default), help=f.help or None, key=key)
    number = float if isinstance(f.step, float) else int
    hint = f"Accepted range: {f.min:g} to {f.max:g}. {f.help}".strip()
    label = f.display + (" (optional)" if f.optional else "")
    # Example values go in through session state: with value=..., Streamlit would
    # silently restore the example when a required field is cleared.
    if not f.optional:
        st.session_state.setdefault(key, number(f.default))
    # Limits are checked by validate() so the user gets a clear message.
    return st.number_input(label, value=None, step=number(f.step), help=hint, key=key,
                           placeholder="Not measured" if f.optional else None)


def prediction(disease: Disease) -> None:
    st.title(f"{disease.name} prediction")
    disclaimer()
    artifact = get_model(disease.key)
    st.caption(f"The starting values are examples. The dataset covers {disease.population}")

    values = {}
    with st.form(f"form_{disease.key}"):
        for heading, names in FORM_GROUPS[disease.key].items():
            st.markdown(f"##### {heading}")
            # One row at a time keeps fields aligned and the Tab key moving left to right.
            for start in range(0, len(names), 3):
                row = st.columns(3, vertical_alignment="bottom")
                for column, name in zip(row, names[start:start + 3]):
                    with column:
                        values[name] = input_widget(disease.feature(name),
                                                    f"{disease.key}_{name}")
        submitted = st.form_submit_button("Estimate risk", type="primary")
    if not submitted:
        return

    errors = validate(values, disease)
    if errors:
        st.error("Please fix the following:\n\n" + "\n".join(f"- {e}" for e in errors),
                 icon=":material/error:")
        return

    result = predict(values, disease, artifact)
    label = disease.positive_label if result["positive"] else disease.negative_label
    st.session_state.setdefault("history", []).append(
        {"time": datetime.now().strftime("%H:%M:%S"), "disease": disease.name,
         "estimate": round(result["probability"], 3), "result": label, **values})

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("Result")
        risk_gauge(result["probability"], result["threshold"], label)
        st.write(f"Estimates of {result['threshold']:.0%} or more are labelled higher risk. "
                 "This cutoff is set to miss fewer real cases, so it also causes more "
                 "false alarms.")
        st.caption("This describes similarity to records in one dataset. It is not the "
                   "chance that you have the disease.")
        blanks = [f.label for f in disease.features if values[f.name] is None]
        if blanks:
            st.caption("Typical values were used for: " + ", ".join(blanks) + ".")
    with right:
        st.subheader("Why this result?")
        effects = explain(values, disease, artifact)
        top = effects[effects["effect"].abs() >= 0.005].head(8).iloc[::-1]
        if top.empty:
            st.write("All inputs are close to typical values, so none stands out.")
        else:
            points = top["effect"] * 100
            low, high = min(points.min(), 0), max(points.max(), 0)
            pad = max((high - low) * 0.15, 1)  # room for the value labels
            fig = go.Figure(go.Bar(
                x=points, y=top["feature"], orientation="h",
                marker=dict(color=[RED if p > 0 else BLUE for p in points], cornerradius=4),
                text=[f"{p:+.0f}" for p in points], textposition="outside", cliponaxis=False,
                hovertemplate="%{y}: %{x:+.1f} percentage points<extra></extra>"))
            fig.update_xaxes(title="Change in estimate (percentage points)", zeroline=True,
                             range=[low - pad, high + pad])
            show(fig, 90 + 38 * len(top))
        st.caption("Red raises the estimate and blue lowers it, compared with a typical value "
                   "for that input. These are model patterns, not medical causes.")


def performance(disease: Disease) -> None:
    st.title(f"{disease.name}: model performance")
    summary = get_summary(disease.key)
    test, (low, high) = summary["test_metrics"], summary["test_auc_interval"]

    st.subheader(f"Selected model: {summary['best_model']}")
    st.write(f"Results on {summary['n_test']} test records the model never saw in training, "
             f"using a cutoff of {summary['threshold']:.0%}.")
    for column, (key, name) in zip(st.columns(5), METRICS.items()):
        column.metric(name, f"{test[key]:.2f}", border=True)
    st.caption(f"The test set is small, so ROC-AUC could plausibly be anywhere from "
               f"{low:.2f} to {high:.2f} (95% interval). Good test scores do not show that "
               "the model is safe for clinical use.")

    st.subheader("Algorithm comparison")
    table = pd.DataFrame(summary["comparison"])
    tuned = table[table["stage"] == "tuned"].sort_values("roc_auc")
    base = table[table["stage"] == "baseline"].set_index("model").loc[tuned["model"]]
    fig = go.Figure()
    for name, x, color, symbol in [("Default settings", base["roc_auc"], ORANGE, "diamond"),
                                   ("Tuned", tuned["roc_auc"], BLUE, "circle")]:
        fig.add_scatter(x=x, y=tuned["model"], mode="markers", name=name,
                        marker=dict(size=12, color=color, symbol=symbol),
                        hovertemplate="%{y}: %{x:.3f}<extra>" + name + "</extra>")
    fig.update_xaxes(title="Mean cross-validated ROC-AUC (training data)")
    show(fig, 320)
    shown = table[["model", "stage", *METRICS]].rename(
        columns={"model": "Model", "stage": "Stage", **METRICS})
    shown["Stage"] = shown["Stage"].map({"baseline": "Default", "tuned": "Tuned"})
    st.dataframe(shown.style.format(dict.fromkeys(METRICS.values(), "{:.3f}")),
                 hide_index=True, width="stretch")
    st.caption("These scores use cross-validation and a 50% cutoff, so they are separate from "
               "the test results above. Small differences between models are not meaningful.")

    a, b = st.columns(2)
    with a:
        st.subheader("Confusion matrix")
        matrix = summary["confusion_matrix"]
        fig = go.Figure(go.Heatmap(
            z=matrix, x=["Predicted lower risk", "Predicted higher risk"],
            y=["No disease", "Disease"], colorscale=SEQUENTIAL, showscale=False,
            xgap=2, ygap=2, hovertemplate="%{y}, %{x}: %{z}<extra></extra>"))
        largest = max(map(max, matrix))
        for r, row in enumerate(matrix):
            for c, count in enumerate(row):
                fig.add_annotation(x=c, y=r, text=str(count), showarrow=False, font=dict(
                    size=22, color="white" if count > 0.7 * largest else "#0f172a"))
        fig.update_yaxes(autorange="reversed")
        show(fig)
        (_, fp), (fn, _) = matrix
        st.caption(f"{fn} people with the condition were missed; {fp} without it were flagged.")
    with b:
        st.subheader("ROC curve")
        fig = go.Figure()
        fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Random guess",
                        line=dict(color=GRAY, dash="dash", width=2), hoverinfo="skip")
        fig.add_scatter(**summary["roc_curve"], mode="lines", name=summary["best_model"],
                        line=dict(color=BLUE, width=2),
                        hovertemplate="False alarms %{x:.0%}, found %{y:.0%}<extra></extra>")
        fig.update_xaxes(title="False positive rate", range=[0, 1])
        fig.update_yaxes(title="True positive rate", range=[0, 1.02])
        show(fig)
        st.caption("The closer the curve is to the top left, the better.")

    st.subheader("Can the percentages be trusted?")
    fig = go.Figure()
    fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", name="Perfect match",
                    line=dict(color=GRAY, dash="dash", width=2), hoverinfo="skip")
    fig.add_scatter(**summary["calibration_curve"], mode="lines+markers", name="Model",
                    line=dict(color=BLUE, width=2), marker=dict(size=9),
                    hovertemplate="Estimated %{x:.0%}, actual %{y:.0%}<extra></extra>")
    fig.update_xaxes(title="Average model estimate", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="Actual share with disease", range=[0, 1.02], tickformat=".0%")
    show(fig)
    st.caption(f"Points near the dashed line mean the estimates match reality. Based on "
               f"cross-validated training predictions. Test Brier score: {test['brier']:.3f} "
               "(lower is better).")


def analytics(disease: Disease) -> None:
    st.title(f"{disease.name}: data analytics")
    df = get_data(disease.key)
    groups = [("No disease", df[df[TARGET] == 0], BLUE), ("Disease", df[df[TARGET] == 1], ORANGE)]

    for column, (name, value) in zip(st.columns(4), {
            "Records": len(df), "Input features": len(disease.features),
            "With disease": f"{df[TARGET].mean():.0%}",
            "Missing values": int(df.isna().sum().sum())}.items()):
        column.metric(name, value, border=True)
    st.caption(f"{disease.population} Source: [{disease.source}]({disease.source_url}). "
               f"Licence: {disease.license}.")

    a, b = st.columns([1, 2])
    with a:
        st.subheader("Class balance")
        fig = go.Figure(go.Bar(
            x=[g[0] for g in groups], y=[len(g[1]) for g in groups], width=0.5,
            marker=dict(color=[g[2] for g in groups], cornerradius=4),
            text=[len(g[1]) for g in groups], textposition="outside", cliponaxis=False,
            hovertemplate="%{x}: %{y} records<extra></extra>"))
        fig.update_yaxes(title="Records")
        show(fig)
    with b:
        st.subheader("Feature distribution")
        name = st.selectbox("Feature", disease.feature_names, key="feature",
                            format_func=lambda n: disease.feature(n).display)
        f = disease.feature(name)
        fig = go.Figure()
        for group, rows, color in groups:
            if f.categorical:
                share = rows[name].value_counts(normalize=True).reindex(f.options, fill_value=0)
                fig.add_bar(x=list(f.options.values()), y=share * 100, name=group,
                            marker=dict(color=color, cornerradius=4),
                            hovertemplate="%{x}: %{y:.0f}%<extra>" + group + "</extra>")
            else:
                fig.add_histogram(x=rows[name].dropna(), name=group, histnorm="percent",
                                  bingroup=1, nbinsx=25, opacity=0.6, marker_color=color,
                                  hovertemplate="%{x}: %{y:.0f}%<extra>" + group + "</extra>")
        fig.update_layout(barmode="group" if f.categorical else "overlay")
        fig.update_xaxes(title=f.display)
        fig.update_yaxes(title="Share of group (%)")
        show(fig, 300)

    st.subheader("Correlation between numeric features")
    corr = df[disease.numeric + [TARGET]].corr()
    labels = [disease.feature(n).label for n in disease.numeric] + ["Has disease"]
    fig = go.Figure(go.Heatmap(
        z=corr, x=labels, y=labels, zmin=-1, zmax=1, colorscale=DIVERGING, xgap=2, ygap=2,
        text=corr.round(2), texttemplate="%{text}",
        hovertemplate="%{y} and %{x}: %{z:.2f}<extra></extra>"))
    fig.update_xaxes(tickangle=-45, automargin=True)
    fig.update_yaxes(autorange="reversed")
    show(fig, 600)
    st.caption("Values near 1 or -1 mean two measurements move together. "
               "Correlation does not show cause.")
    with st.expander("View summary table"):
        st.dataframe(df[disease.feature_names].describe().T.round(2), width="stretch")


def reports(disease: Disease) -> None:
    st.title("Reports")
    st.subheader(f"{disease.name} model")
    report = RESULTS_DIR / f"{disease.key}_performance_report.txt"
    table = RESULTS_DIR / f"{disease.key}_model_comparison.csv"
    if not (report.exists() and table.exists()):
        raise ModelUnavailableError(
            "The report files were not found. Run this in the project folder: "
            f"python -m src.train_model --disease {disease.key}")
    text = report.read_text(encoding="utf-8")
    a, b = st.columns(2)
    a.download_button("Download performance report (TXT)", text, report.name, "text/plain",
                      width="stretch")
    b.download_button("Download model comparison (CSV)", table.read_bytes(), table.name,
                      "text/csv", width="stretch")
    with st.expander("Preview report"):
        st.code(text, language=None)

    st.subheader("Predictions this session")
    history = st.session_state.get("history", [])
    if not history:
        st.info("No predictions yet. Make one on the Disease prediction page.")
        return
    frame = pd.DataFrame(history)
    st.dataframe(frame[["time", "disease", "estimate", "result"]], hide_index=True,
                 width="stretch", column_config={
                     "time": "Time", "disease": "Disease", "result": "Result",
                     "estimate": st.column_config.NumberColumn("Estimate", format="percent")})
    a, b = st.columns(2)
    a.download_button("Download session predictions (CSV)",
                      f"# {DISCLAIMER}\n" + frame.to_csv(index=False),
                      "session_predictions.csv", "text/csv", width="stretch")
    if b.button("Clear history", width="stretch"):
        st.session_state["history"] = []
        st.rerun()
    st.caption("History is kept only in this session's memory and is never saved to disk.")


ICONS = {"Home": "home", "Disease prediction": "ecg_heart", "Model performance": "monitoring",
         "Data analytics": "bar_chart", "Reports": "description"}
PAGES = {"Home": home, "Disease prediction": prediction, "Model performance": performance,
         "Data analytics": analytics, "Reports": reports}

with st.sidebar:
    st.header(":material/stethoscope: MediPredict AI", anchor=False)
    page = st.radio("Page", list(PAGES), key="page",
                    format_func=lambda name: f":material/{ICONS[name]}: {name}")
    selected = st.selectbox("Disease", list(DISEASES), key="disease",
                            format_func=lambda k: DISEASES[k].name)
    st.caption("For education only. Not a medical device.")

try:
    PAGES[page](DISEASES[selected])
except (ModelUnavailableError, FileNotFoundError) as error:
    st.error(str(error), icon=":material/build:")
