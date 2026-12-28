"""Central configuration: paths, seed, and one entry per supported disease.

Adding another disease means adding a loader in data_preprocessing.py and an
entry in DISEASES here. Training, prediction and the app all read from it.
"""
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

RANDOM_SEED = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "target"
# The decision threshold is the highest one that still reaches this recall
# on out-of-fold training predictions.
TARGET_RECALL = 0.80

DISCLAIMER = (
    "Educational demonstration only. This is a statistical estimate from a small "
    "public dataset, not a medical diagnosis. Do not use it to make health "
    "decisions. For any health concern, consult a qualified medical professional."
)


@dataclass(frozen=True)
class Feature:
    name: str
    label: str
    min: float = 0
    max: float = 0
    default: float = 0
    step: float = 1
    unit: str = ""
    help: str = ""
    options: dict | None = None      # {code: label} makes it categorical
    zero_is_missing: bool = False    # a 0 in the raw data means "not measured"
    optional: bool = False           # may be left blank in the form (imputed)

    @property
    def categorical(self) -> bool:
        return self.options is not None

    @property
    def display(self) -> str:
        return f"{self.label} ({self.unit})" if self.unit else self.label


@dataclass(frozen=True)
class Disease:
    key: str
    name: str
    raw_file: str
    source: str
    source_url: str
    license: str
    population: str
    positive_label: str
    negative_label: str
    features: tuple[Feature, ...]

    @property
    def feature_names(self) -> list[str]:
        return [f.name for f in self.features]

    @property
    def numeric(self) -> list[str]:
        return [f.name for f in self.features if not f.categorical]

    @property
    def categorical(self) -> list[str]:
        return [f.name for f in self.features if f.categorical]

    def feature(self, name: str) -> Feature:
        return next(f for f in self.features if f.name == name)


YES_NO = {0: "No", 1: "Yes"}

DIABETES = Disease(
    key="diabetes",
    name="Diabetes",
    raw_file="diabetes_pima.arff",
    source="Pima Indians Diabetes Database (OpenML dataset 37, version 1)",
    source_url="https://www.openml.org/d/37",
    license="Listed as 'Public' on OpenML",
    population=(
        "768 women aged 21 or older of Pima Indian heritage, living near Phoenix, "
        "Arizona, USA. Results may not apply to men or to other populations."
    ),
    positive_label="Higher estimated diabetes risk",
    negative_label="Lower estimated diabetes risk",
    features=(
        Feature("pregnancies", "Pregnancies", 0, 20, 2, 1,
                help="Number of times pregnant."),
        Feature("glucose", "Plasma glucose", 40, 300, 115, 1, "mg/dL",
                "Plasma glucose 2 hours into an oral glucose tolerance test.",
                zero_is_missing=True),
        Feature("blood_pressure", "Diastolic blood pressure", 20, 150, 72, 1, "mm Hg",
                "The lower of the two blood pressure numbers.", zero_is_missing=True),
        Feature("skin_thickness", "Triceps skin fold", 5, 100, 29, 1, "mm",
                "Leave blank if not measured.", zero_is_missing=True, optional=True),
        Feature("insulin", "2-hour serum insulin", 10, 900, 125, 1, "mu U/mL",
                "Leave blank if not measured. Missing for about half the dataset.",
                zero_is_missing=True, optional=True),
        Feature("bmi", "Body mass index", 12.0, 70.0, 30.0, 0.1, "kg/m²",
                "Weight in kg divided by height in metres squared.", zero_is_missing=True),
        Feature("pedigree", "Diabetes pedigree function", 0.05, 2.5, 0.37, 0.01,
                help="Score summarising family history. The dataset median is about 0.37."),
        Feature("age", "Age", 21, 90, 33, 1, "years",
                "The dataset only covers ages 21 and over."),
    ),
)

HEART = Disease(
    key="heart",
    name="Heart disease",
    raw_file="heart_cleveland.csv",
    source="UCI Heart Disease dataset, processed Cleveland file (UCI dataset 45)",
    source_url="https://archive.ics.uci.edu/dataset/45/heart+disease",
    license="CC BY 4.0 (Janosi, Steinbrunn, Pfisterer, Detrano, 1988)",
    population=(
        "303 patients referred for coronary angiography at the Cleveland Clinic, USA. "
        "They were already suspected of having heart disease, so results do not "
        "represent the general public."
    ),
    positive_label="Higher estimated heart disease risk",
    negative_label="Lower estimated heart disease risk",
    features=(
        Feature("age", "Age", 25, 90, 55, 1, "years"),
        Feature("sex", "Sex", default=0, options={0: "Female", 1: "Male"},
                help="As recorded in the dataset."),
        Feature("cp", "Chest pain type", default=3, options={
            1: "Typical angina", 2: "Atypical angina",
            3: "Non-anginal pain", 4: "Asymptomatic"}),
        Feature("trestbps", "Resting blood pressure", 80, 220, 130, 1, "mm Hg",
                "Systolic, on admission to hospital."),
        Feature("chol", "Serum cholesterol", 100, 600, 240, 1, "mg/dL"),
        Feature("fbs", "Fasting blood sugar above 120 mg/dL", default=0, options=YES_NO),
        Feature("restecg", "Resting ECG", default=0, options={
            0: "Normal", 1: "ST-T wave abnormality",
            2: "Left ventricular hypertrophy"}),
        Feature("thalach", "Maximum heart rate achieved", 60, 220, 150, 1, "bpm",
                "During the exercise test."),
        Feature("exang", "Exercise-induced angina", default=0, options=YES_NO),
        Feature("oldpeak", "ST depression (exercise vs rest)", 0.0, 7.0, 0.8, 0.1),
        Feature("slope", "Slope of peak exercise ST segment", default=1, options={
            1: "Upsloping", 2: "Flat", 3: "Downsloping"}),
        Feature("ca", "Major vessels coloured by fluoroscopy", 0, 3, 0, 1,
                help="0 to 3. Leave blank if not measured.", optional=True),
        Feature("thal", "Thallium stress test", default=3, options={
            3: "Normal", 6: "Fixed defect", 7: "Reversible defect"}),
    ),
)

DISEASES = {d.key: d for d in (DIABETES, HEART)}
