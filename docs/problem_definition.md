# Problem definition

## Problem

Health measurements are hard to interpret when several must be weighed together.
MediPredict AI shows how machine learning can combine structured measurements into
a preliminary risk estimate, and is open about how reliable that estimate is.

It is an educational demonstration. It does not diagnose, recommend treatment or
replace a medical professional.

## Prediction tasks

| Task | Question the model answers | Rows | Positive |
|---|---|---|---|
| Diabetes | Does this record resemble those labelled diabetic in the Pima dataset? | 768 | 34.9% |
| Heart disease | Does this record resemble those with heart disease found by angiography in the Cleveland dataset? | 303 | 45.9% |

Both are binary classification on tabular data.

## What counts as success

Missing a person who has the condition is treated as worse than a false alarm, so
recall matters more than accuracy. Success means a correct, reproducible workflow
with clearly stated limitations. No accuracy score is treated as proof of clinical
reliability.

## Out of scope

Diagnosis, treatment advice, hospital system integration, patient monitoring and
storing personal health data.
