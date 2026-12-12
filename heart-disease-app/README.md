# Interpretable Multi-Model Machine Learning System for Heart Disease Prediction

**Course:** CSE431 Machine Learning, Fall 2026 · **Group:** 03 · **Domain:** Healthcare · Daffodil International University

> **Disclaimer:** Educational prototype, not a medical device. It must not be used to diagnose, screen or guide treatment.

## Team

| Name | Student ID |
|---|---|
| Syeda Samia Rahman | 232-15-128 |
| Anisha Naowar Era | 232-15-617 |
| Meher Niger | 232-15-075 |
| Urmila Das Dipa | 232-15-039 |
| Neeshat Jannat Neesha | 232-15-238 |

## Project overview

The project predicts the presence of cardiovascular disease from 11 routinely collected patient attributes
(age, gender, height, weight, systolic and diastolic blood pressure, cholesterol, glucose, smoking, alcohol, activity).

1. Data-quality audit and cleaning (70,000 raw records, 68,528 after cleaning)
2. Feature engineering: BMI and pulse pressure
3. Leakage-safe stratified 80/20 split with 8 automatic checks
4. Eight models from five families, five-fold cross-validation
5. Hyperparameter tuning (RandomizedSearchCV) and a soft-voting ensemble
6. Explainability with SHAP, LIME, permutation importance and partial dependence
7. Streamlit application (this repository)

**Final model:** FILL (model name) · **Test ROC-AUC:** FILL · **Test accuracy:** FILL

## Dataset

[Cardiovascular Disease dataset (Kaggle, Svetlana Ulianova)](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset), 70,000 records.
The raw file `cardio_train.csv` is **not** included in this repository, following the project guidelines.

## Repository structure

| File / folder | Purpose |
|---|---|
| `notebooks/` | Colab / Kaggle notebooks: EDA, preprocessing, models, tuning, explainability |
| `app.py` | Streamlit web application |
| `cardio_utils.py` | Input validation, feature building and prediction helpers used by the app and the tests |
| `model.joblib` | Saved final model (created by the 04 notebook) |
| `test_app_logic.py` | Unit tests |
| `final_testing.py` | Final-testing script, writes `test_report.csv` |
| `requirements.txt` | Python dependencies |

## Run the app locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

`model.joblib` must be in the same folder as `app.py`. Use the same library versions as in the training notebook
(check with `pip list`) so that the saved model loads correctly.

## Tests

```bash
python -m unittest -v      # unit tests
python final_testing.py    # scenario tests, saves test_report.csv
```

## Live demo

FILL (Streamlit Community Cloud link)

## Notes on AI assistance

Parts of the code and documentation were drafted with the help of an AI assistant (Claude). The team ran, checked and
edited the code and takes responsibility for the final content. See the AI Usage Declaration in the project report.
