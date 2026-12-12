"""Final testing script. Run:  python final_testing.py
Runs fixed test scenarios against model.joblib, prints a table and saves test_report.csv.
Take a screenshot of the printed table as evidence for the 'Final testing' milestone."""
import sys
import pandas as pd
from cardio_utils import load_bundle, predict_risk, risk_label

LOW = dict(age=30, gender=0, height=168, weight=60, ap_hi=110, ap_lo=70, cholesterol=1, gluc=1, smoke=0, alco=0, active=1)
HIGH = dict(age=62, gender=1, height=170, weight=95, ap_hi=165, ap_lo=105, cholesterol=3, gluc=3, smoke=1, alco=0, active=0)
MID = dict(age=50, gender=0, height=162, weight=72, ap_hi=130, ap_lo=85, cholesterol=2, gluc=1, smoke=0, alco=0, active=1)

def changed(base, **kw):
    d = dict(base); d.update(kw); return d

bundle = load_bundle("model.joblib")
rows, failures = [], 0

def record(name, expectation, outcome, ok):
    global failures
    failures += (not ok)
    rows.append([name, expectation, outcome, "PASS" if ok else "FAIL"])

# 1. valid scenarios: probability is a number between 0 and 1
probs = {}
for name, raw in [("Low-risk profile", LOW), ("Borderline profile", MID), ("High-risk profile", HIGH)]:
    p = predict_risk(bundle, raw); probs[name] = p
    record(name, "probability in [0, 1]", f"{p:.3f} ({risk_label(p)})", 0.0 <= p <= 1.0)

# 2. sanity: the obviously riskier patient must get a higher probability
record("High-risk > low-risk", "p_high > p_low", f"{probs['High-risk profile']:.3f} vs {probs['Low-risk profile']:.3f}",
       probs["High-risk profile"] > probs["Low-risk profile"])

# 3. the same input gives the same output (deterministic)
record("Deterministic output", "same input, same probability", "identical" if predict_risk(bundle, HIGH) == predict_risk(bundle, HIGH) else "different",
       predict_risk(bundle, HIGH) == predict_risk(bundle, HIGH))

# 4. invalid inputs must be rejected with a clear error
invalid = {
    "Systolic below diastolic": changed(LOW, ap_hi=100, ap_lo=120),
    "Height out of range": changed(LOW, height=300),
    "Weight out of range": changed(LOW, weight=5),
    "Cholesterol level 7": changed(LOW, cholesterol=7),
    "Negative blood pressure": changed(LOW, ap_hi=-120),
    "Missing field": {k: v for k, v in LOW.items() if k != "age"},
}
for name, raw in invalid.items():
    try:
        predict_risk(bundle, raw); record(name, "rejected with ValueError", "accepted (bad)", False)
    except ValueError as err:
        record(name, "rejected with ValueError", "rejected: " + str(err)[:45], True)

report = pd.DataFrame(rows, columns=["Test case", "Expected", "Observed", "Result"])
pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 60)
print(report.to_string(index=False))
report.to_csv("test_report.csv", index=False)
print(f"\n{len(report) - failures}/{len(report)} tests passed. Saved test_report.csv")
sys.exit(1 if failures else 0)
