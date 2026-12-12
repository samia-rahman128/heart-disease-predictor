"""Unit tests. Run:  python -m unittest -v   (needs model.joblib next to this file)."""
import os
import unittest
import numpy as np
from cardio_utils import (DEFAULT_COLUMNS, build_row, load_bundle, predict_risk, risk_label, to_frame, validate)

LOW = dict(age=30, gender=0, height=168, weight=60, ap_hi=110, ap_lo=70, cholesterol=1, gluc=1, smoke=0, alco=0, active=1)
HIGH = dict(age=62, gender=1, height=170, weight=95, ap_hi=165, ap_lo=105, cholesterol=3, gluc=3, smoke=1, alco=0, active=0)


class TestFeatures(unittest.TestCase):
    def test_bmi_and_pulse_pressure(self):
        row = build_row(HIGH)
        self.assertAlmostEqual(row["bmi"], 95 / 1.7 ** 2, places=6)
        self.assertEqual(row["pulse_pressure"], 60)

    def test_frame_has_requested_column_order(self):
        cols = list(reversed(DEFAULT_COLUMNS))
        self.assertEqual(list(to_frame(LOW, cols).columns), cols)

    def test_risk_label_threshold(self):
        self.assertEqual(risk_label(0.49), "Lower risk")
        self.assertEqual(risk_label(0.50), "Higher risk")


class TestValidation(unittest.TestCase):
    def test_valid_input_has_no_errors(self):
        self.assertEqual(validate(LOW), [])

    def test_invalid_inputs(self):
        bad = [dict(LOW, ap_hi=100, ap_lo=120), dict(LOW, height=300), dict(LOW, gender=2), dict(LOW, cholesterol=0),
               dict(LOW, weight=500), {k: v for k, v in LOW.items() if k != "gluc"}]
        for raw in bad:
            self.assertTrue(validate(raw), raw)


@unittest.skipUnless(os.path.exists("model.joblib"), "model.joblib not found")
class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_bundle("model.joblib")

    def test_probability_range_and_determinism(self):
        p = predict_risk(self.bundle, HIGH)
        self.assertTrue(0.0 <= p <= 1.0)
        self.assertEqual(p, predict_risk(self.bundle, HIGH))

    def test_input_order_does_not_matter(self):
        shuffled = dict(reversed(list(HIGH.items())))
        self.assertEqual(predict_risk(self.bundle, HIGH), predict_risk(self.bundle, shuffled))

    def test_riskier_patient_has_higher_probability(self):
        self.assertGreater(predict_risk(self.bundle, HIGH), predict_risk(self.bundle, LOW))

    def test_invalid_input_raises(self):
        with self.assertRaises(ValueError):
            predict_risk(self.bundle, dict(LOW, ap_hi=100, ap_lo=120))

    def test_model_columns_match_features(self):
        self.assertEqual(sorted(self.bundle["columns"]), sorted(DEFAULT_COLUMNS))


if __name__ == "__main__":
    unittest.main()
