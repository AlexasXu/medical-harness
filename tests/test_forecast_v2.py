"""Dose safety, causal trend features, train-only vocabulary and paired diagnostics."""
import copy
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from forecasting.diagnostics import change_class, fit_change_thresholds, paired_bootstrap
from forecasting.features import encode_sample, fit_normalizer
from forecasting.spec import STATIC_FEATURES, TARGETS, TREATMENTS
from forecasting.treatment import aggregate_emar_detail, dose_key, parse_dose


def case(split="train", subject=1):
    return {"sample_id": f"mimic-{subject}-1", "subject_id": subject, "hadm_id": subject,
            "split": split, "static": {key: 0 for key in STATIC_FEATURES},
            "x_events": [], "a_events": [], "y": [5., 100., 4., 140.], "y_mask": [1]*4,
            "treatment_context": {"emar_details": {}, "fluids": []}}


def event(time, available, value):
    return {"variable": "glucose", "value": value, "time_since_admission_hours": time,
            "available_since_admission_hours": available, "source_id": str(time)}


class ForecastV2Tests(unittest.TestCase):
    def test_feature_selection_uses_validation_huber_and_rejects_different_cohorts(self):
        from forecasting.feature_study import summarize_feature_runs
        with tempfile.TemporaryDirectory() as tmp:
            directories = []
            for variant, huber, mae in [("base", .2, .5), ("trend", .3, .4)]:
                directory = Path(tmp)/variant; directory.mkdir()
                directories.append(directory)
                (directory/"audit_report.json").write_text(json.dumps({"passed": True}))
                (directory/"normalizer.json").write_text(json.dumps({"targets": {t: {"std": 1} for t in TARGETS}}))
                report = {"data_sha256": "fixed", "task": {}, "seed": 1, "training_seed": 2,
                          "feature_variant": variant, "num_layers": 2, "hidden_size": 48, "split_patients": {},
                          "training": {"gru_xa": {"best_validation_loss": huber, "best_epoch": 1, "parameters": 100}},
                          "evaluation": {"validation": {"gru_xa": {"macro_normalized_mae": mae,
                                                                  "targets": {t: {"mae": mae} for t in TARGETS}}}}}
                (directory/"evaluation_report.json").write_text(json.dumps(report))
                prediction = {"sample_id": "same", "subject_id": 1, "split": "validation", "targets": [
                    {"target": t, "unit": "unit", "y_mask": 1, "observed_y": 1., "predictions": {"gru_xa": 1.+mae}}
                    for t in TARGETS]}
                (directory/"predictions.jsonl").write_text(json.dumps(prediction)+"\n")
            result = summarize_feature_runs(directories, Path(tmp)/"summary.json")
            self.assertEqual(result["selected_by_validation"], "base")
            report["data_sha256"] = "changed"
            (directories[-1]/"evaluation_report.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                summarize_feature_runs(directories, Path(tmp)/"summary.json")

    def test_actual_components_not_prescribed_parent_and_duplicates_not_double_counted(self):
        rows = [{"parent_field_ordinal": None, "dose_due": "999", "dose_given": "999", "dose_given_unit": "mg"},
                {"parent_field_ordinal": "1.1", "dose_given": "100", "dose_given_unit": "mg", "route": "PO"},
                {"parent_field_ordinal": "1.2", "dose_given": "100", "dose_given_unit": "mg", "route": "PO"}]
        result = aggregate_emar_detail(rows+[rows[1]])
        self.assertEqual(result["dose"], 200)
        self.assertEqual(result["component_count"], 2)
        self.assertIsNone(aggregate_emar_detail(rows[:1])["dose"])

    def test_conflicts_partial_unknowns_and_mixed_units_are_not_guessed(self):
        a = {"parent_field_ordinal": "1.1", "dose_given": "10", "dose_given_unit": "mg"}
        for b in [{**a, "dose_given": "20"},
                  {**a, "parent_field_ordinal": "1.2", "dose_given": "1-2"},
                  {**a, "parent_field_ordinal": "1.2", "dose_given_unit": "mL"}]:
            self.assertIsNone(aggregate_emar_detail([a, b])["dose"])
        self.assertIsNone(parse_dose("10", "unknown"))
        self.assertIsNone(parse_dose("-2", "mg"))
        self.assertEqual(parse_dose("1", "g"), (1000., "mg"))
        self.assertEqual(parse_dose("0", "UNIT"), (0., "unit"))

    def test_drugs_and_units_do_not_share_a_dose_key(self):
        a = {"category": "diuretics", "name": "Furosemide"}
        b = {**a, "name": "Bumetanide"}
        self.assertNotEqual(dose_key(a, {"dose": 1, "dose_unit": "mg"}),
                            dose_key(b, {"dose": 1, "dose_unit": "mg"}))

    def test_trends_are_causal_and_require_two_distinct_measurement_times(self):
        sample = case()
        sample["x_events"] = [event(4, 4, 5), event(5, 7, 7), event(23, 25, 999)]
        norm = fit_normalizer([sample], "trend")
        encoded = encode_sample(sample, norm)
        self.assertEqual(encoded["sequence"].shape, (24, 80))
        self.assertEqual(encoded["sequence"][5, 43], 0)
        self.assertEqual(encoded["sequence"][6, 43], 1)
        self.assertGreater(encoded["sequence"][6, 40], 0)
        modified = copy.deepcopy(sample)
        modified["x_events"][-1]["value"] = -999
        np.testing.assert_array_equal(encoded["sequence"], encode_sample(modified, norm)["sequence"])
        modified["y"] = [1e20]*4
        np.testing.assert_array_equal(encoded["sequence"], encode_sample(modified, norm)["sequence"])

    def test_treatment_vocab_is_train_only_and_missing_context_rejected(self):
        train = []
        for i in range(20):
            row = case(subject=i)
            row["a_events"] = [{"category": "insulin", "name": "Insulin", "source_id": "e",
                                 "source_table": "hosp/emar.csv", "time_since_admission_hours": 2,
                                 "available_since_admission_hours": 2}]
            row["treatment_context"]["emar_details"]["e"] = {"dose": 2., "dose_unit": "unit", "route": "SC"}
            train.append(row)
        validation = copy.deepcopy(train[0]); validation["split"] = "validation"
        validation["a_events"][0]["name"] = "Validation only drug"
        norm = fit_normalizer(train+[validation], "treatment")
        self.assertEqual(list(norm["dose_features"]), ["insulin|unit"])
        validation["treatment_context"]["emar_details"]["e"]["dose"] = 1e12
        self.assertEqual(norm, fit_normalizer(train+[validation], "treatment"))
        original_actions = encode_sample(train[0], norm)["actions"]
        train[0]["treatment_context"]["emar_details"]["unused_parent"] = {"dose": 1e10, "dose_unit": "unit", "route": "IV"}
        np.testing.assert_array_equal(original_actions, encode_sample(train[0], norm)["actions"])
        self.assertEqual(norm, fit_normalizer(train+[validation], "treatment"))
        missing = case(); del missing["treatment_context"]
        with self.assertRaises(ValueError):
            encode_sample(missing, norm)
        np.testing.assert_array_equal(encode_sample(train[0], norm)["actions"][:1],
                                      encode_sample(validation, norm)["actions"][:1])

    def test_delayed_old_treatment_cannot_replace_recent_administration(self):
        row = case()
        row["a_events"] = [{"category": "insulin", "name": "Insulin", "source_id": str(t),
                             "source_table": "hosp/emar.csv", "time_since_admission_hours": t,
                             "available_since_admission_hours": a} for t, a in [(7, 7), (2, 10)]]
        norm = fit_normalizer([row], "treatment")
        encoded = encode_sample(row, norm)
        self.assertAlmostEqual(encoded["actions"][9, len(TREATMENTS)], 3/24)
        self.assertGreater(encoded["actions"][6, len(TREATMENTS)*3], 0)  # unknown dose count

    def test_change_thresholds_ignore_validation_and_bootstrap_is_paired(self):
        def prediction(subject, error, split="validation"):
            return {"subject_id": subject, "split": split, "targets": [
                {"target": target, "unit": "unit", "observed_y": 2., "y_mask": 1,
                 "has_history": True, "last_value": 1., "predictions": {"gru_xa": 2.+error}}
                for target in TARGETS]}
        norm = {"targets": {t: {"std": 1} for t in TARGETS}}
        thresholds = fit_change_thresholds({"a": prediction(1, 0, "train")}, norm)
        self.assertEqual(thresholds["glucose"], 1)
        self.assertEqual(change_class(1, 1), "stable")
        old = {str(i): prediction(i, 1) for i in range(10)}
        new = {str(i): prediction(i, 0) for i in range(10)}
        result = paired_bootstrap(old, new, norm, repeats=20)
        self.assertEqual(result["candidate_minus_reference"], -1)
        self.assertEqual(result["ci95"], [-1, -1])
        new["0"]["targets"][0]["observed_y"] = 3
        with self.assertRaises(ValueError):
            paired_bootstrap(old, new, norm, repeats=20)


if __name__ == "__main__":
    unittest.main()
