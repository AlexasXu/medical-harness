"""Task invariants and a tiny raw-CSV -> model -> reload end-to-end check."""
import copy
import csv
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from forecasting.dataset import (choose_label, is_known_input, load_one_sample,
                                 select_effective_prefix, split_patient, valid_lab)
from forecasting.features import encode_sample, fit_normalizer
from forecasting.spec import STATIC_FEATURES, TARGETS


def sample_row(split="train", subject=1):
    return {"sample_id": f"mimic-{subject}-1", "subject_id": subject, "hadm_id": 1,
            "split": split, "static": {name: 0 for name in STATIC_FEATURES},
            "x_events": [], "a_events": [], "y": [5.0, 100.0, 4.0, 140.0],
            "y_mask": [1, 1, 1, 1], "label_events": [None]*4, "history_sources": []}


class ForecastDefinitionTests(unittest.TestCase):
    def test_depth_selection_uses_validation_and_requires_identical_data(self):
        from forecasting.depth_study import summarize_depth_runs
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for layers, val_loss, test_mae in [(1, 0.2, 0.9), (2, 0.3, 0.1)]:
                directory = Path(tmp)/f"layers_{layers}"
                directory.mkdir()
                (directory/"normalizer.json").write_text("{}")
                (directory/"audit_report.json").write_text(json.dumps({"passed": True}))
                report = {"data_sha256": "shared", "task": {}, "seed": 1,
                          "num_layers": layers, "split_patients": {"train": 10, "test": 3},
                          "training": {name: {"best_epoch": 1, "best_validation_loss": val_loss,
                                                "parameters": layers*100,
                                                "history": [{"epoch": 1, "training_loss": 0.1}]}
                                       for name in ["gru_x", "gru_xa"]},
                          "evaluation": {"test": {name: {"macro_normalized_mae": test_mae, "targets": {}}
                                                   for name in ["gru_x", "gru_xa"]}}}
                (directory/"evaluation_report.json").write_text(json.dumps(report))
                runs.append(directory)
            summary = summarize_depth_runs(runs, Path(tmp)/"summary.json")
            self.assertEqual(summary["selected_by_validation"]["gru_xa"]["num_layers"], 1)
            report["data_sha256"] = "changed"
            (runs[-1]/"evaluation_report.json").write_text(json.dumps(report))
            with self.assertRaises(ValueError):
                summarize_depth_runs(runs, Path(tmp)/"summary.json")

    def test_paired_comparison_rejects_changed_labels_and_ignores_new_test_cases(self):
        from forecasting.comparison import compare_runs
        with tempfile.TemporaryDirectory() as tmp:
            old, new = Path(tmp)/"old", Path(tmp)/"new"
            old.mkdir(); new.mkdir()
            def prediction(sample_id, error):
                return {"sample_id": sample_id, "split": "test", "targets": [
                    {"target": target, "unit": "unit", "y_mask": 1, "observed_y": 2.0,
                     "predictions": {"gru_x": 2.0+error}} for target in TARGETS]}
            (old/"normalizer.json").write_text(json.dumps({"targets": {t: {"std": 1.0} for t in TARGETS}}))
            (old/"predictions.jsonl").write_text(json.dumps(prediction("shared", 1))+"\n")
            rows = [prediction("shared", 0), prediction("new_patient", 100)]
            (new/"predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
            report = compare_runs(old, new)
            self.assertEqual(report["common_effective_patients"], 1)
            self.assertEqual(report["models"]["gru_x"]["relative_mae_improvement_percent"], 100)
            rows[0]["targets"][0]["observed_y"] = 5.0
            (new/"predictions.jsonl").write_text("\n".join(json.dumps(r) for r in rows)+"\n")
            with self.assertRaises(ValueError):
                compare_runs(old, new)

    def test_effective_target_retains_unlabeled_prefix_and_checks_valid_units(self):
        import pandas as pd
        cohort = pd.DataFrame({"hadm_id": [11, 12, 13, 14, 15]})
        labs = pd.DataFrame([
            {"hadm_id": h, "admittime": "2200-01-01", "charttime": "2200-01-03",
             "itemid": 50931, "value": 180, "unit": u}
            for h, u in [(11, "unknown"), (12, "mg/dL"), (14, "mg/dL"), (15, "mg/dL")]])
        selected, selection = select_effective_prefix(cohort, labs, 2)
        self.assertEqual(selected.hadm_id.tolist(), [11, 12, 13, 14])
        self.assertEqual(selection["effective_patients"], 2)
        self.assertEqual(selection["candidate_patients_with_y"], 3)
        with self.assertRaises(ValueError):
            select_effective_prefix(cohort, labs, 4)

    def test_label_selects_nearest_then_earlier_with_boundary_inclusion(self):
        candidates = [{"time_since_admission_hours": h, "value": h, "source_id": i}
                      for i, h in enumerate([41.9, 42, 47, 49, 54, 54.1])]
        self.assertEqual(choose_label(candidates)["value"], 47)
        self.assertEqual(choose_label([candidates[1], candidates[4]])["value"], 42)
        self.assertIsNone(choose_label([candidates[0], candidates[-1]]))

    def test_label_same_time_has_stable_source_id_tiebreak(self):
        candidates = [{"time_since_admission_hours": 48, "source_id": i, "value": v}
                      for i, v in [(9, 4.0), (3, 5.0)]]
        self.assertEqual(choose_label(candidates)["source_id"], 3)

    def test_charttime_alone_cannot_make_delayed_result_known(self):
        row = {"time_since_admission_hours": 23, "available_since_admission_hours": 25}
        self.assertFalse(is_known_input(row))
        row["available_since_admission_hours"] = 24
        self.assertTrue(is_known_input(row))
        row["available_since_admission_hours"] = None
        self.assertFalse(is_known_input(row))

    def test_units_and_technical_invalid_values(self):
        self.assertAlmostEqual(valid_lab(50912, 1.4, "mg/dL")[1], 123.76)
        self.assertAlmostEqual(valid_lab(50931, 180.1559, "mg/dL")[1], 10)
        self.assertIsNone(valid_lab(50912, 1.4, "mmol/L"))
        self.assertIsNone(valid_lab(50971, 4000, "mEq/L"))
        self.assertIsNone(valid_lab(50983, float("nan"), "mEq/L"))

    def test_splits_stable_at_patient_level(self):
        for patient in range(100):
            self.assertEqual(split_patient(patient), split_patient(patient))
        self.assertEqual({split_patient(p) for p in range(100)}, {"train", "validation", "test"})

    def test_normalization_cannot_see_validation_or_test(self):
        train = sample_row()
        validation = sample_row("validation", 2)
        first = fit_normalizer([train, validation])
        validation["y"] = [1e10]*4
        validation["static"]["age_capped_90"] = 1e10
        self.assertEqual(first, fit_normalizer([train, validation]))

    def test_never_measured_target_falls_back_to_training_target_mean(self):
        train = sample_row()
        norm = fit_normalizer([train])
        case = sample_row("test", 2)
        encoded = encode_sample(case, norm)
        np.testing.assert_array_equal(encoded["last_mask"], [0, 0, 0, 0])
        np.testing.assert_allclose(encoded["baseline"], [0, 0, 0, 0])
        np.testing.assert_allclose(encoded["last_values"], train["y"])

    def test_unseen_positive_static_flag_is_not_divided_by_tiny_std(self):
        norm = fit_normalizer([sample_row()])
        case = sample_row("test", 2)
        case["static"]["kidney_disease"] = 1
        encoded = encode_sample(case, norm)
        self.assertEqual(encoded["static"][STATIC_FEATURES.index("kidney_disease")], 1)

    def test_delayed_input_enters_sequence_at_available_hour(self):
        train = sample_row()
        train["x_events"] = [{"variable": "glucose", "value": 7.0, "source_id": 1,
                              "time_since_admission_hours": 2.5, "available_since_admission_hours": 5.5}]
        norm = fit_normalizer([train])
        encoded = encode_sample(train, norm)
        self.assertEqual(encoded["sequence"][2, 1], 0)  # observation mask
        self.assertEqual(encoded["sequence"][5, 1], 1)
        self.assertAlmostEqual(encoded["sequence"][5, 3], (6-2.5)/24)


HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_DUCKDB = importlib.util.find_spec("duckdb") is not None


@unittest.skipUnless(HAS_TORCH, "optional forecasting torch dependency")
class ForecastModelTests(unittest.TestCase):
    def test_stacked_gru_layers_receive_gradients_and_keep_four_outputs(self):
        import torch
        from forecasting.model import ResidualGRU
        from forecasting.spec import STATIC_FEATURES, TREATMENTS, VARIABLES
        previous_parameters = 0
        for layers in [1, 2, 3]:
            model = ResidualGRU(num_layers=layers)
            torch.nn.init.uniform_(model.head[-1].weight, -0.05, 0.05)
            inputs = [torch.randn(1, 24, len(VARIABLES)*4), torch.randn(1, 24, len(TREATMENTS)),
                      torch.randn(1, len(STATIC_FEATURES)), torch.zeros(1, 4), torch.ones(1, 4)]
            result = model(*inputs)
            self.assertEqual(tuple(result.shape), (1, 4))
            result.sum().backward()
            for layer in range(layers):
                grad = getattr(model.gru, f"weight_ih_l{layer}").grad
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(float(grad.abs().sum()), 0)
            parameters = sum(p.numel() for p in model.parameters())
            self.assertGreater(parameters, previous_parameters)
            previous_parameters = parameters
        with self.assertRaises(ValueError):
            ResidualGRU(num_layers=0)

    def test_missing_targets_do_not_affect_loss_or_gradient(self):
        import torch
        from forecasting.model import masked_huber
        prediction = torch.tensor([[2.0, 10.0]], requires_grad=True)
        target = torch.tensor([[1.0, float("nan")]])
        mask = torch.tensor([[1.0, 0.0]])
        loss = masked_huber(prediction, target, mask)
        self.assertAlmostEqual(float(loss.detach()), 0.5)
        loss.backward()
        self.assertEqual(float(prediction.grad[0, 1]), 0.0)

    def test_all_missing_loss_is_zero(self):
        import torch
        from forecasting.model import masked_huber
        loss = masked_huber(torch.tensor([[3.0]]), torch.tensor([[float("nan")]]), torch.tensor([[0.0]]))
        self.assertEqual(float(loss), 0)

    def test_x_only_architecture_cannot_read_treatment_history(self):
        import torch
        from forecasting.model import ResidualGRU
        from forecasting.spec import STATIC_FEATURES, TREATMENTS, VARIABLES
        model = ResidualGRU(use_actions=False)
        inputs = [torch.zeros(1, 24, len(VARIABLES)*4), torch.zeros(1, 24, len(TREATMENTS)),
                  torch.zeros(1, len(STATIC_FEATURES)), torch.zeros(1, 4), torch.zeros(1, 4)]
        a = model(*inputs)
        inputs[1] = torch.randn_like(inputs[1])
        b = model(*inputs)
        self.assertTrue(torch.equal(a, b))


@unittest.skipUnless(HAS_TORCH and HAS_DUCKDB, "optional forecasting dependencies")
class ForecastEndToEndTests(unittest.TestCase):
    def test_raw_tables_to_labels_training_and_reload_without_y(self):
        from forecasting.audit import audit_run
        from forecasting.dataset import build_dataset, load_samples
        from forecasting.inference import predict_case
        def write_csv(path, fields, rows):
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fields)
                writer.writeheader(); writer.writerows(rows)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)/"source"; output = Path(tmp)/"output"
            start = datetime(2200, 1, 1)
            ts = lambda h: (start+timedelta(hours=h)).isoformat(sep=" ")
            n = 60
            write_csv(root/"hosp/patients.csv", ["subject_id", "gender", "anchor_age", "anchor_year"],
                      [{"subject_id": i, "gender": "M", "anchor_age": 60, "anchor_year": 2200} for i in range(1,n+1)])
            write_csv(root/"hosp/admissions.csv", ["subject_id","hadm_id","admittime","dischtime","deathtime"],
                      [{"subject_id":i,"hadm_id":i+1000,"admittime":ts(0),"dischtime":ts(60),"deathtime":""} for i in range(1,n+1)])
            write_csv(root/"hosp/diagnoses_icd.csv", ["subject_id","hadm_id","icd_code","icd_version"],
                      [{"subject_id":1,"hadm_id":1001,"icd_code":"E11","icd_version":"10"}])
            labs=[]
            for i in range(1,n+1):
                for itemid,value,unit in [(50931,110+i,"mg/dL"),(50912,1+i/100,"mg/dL"),
                                          (50971,4+i/100,"mEq/L"),(50983,138+i/100,"mEq/L")]:
                    for hour in [2, 47, 49]:
                        labs.append({"labevent_id":len(labs)+1,"subject_id":i,"hadm_id":i+1000,
                                     "itemid":itemid,"charttime":ts(hour),"storetime":ts(hour+0.5),
                                     "valuenum":value,"valueuom":unit})
            write_csv(root/"hosp/labevents.csv", list(labs[0]), labs)
            write_csv(root/"icu/chartevents.csv", ["subject_id","hadm_id","stay_id","itemid","charttime","storetime","valuenum","valueuom"], [])
            write_csv(root/"hosp/emar.csv", ["subject_id","hadm_id","emar_id","medication","charttime","storetime","event_txt"],
                      [{"subject_id":1,"hadm_id":1001,"emar_id":"1-1","medication":"Insulin", "charttime":ts(3),"storetime":ts(3.1),"event_txt":"Administered"}])
            write_csv(root/"icu/procedureevents.csv", ["subject_id","hadm_id","orderid","itemid","starttime","endtime","storetime","statusdescription"], [])
            write_csv(root/"icu/d_items.csv", ["itemid","label"], [])
            build_dataset(root, output, patients=n)
            samples = load_samples(output/"samples.jsonl")
            indexed = load_one_sample(output/"samples.jsonl", sample_id=samples[-1]["sample_id"])
            self.assertEqual(indexed, samples[-1])
            self.assertEqual(len(samples), n)
            self.assertEqual(samples[0]["label_events"][0]["time_since_admission_hours"], 47)
            self.assertTrue(all(s["static"]["diabetes"] == 0 for s in samples))  # no current discharge diagnosis leakage
            # Production training is a separate CLI process. FAISS (the resident
            # agent) and PyTorch ship separate OpenMP runtimes on macOS; do not
            # change their thread pools in the same parent process.
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]/"scripts/run_mimic_forecast.py"),
                 "--stage", "train", "--output-dir", str(output), "--epochs", "2"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
            self.assertTrue(audit_run(output)["passed"])
            case = next(s for s in samples if s["split"] == "test")
            first = predict_case(output, case)
            modified = copy.deepcopy(case)
            modified["y"] = [1e20]*4
            self.assertEqual(first, predict_case(output, modified))
            self.assertFalse(first["future_y_used"])
            predictions = [json.loads(line) for line in (output/"predictions.jsonl").read_text().splitlines()]
            saved = next(p for p in predictions if p["sample_id"] == case["sample_id"])
            np.testing.assert_allclose([r["value"] for r in first["predictions"]],
                                       [r["predictions"]["gru_xa"] for r in saved["targets"]], rtol=1e-5)
            model_only = Path(tmp)/"three_layers"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]/"scripts/run_mimic_forecast.py"),
                 "--stage", "train", "--dataset-dir", str(output), "--output-dir", str(model_only),
                 "--layers", "3", "--epochs", "2"], capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
            self.assertFalse((model_only/"samples.jsonl").exists())
            self.assertTrue(audit_run(model_only)["passed"])
            self.assertEqual(predict_case(model_only, case)["num_layers"], 3)
            from forecasting.treatment import build_treatment_context
            context_dir = Path(tmp)/"context"
            write_csv(root/"hosp/emar_detail.csv", ["subject_id", "emar_id", "parent_field_ordinal", "dose_given", "dose_given_unit", "route"],
                      [{"subject_id": 1, "emar_id": "1-1", "parent_field_ordinal": "1.1", "dose_given": "2", "dose_given_unit": "UNIT", "route": "SC"}])
            write_csv(root/"icu/inputevents.csv", ["subject_id", "hadm_id", "stay_id", "orderid", "itemid", "starttime", "endtime", "storetime", "amount", "amountuom", "statusdescription"],
                      [{"subject_id": 1, "hadm_id": 1001, "stay_id": 1, "orderid": 1, "itemid": 225158,
                        "starttime": ts(4), "endtime": ts(5), "storetime": ts(5.1), "amount": 100,
                        "amountuom": "mL", "statusdescription": "FinishedRunning"}])
            context = build_treatment_context(output, root, context_dir)
            self.assertEqual(context["dose_status"]["observed"], 1)
            self.assertEqual(context["fluid_events"], 1)
            enhanced = Path(tmp)/"enhanced"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]/"scripts/run_mimic_forecast.py"),
                 "--stage", "train", "--dataset-dir", str(output), "--output-dir", str(enhanced),
                 "--features", "combined", "--context-dir", str(context_dir), "--models", "gru_xa",
                 "--training-seed", "99", "--validation-only", "--epochs", "2"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
            self.assertNotIn("test", json.loads((enhanced/"evaluation_report.json").read_text())["evaluation"])
            self.assertTrue(audit_run(enhanced)["passed"])
            first = predict_case(enhanced, case)
            modified = copy.deepcopy(case); modified["y"] = [1e20]*4
            self.assertEqual(first, predict_case(enhanced, modified))
            self.assertEqual(first["feature_variant"], "combined")
            self.assertEqual(split_patient(case["subject_id"]), case["split"])  # training seed did not change split
            transformer_dir = Path(tmp)/"transformer"
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]/"scripts/run_mimic_forecast.py"),
                 "--stage", "train", "--dataset-dir", str(output), "--output-dir", str(transformer_dir),
                 "--backbone", "transformer", "--layers", "2", "--features", "combined", "--context-dir", str(context_dir),
                 "--models", "transformer_xa", "--validation-only", "--epochs", "2"],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
            self.assertTrue(audit_run(transformer_dir)["passed"])
            proc = subprocess.run(
                [sys.executable, str(Path(__file__).resolve().parents[1]/"scripts/predict_mimic_forecast.py"),
                 "--output-dir", str(transformer_dir), "--sample-id", case["sample_id"]],
                capture_output=True, text=True, timeout=60)
            self.assertEqual(proc.returncode, 0, proc.stdout+proc.stderr)
            reloaded = json.loads(proc.stdout)
            self.assertEqual(reloaded["model"], "transformer_xa")
            self.assertFalse(reloaded["future_y_used"])
            saved = next(json.loads(line) for line in (transformer_dir/"predictions.jsonl").read_text().splitlines()
                         if json.loads(line)["sample_id"] == case["sample_id"])
            np.testing.assert_allclose([r["value"] for r in reloaded["predictions"]],
                                       [r["predictions"]["transformer_xa"] for r in saved["targets"]], rtol=1e-5)
            # Audit must fail if even one X is silently made available after cutoff.
            samples[0]["x_events"][0]["available_since_admission_hours"] = 25
            with (output/"samples.jsonl").open("w") as f:
                for s in samples: f.write(json.dumps(s)+"\n")
            self.assertFalse(audit_run(output)["passed"])


if __name__ == "__main__":
    unittest.main()
