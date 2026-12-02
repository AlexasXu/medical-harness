"""Independent prediction heads, shared backbone, masking and checkpoint compatibility."""
import copy
import functools
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HAS_TORCH = importlib.util.find_spec("torch") is not None


def isolated_native_runtime(method):
    """FAISS and torch wheels may load conflicting OpenMP libraries on macOS."""
    @functools.wraps(method)
    def wrapped(self):
        if os.environ.get("HARNESS_TRANSFORMER_TEST_CHILD") == "1":
            return method(self)
        environment = dict(os.environ, HARNESS_TRANSFORMER_TEST_CHILD="1")
        result = subprocess.run([sys.executable, str(Path(__file__).resolve()),
                                 f"{type(self).__name__}.{method.__name__}"],
                                cwd=ROOT, env=environment, capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
    return wrapped


@unittest.skipUnless(HAS_TORCH, "optional torch dependency")
class ForecastTransformerTests(unittest.TestCase):
    def inputs(self, actions=10):
        import torch
        from forecasting.spec import STATIC_FEATURES
        return [torch.randn(3, 24, 40), torch.randn(3, 24, actions),
                torch.randn(3, len(STATIC_FEATURES)), torch.randn(3, 4), torch.ones(3, 4)]

    @isolated_native_runtime
    def test_four_independent_heads_start_at_last_value_baseline(self):
        import torch
        from forecasting.model import MultiHeadTransformer
        from forecasting.spec import TARGETS
        model = MultiHeadTransformer()
        inputs = self.inputs()
        self.assertEqual(list(model.prediction_heads), TARGETS)
        self.assertEqual(len({id(p) for h in model.prediction_heads.values() for p in h.parameters()}), 16)
        np.testing.assert_allclose(model(*inputs).detach().numpy(), inputs[3].numpy(), atol=0)
        with torch.no_grad():
            model.prediction_heads["glucose"][-1].bias.fill_(2)
        actual = model(*inputs)-inputs[3]
        np.testing.assert_allclose(actual.detach().numpy(), [[2, 0, 0, 0]]*3, atol=1e-6)

    @isolated_native_runtime
    def test_shared_encoder_has_distinct_layers_and_receives_gradients(self):
        import torch
        from forecasting.model import MultiHeadTransformer, masked_huber
        model = MultiHeadTransformer()
        self.assertFalse(torch.equal(model.encoder.layers[0].self_attn.in_proj_weight,
                                     model.encoder.layers[1].self_attn.in_proj_weight))
        for head in model.prediction_heads.values():
            torch.nn.init.uniform_(head[-1].weight, -.05, .05)
        prediction = model(*self.inputs())
        loss = masked_huber(prediction, torch.zeros_like(prediction), torch.ones_like(prediction))
        loss.backward()
        for block in model.encoder.layers:
            grad = block.self_attn.in_proj_weight.grad
            self.assertTrue(torch.isfinite(grad).all())
            self.assertGreater(float(grad.abs().sum()), 0)
        for head in model.prediction_heads.values():
            self.assertGreater(float(head[-1].weight.grad.abs().sum()), 0)

    @isolated_native_runtime
    def test_missing_target_head_has_zero_data_gradient(self):
        import torch
        from forecasting.model import MultiHeadTransformer, masked_huber
        model = MultiHeadTransformer()
        prediction = model(*self.inputs())
        target = torch.ones_like(prediction); target[:, 2] = float("nan")
        mask = torch.ones_like(prediction); mask[:, 2] = 0
        loss = masked_huber(prediction, target, mask)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for parameter in model.prediction_heads["potassium"].parameters():
            self.assertEqual(float(parameter.grad.abs().sum()), 0)

    @isolated_native_runtime
    def test_x_only_cannot_read_actions_and_positions_encode_time(self):
        import torch
        from forecasting.model import MultiHeadTransformer
        model = MultiHeadTransformer(use_actions=False).eval()
        inputs = self.inputs()
        for head in model.prediction_heads.values():
            torch.nn.init.uniform_(head[-1].weight, -.05, .05)
        with torch.no_grad():
            first = model(*inputs)
            inputs[1] = torch.randn_like(inputs[1])*100
            self.assertTrue(torch.equal(first, model(*inputs)))
        self.assertFalse(torch.equal(model.position_encoding[0], model.position_encoding[1]))
        for parameters in [{"attention_heads": 5}, {"num_layers": 0}, {"attention_heads": 0}]:
            with self.assertRaises(ValueError):
                MultiHeadTransformer(**parameters)
        bad = self.inputs(); bad[0] = torch.zeros(3, 25, 40)
        with self.assertRaises(ValueError):
            model(*bad)

    @isolated_native_runtime
    def test_reload_strips_future_y_and_detects_changed_normalizer(self):
        import torch
        from forecasting.dataset import dump_json, file_sha256
        from forecasting.features import fit_normalizer
        from forecasting.inference import predict_case
        from forecasting.model import MultiHeadTransformer
        from forecasting.spec import SPEC, STATIC_FEATURES, TARGETS
        sample = {"sample_id": "one", "subject_id": 1, "split": "train",
                  "static": {key: 0 for key in STATIC_FEATURES}, "x_events": [], "a_events": [],
                  "y": [5., 100., 4., 140.], "y_mask": [1]*4, "label_events": [None]*4}
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            dump_json(directory/"normalizer.json", fit_normalizer([sample]))
            dump_json(directory/"training_manifest.json", {"backbone": "transformer"})
            model = MultiHeadTransformer()
            torch.save({"state_dict": model.state_dict(), "backbone": "transformer", "use_actions": True,
                        "hidden_size": 48, "num_layers": 2, "task_version": SPEC.version, "best_epoch": 0,
                        "sequence_size": 40, "action_size": 10, "attention_heads": 4, "feedforward_size": 96,
                        "prediction_targets": TARGETS, "normalizer_sha256": file_sha256(directory/"normalizer.json")},
                       directory/"transformer_xa.pt")
            first = predict_case(directory, sample)
            modified = copy.deepcopy(sample); modified["y"] = [1e20]*4
            modified["y_mask"] = [0]*4; modified["label_events"] = [{"value": 1e20}]*4
            self.assertEqual(first, predict_case(directory, modified))
            self.assertEqual(first["backbone"], "transformer")
            self.assertFalse(first["future_y_used"])
            (directory/"normalizer.json").write_text((directory/"normalizer.json").read_text()+"\n")
            with self.assertRaises(ValueError):
                predict_case(directory, sample)


class ArchitectureComparisonTests(unittest.TestCase):
    def test_validation_selection_and_fixed_normalizer_requirement(self):
        from forecasting.architecture_study import summarize_architecture_runs
        from forecasting.dataset import dump_json
        from forecasting.spec import TARGETS
        with tempfile.TemporaryDirectory() as tmp:
            runs = []
            for backbone, huber, mae in [("gru", .2, .5), ("transformer", .3, .4)]:
                directory = Path(tmp)/backbone; directory.mkdir(); runs.append(directory)
                model = backbone+"_xa"
                dump_json(directory/"normalizer.json", {"targets": {t: {"std": 1} for t in TARGETS}})
                dump_json(directory/"audit_report.json", {"passed": True})
                dump_json(directory/"training_manifest.json", {"batch_size": 64, "learning_rate": .001,
                          "weight_decay": .01, "max_epochs": 50, "early_stop_patience": 12})
                dump_json(directory/"evaluation_report.json", {
                    "backbone": backbone, "feature_variant": "base", "data_sha256": "same", "task": {},
                    "split_patients": {}, "num_layers": 2, "hidden_size": 48, "seed": 1,
                    "attention_heads": 4, "independent_prediction_heads": 4,
                    "training": {model: {"best_validation_loss": huber, "best_epoch": 1, "parameters": 100}},
                    "evaluation": {"validation": {model: {"macro_normalized_mae": mae,
                                                           "targets": {t: {"mae": mae} for t in TARGETS}}}}})
                row = {"sample_id": "one", "subject_id": 1, "split": "validation", "targets": [
                    {"target": t, "unit": "unit", "y_mask": 1, "observed_y": 1., "predictions": {model: 1+mae}}
                    for t in TARGETS]}
                (directory/"predictions.jsonl").write_text(json.dumps(row)+"\n")
            summary = summarize_architecture_runs(runs, Path(tmp)/"summary.json")
            self.assertEqual(summary["selected_by_validation"], "gru_base")
            self.assertLess(summary["groups"]["transformer_base"]["mean_paired_mae_difference"], 0)
            with (runs[1]/"normalizer.json").open("a") as f:
                f.write("\n")
            with self.assertRaises(ValueError):
                summarize_architecture_runs(runs, Path(tmp)/"summary.json")


if __name__ == "__main__":
    unittest.main()
