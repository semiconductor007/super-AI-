"""No-GPU tests for isolation, fixed configuration and checkpoint provenance."""
import argparse
from contextlib import redirect_stdout
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("evaluation_runner", HERE / "run_evaluation.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


def fixture(root):
    framework = root / "framework"
    part = framework / "participant"
    part.mkdir(parents=True)
    (part / "blurball_runtime").mkdir()
    for filename in ("solution.py", "blurball_solution.py", "blurball_config.json", "bounce_events.py"):
        (part / filename).write_text("# untouched\n")
    (part / "blurball_runtime/inference.py").write_text("# frozen runtime\n")
    (framework / "run.py").write_text("# frozen run\n")
    (framework / ".integrity.json").write_text(json.dumps({"protected": {"run.py": runner.digest(framework / "run.py")}}))
    checkpoint = root / "best_trained.pth"
    checkpoint.write_bytes(b"test checkpoint; never load as torch")
    provenance = root / "provenance.json"
    data = {"checkpoint_sha256": runner.digest(checkpoint),
            "public_validation_gt_used_for_training": False,
            "public_validation_gt_used_for_selection": False,
            "checkpoint_selection": {"selected_epoch": 1, "rule": "Internal grouped holdout metric"}}
    provenance.write_text(json.dumps(data))
    return framework, checkpoint, provenance, data


class EvaluationTests(unittest.TestCase):
    def test_provenance_rejects_epoch_zero_hash_mismatch_and_public_gt(self):
        with tempfile.TemporaryDirectory() as folder:
            framework, checkpoint, provenance, data = fixture(Path(folder))
            self.assertEqual(runner.load_provenance(checkpoint, provenance), data)
            invalid = [{**data, "checkpoint_sha256": "bad"},
                       {**data, "public_validation_gt_used_for_training": True},
                       {**data, "public_validation_gt_used_for_selection": True},
                       {**data, "checkpoint_selection": {"selected_epoch": 0, "rule": "epoch0"}},
                       {**data, "checkpoint_selection": {"selected_epoch": True, "rule": "bad epoch"}}]
            for value in invalid:
                provenance.write_text(json.dumps(value))
                with self.assertRaises(ValueError):
                    runner.load_provenance(checkpoint, provenance)

    def test_installation_leaves_frozen_files_identical_and_refuses_replacement(self):
        with tempfile.TemporaryDirectory() as folder:
            framework, _, _, _ = fixture(Path(folder))
            before = runner.immutable_snapshot(framework)
            runner.install_package(framework)
            runner.install_package(framework)
            self.assertEqual(before, runner.immutable_snapshot(framework))
            (framework / "participant/blurball_trained_eval/solution.py").write_text("# other version")
            with self.assertRaises(FileExistsError):
                runner.install_package(framework)

    def test_plan_is_read_only_and_old_output_is_never_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            framework, checkpoint, provenance, _ = fixture(root)
            args = argparse.Namespace(framework_root=framework, data_root=root,
                                      checkpoint=checkpoint, provenance=provenance,
                                      scorer=HERE / "run_evaluation.py", output_root=root / "new_output",
                                      python=sys.executable, execute=False)
            with redirect_stdout(io.StringIO()) as text, patch.object(runner.subprocess, "run", side_effect=AssertionError("plan must not spawn processes")):
                self.assertEqual(runner.run(args), 0)
            self.assertTrue(json.loads(text.getvalue())["plan_only"])
            self.assertFalse(args.output_root.exists())
            self.assertFalse((framework / "participant/blurball_trained_eval").exists())
            args.output_root.mkdir()
            with self.assertRaises(FileExistsError):
                runner.run(args)

    def test_solution_inherits_frozen_lifecycle_and_only_changes_preparation(self):
        class Frozen:
            def reset(self, video): pass
            def process_frame(self, frame, meta): pass
            def finish_video(self, video): pass
        @dataclass
        class BounceConfig:
            mode: str
        calls = []
        class Predictor:
            def __init__(self, checkpoint, **kwargs):
                calls.append((checkpoint, kwargs))
                self.checkpoint_metadata = {"epoch": 1}
            def warmup(self, batch): calls.append(("warmup", batch))
        modules = {}
        for name in ["cv2", "torch", "participant.blurball_solution", "participant.blurball_runtime.inference", "participant.bounce_events"]:
            modules[name] = ModuleType(name)
        modules["cv2"].setNumThreads = lambda n: None
        modules["torch"].set_num_threads = lambda n: None
        modules["torch"].backends = SimpleNamespace(cudnn=SimpleNamespace(benchmark=False))
        modules["participant.blurball_solution"].Solution = Frozen
        modules["participant.blurball_runtime.inference"].BlurBallPredictor = Predictor
        modules["participant.blurball_runtime.inference"].BlurBallStream = lambda predictor, **kwargs: kwargs
        modules["participant.bounce_events"].BounceConfig = BounceConfig
        spec = importlib.util.spec_from_file_location("isolated_adapter_test", HERE / "blurball_trained_eval/solution.py")
        module = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, modules):
            spec.loader.exec_module(module)
        self.assertIs(module.Solution.reset, Frozen.reset)
        self.assertIs(module.Solution.process_frame, Frozen.process_frame)
        self.assertIs(module.Solution.finish_video, Frozen.finish_video)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            _, checkpoint, provenance, provenance_data = fixture(root)
            for mode in ("robust", "official"):
                with patch.dict("os.environ", {"BLURBALL_EVAL_CHECKPOINT": str(checkpoint),
                                              "BLURBALL_EVAL_PROVENANCE": str(provenance),
                                              "BLURBALL_EVAL_BOUNCE_MODE": mode}):
                    solution = module.Solution()
                    context = SimpleNamespace(output_dir=str(root / mode), info={})
                    solution.prepare(context)
                    self.assertEqual(solution.stream, {"step": 1, "batch_size": 4})
                    self.assertEqual(solution.config["threshold"], 0.7)
                    self.assertEqual(solution.bounce_config.mode, mode)
                    self.assertEqual(calls[-2][1], {"device": "cuda:0", "threshold": 0.7, "amp": True})
                    self.assertEqual(context.info["checkpoint_sha256"], runner.digest(checkpoint))
            provenance_data["checkpoint_selection"]["selected_epoch"] = 2
            provenance.write_text(json.dumps(provenance_data))
            with patch.dict("os.environ", {"BLURBALL_EVAL_CHECKPOINT": str(checkpoint),
                                          "BLURBALL_EVAL_PROVENANCE": str(provenance),
                                          "BLURBALL_EVAL_BOUNCE_MODE": "robust"}):
                with self.assertRaisesRegex(ValueError, "epoch metadata"):
                    module.Solution().prepare(SimpleNamespace(output_dir=str(root / "mismatch"), info={}))


if __name__ == "__main__":
    unittest.main()
