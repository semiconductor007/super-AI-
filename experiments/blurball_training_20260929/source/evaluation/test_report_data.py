"""Report semantics tests; no training, GPU or optional plotting packages."""
import importlib.util
from pathlib import Path
import tempfile
import unittest
import xml.etree.ElementTree as ET

spec = importlib.util.spec_from_file_location("report_builder", Path(__file__).with_name("build_report_data.py"))
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def sample(epoch, hit, loss):
    return {"epoch": epoch, "train_loss": None if epoch == 0 else loss * 0.8,
            "validation": {"loss": loss, "hit_rate_10px_at1080p": hit,
                           "hit_rate_20px_at1080p": hit, "hit_rate_50px_at1080p": hit}}


class ReportTests(unittest.TestCase):
    def test_selection_uses_holdout_hit_then_loss_and_keeps_epoch0_distinct(self):
        history = [sample(0, .9, .02), sample(1, .8, .03), sample(2, .8, .01)]
        rows = report.rows_from_history(history, 2, 0)
        self.assertIsNone(rows[0]["train_loss"])
        check = report.selection_check(rows, {"checkpoint_selection": {"selected_epoch": 2}, "best_overall": {"epoch": 0}})
        self.assertTrue(check["trained_selection_matches_history"])
        self.assertTrue(check["overall_selection_matches_history"])
        self.assertEqual(check["expected_best_trained_epoch"], 2)
        self.assertEqual(check["expected_best_overall_epoch"], 0)

    def test_duplicate_or_missing_epochs_are_rejected(self):
        for history in ([sample(0, .9, .01), sample(0, .8, .02)], [sample(0, .9, .01), sample(2, .8, .02)]):
            with self.assertRaises(ValueError):
                report.rows_from_history(history, 2, 0)

    def test_svg_is_valid_and_marks_actual_selected_epochs(self):
        rows = report.rows_from_history([sample(0, .9, .02), sample(1, .8, .01)], 1, 0)
        with tempfile.TemporaryDirectory() as folder:
            target = Path(folder) / "curves.svg"
            report.svg_curves(rows, 1, 0, target)
            ET.parse(target)
            text = target.read_text()
            self.assertIn("selected trained: epoch 1", text)
            self.assertIn("best overall: epoch 0", text)
            self.assertNotIn("nan", text)


if __name__ == "__main__":
    unittest.main()
