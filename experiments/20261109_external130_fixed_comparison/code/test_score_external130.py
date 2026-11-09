"""Small synthetic checks only: no external130 predictions or GT are scored."""
from __future__ import annotations

import io
from pathlib import Path
import unittest
from unittest import mock

import score_external130 as adapter


def event(frame=10, x=100, y=100, kind="table_contact", eid="E1"):
    return {"event_id": eid, "status": "confirmed", "frame_id": frame,
            "frame_interval": [frame, frame], "x": x, "y": y, "xy_bounds": None,
            "coordinate_status": "unknown" if x is None else "estimated", "event_type": kind}


def prediction(frame=10, x=100, y=100):
    return {"video_id": "SYNTHETIC", "frame_id": frame, "x": x, "y": y}


class SyntheticScoring(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package, cls.wrapper, cls.engine, _ = adapter.verified_package()

    def score(self, events, predictions, unknown=(), variant="representative_time"):
        manifest = {"videos": [{"video_id": "SYNTHETIC", "n_frames": 100, "width": 1920,
                                 "height": 1080, "fps": 25, "sha256": "0" * 64}]}
        annotations = {"SYNTHETIC": {"video_id": "SYNTHETIC", "n_frames": 100, "fps": 25,
                       "video_sha256": "0" * 64, "coverage_complete": True,
                       "no_additional_contacts_in_clear_ranges": True, "reviewed_range": [0, 99],
                       "events": events, "unknown_ranges": [{"start_frame": a, "end_frame_inclusive": b}
                                                               for a, b in unknown]}}
        return self.engine.evaluate(manifest, annotations, predictions)["variants"][variant]

    def test_correct_and_duplicate_counted_once(self):
        result = self.score([event()], [prediction(), prediction()])
        self.assertEqual((result["summary"]["TP"], result["summary"]["FP"], result["summary"]["FN"]), (1, 1, 0))

    def test_tolerance_not_widened(self):
        self.assertEqual(self.score([event()], [prediction(11)])["summary"]["TP"], 1)
        self.assertEqual(self.score([event()], [prediction(12)])["summary"]["TP"], 0)

    def test_special_is_finite_ignore(self):
        result = self.score([event(kind="edge_table_contact")], [prediction(), prediction()])
        self.assertEqual((result["summary"]["ignored_predictions"], result["summary"]["FP"], result["summary"]["FN"]), (1, 1, 0))

    def test_unknown_is_neutral_and_known_boundary_is_retained(self):
        result = self.score([], [prediction(20), prediction(21)], unknown=[(20, 20)])
        self.assertEqual((result["summary"]["ignored_predictions"], result["summary"]["FP"]), (2, 0))
        result = self.score([event(4)], [prediction(4), prediction(5)], unknown=[(5, 10)])
        self.assertEqual((result["summary"]["TP"], result["summary"]["FP"]), (1, 1))

    def test_missing_xy_gt_has_time_recall_and_finite_spatial_ignore(self):
        ev = event(x=None, y=None)
        self.assertEqual(self.score([ev], [prediction()])["summary"]["TP"], 1)
        result = self.score([ev], [prediction(), prediction()], variant="representative_spatiotemporal")
        self.assertEqual((result["summary"]["scored_events"], result["summary"]["ignored_predictions"], result["summary"]["FP"]), (0, 1, 1))

    def test_missing_prediction_xy_cannot_match_spatial_gt(self):
        result = self.score([event()], [prediction(x=None, y=None)], variant="representative_spatiotemporal")
        self.assertEqual((result["summary"]["TP"], result["summary"]["FP"], result["summary"]["FN"]), (0, 1, 1))

    def test_source_breakdown_does_not_invent_origin_fp(self):
        package = {"manifest": {"videos": [{"video_id": "SYNTHETIC", "source": {"source_group": "sourceA"}}]},
                   "annotations": {"SYNTHETIC": {"events": [event()]}}}
        variant = self.score([event()], [prediction(), prediction(30)])
        data = adapter.add_breakdowns(variant, ["SYNTHETIC"], package)
        self.assertEqual(data["micro"]["FP"], 1)
        self.assertEqual(data["GT_provenance_recall_only"]["original_AI_reference"]["recall"], 1)
        self.assertNotIn("FP", data["GT_provenance_recall_only"]["original_AI_reference"])
        self.assertEqual(data["source_group_macro"]["F1"], data["micro"]["F1"])


class RunCompleteness(unittest.TestCase):
    def fixture(self):
        manifest = {"videos": [{"video_id": f"S{i:03d}", "n_frames": 124 if i < 130 else 130}
                                for i in range(1, 131)]}
        status = {"status": "ok", "finished_at": "synthetic",
                  "videos": [{"video_id": v["video_id"], "status": "ok", "frames": v["n_frames"], "predictions": 0}
                             for v in manifest["videos"]],
                  "totals": {"videos": 130, "ok": 130, "failed": 0, "skipped": 0, "frames": 16126, "predictions": 0},
                  "validation": {"n_errors": 0, "errors": [], "n_lines": 0}}
        return manifest, status

    def test_complete_zero_output_is_distinct_from_missing_video(self):
        manifest, status = self.fixture()
        self.assertTrue(adapter.check_complete_run(status, [], manifest, 0)["complete"])
        status["videos"].pop()
        with self.assertRaises(ValueError):
            adapter.check_complete_run(status, [], manifest, 0)

    def test_truncated_prediction_file_is_rejected(self):
        manifest, status = self.fixture()
        status["videos"][0]["predictions"] = status["totals"]["predictions"] = status["validation"]["n_lines"] = 1
        with self.assertRaisesRegex(ValueError, "count mismatch"):
            adapter.check_complete_run(status, [], manifest, 0)

    def test_failed_exit_and_incomplete_frames_rejected(self):
        manifest, status = self.fixture()
        with self.assertRaises(ValueError):
            adapter.check_complete_run(status, [], manifest, 1)
        status["videos"][0]["frames"] -= 1
        with self.assertRaisesRegex(ValueError, "frame count"):
            adapter.check_complete_run(status, [], manifest, 0)

    def test_missing_files_cannot_create_scores(self):
        root = adapter.HERE / "code/synthetic_missing_run"
        with mock.patch.object(Path, "is_file", return_value=False):
            with self.assertRaisesRegex(ValueError, "Missing predictions"):
                adapter.score_arm("OFFICIAL", root, root / "exit_code.txt", root / "scores")
            self.assertFalse((root / "scores").exists())

    def test_jsonl_adapter_preserves_zero_frame_xy_and_duplicates(self):
        line = '{"video_id":"S001","frame_id":0,"x":100.5,"y":200.25}\n'
        with mock.patch.object(Path, "open", return_value=io.StringIO(line * 2)):
            rows = adapter.read_predictions(Path("synthetic_predictions.jsonl"))
            self.assertEqual(len(rows), 2)
            self.assertEqual((rows[0]["frame_id"], rows[0]["x"], rows[0]["y"]), (0, 100.5, 200.25))
            self.assertNotEqual(rows[0]["prediction_id"], rows[1]["prediction_id"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
