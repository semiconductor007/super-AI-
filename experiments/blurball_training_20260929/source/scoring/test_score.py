import itertools
import unittest
from score import matches, maximum_matching, performance_points, score_events, runtime_report


def event(frame=10, x=100, y=100, valid=True):
    return {"frame_id": frame, "x": x, "y": y, "valid": valid}


class ScoringTests(unittest.TestCase):
    def test_augmenting_path_beats_greedy(self):
        self.assertEqual(len(maximum_matching([[0, 1], [0]], 2)), 2)

    def test_matching_small_graphs_against_exhaustive(self):
        # All 512 three-by-three graphs exercise reassignment and sparse cases.
        for mask in range(1 << 9):
            graph = [[g for g in range(3) if mask & (1 << (3 * p + g))] for p in range(3)]
            best = 0
            for choices in itertools.product([-1, 0, 1, 2], repeat=3):
                chosen = [x for x in choices if x != -1]
                if len(chosen) == len(set(chosen)) and all(g == -1 or g in graph[p] for p, g in enumerate(choices)):
                    best = max(best, len(chosen))
            self.assertEqual(len(maximum_matching(graph, 3)), best)

    def test_inclusive_boundaries(self):
        self.assertTrue(matches(event(frame=11, x=130, y=140), event()))
        self.assertFalse(matches(event(frame=12), event()))
        self.assertFalse(matches(event(x=150.000001), event()))

    def test_duplicate_predictions_do_not_double_count_tp(self):
        result = score_events([event(), event()], [event()])
        self.assertEqual((result["tp"], result["fp"], result["fn"]), (1, 1, 0))

    def test_unmatched_ignore_predictions_are_neutral(self):
        result = score_events([event(frame=11), event(frame=11)], [event(valid=False)])
        self.assertEqual((result["tp"], result["fp"], result["fn"], result["ignored_predictions"]), (0, 0, 0, 2))

    def test_valid_matches_have_priority_over_ignore(self):
        result = score_events([event()], [event(), event(valid=False)])
        self.assertEqual((result["tp"], result["ignored_predictions"]), (1, 0))

    def test_valid_ignore_overlap_order_independence(self):
        gt = [event(x=100), event(x=175, valid=False)]
        predictions = [event(x=125), event(x=75)]
        for preds in (predictions, list(reversed(predictions))):
            result = score_events(preds, gt)
            self.assertEqual((result["tp"], result["fp"], result["ignored_predictions"]), (1, 0, 1))

    def test_ignore_does_not_ignore_far_predictions(self):
        result = score_events([event(frame=12), event(x=151)], [event(valid=False)])
        self.assertEqual((result["fp"], result["fn"]), (2, 0))

    def test_fps_interpolation_and_undefined_range(self):
        self.assertEqual(performance_points(1), 1)
        self.assertEqual(performance_points(25.5), 13)
        self.assertEqual(performance_points(50), 25)
        self.assertEqual(performance_points(500), 25)
        self.assertIsNone(performance_points(0.99))
        self.assertIsNone(performance_points(None))

    def test_incomplete_run_cannot_receive_total_score(self):
        status = {"status": "ok", "videos": [{"video_id": "v", "status": "ok", "frames": 9}],
                  "totals": {"predictions": 0}, "performance": {"infer_fps": 100},
                  "timing": {"infer_sec": 0.1, "total_sec": 1}}
        self.assertFalse(runtime_report(status, [{"video_id": "v", "n_frames": 10}], 0)["total_score_eligible"])

    def test_total_timing_limit_and_primary_infer_fps(self):
        status = {"status": "ok", "videos": [{"video_id": "v", "status": "ok", "frames": 100}],
                  "totals": {"predictions": 0}, "performance": {"infer_fps": 50},
                  "timing": {"infer_sec": 2, "total_sec": 10}}
        result = runtime_report(status, [{"video_id": "v", "n_frames": 100}], 0)
        self.assertTrue(result["total_score_eligible"])
        self.assertEqual(result["primary_performance_points"], 25)
        self.assertEqual(result["end_to_end_fps_including_prepare"], 10)
        status["timing"]["total_sec"] = 7200.1
        self.assertFalse(runtime_report(status, [{"video_id": "v", "n_frames": 100}], 0)["total_score_eligible"])


if __name__ == "__main__":
    unittest.main()
