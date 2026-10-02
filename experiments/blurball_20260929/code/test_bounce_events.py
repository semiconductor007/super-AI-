"""Synthetic invariants only: these tests say nothing about dataset accuracy."""

import unittest

import numpy as np

from bounce_events import BounceConfig, detect_bounces


class BounceTests(unittest.TestCase):
    def test_observed_frame_and_coordinate_survive_gap_and_outlier(self):
        f = np.arange(100, 135)
        track = np.column_stack((f, 300 + 6 * (f - 100),
                                 200 - 5 * np.abs(f - 117), np.full(len(f), .95)))
        expected = track[f == 117][0]
        track = track[f != 114]  # short linear gap, away from the turn
        track[track[:, 0] == 109, 1:3] = (1100, 850)  # isolated bad detection
        events, diag = detect_bounces(track)
        self.assertEqual([e["frame_id"] for e in events], [117])
        self.assertEqual((events[0]["x"], events[0]["y"]), tuple(expected[1:3]))
        self.assertEqual(diag["removed_outlier_frames"], [109])
        self.assertEqual(diag["interpolated_frames"], 2)
        # Official mode gets ALIGNED inputs, so its detector-specific -1 is off.
        clean = np.column_stack((f, 300 + 6 * (f - 100),
                                 200 - 5 * np.abs(f - 117), np.full(len(f), .95)))
        official, _ = detect_bounces(clean, BounceConfig(mode="official"))
        self.assertEqual(official[0]["frame_id"], 117)

    def test_flight_apex_and_long_missing_contact_are_not_bounces(self):
        f = np.arange(100, 135)
        apex = np.column_stack((f, 300 + 6 * (f - 100),
                                200 + 0.5 * (f - 117)**2, np.full(len(f), .95)))
        self.assertEqual(detect_bounces(apex)[0], [])
        bounce = apex.copy()
        bounce[:, 2] = 200 - 5 * np.abs(f - 117)
        bounce = bounce[(f < 115) | (f > 119)]
        events, diag = detect_bounces(bounce)
        self.assertEqual(events, [])
        self.assertEqual(diag["segments"], 2)
        self.assertEqual(diag["interpolated_frames"], 0)


if __name__ == "__main__":
    unittest.main()
