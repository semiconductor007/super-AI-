"""Boundary/coordinate tests; no weights or GPU needed. Run unittest module."""
import unittest

import numpy as np

from .inference import BlurBallStream, decode_heatmap, preprocess_rgb


class FakePredictor:
    max_candidates = 16

    def infer_prepared(self, windows):
        return [[[{'x': float(frame.frame_id), 'y': float(j), 'score': float(j + 1),
                   'confidence': 0.9, 'blur_angle_deg': 0., 'blur_length': 0.}]
                 for j, frame in enumerate(window)] for window in windows]


class AdapterTests(unittest.TestCase):
    def test_frame_alignment_tail_and_idempotent_finish(self):
        image = np.zeros((72, 128, 3), dtype=np.uint8)
        for step in (1, 3):
            for batch in (1, 2, 4):
                for count in range(15):
                    stream = BlurBallStream(FakePredictor(), step, batch)
                    result = []
                    for fid in range(101, 101+count):
                        result.extend(stream.push(image, fid))
                    result.extend(stream.finish())
                    self.assertEqual([item['frame_id'] for item in result], list(range(101, 101+count)))
                    self.assertEqual([item['x'] for item in result], list(map(float, range(101, 101+count))))
                    self.assertEqual(stream.finish(), [])

    def test_step_one_aggregation_uses_the_right_output_channel(self):
        image = np.zeros((72, 128, 3), dtype=np.uint8)
        stream = BlurBallStream(FakePredictor(), step=1, batch_size=4)
        result = []
        for fid in range(7):
            result.extend(stream.push(image, fid))
        result.extend(stream.finish())
        self.assertEqual([item['y'] for item in result], [0., 1., 2., 2., 2., 2., 2.])

    def test_rgb_normalization_and_coordinate_round_trip(self):
        image = np.zeros((1080, 1920, 3), dtype=np.uint8)
        image[:, :, 0] = 255
        frame = preprocess_rgb(image, 9)
        np.testing.assert_allclose(frame.tensor[:, 144, 256],
                                   [(1-.485)/.229, (0-.456)/.224, (0-.406)/.225], atol=1e-6)
        heatmap = np.zeros((288, 512), dtype=np.float32)
        heatmap[144, 256] = 0.9
        candidates = decode_heatmap(heatmap, frame, 0.5)
        self.assertEqual(len(candidates), 1)
        self.assertAlmostEqual(candidates[0]['x'], 960.)
        self.assertAlmostEqual(candidates[0]['y'], 540.)
        self.assertEqual(candidates[0]['blur_length'], 0.)

    def test_weighted_centroid_and_full_blur_extent(self):
        frame = preprocess_rgb(np.zeros((1080, 1920, 3), dtype=np.uint8), 1)
        heatmap = np.zeros((288, 512), dtype=np.float32)
        heatmap[100, 200] = 0.6
        heatmap[100, 201] = 0.9
        candidate = decode_heatmap(heatmap, frame, 0.5)[0]
        self.assertAlmostEqual(candidate['x'], 200.6*3.75, places=4)
        self.assertAlmostEqual(candidate['y'], 375., places=4)
        self.assertAlmostEqual(candidate['blur_length'], 3.75, places=4)
        self.assertAlmostEqual(candidate['score'], 1.5, places=5)

    def test_repeated_input_id_rejected(self):
        stream = BlurBallStream(FakePredictor())
        image = np.zeros((72, 128, 3), dtype=np.uint8)
        stream.push(image, 3)
        with self.assertRaises(ValueError):
            stream.push(image, 3)


if __name__ == '__main__':
    unittest.main()
