"""Align unchanged official ch1 detections to original frame IDs.

No tail padding/inference is added: the native detector never observes the
last frame as the centre channel. Its final row is explicitly missing.
"""


class OfficialStream:
    def __init__(self, detector):
        self.detector = detector
        self.reset()

    def reset(self):
        self.detector.reset()
        self.received = 0
        self.finished = False

    @staticmethod
    def row(fid, detection, reason=None):
        visible = detection is not None
        result = dict(frame_id=fid, visible=visible,
                      x=float(detection['x']) if visible else None,
                      y=float(detection['y']) if visible else None,
                      confidence=float(detection['conf']) if visible else 0.0)
        if reason:
            result['missing_reason'] = reason
        return result

    def push(self, frame_rgb, frame_id):
        if self.finished or frame_id != self.received:
            raise ValueError('Require contiguous original frames, before finish')
        h, w = frame_rgb.shape[:2]
        detection = self.detector.detect(frame_rgb, w, h)
        self.received += 1
        # The first detection belongs to a blank prefill, not original frame0.
        return [] if frame_id == 0 else [self.row(frame_id - 1, detection)]

    def finish(self):
        if self.finished:
            raise ValueError('finish called twice')
        self.finished = True
        if not self.received:
            return []
        return [self.row(self.received - 1, None, 'official_ch1_tail_unobserved')]
