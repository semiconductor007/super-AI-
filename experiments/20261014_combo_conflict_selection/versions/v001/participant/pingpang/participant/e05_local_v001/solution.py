"""Keep original-centroid Combo events, add only supported local exceptions."""
import json

from core.types import Landing
from ..e03_e06_v001.solution import Solution as ComboSolution
from ..e06_v001.prior import select
from .release import release


class RecordingDetector:
    """Transparent recorder: no tensor, preprocessing or coordinate changes."""
    def __init__(self, detector):
        self.original = detector

    def reset(self):
        self.original.reset()
        self.rows = []
        self.input_frame_id = None

    def detect(self, *args):
        result = self.original.detect(*args)
        f = self.input_frame_id
        if f is None:
            raise ValueError('Recorder frame context missing')
        self.rows.append(dict(input_frame_id=f, observed_frame_id=f-1,
                              center_is_padding=f == 0,
                              detection=None if result is None else dict(result)))
        return result


class Solution(ComboSolution):
    def prepare(self, context):
        super().prepare(context)
        # The original prepare's warmup runs before recording starts.
        self.det = RecordingDetector(self.det)
        context.info.update(e05_local_version='v001',
                            e05_local_preserves_all_combo_outputs=True,
                            e05_local_coordinate_changes=False,
                            e05_local_gap_exception='supported intervening horizontal turn')

    def process_frame(self, frame_rgb, frame_meta):
        self.det.input_frame_id = frame_meta['frame_id']
        return super().process_frame(frame_rgb, frame_meta)

    def finish_video(self, meta):
        if self.finished:
            return []
        original = [p.to_dict() for p in super().finish_video(meta)]
        diag = self.event_diagnostics
        def spatial_keep(candidate):
            return bool(select([candidate], diag['e06']['prior'], self.config)[0])
        output, decision = release(original, diag['e03']['candidates'],
                                   self.observations, spatial_keep)
        self.event_diagnostics.update(local_release=decision,
                                      combo_final_original=original,
                                      raw_detections=self.det.rows,
                                      final_release_output=output)
        if self.output is not None:
            (self.output/f'{meta.video_id}_events.json').write_text(
                json.dumps(self.event_diagnostics, indent=2)+'\n', encoding='utf-8')
        return [Landing(**p) for p in output]
