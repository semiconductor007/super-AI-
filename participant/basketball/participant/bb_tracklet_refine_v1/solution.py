"""D1+L2, with a conservative repair of short within-track gaps."""
import json
from pathlib import Path

from ..bb_tracklet_link_v1.solution import Solution as L2Solution
from .refinement import fill_short_gaps


class Solution(L2Solution):
    def prepare(self, context):
        super().prepare(context)
        config = Path(__file__).resolve().parents[1] / 'configs/bb_tracklet_refine_v1.json'
        self.gap_config = json.loads(config.read_text(encoding='utf-8'))
        context.info.update(tracker='D1_L2_short_gap_v1', gap_config=self.gap_config,
                            gap_source='same original A track and same linked ID', new_model_forwards=0)

    def finish_video(self, video_meta):
        if self.flushed:
            return []
        source = self.buffer
        linked = super().finish_video(video_meta)
        repaired, added = fill_short_gaps(source, linked, self.gap_config)
        self.last_link_debug['added_short_gap_boxes'] = len(added)
        return repaired
