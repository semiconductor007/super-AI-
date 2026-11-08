"""D1+L2 with non-overlapping identity consolidation and the frozen short-gap repair."""
import json
from pathlib import Path

from core.types import Track
from ..bb_tracklet_refine_v1.refinement import fill_short_gaps
from ..bb_tracklet_refine_v1.solution import Solution as GapSolution
from .linker import consolidate


class Solution(GapSolution):
    def prepare(self, context):
        super().prepare(context)
        config = Path(__file__).resolve().parents[1] / 'configs/bb_cluster_link_v1.json'
        self.chain_config = json.loads(config.read_text(encoding='utf-8'))
        context.info.update(tracker='D1_L2_GAP3_chain_consolidation_v1', chain_config=self.chain_config,
                            chain_tracklet_limit=256, extra_appearance_forwards=0)

    def finish_video(self, video_meta):
        if self.flushed:
            return []
        assert video_meta.video_id == self.bank.video_id
        tracks, features, _ = self.bank.extract(self.embedder)
        parents, anchors, extra = consolidate(tracks, features, self.link_config, self.chain_config)
        mapping = {row['track_id']: tracks[parents[i]]['track_id'] for i, row in enumerate(tracks)}
        linked = [Track(t.frame_id, mapping[t.track_id], t.bbox) for t in self.buffer]
        final, added = fill_short_gaps(self.buffer, linked, self.gap_config)
        self.last_link_debug = {'tracklets': len(tracks), 'samples': len(features), 'L2_links': len(anchors),
                                'extra_chain_links': len(extra), 'added_short_gap_boxes': len(added),
                                'patch_bytes_at_flush': self.bank.peak_patch_bytes}
        self.buffer, self.bank, self.flushed = [], None, True
        return final
