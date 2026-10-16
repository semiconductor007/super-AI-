"""D1+A with sparse appearance links, flushed at the permitted video boundary."""
import hashlib
import json
from pathlib import Path
import numpy as np
from core.types import Track
from ..bb_detector_finetuned_v1.solution import Solution as DetectorSolution
from ..bb_reid_v1.embedder import Embedder
from .linker import link_tracklets
from .sampling import TrackletBank, encode_patches


class Solution(DetectorSolution):
    def prepare(self, context):
        super().prepare(context)
        root = Path(__file__).resolve().parent.parent
        self.link_config = json.loads((root / 'configs/bb_tracklet_link_v1.json').read_text(encoding='utf-8'))
        card = json.loads((root / 'bb_reid_finetuned_v1/model_card.json').read_text(encoding='utf-8'))
        weight = root / card['weight']
        if card['completed_epochs'] != 20 or hashlib.sha256(weight.read_bytes()).hexdigest() != card['weight_sha256']:
            raise ValueError('Sparse linking requires the frozen R2 embedding model')
        self.embedder = Embedder(weight, threads=4)
        encode_patches(self.embedder, [np.zeros((256, 128, 3), np.uint8)])
        context.info.update(tracker='D1_A_sparse_tracklet_link_v1', linking_config=self.link_config,
                            embedding_weight_sha256=card['weight_sha256'],
                            embedding_providers=self.embedder.session.get_providers(),
                            output_latency='flush at video end')

    def reset(self, video_meta):
        super().reset(video_meta)
        self.bank = TrackletBank(video_meta.video_id)
        self.buffer = []
        self.flushed = False

    def process_frame(self, frame_rgb, frame_meta):
        if self.flushed:
            raise RuntimeError('reset is required before processing another video')
        tracks = super().process_frame(frame_rgb, frame_meta)
        for track in tracks:
            self.bank.observe(frame_rgb, track)
        self.buffer.extend(tracks)
        return []

    def finish_video(self, video_meta):
        if self.flushed:
            return []
        assert video_meta.video_id == self.bank.video_id
        tracks, features, _ = self.bank.extract(self.embedder)
        parents, links = link_tracklets(tracks, features, self.link_config)
        mapping = {row['track_id']: tracks[parents[i]]['track_id'] for i, row in enumerate(tracks)}
        output = [Track(frame_id=t.frame_id, track_id=mapping[t.track_id], bbox=t.bbox) for t in self.buffer]
        self.last_link_debug = {'tracklets': len(tracks), 'samples': len(features), 'links': len(links),
                                'patch_bytes_at_flush': self.bank.peak_patch_bytes}
        self.buffer = []
        self.bank = None
        self.flushed = True
        return output
