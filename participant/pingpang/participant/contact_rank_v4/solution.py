"""Frozen detectors/candidates with one alternate candidate ranking rule."""
import hashlib
import json
import time
import numpy as np
import torch
from core.types import Landing
from participant.bounce_events import BounceConfig
from participant.table_contact_v2.solution import Solution as FrozenSolution, ROOT
from participant.table_contact_v2.events import detect_events
from .ranking import rank_candidates


class Solution(FrozenSolution):
    def prepare(self, context):
        candidate = json.loads((ROOT / 'configs/contact_rank_v4.json').read_text(encoding='utf-8'))
        if hashlib.sha256((ROOT / 'configs/table_contact_v2.json').read_bytes()).hexdigest() != candidate['frozen_v2_config_sha256']:
            raise ValueError('Frozen detector/veto configuration changed')
        super().prepare(context)
        if self.mode != 'independent_wrists':
            raise ValueError('Wrist ranking requires frozen independent_wrists mode')
        self.ranking_config = candidate
        context.info.update(candidate_ranking=candidate,
                            all_candidates_pose_queries=True, production_adopted=False)
        (self.output / 'effective_config.json').write_text(json.dumps(context.info, ensure_ascii=False, indent=2))

    def finish_video(self, video_meta):
        self.track.extend(self.stream.finish())
        if [p['frame_id'] for p in self.track] != list(range(self.n_received)):
            raise RuntimeError('Exactly one track row per original frame required')
        bounds, table = self.locator.locate(self.table_frames)
        trajectory = np.asarray([[p['frame_id'], p['x'] if p['visible'] else np.nan,
                                  p['y'] if p['visible'] else np.nan, p['confidence']]
                                 for p in self.track], dtype=float).reshape(-1, 4)
        candidates = []
        def capture(rows):
            candidates.extend(rows)
            return rows, {}
        _, diagnostic = detect_events(trajectory, bounds, self.mode, capture)
        def infer(rows):
            return self.wrists.infer({p['frame_id']: self.pose_frames[p['frame_id']] for p in rows})
        def classify(candidate, poses):
            kept, result = self.wrists.filter_with_poses([candidate], poses, self.frame_size)
            return bool(kept), result['evidence'][0]
        started = time.perf_counter()
        events, ranking = rank_candidates(candidates, infer, classify,
                                         self.ranking_config['batch_size'], BounceConfig().min_gap)
        ranking['pose_seconds'] = time.perf_counter() - started
        diagnostic.update(events=len(events), candidate_filter=ranking, video_id=video_meta.video_id,
                          frames_received=self.n_received, track_rows=len(self.track),
                          table_bounds=bounds, table=table,
                          torch_peak_allocated_mib=torch.cuda.max_memory_allocated(self.predictor.device) / 1024**2,
                          torch_peak_reserved_mib=torch.cuda.max_memory_reserved(self.predictor.device) / 1024**2,
                          pose_device=str(self.wrists.device),
                          pose_peak_allocated_mib=torch.cuda.max_memory_allocated(self.wrists.device) / 1024**2)
        (self.output / f'{video_meta.video_id}_track.jsonl').write_text(''.join(json.dumps(p, allow_nan=False) + '\n' for p in self.track))
        (self.output / f'{video_meta.video_id}_events.json').write_text(json.dumps(dict(events=events, diagnostics=diagnostic), indent=2))
        return [Landing(frame_id=e['frame_id'], x=e['x'], y=e['y']) for e in events]
