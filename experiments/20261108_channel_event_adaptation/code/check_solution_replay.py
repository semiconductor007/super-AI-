"""Replay the actual Solution lifecycle on frozen121 visual observations."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
BASE=ROOT/'experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang'
NEW=EXP/'versions/v001/participant/pingpang/participant'


def read(path): return json.loads(path.read_text(encoding='utf-8-sig'))
def sha(path): return hashlib.sha256(path.read_bytes()).hexdigest()


class CachedDetector:
    def __init__(self,rows): self.rows=rows
    def reset(self): self.position=0
    def detect(self,image,width,height):
        row=self.rows[self.position]; assert row['input_frame']==self.position
        self.position+=1; return row['detection']


class CachedChannels:
    def __init__(self,records):
        self.rows={r['native_frame']:r for r in records}; self.last_heat=None
    def native_records(self,video):
        assert len(self.rows)==video['frame_count']
        return [self.rows[i] for i in range(video['frame_count'])]


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--output',type=Path,required=True); args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    sys.path.insert(0,str(BASE))
    import torch,participant
    torch.set_num_threads(1); participant.__path__.append(str(NEW))
    from core.types import RunContext,VideoMeta
    from participant.channel_adaptation_v001.solution import Solution
    from participant.channel_adaptation_v001.runtime import Runtime
    from participant.masked_gap_v001.runtime import Runtime as Gap
    from participant.event_expert_fusion_v001.solution import DetectorObserver
    helper=ROOT/'experiments/20261107_pose_decode_channels/code/channel_fallback_replay.py'
    spec=importlib.util.spec_from_file_location('frozen_channel_cache_locations',helper)
    prior=importlib.util.module_from_spec(spec); spec.loader.exec_module(prior)
    allowed=set(read(prior.ALLOW)['video_ids'])
    videos={v['clip_id']:v for v in read(prior.RESERVOIR/'runtime/videos.json')['clips']}
    obs=prior.grouped_jsonl(prior.RESERVOIR/'runtime/observations.jsonl',allowed)
    channels=prior.grouped_jsonl(prior.PROBE/'native_frame_channels.jsonl',allowed)
    expected={r['video_id']:r['events'] for r in read(EXP/'runs/evaluation_v001/paired_enriched/predictions_by_video.json')}
    checked,replacements,candidates=0,0,0
    for fold in read(prior.RESERVOIR/'splits/lofo_by_video.json')['folds']:
        fid=fold['fold_id']; d=EXP/f'runs/lofo_parallel_v001/dense/folds/{fid:02d}'; w=EXP/f'runs/lofo_v001/window/folds/{fid:02d}'
        owner=Solution(); owner.context=RunContext(input_dir='unused-existing-cache',output_dir=str(args.output),decoder='cached')
        owner.event_runtime=Runtime(d/'model.pt',d/'normalization.json',w/'model.pt',w/'normalization.json')
        owner.gap_runtime=Gap(prior.MASKED/f'weights/fold_{fid:02d}.json')
        for vid in sorted(fold['held_out_video_ids']):
            v=videos[vid]
            owner.det=DetectorObserver(CachedDetector(obs[vid]),owner)
            owner.channel_detector=CachedChannels(channels[vid])
            meta=VideoMeta(video_id=vid,path=v['path'],angle='cached',fps=0,width=v['width'],height=v['height'],n_frames=v['frame_count'])
            owner.reset(meta)
            for frame,pts in enumerate(v['pts_seconds']):
                assert owner.process_frame(None,dict(video_id=vid,frame_id=frame,pts=pts,width=v['width'],height=v['height']))==[]
            actual=owner.finish_video(meta)
            assert [(p.frame_id,p.x,p.y) for p in actual]==[(p['frame_id'],p['x'],p['y']) for p in expected[vid]],vid
            assert not owner.observations and not owner.qualifying_candidates and not owner.parent_events and not owner.channel_detector.rows
            receipt=read(args.output/f'channel_adaptation_v001/{vid}.json')
            replacements+=receipt['replacement']['replaced']; candidates+=receipt['full_candidates']; checked+=1
        print(json.dumps(dict(completed_fold=fid,videos=checked)),flush=True)
    assert checked==121 and replacements==531 and candidates==17559
    result=dict(passed=True,videos=checked,replaced_observations=replacements,total_candidates=candidates,
        solution_frame_xy_equals_frozen_lofo=True,original_p1_capture_preserved=True,video_lifecycle_cleared=True,
        cached_seconds=time.perf_counter()-started,scoring_runs=0,training_fits=0,visual_forwards=0,
        real_full_fps_measured=False,protected33_used=False,public15_used=False,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        source_sha256={p.relative_to(ROOT).as_posix():sha(p) for p in sorted((NEW/'channel_adaptation_v001').glob('*.py'))})
    (EXP/'analysis/solution_runtime_replay_v001.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (args.output/'receipt.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__': main()
