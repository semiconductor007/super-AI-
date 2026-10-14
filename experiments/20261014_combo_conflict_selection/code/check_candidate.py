"""Real original lifecycle on frozen observations, including repeated finish."""
import argparse
import hashlib
import json
import sys
from pathlib import Path
import numpy as np


def read(p):return json.loads(p.read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    assert not a.output.exists()
    exp=Path(__file__).resolve().parents[1];v=exp/'versions/v001'
    task=v/'participant/pingpang';parent=a.workspace/'experiments/20261014_combo_tip_trial'
    run=parent/'runs/full_v001';prototype=exp/'runs/release_v001'
    lock=read(v/'source_manifest.json')
    for rel,h in lock['sources'].items():assert sha(v/rel)==h,rel
    for item in read(v/'official_sources.json')['small_files']:
        assert sha(v/item['path'])==item['sha256'],item['path']
    for rel,h in read(run/'received_identity.json').items():assert sha(run/rel)==h,rel
    assert sha(prototype/'predictions.json')==read(prototype/'comparison.json')['prediction_sha256']
    sys.path.insert(0,str(task))
    from participant.e05_local_v001.solution import Solution,RecordingDetector
    from core.types import VideoMeta
    expected=read(prototype/'predictions.json');decisions=read(prototype/'decisions.json')
    manifest=read(task/'public_data/manifest.json')['videos'];sol=Solution();receipts=[]
    for m in manifest:
        vid=m['video_id'];raw=read(run/'Tip_v001/diagnostics'/f'{vid}_tip.json')['raw_detections']
        old=read(run/'Tip_v001/diagnostics'/f'{vid}_events.json')
        class Detector:
            def reset(self):self.i=0
            def detect(self,*args):d=raw[self.i]['detection'];self.i+=1;return d
        class Table:
            def locate(self,*args):return None,dict(observations=old['e06']['prior']['observations'])
        sol.det=RecordingDetector(Detector());sol.locator=Table();sol.output=None
        vm=VideoMeta.from_entry(m);sol.reset(vm)
        for f in range(vm.n_frames):
            sol.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=vm.width,height=vm.height))
        actual=[p.to_dict() for p in sol.finish_video(vm)]
        assert actual==expected[vid],vid
        assert sol.event_diagnostics['local_release']==decisions[vid],vid
        assert sol.det.rows==raw,vid
        assert sol.finish_video(vm)==[]
        assert sol.det.original.i==vm.n_frames
        receipts.append(dict(video_id=vid,frames=vm.n_frames,output_and_decisions_exact=True,
                             raw_passthrough_exact=True,repeat_finish_empty=True))
    result=dict(status='ok',videos=receipts,reused_solution_across_videos=True,
                frames=sum(v['frames'] for v in receipts),official_original_files_verified=49,
                frozen_sources_verified=len(lock['sources']),training_runs=0,model_forwards=0,
                full_inference_runs=0,FPS=None,real_prepare_not_executed=True,
                code_sha256=sha(Path(__file__)))
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k!='videos'}))


if __name__=='__main__':main()
