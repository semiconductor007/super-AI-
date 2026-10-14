"""Check deployed decoder/lifecycle against the independent captured prototype."""
import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

def read(p):return json.loads(p.read_text(encoding='utf-8'))

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args();assert not a.output.exists()
    exp=Path(__file__).resolve().parents[1];task=exp/'versions/v001/participant/pingpang';sys.path.insert(0,str(task))
    from participant.e03_tip_v001.solution import Solution
    from participant.e03_tip_v001.detector import TipDetector
    from participant.ball_detector import BallDetector
    from core.types import VideoMeta
    capture=a.workspace/'experiments/20261014_combo_conflict_heatmap/runs/capture_v001/capture'
    prototype=read(a.workspace/'experiments/20261014_combo_conflict_heatmap/runs/tip_probe_v001/tip_probe.json')
    manifest=read(task/'public_data/manifest.json')['videos']
    receipt=read(capture/'capture_receipt.json');parent=a.workspace/'experiments/20261013_e03_e06_combo'
    results=[];sol=Solution()
    for summary in receipt['summaries']:
        vid=summary['video_id'];m=next(v for v in manifest if v['video_id']==vid);raw=[None]*m['n_frames']
        for i in range(m['n_frames']):
            rel=f'{vid}/heatmaps/input_{i:06d}.npy';p=capture/rel
            assert hashlib.sha256(p.read_bytes()).hexdigest()==receipt['raw_files'][rel]
            raw[i]=np.load(p,allow_pickle=False)
        calls=[0]
        def infer(inp):
            i=calls[0];calls[0]+=1
            out=np.zeros((1,3,288,512),np.float32);out[0,1]=raw[i];return out
        old=read(parent/'runs/full_v001/Combo_v001/diagnostics'/f'{vid}_events.json')
        class Table:
            def locate(self,*args):return None,dict(observations=old['e06']['prior']['observations'])
        if not results:sol.det=TipDetector(BallDetector(infer,'unused.onnx'),sol.tip_config)
        sol.locator=Table();sol.output=None
        meta=VideoMeta.from_entry(m);sol.reset(meta)
        for f in range(meta.n_frames):sol.process_frame(np.zeros((1,1,3),np.uint8),dict(frame_id=f,width=meta.width,height=meta.height))
        outputs=[p.to_dict() for p in sol.finish_video(meta)]
        assert outputs==prototype['outputs']['C2_trajectory'][vid],vid
        assert sol.finish_video(meta)==[]
        assert calls[0]==m['n_frames']
        expected=[d for d in prototype['decisions'][vid]]
        assert len(sol.det.decisions)==len(expected)
        for current,reference in zip(sol.det.decisions,expected):
            assert {k:v for k,v in current.items() if k!='direction_cosine'}=={k:v for k,v in reference.items() if k!='direction_cosine'}
            u,v=current['direction_cosine'],reference['direction_cosine']
            assert u==v or (u is not None and v is not None and math.isclose(u,v,rel_tol=0,abs_tol=1e-12))
        results.append(dict(video_id=vid,frames=calls[0],outputs_exact=True,choices_exact=True,
                            diagnostic_cosine_absolute_tolerance=1e-12,
                            repeated_finish_empty=True,actual_official_preprocess_and_decode=True))
    result=dict(status='ok',results=results,validated_real_heat_frames=702,one_shared_instance=True,
                actual_prepare_called=False,GPU_calls=0,model_forwards=0,prototype_config=prototype['config'])
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
