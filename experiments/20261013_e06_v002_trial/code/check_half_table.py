"""Real image counterexample and explicit image perturbation challenges."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import av
import numpy as np
from PIL import Image,ImageDraw


def load(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--data-root',type=Path,required=True);ap.add_argument('--run-id',required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1];run=exp/'runs'/a.run_id;run.mkdir(parents=True,exist_ok=False)
    task=exp/'versions/v002/participant/pingpang';sys.path.insert(0,str(task))
    from participant.e06_v002.table_geometry import extract_region
    from participant.e06_v002.table_state import signature,changed
    pkg=task/'participant/e06_v002';cfg=load(pkg/'config.json')
    counter_path=a.data_root/'experiments/20261013_e06_official_audit/analysis/historical_counterexample.json'
    counter=load(counter_path);source=Path(counter['source']);assert sha(source)==counter['source_sha256']
    video=a.data_root/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4'
    frames={}
    with av.open(str(video)) as container:
        for f,frame in enumerate(container.decode(video=0)):
            if f in (0,12,24):frames[f]=frame.to_ndarray(format='rgb24')
            if f>=24:break
    right=counter['table']['observations'][0];results=[]
    for i,(fid,frame) in enumerate(frames.items()):
        for mode,obs in [('actual_right_left_right',[counter['table']['observations'][i]]),('repeated_right_half_injected',[right])]:
            r=extract_region(frame,obs,fid,cfg)
            results.append(dict(case=mode,frame_id=fid,result=r,
               artificial=(mode=='repeated_right_half_injected'),source_video_sha256=sha(video)))
            im=Image.fromarray(frame).resize((640,360));draw=ImageDraw.Draw(im)
            for ob in obs:draw.rectangle([v/3 for v in ob['box']],outline='yellow',width=2)
            for q in r['proposals']:
                points=[(x/3,y/3) for x,y in q['region']];draw.line(points+[points[0]],fill='lime' if q['accepted'] else 'red',width=2)
            draw.text((8,8),mode+' '+r['state'],fill='white');im.save(run/f'{mode}_{fid}.png')
    train=load(exp/'analysis/training_selection.json');images=[np.asarray(Image.open(p['local_frame']).convert('RGB')) for p in train]
    cut=changed(signature(images[0]),signature(images[5]),cfg)
    blackout=np.zeros_like(images[-1]);p=train[-1];h,w=blackout.shape[:2]
    b=np.asarray(p['boxes'][0])*[w/320,h/320,w/320,h/320]
    black=extract_region(blackout,[dict(box=b.tolist(),score=1)],0,cfg)
    results.append(dict(case='artificial_blackout',artificial=True,result=black))
    summary=dict(real_half_scene_images=3,real_half_usable=sum(p['result']['state']=='usable' for p in results[:6] if not p['artificial']),
                 repeated_half_usable=sum(p['result']['state']=='usable' for p in results[:6] if p['artificial']),
                 known_real_image_pair_cut_detected=cut,blackout_usable=black['state']=='usable',
                 runtime_geometry_source_sha256=sha(pkg/'table_geometry.py'),config_sha256=sha(pkg/'config.json'),
                 temporal_cut_video_evaluation=False,detector_inference_runs=0,server_access=False)
    (run/'challenge_results.json').write_text(json.dumps(dict(summary=summary,cases=results),ensure_ascii=False,indent=2)+'\n',encoding='utf8')
    (run/'exit_code.txt').write_text('0\n',encoding='utf8');print(json.dumps(summary))


if __name__=='__main__':main()
