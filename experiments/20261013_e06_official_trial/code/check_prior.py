"""Behavior checks for ROI fallbacks and bounded selection, without GT."""
import argparse
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    exp=Path(__file__).resolve().parents[1]
    task=exp/'versions/v001/participant/pingpang';sys.path.insert(0,str(task))
    from participant.e06_v001.prior import Config,build_prior,select
    cfg=Config(**json.loads((task/'participant/e06_v001/config.json').read_text(encoding='utf8')))
    identical=[dict(box=[600.,400.,1300.,700.],score=.9) for _ in range(3)]
    build=lambda obs,c=cfg,w=1920,h=1080,n=125:build_prior(obs,w,h,25,n,c)
    p=build(identical);checks=[]
    def check(name,condition):
        assert condition,name
        checks.append(dict(name=name,passed=True))
    check('three identical observations usable',p['usable'] and p['reliability']==1.)
    center=dict(frame_id=10,x=900.,y=550.)
    check('inside retained with no bonus',select([center],p,cfg)[1]['decisions'][0]['spatial_score']==1.)
    near=dict(frame_id=11,x=p['bounds'][2]+5,y=550.)
    check('small outside offset retained',select([near],p,cfg)[0]==[near])
    far=dict(frame_id=12,x=p['bounds'][2]+200,y=550.)
    check('strong outside evidence rejects',select([far],p,cfg)[0]==[])
    check('penalty bounded by strength',abs(select([far],p,cfg)[1]['decisions'][0]['penalty']-.8)<1e-12)
    boundary=dict(frame_id=13,x=p['bounds'][2]+25.,y=550.)
    check('score threshold inclusive',select([boundary],p,cfg)[0]==[boundary])
    check('coordinates and order unchanged',select([center,near],p,cfg)[0]==[center,near])
    cases=[('disabled',build(identical,replace(cfg,enabled=False))),('missing',build(identical[:2])),
           ('empty',build([])),('long video',build(identical,n=251)),
           ('weak',build([*identical[:2],dict(box=identical[0]['box'],score=.49)])),
           ('nonfinite',build([*identical[:2],dict(box=[float('nan'),400,1300,700],score=.9)])),
           ('out of image',build([*identical[:2],dict(box=[-1,400,1300,700],score=.9)])),
           ('invalid shape',build([*identical[:2],dict(box=[600,400,1300],score=.9)]))]
    for name,neutral in cases:
        check(name+' neutral fallback',not neutral['usable'] and select([far],neutral,cfg)[0]==[far])
    conflicting=[*identical[:2],dict(box=[100,400,500,700],score=.99)]
    check('high confidence disagreement neutral',not build(conflicting)['usable'])
    moved=[dict(box=[600+x,400,1300+x,700],score=.9) for x in (0,50,100)]
    wide=build(moved)
    check('dispersion widens scale',wide['usable'] and wide['distance_scale']==200.)
    check('agreement weighting weakens penalty',select([dict(far,x=wide['bounds'][2]+50)],wide,cfg)[0]!=[])
    scaled=[dict(box=[v/2 for v in o['box']],score=o['score']) for o in identical]
    half=build(scaled,w=960,h=540)
    check('geometry scales with resolution',half['bounds']==[v/2 for v in p['bounds']] and half['distance_scale']==p['distance_scale']/2)
    # The actual known half-table case is tested at short-clip metadata only
    # to exercise disagreement; this is not scoring its long video.
    counter=json.loads((exp.parent/'20261013_e06_official_audit/analysis/historical_counterexample.json').read_text(encoding='utf8'))
    check('historical right-left-right counterexample neutral',not build(counter['table']['observations'])['usable'])
    check('long duration boundary supported',build(identical,n=250)['usable'])
    unknown=[dict(box=[900,400,1300,700],score=.99) for _ in range(3)]
    check('consistent half-table remains known limitation',build(unknown)['usable'] and not build(unknown)['proves_whole_table'])
    a.output.mkdir(parents=True,exist_ok=False)
    (a.output/'checks.json').write_text(json.dumps(dict(status='ok',checks=checks,n_checks=len(checks),
        scope='synthetic behavior and historical observation counterexample; not model inference'),indent=2)+'\n',encoding='utf8')
    (a.output/'run_status.json').write_text(json.dumps(dict(status='ok',exit_code=0,training_runs=0,GPU_inference_runs=0),indent=2)+'\n',encoding='utf8')
    print(json.dumps(dict(passed=len(checks))))


if __name__=='__main__':main()
