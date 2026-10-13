"""Single frozen, label-free refill counterfactual; cache diagnostics only."""
import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    return module

def read(p):
    return json.loads(p.read_text(encoding='utf-8'))

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--workspace',type=Path,required=True)
    ap.add_argument('--scorer',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    assert not a.output.exists()
    exp=a.workspace/'experiments/20261013_e03_e06_combo'
    run=exp/'runs/full_v001'
    for rel,h in read(run/'received_identity.json').items():
        assert sha(run/rel)==h,rel
    root=exp/'versions/v001/participant/pingpang'
    source_lock=read(exp/'versions/v001/source_manifest.json')
    # Official/candidate source identity is also in the frozen version manifest.
    sources=[root/'participant/e06_v001/prior.py',root/'participant/e06_v001/config.json',
             root/'participant/e03_e06_v001/supplement.py']
    for p in sources:
        rel='participant/pingpang/'+p.relative_to(root).as_posix()
        assert sha(p)==source_lock['sources'][rel],rel
    assert sha(a.scorer)=='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'
    sc=load('audit_scoring',a.scorer)
    prior=load('audit_prior',sources[0])
    supplement=load('audit_supplement',sources[2]).supplement
    cfg=prior.Config(**read(sources[1]))
    assert sha(root/'public_data/manifest.json')=='2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4'
    assert sha(root/'public_data/gt_public.jsonl')=='f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98'
    manifest=read(root/'public_data/manifest.json')['videos']
    metas={v['video_id']:v for v in manifest}
    baseline=sc.load_events(run/'Combo_v001/predictions.jsonl',metas)
    gt=sc.load_events(root/'public_data/gt_public.jsonl',metas,ground_truth=True)
    # Build all diagnostic predictions before consulting GT for scores.
    predictions={}; additions={}; exact=0
    for v in manifest:
        vid=v['video_id']
        d=read(run/'Combo_v001/diagnostics'/f'{vid}_events.json')
        before,_=supplement(d['baseline_events'],d['e03']['candidates'])
        original,_=prior.select(before,d['e06']['prior'],cfg)
        expected=[{k:p[k] for k in ('frame_id','x','y')} for p in baseline[vid]]
        assert original==expected,vid
        exact+=1
        # One hypothesis: unblock only after spatial filtering, retain all
        # current outputs, keep the same >=10 frame gap and R/12 candidates.
        clean,_=prior.select(d['e03']['candidates'],d['e06']['prior'],cfg)
        output,added=supplement(expected,clean)
        assert all(p in output for p in expected)
        predictions[vid]=output
        additions[vid]=added
    reports={}
    for name,pred in [('baseline',baseline),('refill',predictions)]:
        rows=[dict(video_id=v['video_id'],angle=v['angle'],**sc.score_events(pred[v['video_id']],gt[v['video_id']])) for v in manifest]
        angles=[dict(angle=angle,**sc.prf(**{k:sum(v[k] for v in rows if v['angle']==angle) for k in ('tp','fp','fn')})) for angle in sc.ANGLES]
        reports[name]=dict(per_video=rows,per_angle=angles,
                          counts={k:sum(v[k] for v in rows) for k in ('tp','fp','fn')},
                          accuracy_out_of_75=sum(v['f1']*25 for v in angles))
    assert reports['baseline']['counts']==dict(tp=67,fp=38,fn=25)
    result=dict(scope='one label-free cache counterfactual on reused public development data',
        baseline_exact_replayed_videos=exact,reports=reports,additions=additions,
        delta_accuracy=reports['refill']['accuracy_out_of_75']-reports['baseline']['accuracy_out_of_75'],
        added_events=sum(map(len,additions.values())),trainings=0,model_forwards=0,
        full_inference_runs=0,fps=None,formal_candidate_implemented=False,
        code_sha256={p.name:sha(p) for p in sources},
        limitations='GT scores only; no GT used for refill decisions; no threshold sweep; '
                     'preserving outputs does not prove physical correctness or independent generalization.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('reports','additions','code_sha256')},ensure_ascii=False))
    for k,v in reports.items():
        print(k,v['counts'],v['accuracy_out_of_75'])

if __name__=='__main__':
    main()
