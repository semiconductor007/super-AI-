"""Local regression checks for scoring failure paths and launch ownership.

These synthetic checks validate mechanics; they are not trained-model scores.
Torch autograd and actual detector extraction require the prepared server run.
"""
import ast
import importlib.util
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from interval_events import assignments,bag_nll_numpy,decode,score,validate_coverage
from prepare import ROOT,EXP,dump,sha


def rejects(call):
    try:call()
    except ValueError:return
    raise AssertionError('Expected validation rejection')


def main():
    for path in (EXP/'code').glob('*.py'):ast.parse(path.read_text(encoding='utf-8'))
    checks=[]
    row=dict(clip_id='synthetic',frames=8,inspected_ranges=[[0,7]],
             events=[dict(kind=1,a=1,b=2),dict(kind=2,a=2,b=3)],
             unknown_intervals=[[5,5]],background_intervals=[[0,0],[4,4],[6,7]])
    predictions=[dict(kind=1,frame=2),dict(kind=2,frame=3),dict(kind=1,frame=0),
                 dict(kind=2,frame=5),dict(kind=2,frame=1),dict(kind=1,frame=2)]
    result=score(row,predictions)
    assert result['classes']['1']==dict(tp=1,fp=2,fn=0,f1=.5)
    assert result['classes']['2']==dict(tp=1,fp=1,fn=0,f1=2/3)
    assert result['ignored_unknown_indices']==[3]
    checks.append('background FP, wrong class FP, duplicate FP, unknown ledger')
    # Greedy first fit would lose a TP: broad bag gets 2, narrow bag needs 1.
    trap=dict(clip_id='augment',frames=3,inspected_ranges=[[0,2]],events=[dict(kind=1,a=1,b=2),dict(kind=1,a=1,b=1)],
              unknown_intervals=[],background_intervals=[[0,0]])
    assert score(trap,[dict(kind=1,frame=1),dict(kind=1,frame=2)])['classes']['1']['tp']==2
    checks.append('maximum one-to-one matching beats greedy trap')
    incomplete={**row,'background_intervals':[[0,0],[4,4],[6,6]]}
    rejects(lambda:score(incomplete,[]));rejects(lambda:score(row,[dict(kind=1,frame=8)]))
    rejects(lambda:score({**row,'inspected_ranges':[[1,7]]},[]))
    checks.append('unreviewed gaps and out-of-video outputs rejected')
    a,b,y=assignments([dict(kind=2,a=0,b=1),dict(kind=1,a=1,b=1)])
    assert (a,b)==(0,1) and y.tolist()==[[2,1]]
    p=np.asarray([[.1,.1,.8],[.1,.8,.1]])
    assert math.isclose(bag_nll_numpy(p,[dict(kind=2,a=0,b=1),dict(kind=1,a=1,b=1)])[0],-math.log(.64))
    good=bag_nll_numpy(np.asarray([[.8,.1,.1],[.1,.8,.1]]),[dict(kind=1,a=0,b=1)])[0]
    duplicates=bag_nll_numpy(np.asarray([[.1,.8,.1],[.1,.8,.1]]),[dict(kind=1,a=0,b=1)])[0]
    assert good<duplicates
    rejects(lambda:assignments([dict(kind=1,a=1,b=1),dict(kind=2,a=1,b=1)]))
    checks.append('overlapping interval joint likelihood, duplicate suppression, unrepresentable collision rejected')
    p=np.asarray([[.9,.05,.05],[.1,.1,.8],[.1,.8,.1],[.1,.75,.15],[.9,.05,.05]])
    found=decode(p,[0,.04,.08,.12,.16])
    assert [(e['kind'],e['frame']) for e in found]==[(2,1),(1,2)]
    plateau=np.tile([.1,.8,.1],(8,1))
    assert len(decode(plateau,np.arange(8)*.04))==1
    checks.append('rapid racket then bounce survives; same-class duplicate and plateau removed')
    spec=importlib.util.spec_from_file_location('tested_launcher',EXP/'code/launch.py')
    launcher=importlib.util.module_from_spec(spec);spec.loader.exec_module(launcher)
    with tempfile.TemporaryDirectory(prefix='event-launch-check-') as task_tmp:
        launcher.EXP=Path(task_tmp)
        def spawn(command,**kwargs):
            assert (launcher.EXP/'logs/check.launch.json').exists()
            assert command[-1]=='--worker'
            return type('Child',(),{'pid':123456})()
        with patch.object(sys,'argv',['launch.py','extract','--run','check']),patch.object(launcher.subprocess,'Popen',side_effect=spawn):
            launcher.main()
            try:launcher.main()
            except FileExistsError:pass
            else:raise AssertionError('Duplicate parent launch accepted')
        with patch.object(sys,'argv',['launch.py','extract','--run','check','--worker']),patch.object(launcher.subprocess,'run',return_value=subprocess.CompletedProcess([],0)):
            try:launcher.main()
            except SystemExit as e:assert e.code==0
        assert (launcher.EXP/'logs/check.rc').read_text().strip()=='0'
    checks.append('atomic parent claim before spawn; duplicate blocked; worker accepts parent marker and saves exit code')
    from extract import resolve_video
    with tempfile.TemporaryDirectory(prefix='event-media-check-') as task_tmp:
        root=Path(task_tmp);(root/'pack.mp4').write_bytes(b'identity-check-only')
        expected=sha(root/'pack.mp4')
        source=dict(clip_id='synthetic',video_path='pack.mp4',video_sha256=expected)
        inventory=dict(video_path='original.mp4',video_sha256=expected)
        assert resolve_video(root,source,inventory)==(root/'pack.mp4').resolve()
        (root/'original.mp4').write_bytes(b'wrong-video')
        try:resolve_video(root,source,inventory)
        except AssertionError:pass
        else:raise AssertionError('Wrong existing original video accepted')
    checks.append('server original/local pack fallback uses exact SHA; wrong existing source rejected')
    cfg=json.loads((EXP/'config.json').read_text(encoding='utf-8'))
    labels=json.loads((EXP/cfg['label_path']).read_text(encoding='utf-8'))
    assert sha(EXP/cfg['label_path'])==cfg['label_sha256']
    assert all(not c['training_background_intervals'] for c in labels['clips'] if c['assignment']=='B')
    for source in labels['sources']:assert sha(ROOT/source['path'])==source['sha256']
    subset=json.loads((EXP/'labels/reviewed_subset.json').read_text(encoding='utf-8'))
    for c in subset['clips']:
        validate_coverage(c)
        for group in __import__('interval_events').components(c['events']):assignments(group)
    assert not cfg['training_allowed']
    checks.append('raw hashes preserved; B draft background empty; all four reviews partition complete; training gate stays closed')
    dump(EXP/'analysis/local_checks.json',dict(checks_passed=checks,checks_failed=[],
         reviewed_clips=subset['completed_clips'],training_runs=0,gpu_runs=0,
         torch_autograd_tested=False,live_detached_server_launch_tested=False,
         qualification='Synthetic mechanics checks only, not label accuracy or model performance'))
    print(json.dumps(dict(passed=len(checks),failed=0),ensure_ascii=False))


if __name__=='__main__':main()
