"""CPU mechanical gates, not annotation accuracy or GPU training validation."""
import ast,copy,importlib.util,json,subprocess,sys,tempfile
from pathlib import Path
from unittest.mock import patch
import numpy as np
from common import EXP,ROOT,dump,read,resolve_video,sha,verified_inputs
sys.path.insert(0,str(ROOT/'experiments/20261007_team_event_pilot/code'))
from interval_events import assignments,components,frame_set,score,validate_coverage
sys.path.insert(0,str(ROOT/'participant/pingpang'))
from participant.temporal_event_v1.features import make_windows

def main():
    checks=[]
    for p in (EXP/'code').glob('*.py'):ast.parse(p.read_text(encoding='utf-8'))
    protocol,training,holdout,inventory=verified_inputs()
    checks.append('All experiment Python parses; frozen labels and native inventory SHA match')
    original=read(ROOT/protocol['label_source'])
    for source in original['sources']:
        if sha(ROOT/source['path'])!=source['sha256']:raise ValueError('Raw team annotation changed')
    checks.append('All raw source labels unchanged')
    assert len(training)==99 and len(holdout)==9
    held_groups=set(protocol['development_groups']+protocol['confirmation_groups'])
    assert all(int(r['group']) not in held_groups for r in training)
    assert {r['clip_id'] for r in training}.isdisjoint(r['clip_id'] for r in holdout)
    assert {r['clip_id'] for r in holdout}=={r['clip_id'] for r in protocol['review_targets']}
    assert len({r['clip_id'] for r in training+holdout})==108
    byid={r['clip_id']:r for r in inventory}
    for target in protocol['review_targets']:
        eligible=[r for r in original['clips'] if r['assignment'] in ('C','E') and int(r['group'])==int(target['group'])]
        assert min(eligible,key=lambda r:(r['frames'],r['clip_id']))['clip_id']==target['clip_id']
    checks.append('Whole directory holdout exclusion; shortest-per-group fixed selection verified, not independent match verification')
    for row in training+holdout:
        n=row['frames'];t=np.asarray(row['timestamps_seconds'])
        assert len(t)==n and np.all(np.diff(t)>0) and np.allclose(t,byid[row['clip_id']]['timestamps_seconds'],atol=1e-7,rtol=0)
        assert row['video_sha256']==byid[row['clip_id']]['video_sha256']
        if row in holdout:validate_coverage(row)
        else:
            pos=frame_set([(e['a'],e['b']) for e in row['events']],n);bg=frame_set(row['training_background_intervals'],n);unknown=frame_set(row['unknown_intervals'],n)
            assert not (pos&bg or unknown&bg or pos&unknown)
            assert row['training_weight']==(1 if row['assignment'] in ('C','E') else .25)
            if row['assignment']=='B':assert not bg
        for component in components(row['events']):assignments(component)
    checks.append('Dense PTS and media identity; nine full partitions; all train bags representable; B has no invented background; unknown excluded')
    # Physical time differs from frame rate: support 60fps and a large PTS gap.
    t=np.array([0,.0167,.0334,.0501,.0668,.3,.3167])
    track=[dict(frame_id=i,visible=i in (0,1,4,6),x=100+i*3,y=80+i,confidence=.8) for i in range(len(t))]
    x,xy,known=make_windows(track,t,640,480,[50,50,500,300])
    assert x.shape==(7,13,16) and np.isfinite(x).all() and len(x)==len(t)
    assert x[0,0,15]==0 and x[3,6,2]==0 and x[3,6,3]==1 and x[3,6,14]==1
    # Entirely invisible track yields windows and coordinate-mask, not dropped frames.
    absent=[dict(frame_id=i,visible=False) for i in range(7)]
    xx,_,mask=make_windows(absent,t,640,480)
    assert xx.shape==x.shape and not mask.any() and not xx[:,:,14].any()
    checks.append('Real-time 60fps/gap and missing-ball/table masks retain every original frame')
    sample=holdout[0];e=sample['events'][0]
    outputs=[dict(kind=e['kind'],frame=e['a']),dict(kind=e['kind'],frame=e['a']),dict(kind=3-e['kind'],frame=e['a'])]
    result=score(sample,outputs)
    assert result['classes'][str(e['kind'])]['tp']==1 and len(result['false_positive_indices'])==2
    try:score({**sample,'inspected_ranges':[[1,sample['frames']-1]]},[])
    except ValueError:pass
    else:raise AssertionError('Unreviewed prefix accepted')
    checks.append('Real frozen holdout scoring counts duplicates/wrong class; review gaps reject')
    with tempfile.TemporaryDirectory(prefix='tcn-media-identity-') as tmp:
        media=Path(tmp);(media/'pack.mp4').write_bytes(b'identity_only_not_a_video')
        row=dict(clip_id='check',video_path='pack.mp4',video_sha256=sha(media/'pack.mp4'))
        inv=dict(video_path='original.mp4',video_sha256=row['video_sha256'])
        assert resolve_video(media,row,inv)==(media/'pack.mp4').resolve()
        (media/'original.mp4').write_bytes(b'wrong_original')
        try:resolve_video(media,row,inv)
        except ValueError:pass
        else:raise AssertionError('Existing wrong video silently fell back')
    checks.append('Portable media fallback uses exact hash; wrong original rejects before fallback')
    def module(name):
        spec=importlib.util.spec_from_file_location('trial_'+name,EXP/'code'/f'{name}.py')
        value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value
    launch=module('launch');pipeline=module('pipeline')
    with tempfile.TemporaryDirectory(prefix='tcn-launch-gate-') as tmp:
        launch.EXP=Path(tmp)
        def spawn(command,**kwargs):
            assert (launch.EXP/'logs/check.launch.json').exists()
            assert kwargs['start_new_session'] and command[-1]=='--worker'
            return type('Child',(),{'pid':123456})()
        with patch.object(sys,'argv',['launch.py','--run','check']),patch.object(launch.subprocess,'Popen',side_effect=spawn):
            launch.main()
            try:launch.main()
            except FileExistsError:pass
            else:raise AssertionError('Repeat launcher accepted')
        with patch.object(sys,'argv',['launch.py','--run','check','--worker']),patch.object(launch.subprocess,'run',return_value=subprocess.CompletedProcess([],7)):
            try:launch.main()
            except SystemExit as exc:assert exc.code==7
        assert (launch.EXP/'logs/check.rc').read_text().strip()=='7'
    checks.append('Detached parent owns lock before spawn; duplicate blocked; worker preserves nonzero exit')
    with tempfile.TemporaryDirectory(prefix='tcn-pipeline-gate-') as tmp:
        pipeline.EXP=Path(tmp);pipeline.ROOT=Path(tmp);calls=[]
        def gate(command,**kwargs):calls.append(command);return subprocess.CompletedProcess(command,9)
        with patch.object(sys,'argv',['pipeline.py','--run','failed']),patch.object(pipeline,'run_path',return_value=Path(tmp)/'run'),patch.object(pipeline.subprocess,'run',side_effect=gate):
            try:pipeline.main()
            except RuntimeError:pass
            else:raise AssertionError('Failure gate did not stop')
        assert len(calls)==1 and read(Path(tmp)/'run/run_status.json')['status']=='failed'
    checks.append('First server gate failure halts extraction and all training, retaining stage logs and exit code')
    dump(EXP/'analysis/local_checks.json',dict(checks_passed=checks,checks_failed=[],reviewed_holdout_clips=9,train_clips=99,gpu_runs=0,training_runs=0,torch_gradient_tested=False,server_official_checks_tested=False,live_linux_detach_tested=False,qualification='Local mechanical tests only; label truth and trained-model improvement unverified'))
    print(json.dumps(dict(passed=len(checks),failed=0)))
if __name__=='__main__':main()
