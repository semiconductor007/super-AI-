"""Finite frozen two-arm full inference and same-stream selector verification."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT=Path('/mnt/storage')
EXP=ROOT/'experiments/20261018_event_selector_integration'
VERSION=EXP/'versions/v001'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode())
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def verify_same_stream(folder):
    """Fresh process: replay only the selected head over actual frozen parent diagnostics."""
    import torch
    sys.path.insert(0,str(VERSION/'participant/pingpang'))
    from participant.contact_pair_v001.runtime import Head
    torch.set_num_threads(4);head=Head();expected=[];rows=[]
    for p in sorted((folder/'diagnostics').glob('*_events.json')):
        d=read(p);vid=p.name.removesuffix('_events.json');n=d['processed_frames']
        actual=d.get('contact_pair_v001');parents=d['z_gap_v001']['final_output']
        fps=d['automatic_z'].get('actual_container_fps') or 25
        final,diag=head.apply(d,n,1920,1080,fps,parents)
        if actual:
            assert final==actual['final_output']
            assert diag['changes']==actual['changes']
        expected.extend(dict(video_id=vid,**r) for r in final)
        rows.append(dict(video_id=vid,substitutions=len(diag['changes']),outputs=len(final),actual_head_present=actual is not None))
    # A runner may choose manifest order; semantic row comparison must not sort
    # frame/coordinates independently or hide duplicate events.
    actual=[json.loads(s) for s in (folder/'predictions.jsonl').read_text().splitlines()]
    if all(r['actual_head_present'] for r in rows):
        key=lambda p:(p['video_id'],p['frame_id'],p['x'],p['y'])
        assert sorted(expected,key=key)==sorted(actual,key=key)
    replay=folder/'contact_pair_replay_predictions.jsonl'
    replay.write_bytes(''.join(json.dumps(p)+'\n' for p in expected).encode())
    dump(folder/'same_stream_head.json',dict(videos=rows,predictions_sha256=sha(replay),
         runtime_selector_matches_replay=all(r['actual_head_present'] for r in rows),
         new_ball_or_table_forwards=0,full_inference_fps=None))


def main():
    if len(sys.argv)==3 and sys.argv[1]=='--verify':
        verify_same_stream(Path(sys.argv[2]));return
    out=EXP/'runs/full_v001';out.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),pid=os.getpid(),completed=[],active_pid=None)
    env=os.environ.copy();env.pop('SOLUTION',None);env.pop('DECODER',None);env.pop('Z_AUTO_FINISH_WORKERS',None)
    env['PATH']=str(Path(sys.executable).parent)+':'+env.get('PATH','/usr/bin:/bin')
    torchlib=str(Path(sys.executable).parent.parent/'lib/python3.10/site-packages/torch/lib')
    env['LD_LIBRARY_PATH']=torchlib+(':'+env['LD_LIBRARY_PATH'] if env.get('LD_LIBRARY_PATH') else '')
    env['PYTHONDONTWRITEBYTECODE']='1'
    def call(label,args,cwd=ROOT):
        dump(out/(label+'_command.json'),dict(args=args,cwd=str(cwd)))
        with (out/(label+'.log')).open('x') as f:
            p=subprocess.Popen(args,cwd=cwd,env=env,stdout=f,stderr=subprocess.STDOUT)
            state.update(stage=label,active_pid=p.pid);dump(out/'run_status.json',state);rc=p.wait()
        (out/(label+'.exit_code.txt')).write_text(str(rc)+'\n')
        state['active_pid']=None;dump(out/'run_status.json',state)
        if rc:raise RuntimeError((label,rc))
        state['completed'].append(label)
    try:
        call('gpu_list',['nvidia-smi','-L'])
        call('gpu_processes',['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'])
        if (out/'gpu_processes.log').read_text().strip():raise RuntimeError('Existing GPU compute task; inspect before continuing')
        call('processes',['ps','-eo','pid,ppid,comm,etimes'])
        for task in ('pingpang','basketball'):
            call(task+'_integrity',[sys.executable,str(ROOT/'participant'/task/'integrity.py'),'--verify'])
            call(task+'_environment',[sys.executable,str(ROOT/'participant'/task/'scripts/check_env.py')])
        for asset in read(EXP/'EXTERNAL_ASSETS.json')['assets']:
            target=EXP/asset['target']
            if not target.exists():
                choices=[ROOT/p for p in asset['source_candidates']]
                source=next((p for p in choices if p.is_file() and sha(p)==asset['sha256']),None)
                if source is None:raise FileNotFoundError(asset['target'])
                target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
            assert sha(target)==asset['sha256']
        build=read(EXP/'analysis/build_receipt.json')
        for rel,identity in build['files'].items():assert sha(VERSION/rel)==identity['sha256'],rel
        task=VERSION/'participant/pingpang';data=ROOT/'participant/pingpang/public_data'
        call('candidate_integrity',[sys.executable,str(task/'integrity.py'),'--verify'],task)
        cache=ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A/trt_cache'
        cache=cache.resolve(strict=True)
        engines={p.relative_to(cache).as_posix():sha(p) for p in cache.rglob('*.engine')}
        if not engines:raise RuntimeError('Expected verified warm parent cache')
        dump(out/'engine_hashes_before.json',engines)
        input_files={p.name:sha(p) for p in (data/'manifest.json',data/'gt_public.jsonl')}
        assert input_files=={'manifest.json':'2e1eb4fb76efbb71fe80d0307ee4bbe6d7b412d8d464d07c25721ddb56f5c5e4',
                             'gt_public.jsonl':'f015dffd8d2f4fc2c56c18d39174592105e298cb12c647fcd43a9c94c15adb98'}
        dump(out/'public_input_hashes.json',input_files)
        runs={}
        for label,module in [('parent','participant.solution:Solution'),('candidate','participant.contact_pair_v001.solution:Solution')]:
            target=out/label;target.mkdir();(target/'trt_cache').symlink_to(cache,target_is_directory=True)
            call(label,[sys.executable,str(task/'run.py'),'--input',str(data),'--output',str(target),'--solution',module,'--decoder','gpu'],task)
            status=read(target/'run_status.json')
            assert status['status']=='ok' and status['totals']['frames']==2109 and status['totals']['ok']==15
            assert status['validation']['n_errors']==0 and status['timing']['engine_build_sec']==0
            runs[label]=dict(performance=status['performance'],timing=status['timing'],validation=status['validation'])
            call(label+'_same_stream',[sys.executable,str(Path(__file__).resolve()),'--verify',str(target)])
        assert {p.relative_to(cache).as_posix():sha(p) for p in cache.rglob('*.engine')}==engines
        for rel,identity in build['files'].items():assert sha(VERSION/rel)==identity['sha256'],rel
        # Actual scoring will be performed locally using these completed outputs.
        dump(out/'comparison.json',dict(completed_at=now(),runs=runs,new_training=0,
             parent_source_identical=True,real_full_inference=True,actual_default_replaced=False,
             official_hidden_score=None,public_score_pending_local_frozen_recompute=True))
        state.update(status='ok',exit_code=0)
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex));raise
    finally:
        state['finished_at']=now();dump(out/'run_status.json',state)
        (out/'exit_code.txt').write_text(str(state['exit_code'])+'\n')


if __name__=='__main__':main()
