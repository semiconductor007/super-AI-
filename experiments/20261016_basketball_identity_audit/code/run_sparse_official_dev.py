"""One fresh official CPU run of the frozen sparse candidate, compared with the paired replay."""
import argparse, datetime, hashlib, json, os, pathlib, subprocess, sys
import standard_metrics as m

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    state={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',state)
    try:
        manifest=read(a.input/'manifest.json'); assert manifest['name']=='basketball-internal-dev' and len(manifest['videos'])==9
        assert read(a.reference/'process.json')['exit_code']==0
        expected_proof=read(a.reference/'verification.json'); assert expected_proof['decoded_frames']==6750
        assert expected_proof['prediction_sha256']==sha(a.reference/'predictions.jsonl')
        files=[pathlib.Path(__file__),a.input/'manifest.json',a.task_root/'run.py',a.task_root/'integrity.py',
               a.reference/'predictions.jsonl',a.task_root/'participant/configs/bb_tracklet_link_v1.json',
               a.task_root/'participant/weights/player_basketball_D1.onnx',
               a.task_root/'participant/weights/osnet_x0_25_basketball_v1.onnx']
        files.extend((a.task_root/'core').glob('*.py')); files.extend((a.task_root/'participant/bb_tracklet_link_v1').glob('*.py'))
        frozen={str(p.resolve()):sha(p) for p in files}; env=dict(os.environ,PYTHONIOENCODING='utf-8')
        command=[sys.executable,str(a.task_root/'run.py'),'--input',str(a.input),'--output',str(a.output/'official'),
                 '--solution','participant.bb_tracklet_link_v1.solution:Solution','--decoder','cpu']
        save(a.output/'protocol.json',{'hashes':frozen,'command':command,'scope':'fixed9 dev actual full CPU inference',
            'holdout_used':False,'GPU_speed_claimed':False,'not_platform_score':True})
        for label,command_now in [('integrity_before',[sys.executable,str(a.task_root/'integrity.py'),'--verify']),('official',command),
                                   ('integrity_after',[sys.executable,str(a.task_root/'integrity.py'),'--verify'])]:
            with (a.output/(label+'_console.txt')).open('xb') as console:
                result=subprocess.run(command_now,cwd=a.task_root,env=env,stdout=console,stderr=subprocess.STDOUT)
            save(a.output/(label+'_exit.json'),{'command':command_now,'exit_code':result.returncode})
            assert result.returncode==0,(label,result.returncode)
        actual=read(a.output/'official/run_status.json')
        assert actual['status']=='ok' and len(actual['videos'])==9 and all(v['status']=='ok' and v['frames']==750 for v in actual['videos'])
        assert actual['validation']['n_errors']==actual['validation']['n_warnings']==0
        assert actual['performance']['total_frames']==6750
        expected=m.rows(a.reference/'predictions.jsonl'); predictions=a.output/'official/predictions.jsonl'; obtained=m.rows(predictions)
        assert obtained==expected,'Actual model inference differs from frozen detection replay'
        assert all(sha(pathlib.Path(p))==digest for p,digest in frozen.items())
        save(a.output/'verification.json',{'full_inference_frames':6750,'videos':9,'official_status_ok':True,
            'actual_prediction_rows':len(obtained),'parsed_predictions_exact_to_replay':True,
            'source_integrity_before_after':True,'frozen_sources_unchanged':True,'holdout_used':False,
            'CPU_only_not_target_GPU_FPS':True,'actual_prediction_sha256':sha(predictions),
            'replay_prediction_sha256':sha(a.reference/'predictions.jsonl')})
        state['exit_code']=0
    except BaseException: state['exit_code']=1; raise
    finally:
        state['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','reference','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
