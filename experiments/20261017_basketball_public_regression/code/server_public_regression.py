"""Frozen public regression only: no training, holdout evaluation or entry switching."""
import argparse, datetime, hashlib, io, json, os, pathlib, shutil, signal, subprocess, sys, tarfile, time


def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def apps(): return subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader'],text=True).splitlines()


def main(a):
    a.output.mkdir(parents=True,exist_ok=False); child=None
    state={'pid':os.getpid(),'started_at':now(),'status':'running','completed':0,'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',state)
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
        assert not apps(),'Preserve foreign GPU tasks'
        task=a.root/'participant/basketball'; previous=a.root/'experiments/20261016_basketball_identity_audit'
        sys.path.insert(0,str(previous/'code')); import standard_metrics as m
        # Verify yesterday's runtime; old holdout video copies are not needed here.
        old_protocol=read(previous/'runs/GPU_holdout_v1/protocol.json')['frozen_protocol']
        frozen={str(a.root/name):h for name,h in old_protocol['runtime_hashes'].items()}
        original=read(pathlib.Path('/mnt/storage/basketball_incoming/holdout_v1/holdout_preflight_expected_v1.json'))['expected_framework_hashes']
        frozen.update({str(a.root/name):h for name,h in original.items()})
        assert all(sha(pathlib.Path(p))==h for p,h in frozen.items())
        manifest=read(a.input/'manifest.json'); assert len(manifest['videos'])==2
        assert sum(v['n_frames'] for v in manifest['videos'])==1500
        gt=a.input/'gt_public.jsonl'
        frozen.update({str(p):sha(p) for p in [a.input/'manifest.json',gt,pathlib.Path(__file__),
                      *[(a.input/v['path']).resolve() for v in manifest['videos']]]})
        save(a.output/'protocol.json',{'at':now(),'hashes':frozen,'local_code_commit':'c8a2f3d2b190c4e5922a5054cbf84da474ea97aa',
            'frozen_runtime_unchanged_from_holdout':True,'dataset':manifest['name'],'frames':1500,'physical_GPU':1,
            'training':0,'holdout_inference':False,'holdout_GT_parsed':False,'default_entry_switched':False,
            'scope':'Public development regression, not new independent test or official platform score'})
        for name in ['pingpang','basketball']:
            for label,args in [('integrity',['integrity.py','--verify']),('environment',['scripts/check_env.py'])]:
                cmd=[sys.executable,str(a.root/'participant'/name/args[0]),*args[1:]]
                r=subprocess.run(cmd,capture_output=True,text=True)
                save(a.output/f'{name}_{label}.json',{'command':cmd,'exit_code':r.returncode,'stdout':r.stdout,'stderr':r.stderr})
                assert r.returncode==0,(name,label)
        trials={}; variants=[('B0','participant.solution:Solution','original'),
            ('D1_A','participant.bb_detector_finetuned_v1.solution:Solution','D1'),
            ('D1_L2','participant.bb_tracklet_link_v1.solution:Solution','D1')]
        for repeat in [1,2]:
            for label,entry,cache in variants:
                assert not apps(),'Foreign GPU workload appeared'
                name=f'{label}_{repeat}';out=a.output/name;out.mkdir()
                source=previous/'runs/GPU_holdout_v1'/('engine_'+cache);shutil.copytree(source,out/'trt_cache')
                command=[sys.executable,str(task/'run.py'),'--input',str(a.input),'--output',str(out),'--solution',entry,'--decoder','gpu']
                maximum_gpu=0;maximum_rss=0;started=time.perf_counter();at=now()
                with (out/'stdout_console.txt').open('w') as stdout,(out/'stderr_console.txt').open('w') as stderr:
                    child=subprocess.Popen(command,cwd=task,env=os.environ.copy(),stdout=stdout,stderr=stderr,start_new_session=True)
                    state.update(active_trial=name,active_pid=child.pid);save(a.output/'process.json',state)
                    while child.poll() is None:
                        maximum_gpu=max(maximum_gpu,int(subprocess.check_output(['nvidia-smi','-i','1','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()))
                        status=pathlib.Path('/proc')/str(child.pid)/'status'
                        if status.exists():
                            for line in status.read_text().splitlines():
                                if line.startswith('VmRSS:'):maximum_rss=max(maximum_rss,int(line.split()[1]))
                        time.sleep(1)
                receipt={'command':command,'pid':child.pid,'started_at':at,'finished_at':now(),'exit_code':child.returncode,
                         'wall_sec':time.perf_counter()-started,'sampled_GPU_total_peak_MiB':maximum_gpu,'sampled_main_RSS_peak_KiB':maximum_rss}
                save(out/'process.json',receipt);assert child.returncode==0,name
                run=read(out/'run_status.json');assert run['status']=='ok' and run['totals']['frames']==1500
                assert len(run['videos'])==2 and all(v['status']=='ok' and v['frames']==750 for v in run['videos'])
                assert run['totals']['cpu_fallback']==0 and run['validation']['n_errors']==run['validation']['n_warnings']==0
                assert run['solution_info']['backend'].startswith('tensorrt') and run['timing']['engine_build_sec']==0
                if label=='D1_L2':assert run['solution_info']['embedding_providers'][0]=='CUDAExecutionProvider'
                engines={str(p.relative_to(out/'trt_cache')):sha(p) for p in (out/'trt_cache').rglob('*.engine')}
                assert engines=={str(p.relative_to(source)):sha(p) for p in source.rglob('*.engine')} and engines
                trials[name]={'predictions_sha256':sha(out/'predictions.jsonl'),'engine_hashes':engines,'performance':run['performance'],
                              'timing':run['timing'],'resources':receipt}
                state.update(completed=state['completed']+1,active_trial=None,active_pid=None)
                save(a.output/'trials.json',trials);save(a.output/'process.json',state);print('Prediction complete',name,run['performance']['infer_fps'],flush=True)
        assert all(sha(pathlib.Path(p))==h for p,h in frozen.items())
        for label,_,_ in variants:assert trials[label+'_1']['predictions_sha256']==trials[label+'_2']['predictions_sha256']
        save(a.output/'sealed_before_public_GT.json',{'at':now(),'all_6_complete':True,'trials':trials})
        CLEAR,Identity=m.setup(previous/'vendor/TrackEval');clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False});identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
        m.check_adapter(clear,identity);truth=m.group(m.rows(gt));results={}
        for label,_,_ in variants:
            pred=m.group(m.rows(a.output/(label+'_1')/'predictions.jsonl'));cr={};ir={}
            for video in manifest['videos']:
                vid=video['video_id'];data=m.data_for(truth[vid],pred[vid],750);cr[vid]=clear.eval_sequence(data);ir[vid]=identity.eval_sequence(data)
            results[label]=m.plain({'CLEAR':clear.combine_sequences(cr),'Identity':identity.combine_sequences(ir),
                'videos':{v:{'CLEAR':cr[v],'Identity':ir[v]} for v in cr}})
        save(a.output/'comparison.json',results)
        state.update(status='completed',exit_code=0)
    except BaseException as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
        state.update(status='failed',exit_code=1,error=repr(error));raise
    finally:
        state['finished_at']=now();save(a.output/'process.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['root','input','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
