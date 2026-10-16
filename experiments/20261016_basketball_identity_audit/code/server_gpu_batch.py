"""Unmodified official GPU runners, isolated outputs, paired warm repeats and standard diagnostic scores."""
import argparse,datetime,hashlib,json,os,pathlib,shutil,subprocess,sys,time
import standard_metrics as m

def now(): return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def gpu_apps():
    x=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name,used_memory','--format=csv,noheader'],text=True)
    return [line.strip() for line in x.splitlines() if line.strip()]

def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    state={'pid':os.getpid(),'started_at':now(),'status':'running','command':[sys.executable,*sys.argv],'completed':0}
    save(a.output/'process.json',state)
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
        assert not gpu_apps(),'Another GPU workload is active; preserve it and do not mix timings'
        manifest=read(a.input/'manifest.json'); expected=sum(v['n_frames'] for v in manifest['videos'])
        gt=a.input/('gt_public.jsonl' if (a.input/'gt_public.jsonl').exists() else 'gt.jsonl')
        assert manifest['name']!='basketball-internal-holdout','Freeze a separate holdout protocol first'
        files=[a.input/'manifest.json',gt,*[(a.input/v['path']).resolve() for v in manifest['videos']],pathlib.Path(__file__)]
        files.extend(a.task_root.glob('participant/bb_*/*.py'))
        files.extend(a.task_root.glob('participant/bb_*/model_card.json'))
        files.extend(a.task_root.glob('participant/configs/bb_*json'))
        files.extend([a.task_root/'participant/weights/player.onnx',a.task_root/'participant/weights/player_basketball_D1.onnx',
            a.task_root/'participant/weights/osnet_x0_25_basketball_v1.onnx'])
        frozen={str(p):sha(p) for p in files}
        save(a.output/'protocol.json',{'hashes':frozen,'physical_GPU':a.gpu,'dataset':manifest['name'],'frames':expected,
            'repeats':2,'engine_reuse':'byte copies in each output; D1 and D1_R2 use identical engine',
            'training':0,'holdout_used':False,'metric':'standard TrackEval; not platform score',
            'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.task_root,text=True).strip()})
        for task in ['pingpang','basketball']:
            for name,args in [('integrity',['integrity.py','--verify']),('environment',['scripts/check_env.py'])]:
                command=[sys.executable,str(a.task_root.parent/task/args[0]),*args[1:]]
                with (a.output/(task+'_'+name+'.log')).open('w',encoding='utf-8') as out:
                    r=subprocess.run(command,stdout=out,stderr=subprocess.STDOUT)
                save(a.output/(task+'_'+name+'_process.json'),{'command':command,'exit_code':r.returncode})
                assert r.returncode==0,(task,name)
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
        m.check_adapter(clear,identity); truth=m.group(m.rows(gt)); summary={}
        variants=[('B0','participant.solution:Solution','original'),('D1_A','participant.bb_detector_finetuned_v1.solution:Solution','D1'),
            ('D1_R2','participant.bb_detector_reid_v1.solution:Solution','D1')]
        # One initial pass per variant, followed by a warm repeat in the same fixed order.
        for repeat in range(2):
            for name,entry,cache_name in variants:
                assert not gpu_apps(),'Foreign GPU process appeared before the next trial'
                label=name+'_'+str(repeat+1); out=a.output/label; out.mkdir()
                cached=a.output/('engine_'+cache_name)
                if cached.exists(): shutil.copytree(cached,out/'trt_cache')
                command=[sys.executable,str(a.task_root/'run.py'),'--input',str(a.input),'--output',str(out),'--solution',entry,'--decoder','gpu']
                t=time.perf_counter(); maximum_gpu_mib=0; maximum_main_rss_kib=0
                with (out/'stdout.log').open('w',encoding='utf-8') as stdout,(out/'stderr.log').open('w',encoding='utf-8') as stderr:
                    process=subprocess.Popen(command,stdout=stdout,stderr=stderr,env=os.environ.copy(),cwd=a.task_root)
                    state.update(active_pid=process.pid,active_trial=label); save(a.output/'process.json',state)
                    while process.poll() is None:
                        value=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip()
                        maximum_gpu_mib=max(maximum_gpu_mib,int(value))
                        status=pathlib.Path('/proc')/str(process.pid)/'status'
                        if status.exists():
                            for line in status.read_text().splitlines():
                                if line.startswith('VmRSS:'): maximum_main_rss_kib=max(maximum_main_rss_kib,int(line.split()[1]))
                        time.sleep(1)
                receipt={'command':command,'pid':process.pid,'exit_code':process.returncode,'full_process_wall_sec':time.perf_counter()-t,
                    'sampled_GPU_total_peak_MiB':maximum_gpu_mib,'sampled_main_RSS_peak_KiB':maximum_main_rss_kib}
                save(out/'process.json',receipt); assert process.returncode==0,label
                run=read(out/'run_status.json'); assert run['status']=='ok' and run['totals']['frames']==expected
                assert run['validation']['n_errors']==run['validation']['n_warnings']==0
                assert run['solution_info']['backend'].startswith('tensorrt'),run['solution_info']
                if not cached.exists(): shutil.copytree(out/'trt_cache',cached)
                engines={str(p.relative_to(out/'trt_cache')):sha(p) for p in (out/'trt_cache').rglob('*.engine')}
                pred=m.group(m.rows(out/'predictions.jsonl')); cr={}; ir={}
                for v in manifest['videos']:
                    vid=v['video_id']; data=m.data_for(truth[vid],pred[vid],v['n_frames'])
                    cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
                metrics={'CLEAR':clear.combine_sequences(cr),'Identity':identity.combine_sequences(ir),
                    'videos':{vid:{'CLEAR':cr[vid],'Identity':ir[vid]} for vid in cr},'not_official_score':True}
                save(out/'metrics.json',metrics)
                summary[label]={'metrics':metrics,'performance':run['performance'],'timing':run['timing'],'resource':receipt,
                    'engine_hashes':engines,'predictions_sha256':sha(out/'predictions.jsonl'),'output_size_gb':run['output_size_gb']}
                state['completed']+=1; state.update(active_pid=None,active_trial=None); save(a.output/'summary.json',summary); save(a.output/'process.json',state)
                print(label,'IDF1',metrics['Identity']['IDF1'],'MOTA',metrics['CLEAR']['MOTA'],'FPS',run['performance']['infer_fps'],flush=True)
        assert all(sha(pathlib.Path(p))==value for p,value in frozen.items()),'Frozen inputs changed during GPU batch'
        state.update(status='completed',exit_code=0)
    except BaseException as error:
        state.update(status='failed',exit_code=1,error=repr(error)); raise
    finally:
        state['finished_at']=now(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','output','trackeval']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--gpu',type=int,default=1)
    main(p.parse_args())
