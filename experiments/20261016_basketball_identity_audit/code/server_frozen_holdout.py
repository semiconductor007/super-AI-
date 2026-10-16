"""Pre-registered holdout: all official GPU predictions finish before GT is parsed."""
import argparse, hashlib, json, os, pathlib, shutil, signal, subprocess, sys, time
import standard_metrics as m
from server_gpu_batch import now,read,sha,save,gpu_apps


def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    state={'pid':os.getpid(),'started_at':now(),'status':'running','command':[sys.executable,*sys.argv],'completed':0}
    save(a.output/'process.json',state)
    child=None
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES=str(a.gpu),OMP_NUM_THREADS='8',OPENBLAS_NUM_THREADS='8',MKL_NUM_THREADS='8')
        assert not gpu_apps(),'Preserve existing GPU workloads; do not mix timings'
        protocol=read(a.input/'frozen_protocol.json'); manifest=read(a.input/'manifest.json')
        assert protocol['holdout_previously_inferred'] is False
        assert manifest['name']=='basketball-internal-holdout' and len(manifest['videos'])==8
        assert len({v['game'] for v in manifest['videos']})==4 and sum(v['n_frames'] for v in manifest['videos'])==6000
        base=a.task_root.parent.parent
        for name,digest in protocol['runtime_hashes'].items(): assert sha(base/name)==digest,('Runtime changed',name)
        for name,digest in protocol['input_hashes'].items(): assert sha(a.input/name)==digest,('Input changed',name)
        frozen={str(base/name):digest for name,digest in protocol['runtime_hashes'].items()}
        frozen.update({str(a.input/name):digest for name,digest in protocol['input_hashes'].items()})
        frozen[str(a.input/'frozen_protocol.json')]=sha(a.input/'frozen_protocol.json')
        frozen[str(pathlib.Path(__file__))]=sha(pathlib.Path(__file__))
        save(a.output/'protocol.json',{'frozen_protocol':protocol,'hashes':frozen,'physical_GPU':a.gpu,
            'all_predictions_before_GT_parse':True,'holdout_used':True,'metric':'standard TrackEval, not platform score'})
        for task in ['pingpang','basketball']:
            for label,args in [('integrity',['integrity.py','--verify']),('environment',['scripts/check_env.py'])]:
                command=[sys.executable,str(a.task_root.parent/task/args[0]),*args[1:]]
                with (a.output/(task+'_'+label+'_console.txt')).open('w',encoding='utf-8') as out:
                    result=subprocess.run(command,stdout=out,stderr=subprocess.STDOUT)
                save(a.output/(task+'_'+label+'_exit.json'),{'command':command,'exit_code':result.returncode})
                assert result.returncode==0,(task,label)
        for label in ['original','D1']:
            source=a.engine_source/('engine_'+label); assert source.exists()
            shutil.copytree(source,a.output/('engine_'+label))
        trials={}
        variants=[('B0','participant.solution:Solution','original'),
            ('D1_A','participant.bb_detector_finetuned_v1.solution:Solution','D1'),
            ('D1_L2','participant.bb_tracklet_link_v1.solution:Solution','D1')]
        for repeat in range(2):
            for label,entry,cache in variants:
                assert not gpu_apps(),'A foreign GPU workload appeared before this trial'
                name=f'{label}_{repeat+1}'; out=a.output/name; out.mkdir()
                shutil.copytree(a.output/('engine_'+cache),out/'trt_cache')
                command=[sys.executable,str(a.task_root/'run.py'),'--input',str(a.input),'--output',str(out),
                         '--solution',entry,'--decoder','gpu']
                peak_gpu=0; peak_rss=0; started=time.perf_counter()
                with (out/'stdout_console.txt').open('w',encoding='utf-8') as stdout,(out/'stderr_console.txt').open('w',encoding='utf-8') as stderr:
                    child=subprocess.Popen(command,stdout=stdout,stderr=stderr,cwd=a.task_root,env=os.environ.copy(),start_new_session=True)
                    state.update(active_trial=name,active_pid=child.pid); save(a.output/'process.json',state)
                    while child.poll() is None:
                        value=subprocess.check_output(['nvidia-smi','-i',str(a.gpu),'--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True)
                        peak_gpu=max(peak_gpu,int(value.strip()))
                        status=pathlib.Path('/proc')/str(child.pid)/'status'
                        if status.exists():
                            for line in status.read_text().splitlines():
                                if line.startswith('VmRSS:'): peak_rss=max(peak_rss,int(line.split()[1]))
                        time.sleep(1)
                receipt={'command':command,'pid':child.pid,'exit_code':child.returncode,'wall_sec':time.perf_counter()-started,
                    'sampled_total_GPU_peak_MiB':peak_gpu,'sampled_main_RSS_peak_KiB':peak_rss}
                save(out/'process.json',receipt); assert child.returncode==0,name
                run=read(out/'run_status.json')
                assert run['status']=='ok' and run['totals']['frames']==6000 and len(run['videos'])==8
                assert all(v['status']=='ok' and v['frames']==750 and not v.get('cpu_fallback') for v in run['videos'])
                assert run['validation']['n_errors']==run['validation']['n_warnings']==0
                assert run['solution_info']['backend'].startswith('tensorrt')
                if label=='D1_L2': assert run['solution_info']['embedding_providers'][0]=='CUDAExecutionProvider'
                engine={str(p.relative_to(out/'trt_cache')):sha(p) for p in (out/'trt_cache').rglob('*.engine')}
                source_engine={str(p.relative_to(a.output/('engine_'+cache))):sha(p) for p in (a.output/('engine_'+cache)).rglob('*.engine')}
                assert engine==source_engine and engine and run['timing']['engine_build_sec']==0
                trials[name]={'prediction_sha256':sha(out/'predictions.jsonl'),'engine_hashes':engine,
                    'performance':run['performance'],'timing':run['timing'],'resources':receipt,'output_size_gb':run['output_size_gb']}
                state.update(completed=state['completed']+1,active_trial=None,active_pid=None)
                save(a.output/'trials_before_GT.json',trials); save(a.output/'process.json',state)
                print('Prediction complete',name,run['performance']['infer_fps'],'FPS',flush=True)
        assert state['completed']==6 and all(sha(pathlib.Path(p))==digest for p,digest in frozen.items())
        for label,_,_ in variants: assert trials[label+'_1']['prediction_sha256']==trials[label+'_2']['prediction_sha256']
        save(a.output/'predictions_sealed_before_GT.json',{'at':now(),'trials':trials,'all_6_complete':True,
            'GT_content_parsed':False,'runtime_and_inputs_unchanged':True})
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
        m.check_adapter(clear,identity); truth=m.group(m.rows(a.input/'gt.jsonl')); summary={}
        for label,_,_ in variants:
            predictions=m.group(m.rows(a.output/(label+'_1')/'predictions.jsonl')); cr={}; ir={}
            for v in manifest['videos']:
                vid=v['video_id']; data=m.data_for(truth[vid],predictions[vid],v['n_frames'])
                cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
            games={}
            for game in sorted({v['game'] for v in manifest['videos']}):
                ids=[v['video_id'] for v in manifest['videos'] if v['game']==game]
                games[game]={'CLEAR':clear.combine_sequences({vid:cr[vid] for vid in ids}),
                             'Identity':identity.combine_sequences({vid:ir[vid] for vid in ids})}
            summary[label]={'CLEAR':clear.combine_sequences(cr),'Identity':identity.combine_sequences(ir),'games':games,
                'videos':{vid:{'CLEAR':cr[vid],'Identity':ir[vid]} for vid in cr},
                'trials':{str(i):trials[f'{label}_{i}'] for i in [1,2]}}
        save(a.output/'comparison.json',summary)
        candidate,baseline=summary['D1_L2'],summary['B0']
        checks={'IDF1_ge_60':candidate['Identity']['IDF1']>=.6,'MOTA_ge_60':candidate['CLEAR']['MOTA']>=.6,
            'FN_lt_B0':candidate['CLEAR']['CLR_FN']<baseline['CLEAR']['CLR_FN'],
            'FP_lt_B0':candidate['CLEAR']['CLR_FP']<baseline['CLEAR']['CLR_FP'],
            'IDSW_lt_B0':candidate['CLEAR']['IDSW']<baseline['CLEAR']['IDSW'],
            'both_GPU_full_FPS_ge_50':all(trials[f'D1_L2_{i}']['performance']['infer_fps']>=50 for i in [1,2]),
            'no_game_IDF1_or_MOTA_regression_over_5pp':all(candidate['games'][g][metric][key]>=baseline['games'][g][metric][key]-.05
                for g in candidate['games'] for metric,key in [('Identity','IDF1'),('CLEAR','MOTA')])}
        # TrackEval uses numpy.bool_; keep JSON receipts portable without altering scores.
        checks={key:bool(value) for key,value in checks.items()}
        save(a.output/'verification.json',{'acceptance_checks':checks,'all_checks_passed':all(checks.values()),
            'same_variant_repeat_predictions_exact':True,'D1_variants_same_engine':True,'all_predictions_before_GT_parse':True,
            'full_model_inference_frames':36000,'holdout_used':True,'not_official_hidden_score':True})
        state.update(status='completed',exit_code=0)
    except BaseException as error:
        if child is not None and child.poll() is None:
            os.killpg(child.pid,signal.SIGTERM)
            try: child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid,signal.SIGKILL); child.wait()
            state['owned_child_stopped_after_failure']=child.pid
        state.update(status='failed',exit_code=1,error=repr(error)); raise
    finally:
        state['finished_at']=now(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','output','trackeval','engine-source']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    p.add_argument('--gpu',type=int,default=1)
    main(p.parse_args())
