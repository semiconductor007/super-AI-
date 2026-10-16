"""Original detector/A full continuous calibration; save reusable raw and filtered caches."""
import argparse,datetime,hashlib,json,os,pathlib,subprocess,sys,time
import av,cv2,numpy as np,onnxruntime as ort
import standard_metrics as m

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
    calibration=manifest['name']=='basketball-train-calibration-tracking'
    assert (calibration and len(manifest['videos'])==12) or (manifest['name']=='basketball-internal-dev' and len(manifest['videos'])==9)
    frames=sum(v['n_frames'] for v in manifest['videos']); assert frames==(9000 if calibration else 6750)
    from core.types import VideoMeta,RunContext
    from validate import validate_predictions
    from participant.bb_low_recovery_v1.solution import Solution
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        weight=a.model if a.model is not None else a.task_root/'participant/weights/player.onnx'
        if a.model is None: assert sha(weight)=='e64d60e76524a629adb0d222d03d132bf66c05440bd4251a02869d56dc05b3b4'
        else:
            exported=json.loads(weight.with_name('export_report.json').read_text(encoding='utf-8'))
            assert exported['completed_epochs']==20 and not exported['dev_or_holdout_accessed']
            assert sha(weight)==exported['onnx_sha256'] and exported['class_count']==80
        sources=[pathlib.Path(__file__),a.input/'manifest.json',a.input/'gt.jsonl',weight,
            a.task_root/'participant/solution.py',a.task_root/'participant/player_detector.py',
            a.task_root/'participant/configs/bb_low_recovery_v1.json']
        if a.model is not None: sources.append(weight.with_name('export_report.json'))
        for name in ['bb_low_recovery_v1','bb_tracker_ablation_v1','bb_bytetrack_v1']:
            sources.extend((a.task_root/'participant'/name).glob('*.py'))
        hashes={str(p.resolve()):sha(p) for p in sources}
        prefix=[]; previous_raw=None; recovery=None
        if a.resume is not None:
            from participant.player_detector import PlayerDetector
            old=json.loads((a.resume/'protocol.json').read_text(encoding='utf-8'))
            old_weight=old.get('model_sha256',old['hashes'].get(str((a.task_root/'participant/weights/player.onnx').resolve())))
            assert old_weight==sha(weight),'Do not mix detector weights in a resumed cache'
            for path,expected in old['hashes'].items():
                checked=a.old_source if pathlib.Path(path).name==pathlib.Path(__file__).name else pathlib.Path(path)
                assert checked is not None and sha(checked)==expected,('Previous input/source changed',path)
            previous_raw=np.load(a.resume/'raw_outputs.npy',mmap_mode='r')
            assert previous_raw.shape==(frames,300,6) and previous_raw.dtype==np.float32
            decoder=PlayerDetector(lambda x:None,classes=[0],layout='e2e')
            keys=[(v['video_id'],f) for v in manifest['videos'] for f in range(v['n_frames'])]
            lines=(a.resume/'detections.jsonl').read_text(encoding='utf-8').splitlines()
            for i,line in enumerate(lines):
                try: r=json.loads(line)
                except json.JSONDecodeError:
                    assert i==len(lines)-1; break
                assert (r['video_id'],r['frame_id'])==keys[i]
                value=np.asarray(previous_raw[i]); assert np.isfinite(value).all()
                if not value[:,:4].any(): break
                scale=min(960/r['width'],960/r['height']); ox=(960-round(r['width']*scale))//2; oy=(960-round(r['height']*scale))//2
                decoded=decoder._decode(value[None],scale,ox,oy,r['height'],r['width'])
                cached=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5)
                assert np.array_equal(decoded,cached),('Raw/filtered cache differs',i)
                prefix.append(r)
            recovery={'previous_run':str(a.resume.resolve()),'reused_frames':len(prefix),
                'raw_and_filtered_prefix_exact':True,'previous_raw_sha256':sha(a.resume/'raw_outputs.npy'),
                'previous_filtered_sha256':sha(a.resume/'detections.jsonl'),'previous_source_snapshot':str(a.old_source)}
            print('Validated reusable raw/filtered prefix',len(prefix),'frames',flush=True)
        save(a.output/'protocol.json',{'hashes':hashes,'base_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.task_root,text=True).strip(),
            'scope':'Original6 train-side calibration games, not independent validation' if calibration else 'Fixed9 development regression, no holdout',
            'model':str(weight),'model_sha256':sha(weight),'decode':'unchanged .35/cap12','tracker':'fixed A',
            'training':0,'GT_at_inference':False,'recovery':recovery})
        original_session=ort.InferenceSession
        def session(*args,**kwargs):
            options=ort.SessionOptions(); options.intra_op_num_threads=4; kwargs['sess_options']=options
            return original_session(*args,**kwargs)
        ort.InferenceSession=session
        sol=Solution(); context=RunContext(str(a.input),str(a.output),'cpu')
        if a.model is None: sol.prepare(context)
        else:
            from participant.player_detector import PlayerDetector
            options=ort.SessionOptions(); options.intra_op_num_threads=4
            model_session=original_session(str(weight),sess_options=options,providers=['CPUExecutionProvider'])
            assert model_session.get_inputs()[0].shape==[1,3,960,960]
            infer_new=lambda x:model_session.run(None,{model_session.get_inputs()[0].name:x})[0]
            sol.config=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8'))
            sol.det=PlayerDetector(infer_new,classes=[0],layout='e2e'); sol.det.detect(np.zeros((720,1280,3),np.uint8))
            context.info['backend']='onnxruntime_cpu'
        assert context.info['backend']=='onnxruntime_cpu'
        raw=np.lib.format.open_memmap(a.output/'raw_outputs.npy',mode='w+',dtype=np.float32,shape=(frames,300,6))
        infer=sol.det._infer; detect=sol.det.detect; index=0; calls=0; current={}
        def observe_infer(value):
            nonlocal calls
            result=np.asarray(infer(value)); assert result.shape==(1,300,6)
            raw[index]=result[0]; calls+=1; return result
        sol.det._infer=observe_infer
        predictions=a.output/'predictions.jsonl'; checks=[]; t=time.perf_counter()
        with predictions.open('x',encoding='utf-8') as out,(a.output/'detections.jsonl').open('x',encoding='utf-8') as cache:
            def observe_detect(image):
                if index<len(prefix):
                    r=prefix[index]; result=np.asarray(r['detections'],dtype=r['dtype']).reshape(-1,5)
                    raw[index]=previous_raw[index]
                else: result=detect(image)
                cache.write(json.dumps({**current,'height':image.shape[0],'width':image.shape[1],
                    'dtype':str(result.dtype),'detections':result.tolist()},ensure_ascii=False)+'\n')
                return result
            sol.det.detect=observe_detect
            for v in manifest['videos']:
                sol.reset(VideoMeta.from_entry(v)); count=0; start=time.perf_counter()
                with av.open(str((a.input/v['path']).resolve())) as video:
                    for fid,frame in enumerate(video.decode(video=0)):
                        current={'video_id':v['video_id'],'frame_id':fid}; before=calls
                        tracks=sol.process_frame(frame.to_ndarray(format='rgb24'),{'frame_id':fid})
                        assert calls==before+int(index>=len(prefix))
                        for track in tracks: out.write(json.dumps({'video_id':v['video_id'],**track.to_dict()},ensure_ascii=False)+'\n')
                        index+=1; count+=1
                        if count%250==0: save(a.output/'progress.json',{'frames':index,'actual_inference_calls':calls,
                            'reused_prefix_frames':min(index,len(prefix)),'current':current,'at':datetime.datetime.now().astimezone().isoformat()})
                assert count==v['n_frames'] and not sol.finish_video(VideoMeta.from_entry(v))
                out.flush(); cache.flush(); raw.flush()
                checks.append({'video_id':v['video_id'],'frames':count,'instrumented_full_CPU_sec':time.perf_counter()-start})
                print('collect',len(checks),'/',len(manifest['videos']),v['video_id'],count,'frames',flush=True)
        raw.flush(); del raw; assert index==frames and calls+len(prefix)==frames
        validation=validate_predictions(predictions,[VideoMeta.from_entry(v) for v in manifest['videos']]); assert validation['n_errors']==validation['n_warnings']==0
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
        m.check_adapter(clear,identity); truth=m.group(m.rows(a.input/'gt.jsonl')); pred=m.group(m.rows(predictions)); cr={}; ir={}
        for v in manifest['videos']:
            vid=v['video_id']; data=m.data_for(truth[vid],pred[vid],v['n_frames']); cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
        save(a.output/'metrics.json',{'CLEAR':clear.combine_sequences(cr),'Identity':identity.combine_sequences(ir),
            'videos':{vid:{'CLEAR':cr[vid],'Identity':ir[vid]} for vid in cr},'scope':('train-side calibration' if calibration else 'development regression')+', standard metrics not platform score'})
        assert all(sha(pathlib.Path(p))==h for p,h in hashes.items())
        save(a.output/'verification.json',{'frames':index,'inference_calls':calls,'reused_prefix_frames':len(prefix),'schema':validation,'video_checks':checks,
            'instrumented_full_CPU_elapsed_sec':time.perf_counter()-t,'not_target_GPU_speed':True,'holdout_accessed':False,
            'timing_scope':'cached prefix replay plus remaining inference' if prefix else 'all-frame CPU model inference with logging',
            'cache_SHA':{p.name:sha(p) for p in [a.output/'detections.jsonl',a.output/'raw_outputs.npy',predictions]},'frozen_source_changed':False})
        proc['exit_code']=0
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['task-root','input','output','trackeval']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    p.add_argument('--resume',type=pathlib.Path); p.add_argument('--old-source',type=pathlib.Path)
    p.add_argument('--model',type=pathlib.Path)
    main(p.parse_args())
