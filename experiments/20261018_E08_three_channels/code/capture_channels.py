"""Actual frozen BallDetector/ONNX forwards; retain all three unmodified heatmaps."""
import argparse,datetime,hashlib,importlib.util,json,os,pathlib,sys,time
import av,cv2,numpy as np,onnxruntime as ort


def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()
def save(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);state={'pid':os.getpid(),'status':'running','started_at':now(),'command':[sys.executable,*sys.argv],'videos_completed':0}
    save(a.output/'process.json',state)
    try:
        manifest=json.loads(a.manifest.read_text(encoding='utf-8'));weight=pathlib.Path(manifest['weight'])
        assert sha(weight)==manifest['weight_sha256']
        spec=importlib.util.spec_from_file_location('frozen_ball_detector',a.detector);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        assert module.OUT_CHANNEL==1 and module.SCORE_TH==.7
        cv2.setNumThreads(1);options=ort.SessionOptions();options.intra_op_num_threads=4
        session=ort.InferenceSession(str(weight),sess_options=options,providers=['CPUExecutionProvider']);name=session.get_inputs()[0].name
        protocol={'at':now(),'manifest_sha256':sha(a.manifest),'detector_sha256':sha(a.detector),'script_sha256':sha(pathlib.Path(__file__)),
            'weight_sha256':sha(weight),'ORT':ort.__version__,'providers':session.get_providers(),'threads':4,
            'model_forwards_per_input_frame':1,'stored_heatmaps':'Raw float32 model output; no quantization; NPY memory maps',
            'no_GT_read_by_capture':True,'training':0,'public_used':False,'full_system_FPS_measured':False}
        save(a.output/'protocol.json',protocol);timings=[]
        for video in manifest['videos']:
            vid=video['video_id'];vp=pathlib.Path(video['video']);assert sha(vp)==video['video_sha256']
            out=a.output/vid;out.mkdir();n=video['num_frames'];heat=np.lib.format.open_memmap(out/'heatmaps.npy',mode='w+',dtype=np.float32,shape=(n,3,288,512))
            detections=np.full((n,3,5),np.nan,np.float64);pts=[];reference=[];latest={};seconds=0.;start=time.perf_counter()
            def infer(x):
                nonlocal seconds
                t=time.perf_counter();y=session.run(None,{name:x})[0];seconds+=time.perf_counter()-t
                assert y.shape==(1,3,288,512) and y.dtype==np.float32 and np.isfinite(y).all()
                latest['heat']=y[0];return y
            detector=module.BallDetector(infer,weight)
            count=0
            with av.open(str(vp)) as container:
                stream=container.streams.video[0]
                for f,frame in enumerate(container.decode(stream)):
                    assert f<n;rgb=frame.to_ndarray(format='rgb24');assert rgb.shape[:2]==(video['metadata']['height'],video['metadata']['width'])
                    result=detector.detect(rgb,rgb.shape[1],rgb.shape[0]);y=latest['heat'];heat[f]=y
                    for channel in range(3):
                        q=y[channel];mask=q>.7
                        if mask.any():
                            yy,xx=np.nonzero(mask);w=q[yy,xx].astype(np.float64);detections[f,channel]=[(xx*w).sum()/w.sum(),(yy*w).sum()/w.sum(),q[mask].max(),mask.sum(),q.max()]
                        else:detections[f,channel,4]=q.max()
                    if result is not None:
                        np.testing.assert_equal([result['x'],result['y'],result['conf']],
                            [detections[f,1,0]*rgb.shape[1]/512,detections[f,1,1]*rgb.shape[0]/288,detections[f,1,2]])
                    pts.append({'frame_id':f,'pts':frame.pts,'time_base':str(frame.time_base),'seconds':float(frame.pts*frame.time_base) if frame.pts is not None else None})
                    reference.append(result);count+=1
            assert count==n;heat.flush();del heat
            np.save(out/'decoded_channels.npy',detections);save(out/'original_ch1.json',reference);save(out/'frame_times.json',pts)
            row={'video_id':vid,'frames':count,'model_forwards':count,'model_forward_sec':seconds,'capture_wall_sec':time.perf_counter()-start,
                 'raw_heat_sha256':sha(out/'heatmaps.npy'),'raw_heat_bytes':(out/'heatmaps.npy').stat().st_size,'decoded_sha256':sha(out/'decoded_channels.npy'),
                 'exact_ch1_decoder_parity':True,'PTS_strictly_increasing':all(pts[i]['seconds']>pts[i-1]['seconds'] for i in range(1,n))}
            assert row['PTS_strictly_increasing'];save(out/'capture_receipt.json',row);timings.append(row)
            state['videos_completed']+=1;save(a.output/'process.json',state);print('Captured',vid,count,'frames',round(seconds,2),'model seconds',flush=True)
        save(a.output/'summary.json',{'videos':timings,'total_frames':sum(x['frames'] for x in timings),'full_system_FPS_measured':False})
        assert sha(a.detector)==protocol['detector_sha256'] and sha(weight)==protocol['weight_sha256']
        state.update(status='completed',exit_code=0)
    except BaseException as error:
        state.update(status='failed',exit_code=1,error=repr(error));raise
    finally:
        state['finished_at']=now();save(a.output/'process.json',state)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['manifest','detector','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
