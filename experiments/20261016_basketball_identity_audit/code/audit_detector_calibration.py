"""Training-side detector recall decomposition: confidence cutoff vs cap, no MOT/dev fitting."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys, time
import cv2, numpy as np, onnxruntime as ort
from scipy.optimize import linear_sum_assignment

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def overlaps(a,b):
    intersection=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])).prod(2)
    aa=np.maximum(0,a[:,2:]-a[:,:2]).prod(1); bb=np.maximum(0,b[:,2:]-b[:,:2]).prod(1)
    return intersection/np.maximum(aa[:,None]+bb[None,:]-intersection,1e-12)

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.player_detector import PlayerDetector
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',proc)
    try:
        assert sha(a.model)=='e64d60e76524a629adb0d222d03d132bf66c05440bd4251a02869d56dc05b3b4'
        verification=json.loads((a.data/'verification.json').read_text(encoding='utf-8'))
        assert not verification['original_dev_and_holdout_used']
        rows=[json.loads(s) for s in (a.data/'frames.jsonl').read_text(encoding='utf-8').splitlines()]
        rows=[r for r in rows if r['subset']=='val']; assert len(rows)==277 and sum(r['boxes'] for r in rows)==2522
        assert len({r['game'] for r in rows})==6
        options=ort.SessionOptions(); options.intra_op_num_threads=4
        session=ort.InferenceSession(str(a.model),sess_options=options,providers=['CPUExecutionProvider'])
        infer=lambda x:session.run(None,{session.get_inputs()[0].name:x})[0]
        variants={'official35_cap12':(.35,12),'low10_cap12':(.1,12),'low01_cap100':(.01,100)}
        decoders={n:PlayerDetector(infer,classes=[0],conf_th=conf,top_k=cap) for n,(conf,cap) in variants.items()}
        preprocessor=decoders['official35_cap12']; summary={n:collections.Counter() for n in variants}; detail=[]
        start=time.perf_counter()
        with (a.output/'detections.jsonl').open('x',encoding='utf-8') as cache:
            for i,r in enumerate(rows):
                image_path=pathlib.Path(r['image']); label_path=pathlib.Path(r['label'])
                assert sha(image_path)==r['image_sha256'] and sha(label_path)==r['label_sha256']
                bgr=cv2.imread(str(image_path)); assert bgr is not None
                image=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB); h,w=image.shape[:2]
                labels=np.asarray([[float(x) for x in line.split()] for line in label_path.read_text().splitlines()])
                assert labels.shape==(r['boxes'],5) and np.all(labels[:,0]==0)
                centers=labels[:,1:3]*[w,h]; sizes=labels[:,3:]*[w,h]
                truth=np.concatenate([centers-sizes/2,centers+sizes/2],axis=1)
                value,(scale,ox,oy)=preprocessor._letterbox(image); raw=infer(value)
                result={}; matches={}
                for name,decoder in decoders.items():
                    det=decoder._decode(raw,scale,ox,oy,h,w); matched=set()
                    if len(det):
                        iou=overlaps(truth,det[:,:4]); weight=(iou>=.5).astype(float)+iou/(min(iou.shape)+1)
                        gi,pi=linear_sum_assignment(-weight); matched={int(g) for g,p in zip(gi,pi) if iou[g,p]>=.5}
                    hits=len(matched); summary[name].update(GT=len(truth),TP=hits,FN=len(truth)-hits,FP=len(det)-hits,frames=1)
                    result[name]={'detections':len(det),'TP':hits,'FN':len(truth)-hits,'FP':len(det)-hits}; matches[name]=matched
                    if name=='low01_cap100': cache.write(json.dumps({'video_id':r['video_id'],'frame_id':r['frame_id'],'image':r['image'],'detections':det.tolist()},ensure_ascii=False)+'\n')
                result['low10_vs_official']={'regained_GT_indices':sorted(matches['low10_cap12']-matches['official35_cap12']),
                    'lost_GT_indices':sorted(matches['official35_cap12']-matches['low10_cap12'])}
                detail.append({'video_id':r['video_id'],'frame_id':r['frame_id'],'game':r['game'],'results':result})
                if i%50==0: print('calibration detector',i,'/',len(rows),round(time.perf_counter()-start,1),'sec',flush=True)
        plain={n:{**dict(s),'recall':s['TP']/s['GT'],'precision':s['TP']/(s['TP']+s['FP'])} for n,s in summary.items()}
        save(a.output/'summary.json',{'variants':plain,'scope':'277 nonempty frames from original6 train-side calibration games, no empty scene score, no dev/holdout',
            'not_MOT_or_official_score':True,'our_training':0,'elapsed_actual_inference_and_analysis_sec':time.perf_counter()-start,
            'model_sha256':sha(a.model),'script_sha256':sha(pathlib.Path(__file__)),'data_frames_sha256':sha(a.data/'frames.jsonl'),
            'source_decode_unchanged':True,'confidence_and_cap_protocol':variants})
        save(a.output/'frames.json',detail); proc['exit_code']=0
        print(json.dumps(plain,ensure_ascii=False,indent=2),flush=True)
    except BaseException:
        proc['exit_code']=1; raise
    finally:
        proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for n in ['task-root','model','data','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    main(p.parse_args())
