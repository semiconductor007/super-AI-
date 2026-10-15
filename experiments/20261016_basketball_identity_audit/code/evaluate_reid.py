"""Train-side retrieval/pair diagnostics of frozen ReID, no dev/holdout threshold choice."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys,time
import cv2,numpy as np,onnxruntime as ort
from PIL import Image

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        export=json.loads(a.model.with_name('export_report.json').read_text(encoding='utf-8')); assert export['onnx_sha256']==sha(a.model)
        assert not export['dev_or_holdout_accessed']
        data=json.loads((a.data/'verification.json').read_text(encoding='utf-8')); assert not data['dev_or_holdout_used']
        rows=[json.loads(s) for s in (a.data/'crops.jsonl').read_text(encoding='utf-8').splitlines()]
        rows=[r for r in rows if r['subset']=='val']; options=ort.SessionOptions(); options.intra_op_num_threads=4
        options.add_session_config_entry('session.set_denormal_as_zero','1')
        session=ort.InferenceSession(str(a.model),sess_options=options,providers=['CPUExecutionProvider']); features=[]; start=time.perf_counter()
        mean=np.asarray([.485,.456,.406],np.float32).reshape(1,3,1,1); std=np.asarray([.229,.224,.225],np.float32).reshape(1,3,1,1)
        for first in range(0,len(rows),32):
            chunk=rows[first:first+32]; images=[]
            for r in chunk:
                assert sha(pathlib.Path(r['crop']))==r['sha256']
                images.append(np.asarray(Image.open(r['crop']).convert('RGB'),np.float32).transpose(2,0,1)/255.)
            value=session.run(None,{'images':(np.asarray(images)-mean)/std})[0]; value/=np.maximum(np.linalg.norm(value,axis=1,keepdims=True),1e-12)
            features.extend(value)
        features=np.asarray(features,np.float32); bypath={r['crop']:i for i,r in enumerate(rows)}
        query=json.loads((a.data/'calibration_queries.json').read_text(encoding='utf-8')); results=[]
        positive=[]; negative=[]; same_video_pairs=0
        for q in query:
            qi=bypath[q['query']]; gi=[bypath[p] for p in q['gallery']]; sim=features[gi]@features[qi]
            same=np.asarray(q['gallery_track_ids'])==q['track_id']; order=np.argsort(-sim,kind='stable')
            correct=same[order]; precision=np.cumsum(correct)/(np.arange(len(correct))+1)
            results.append({'video_id':q['video_id'],'track_id':q['track_id'],'rank1':bool(correct[0]),'AP':float((precision*correct).sum()/correct.sum()),
                'hardest_positive_similarity':float(sim[same].min()),'hardest_negative_similarity':float(sim[~same].max()) if (~same).any() else None})
            positive.extend(sim[same].tolist()); negative.extend(sim[~same].tolist()); same_video_pairs+=len(sim)
        assert results and positive and negative
        report={'model_sha256':sha(a.model),'source_dataset':export['source_training_dataset'],
            'our_training_runs':export['our_training_runs'],'export_report_sha256':sha(a.model.with_name('export_report.json')),
            'scope':'original6 train-side calibration games only, no dev/holdout; queries at least90frames from gallery; samevideo negatives',
            'rows':len(rows),'queries':len(results),'rank1':float(np.mean([r['rank1'] for r in results])),
            'mAP':float(np.mean([r['AP'] for r in results])),'pair_count':same_video_pairs,
            'positive_cosine_quantiles':np.quantile(positive,[0,.01,.05,.1,.5,.9,1]).tolist(),
            'negative_cosine_quantiles':np.quantile(negative,[0,.5,.9,.95,.99,1]).tolist(),
            'runtime_features_cpu_sec':time.perf_counter()-start,'not_full_tracking_speed':True,
            'per_video':{vid:{'queries':sum(r['video_id']==vid for r in results),'rank1':float(np.mean([r['rank1'] for r in results if r['video_id']==vid]))} for vid in sorted({r['video_id'] for r in results})}}
        save(a.output/'retrieval_report.json',report); save(a.output/'queries.json',results)
        np.savez_compressed(a.output/'calibration_embeddings.npz',features=features)
        save(a.output/'crop_paths.json',[r['crop'] for r in rows]); print(json.dumps(report,ensure_ascii=False,indent=2),flush=True); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['model','data','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
