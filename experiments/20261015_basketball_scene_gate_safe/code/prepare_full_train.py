"""Densify fit games only; reuse old calibration features. No dev/holdout access."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys
import av, cv2, numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')
def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    from participant.bb_scene_gate_v1.features import extract
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['name']=='basketball-internal-train' and len(manifest['videos'])==48
        oldrows=[json.loads(s) for s in (a.original/'rows.jsonl').read_text(encoding='utf-8').splitlines()]
        oldX=np.load(a.original/'features.npz')['X']; index={(r['video_id'],r['frame_id']):i for i,r in enumerate(oldrows)}
        labels=collections.Counter()
        for s in (a.input/'gt.jsonl').read_text(encoding='utf-8').splitlines():
            r=json.loads(s); labels[r['video_id'],r['frame_id']]+=1
        split=json.loads((a.original/'train_protocol.json').read_text(encoding='utf-8'))
        X=[]; rows=[]; checks=[]; compared=0
        for v in manifest['videos']:
            vid=v['video_id']; cal=v['game'] in split['calibration_games']; n=0
            def add(f,feature):
                nonlocal compared
                i=index.get((vid,f))
                if i is not None:
                    assert np.array_equal(oldX[i],feature),(vid,f)
                    assert oldrows[i]['GT_boxes']==labels[vid,f]; compared+=1
                X.append(feature); rows.append({'video_id':vid,'game':v['game'],'frame_id':f,'GT_boxes':labels[vid,f],
                    'label':int(labels[vid,f]>0),'subset':'calibration' if cal else 'fit'})
            if cal:
                for f in range(v['n_frames']): add(f,oldX[index[vid,f]])
                n=v['n_frames']
            else:
                with av.open(str((a.input/v['path']).resolve())) as video:
                    for f,frame in enumerate(video.decode(video=0)):
                        add(f,extract(frame.to_ndarray(format='rgb24'))); n+=1
            assert n==v['n_frames']; checks.append({'video_id':vid,'frames':n,'source':'reuse_original_all_frames' if cal else 'fresh_full_decode'})
            print('full train',len(checks),'/48',vid,flush=True)
        assert len(rows)==36000 and compared==len(oldrows)==14400
        np.savez_compressed(a.output/'features.npz',X=np.asarray(X,np.float32))
        with (a.output/'rows.jsonl').open('x',encoding='utf-8') as f:
            for r in rows: f.write(json.dumps(r,ensure_ascii=False)+'\n')
        save(a.output/'verification.json',{'frames':len(rows),'original_samples_identical':compared,'videos':checks,
            'dev_accessed':False,'holdout_accessed':False,'input_hashes':{str(p):sha(p) for p in [a.input/'manifest.json',a.input/'gt.jsonl',a.original/'features.npz',a.original/'rows.jsonl',pathlib.Path(__file__)]}})
        proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['task-root','input','original','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
