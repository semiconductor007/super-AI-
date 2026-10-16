"""Sparse image features for saved training-side tracklets; no GT labels are opened."""
import argparse,collections,datetime,hashlib,json,os,pathlib,sys,time
import av,cv2,numpy as np

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(x,ensure_ascii=False,indent=2),encoding='utf-8')

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); cv2.setNumThreads(1); sys.path.insert(0,str(a.task_root.resolve()))
    state={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',state); started=time.perf_counter()
    try:
        manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))
        assert manifest['name']=='basketball-train-calibration-tracking' and len(manifest['videos'])==12
        from participant.bb_reid_v1.embedder import Embedder
        model=Embedder(a.model,threads=4); grouped=collections.defaultdict(lambda:collections.defaultdict(list))
        for line in a.predictions.read_text(encoding='utf-8').splitlines():
            row=json.loads(line); grouped[row['video_id']][row['track_id']].append(row)
        frozen={str(p):sha(p) for p in [a.predictions,a.model,a.input/'manifest.json',pathlib.Path(__file__)]}
        save(a.output/'protocol.json',{'hashes':frozen,'dataset':manifest['name'],'GT_opened':False,'holdout_used':False,
            'features_per_tracklet_max':5,'sampling':'uniform row-index samples; no labels or scores used',
            'source':'saved A tracklets on original6 train-side cal games; not independent validation'})
        tracks=[]; features=[]; selections=[]; decoded=0
        for video in manifest['videos']:
            vid=video['video_id']; wanted=collections.defaultdict(list)
            for tid,rows in sorted(grouped[vid].items()):
                rows.sort(key=lambda r:r['frame_id']); index=len(tracks)
                tracks.append({'video_id':vid,'track_id':tid,'start':rows[0]['frame_id'],'end':rows[-1]['frame_id'],
                    'length':len(rows),'start_bbox':rows[0]['bbox'],'end_bbox':rows[-1]['bbox'],'samples':[]})
                chosen=np.unique(np.linspace(0,len(rows)-1,min(5,len(rows))).round().astype(int))
                for i in chosen: wanted[rows[i]['frame_id']].append((index,rows[i]['bbox']))
            count=0
            with av.open(str((a.input/video['path']).resolve())) as source:
                for frame_id,frame in enumerate(source.decode(video=0)):
                    if frame_id in wanted:
                        requested=wanted[frame_id]; boxes=np.asarray([box+[1.] for _,box in requested],np.float32)
                        values=model.extract(frame.to_ndarray(format='rgb24'),boxes)
                        for (index,box),feature in zip(requested,values):
                            tracks[index]['samples'].append(len(features)); features.append(feature)
                            selections.append({'video_id':vid,'frame_id':frame_id,'track_index':index,'bbox':box})
                    count+=1
            assert count==video['n_frames']; decoded+=count
            print('sparse features',vid,'tracks',len(tracks),'samples',len(features),flush=True)
        assert decoded==9000
        np.savez_compressed(a.output/'features.npz',features=np.asarray(features,np.float32))
        save(a.output/'tracklets.json',tracks); save(a.output/'samples.json',selections)
        assert all(sha(pathlib.Path(p))==digest for p,digest in frozen.items())
        save(a.output/'verification.json',{'decoded_frames':decoded,'tracks':len(tracks),'samples':len(features),
            'feature_shape':[len(features),512],'GT_opened':False,'elapsed_sec':time.perf_counter()-started,
            'files':{p.name:sha(p) for p in [a.output/'features.npz',a.output/'tracklets.json',a.output/'samples.json']}})
        state['exit_code']=0
    except BaseException: state['exit_code']=1; raise
    finally:
        state['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','predictions','model','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
