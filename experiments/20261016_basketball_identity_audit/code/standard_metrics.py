"""JSONL to standard TrackEval adapter. Not the competition's custom scorer."""
import collections, json, sys
import numpy as np

def setup(trackeval_root):
    sys.path.insert(0,str(trackeval_root))
    # Upstream commit 12c8791 uses the removed dtype alias. Diagnostic only.
    np.int=int
    from trackeval.metrics import CLEAR,Identity
    return CLEAR,Identity

def rows(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]

def group(records):
    grouped=collections.defaultdict(lambda:collections.defaultdict(list))
    for r in records: grouped[r['video_id']][r['frame_id']].append(r)
    return grouped

def similarities(a,b):
    aa=np.asarray([r['bbox'] for r in a],dtype=float).reshape(-1,4)
    bb=np.asarray([r['bbox'] for r in b],dtype=float).reshape(-1,4)
    wh=np.maximum(0,np.minimum(aa[:,None,2:],bb[None,:,2:])-np.maximum(aa[:,None,:2],bb[None,:,:2]))
    overlap=np.prod(wh,axis=2)
    area_a=np.prod(aa[:,2:]-aa[:,:2],axis=1); area_b=np.prod(bb[:,2:]-bb[:,:2],axis=1)
    return overlap/np.maximum(area_a[:,None]+area_b[None,:]-overlap,1e-12)

def data_for(gt,pred,n):
    gids=sorted({r['track_id'] for frame in gt.values() for r in frame})
    pids=sorted({r['track_id'] for frame in pred.values() for r in frame})
    gm={x:i for i,x in enumerate(gids)}; pm={x:i for i,x in enumerate(pids)}
    return {'num_timesteps':n,'num_gt_ids':len(gids),'num_tracker_ids':len(pids),
        'num_gt_dets':sum(len(f) for f in gt.values()),'num_tracker_dets':sum(len(f) for f in pred.values()),
        'gt_ids':[np.asarray([gm[r['track_id']] for r in gt[f]],dtype=int) for f in range(n)],
        'tracker_ids':[np.asarray([pm[r['track_id']] for r in pred[f]],dtype=int) for f in range(n)],
        'similarity_scores':[similarities(gt[f],pred[f]) for f in range(n)]}

def plain(x):
    if isinstance(x,dict): return {k:plain(v) for k,v in x.items()}
    if isinstance(x,(np.integer,np.floating)): return x.item()
    return x

def check_adapter(clear,identity):
    def sample(pred):
        gt=collections.defaultdict(list,{0:[{'track_id':1,'bbox':[0,0,10,10]}],2:[{'track_id':1,'bbox':[0,0,10,10]}]})
        return data_for(gt,collections.defaultdict(list,pred),3)
    perfect={0:[{'track_id':5,'bbox':[0,0,10,10]}],2:[{'track_id':5,'bbox':[0,0,10,10]}]}
    assert clear.eval_sequence(sample(perfect))['MOTA']==1
    assert identity.eval_sequence(sample(perfect))['IDF1']==1
    broken={0:perfect[0],2:[{'track_id':6,'bbox':[0,0,10,10]}]}
    assert clear.eval_sequence(sample(broken))['IDSW']==1
    assert identity.eval_sequence(sample(broken))['IDF1']==.5
    fp={**perfect,1:[{'track_id':7,'bbox':[0,0,10,10]}]}
    assert clear.eval_sequence(sample(fp))['CLR_FP']==1
    assert clear.eval_sequence(sample({}))['CLR_FN']==2
