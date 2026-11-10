"""Label-free, time-directed mutual appearance links; no boxes are added or removed."""
import numpy as np

def candidate_matrix(tracklets,features,config):
    means=[]
    for row in tracklets:
        values=np.asarray(features[row['samples']],np.float32)
        value=values.mean(0) if len(values) else np.zeros(features.shape[1],np.float32)
        means.append(value/max(float(np.linalg.norm(value)),1e-12))
    means=np.asarray(means,np.float32).reshape(len(tracklets),features.shape[1])
    starts=np.asarray([r['start'] for r in tracklets]); ends=np.asarray([r['end'] for r in tracklets])
    lengths=np.asarray([r['length'] for r in tracklets]); videos=np.asarray([r['video_id'] for r in tracklets])
    gaps=starts[None,:]-ends[:,None]
    usable=(lengths>=config['min_tracklet_length'])&(np.linalg.norm(means,axis=1)>.5)
    valid=(gaps>0)&(gaps<=config['max_gap_frames'])&(videos[:,None]==videos[None,:])&usable[:,None]&usable[None,:]
    scores=means@means.T
    return np.where(valid,scores,-2.),valid,gaps

def link_tracklets(tracklets,features,config):
    count=len(tracklets); parents=list(range(count)); selected=[]
    if count<2: return list(range(count)),selected
    scores,valid,gaps=candidate_matrix(tracklets,features,config)
    outgoing=scores.argmax(1); incoming=scores.argmax(0)
    sorted_rows=np.sort(scores,axis=1); sorted_cols=np.sort(scores,axis=0)
    def root(index):
        while parents[index]!=index:
            parents[index]=parents[parents[index]]; index=parents[index]
        return index
    for left in sorted(range(count),key=lambda i:(tracklets[i]['start'],i)):
        right=int(outgoing[left])
        if not valid[left,right] or incoming[right]!=left: continue
        similarity=float(scores[left,right]); row_margin=similarity-float(sorted_rows[left,-2]); col_margin=similarity-float(sorted_cols[-2,right])
        if similarity<config['minimum_cosine'] or min(row_margin,col_margin)<config['minimum_margin']: continue
        assert tracklets[left]['end']<tracklets[right]['start']
        parents[root(right)]=root(left)
        selected.append({'from_index':left,'to_index':right,'gap':int(gaps[left,right]),
            'cosine':similarity,'outgoing_margin':row_margin,'incoming_margin':col_margin})
    return [root(i) for i in range(count)],selected
