"""ByteTrack's used association operations, adapted to NumPy/SciPy.

Derived from FoundationVision/ByteTrack (MIT), pinned in upstream_source.json.
No appearance/ReID operations are used by this tracking-only candidate.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def linear_assignment(cost_matrix, thresh):
    """LAP with unmatched cost thresh/2 for each unmatched row and column.

    Assigning a full rectangle then dropping large costs is not equivalent:
    it can lose a valid match. Dummy rows/columns model unmatched choices.
    Ties can differ from lapjv; the optimal objective and gate are identical.
    """
    cost=np.asarray(cost_matrix,dtype=np.float64)
    n,m=cost.shape
    if not n or not m:
        return np.empty((0,2),dtype=int),tuple(range(n)),tuple(range(m))
    augmented=np.full((n+m,n+m),float(thresh)/2,dtype=np.float64)
    augmented[:n,:m]=cost
    augmented[n:,m:]=0.0
    rows,cols=linear_sum_assignment(augmented)
    pairs=[(r,c) for r,c in zip(rows,cols) if r<n and c<m and cost[r,c]<=thresh]
    matches=np.asarray(pairs,dtype=int).reshape(-1,2)
    used_a={r for r,c in pairs}; used_b={c for r,c in pairs}
    return matches,tuple(i for i in range(n) if i not in used_a),tuple(j for j in range(m) if j not in used_b)


def ious(atlbrs,btlbrs):
    """Preserve cython_bbox's inclusive +1 pixel convention on valid boxes."""
    a=np.asarray(atlbrs,dtype=np.float64).reshape(-1,4)
    b=np.asarray(btlbrs,dtype=np.float64).reshape(-1,4)
    wh=np.maximum(0,np.minimum(a[:,None,2:],b[None,:,2:])-np.maximum(a[:,None,:2],b[None,:,:2])+1)
    inter=wh[:,:,0]*wh[:,:,1]
    aa=np.prod(np.maximum(0,a[:,2:]-a[:,:2]+1),axis=1)
    bb=np.prod(np.maximum(0,b[:,2:]-b[:,:2]+1),axis=1)
    return inter/np.maximum(aa[:,None]+bb[None,:]-inter,1e-12)


def iou_distance(atracks,btracks):
    if ((len(atracks)>0 and isinstance(atracks[0],np.ndarray)) or
            (len(btracks)>0 and isinstance(btracks[0],np.ndarray))):
        a,b=atracks,btracks
    else:
        a=[t.tlbr for t in atracks]; b=[t.tlbr for t in btracks]
    return 1-ious(a,b)


def fuse_score(cost_matrix,detections):
    if cost_matrix.size==0:
        return cost_matrix
    scores=np.asarray([d.score for d in detections])
    return 1-(1-cost_matrix)*scores[None,:]
