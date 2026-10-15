"""Known-answer guards plus exact OC-SORT parity against pinned unmodified source."""
import argparse, importlib, json, pathlib, sys, types
import numpy as np

def load_upstream(root):
    from participant.bb_ocsort_v1 import filterpy_helpers as helpers
    # The upstream algorithm is unchanged. Supply its original three helper APIs
    # from the exact extracted FilterPy source, without installing global packages.
    filterpy=types.ModuleType('filterpy'); filterpy.__path__=[]
    common=types.ModuleType('filterpy.common'); common.pretty_str=helpers.pretty_str; common.reshape_z=helpers.reshape_z
    stats=types.ModuleType('filterpy.stats'); stats.logpdf=helpers.logpdf
    sys.modules.update({'filterpy':filterpy,'filterpy.common':common,'filterpy.stats':stats})
    package=types.ModuleType('ocsort_upstream'); package.__path__=[str(root/'trackers/ocsort_tracker')]
    sys.modules['ocsort_upstream']=package
    return importlib.import_module('ocsort_upstream.ocsort').OCSort

def main():
    ap=argparse.ArgumentParser()
    for n in ['task-root','upstream']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    a=ap.parse_args(); sys.path.insert(0,str(a.task_root.resolve()))
    from core.types import VideoMeta
    from participant.bb_low_recovery_v1.solution import DiagnosticSolution,Solution
    from participant.bb_ocsort_v1.solution import Solution as OCSolution
    from participant.bb_ocsort_v1.ocsort import OCSort
    from participant.bb_ocsort_v1.filterpy_helpers import reshape_z,logpdf
    from scipy.stats import multivariate_normal
    assert reshape_z([1,2],2,2).shape==(2,1)
    assert logpdf([0,0],mean=[0,0],cov=np.eye(2))==multivariate_normal.logpdf([0,0],mean=[0,0],cov=np.eye(2))
    meta=VideoMeta.from_entry({'video_id':'toy','path':'unused','width':300,'height':200,'fps':25,'n_frames':12,'game':'toy','cam':'main'})
    image=np.zeros((200,300,3),np.uint8)
    cfg=json.loads((a.task_root/'participant/configs/bb_low_recovery_v1.json').read_text(encoding='utf-8'))
    class Det:
        def detect(self,image): return self.dets.copy()
    def run(cls,seq):
        s=cls(); s.config=cfg; s.det=Det(); s.reset(meta); result=[]
        for f,rows in enumerate(seq):
            s.det.dets=np.asarray(rows,dtype=np.float32).reshape(-1,5)
            result.append(s.process_frame(image,{'frame_id':f}))
        return result
    high=[[30,30,60,110,.95]]; low=[[30,30,60,110,.5]]
    seq=[high,high,[],low]
    reference=run(DiagnosticSolution,seq); recovered=run(Solution,seq)
    assert not reference[-1] and len(recovered[-1])==1
    assert recovered[-1][0].track_id==recovered[0][0].track_id
    assert not run(Solution,[high,high,[],[],[],low])[-1]
    assert not run(Solution,[high,high,[],[[200,30,230,110,.5]]])[-1]
    assert not run(Solution,[[],low,low])[-1]
    # Two nearby Lost tracks overlap the same low box; ambiguity must reject it.
    pair=[[30,30,60,110,.95],[45,30,75,110,.95]]
    assert not run(Solution,[pair,pair,[],[[37,30,67,110,.5]]])[-1]
    ocfg=json.loads((a.task_root/'participant/configs/bb_ocsort_v1.json').read_text(encoding='utf-8'))['tracker']
    Upstream=load_upstream(a.upstream); original=Upstream(**ocfg); adapted=OCSort(**ocfg)
    for f in range(60):
        rows=[] if f in (7,8,19,20,21) else [[20+f,30,50+f,110,.95],[150-f/2,50,180-f/2,130,.85]]
        dets=np.asarray(rows,np.float32).reshape(-1,5)
        assert np.array_equal(original.update(dets.copy(),(200,300),(200,300)),adapted.update(dets.copy(),(200,300),(200,300)))
    s=OCSolution(); s.config={'tracker':ocfg}; s.det=Det(); s.reset(meta); s.det.dets=np.asarray(high,np.float32)
    first=s.process_frame(image,{'frame_id':0}); s.reset(meta); second=s.process_frame(image,{'frame_id':0})
    assert first[0].track_id==second[0].track_id==1
    print('PASS: short-gap recovery; reject long/far/ambiguous/low-only birth; helper answers; upstream OC-SORT 60-frame exact parity and ID reset.')

if __name__=='__main__': main()
