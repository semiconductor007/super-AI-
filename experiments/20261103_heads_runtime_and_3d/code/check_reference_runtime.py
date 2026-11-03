"""CPU synthetic wiring checks through the real public packing/forward wrapper.

No public model is constructed or deserialized. A CPU spy replaces only the
lifting network and records actual packed torch tensors. No real media/labels.
"""
from __future__ import annotations
import argparse
import ast
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time
import traceback
from types import SimpleNamespace
from unittest.mock import patch

EXP=Path(__file__).resolve().parents[1]
PACKAGE=EXP/'versions/reference_runtime_v001/participant/pingpang/participant/reference_native_evidence_v001'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    paths=[*sorted(PACKAGE.glob('*.py')),*sorted((PACKAGE/'reference_repair').glob('*.py')),
           EXP/'data/reference_runtime_protocol_v001.json',Path(__file__),EXP/'code/server_reference_batch.py',EXP/'code/reference_bundle.py',EXP/'code/reference_parent_io.py']
    receipt=dict(schema='reference_runtime_wiring_checks.v1',passed=False,created_utc=datetime.now(timezone.utc).isoformat(),argv=sys.argv,
        sources_sha256={p.relative_to(EXP).as_posix():sha(p) for p in paths},checks=[],model_loads=0,public_model_forwards=0,
        synthetic_spy_forwards=0,training=0,real_media_reads=0,label_reads=0,ssh=0)
    for p in paths:
        dest=a.output/'source'/p.relative_to(EXP);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
    started=time.perf_counter()
    try:
        sys.path.insert(0,str(PACKAGE.parents[1]))
        import numpy as np,torch,cv2
        from participant.reference_native_evidence_v001 import evidence as e,models as m,geometry as g
        from participant.reference_native_evidence_v001.reference_repair import geometry as repair
        receipt.update(python=sys.version,torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__)
        def case(name,fn):
            fn();receipt['checks'].append(dict(name=name,passed=True))
        def fails(fn,kind=ValueError):
            try:fn()
            except kind:return
            raise AssertionError('Expected exception')
        plane=np.array([[-1.37,.7625],[-1.37,-.7625],[0,.7625],[0,-.7625],[1.37,.7625],[1.37,-.7625],[0,.915],[0,-.915],[0,0],[0,.915],[0,-.915],[-1.37,0],[1.37,0]],float)
        clean=plane*[40.,45.]+[160.,90.]
        bad=clean.copy();bad[8]+=[0.,15.]
        vis=np.ones(13,int)
        def output(xy=clean,v=vis):return dict(keypoints_xy=xy.tolist(),visibility=v.tolist(),raw_peak=[.9]*13)
        pts=[3.+i*.037 for i in range(9)]
        meta=dict(video_id='synthetic',width=320,height=180,frame_count=9,media_sha256='0'*64)
        obs=[dict(frame_id=i,x=130.+i,y=90.,conf=.9) for i in range(9)]
        candidates=[dict(candidate_id='synthetic:4',frame_id=4,x=134.,y=90.,pts_seconds=pts[4])]
        def frames(bad_pts=False,closed=None):
            try:
                for i,t in enumerate(pts):yield dict(frame_id=i,pts_seconds=t+(.01 if bad_pts and i==3 else 0),rgb=np.full((180,320,3),i,np.uint8))
            finally:
                if closed is not None:closed.append(True)
        def registered(grays,reference,table_xy,width,height,frame_ids):
            return [dict(frame_id=f,status='accepted',reason='synthetic_identity',H_source_to_reference=np.eye(3).tolist()) for f in sorted(set(frame_ids)|{reference})]
        class Spy:
            def __init__(self,xy=clean,v=vis,nonfinite=False,throw=False):
                self.table_calls=0;self.xy=xy;self.v=v;self.packed=[];self.nonfinite=nonfinite;self.throw=throw
                self.public=m.PublicModels.__new__(m.PublicModels)
                self.public.torch=SimpleNamespace(from_numpy=torch.from_numpy,isfinite=torch.isfinite,inference_mode=torch.inference_mode,cuda=SimpleNamespace(synchronize=lambda device:None))
                self.public.device=torch.device('cpu');self.public.batch_size=16
                self.public._counts=dict(lifting_model_attempts=0,lifting_model_completed=0,lifting_windows_attempted=0,lifting_windows_completed=0)
                self.public._seconds=dict(lifting_forward_cuda_sync=0.,lifting_pack_and_transfer=0.)
                self.public.lifting=self.forward
            def infer_table(self,rgb):self.table_calls+=1;return output(self.xy,self.v)
            def forward(self,ball,table,mask,times):
                receipt['synthetic_spy_forwards']+=1
                self.packed.append(tuple(x.clone() for x in (ball,table,mask,times)))
                if self.throw:raise RuntimeError('Synthetic network execution fault')
                p=torch.zeros((*ball.shape[:2],3));r=torch.zeros_like(p)
                if self.nonfinite:p[0,0,0]=float('nan')
                return r,p
            def predict_positions(self,*args):return self.public.predict_positions(*args)
        def extract(spy,policy='strict',**kwargs):
            with patch.object(g,'register_frames',registered):
                return e.extract_video(meta=meta,native_pts=pts,observations=obs,candidates=candidates,frames=frames(**kwargs),models=spy,reference_policy=policy)
        def source_gate():
            assert m.verify_copied_sources()['files_verified']>50
            assert sha(PACKAGE/'models.py')=='60f8402fdc1343ea60c9111fa99096bd61baabef88381a4c16d48f83e97d9104'
            assert sha(PACKAGE/'geometry.py')=='df88339208bcd0cce5549fe9811529c4bfc1963b6971d405a266c15394f5ad67'
            assert sha(PACKAGE/'reference_repair/geometry.py')=='3493505c25901ab15bf021f91279a9698f3e2eeb9f6381b3ee6821977e9b7424'
        case('unchanged_public_models_registration_and_frozen_repair_sources',source_gate)
        def strict_accept():
            s=Spy();r=extract(s);assert r['windows'][0]['status']=='inferred'
            np.testing.assert_array_equal(s.packed[0][1][0,:,2].numpy(),vis)
            assert r['reference']['attempts'][0]['geometry']==g.reference_quality(clean,vis,320,180)
            assert s.table_calls==1 and r['reference']['lifting_input']['branch']=='strict'
            assert r['resource_policy']['per_video_caches_released']
        case('strict_path_original_mask_reaches_actual_public_pack_and_forward_wrapper',strict_accept)
        def repair_accept():
            s=Spy(bad);r=extract(s,'repair');attempt=r['reference']['attempts'][0]
            assert r['windows'][0]['status']=='inferred' and attempt['branch']=='repair'
            assert attempt['visibility'][8]==1 and attempt['effective_visibility'][8]==0
            np.testing.assert_array_equal(attempt['keypoints_xy'],bad)
            tb=s.packed[0][1][0].numpy();assert tb[8,2]==0
            np.testing.assert_allclose(tb[:,:2],bad/[320,180],rtol=0,atol=3e-8)
            assert np.count_nonzero(tb[:,2]==0)==1 and tb[9,2]==tb[10,2]==1
            assert r['reference']['lifting_input']['effective_visibility']==attempt['effective_visibility']
            assert s.public._counts['lifting_windows_completed']==1
        case('repair_effective_mask_consumed_actual_torch_table_tokens_raw_xy_preserved',repair_accept)
        def strict_reject():
            s=Spy(bad);r=extract(s,'strict');assert s.table_calls==len(e.reference_frames(9))
            assert not s.packed and r['windows'][0]['reason']=='no_usable_table_reference'
        case('same_bad_extra_point_strict_rejects_without_lifting',strict_reject)
        def strict_repair_same():
            a,b=Spy(),Spy();ra,rb=extract(a,'strict'),extract(b,'repair')
            assert ra['windows']==rb['windows']
            assert ra['reference']['selected_frame_id']==rb['reference']['selected_frame_id']
            for x,y in zip(a.packed[0],b.packed[0]):assert torch.equal(x,y)
        case('already_strict_accepted_tensors_and_evidence_identical_across_policies',strict_repair_same)
        def missing_nonplanar():
            v=vis.copy();v[9]=0;s=Spy(bad,v);r=extract(s,'repair')
            assert s.packed[0][1][0,9,2]==0 and s.packed[0][1][0,10,2]==1
            assert r['reference']['attempts'][0]['visibility'][9]==0
        case('nonplanar_visibility_keeps_original_semantics',missing_nonplanar)
        def timing_native():
            s=Spy();r=extract(s);w=r['windows'][0];ball,tb,mask,t=s.packed[0]
            assert w['center_frame_id']==4 and w['center_pts_seconds']==pts[4]
            np.testing.assert_allclose(t[0,:len(w['native_frames'])].numpy(),np.array(w['actual_times_seconds'])-w['actual_times_seconds'][0],atol=1e-7)
            assert mask[0,len(w['native_frames'])]==0 and len(w['native_frames'])<mask.shape[1]
        case('native_center_pts_actual_seconds_and_padding_preserved',timing_native)
        case('invalid_policy_fails_before_decode_or_model',lambda:fails(lambda:extract(Spy(),'other')))
        case('decoded_pts_mismatch_fails_before_table',lambda:fails(lambda:extract(Spy(),bad_pts=True)))
        case('nonfinite_network_output_is_execution_failure',lambda:fails(lambda:extract(Spy(nonfinite=True)),RuntimeError))
        case('network_exception_is_execution_failure',lambda:fails(lambda:extract(Spy(throw=True)),RuntimeError))
        def broken_corners():
            s=Spy(np.zeros((13,2)));r=extract(s,'repair');assert not s.packed and r['windows'][0]['status']=='unavailable'
        case('broken_corner_reference_not_rescued',broken_corners)
        def close_on_failure():
            closed=[];fails(lambda:extract(Spy(throw=True),closed=closed),RuntimeError);assert closed==[True]
        case('frame_stream_closed_on_model_failure',close_on_failure)
        def author_mask():
            text=(PACKAGE/'vendor/uplifting_source/uplifting/model.py').read_text(encoding='utf-8')
            assert 'table_visibilities = table_pos[:, :, 2]' in text
            assert "torch.where(table_visibilities == KEYPOINT_VISIBLE, 0.0, float('-inf'))" in text
            # Exact author source already SHA-bound by source_assets. No model fit.
            table=torch.from_numpy(np.column_stack([bad/[320,180],repair.evaluate_reference(bad,vis,width=320,height=180)['effective_visibility']])).unsqueeze(0)
            mask=torch.where(table[:,:,2]==1,0.,float('-inf'))
            assert torch.isneginf(mask[0,8]) and mask[0,11]==mask[0,12]==0
        case('frozen_author_dynamic_table_attention_visibility_contract',author_mask)
        for p in paths:
            if p.suffix=='.py':ast.parse(p.read_text(encoding='utf-8'));case('syntax:'+p.relative_to(EXP).as_posix(),lambda:None)
        assert all(sha(EXP/p)==h for p,h in receipt['sources_sha256'].items())
        receipt.update(passed=True,exit_code=0,checks_passed=len(receipt['checks']),sources_unchanged=True)
    except BaseException:
        receipt.update(exit_code=1,traceback=traceback.format_exc())
    receipt['wall_seconds']=time.perf_counter()-started
    (a.output/'receipt.json').write_text(json.dumps(receipt,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:receipt.get(k) for k in ('passed','exit_code','checks_passed','synthetic_spy_forwards','traceback')}))
    return receipt['exit_code']

if __name__=='__main__':raise SystemExit(main())
