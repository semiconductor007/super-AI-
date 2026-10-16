"""Exact pixel arithmetic + fixed 47-image CPU preparation benchmark, no model."""
import hashlib
import importlib.util
import io
import json
import statistics
import sys
import time
import zipfile
from datetime import datetime,timezone,timedelta
from pathlib import Path

sys.dont_write_bytecode=True
W=Path(__file__).resolve().parents[3];E=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8'))
def dump(p,x):p.write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
run=E/'runs/preprocess_v001';run.mkdir(parents=True,exist_ok=False)
state=dict(status='running',started_at=now());dump(run/'run_status.json',state)
try:
    import cv2,numpy as np,torch
    torch.set_num_threads(4);cv2.setNumThreads(1)
    module_path=E/'versions/v002/participant/pingpang/participant/z_auto_v001/preprocess.py'
    spec=importlib.util.spec_from_file_location('gap_exact_preprocess',module_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    resolution=tuple(read(W/'experiments/20261015_z_auto_trial/analysis/remaining_cost_audit_v001.json')['resolution'])
    def old(rgb,size):
        x=(cv2.resize(rgb,size)/255.-[.485,.456,.406])/[.229,.224,.225]
        return torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None]
    checks=[];scratch=None
    # Every possible uint8 channel value, without interpolation, proves the
    # float64 arithmetic/conversion equivalence independently of these videos.
    rgb=np.repeat(np.arange(256,dtype=np.uint8)[None,:,None],3,axis=2)
    test_images=[('all_uint8_channel_values',rgb,(256,1))]
    rng=np.random.default_rng(20261016)
    for dtype in [np.uint8,np.float32,np.uint16]:
        x=rng.integers(0,256,(31,47,3),dtype=np.uint8).astype(dtype)
        test_images.append((str(dtype),x[:,::-1],(65,33)))
    for name,rgb,size in test_images:
        expected=old(rgb,size);actual,scratch=module.prepare_table_tensor(rgb,size,scratch)
        assert torch.equal(expected,actual),name
        saved=actual.clone();module.prepare_table_tensor(np.zeros_like(rgb),size,scratch)
        assert torch.equal(saved,actual),'Scratch reuse mutated a previously returned tensor'
        checks.append(dict(case=name,tensor_exact=True,returned_storage_independent=True))
    P=W/'experiments/20261015_e05_z_gap_intake/received/20261015_e05_z_gap_final'
    with zipfile.ZipFile(P/'evidence/研究与完整证据.zip') as z:
        inner=zipfile.ZipFile(io.BytesIO(z.read(next(n for n in z.namelist() if n.endswith('完整运行全部证据.zip')))))
    images=[]
    for identity in read(W/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json'):
        vid=identity['video_id'];path=Path(identity['path']);assert sha(path)==identity['expected_sha256']
        d=json.loads(inner.read(f'runs/Gap_A/diagnostics/{vid}_events.json'))
        frames={r['frame_id'] for r in d['automatic_z']['reference_review']}
        cap=cv2.VideoCapture(str(path));f=0;found=set()
        try:
            while True:
                ok,bgr=cap.read()
                if not ok:break
                if f in frames:images.append((vid,f,cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)));found.add(f)
                f+=1
        finally:cap.release()
        assert found==frames
    inner.close();assert len(images)==47
    scratch=None
    for vid,f,rgb in images:
        expected=old(rgb,resolution);actual,scratch=module.prepare_table_tensor(rgb,resolution,scratch)
        assert torch.equal(expected,actual),(vid,f)
        checks.append(dict(video_id=vid,frame_id=f,tensor_exact=True,
            tensor_sha256=hashlib.sha256(actual.numpy().tobytes()).hexdigest()))
    # Prewarmed, CPU-only, fixed ABBA order; no claim about complete GPU FPS.
    old(images[0][2],resolution);module.prepare_table_tensor(images[0][2],resolution,scratch)
    timings=[]
    for arm in ['Old_A','New_A','New_B','Old_B']:
        started=time.perf_counter()
        for _,_,rgb in images:
            if arm.startswith('Old'):x=old(rgb,resolution)
            else:x,scratch=module.prepare_table_tensor(rgb,resolution,scratch)
        timings.append(dict(arm=arm,cpu_preprocess_sec=time.perf_counter()-started))
    before=statistics.median(r['cpu_preprocess_sec'] for r in timings if r['arm'].startswith('Old'))
    after=statistics.median(r['cpu_preprocess_sec'] for r in timings if r['arm'].startswith('New'))
    result=dict(status='ok',scope='CPU table-input preparation only; excludes network, transfer and GPU decode',
        GT_read=False,model_forwards=0,full_inference_FPS=None,resolution=resolution,
        checks=checks,timings=timings,median_cpu_reduction=1-after/before,
        scratch_bytes=scratch.nbytes,retained_for_GPU_trial=after<before,
        torch=torch.__version__,numpy=np.__version__,opencv=cv2.__version__,source_sha256=sha(module_path))
    dump(run/'result.json',result);dump(E/'analysis/preprocess_v001.json',result)
    state.update(status='ok',exit_code=0,finished_at=now())
    print(json.dumps({k:v for k,v in result.items() if k!='checks'},ensure_ascii=False,indent=2))
except BaseException as ex:state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
finally:
    dump(run/'run_status.json',state);(run/'exit_code.txt').write_text(str(state['exit_code'])+'\n',encoding='utf-8')
