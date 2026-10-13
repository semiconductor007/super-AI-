"""Freeze receipts and preserve failed geometry candidate; no reruns."""
import hashlib,json,zipfile
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo
import cv2,numpy as np
from PIL import Image,ImageDraw
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n',encoding='utf8')
def now():return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
def main():
    ledger=load(EXP/'runs/nominal_v1/ledger.json')
    # Record what was actually viewed, not an unperformed independent review.
    reviewed=[dict(video_id=r['video_id'],frame_id=r['frame_id'],category=r['score_kind'],geometry_class=r['geometry_class'],
        evidence=f'runs/nominal_v1/{r["evidence"]}',review='agent image inspected; frozen region not modified') for r in ledger if r['score_kind'] in ('FP','TP')]
    dump(EXP/'analysis/visual_review.json',dict(reviewed_at=now(),FP=32,TP=61,independent_reviewer=False,regions_changed=False,rows=reviewed))
    dump(EXP/'analysis/failure_receipt.json',dict(recorded_at=now(),source='tool-returned stderr, summarized; original full console logs not redirected',failures=[
        dict(action='prepare_images.py under bundled Python3.12',error="ModuleNotFoundError: No module named 'av'",created_run=False,model_forwards=0),
        dict(action='prepare_images.py under isolated Python3.10',error="ModuleNotFoundError: No module named 'av'",created_run=False,model_forwards=0),
        dict(action='FP review collage auxiliary',error='TypeError: unsupported format string passed to NoneType.__format__',changes_to_geometry_or_scores=False)],fixes=['Use existing OpenCV for MP4 decoding','Format unavailable distance_scale as text'],separate_failure_times_unknown=True))
    old=[]
    for name,v in [('20261013_e06_official_trial','v001'),('20261013_e06_v002_trial','v002'),('20261013_e06_v003_surface','v003')]:
        d=ROOT/'experiments'/name/'versions'/v;m=load(d/'source_manifest.json')
        for rel,h in m['version_sources'].items():assert sha(d/rel)==h,str(d/rel)
        old.append(dict(version=v,files=len(m['version_sources']),source_manifest_sha256=sha(d/'source_manifest.json')))
    candidate=ROOT/'experiments/20261013_e06_v004_envelope';version=candidate/'versions/v004';receipt=load(version/'official_sources.json')
    archive=ROOT/'participant.zip';assert sha(archive)==receipt['archive_sha256']
    official=[];shared=[]
    with zipfile.ZipFile(archive) as z:
        for r in receipt['sources']:
            if r['materialized']:
                rel=r['archive_member'];payload=z.read(rel);assert (version/rel).read_bytes()==payload,rel;official.append(rel)
                if 'public_data/' not in rel and Path(rel).suffix in ('.py','.sh','.json'):
                    assert (ROOT/rel).read_bytes()==payload,rel;shared.append(rel)
    sources={p.relative_to(version).as_posix():sha(p) for p in sorted(version.rglob('*')) if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and p.suffix not in ('.pyc','.onnx','.mp4','.engine','.pth','.pt') and p.name!='source_manifest.json'}
    dump(version/'source_manifest.json',dict(frozen_at=now(),stage='after failed geometry test, before any event scoring',status='geometry_gate_failed',version_sources=sources,
        protocol_sha256=sha(candidate/'protocol.json'),algorithm_parent='official_B0',auxiliary_sources={p.relative_to(candidate).as_posix():sha(p) for p in (candidate/'code').glob('*.py')},external_assets_in_Git=False,
        external_original_GT_from_archive=[rel for rel in sources if rel.endswith('public_data/gt_public.jsonl')]))
    # Render the decisive half-table counterexample, without any event GT.
    video=ROOT/'datasets/openttgames/test_1/prepared25_batch_v1/videos/opentt_test1_25fps.mp4';cap=cv2.VideoCapture(str(video))
    for i in range(13):ok,bgr=cap.read()
    cap.release();assert ok;rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    r=load(candidate/'runs/geometry_v1/results.json');challenge=next(a for a in r['challenges'] if a['image_id']=='external_half_scene_f12' and a['variant']=='half_x')
    full=np.load(ROOT/'experiments/20261013_e06_segmentation_probe/runs/fixed_images_v3/author_uint8/external_half_scene_f12_probability.npy')
    ys,xs=np.nonzero(full>.8);half=full.copy();half[:,int(np.median(xs)):]=0
    sheet=Image.new('RGB',(1920,392),'#202020');dr=ImageDraw.Draw(sheet)
    for j,(mask,title) in enumerate([(full>.8,'Original whole positive mask'),(half>.8,'Counterfactual identical half mask x3'),(None,'Accepted RGB completion still excludes far half')]):
        im=Image.fromarray(rgb).resize((640,360));d=ImageDraw.Draw(im)
        if mask is not None:
            y,x=np.nonzero(mask);h=cv2.convexHull(np.column_stack((x,y)).astype(np.float32)).reshape(-1,2);pts=[(float(x),float(y)*360/320) for x,y in h]
        else:pts=[(x*640/rgb.shape[1],y*360/rgb.shape[0]) for x,y in challenge['result']['region']]
        d.line(pts+[pts[0]],fill='cyan' if j==0 else 'red',width=3);sheet.paste(im,(j*640,32));dr.text((j*640+6,7),title,fill='white')
    (candidate/'analysis').mkdir(exist_ok=True);sheet.save(candidate/'analysis/half_table_failure.png')
    preservation=dict(checked_at=now(),old_versions=old,original_snapshot_files=len(official),shared_original_files=len(shared),original_snapshot=official,
        version_manifest_sha256=sha(version/'source_manifest.json'),geometry_sources_frozen=True,server_access=False)
    dump(candidate/'analysis/preservation_receipt.json',preservation)
    dump(EXP/'analysis/final_receipt.json',dict(checked_at=now(),old_versions=old,new_model_forwards=75,training_runs=0,server_access=False,
        code={p.relative_to(EXP).as_posix():sha(p) for p in sorted((EXP/'code').glob('*.py'))},
        protocols={p.name:sha(p) for p in sorted(EXP.glob('protocol*.json'))},frozen_region_sha256=sha(EXP/'analysis/image_regions.json'),
        geometry_opportunity_result_sha256=sha(EXP/'runs/geometry_observations_v1/summary.json'),v004_gate='failed',
        runtime_candidate_adopted=False,full_inference_fps=None))
    print(json.dumps(dict(old=old,new_original=len(official),shared_original=len(shared),v004_frozen_sources=len(sources),visual_events=len(reviewed))))
if __name__=='__main__':main()
