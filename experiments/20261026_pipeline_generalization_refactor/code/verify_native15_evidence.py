"""Verify downloaded evidence and retain only small summaries for Git."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import tarfile


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def save(p,v):
    p.parent.mkdir(parents=True,exist_ok=True)
    p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2)+'\n').encode('utf8'))


def numeric_delta(a,b):
    """Different nonnumeric values are counted; finite numbers are not rounded."""
    if isinstance(a,dict) and isinstance(b,dict):
        if set(a)!=set(b):return [None]
        return [x for k in a for x in numeric_delta(a[k],b[k])]
    if isinstance(a,list) and isinstance(b,list):
        if len(a)!=len(b):return [None]
        return [x for aa,bb in zip(a,b) for x in numeric_delta(aa,bb)]
    if isinstance(a,(float,int)) and isinstance(b,(float,int)) and not isinstance(a,bool) and not isinstance(b,bool):
        if math.isfinite(a) and math.isfinite(b):return [abs(a-b)]
        return [] if (math.isnan(a) and math.isnan(b)) or a==b else [None]
    return [] if a==b else [None]


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--experiment',type=Path,required=True)
    args=ap.parse_args()
    exp=args.experiment
    run=exp/'runs/20261027_server_native15_v001'
    archive=run/'evidence_v001.tar.gz'
    receipt=read(run/'evidence_receipt.json')
    assert sha(archive)==receipt['sha256'] and archive.stat().st_size==receipt['bytes']
    dest=exp/'cache/20261027_server_native15_evidence'
    dest.mkdir(exist_ok=False,parents=True)
    with tarfile.open(archive,'r:gz') as t:
        members=t.getmembers()
        for m in members:
            assert m.isfile() and not Path(m.name).is_absolute() and '..' not in Path(m.name).parts
        t.extractall(dest)
    manifest=read(dest/'evidence_manifest.json')
    for r in manifest['files']:
        p=dest/r['path']
        assert p.stat().st_size==r['bytes'] and sha(p)==r['sha256'],r['path']
    assert len(manifest['files'])==receipt['payload_files']==131
    assert sha(dest/'identity/runtime_manifest_g1.json') == sha(exp/'runtime_manifest_g1.json')
    root=dest/'native15_cpu_diagnostic_v001'
    batch=read(root/'batch_status.json')
    assert batch['status']=='completed' and len(batch['arms'])==3
    for arm in batch['arms']:
        assert sha(root/arm['name']/'predictions.jsonl')==arm['predictions_sha256']
        assert arm['totals']['ok']==15 and arm['totals']['frames']==3133
    diagnosis=read(root/'native15_partial_diagnosis.json')
    stage=read(root/'stage_geometry_summary.json')
    ref_deltas=[]
    for r in stage:
        cid=r['clip_id']
        old=read(root/'L/diagnostics'/f'{cid}_events.json')['automatic_z']['reference_review']
        new=read(root/'G1/diagnostics'/f'{cid}_events.json')['automatic_z']['reference_review']
        deltas=numeric_delta(old,new)
        ref_deltas.append(dict(clip_id=cid,nonnumeric_differences=sum(v is None for v in deltas),
                               max_finite_numeric_difference=max([v for v in deltas if v is not None] or [0.])))
    metrics={}
    for key,r in diagnosis['reports'].items():
        metrics[key]={k:r[k] for k in ('predictions','including_D014','excluding_D014',
            'certified_local_negative_output_count','racket_interval_output_count',
            'other_unassessed_output_count','per_camera_family','full_video_F1','official_score')}
    result=dict(schema='g1_native15_verified_summary.v1',payload_files_verified=131,
        all_three_arms_complete=True,decoder='official CPU PyAV',
        runtime_manifest_sha256=sha(exp/'runtime_manifest_g1.json'),
        old_and_g1_predictions_byte_identical=(root/'L/predictions.jsonl').read_bytes()==
                                             (root/'G1/predictions.jsonl').read_bytes(),
        same_ball_detection_stream=batch['same_detection_stream_L_G1'],
        strict_upstream_gate=batch['algorithm_contribution_identifiable'],
        reference_deltas=ref_deltas,stages=stage,metrics=metrics,
        timing=[dict(name=a['name'],timing=a['timing'],performance=a['performance']) for a in batch['arms']],
        same_count_does_not_imply_same_reference_numbers=True,
        full_F1=None,official_score=None,training=0,public15_used=False,protected66_used=False,
        formal_gpu_decode_FPS=False,next_candidate_adopted=False)
    save(exp/'analysis/native15_verified_summary.json',result)
    save(run/'download_verification.json',dict(status='passed',archive_sha256=sha(archive),payload_count=131,
        extracted_path=str(dest),score_claim='partial interval diagnosis only'))
    compact={k:dict(predictions=v['predictions'],
                   interval_hits=v['including_D014']['one_to_one_supported_interval_hits'],
                   interval_count=v['including_D014']['positive_interval_count']) for k,v in metrics.items()}
    print(json.dumps(dict(payloads=131,identical=result['old_and_g1_predictions_byte_identical'],
        strict_upstream_gate=result['strict_upstream_gate'],metrics=compact),ensure_ascii=False))


if __name__=='__main__':main()
