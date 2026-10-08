"""Recompute all six raw results locally without overwriting received evidence."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--mirror',type=Path,required=True)
    a=ap.parse_args()
    spec=importlib.util.spec_from_file_location('foundation_pipeline',EXP/'code/pipeline.py')
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plan=json.loads((EXP/'protocol_v2.json').read_text(encoding='utf-8'))
    original_loader=module.load_module
    def loader(name,path):
        if not path.exists():path=a.mirror/path.relative_to(ROOT)
        rel=path.relative_to(a.mirror).as_posix() if path.is_relative_to(a.mirror) else path.relative_to(ROOT).as_posix()
        assert hashlib.sha256(path.read_bytes()).hexdigest()==plan['source_hashes'][rel]
        return original_loader(name,path)
    module.load_module=loader
    module.dump=lambda path,obj:None
    raw_path=EXP/'runs/full_v2/comparison.json'
    raw=json.loads(raw_path.read_text(encoding='utf-8'))
    recomputed=module.evaluate(EXP/'runs/full_v2',plan)
    tolerated=[]
    def compare(old,new,path):
        if isinstance(old,dict):
            assert set(old)==set(new),path+' key mismatch'
            for key in old:compare(old[key],new[key],path+'.'+key)
        elif isinstance(old,list):
            assert len(old)==len(new),path+' length mismatch'
            for i,(x,y) in enumerate(zip(old,new)):compare(x,y,path+f'[{i}]')
        elif isinstance(old,float) and isinstance(new,float):
            if old!=new:
                tolerance=1e-10 if 'position_error_px' in path else 1e-12
                assert math.isclose(old,new,rel_tol=0,abs_tol=tolerance),(path,old,new)
                tolerated.append(dict(path=path,server=old,local=new,absolute_difference=abs(old-new)))
        else:
            assert old==new,(path,old,new)
    for arm in raw['arms']:
        x,y=raw['arms'][arm],recomputed['arms'][arm]
        compare(x['external'],y['external'],arm+'.external')
        for key in ['scores','per_angle','aggregate_event_metrics','per_video','performance','rules','warnings']:
            compare(x['public'][key],y['public'][key],arm+'.public.'+key)
    for key in ['official_with_ours_minus_trained_with_ours','per_video_differences','supports_further_hybrid_validation']:
        compare(raw[key],recomputed[key],key)
    receipt=json.loads((EXP/'analysis/result_receipt_full_v2.json').read_text(encoding='utf-8'))
    for rel,info in receipt['files'].items():
        assert hashlib.sha256((ROOT/rel).read_bytes()).hexdigest()==info['sha256'],rel
    result=dict(all152_raw_sha256_match=True,three_arm_external_and_public_counts_and_gate_exact_match=True,
        derived_metrics_match_with_float_tolerance=True,tolerated_float_roundoff_differences=tolerated,
        limitation='Integer counts, match identities and decision must match exactly. Derived float metrics allow1e-12 absolute tolerance; diagnostic position distances allow1e-10px. All tolerated differences are listed.',
        no_raw_result_overwritten=True,raw_comparison_sha256=hashlib.sha256(raw_path.read_bytes()).hexdigest(),
        protocol_v2_sha256=hashlib.sha256((EXP/'protocol_v2.json').read_bytes()).hexdigest(),
        verifier_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    path=EXP/'analysis/result_verification_full_v2.json'
    if path.exists():raise ValueError('Refuse overwrite verification')
    path.write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(dict(raw_files=152,all_counts_gate_exact_metrics_within_tolerance=True,float_roundoff_count=len(tolerated),
                         largest_roundoff=max((x['absolute_difference'] for x in tolerated),default=0))))
