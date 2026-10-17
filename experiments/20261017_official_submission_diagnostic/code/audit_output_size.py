"""Local output-size evidence and bounded real-fusion diagnostic scaling probe.

No GPU, official scoring, changed predictions, training, or new submission.
"""
import collections,hashlib,importlib.util,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
V2=ROOT/'experiments/20261016_gap_v002_delivery/versions/v001/participant/pingpang/participant'
def read(p):return json.loads(p.read_text(encoding='utf8'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def inspect_output(path):
    status=read(path/'run_status.json');files=[p for p in path.rglob('*') if p.is_file()]
    categories=collections.Counter()
    for p in files:
        category='diagnostics' if 'diagnostics' in p.relative_to(path).parts else p.name
        categories[category]+=p.stat().st_size
    return dict(path=str(path),videos=len(status['videos']),frames=sum(v['frames'] for v in status['videos']),
        source_run_status_sha256=sha(path/'run_status.json'),
        server_reported_output_size_gib_rounded=status.get('output_size_gb'),
        retained_bytes_without_engine_caches=sum(categories.values()),categories_bytes=dict(categories),
        engine_caches_retained=False,
        largest_retained_files=sorted([dict(path=p.relative_to(path).as_posix(),bytes=p.stat().st_size)
                                      for p in files],key=lambda x:x['bytes'],reverse=True)[:3])
def main():
    source=ROOT/'experiments/20261017_gap_v002_submission/delivery/acceptance_v001_evidence/runs'
    observations={}
    for run in ('acceptance_v001','joint_recheck_v001','joint_recheck_v002'):
        observations[run]={task:inspect_output(source/run/'joint'/task) for task in ('pingpang','basketball')}
    original={task:inspect_output(EXP/'runs/acceptance_v001/joint'/task) for task in ('pingpang','basketball')}
    path=V2/'z_joint_v001/fusion.py';spec=importlib.util.spec_from_file_location('frozen_fusion_output_audit',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    scale=[]
    for n in (32,64,128):
        # All secondary hypotheses are blocked by the original ten-frame rule;
        # neither GT nor prediction quality is involved in this synthetic probe.
        primary=[dict(frame_id=10*i,x=960.,y=540.) for i in range(n)]
        secondary=[dict(frame_id=10*i+3,x=960.,y=540.) for i in range(n)]
        result,added,decisions=module.supported_fuse(primary,secondary,[],1920,1080)
        assert result==primary and not added
        pairs=sum(len(r.get('comparisons',[])) for r in decisions)
        assert pairs==n*n
        diagnostic=json.dumps({'z_joint_v001':{'decisions':decisions}},indent=2)+'\n'
        predictions=''.join(json.dumps(r)+'\n' for r in result)
        scale.append(dict(primary=n,secondary=n,pair_records=pairs,
            diagnostic_subset_json_bytes=len(diagnostic.encode()),prediction_payload_bytes=len(predictions.encode()),
            original_outputs_preserved=True))
    result=dict(scope='Local file audit and bounded synthetic CPU serialization; not actual hidden evaluation',
        limit=dict(per_task_bytes=1024**3,per_task_exit_code=3,
                   per_task_checks='All files recursively under args.output, including diagnostics and TRT cache',
                   joint_selftest_checks='du -sm of combined output tree, failure if >1024MiB',
                   platform_failure_label_mapping='UNKNOWN; generic inference-stage label alone cannot rule out size'),
        observed_v002=observations,observed_original=original,
        actual_frozen_fusion_source_sha256=sha(path),synthetic_diagnostic_scaling=scale,
        findings=['Public runs were far below quota; actual hidden output size remains UNKNOWN.',
                  'Diagnostic pair comparisons can grow quadratically while retained predictions remain linear.',
                  'The 1GiB limit concerns output directories, not image size or all experiments on the source server.',
                  'No inference-time downloader or root cause established by this audit.'],
        official_failure_cause='UNKNOWN',server_connections=0,model_forwards=0,production_changes=0)
    target=EXP/'analysis/output_size_audit_v001.json';assert not target.exists()
    target.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf8'))
    print(json.dumps(dict(v002=observations['joint_recheck_v002'],original=original,scaling=scale),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
