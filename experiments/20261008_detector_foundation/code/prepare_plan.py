"""Local-only freeze and historical recomputation; no training/GPU work."""
import argparse
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import importlib.util
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write(p, x):
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mirror', required=True, type=Path)
    ap.add_argument('--revision', type=int, default=1)
    a = ap.parse_args()
    protocol_path = EXP / ('protocol.json' if a.revision == 1 else f'protocol_v{a.revision}.json')
    if protocol_path.exists():
        raise ValueError('Refuse overwrite frozen plan')
    old = json.loads((ROOT/'experiments/20261007_external_batch/protocol.json').read_text(encoding='utf-8'))
    identity = json.loads((ROOT/'experiments/20261007_external_batch/runs/candidate_resume_v1/identity.json').read_text(encoding='utf-8'))
    sources = dict(old['source_hashes'])
    for rel, expected in sources.items():
        p = ROOT/rel
        if not p.exists():
            p = a.mirror/rel
        if sha(p) != expected:
            raise ValueError('Existing frozen source differs: '+rel)
    public_hashes = {}
    protected = {}
    with zipfile.ZipFile(ROOT/'participant.zip') as z:
        for info in z.infolist():
            name = info.filename
            if name.endswith('/'):
                continue
            expected = hashlib.sha256(z.read(info)).hexdigest()
            if not info.flag_bits & 0x800:
                try:
                    name = name.encode('cp437').decode('utf-8')
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
            # All 68 original entries remain pinned, including public videos.
            protected[name] = expected
            local = ROOT/name
            if local.exists() and sha(local) != expected:
                raise ValueError('Original package entry differs locally: '+name)
            if name.startswith('participant/pingpang/public_data/'):
                public_hashes[name] = expected
            else:
                sources[name] = expected
    for key in ('ball', 'table', 'pose'):
        config = json.loads((ROOT/'participant/pingpang/participant/configs/table_contact_v2.json').read_text(encoding='utf-8'))
        entry = config[key]
        sources['participant/pingpang/participant/'+entry['path']] = entry['sha256']
    for folder in (ROOT/'participant/pingpang/participant/official_contact_v1',EXP/'code'):
        for p in folder.glob('*.py'):
            sources[p.relative_to(ROOT).as_posix()] = sha(p)
    scorer = 'experiments/blurball_20260929/code/scoring/score.py'
    metrics = 'experiments/20261007_external_batch/code/metrics.py'
    sources[scorer] = sha(a.mirror/scorer)
    sources[metrics] = sha(ROOT/metrics)
    plan = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(), training_runs=0,
        solutions=dict(official_native='participant.solution:Solution', trained_with_ours='participant.contact_lazy_v3.solution:Solution',
                       official_with_ours='participant.official_contact_v1.solution:Solution'),
        execution_order=['official_native_external','trained_with_ours_external','official_with_ours_external',
                         'official_native_public','trained_with_ours_public','official_with_ours_public'],
        external_input='datasets/openttgames/remaining6_prepared25_batch_v1', public_input='participant/pingpang/public_data',
        scorer=scorer, external_metrics=metrics, source_hashes=sources,
        actual_server_input_hashes={**identity['actual_input_hashes'],**public_hashes},
        external_input_identity_source='experiments/20261007_external_batch/runs/candidate_resume_v1/identity.json',
        external_input_identity_sha256=sha(ROOT/'experiments/20261007_external_batch/runs/candidate_resume_v1/identity.json'),
        official_zip_sha256=sha(ROOT/'participant.zip'), original_package_entries=len(protected),
        primary='Full external six video maximum one-to-one ±1frame and50px; same original coordinate/GT ignore policy as preceding experiment',
        secondary='Public15 pooled per-angle local score; previously used in development, not unseen test',
        consistency_gate=old['candidate_consistency_gate'],
        selection='Gate only supports further validation; no automatic adoption/default replacement',
        limits=['External six already inspected, not blind','External side-view source/match independence and upstream overlap UNKNOWN',
                'Whole detector-package comparison; preprocessing/decoder/inference boundary policy differ',
                'Official middle channel never predicts final original frame; hybrid marks it missing, no padding/inference added',
                'Frozen A0 event thresholds not recalibrated for official detector; negative result does not establish detector upper bound'],
        code_change_scope='New inner participant module only; native official and existing A0 source/weights untouched')
    write(protocol_path, plan)
    analysis = EXP/'analysis'
    analysis.mkdir(exist_ok=True)
    write(analysis/f'original_package_hashes_v{a.revision}.json',protected)
    spec=importlib.util.spec_from_file_location('scorer',a.mirror/scorer)
    s=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s)
    history={}
    for name,relative in [('official','official_results_after_restart/pingpang'),
                          ('trained_robust_repeat','experiments/20261002_event_diagnosis/runs/trained_control/outputs'),
                          ('current_A0','experiments/20261007_candidate_rank/runs/full_v1/control_pingpang')]:
        p=ROOT/relative
        history[name]=s.evaluate(ROOT/'participant/pingpang/public_data/manifest.json',ROOT/'participant/pingpang/public_data/gt_public.jsonl',p/'predictions.jsonl',p/'run_status.json')
    history['initial_training_record']=dict(source=str(a.mirror/'experiments/blurball_training_20260929/训练与评分记录.md'),
        sha256=sha(a.mirror/'experiments/blurball_training_20260929/训练与评分记录.md'),
        note='Historical record only: trained robust68.0604, official-style68.7232, epoch0hit10 95.22%, epoch8 89.09%. Not rerun this turn.')
    write(analysis/f'historical_recomputation_v{a.revision}.json',history)
    print(json.dumps(dict(source_hashes=len(sources),input_hashes=len(plan['actual_server_input_hashes']),protocol_sha256=sha(protocol_path))))


if __name__=='__main__':
    main()
