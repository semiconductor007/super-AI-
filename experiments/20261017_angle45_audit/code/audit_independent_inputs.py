"""Local input audit only; do not score labels, infer models, or use SSH."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[3]
EXP = ROOT / 'experiments/20261017_angle45_audit'
VERIFIER = ROOT / 'experiments/20261016_event_verifier'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_bytes((json.dumps(value, ensure_ascii=False, indent=2) + '\n').encode('utf-8'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    if not out.is_relative_to(EXP / 'runs'):
        raise ValueError('Output must be under this experiment runs directory')
    out.mkdir(parents=True, exist_ok=False)
    started = datetime.now(timezone.utc).isoformat()
    guard = ROOT / 'participant/pingpang/participant/impulse_guard_v001/consistency.py'
    protocol_path = EXP / 'N2_frozen_protocol.json'
    guard_sha = sha(guard)
    protocol_sha = sha(protocol_path)
    write(out / 'protocol.json', dict(
        purpose='Independent safety input audit before any event outcomes are scored',
        guard_sha256=guard_sha, frozen_rule_protocol_sha256=protocol_sha,
        policy='Use existing development split only; no confirmation performance access',
        no_threshold_search=True, no_timestamp_adapter=True,
        exact_inputs_required=['raw detection frame/x/y/conf/padding', 'parent final outputs',
                               'exact direct-z events', 'timestamp source and canonical mapping',
                               'annotated event intervals and exclusion rules'],
        incomplete_labels='Unknown frames are not FP; no full precision/F1 from partial labels',
        stop_if_missing=True, no_inference=True, no_network=True))
    request = read(VERIFIER / 'analysis/development_book_request.json')
    split = read(VERIFIER / 'analysis/split.json')
    manifest = read(VERIFIER / 'analysis/pilot_v001_collection/retained_server_diagnostics.json')
    dev = set(split['development'])
    segments = request['segments']
    assert len(segments) == 49 and all(s.split('__s')[0] in dev for s in segments)
    required = []
    for segment in segments:
        rel = 'runs/pilot_v001_features/diagnostics/' + segment + '_events.json'
        required.append(dict(path=rel, **manifest['files'][rel]))
    write(out / 'development_diagnostics_request.json', dict(
        server_root='/mnt/storage/experiments/20261016_event_verifier',
        scope='Only existing development diagnostics; read/copy, no new inference',
        development_videos=len(dev), segments=len(segments), files=required,
        total_bytes=sum(p['bytes'] for p in required),
        also_needed=['runs/pilot_v001_features/index.json',
                     'runs/pilot_v001_features/predictions.jsonl',
                     'prepared/dataset.json',
                     'original event interval annotations referenced by protocol.json'],
        note='Full development event diagnostics already contain parent final outputs; '
             'predictions.jsonl is a cross-check, not a prerequisite if final_output is verified.',
        confirmation_files_requested=False, timestamp_support_must_be_checked=True))
    roots = [ROOT.parent, Path(r'C:\Users\lizhifeng\Documents\Codex\2026-10-17\github-85-17'),
             Path(r'D:\mCloudDownload'), Path(r'C:\Users\lizhifeng\Downloads')]
    patterns = ['*pilot_v001*', '*_events.json', '*_candidates.json', '*.npz',
                '*dataset.json', '*predictions.jsonl', '*事件标注*', '*.tar.gz']
    searches = []
    for root in roots:
        cmd = ['rg', '--files', '--hidden', '--no-ignore']
        for pattern in patterns:
            cmd.extend(['-g', pattern])
        result = subprocess.run(cmd + [str(root)], capture_output=True, encoding='utf-8')
        paths = result.stdout.splitlines()
        searches.append(dict(root=str(root), exit_code=result.returncode,
                             errors=result.stderr, files=paths))
    required_names = {Path(f['path']).name for f in required}
    found_raw = [p for s in searches for p in s['files'] if Path(p).name in required_names]
    training = ROOT.parent / 'pp_train_data/pp_train_data'
    inventory = dict(searches=searches, exact_development_raw_diagnostic_matches=found_raw,
        original_training=dict(root=str(training), videos=len(list(training.rglob('*.mp4'))),
                               object_annotation_files=len(list(training.rglob('*.json'))),
                               event_labels_not_inferred_from_object_boxes=True),
        historical_download_root_entries=[p.name for p in Path(r'D:\mCloudDownload').iterdir()],
        excluded='15-video public caches and old 20261002 caches are not independent',
        sample_independence_by_source_hash='Not established; no independent outcomes evaluated')
    write(out / 'input_inventory.json', inventory)
    identities = {p.relative_to(ROOT).as_posix(): sha(p) for p in (
        guard, protocol_path, VERIFIER / 'analysis/split.json',
        VERIFIER / 'analysis/development_book_request.json',
        VERIFIER / 'analysis/pilot_v001_collection/retained_server_diagnostics.json',
        VERIFIER / 'code/extract.py',
        VERIFIER / 'versions/v001/participant/pingpang/participant/event_verifier_v001/features.py',
        Path(__file__).resolve())}
    write(out / 'input_identity.json', identities)
    assert sha(guard) == guard_sha and sha(protocol_path) == protocol_sha
    status = 'blocked_missing_exact_independent_inputs' if not found_raw else 'manual_input_review_required'
    write(out / 'run_status.json', dict(
        status=status, started_utc=started, finished_utc=datetime.now(timezone.utc).isoformat(),
        command=sys.argv, interpreter=sys.executable, exit_code=0,
        scope='Completed local inventory; independent event safety test NOT performed',
        independent_segments_tested=0, independent_events_tested=0,
        true_landing_deletions=None, precision=None, recall=None, f1=None,
        full_inference_fps=None, new_model_forwards=0, training=0, ssh=0,
        rule_parameters_changed=False, confirmation_performance_read=False,
        proceed_to_N3=False, exact_raw_matches=len(found_raw)))
    print(json.dumps(dict(status=status, independent_events_tested=0,
                          required_development_diagnostics=len(required),
                          diagnostic_bytes=sum(p['bytes'] for p in required),
                          training_videos=inventory['original_training']['videos']), ensure_ascii=False))


if __name__ == '__main__':
    main()
