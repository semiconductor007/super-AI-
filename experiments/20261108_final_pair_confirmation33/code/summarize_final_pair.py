"""Evaluate the two fixed completed33 runs with the unchanged native-time scorer."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL_SHA = 'acf1330785d120e8cbbc445a1536ae85a40d431ac7cd4f010ea7bffc73bf6cc5'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    sys.modules[name] = result
    spec.loader.exec_module(result)
    return result


def summarize(bundle, run, output, state):
    protocol_path = EXP/'protocol_v001.json'
    require(sha(protocol_path) == PROTOCOL_SHA, 'Frozen protocol differs')
    protocol = read(protocol_path)
    refs = protocol['fixed_files']
    for key, ref in refs.items():
        require(sha(ROOT/ref['path']) == ref['sha256'], 'Frozen reference differs: '+key)
    inventory = read(bundle/'PAYLOAD_MANIFEST.json')
    for row in inventory['files']:
        if row['path'].startswith('code/'):
            require(sha(bundle/row['path']) == row['sha256'], 'Packaged helper differs')
    sys.path.insert(0, str(bundle/'code'))
    runner = module('final_pair_runtime_check', bundle/'code/run_final_pair.py')
    candidates, data = runner.load_contract(bundle)
    names = protocol['arm_order']
    require([a['name'] for a in candidates['arms']] == names, 'Actual candidate order differs')
    require(sha(bundle/'data_manifest.json') == refs['data_manifest']['sha256'], 'Different33 inputs')
    batch, plan, commands = [read(run/name) for name in ('batch_receipt.json','plan.json','commands.json')]
    require(batch['completed'] and batch['exit_code'] == 0 and batch['model_runs_started'] == 2
            and batch['post_runtime_hashes_verified'] and batch['post_media_hashes_verified'], 'Incomplete pair')
    require([r['arm'] for r in batch['arms']] == names == plan['arm_order'], 'Unexpected run order')
    require(batch['plan_sha256'] == sha(run/'plan.json') and
            batch['commands_sha256'] == sha(run/'commands.json'), 'Changed execution plan')
    for document in (batch, plan):
        require(document['candidates_sha256'] == sha(bundle/'candidates_v001.json') and
                document['data_manifest_sha256'] == sha(bundle/'data_manifest.json'), 'Run identity differs')
    checked, inputs = {}, {str(protocol_path): PROTOCOL_SHA}
    for arm, actual in zip(candidates['arms'], batch['arms']):
        name, folder = arm['name'], run/arm['name']
        require(arm['entrypoint'] == protocol['arms'][name], 'Changed fixed entrypoint')
        checked[name] = runner.validate_arm_output(folder, data)
        require(checked[name] == actual['validation'], 'Output validation differs')
        execution, process, invoked = [read(folder/p) for p in
            ('execution.json','console.process.json','console.command.json')]
        for key in ('entrypoint','environment_set','clear_environment_exact','clear_environment_prefixes','prelude'):
            require(execution[key] == arm[key] == commands[name][key], 'Changed runtime setting: '+key)
        require(execution['command'] == commands[name]['command'] == invoked['command'] and
                invoked['cwd'] == execution['runtime'], 'Executed command differs')
        require(actual['exit_code'] == process['exit_code'] == 0 and not actual['stop_reason']
                and not process['stop_reason'], 'Failed inference process')
        for filename in ('predictions.jsonl','run_status.json','execution.json','output_validation.json'):
            inputs[str(folder/filename)] = sha(folder/filename)
    # Seal both complete predictions before loading annotation contents.
    save(output/'input_seal.json', inputs)
    timeline = read(ROOT/refs['timeline']['path'])
    scorer = module('final_pair_unchanged_scorer', ROOT/refs['scorer']['path'])
    clips = scorer.validate_timeline(timeline)
    require(set(clips) == set(data['video_ids']), 'Annotation/runtime membership differs')
    report = dict(schema='final_pair_confirmation33_result.v1', protocol_sha256=PROTOCOL_SHA,
        evaluator_sha256=refs['scorer']['sha256'], timeline_sha256=refs['timeline']['sha256'],
        run_root=str(run), fixed_arm_order=names, arms={}, training_runs=0, parameter_changes=0,
        protected33_used=True, competition_score=None, xy_score=None, independent_blind_test=False)
    full = {}
    groups = {c['clip_id']: c['source_group'] for c in timeline['clips']}
    for name in names:
        folder = run/name
        predictions = [json.loads(s) for s in (folder/'predictions.jsonl').read_text(encoding='utf-8').splitlines() if s.strip()]
        events = [dict(clip_id=p['video_id'], native_frame_id=p['frame_id'],
            pts_seconds=clips[p['video_id']]['pts_seconds'][p['frame_id']], x=p['x'], y=p['y']) for p in predictions]
        save(output/name/'native_events.json', events)
        receipts = [read(p) for p in sorted((folder/'table_guard_v001').glob('*/*.json'))]
        require(len(receipts) == 33, 'Incomplete table evidence')
        table_info = dict(usable_videos=sum(r['decision']['prior']['usable'] for r in receipts),
            neutral_reasons=dict(Counter(r['decision']['prior']['reason'] for r in receipts if not r['decision']['prior']['usable'])),
            parent_outputs=sum(r['decision']['baseline_events'] for r in receipts),
            selected_outputs=sum(r['decision']['selected_events'] for r in receipts))
        report['arms'][name] = dict(runtime=checked[name], process=read(folder/'console.process.json'),
            predictions_sha256=sha(folder/'predictions.jsonl'), table=table_info)
        full[name] = {}
        for label, tolerance in [('strict', 0.0), ('tolerance40ms', .040)]:
            result = scorer.evaluate(timeline, events, tolerance)
            state['scoring_runs'] += 1
            save(output/name/(label+'.json'), result)
            full[name][label] = result
            families = result['per_camera_family']
            source_rows = []
            for group in sorted(set(groups.values())):
                subset = [r for r in result['per_clip'] if groups[r['clip_id']] == group]
                source_rows.append(dict(source_group=group, video_count=len(subset),
                    **scorer.metric(*(sum(r[k] for r in subset) for k in ('tp','fp','fn')))))
            report['arms'][name][label] = dict(metrics=result['metrics_on_evaluable_regions'],
                camera_family_macro_f1=sum(r['f1'] for r in families if r['f1'] is not None)/sum(r['f1'] is not None for r in families),
                source_group_macro_f1=sum(r['f1'] for r in source_rows if r['f1'] is not None)/sum(r['f1'] is not None for r in source_rows),
                camera_families=families, source_groups=source_rows,
                unknown_excluded_predictions=result['unknown_excluded_predictions'],
                partial_positive_excluded_predictions=result['partial_positive_excluded_predictions'])
    report['differences'] = {}
    for label in ('strict','tolerance40ms'):
        before, after = [full[n][label] for n in names]
        old_hits, new_hits = [{r['event_id'] for r in x['matching']['pairs']} for x in (before,after)]
        report['differences'][label] = dict(recovered_event_count=len(new_hits-old_hits),
            lost_event_count=len(old_hits-new_hits), common_matched_events=len(old_hits & new_hits),
            delta={k:after['metrics_on_evaluable_regions'][k]-before['metrics_on_evaluable_regions'][k]
                   for k in ('tp','fp','fn','f1')})
    report['coverage'] = full[names[0]]['strict']['coverage']
    report['limitations'] = [
        'Previously exposed33, now fixed comparison and selection only; not pristine blind or hidden results.',
        'Source completion declarations and existing uncertainty exclusions; not expert-guaranteed complete annotation.',
        'Native-time interval metrics without exact XY truth; no competition score.',
        'Single full run per arm, CPU native decoding and GPU models; diagnostic FPS only.',
        'No changes to training, weights, thresholds or rules from this evaluation.']
    require(inputs == {p:sha(p) for p in inputs}, 'Input evidence changed')
    save(output/'comparison.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=EXP/'runs/packet_v001/bundle')
    parser.add_argument('--run-root', type=Path, required=True)
    parser.add_argument('--output', type=Path, default=EXP/'runs/evaluation_v001')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    state = dict(completed=False, exit_code=1, scoring_runs=0, training_runs=0, new_model_runs=0, network_calls=0)
    started = time.perf_counter()
    try:
        report = summarize(args.bundle.resolve(), args.run_root.resolve(), args.output.resolve(), state)
        state.update(completed=True, exit_code=0)
        print(json.dumps({n:v['strict']['metrics'] for n,v in report['arms'].items()}, ensure_ascii=False))
    except Exception:
        state['error'] = traceback.format_exc()
        raise
    finally:
        state['seconds'] = time.perf_counter()-started
        save(args.output/'run_status.json', state)
        (args.output/'exit_code.txt').write_text(str(state['exit_code'])+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
