"""Compare two already-frozen predictions only after new visual labels are sealed."""
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time
from seal_review import HERE, ROOT, FOUND, load, save, sha, evaluator_module

ID = re.compile(rb'"video_id"\s*:\s*"([^"\\]+)"')


def scoped_predictions(path, expected, allowed, clips):
    assert sha(path) == expected
    native, all_count = [], 0
    for line in path.read_bytes().splitlines():
        found = ID.search(line)
        assert found is not None
        vid = found.group(1).decode('ascii')
        assert vid in allowed, 'Reject non-development ID before payload parsing'
        all_count += 1
        if vid not in clips: continue
        r = json.loads(line)
        fid = r['frame_id']
        assert isinstance(fid,int) and not isinstance(fid,bool) and 0 <= fid < clips[vid]['frame_count']
        native.append({'clip_id':vid,'native_frame_id':fid,'pts_seconds':clips[vid]['pts_seconds'][fid],
                       'x':r['x'],'y':r['y']})
    return native, all_count


def redundant(result):
    adjacency = result['matching']['adjacency']
    eligible = {p for values in adjacency.values() for p in values}
    return sum(r['assessment']=='fp_in_evaluable_range' and r['prediction_id'] in eligible
               for r in result['event_outcomes'])


def main():
    run = HERE/'runs/evaluation_v001'
    assert not run.exists()
    start = time.perf_counter()
    seal_path = HERE/'analysis/review_seal_v001.json'
    seal = load(seal_path)
    protocol = load(HERE/'analysis/protocol_v001.json')
    assert seal['protocol_sha256'] == sha(HERE/'analysis/protocol_v001.json')
    timeline_path = HERE/'runs/annotation_seal_v001/timeline.json'
    assert sha(timeline_path) == seal['timeline_sha256']
    assert seal['seal_code_sha256'] == sha(HERE/'code/seal_review.py')
    for p, expected in seal['annotation_and_media_receipt_hashes'].items():
        assert sha(HERE/p) == expected
    evaluator = evaluator_module()
    timeline = load(timeline_path)
    clips = evaluator.validate_timeline(timeline)
    for name in ('queue','development','protected_ids','native_index','frozen_candidate_rule'):
        source = protocol['source_inputs'][name]
        assert sha(ROOT/source['path']) == source['sha256'], name
    allowed = set(load(FOUND/'data/development_videos.json')['video_ids'])
    denied = set(load(FOUND/'data/protected_videos.json')['video_ids'])
    queue = {r['video_id'] for r in load(FOUND/'data/asset_next_coverage_audit_v001.json')['selected']}
    assert set(clips) == queue and len(queue) == 19 and queue <= allowed and not queue & denied
    paths = {'P1':FOUND/'cache/server_native121_evidence_v001/S1/predictions.jsonl',
             'conditional_release':HERE.parent/'20261102_close_contact_release/runs/release_v001/predictions.jsonl'}
    native, results, total_rows = {}, {}, {}
    for arm, path in paths.items():
        native[arm], total_rows[arm] = scoped_predictions(path,protocol['frozen_prediction_hashes'][arm],allowed,clips)
    assert total_rows == {'P1':799,'conditional_release':855}
    key = lambda r:(r['clip_id'],r['native_frame_id'])
    parent = {key(r):r for r in native['P1']}
    candidate = {key(r):r for r in native['conditional_release']}
    assert len(parent)==len(native['P1']) and len(candidate)==len(native['conditional_release'])
    assert all(candidate.get(k)==r for k,r in parent.items())
    added = set(candidate)-set(parent)
    for arm in paths:
        save(run/arm/'native_predictions.json',native[arm])
        results[arm] = {}
        for label,tol in [('strict',0.),('tolerance40ms',.040)]:
            result = evaluator.evaluate(timeline,native[arm],tol)
            results[arm][label] = result
            save(run/arm/(label+'.json'),result)
    comparisons, details = {}, {}
    for mode in ('strict','tolerance40ms'):
        a,b = results['P1'][mode],results['conditional_release'][mode]
        aa,bb = {key(r):r for r in a['event_outcomes']},{key(r):r for r in b['event_outcomes']}
        rows = [{**bb[k], 'camera_family':clips[k[0]]['camera_family']} for k in sorted(added)]
        old_tp_to_fp = [k for k in parent if aa[k]['assessment']=='tp' and bb[k]['assessment']=='fp_in_evaluable_range']
        ma,mb = a['metrics_on_evaluable_regions'],b['metrics_on_evaluable_regions']
        delta = {k:mb[k]-ma[k] for k in ('tp','fp','fn')}
        event_gains = sorted(set(a['missed_event_ids'])-set(b['missed_event_ids']))
        event_losses = sorted(set(b['missed_event_ids'])-set(a['missed_event_ids']))
        comparisons[mode] = {'parent':ma,'candidate':mb,'delta':delta,
            'added_outputs_in_queue':len(added),'added_assessments':dict(Counter(r['assessment'] for r in rows)),
            'parent_unknown':a['unknown_excluded_predictions'],'candidate_unknown':b['unknown_excluded_predictions'],
            'same_event_redundancy_parent':redundant(a),'same_event_redundancy_candidate':redundant(b),
            'old_tp_to_fp':len(old_tp_to_fp),'new_event_ids':event_gains,'lost_event_ids':event_losses,
            'parent_per_family':a['per_camera_family'],'candidate_per_family':b['per_camera_family']}
        details[mode] = {'added_outputs':rows,'old_tp_to_fp':old_tp_to_fp,
            'old_assessment_changes':[{'key':k,'parent':aa[k]['assessment'],'candidate':bb[k]['assessment']}
                                      for k in parent if aa[k]['assessment']!=bb[k]['assessment']]}
    save(run/'comparison_details.json',details)
    strict = comparisons['strict']
    gate = strict['delta']['fp']<=0 and strict['same_event_redundancy_candidate']<=strict['same_event_redundancy_parent']
    report = {'created_utc':datetime.now(timezone.utc).isoformat(),'mode':'sealed_agent_visual_development_scope',
        'timeline_sha256':sha(timeline_path),'annotation_seal_sha256':sha(seal_path),
        'script_sha256':sha(Path(__file__)),'evaluator_sha256':seal['evaluator_sha256'],
        'input_hashes':protocol['frozen_prediction_hashes'],'videos':19,'source_frames':4624,
        'coverage':results['P1']['strict']['coverage'],'comparison':comparisons,
        'new_scope_fp_guard_pass':gate,'overall_status':'retain_offline_evidence_insufficient' if gate else 'reject_release_rule_on_added_false_positives',
        'algorithm_or_parameters_changed':False,'runtime_adopted':False,
        'full121_f1':None,'independent_generalization':False,'official_score':None,
        'wall_seconds':time.perf_counter()-start,
        'limits':['New labels are provisional agent_visual; only three preselected first windows got a second visual review.',
                  'The nineteen source clips have been fully screened in overview, but only native-detail windows are evaluable.',
                  'Do not merge these metrics with overlapping older timelines or treat out-of-coverage predictions as negative.',
                  'Previous adoption gate remains unchanged; partial-scope pass alone cannot adopt the runtime.'],
        'output_hashes':{p.relative_to(run).as_posix():sha(p) for p in sorted(run.rglob('*')) if p.is_file()}}
    save(HERE/'analysis/evaluation_result_v001.json',report)
    save(run/'run_status.json',{'exit_code':0,'completed':True,'report_sha256':sha(HERE/'analysis/evaluation_result_v001.json')})
    print(json.dumps({'status':report['overall_status'],'strict':strict,'coverage':report['coverage']['total']},ensure_ascii=False))


if __name__ == '__main__':
    main()
