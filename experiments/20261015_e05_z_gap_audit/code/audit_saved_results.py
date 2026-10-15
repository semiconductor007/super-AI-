"""Read saved evidence; independently match events and replay reviewed pure filters.

No models, video decoding, server calls, parameter search or runtime modifications.
"""
import collections
import hashlib
import importlib.util
import io
import json
import math
import sys
import zipfile
from pathlib import Path

sys.dont_write_bytecode = True

W = Path(__file__).resolve().parents[3]
E = W / 'experiments/20261015_e05_z_gap_audit'
P = W / 'experiments/20261015_e05_z_gap_intake/received/20261015_e05_z_gap_final'
RUNTIME = P / 'versions/v001/participant/pingpang/participant'


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def lines(data):
    return [json.loads(row) for row in data.decode('utf-8').splitlines() if row.strip()]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def match(pred, gt):
    return abs(pred['frame_id']-gt['frame_id']) <= 1 and math.dist(
        (pred['x'], pred['y']), (gt['x'], gt['y'])) <= 50


def score_video(predictions, gt):
    valid = [g for g in gt if g['valid']]
    ignored = [g for g in gt if not g['valid']]
    near_ignore = [any(match(p, g) for g in ignored) for p in predictions]
    edges = [[i for i, g in enumerate(valid) if match(p, g)] for p in predictions]
    owner = {}

    def augment(p, seen):
        for g in edges[p]:
            if g in seen:
                continue
            seen.add(g)
            if g not in owner or augment(owner[g], seen):
                owner[g] = p
                return True
        return False

    for p in sorted(range(len(predictions)), key=lambda i: (
            near_ignore[i], predictions[i]['frame_id'], predictions[i]['x'], predictions[i]['y'])):
        augment(p, set())
    paired = set(owner.values())
    neutral = {i for i in range(len(predictions)) if i not in paired and near_ignore[i]}
    fp = [i for i in range(len(predictions)) if i not in paired and i not in neutral]
    return dict(tp=len(owner), fp=len(fp), fn=len(valid)-len(owner),
                ignored=len(neutral), predictions=len(predictions),
                fp_indices=fp, matched_valid_indices=sorted(owner))


def event_key(p):
    return p['frame_id'], p['x'], p['y']


def main():
    metadata = read(P/'versions/v001/participant/pingpang/public_data/manifest.json')['videos']
    gt = collections.defaultdict(list)
    for row in lines((P/'versions/v001/participant/pingpang/public_data/gt_public.jsonl').read_bytes()):
        gt[row['video_id']].append(row)

    def summarize(by_video):
        angles = collections.defaultdict(collections.Counter)
        videos = {}
        for meta in metadata:
            vid = meta['video_id']
            result = score_video(by_video[vid], gt[vid])
            videos[vid] = result
            angles[meta['angle']].update({k: result[k] for k in ('tp', 'fp', 'fn', 'ignored', 'predictions')})
        totals = collections.Counter()
        accuracy = 0
        for result in angles.values():
            totals.update(result)
            result['accuracy'] = 25*2*result['tp']/(2*result['tp']+result['fp']+result['fn'])
            accuracy += result['accuracy']
        return dict(**totals, accuracy=accuracy, angles=dict(angles), videos=videos)

    fusion = load_module('reviewed_fusion', RUNTIME/'z_joint_v001/fusion.py')
    plane = load_module('reviewed_plane', RUNTIME/'z_plane_v001/evidence_filter.py')
    short = load_module('strategies', RUNTIME/'z_gap_v001/strategies.py')
    one = load_module('reviewed_one_sided', RUNTIME/'z_gap_v001/one_sided.py')
    evidence_path = P/'evidence/研究与完整证据.zip'
    with zipfile.ZipFile(evidence_path) as outer:
        nested_name = next(n for n in outer.namelist() if n.endswith('完整运行全部证据.zip'))
        nested_bytes = outer.read(nested_name)
    evidence = zipfile.ZipFile(io.BytesIO(nested_bytes))
    assert evidence.testzip() is None
    stage_names = ['current_2d', 'automatic_z_only', 'old_fusion_on_their_LK',
                   'joint_supported', 'plane3', 'short_gap', 'final_gap']
    arms = {}
    cases = []
    for arm in ('Base_A', 'Gap_A', 'Gap_B', 'Base_B'):
        stages = {name: {} for name in stage_names}
        method_counts = collections.Counter()
        registration_status = collections.Counter()
        reference_videos = []
        raw_exact_ours = []
        raw_different_ours = []
        old_fusion_exact_ours = []
        outer_predictions = lines((P/'runs'/arm/'predictions.jsonl').read_bytes())
        assert (P/'runs'/arm/'predictions.jsonl').read_bytes() == evidence.read(f'runs/{arm}/predictions.jsonl')
        assert (P/'runs'/arm/'run_status.json').read_bytes() == evidence.read(f'runs/{arm}/run_status.json')
        actual = collections.defaultdict(list)
        for row in outer_predictions:
            actual[row['video_id']].append({k: row[k] for k in ('frame_id', 'x', 'y')})
        all_threads_joined = True
        thread_reports = 0
        for meta in metadata:
            vid = meta['video_id']
            d = json.loads(evidence.read(f'runs/{arm}/diagnostics/{vid}_events.json'))
            a = d['automatic_z']
            if a['reference_frame'] is not None:
                reference_videos.append(vid)
            for reg in a['registration']:
                method_counts[reg.get('registration_method', 'not_recorded')] += 1
                registration_status[reg['status']] += 1
            own = read(W/f'experiments/20261015_z_auto_trial/runs/preserving_full_v001/New_A/diagnostics/{vid}_events.json')
            (raw_exact_ours if own['raw_detections'] == d['raw_detections'] else raw_different_ours).append(vid)
            base, _ = fusion.baseline_fuse(a['events'], a['current_2d'])
            if base == own['automatic_z']['fused']:
                old_fusion_exact_ours.append(vid)
            joint, additions, _ = fusion.supported_fuse(a['events'], a['current_2d'], a['candidates'], meta['width'], meta['height'])
            plane_out, _ = plane.filter_events(joint, d, 'plane3')
            short_out, _ = short.filter_events(plane_out, d, meta, 'short_gap_plane')
            final, _ = one.filter_events(short_out, d, meta)
            assert base == a['fused'] == d['z_joint_v001']['old_fusion']
            assert joint == d['z_joint_v001']['final_output']
            assert additions == d['z_joint_v001']['additions']
            assert plane_out == d['z_plane_v001']['final_output']
            if arm.startswith('Gap'):
                assert short_out == d['z_gap_v001']['after_short_gap']
                assert final == d['z_gap_v001']['final_output'] == actual[vid]
            else:
                assert plane_out == actual[vid]
            values = [a['current_2d'], a['events'], base, joint, plane_out, short_out, final]
            for name, events in zip(stage_names, values):
                stages[name][vid] = events
            performance = json.loads(evidence.read(f'runs/{arm}/diagnostics/{vid}_performance.json'))
            stream = performance.get('streaming', {})
            if a['reference_frame'] is not None:
                assert stream['worker_threads_joined'] is True
                all_threads_joined &= stream['worker_threads_joined'] is True
                thread_reports += 1
            if arm == 'Gap_A':
                for before_name, before, after_name, after in zip(stage_names[2:], values[2:], stage_names[3:], values[3:]):
                    before_keys = {event_key(p) for p in before}
                    after_keys = {event_key(p) for p in after}
                    for direction, events in [('added', [p for p in after if event_key(p) not in before_keys]),
                                              ('removed', [p for p in before if event_key(p) not in after_keys])]:
                        for p in events:
                            cases.append(dict(video_id=vid, stage=after_name, direction=direction, event=p,
                                              near_valid_gt=any(match(p, g) for g in gt[vid] if g['valid']),
                                              near_ignore_gt=any(match(p, g) for g in gt[vid] if not g['valid'])))
        stage_results = {name: summarize(data) for name, data in stages.items()}
        saved = read(P/'runs'/arm/'score.json')
        check = stage_results['final_gap' if arm.startswith('Gap') else 'plane3']
        for key in ('tp', 'fp', 'fn', 'predictions'):
            assert check[key] == saved['aggregate_event_metrics'][key], (arm, key)
        assert math.isclose(check['accuracy'], saved['scores']['accuracy_out_of_75'], abs_tol=1e-10)
        status = read(P/'runs'/arm/'run_status.json')
        assert status['status'] == 'ok' and status['totals']['frames'] == 2109 and status['validation']['n_errors'] == 0
        fps = status['performance']['infer_fps']
        total = check['accuracy'] + min(25, 1+(fps-1)*24/49)
        assert math.isclose(total, saved['scores']['total_out_of_100'], abs_tol=1e-10)
        arms[arm] = dict(stages=stage_results, registration_methods=dict(method_counts),
                         registration_status=dict(registration_status), usable_reference_videos=reference_videos,
                         raw_detection_exact_to_our_v006=raw_exact_ours,
                         raw_detection_different_from_our_v006=raw_different_ours,
                         old_fusion_exact_to_our_v006=old_fusion_exact_ours,
                         saved_fps=fps, total=total, timing=status['timing'],
                         explicit_worker_join_reports=thread_reports,
                         all_reported_threads_joined=all_threads_joined)

    own_runs = {}
    for arm in ('New_A', 'New_B'):
        directory = W/'experiments/20261015_z_auto_trial/runs/preserving_full_v001'/arm
        data = collections.defaultdict(list)
        for row in lines((directory/'predictions.jsonl').read_bytes()):
            data[row['video_id']].append(row)
        saved = read(directory/'score.json')
        for key, filename in [('manifest','manifest.json'), ('ground_truth','gt_public.jsonl')]:
            assert digest((P/'versions/v001/participant/pingpang/public_data'/filename).read_bytes()) == saved['inputs'][key]['sha256']
        own_runs[arm] = dict(score=summarize(data), status=read(directory/'run_status.json')['performance'],
                             saved_total=saved['scores']['total_out_of_100'])
    same_predictions = {}
    for a, b in [('Base_A', 'Base_B'), ('Gap_A', 'Gap_B')]:
        same_predictions[a+'_'+b] = (P/'runs'/a/'predictions.jsonl').read_bytes() == (P/'runs'/b/'predictions.jsonl').read_bytes()
    result = dict(status='ok', scope='Read-only local evidence audit; cached pure-filter replay, no models or server',
                  nested_evidence_sha256=digest(nested_bytes), independent_matching='DFS augmenting paths; same documented ignore convention',
                  arms=arms, our_v006=own_runs, changed_events=cases, repeated_predictions_byte_exact=same_predictions,
                  runtime_sources={str(p.relative_to(P)): digest(p.read_bytes()) for p in [
                      RUNTIME/'z_joint_v001/fusion.py', RUNTIME/'z_plane_v001/evidence_filter.py',
                      RUNTIME/'z_gap_v001/strategies.py', RUNTIME/'z_gap_v001/one_sided.py']},
                  training_runs=0, model_forwards=0, ssh_connections=0)
    target=E/'analysis/saved_evidence_audit_v002.json'
    target.parent.mkdir(parents=True,exist_ok=True)
    assert not target.exists()
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    for arm, result in arms.items():
        print(arm, 'fps', result['saved_fps'], 'total', result['total'],
              'raw_exact_ours', len(result['raw_detection_exact_to_our_v006']), 'methods',result['registration_methods'])
        print({name:{k:s[k] for k in ('tp','fp','fn','ignored','accuracy')} for name,s in result['stages'].items()})
    print('CHANGES',json.dumps(cases,ensure_ascii=False))


if __name__=='__main__':
    main()
