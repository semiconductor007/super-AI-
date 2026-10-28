"""Evaluate only the sealed native15 G1/G2 batch; never estimate timestamps."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf8', newline='\n') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def boundary_report(batch, clips, inputs):
    """Describe fixed-rule boundary changes; labels never decide thresholds."""
    report = []
    for cid, clip in clips.items():
        pts = clip['pts_seconds']
        legacy_fps = inputs[cid]['manifest_integer_fps']
        diagnostics = {name: read(batch/name/'diagnostics'/(cid+'_events.json'))
                       for name in ('G1','G2')}
        states = {}
        for name, d in diagnostics.items():
            cfg = d['e03']['config']
            valid = [r['observed_frame_id'] for r in d['raw_detections']
                     if not r.get('center_is_padding') and r['detection'] is not None
                     and r['detection']['conf'] >= cfg['confidence_threshold']]
            centers = {r['frame_id']: r for r in d['e03']['centers']}
            candidates = {r['frame_id'] for r in d['e03']['candidates']}
            e05 = {r['frame_id']: r for r in d['local_release']['decisions']}
            states[name] = dict(config=cfg,valid=valid,centers=centers,candidates=candidates,e05=e05)
        assert states['G1']['config'] == states['G2']['config']
        changes = []
        keys = set(states['G1']['centers']) | set(states['G2']['centers'])
        keys |= set(states['G1']['e05']) | set(states['G2']['e05'])
        for fid in sorted(keys):
            def signature(state):
                center = state['centers'].get(fid,{})
                e05 = state['e05'].get(fid,{})
                return dict(center_exists=fid in state['centers'],
                    score_available=center.get('score') is not None,
                    extra_support=center.get('extra_support'),
                    is_candidate=fid in state['candidates'],
                    e05_accepted=e05.get('accepted'),e05_reason=e05.get('reason'))
            before, after = [signature(states[n]) for n in ('G1','G2')]
            if before == after:
                continue
            support = {}
            for name, state in states.items():
                if fid not in state['valid']:
                    support[name] = None
                    continue
                j = state['valid'].index(fid)
                frames = state['valid'][max(0,j-2):j+3]
                gaps = []
                for left,right in zip(frames,frames[1:]):
                    old = (right-left)/legacy_fps
                    real = pts[right]-pts[left]
                    limit = state['config']['max_neighbor_gap_sec']
                    gaps.append(dict(frame_ids=[left,right],legacy_seconds=old,native_seconds=real,
                        legacy_margin_to_limit_seconds=limit-old,native_margin_to_limit_seconds=limit-real))
                spans = []
                for edge in (frames[0],frames[-1]):
                    old = abs(fid-edge)/legacy_fps
                    real = abs(pts[fid]-pts[edge])
                    limit = state['config']['max_side_span_sec']
                    spans.append(dict(frame_ids=[min(fid,edge),max(fid,edge)],
                        legacy_seconds=old,native_seconds=real,
                        legacy_margin_to_limit_seconds=limit-old,native_margin_to_limit_seconds=limit-real))
                support[name] = dict(support_frame_ids=frames,
                    full_five_point_support=j>=2 and j+2<len(state['valid']),
                    neighbor_gaps=gaps,side_spans=spans)
            changes.append(dict(frame_id=fid,parent=before,candidate=after,support=support))
        ten = [pts[i+10]-pts[i] for i in range(len(pts)-10)]
        report.append(dict(clip_id=cid,declared_integer_fps=legacy_fps,
            raw_detections_exact=diagnostics['G1']['raw_detections']==diagnostics['G2']['raw_detections'],
            fixed_10_frame_native_seconds_range=[min(ten),max(ten)] if ten else None,
            legacy_10_frame_seconds=10/legacy_fps,
            qualification_changes=changes))
    return dict(schema='g2_fixed_time_boundary_risk.v1',per_clip=report,
        labels_used_to_choose_boundaries=False,thresholds_changed=False,
        near_25fps_two_frame_seconds={str(fps):2/fps for fps in (24.999,24.96,25.,25.04)},
        boundary_epsilon_seconds=1e-9,
        interpretation='Native timestamps are correct input; existing 80/160ms and 10-frame policies are not thereby proven FPS-robust. Qualification changes are not automatically true errors.')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--experiment', type=Path, required=True)
    p.add_argument('--batch', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--validate-only', action='store_true')
    a = p.parse_args()
    if a.output.exists():
        raise SystemExit('Use a new output directory')
    protocol_path = a.experiment/'analysis/g2_real_batch_protocol_v001.json'
    protocol = read(protocol_path)
    assets = a.experiment/'cache/g2_evaluation_v001'
    for name, digest in protocol['evaluation_assets_sha256'].items():
        assert sha(assets/name) == digest, 'Changed frozen evaluation asset: '+name
    spec = importlib.util.spec_from_file_location('g2_frozen_timeline_evaluator', assets/'evaluate_timeline.py')
    evaluator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    timeline = read(assets/'timeline.json')
    clips = evaluator.validate_timeline(timeline)
    native = {c['clip_id']: c for c in read(assets/'native_index.json')['clips']}
    inputs = {c['clip_id']: c for c in read(a.experiment/'analysis/native15_input_receipt.json')['files']}
    assert set(clips) == set(native) == set(inputs) and len(clips) == 15
    for cid, c in clips.items():
        assert c['media_sha256'] == native[cid]['media_sha256'] == inputs[cid]['sha256']
        assert c['frame_count'] == native[cid]['frame_count'] == inputs[cid]['native_frames']
        assert c['pts_seconds'] == native[cid]['pts_seconds']
    receipt = dict(schema='g2_real_batch_temporal_evaluation.v1',
        protocol_sha256=sha(protocol_path), evaluation_assets_sha256=protocol['evaluation_assets_sha256'],
        source_clips=15, source_frames=sum(c['frame_count'] for c in clips.values()),
        model_forwards=0, official_score=None, spatial_error=None,
        independent_generalization=False, training=0)
    if a.validate_only:
        assert a.batch is None, 'validate-only does not read predictions'
        receipt.update(mode='evaluation_assets_only', predictions_read=False,
            coverage=evaluator.coverage(clips),
            eligible_positive_events=sum(e['kind']=='table_contact' and all(
                c['states'][f]=='evaluable' for f in range(e['frame_interval'][0],e['frame_interval'][1]+1))
                for c in clips.values() for e in c['events']))
        save(a.output/'validation.json', receipt)
        print(json.dumps(dict(status='evaluation_assets_validated', clips=15,
            frames=receipt['source_frames'], positives=receipt['eligible_positive_events'],
            predictions_read=False, model_forwards=0)))
        return
    assert a.batch is not None
    status = read(a.batch/'batch_status.json')
    assert status['status'] == 'completed' and status['decoder'] == 'official_cpu'
    assert [r['name'] for r in status['arms']] == ['G1','G2']
    receipt.update(mode='sealed_same_batch_predictions',
        algorithm_contribution_identifiable=status['algorithm_contribution_identifiable'],
        numerical_results_are_descriptive_only_unless_upstream_gate_passes=True,
        no_automatic_adoption=True, controlled_speed_test=False)
    save(a.output/'fixed_time_boundary_risk.json', boundary_report(a.batch,clips,inputs))
    for arm in status['arms']:
        name = arm['name']
        prediction_path = a.batch/name/'predictions.jsonl'
        assert sha(prediction_path) == arm['predictions_sha256']
        run_status = read(a.batch/name/'run_status.json')
        assert run_status['status'] == 'ok' and run_status['totals']['ok'] == 15
        assert run_status['totals']['frames'] == 3133
        rows = []
        for line in prediction_path.read_text(encoding='utf8').splitlines():
            e = json.loads(line)
            cid, fid = e['video_id'], e['frame_id']
            assert cid in clips and isinstance(fid,int) and not isinstance(fid,bool)
            assert 0 <= fid < clips[cid]['frame_count']
            # frame_id already names the physical frame. No additional -1 or
            # frame/fps conversion is permitted at the evaluation boundary.
            rows.append(dict(e, clip_id=cid, native_frame_id=fid,
                pts_seconds=clips[cid]['pts_seconds'][fid]))
        for mode, tolerance in [('strict',0.),('tolerance40ms',.04)]:
            result = evaluator.evaluate(timeline, rows, tolerance)
            save(a.output/name/(mode+'.json'), result)
            receipt.setdefault('metrics',{}).setdefault(name,{})[mode] = dict(
                metrics=result['metrics_on_evaluable_regions'],
                unknown_excluded_predictions=result['unknown_excluded_predictions'],
                eligible_positive_events=result['eligible_positive_events'])
    save(a.output/'receipt.json', receipt)
    print(json.dumps(dict(output=str(a.output), metrics=receipt['metrics'],
        algorithm_contribution_identifiable=receipt['algorithm_contribution_identifiable'],
        official_score=None), ensure_ascii=False))


if __name__ == '__main__':
    main()
