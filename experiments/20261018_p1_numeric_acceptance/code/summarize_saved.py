"""Quantify existing P1/control-repeat diagnostics; no model or GT execution."""
import argparse
from datetime import datetime
import hashlib
import json
import math
from pathlib import Path
import tarfile
from zoneinfo import ZoneInfo

EVIDENCE_SHA = '05304f36832b03eb25a487c42c1e29502cb440f16254db478554d3deea885983'


def numeric_diff(a, b):
    if isinstance(a, (float, int)) and not isinstance(a, bool) and isinstance(b, (float, int)) and not isinstance(b, bool):
        assert math.isfinite(a) and math.isfinite(b)
        return [abs(a-b)] if a != b else []
    if isinstance(a, list) and isinstance(b, list):
        assert len(a) == len(b)
        return [x for u,v in zip(a,b) for x in numeric_diff(u,v)]
    assert a == b, (a, b)
    return []


def summarize(archive):
    assert hashlib.sha256(archive.read_bytes()).hexdigest() == EVIDENCE_SHA
    result = dict(created_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                  evidence_sha256=EVIDENCE_SHA, new_inference=0, comparisons=[])
    with tarfile.open(archive) as t:
        videos = sorted(n.rsplit('/',1)[-1] for n in t.getnames()
                        if n.startswith('runs/P1/control_A/diagnostics/') and n.endswith('_events.json'))
        assert len(videos) == 15
        for arm in ['optimized_A', 'optimized_B', 'control_B']:
            rows = []
            for name in videos:
                left = json.load(t.extractfile('runs/P1/control_A/diagnostics/'+name))
                right = json.load(t.extractfile(f'runs/P1/{arm}/diagnostics/'+name))
                a,b = left['automatic_z'], right['automatic_z']
                # Review records precede the 3D model and the removed rotation stage.
                assert len(a['reference_review']) == len(b['reference_review'])
                differences = numeric_diff([v['keypoints_xy'] for v in a['reference_review']],
                                           [v['keypoints_xy'] for v in b['reference_review']])
                peaks = numeric_diff([v['raw_peak'] for v in a['reference_review']],
                                     [v['raw_peak'] for v in b['reference_review']])
                reference_state = lambda x: [(v['frame_id'], v['visibility'], v['geometry']['usable'],
                                              v['geometry']['reason'], v['decode']) for v in x['reference_review']]
                reg_state = lambda x: [(v['frame_id'], v['status'], v.get('reason'),
                                       v.get('registration_method'), v.get('H_source_to_reference'),
                                       v.get('gates')) for v in x['registration']]
                stage_events = lambda x: {k:x[k] for k in ['baseline_events','combined_before_filter','final_release_output']} | {
                    'automatic_z.events':x['automatic_z']['events'], 'automatic_z.fused':x['automatic_z']['fused'],
                    **{k+'.final_output':x[k]['final_output'] for k in ['z_joint_v001','z_plane_v001','z_gap_v001','contact_pair_v001']}}
                rows.append(dict(video_id=name.removesuffix('_events.json'),
                    raw_detections_equal=left['raw_detections']==right['raw_detections'],
                    reference_choices_visibility_geometry_states_equal=reference_state(a)==reference_state(b),
                    registration_h_status_method_gates_equal=reg_state(a)==reg_state(b),
                    stage_event_outputs_equal=stage_events(left)==stage_events(right),
                    reference_coordinate_different_values=len(differences),
                    reference_coordinate_max_abs_px=max(differences, default=0),
                    reference_peak_different_values=len(peaks),reference_peak_max_abs=max(peaks,default=0)))
            prediction=t.extractfile(f'runs/P1/{arm}/predictions.jsonl').read()
            control=t.extractfile('runs/P1/control_A/predictions.jsonl').read()
            comparison=dict(arm=arm, role='Unchanged control repeated' if arm=='control_B' else 'P1 optimized',
                video_count=len(rows), rows=rows, final_prediction_bytes_equal=prediction==control,
                changed_reference_videos=sum(r['reference_coordinate_different_values']>0 for r in rows),
                changed_reference_coordinates=sum(r['reference_coordinate_different_values'] for r in rows),
                maximum_reference_coordinate_difference_px=max(r['reference_coordinate_max_abs_px'] for r in rows),
                all_raw_detections_equal=all(r['raw_detections_equal'] for r in rows),
                all_reference_states_equal=all(r['reference_choices_visibility_geometry_states_equal'] for r in rows),
                all_registration_geometry_decisions_equal=all(r['registration_h_status_method_gates_equal'] for r in rows),
                all_stage_events_equal=all(r['stage_event_outputs_equal'] for r in rows))
            result['comparisons'].append(comparison)
    result['interpretation'] = (
        'Reference model outputs are an upstream saved boundary with differences, including unchanged-control repeats. '
        'This is not a traced first differing CUDA operator or a proof that every downstream float has the same cause. '
        'No tolerance is used to change the original failed strict gate. Public regression does not establish hidden-set safety.')
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    result=summarize(a.archive)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode())
    print(json.dumps([{k:v for k,v in row.items() if k!='rows'} for row in result['comparisons']],ensure_ascii=False))
