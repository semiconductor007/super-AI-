"""Synthetic-only independent review; never opens labels or real candidates."""
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parents[1]
RULE = HERE / 'code/release_rule.py'
spec = importlib.util.spec_from_file_location('reviewed_release_rule', RULE)
rule = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rule)


def fixtures(fid=15, blocker=10, phase='process_frame'):
    detections = [{'x': float(i), 'y': 10.0, 'conf': .75} for i in range(40)]
    detections[fid]['y'] = 15.0
    pts = [i * .04 for i in range(40)]
    record = dict(candidate_input_frame=fid, candidate_native_frame=fid-1,
                  previous_accepted_input=fid-1, next_accepted_input=fid+1,
                  last_emit_input_before=blocker, gap_input_frames=fid-blocker,
                  at_input_frame=fid+2 if phase == 'process_frame' else fid+1,
                  phase=phase, need_future=2 if phase == 'process_frame' else 1,
                  independent_branch='original', reason='minimum_gap',
                  local_maximum=True, original_amplitudes_pass=True)
    parent = [dict(frame_id=blocker-1, x=-1., y=-2.)]
    return record, detections, pts, parent


def run():
    results = []

    def check(name, fn):
        try:
            fn()
            results.append({'name': name, 'passed': True})
        except Exception as error:
            results.append({'name': name, 'passed': False,
                            'error': type(error).__name__ + ': ' + str(error)})

    def equal(actual, expected):
        assert actual == expected, (actual, expected)

    def gate_case(update, expected):
        r, d, t, _ = fixtures()
        update(r, d, t)
        equal(rule.horizontal_gate(r, d, t)[0], expected)

    check('positive_sign_at_exact_confidence_threshold', lambda: gate_case(lambda r,d,t: None, True))
    check('negative_sign', lambda: gate_case(lambda r,d,t: [v.update(x=-v['x']) for v in d], True))
    check('one_zero_speed', lambda: gate_case(lambda r,d,t: d[14].update(x=d[15]['x']), False))
    check('opposite_sign', lambda: gate_case(lambda r,d,t: d[16].update(x=14.), False))
    check('nan_x', lambda: gate_case(lambda r,d,t: d[15].update(x=float('nan')), False))
    check('infinite_x', lambda: gate_case(lambda r,d,t: d[15].update(x=float('inf')), False))
    check('nan_pts', lambda: gate_case(lambda r,d,t: t.__setitem__(14, float('nan')), False))
    check('infinite_pts', lambda: gate_case(lambda r,d,t: t.__setitem__(14, float('inf')), False))
    check('zero_time_difference', lambda: gate_case(lambda r,d,t: t.__setitem__(14, t[13]), False))
    check('negative_time_difference', lambda: gate_case(lambda r,d,t: t.__setitem__(14, t[13]-.1), False))
    check('missing_pts', lambda: gate_case(lambda r,d,t: t.clear(), False))
    check('unclamped_negative_support_source', lambda: gate_case(lambda r,d,t: r.update(previous_accepted_input=0), False))
    check('support_order_invalid', lambda: gate_case(lambda r,d,t: r.update(previous_accepted_input=15), False))
    check('missing_detection', lambda: gate_case(lambda r,d,t: d.__setitem__(14, None), False))
    check('below_confidence_threshold', lambda: gate_case(lambda r,d,t: d[14].update(conf=.749999), False))
    # This probes whether the independent function matches the parent's >= test.
    check('nan_confidence_must_not_qualify', lambda: gate_case(lambda r,d,t: d[14].update(conf=float('nan')), False))
    check('support_outside_parent_window_is_allowed', lambda: gate_case(lambda r,d,t: r.update(next_accepted_input=33), True))

    def one_and_immutable():
        r, d, t, p = fixtures()
        before = copy.deepcopy((r,d,t,p))
        out, diag = rule.select([r],d,t,p)
        equal(out, [p[0], {'frame_id':14, 'x':15., 'y':15.}])
        equal(diag[0]['decision'], 'release_unique')
        equal((r,d,t,p), before)
    check('single_release_preserves_all_inputs_and_parent_xy', one_and_immutable)

    def multiple(one_fails=False):
        r,d,t,p = fixtures()
        r2,_,_,_ = fixtures(fid=18)
        d[18]['y'] = 15.
        if one_fails:
            d[19]['x'] = d[18]['x']
        out,diag = rule.select([r,r2],d,t,p)
        equal(len(out), 2 if one_fails else 1)
        equal(diag[0]['same_blocker_eligible_count'], 1 if one_fails else 2)
    check('two_passing_candidates_abstain', lambda: multiple(False))
    check('uniqueness_count_after_sign_gate', lambda: multiple(True))

    def excluded(**change):
        r,d,t,p = fixtures()
        r.update(change)
        out,diag = rule.select([r],d,t,p)
        equal(out,p)
        equal(diag[0]['decision'], 'outside_original_gap_release')
    check('zero_gap_excluded', lambda: excluded(last_emit_input_before=15,gap_input_frames=0))
    check('negative_gap_excluded', lambda: excluded(last_emit_input_before=16,gap_input_frames=-1))
    check('gap_ten_excluded', lambda: excluded(last_emit_input_before=5,gap_input_frames=10))
    check('fallback_excluded', lambda: excluded(independent_branch='fallback'))
    check('non_peak_excluded', lambda: excluded(local_maximum=False))
    check('insufficient_amplitude_excluded', lambda: excluded(original_amplitudes_pass=False))

    def repeated_record():
        r,d,t,p = fixtures()
        try:
            rule.select([r,copy.deepcopy(r)],d,t,p)
        except ValueError:
            return
        raise AssertionError('Repeated candidate was not rejected')
    check('duplicate_first_records_rejected', repeated_record)

    def finish_one_future():
        r,d,t,p = fixtures(phase='finish_video')
        out,diag=rule.select([r],d[:17],t[:17],p)
        equal(len(out),2)
        equal(diag[0]['phase'],'finish_video')
    check('finish_with_one_actual_future_support', finish_one_future)

    def finish_no_future():
        r,d,t,p = fixtures(phase='finish_video')
        out,diag=rule.select([r],d[:16],t[:16],p)
        equal(out,p)
        equal(diag[0]['decision'],'abstain_horizontal_gate')
    check('finish_missing_future_support_abstains', finish_no_future)

    def separate_groups():
        r,d,t,p = fixtures()
        second,_,_,p2 = fixtures(fid=25,blocker=20)
        out,diag=rule.select([second,r],d,t,p+p2)
        equal([row['frame_id'] for row in out],[9,14,19,24])
        equal([row['same_blocker_eligible_count'] for row in diag],[1,1])
    check('separate_parent_groups_and_sorted_output', separate_groups)

    def overflowing_velocity_stays_serializable():
        r,d,t,p = fixtures()
        t[13],t[14],t[15] = 0.0,1e-310,2e-310
        out,diag=rule.select([r],d,t,p)
        equal(out,p)
        equal(diag[0]['horizontal_support']['reason'],'nonfinite_velocity')
        json.dumps({'outputs':out,'diagnostics':diag},allow_nan=False)
    check('nonfinite_velocity_abstains_and_json_is_finite', overflowing_velocity_stays_serializable)

    def overflowing_time_difference_stays_serializable():
        r,d,t,p = fixtures()
        t[13],t[14],t[15] = -1e308,1e308,1.7e308
        out,diag=rule.select([r],d,t,p)
        equal(out,p)
        json.dumps({'outputs':out,'diagnostics':diag},allow_nan=False)
    check('nonfinite_time_difference_abstains_and_json_is_finite', overflowing_time_difference_stays_serializable)

    # Contract probes describe the selector boundary, rather than claiming it
    # establishes actual first-qualification provenance by itself.
    contract = []
    for name,change in [
        ('process_record_with_only_one_future', {'need_future':1,'at_input_frame':16}),
        ('unknown_phase', {'phase':'not_a_parent_phase'}),
        ('support_not_yet_available_at_record_time', {'at_input_frame':14}),
    ]:
        r,d,t,p=fixtures()
        r.update(change)
        out,_=rule.select([r],d,t,p)
        contract.append({'name':name,'accepted_by_selector':len(out)>len(p),
                         'interpretation':'Caller must prove exact first-record identity and completed lifecycle before select.'})

    report={'scope':'Synthetic inputs only; no real detections, candidate outcomes, labels or SSH',
            'rule_sha256':hashlib.sha256(RULE.read_bytes()).hexdigest(),
            'protocol_sha256':hashlib.sha256((HERE/'analysis/protocol_v002.json').read_bytes()).hexdigest(),
            'tests':results,'passed':sum(row['passed'] for row in results),'total':len(results),
            'caller_contract_probes':contract}
    destination=HERE/'runs/rule_checks_protocol_v002'
    destination.mkdir(exist_ok=False)
    (destination/'result.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'passed':report['passed'],'total':report['total'],
                      'failed':[r for r in results if not r['passed']],
                      'report':str(destination/'result.json')},ensure_ascii=False))
    return 0 if report['passed']==report['total'] else 1


if __name__ == '__main__':
    raise SystemExit(run())
