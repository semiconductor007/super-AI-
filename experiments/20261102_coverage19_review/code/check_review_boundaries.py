"""Small semantic checks for new review/score adapters; no real predictions."""
import json
from seal_review import HERE, evaluator_module, interval, save, sha, view_proof
from score_sealed_review import scoped_predictions, redundant


def main():
    out = HERE/'runs/boundary_checks_v002'
    out.mkdir(parents=True, exist_ok=False)
    checks = []
    e = evaluator_module()
    pts = [0.,.04,.09,.13,.20,.24,.30]
    timeline = {'clips':[{'clip_id':'synthetic','frame_count':7,'pts_seconds':pts,'camera_family':'synthetic',
        'partition':[{'state':'unknown','frame_interval':[0,1]}, {'state':'evaluable','frame_interval':[2,5]},
                     {'state':'unknown','frame_interval':[6,6]}],
        'events':[{'event_id':'bounce','kind':'table_contact','frame_interval':[3,4],
                   'pts_interval_seconds':[.13,.20],'authority':'agent_visual'}]}]}
    rows = lambda fs:[{'clip_id':'synthetic','native_frame_id':f,'pts_seconds':pts[f]} for f in fs]
    parent=e.evaluate(timeline,rows([0,3]),0)
    candidate=e.evaluate(timeline,rows([0,3,4,6]),0)
    assert parent['metrics_on_evaluable_regions']['tp']==1 and parent['unknown_excluded_predictions']==1
    checks.append('Unknown excluded; actual irregular native PTS used')
    assert candidate['metrics_on_evaluable_regions']['fp']==1 and candidate['unknown_excluded_predictions']==2
    assert redundant(candidate)==1
    checks.append('Extra prediction for same event is one FP, never another TP or double-counted FP')
    bad=out/'synthetic_denied.jsonl'
    bad.write_bytes(b'{"video_id":"denied", this payload cannot be decoded}\n')
    try:
        scoped_predictions(bad,sha(bad),{'synthetic'},{'synthetic':timeline['clips'][0]})
    except AssertionError as exc:
        assert 'before payload parsing' in str(exc)
        checks.append('Undeclared identity rejected before malformed payload parsing')
    else:
        raise AssertionError('Identity guard failed')
    for value in ([True,2],[-1,2],[3,2],[0,7]):
        try: interval(value,7)
        except AssertionError: pass
        else: raise AssertionError('Invalid frame interval accepted')
    checks.append('Boolean, negative, reversed and out-of-range frame intervals rejected')
    fake = out/'fake.png'
    fake.write_bytes(b'Synthetic hash fixture; not a viewed image')
    source = {'media_sha256':'expected-source','frame_count':2,'pts_seconds':[.1,.2]}
    receipt = {'video_id':'synthetic','mode':'detail','media_sha256':'wrong-source','frame_count':2,
        'source_pts_exact':True,'prediction_or_label_inputs':[],
        'sheets':[{'path':fake.relative_to(HERE).as_posix(),'sha256':sha(fake),'frames':[0],'source_pts':[.1]}]}
    receipt_path = out/'receipt.json'
    for kind in ('wrong-source','wrong-time'):
        if kind=='wrong-time':
            receipt['media_sha256']='expected-source'; receipt['sheets'][0]['source_pts']=[.11]
        receipt_path.write_text(json.dumps(receipt),encoding='utf-8')
        try: view_proof([fake.relative_to(HERE)],'synthetic','detail',{},source)
        except AssertionError: checks.append(kind+' detail receipt rejected')
        else: raise AssertionError('Wrong media/time receipt accepted')
    save(out/'result.json',{'passed':True,'checks':checks,'real_prediction_inputs':0,
                          'evaluator_sha256':sha(__import__('seal_review').EVALUATOR)})
    print(json.dumps({'passed':True,'semantic_checks':len(checks)}))


if __name__=='__main__': main()
