"""Adapt official native frame predictions to the unchanged teammate evaluator."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--experiment',type=Path,required=True)
    p.add_argument('--run')
    p.add_argument('--validate-only',action='store_true')
    a=p.parse_args()
    exp=a.experiment.resolve()
    assets=exp/'cache/team_evaluation'
    receipt=read(exp/'analysis/native15_input_receipt.json')
    for name,digest in receipt['evaluation_files'].items():
        assert sha(assets/name)==digest, 'Evaluation asset changed: '+name
    spec=importlib.util.spec_from_file_location('g1_frozen_team_evaluator',assets/'evaluate.py')
    evaluator=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(evaluator)
    clips={c['clip_id']:c for c in read(assets/'blind_index.json')['clips']}
    selected=read(assets/'frozen_selection.json')['videos']
    assert len(clips)==15 and sum(c['frame_count'] for c in clips.values())==3133
    assert {r['clip_id']:r['source_sha256'] for r in selected}=={k:v['media_sha256'] for k,v in clips.items()}
    families={r['clip_id']:r['family'] for r in selected}
    labels=read(assets/'labels.json')
    for name in ('positives','negatives','rackets'):
        evaluator.validate_labels(labels[name],clips)
    if a.validate_only:
        print(json.dumps(dict(status='evaluation_assets_frozen',clips=len(clips),
            positives=len(labels['positives']),negatives=len(labels['negatives']),rackets=len(labels['rackets']),
            full_F1_available=False,official_score_available=False)))
        return
    assert a.run and '/' not in a.run and '\\' not in a.run and a.run not in ('.','..')
    root=exp/'runs'/a.run
    batch=read(root/'batch_status.json')
    assert batch['status']=='completed' and [r['name'] for r in batch['arms']]==['C0','L','G1']
    reports,predictions={},{}
    for arm in batch['arms']:
        name=arm['name']
        status=read(root/name/'run_status.json')
        assert status['status']=='ok' and status['totals']['ok']==15 and status['totals']['frames']==3133
        path=root/name/'predictions.jsonl'
        assert sha(path)==arm['predictions_sha256']
        rows=[]
        for line in path.read_text().splitlines():
            e=json.loads(line)
            cid,f=e['video_id'],e['frame_id']
            assert cid in clips and isinstance(f,int) and not isinstance(f,bool) and 0<=f<clips[cid]['frame_count']
            rows.append(dict(e,clip_id=cid,native_frame_id=f,pts_seconds=clips[cid]['pts_seconds'][f]))
        predictions[name]=evaluator.validate_predictions(rows,clips,name)
        reports[name]=evaluator.config_diagnosis(predictions[name],labels,families)
    result=dict(schema='g1_native15_partial_diagnosis.v1',reports=reports,
        L_to_G1=evaluator.exact_event_difference(predictions['L'],predictions['G1'],labels),
        evaluation_assets_sha256=receipt['evaluation_files'],
        source='native allowed15; no public15 or protected66',
        runtime_does_not_receive_evaluation_pts=True,selection_or_adoption='not automatic',
        algorithm_contribution_identifiable=batch['algorithm_contribution_identifiable'],
        same_detection_stream_L_G1=batch['same_detection_stream_L_G1'],
        inference_decoder=batch['decoder'],
        formal_gpu_decode_speed_test=batch.get('formal_gpu_decode_speed_test',False),
        full_F1=None,official_score=None)
    target=root/'native15_partial_diagnosis.json'
    with target.open('x',encoding='utf8',newline='\n') as f:
        json.dump(result,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write('\n')
    print(json.dumps(dict(output=str(target),full_F1=None,official_score=None)))


if __name__=='__main__':
    main()
