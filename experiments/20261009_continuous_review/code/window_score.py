"""Covered-window diagnostic with one-frame boundary context.

Never official score, never whole-video F1. Completeness is required before any
prediction file is read. Frozen match tolerance/maximum matching are reused.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'experiments/20261008_evaluation_recovery/code'))
import coverage_gate as gate


def identity(asset,root):
    path=(root/asset['path']).resolve(strict=True)
    if not path.is_relative_to(root.resolve()) or gate.sha(path)!=asset['sha256']:
        raise ValueError('Asset identity changed: '+asset['path'])
    return path


def verify(contract,root):
    if contract.get('schema_version')!=1 or contract.get('metric')!='covered_window_f1':
        raise ValueError('Unsupported window contract')
    manifest=json.loads(identity(contract['manifest'],root).read_text(encoding='utf-8'))
    identity(contract['ground_truth'],root);identity(contract['review_plan'],root)
    plan=json.loads((root/contract['review_plan']['path']).read_text(encoding='utf-8'))
    videos={v['video_id']:v for v in manifest['videos']}
    rows={v['video_id']:v for v in contract['videos']}
    planned={v['video_id']:v for v in plan['windows']}
    if len(videos)!=len(manifest['videos']) or len(rows)!=len(contract['videos']) or len(planned)!=len(plan['windows']) or set(rows)!=set(videos) or set(rows)!=set(planned):
        raise ValueError('Every planned video must occur exactly once')
    for vid,row in rows.items():
        a,b=row['frame_range'];lo,hi=row['reviewed_frame_range']
        if any(type(f) is not int for f in (a,b,lo,hi)) or not 0<=lo<=a<b<=hi<=videos[vid]['n_frames']:
            raise ValueError('Invalid frame scope')
        if [a,b]!=planned[vid]['target_frame_range'] or [lo,hi]!=[max(0,a-1),min(videos[vid]['n_frames'],b+1)]:
            raise ValueError('Fixed window or required boundary context changed')
        for review in row.get('reviews',[]):
            if review.get('frame_range')!=[lo,hi]:
                raise gate.IncompleteCoverage('Review did not cover full boundary context')
    gate.require_complete(contract,root)
    return videos,rows


def score_window(pred,gt,row,scorer):
    a,b=row['frame_range'];lo,hi=row['reviewed_frame_range']
    if any(not lo<=g['frame_id']<hi for g in gt):raise ValueError('GT outside reviewed context')
    pred=[p for p in pred if lo<=p['frame_id']<hi]
    core=[g for g in gt if g['valid'] and a<=g['frame_id']<b]
    neutral=[g for g in gt if not g['valid'] or not a<=g['frame_id']<b]
    # Core valid GT always takes priority, even when close to context/ignore GT.
    adjacency=[[i for i,g in enumerate(core) if scorer.matches(p,g)] for p in pred]
    near_neutral=[any(scorer.matches(p,g) for g in neutral) for p in pred]
    # Prefer predictions that would otherwise be core false positives; context
    # predictions remain available for boundary-tolerance matches. This prevents
    # an outside-core duplicate from stealing a TP and creating a counted FP.
    order=sorted(range(len(pred)),key=lambda i:(not(a<=pred[i]['frame_id']<b) or near_neutral[i],pred[i]['frame_id'],pred[i]['x'],pred[i]['y']))
    pairs=scorer.maximum_matching(adjacency,len(core),order)
    core_unmatched=[i for i,p in enumerate(pred) if a<=p['frame_id']<b and i not in pairs]
    ignored=[i for i in core_unmatched if near_neutral[i]]
    fp=[i for i in core_unmatched if not near_neutral[i]]
    fn=[i for i in range(len(core)) if i not in pairs.values()]
    result=scorer.prf(len(pairs),len(fp),len(fn))
    result.update(core_frame_range=[a,b],reviewed_context=[lo,hi],valid_core_gt=len(core),
        core_predictions=sum(a<=p['frame_id']<b for p in pred),
        context_predictions_used_for_core_TP=sum(not a<=pred[i]['frame_id']<b for i in pairs),
        neutral_core_predictions=len(ignored),
        fp_prediction_lines=[pred[i]['_line'] for i in fp],
        fn_gt_lines=[core[i]['_line'] for i in fn],
        neutral_prediction_lines=[pred[i]['_line'] for i in ignored],
        matches=[dict(prediction_line=pred[i]['_line'],gt_line=core[j]['_line'],
                      prediction_frame=pred[i]['frame_id'],gt_frame=core[j]['frame_id']) for i,j in pairs.items()])
    return result


def load_scorer(mirror):
    path=ROOT/gate.SCORER
    if not path.exists():path=mirror/gate.SCORER
    if gate.sha(path)!=gate.SCORER_SHA:raise ValueError('Frozen matching scorer changed')
    spec=importlib.util.spec_from_file_location('frozen_scorer',path)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    return scorer


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--contract',type=Path,required=True)
    ap.add_argument('--predictions',type=Path,required=True);ap.add_argument('--mirror',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True);a=ap.parse_args()
    contract=json.loads(a.contract.read_text(encoding='utf-8'))
    meta,rows=verify(contract,ROOT)  # No prediction access until complete coverage.
    scorer=load_scorer(a.mirror)
    gt=gate.load_external_gt(ROOT/contract['ground_truth']['path'],meta,scorer,False)
    pred=scorer.load_events(a.predictions,meta)
    results={vid:score_window(pred[vid],gt[vid],rows[vid],scorer) for vid in meta}
    counts=[sum(r[k] for r in results.values()) for k in ('tp','fp','fn')]
    doc=dict(metric='covered_window_f1',by_video=results,pooled=scorer.prf(*counts),
        official_score=False,whole_video_f1=None,unseen_test=False,
        inference_FPS=None,training_runs=0,inference_runs=0,
        contract_sha256=gate.sha(a.contract),predictions_sha256=gate.sha(a.predictions),
        scorer_sha256=gate.SCORER_SHA,helper_sha256=gate.sha(Path(__file__)),
        caveat='Existing full-video inference context, not clipped-input inference; same-agent reviewed development GT is not independently certified or a hidden-test score.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as f:f.write((json.dumps(doc,indent=2)+'\n').encode())
    print(json.dumps(doc['pooled']))


if __name__=='__main__':main()
