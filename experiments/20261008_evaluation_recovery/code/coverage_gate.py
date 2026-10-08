"""Require explicit complete-label evidence before computing external event F1.

This is an analysis entry point; historical frozen scorers and inference stay intact.
Attestations are reviewed evidence, not automatic proof of annotation correctness.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
SCORER='experiments/blurball_20260929/code/scoring/score.py'
SCORER_SHA='2a21479a8cbc07bc11195fb8141e9ee0482b5aa8631e5244cd0c75cbdd41fec5'


class IncompleteCoverage(ValueError):
    pass


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_contract(contract,root):
    if contract.get('schema_version')!=1:
        raise ValueError('Unsupported coverage contract')
    for key in ('manifest','ground_truth'):
        asset=contract[key];path=(root/asset['path']).resolve(strict=True)
        if not path.is_relative_to(root.resolve()) or sha(path)!=asset['sha256']:
            raise ValueError(key+' identity changed')
    manifest=json.loads((root/contract['manifest']['path']).read_text(encoding='utf-8'))
    videos={v['video_id']:v for v in manifest['videos']}
    rows={r['video_id']:r for r in contract['videos']}
    if len(rows)!=len(contract['videos']) or set(rows)!=set(videos):
        raise ValueError('Coverage does not enumerate every video exactly once')
    for vid,row in rows.items():
        if row['frame_range']!=[0,videos[vid]['n_frames']]:
            raise ValueError('This entry point requires whole-video scope; windows need their own manifest/GT')
    return manifest


def require_complete(contract,root):
    for row in contract['videos']:
        if row.get('annotation_completeness')!='complete':
            raise IncompleteCoverage(row['video_id']+': labels are '+row.get('annotation_completeness','unknown'))
        reviews=row.get('reviews',[])
        if len(reviews)<2:
            raise IncompleteCoverage(row['video_id']+': missing two documented completeness reviews')
        for review in reviews:
            if review.get('status')!='completed' or not review.get('model_outputs_hidden'):
                raise IncompleteCoverage(row['video_id']+': unfinished or model-assisted completeness review')
            if not review.get('reviewer') or not review.get('method'):
                raise IncompleteCoverage(row['video_id']+': unidentified reviewer or method')
            evidence=review.get('evidence',{})
            path=(root/evidence.get('path','')).resolve()
            if not path.is_relative_to(root.resolve()) or not path.is_file() or sha(path)!=evidence.get('sha256'):
                raise IncompleteCoverage(row['video_id']+': completeness evidence absent or changed')
        if row.get('unresolved_events')!=0 or not row.get('target_definition'):
            raise IncompleteCoverage(row['video_id']+': unresolved events or missing target definition')


def score(pred,gt,scorer,mode,contract,root):
    known=[g for g in gt if g['valid']]
    if mode=='event_f1':
        require_complete(contract,root)
        return dict(metric='covered_external_event_f1',official_score=False,**scorer.score_events(pred,gt))
    raw=scorer.score_events(pred,known)
    # Deliberately omit FP/precision/F1, even though legacy scorer internally derives them.
    return dict(metric='known_label_subset_recall',matched_known_events=raw['tp'],
        unmatched_known_events=raw['fn'],known_events=len(known),
        recall=raw['tp']/len(known) if known else None,
        predictions_not_certified_as_false_positives=len(pred)-raw['tp'],
        matches=raw['matches'],fn_gt_lines=raw['fn_gt_lines'],
        whole_video_precision=None,whole_video_f1=None,
        can_select_model_from_this_metric_alone=False)


def load_external_gt(path,meta,scorer,allow_missing_coordinates):
    from collections import defaultdict
    rows=defaultdict(list)
    for line,text in enumerate(path.read_text(encoding='utf-8').splitlines(),1):
        if not text.strip():continue
        g=json.loads(text);vid=g['video_id'];fid=g['frame_id']
        if vid not in meta or type(fid) is not int or not 0<=fid<meta[vid]['n_frames'] or type(g['valid']) is not bool:
            raise ValueError(f'GT line{line}: invalid video/frame/valid')
        missing=g['x'] is None and g['y'] is None
        if missing:
            if g['valid'] or not allow_missing_coordinates:
                raise ValueError(f'GT line{line}: complete spatial F1 needs localized GT/ignore events')
        else:
            for axis,limit in [('x',meta[vid]['width']),('y',meta[vid]['height'])]:
                if not scorer.finite_number(g[axis]) or not 0<=g[axis]<limit:
                    raise ValueError(f'GT line{line}: invalid coordinate')
        rows[vid].append(dict(g,_line=line))
    return rows


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--contract',type=Path,required=True)
    ap.add_argument('--predictions',type=Path,required=True)
    ap.add_argument('--mode',choices=['known_label_recall','event_f1'],default='known_label_recall')
    ap.add_argument('--mirror',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    a=ap.parse_args()
    contract=json.loads(a.contract.read_text(encoding='utf-8'))
    manifest=verify_contract(contract,ROOT)
    if a.mode=='event_f1':require_complete(contract,ROOT)
    source=ROOT/SCORER
    if not source.exists():source=a.mirror/SCORER
    if sha(source)!=SCORER_SHA:raise ValueError('Frozen local matching scorer changed')
    spec=importlib.util.spec_from_file_location('frozen_scorer',source)
    scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
    meta={v['video_id']:v for v in manifest['videos']}
    predictions=scorer.load_events(a.predictions,meta)
    ground_truth=load_external_gt(ROOT/contract['ground_truth']['path'],meta,scorer,a.mode=='known_label_recall')
    by_video={vid:score(predictions[vid],ground_truth[vid],scorer,a.mode,contract,ROOT) for vid in meta}
    if a.mode=='known_label_recall':
        total=sum(v['known_events'] for v in by_video.values())
        matched=sum(v['matched_known_events'] for v in by_video.values())
        aggregate=dict(known_events=total,matched_known_events=matched,
            recall=matched/total if total else None,whole_video_precision=None,whole_video_f1=None)
    else:
        tp=sum(v['tp'] for v in by_video.values());fp=sum(v['fp'] for v in by_video.values());fn=sum(v['fn'] for v in by_video.values())
        aggregate=scorer.prf(tp,fp,fn)
    out=dict(mode=a.mode,scope=contract['scope'],by_video=by_video,aggregate=aggregate,
        contract_sha256=sha(a.contract),predictions_sha256=sha(a.predictions),scorer_sha256=SCORER_SHA,
        helper_sha256=sha(Path(__file__)),official_score=False,new_GPU_runs=0,
        limitations='Coverage attestations must be truthful. Two passes do not establish unseen data or independent reviewer identities. Known-label recall cannot certify whole-video precision, F1 or model superiority.')
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as stream:stream.write((json.dumps(out,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(aggregate))


if __name__=='__main__':main()
