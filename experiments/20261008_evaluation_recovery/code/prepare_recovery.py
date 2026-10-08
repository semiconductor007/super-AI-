"""Pin source audit and model-independent continuous review windows, locally."""
import hashlib
import json
import urllib.request
import zipfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
COMMIT='36471a76b969a0340df59258a813bf8214e68e7c'
TESTS=(1,3,4,5,6,7)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('xb') as stream:stream.write((json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))


def source_audit(test):
    url=f'https://raw.githubusercontent.com/moamal01/table_tennis_data/{COMMIT}/data/raw/game_data/test/test_{test}.json'
    request=urllib.request.Request(url,headers={'User-Agent':'AI-plus-local-evaluation-audit'})
    raw=urllib.request.urlopen(request,timeout=30).read();new=json.loads(raw)
    dest=ROOT/f'datasets/openttgames/extended_source/{COMMIT}/test_{test}.json'
    dest.parent.mkdir(parents=True,exist_ok=True)
    with dest.open('xb') as stream:stream.write(raw)
    with zipfile.ZipFile(ROOT/f'datasets/openttgames/test_{test}/test_{test}.zip') as archive:
        old=json.loads(archive.read('events_markup.json'))
    old_bounce={int(k) for k,v in old.items() if v=='bounce'}
    new_bounce={int(k) for k,v in new.items() if v=='bounce'}
    return dict(test_id=test,url=url,source_commit=COMMIT,sha256=sha(dest),raw_path=dest.relative_to(ROOT).as_posix(),
        labels=dict(Counter(new.values())),old_bounces=len(old_bounce),new_bounces=len(new_bounce),
        added_bounce_frames=sorted(new_bounce-old_bounce),removed_bounce_frames=sorted(old_bounce-new_bounce),
        assumption_of_complete_new_bounce_GT=False)


def main():
    EXP.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(max_workers=3) as pool:rows=list(pool.map(source_audit,TESTS))
    save(EXP/'analysis/extended_source_audit.json',dict(source_repository='https://github.com/moamal01/table_tennis_data',
        source_commit=COMMIT,checked_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),videos=rows,
        original_ball_position_source_unchanged_by_repository=True,
        can_replace_complete_bounce_GT=False))
    source=ROOT/'datasets/openttgames/remaining6_prepared25_batch_v1'
    manifest=json.loads((source/'manifest.json').read_text(encoding='utf-8'))
    contract=dict(schema_version=1,scope='Previously evaluated external six full videos; known-label recall only',
        manifest=dict(path=(source/'manifest.json').relative_to(ROOT).as_posix(),sha256=sha(source/'manifest.json')),
        ground_truth=dict(path=(source/'landings.jsonl').relative_to(ROOT).as_posix(),sha256=sha(source/'landings.jsonl')),
        videos=[dict(video_id=v['video_id'],frame_range=[0,v['n_frames']],annotation_completeness='incomplete',reviews=[],
            unresolved_events=None,target_definition='Publisher supplied spatially evaluable bounce labels, not exhaustive contacts',
            evidence='experiments/20261008_external_label_audit/analysis/evaluation_validity.json') for v in manifest['videos']])
    save(EXP/'partial_label_contract.json',contract)
    windows=[]
    for v in manifest['videos']:
        seconds=v['n_frames']/25
        start=int(seconds/2)-10
        windows.append(dict(video_id=v['video_id'],start_sec=start,end_sec=start+20,
            target_frame_range=[start*25,(start+20)*25],native_frame_range=[start*120,(start+20)*120],
            annotation_completeness='unknown',ground_truth_path=None,model_outputs_hidden_for_review=True,
            prepared_media=(source/v['path']).resolve().relative_to(ROOT).as_posix(),
            excluded_uncertain_events_not_yet_adjudicated=True))
    save(EXP/'review_plan.json',dict(schema_version=1,status='prepared_not_labelled',windows=windows,
        selection_rule='Each previously evaluated source video: floor(duration/2)-10 through +20 seconds. Fixed by metadata, no label or prediction selection.',
        total_seconds=120,development_only=True,unseen_test=False,source_match_independence='UNKNOWN',
        score_before_complete_reviews=False,model_or_threshold_changes_allowed_during_review=False,
        review_policy='Review entire continuous interval, including negative time, then an additional output-hidden pass; native high-rate context for event time/position. Unresolved events block full F1. Explicit target exclusions and interval boundary policy before scoring.',
        frame_boundary_policy='Absolute original frame IDs; core window half-open. Label at least1 target frame context on both sides before scoring. Windows require a new coverage contract and verified boundary handling; not implemented by full-video gate yet.',
        cached_predictions_policy='Existing full-video predictions can support a fixed-window diagnostic only after complete GT; no new inference FPS and no isolated-clip lifecycle equivalence claim.'))
    print(json.dumps(dict(source_commit=COMMIT,bounce_counts=[(r['test_id'],r['old_bounces'],r['new_bounces']) for r in rows],review_seconds=120)))


if __name__=='__main__':main()
