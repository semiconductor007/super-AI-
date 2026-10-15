"""Validate frozen group membership, derived GT and official input compatibility."""
import argparse, collections, hashlib, json, pathlib, sys

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--prepared',type=pathlib.Path,required=True)
    ap.add_argument('--first-freeze',type=pathlib.Path,required=True)
    ap.add_argument('--task-root',type=pathlib.Path,required=True)
    ap.add_argument('--trackeval',type=pathlib.Path,required=True)
    ap.add_argument('--metric-code',type=pathlib.Path,required=True)
    args=ap.parse_args(); p=args.prepared
    summary=json.loads((p/'summary.json').read_text(encoding='utf-8'))
    frozen=json.loads((p/'split_by_game.json').read_text(encoding='utf-8'))
    first=json.loads(args.first_freeze.read_text(encoding='utf-8'))
    assert frozen['subsets']==first['subsets'] and frozen['seed']==first['seed']
    assert frozen['archive_sha256']==first['archive_sha256']
    sys.path.insert(0,str(args.task_root)); from core.dataset import load_manifest
    issues=json.loads((p/'annotation_issues.json').read_text(encoding='utf-8'))
    quarantine=set(issues['quarantined_video_ids']); games=[]; ids=[]; derived={}
    for name in ['train','dev','holdout']:
        directory=p/'splits'/name; meta=load_manifest(directory/'manifest.json')
        vids={m.video_id for m in meta}; group={m.game for m in meta}
        assert not(vids&quarantine)
        assert vids<=set(frozen['subsets'][name]['video_ids'])
        assert all((directory/m.path).resolve().is_file() for m in meta)
        seen=set(); lines=0
        with (directory/'gt.jsonl').open(encoding='utf-8') as src:
            for line in src:
                r=json.loads(line); key=(r['video_id'],r['frame_id'],r['track_id'])
                assert r['video_id'] in vids and key not in seen
                seen.add(key); lines+=1
        assert lines==summary['subsets'][name]['boxes']
        games.append(group); ids.append(vids)
        for f in ['manifest.json','gt.jsonl']: derived[f'{name}/{f}']=sha(directory/f)
    for i in range(3):
        for j in range(i+1,3): assert not(games[i]&games[j]) and not(ids[i]&ids[j])
    assert [len(x) for x in ids]==[48,9,8]
    data=pathlib.Path(summary['dataset_dir'])
    assert sha(data/'gt_train.jsonl')==summary['source_gt_sha256']
    assert sha(data/'manifest.json')==summary['source_manifest_sha256']
    sys.path.insert(0,str(args.metric_code)); import standard_metrics as adapter
    CLEAR,Identity=adapter.setup(args.trackeval)
    clear=CLEAR({'PRINT_CONFIG':False,'THRESHOLD':.5}); identity=Identity({'PRINT_CONFIG':False,'THRESHOLD':.5})
    gt=collections.defaultdict(list,{0:[{'track_id':0,'bbox':[0,0,10,10]}]})
    prediction=collections.defaultdict(list,{0:[{'track_id':1,'bbox':[0,0,10,10]}]})
    sample=adapter.data_for(gt,prediction,1)
    assert clear.eval_sequence(sample)['MOTA']==1 and identity.eval_sequence(sample)['IDF1']==1
    result={'status':'passed','frozen_membership_unchanged_after_issue_audit':True,
        'game_and_video_sets_disjoint':True,'no_quarantined_videos_in_usable_inputs':True,
        'usable_video_counts':[len(x) for x in ids],'official_manifest_loader':'passed',
        'zero_GT_ID_with_positive_prediction_ID_metric_check':'MOTA=1 IDF1=1',
        'original_manifest_and_GT_unchanged':True,'derived_file_sha256':derived}
    (p/'prepared_verification.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8',newline='\n')
    print(json.dumps(result,indent=2))

if __name__=='__main__': main()
