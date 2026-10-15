"""Score fixed variants with prior standard metrics and exact CLEAR mask verification."""
import importlib.util, json, pathlib, sys
import standard_metrics as diag

def main(a,paths,manifest):
    previous_code=a.task_root.parents[1]/'experiments/20261015_basketball_fn_ablation/code/evaluate.py'
    spec=importlib.util.spec_from_file_location('previous_clear_adapter',previous_code)
    previous=importlib.util.module_from_spec(spec); spec.loader.exec_module(previous)
    CLEAR,Identity=diag.setup(a.trackeval)
    clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
    diag.check_adapter(clear,identity)
    gt=diag.group(diag.rows(a.input/'gt.jsonl')); entries={v['video_id']:v for v in manifest['videos']}
    result={'protocol':'Same filtered detections; standard pinned TrackEval IoU=.5; NOT official score',
        'holdout_inference':False,'training_runs':0,'full_detection_runs':0,'variants':{}}
    masks={}
    for name,path in paths.items():
        pred=diag.group(diag.rows(path)); cr={}; ir={}; videos={}; masks[name]={}
        for vid,v in entries.items():
            data=diag.data_for(gt[vid],pred[vid],v['n_frames'])
            cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
            matched,observed=previous.clear_matches(gt[vid],pred[vid],v['n_frames'])
            for key in ['CLR_TP','CLR_FN','CLR_FP','IDSW']: assert observed[key]==cr[vid][key]
            masks[name][vid]=matched
            blank=[f for f in range(v['n_frames']) if not gt[vid][f]]
            videos[vid]={'game':v['game'],'cam':v['cam'],'CLEAR':cr[vid],'Identity':ir[vid],
                'empty_gt_frames':len(blank),'predictions_on_empty_gt_frames':sum(len(pred[vid][f]) for f in blank),
                'predicted_boxes':data['num_tracker_dets'],'predicted_tracks':data['num_tracker_ids']}
        def agg(vids):
            c=clear.combine_sequences({v:cr[v] for v in vids}); i=identity.combine_sequences({v:ir[v] for v in vids})
            blank=sum(videos[v]['predictions_on_empty_gt_frames'] for v in vids)
            return {'CLEAR':c,'Identity':i,'predictions_on_empty_gt_frames':blank,'videos':len(vids),
                'conditional_MOTA_empty_FP_only_NOT_official':1-(c['CLR_FN']+c['IDSW']+blank)/(c['CLR_TP']+c['CLR_FN'])}
        games={g:agg([v for v,x in entries.items() if x['game']==g]) for g in sorted({v['game'] for v in entries.values()})}
        result['variants'][name]={'combined':agg(list(entries)),'videos':videos,'games':games,
            'cameras':{c:agg([v for v,x in entries.items() if x['cam']==c]) for c in ['main','switch']},
            'macro_game_IDF1':sum(x['Identity']['IDF1'] for x in games.values())/len(games)}
    old=json.loads((a.prior_analysis/'comparison.json').read_text(encoding='utf-8'))
    for name,prior in [('B0','B0'),('C1','C1_ByteTrack')]:
        for kind in ['CLEAR','Identity']:
            assert result['variants'][name]['combined'][kind]==old['experiments'][prior]['combined'][kind]
    transition={}
    for variant in ['A_recovery','B_OCSORT']:
        lost=[]; recovered=[]
        for vid in entries:
            before=set(masks['C1'][vid]); after=set(masks[variant][vid])
            lost.extend({'video_id':vid,'frame_id':f,'gt_track_id':g} for f,g in sorted(before-after))
            recovered.extend({'video_id':vid,'frame_id':f,'gt_track_id':g} for f,g in sorted(after-before))
        transition[variant]={'C1_hit_variant_missed':len(lost),'C1_missed_variant_hit':len(recovered),
            'net_FN_reduction':len(recovered)-len(lost),'lost_examples':lost[:3],'recovered_examples':recovered[:3]}
        assert len(recovered)-len(lost)==17832-result['variants'][variant]['combined']['CLEAR']['CLR_FN']
    def save(n,x): (a.output/n).write_text(json.dumps(diag.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
    save('comparison.json',result); save('transitions.json',transition)
    print(json.dumps(diag.plain({n:e['combined'] for n,e in result['variants'].items()}),ensure_ascii=False,indent=2),flush=True)
