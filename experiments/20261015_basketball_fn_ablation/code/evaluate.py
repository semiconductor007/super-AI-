"""Exact CLEAR match masks, standard metrics, and observable FN attribution.

The CLEAR matching below follows the pinned implementation, including its
empty-frame history handling. Per-sequence TP/FN/FP/IDSW must match TrackEval.
Attribution describes observations, not an oracle label for the physical cause.
"""
import collections, hashlib, json, pathlib, subprocess
import numpy as np
from scipy.optimize import linear_sum_assignment
import standard_metrics as diag

EPS=np.finfo(float).eps
def save(p,x): p.write_text(json.dumps(diag.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()

def clear_matches(gt,pred,n):
    previous={}; previous_timestep={}; matches={}; counts=collections.Counter()
    for f in range(n):
        g=gt[f]; p=pred[f]
        if not g:
            counts['CLR_FP']+=len(p); continue
        if not p:
            counts['CLR_FN']+=len(g); continue
        iou=diag.similarities(g,p)
        score=1000*np.asarray([[r['track_id']==previous_timestep.get(q['track_id']) for r in p] for q in g])+iou
        score[iou<.5-EPS]=0
        gi,pi=linear_sum_assignment(-score)
        keep=score[gi,pi]>EPS; gi=gi[keep]; pi=pi[keep]
        counts['CLR_TP']+=len(gi); counts['CLR_FN']+=len(g)-len(gi); counts['CLR_FP']+=len(p)-len(gi)
        previous_timestep={}
        for x,y in zip(gi,pi):
            gid=g[x]['track_id']; pid=p[y]['track_id']
            counts['IDSW']+=int(gid in previous and previous[gid]!=pid)
            previous[gid]=pid; previous_timestep[gid]=pid
            matches[(f,gid)]=p[y]
    return matches,counts

def max_or_zero(values):
    return float(np.max(values)) if values.size else 0.

def describe(gtrow,dets,trace,predicted):
    cached=[{'bbox':d[:4]} for d in dets]
    ci=diag.similarities([gtrow],cached).ravel()
    pi=diag.similarities([gtrow],predicted).ravel()
    emitted=trace['outputs']
    ri=diag.similarities([gtrow],[{'bbox':x['raw_bbox']} for x in emitted]).ravel()
    valid=[int(i) for i in np.flatnonzero(ci>=.5-EPS)]
    if not valid:
        category='no_eligible_box_in_filtered_cache'
    elif max_or_zero(pi)>=.5-EPS:
        category='eligible_output_exists_but_one_to_one_CLEAR_unmatched'
    elif max_or_zero(ri)>=.5-EPS:
        category='emitted_raw_box_eligible_but_smoothed_output_ineligible'
    else:
        category='eligible_cached_box_not_emitted_as_eligible_raw_box'
    details=[]
    for i in valid:
        d=trace['detections'][i]
        details.append({'detection_index':i,'iou':float(ci[i]),'score':float(dets[i][4]),**d})
    best=int(ci.argmax()) if ci.size else None
    return {'category':category,'max_cached_iou':max_or_zero(ci),'max_output_iou':max_or_zero(pi),
        'max_emitted_raw_iou':max_or_zero(ri),'eligible_cached_candidates':details,
        'best_cached_bbox':dets[best][:4] if best is not None else None,
        'best_cached_score':float(dets[best][4]) if best is not None else None}

def evaluate(a,paths,manifest):
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=a.trackeval,text=True).strip()=='12c8791b303e0a0b50f753af204249e622d0281a'
    CLEAR,Identity=diag.setup(a.trackeval)
    clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
    diag.check_adapter(clear,identity)
    gt=diag.group(diag.rows(a.input/'gt.jsonl'))
    entries={v['video_id']:v for v in manifest['videos']}
    preds={name:diag.group(diag.rows(path)) for name,path in paths.items()}
    result={'protocol':'Fixed dev only; pinned standard TrackEval, not official scorer',
        'training_runs':0,'full_inference_runs':0,'holdout_inference':False,'combined_variant_tested':False,
        'variants':{},'hashes':{str(p):sha(p) for p in paths.values()}}
    masks={}
    for name,pred in preds.items():
        cr={}; ir={}; videos={}; masks[name]={}
        for vid,v in entries.items():
            data=diag.data_for(gt[vid],pred[vid],v['n_frames'])
            cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
            matched,observed=clear_matches(gt[vid],pred[vid],v['n_frames'])
            for field in ['CLR_TP','CLR_FN','CLR_FP','IDSW']:
                assert observed[field]==cr[vid][field],(name,vid,field,observed,cr[vid])
            masks[name][vid]=matched
            blank=[f for f in range(v['n_frames']) if not gt[vid][f]]
            videos[vid]={'game':v['game'],'cam':v['cam'],'CLEAR':cr[vid],'Identity':ir[vid],
                'predicted_boxes':data['num_tracker_dets'],'predicted_ids':data['num_tracker_ids'],
                'empty_gt_frames':len(blank),'predictions_on_empty_gt_frames':sum(len(pred[vid][f]) for f in blank)}
        def aggregate(vids):
            c=clear.combine_sequences({v:cr[v] for v in vids}); i=identity.combine_sequences({v:ir[v] for v in vids})
            blank=sum(videos[v]['predictions_on_empty_gt_frames'] for v in vids)
            gt_count=c['CLR_TP']+c['CLR_FN']
            return {'CLEAR':c,'Identity':i,'videos':len(vids),'predictions_on_empty_gt_frames':blank,
                'conditional_MOTA_empty_FP_only_NOT_official':1-(c['CLR_FN']+c['IDSW']+blank)/gt_count}
        games={g:aggregate([v for v,e in entries.items() if e['game']==g]) for g in sorted({v['game'] for v in entries.values()})}
        cameras={c:aggregate([v for v,e in entries.items() if e['cam']==c]) for c in ['main','switch']}
        result['variants'][name]={'videos':videos,'games':games,'cameras':cameras,'combined':aggregate(list(entries)),
            'macro_game_IDF1':sum(x['Identity']['IDF1'] for x in games.values())/len(games)}
    prior=json.loads((a.prior_analysis/'comparison.json').read_text(encoding='utf-8'))
    for old,new in [('B0','B0'),('C1_ByteTrack','C1')]:
        for kind in ['CLEAR','Identity']:
            assert result['variants'][new]['combined'][kind]==prior['experiments'][old]['combined'][kind]
    save(a.output/'comparison.json',result)
    cache=collections.defaultdict(dict)
    for r in diag.rows(a.cache_run/'detections.jsonl'):
        cache[r['video_id']][r['frame_id']]=r['detections']
    traces={name:collections.defaultdict(dict) for name in ['C1','R1_raw','T1_birth06']}
    for name in traces:
        for r in diag.rows(a.output/name/'trace.jsonl'):
            traces[name][r['video_id']][r['frame_id']]=r
    categories=collections.Counter(); new_categories=collections.Counter(); states=collections.Counter()
    transitions={}; new_missed=[]; recovered=[]; all_fn=[]; pervideo={}; detector_coverage={}
    for vid,v in entries.items():
        pv=collections.Counter(); max_one_to_one=0; independent_covered=0
        for f in range(v['n_frames']):
            dets=cache[vid][f]; g=gt[vid][f]
            ious=diag.similarities(g,[{'bbox':d[:4]} for d in dets])
            if len(g) and len(dets):
                valid=ious>=.5-EPS
                independent_covered+=int(np.any(valid,axis=1).sum())
                gi,di=linear_sum_assignment(-(valid.astype(float)*1000+ious))
                max_one_to_one+=int(valid[gi,di].sum())
            for row in g:
                key=(f,row['track_id']); hit={n:key in masks[n][vid] for n in paths}
                pv['GT']+=1
                if hit['B0'] and not hit['C1']: pv['newly_missed']+=1
                if not hit['B0'] and hit['C1']: pv['recovered']+=1
                if not hit['B0'] and not hit['C1']: pv['both_missed']+=1
                if hit['B0'] and hit['C1']: pv['both_matched']+=1
                event={'video_id':vid,'frame_id':f,'gt_track_id':row['track_id'],'gt_bbox':row['bbox'],
                    'matched':hit,'matched_predictions':{n:masks[n][vid].get(key) for n in paths}}
                if not hit['C1']:
                    details=describe(row,dets,traces['C1'][vid][f],preds['C1'][vid][f])
                    event.update(details); categories[details['category']]+=1
                    for status in {x['status'] for x in details['eligible_cached_candidates']}:
                        states[status]+=1
                    all_fn.append(event)
                    if hit['B0']:
                        new_missed.append(event); new_categories[details['category']]+=1
                elif not hit['B0']:
                    recovered.append(event)
        pervideo[vid]=dict(pv)
        detector_coverage[vid]={'GT':pv['GT'],'GT_with_any_cached_IoU_ge05':independent_covered,
            'max_one_to_one_cached_matches_IoU_ge05':max_one_to_one,
            'not_individually_covered':pv['GT']-independent_covered,
            'unavoidable_detection_FN_with_this_filtered_cache':pv['GT']-max_one_to_one}
    assert len(all_fn)==17832
    assert len(new_missed)-len(recovered)==2099
    for other in ['R1_raw','T1_birth06']:
        lost=[]; gained=[]
        for vid,v in entries.items():
            before=set(masks['C1'][vid]); after=set(masks[other][vid])
            lost.extend((vid,*key) for key in sorted(before-after))
            gained.extend((vid,*key) for key in sorted(after-before))
        transitions[other]={'C1_matched_variant_missed':len(lost),'C1_missed_variant_matched':len(gained),
            'net_FN_reduction':len(gained)-len(lost)}
        assert len(gained)-len(lost)==17832-result['variants'][other]['combined']['CLEAR']['CLR_FN']
    attr={'labels_are_observational_not_causal_oracle':True,
        'filtered_cache_only_cannot_distinguish_raw_model_vs_filtering':True,
        'exact_CLEAR_match_counts_verified_for_all_36_sequences':True,
        'B0_to_C1':{'newly_missed':len(new_missed),'recovered':len(recovered),'net_FN_increase':len(new_missed)-len(recovered),
            'per_video':pervideo},'all_C1_FN_categories':dict(categories),'newly_missed_categories':dict(new_categories),
        'eligible_candidate_statuses_on_C1_FN_nonexclusive':dict(states),'detector_coverage_per_video':detector_coverage,
        'variant_transitions_vs_C1':transitions,
        'all_C1_FN_counterfactual_raw_variant':{
            'recovered_by_raw_variant':sum(e['matched']['R1_raw'] for e in all_fn),
            'categories_recovered':dict(collections.Counter(e['category'] for e in all_fn if e['matched']['R1_raw']))}}
    save(a.output/'attribution.json',attr)
    for name,events in [('all_C1_FN',all_fn),('newly_missed',new_missed),('recovered',recovered)]:
        with (a.output/(name+'.jsonl')).open('x',encoding='utf-8') as f:
            for event in events: f.write(json.dumps(diag.plain(event),ensure_ascii=False)+'\n')
    # Up to two deterministic examples per observable category, plus two losses/gains
    # from each variant, permit inspection without selecting only positive cases.
    examples=[]
    for category in sorted(categories):
        subset=[e for e in all_fn if e['category']==category]
        examples.extend({'sample_type':category,**e} for e in subset[:2])
    for other in ['R1_raw','T1_birth06']:
        for hit_c1,hit_other,label in [(False,True,'recovered'),(True,False,'introduced_FN')]:
            count=0
            for vid,v in entries.items():
                for f in range(v['n_frames']):
                    for row in gt[vid][f]:
                        key=(f,row['track_id'])
                        if (key in masks['C1'][vid])==hit_c1 and (key in masks[other][vid])==hit_other:
                            examples.append({'sample_type':other+'_'+label,'video_id':vid,'frame_id':f,
                                'gt_track_id':row['track_id'],'gt_bbox':row['bbox']}); count+=1
                            if count==2: break
                    if count==2: break
                if count==2: break
    save(a.output/'review_examples.json',examples)
    print(json.dumps(diag.plain({n:{'IDF1':e['combined']['Identity']['IDF1'],'MOTA':e['combined']['CLEAR']['MOTA'],
        'FN':e['combined']['CLEAR']['CLR_FN'],'FP':e['combined']['CLEAR']['CLR_FP'],'IDSW':e['combined']['CLEAR']['IDSW']}
        for n,e in result['variants'].items()}),ensure_ascii=False,indent=2),flush=True)
    print(json.dumps(diag.plain(attr),ensure_ascii=False,indent=2),flush=True)
