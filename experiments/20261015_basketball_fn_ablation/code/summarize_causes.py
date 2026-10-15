"""Describe the most-overlapping eligible detection, without claiming a unique causal label."""
import argparse, collections, json, pathlib

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--run',type=pathlib.Path,required=True)
    a=ap.parse_args()
    out={'method':'For each C1 FN with eligible cached detections, describe the highest-IoU eligible candidate. This is observational; candidates can compete for multiple GT objects.',
        'subsets':{}}
    for filename in ['all_C1_FN','newly_missed']:
        events=[json.loads(s) for s in (a.run/(filename+'.jsonl')).read_text(encoding='utf-8').splitlines()]
        status=collections.Counter(); bands=collections.Counter(); joint=collections.Counter(); observable=collections.Counter()
        for e in events:
            if e['category']!='eligible_cached_box_not_emitted_as_eligible_raw_box': continue
            best=max(e['eligible_cached_candidates'],key=lambda x:x['iou'])
            score=best['score']; band='score_lt_0.6' if score<.6 else ('score_0.6_to_lt_0.7' if score<.7 else 'score_ge_0.7')
            state=best['status']; status[state]+=1; bands[band]+=1; joint[state+' / '+band]+=1
            if state=='below_birth_threshold': reason='best_eligible_candidate_below_birth_threshold'
            elif state=='new_unconfirmed' and not best.get('is_activated',False): reason='best_eligible_candidate_waiting_confirmation_or_removed'
            elif state=='unmatched' and score<.6: reason='best_eligible_low_score_candidate_not_associated'
            else: reason='best_eligible_candidate_association_or_duplicate_removal'
            observable[reason]+=1
        out['subsets'][filename]={'total_events':len(events),
            'eligible_cached_not_emitted':sum(status.values()),'best_candidate_status':dict(status),
            'best_candidate_score_bands':dict(bands),'best_candidate_status_and_score':dict(joint),
            'observed_subcategories_not_causal':dict(observable)}
    destination=a.run/'candidate_status_diagnosis.json'
    with destination.open('x',encoding='utf-8') as f: json.dump(out,f,ensure_ascii=False,indent=2)
    print(json.dumps(out,ensure_ascii=False,indent=2))

if __name__=='__main__': main()
