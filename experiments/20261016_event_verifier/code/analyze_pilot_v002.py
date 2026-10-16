"""Development analysis v002: exactly match training argmax tie handling.

Preserves frozen analyze_pilot.py; no training/weights/threshold changed.
"""
import argparse,sys
from collections import Counter,defaultdict
from common import EXP,TASK,read,dump,sha,now

def metrics(rows):
    matrix=[[0,0],[0,0]]
    for r in rows:matrix[r['truth']][r['prediction']]+=1
    n=sum(sum(r) for r in matrix);f1=[]
    for i in (0,1):
        denominator=sum(matrix[i])+sum(row[i] for row in matrix)
        f1.append(2*matrix[i][i]/denominator if denominator else 0.)
    return dict(n=n,confusion=matrix,accuracy=sum(matrix[i][i] for i in (0,1))/n if n else None,conditional_macro_f1=sum(f1)/2)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--cache-run',required=True);parser.add_argument('--pilot-run',required=True)
    parser.add_argument('--output',required=True);a=parser.parse_args()
    output=EXP/'analysis'/a.output
    if output.exists():raise FileExistsError(output)
    import numpy as np,torch
    torch.set_num_threads(2);torch.backends.mkldnn.enabled=False
    sys.path.insert(0,str(TASK))
    from participant.event_verifier_v001.models import create
    from participant.event_verifier_v001.features import NAMES
    from participant.event_verifier_v001.interval_loss import clusters,KINDS
    cache=EXP/'runs'/a.cache_run;pilot=EXP/'runs'/a.pilot_run;split=read(EXP/'analysis/split.json')
    index=read(cache/'index.json');trained=read(pilot/'comparison.json')
    if index['protocol_sha256']!=sha(EXP/'protocol.json'):raise ValueError('Protocol changed')
    if read(pilot/'run_status.json')['status']!='pilot_completed':raise ValueError('Incomplete pilot')
    classifiers={};checkpoint_hashes={}
    for arm in ('linear','temporal'):
        ckpath=pilot/(arm+'_best.pth');h=sha(ckpath)
        if h!=trained['arms'][arm]['checkpoint_sha256']:raise ValueError('Checkpoint changed')
        ck=torch.load(ckpath,map_location='cpu',weights_only=True)
        if ck['protocol_sha256']!=sha(EXP/'protocol.json'):raise ValueError('Checkpoint provenance mismatch')
        model=create(arm,ck['features']);model.load_state_dict(ck['model_state_dict'],strict=True);model.eval()
        classifiers[arm]=(model,ck['mean'],ck['std']);checkpoint_hashes[arm]=h
    rows=[];candidate_rows=[];coverage=Counter();loaded=[]
    for r in index['segments']:
        if r['video_id'] not in split['development']:continue
        p=cache/r['path']
        if sha(p)!=r['sha256']:raise ValueError('Feature changed')
        with np.load(p,allow_pickle=False) as z:x=z['features'].copy()
        loaded.append(r['segment_id']);groups,excluded=clusters(r['events'],r['unknown_frames'])
        included={e['event_id'] for g in groups for e in g['events']};probs={}
        with torch.no_grad():
            for arm,(model,mean,std) in classifiers.items():probs[arm]=torch.softmax(model((torch.from_numpy(x)-mean)/std),-1).numpy()
        active=[]
        for event in r['events']:
            if event['event_id'] not in included:continue
            frames=sorted(set(event['canonical_frames'])-set(r['unknown_frames']));truth=KINDS[event['kind']]
            active.append((event,frames,truth));coverage['supervised_development_events']+=1
            observed=int(x[frames,NAMES.index('observed')].sum());coverage['events_with_no_in_bag_ball_observation']+=observed==0
            sources={name:bool(x[frames,NAMES.index(name)].any()) for name in ('b0_candidate','e03_candidate','z_candidate','parent_selected')}
            parent_prediction=int(sources['parent_selected'])
            values={arm:float(p[frames,1].mean()) for arm,p in probs.items()}
            guesses={arm:int(p[frames].mean(0).argmax()) for arm,p in probs.items()}
            rows.append(dict(video_id=r['video_id'],segment_id=r['segment_id'],event_id=event['event_id'],truth=truth,frames=frames,
                observed_frames=observed,parent_interval_proxy=parent_prediction,landing_probability_given_contact=values,predicted_class=guesses,sources=sources,
                scope='Known-interval classification; event time supplied for diagnostic, not independent localization'))
        for f in range(len(x)):
            if not any(x[f,NAMES.index(name)] for name in ('b0_candidate','e03_candidate','z_candidate')):continue
            matches=[(e,truth) for e,frames,truth in active if f in frames]
            labels={truth for _,truth in matches}
            if len(labels)!=1:
                coverage['candidate_frames_without_unambiguous_contact_label']+=1;continue
            candidate_rows.append(dict(video_id=r['video_id'],segment_id=r['segment_id'],frame=f,truth=next(iter(labels)),
                event_ids=[e['event_id'] for e,_ in matches],parent_selected=bool(x[f,NAMES.index('parent_selected')]),
                predicted_class={arm:int(p[f].argmax()) for arm,p in probs.items()},
                landing_probability_given_contact={arm:float(p[f,1]) for arm,p in probs.items()}))
    result=dict(checked_at=now(),scope='Development-only conditional contact and labeled-candidate diagnostics; no full-video precision/F1 or official score',
        loaded_development_segments=loaded,confirmation_feature_files_opened=0,checkpoint_sha256=checkpoint_hashes,coverage=dict(coverage),
        known_interval_parent_proxy=metrics([dict(truth=r['truth'],prediction=r['parent_interval_proxy']) for r in rows]),
        models={},event_rows=rows,candidate_rows=candidate_rows)
    for arm in classifiers:
        event_metrics=metrics([dict(truth=r['truth'],prediction=r['predicted_class'][arm]) for r in rows])
        candidate_metrics=metrics([dict(truth=r['truth'],prediction=r['predicted_class'][arm]) for r in candidate_rows])
        losses=[r for r in candidate_rows if r['truth']==1 and r['landing_probability_given_contact'][arm]<=.1]
        hits=[r for r in candidate_rows if r['truth']==0 and r['landing_probability_given_contact'][arm]<=.1]
        result['models'][arm]=dict(known_interval=event_metrics,labeled_candidate_frames=candidate_metrics,
            fixed_0_9_hit_diagnostic=dict(true_bounce_frames_wrongly_called_hit=len(losses),hit_frames_called_hit=len(hits),
                unsafe_bounce_examples=losses[:10],policy='Diagnostic only; .9 was not selected for production and is not a calibrated full-video probability'))

        if event_metrics['confusion']!=trained['arms'][arm]['development']['confusion']:raise ValueError('Development reproduction differs: '+arm)
    dump(output,result);print({k:v for k,v in result.items() if k not in ('event_rows','candidate_rows','loaded_development_segments')})

if __name__=='__main__':main()
