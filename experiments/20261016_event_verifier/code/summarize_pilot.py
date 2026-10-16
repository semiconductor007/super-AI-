"""Summarize the three fixed development pilots without reading confirmation features."""
from collections import Counter
from statistics import mean
from common import EXP,read,dump,sha,now,check_lock

check_lock()
seeds=(20261016,20261017,20261018)
results=[];identities={};input_hashes={}
for seed in seeds:
    run='pilot_v001_pilot' if seed==seeds[0] else 'pilot_v001_seed'+str(seed)
    base=EXP/'runs'/run;path=EXP/'analysis'/('pilot_dev_v002_'+str(seed)+'.json')
    report=read(path);trained=read(base/'comparison.json');identity=read(base/'data_identity.json')
    assert report['confirmation_feature_files_opened']==identity['confirmation_features_loaded']==0
    input_hashes[str(path.relative_to(EXP))]=sha(path)
    assert read(base/'run_status.json')['exit_code']==0
    identities[str(seed)]=dict(run=run,checkpoint_sha256=report['checkpoint_sha256'],
        data_identity_sha256=sha(base/'data_identity.json'))
    for arm in ('linear','temporal'):
        value=report['models'][arm];candidate=report['candidate_rows'];events=report['event_rows']
        assert value['known_interval']['confusion']==trained['arms'][arm]['development']['confusion']
        selected=[r for r in candidate if r['parent_selected']]
        veto=[r for r in selected if r['landing_probability_given_contact'][arm]<=.1]
        by_group={}
        for group in sorted({r['video_id'].split('_')[0] for r in events}):
            subset=[r for r in events if r['video_id'].split('_')[0]==group]
            by_group[group]=dict(events=len(subset),accuracy=mean(r['predicted_class'][arm]==r['truth'] for r in subset))
        results.append(dict(seed=seed,arm=arm,best_epoch=trained['arms'][arm]['best_epoch'],
            steps=trained['arms'][arm]['steps'],elapsed_sec=trained['arms'][arm]['elapsed_sec'],
            known_interval=value['known_interval'],labeled_candidate_frames=value['labeled_candidate_frames'],
            fixed_high_hit_diagnostic=value['fixed_0_9_hit_diagnostic'],
            parent_selected_labeled_frames=dict(total=len(selected),counts_by_truth=dict(Counter(r['truth'] for r in selected)),
                high_hit_frames=len(veto),high_hit_counts_by_truth=dict(Counter(r['truth'] for r in veto))),
            original_directory_group_accuracy=by_group))
first=read(EXP/'analysis/pilot_dev_v002_20261016.json');events=first['event_rows'];candidate=first['candidate_rows']
coverage={}
for truth,kind in ((0,'racket_hit'),(1,'landing')):
    selected=[r for r in events if r['truth']==truth]
    unique={(r['segment_id'],event) for r in candidate if r['truth']==truth for event in r['event_ids']}
    coverage[kind]=dict(eligible_events=len(selected),events_without_in_interval_ball_observation=sum(r['observed_frames']==0 for r in selected),
        source_present_inside_known_interval={name:sum(r['sources'][name] for r in selected) for name in selected[0]['sources']},
        events_with_unambiguous_labeled_candidate_frame=len(unique))
out=dict(created_at=now(),scope='Internal grouped development conditional classification only; not official contact F1/score/FPS',
    real_training_runs=6,epochs_each=80,total_epochs=480,execution_source_commit=read(EXP/'analysis/server_sync_v001/receipt.json')['execution_source_commit'],
    primary_predeclared_seed=seeds[0],best_seed_selection=False,confirmation_evaluated=False,public_scoring=False,
    majority=trained['majority_control'],known_interval_parent_proxy=first['known_interval_parent_proxy'],
    coverage=coverage,unlabeled_or_ambiguous_candidate_frames=first['coverage']['candidate_frames_without_unambiguous_contact_label'],
    identities=identities,results=results,analysis_input_sha256=input_hashes,
    analysis_script_sha256=sha(EXP/'code/analyze_pilot_v002.py'),archive=read(EXP/'delivery/pilot_v001_results_receipt.json'),
    retained_v002_delivery='Existing 85.17 development delivery unchanged',
    next_gate='Freeze one candidate integration using predeclared pilot seed; test candidate-time choices and fallback before confirmation/public regression; no hard probability veto accepted')
out['mean_conditional_macro_f1']={arm:mean(r['known_interval']['conditional_macro_f1'] for r in results if r['arm']==arm) for arm in ('linear','temporal')}
target=EXP/'analysis/pilot_summary.json'
if target.exists():raise FileExistsError(target)
dump(target,out)
print({k:out[k] for k in ('real_training_runs','total_epochs','mean_conditional_macro_f1','coverage')})
