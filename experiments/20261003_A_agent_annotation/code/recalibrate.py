"""Recorded calibration repair: development probability range, no public tuning."""
import argparse,json
import numpy as np
from local_pilot import EXP,ROOT,dump,sha,now,examples,weak_eval,public_test

def main():
    args=argparse.ArgumentParser();args.add_argument('--scorer-dir',type=EXP.__class__,required=True);options=args.parse_args()
    previous=EXP/'runs/local_oracle_v1';out=EXP/'runs/local_oracle_calibration_v2'
    out.mkdir(parents=True,exist_ok=False)
    p=json.loads((EXP/'analysis/local_protocol.json').read_text(encoding='utf-8'))
    config=dict(created_at=now(),source_run='local_oracle_v1',new_training_runs=0,
        reason='Development true-class peaks mostly below original minimum 0.3; expand probability thresholds while freezing weights, architecture, loss, NMS and data.',
        threshold_grid=[.05,.075,.1,.125,.15,.175,.2,.225,.25,.275,.3],
        selection='maximum development annotated-region event micro F1, higher threshold wins ties',
        label_sha256=sha(EXP/'A_agent_labels.json'),public_not_used_for_selection=True,
        evaluation_quality='agent weak confirmation labels; public GT independent of agent but previously developed on by A0')
    dump(out/'config.json',config)
    scorer=options.scorer_dir
    results=[]
    for seed in p['config']['seed']:
        for sham in (False,True):
            name=f'{seed}_'+('shuffled' if sham else 'labelled');cp=previous/(name+'.npz');a=np.load(cp);w=[a['w'+str(i)] for i in range(4)]
            rows=examples(p)
            for r in rows:r['x']=(r['x']-a['mean'])/a['std']
            dev=[r for r in rows if r['p']['split']=='development_proxy']
            grid=[dict(threshold=t,metrics=weak_eval(dev,w,t)) for t in config['threshold_grid']]
            threshold=max(grid,key=lambda z:(z['metrics']['f1'],z['threshold']))['threshold']
            res=dict(seed=seed,shuffled_contact_types=sham,checkpoint_sha256=sha(cp),threshold=threshold,development_grid=grid)
            for split in ('train','development_proxy','confirmation_proxy'):res[split]=weak_eval([r for r in rows if r['p']['split']==split],w,threshold)
            # Match the initialization used in the original fit.
            rng=np.random.default_rng(seed);initial=[rng.normal(0,.1,(208,32)),np.zeros(32),rng.normal(0,.1,(32,3)),np.array([1.,-1.,-1.])]
            res['confirmation_untrained']=weak_eval([r for r in rows if r['p']['split']=='confirmation_proxy'],initial,threshold)
            if not sham:
                pub,pred=public_test(w,a['mean'],a['std'],threshold,scorer);res['public']=pub
                (out/(name+'_predictions.jsonl')).write_text(''.join(json.dumps(e)+'\n' for e in pred),encoding='utf-8',newline='\n')
            dump(out/(name+'_metrics.json'),res);results.append(res)
            print(json.dumps(dict(run=name,threshold=threshold,heldout_f1=res['confirmation_proxy']['f1'],public_accuracy=res.get('public',{}).get('candidate',{}).get('accuracy_out_of_75'))),flush=True)
    dump(out/'summary.json',dict(config=config,results=results,finished_at=now(),new_training_runs=0,production_ready=False))
    dump(out/'run_status.json',dict(status='ok',exit_code=0,public_cached_replays=3,full_official_inference_runs=0,finished_at=now()))

if __name__=='__main__':main()
