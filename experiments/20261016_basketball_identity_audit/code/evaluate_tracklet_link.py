"""One frozen training-side linking pilot; compute GT diagnostics only after writing the candidate."""
import argparse,collections,datetime,hashlib,json,os,pathlib,sys
import numpy as np
from scipy.optimize import linear_sum_assignment
import standard_metrics as m

def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def quantiles(values):
    return {'n':len(values),'quantiles_0_10_50_90_95_99_100':np.quantile(values,[0,.1,.5,.9,.95,.99,1]).tolist() if values else []}

def main(a):
    a.output.mkdir(parents=True,exist_ok=False); sys.path.insert(0,str(a.task_root.resolve()))
    state={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}
    save(a.output/'process.json',state)
    try:
        from participant.bb_tracklet_link_v1.linker import link_tracklets,candidate_matrix
        manifest=read(a.input/'manifest.json'); assert manifest['name']=='basketball-train-calibration-tracking'
        assert read(a.features/'process.json')['exit_code']==read(a.reference/'process.json')['exit_code']==0
        proof=read(a.features/'verification.json'); source=read(a.features/'protocol.json'); assert proof['decoded_frames']==9000 and not proof['GT_opened']
        predictions=a.reference/'predictions.jsonl'
        for p in [predictions,a.input/'manifest.json']: assert source['hashes'][str(p)]==sha(p)
        for name,digest in proof['files'].items(): assert sha(a.features/name)==digest
        config=read(a.config); tracks=read(a.features/'tracklets.json'); features=np.load(a.features/'features.npz')['features']
        assert features.shape==(proof['samples'],512) and len(tracks)==proof['tracks']
        frozen={str(p):sha(p) for p in [predictions,a.input/'manifest.json',a.input/'gt.jsonl',a.config,
            a.features/'tracklets.json',a.features/'features.npz',pathlib.Path(__file__),
            a.task_root/'participant/bb_tracklet_link_v1/linker.py']}
        save(a.output/'protocol.json',{'config':config,'hashes':frozen,'calibration_only':True,'holdout_used':False,
            'GT_used_to_generate_links':False,'runtime_claimed':False,'our_training_runs':0})
        # Meaningful graph invariants: overlap and cross-video observations cannot be joined.
        example=[{'video_id':'one','track_id':2,'start':0,'end':9,'length':10,'samples':[0]},
            {'video_id':'one','track_id':7,'start':15,'end':24,'length':10,'samples':[1]}]
        parent,_=link_tracklets(example,np.asarray([[1.,0.],[1.,0.]],np.float32),config); assert parent==[0,0]
        overlap=[dict(r) for r in example]; overlap[1]['start']=8
        assert link_tracklets(overlap,np.asarray([[1.,0.],[1.,0.]],np.float32),config)[0]==[0,1]
        separate=[dict(r) for r in example]; separate[1]['video_id']='two'
        assert link_tracklets(separate,np.asarray([[1.,0.],[1.,0.]],np.float32),config)[0]==[0,1]
        parents,edges=link_tracklets(tracks,features,config)
        table={(r['video_id'],r['track_id']):i for i,r in enumerate(tracks)}; original=m.rows(predictions)
        assert len(table)==len(tracks)
        output=a.output/'predictions.jsonl'
        with output.open('x',encoding='utf-8') as stream:
            for row in original:
                index=table[(row['video_id'],row['track_id'])]; canonical=tracks[parents[index]]
                assert canonical['video_id']==row['video_id']
                stream.write(json.dumps({**row,'track_id':canonical['track_id']},ensure_ascii=False)+'\n')
        save(a.output/'links_without_GT.json',edges)
        # No GT content is opened until links and all predictions have been frozen.
        from core.types import VideoMeta
        from validate import validate_predictions
        valid=validate_predictions(output,[VideoMeta.from_entry(v) for v in manifest['videos']]); assert valid['n_errors']==valid['n_warnings']==0
        truth=m.group(m.rows(a.input/'gt.jsonl')); baseline=m.group(original); candidate=m.group(m.rows(output))
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); identity=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False}); m.check_adapter(clear,identity)
        variants={}
        for label,rows in [('A',baseline),('L1',candidate)]:
            cr={}; ir={}
            for video in manifest['videos']:
                vid=video['video_id']; data=m.data_for(truth[vid],rows[vid],video['n_frames'])
                cr[vid]=clear.eval_sequence(data); ir[vid]=identity.eval_sequence(data)
            variants[label]={'CLEAR':clear.combine_sequences(cr),'Identity':identity.combine_sequences(ir),
                'videos':{vid:{'CLEAR':cr[vid],'Identity':ir[vid]} for vid in cr}}
        prior=read(a.reference/'metrics.json'); assert all(variants['A'][key]==prior[key] for key in ['CLEAR','Identity'])
        save(a.output/'comparison.json',{'variants':variants,'scope':'fixed6 training-side cal games, standard diagnostics only'})
        # Pair labels below are approximate audit labels, never selection inputs.
        counts=[collections.Counter() for _ in tracks]
        for video in manifest['videos']:
            vid=video['video_id']
            for f in range(video['n_frames']):
                gt,pr=truth[vid][f],baseline[vid][f]; sim=m.similarities(gt,pr)
                if not sim.size: continue
                rr,cc=linear_sum_assignment(-(sim>=.5).astype(float)*1000-sim)
                for i,j in zip(rr,cc):
                    if sim[i,j]>=.5: counts[table[(vid,pr[j]['track_id'])]][gt[i]['track_id']]+=1
        labels=[]
        for counter in counts:
            top=counter.most_common(1)
            labels.append(top[0][0] if top and top[0][1]>=10 and top[0][1]/sum(counter.values())>=.9 else None)
        scores,eligible,_=candidate_matrix(tracks,features,config); positive=[]; negative=[]; unknown=0
        for i,j in zip(*np.nonzero(eligible)):
            if labels[i] is None or labels[j] is None: unknown+=1
            elif labels[i]==labels[j]: positive.append(float(scores[i,j]))
            else: negative.append(float(scores[i,j]))
        audited=[]
        for edge in edges:
            i,j=edge['from_index'],edge['to_index']; known=labels[i] is not None and labels[j] is not None
            audited.append({**edge,'video_id':tracks[i]['video_id'],'from_id':tracks[i]['track_id'],'to_id':tracks[j]['track_id'],
                'pure_majority_pair_label':bool(labels[i]==labels[j]) if known else None})
        save(a.output/'pair_diagnostics.json',{'positive':quantiles(positive),'negative':quantiles(negative),'unresolved_candidate_pairs':unknown,
            'selected':audited,'note':'Majority labels exclude mixed/unmatched tracks from binary pair counts; use full MOT comparison as outcome'})
        assert all(sha(pathlib.Path(p))==digest for p,digest in frozen.items())
        save(a.output/'verification.json',{'link_count':len(edges),'all_prediction_boxes_and_frames_preserved':True,
            'schema':valid,'graph_known_answers_passed':True,'GT_used_in_linking':False,'holdout_used':False})
        print(json.dumps(m.plain({k:{'IDF1':v['Identity']['IDF1'],'MOTA':v['CLEAR']['MOTA'],'FN':v['CLEAR']['CLR_FN'],
            'FP':v['CLEAR']['CLR_FP'],'IDSW':v['CLEAR']['IDSW']} for k,v in variants.items()}),indent=2),flush=True)
        print('selected links',len(edges),flush=True); state['exit_code']=0
    except BaseException: state['exit_code']=1; raise
    finally:
        state['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',state)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['task-root','input','features','reference','config','trackeval','output']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
