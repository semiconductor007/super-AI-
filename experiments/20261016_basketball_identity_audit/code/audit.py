"""Diagnostic only: identity fragmentation and filtered-detector observability, never a submission."""
import argparse, collections, datetime, hashlib, json, os, pathlib, sys
import numpy as np
from scipy.optimize import linear_sum_assignment
import standard_metrics as m

def save(p,x): p.write_text(json.dumps(m.plain(x),ensure_ascii=False,indent=2),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main(a):
    a.output.mkdir(parents=True,exist_ok=False)
    proc={'pid':os.getpid(),'started_at':datetime.datetime.now().astimezone().isoformat(),'command':[sys.executable,*sys.argv]}; save(a.output/'process.json',proc)
    try:
        manifest=json.loads((a.input/'manifest.json').read_text(encoding='utf-8')); assert manifest['name']=='basketball-internal-dev'
        gt=m.group(m.rows(a.input/'gt.jsonl')); predictions=m.group(m.rows(a.pred)); cache=m.rows(a.cache)
        dc=collections.defaultdict(dict)
        for r in cache: dc[r['video_id']][r['frame_id']]=r['detections']
        CLEAR,Identity=m.setup(a.trackeval); clear=CLEAR({'THRESHOLD':.5,'PRINT_CONFIG':False}); ident=Identity({'THRESHOLD':.5,'PRINT_CONFIG':False})
        cr={}; ir={}; report={}; oracle_cr={}; oracle_ir={}; links=[]
        for v in manifest['videos']:
            vid=v['video_id']; pred=predictions[vid]; truth=gt[vid]; n=v['n_frames']; data=m.data_for(truth,pred,n)
            cr[vid]=clear.eval_sequence(data); ir[vid]=ident.eval_sequence(data)
            counts=collections.defaultdict(collections.Counter); trackrows=collections.defaultdict(list); matched=[]; unmatched=[]; oracle=collections.defaultdict(list)
            detector_hits=0; detector_unmatched_gt=0; unique_best_scores=[]
            for f in range(n):
                t=truth[f]; p=pred[f]; sim=m.similarities(t,p)
                used=set(); ptog={}
                if sim.size:
                    rr,cc=linear_sum_assignment(-(sim>=.5).astype(float)*1000-sim)
                    for gi,pi in zip(rr,cc):
                        if sim[gi,pi]<.5: continue
                        counts[p[pi]['track_id']][t[gi]['track_id']]+=1; used.add(pi); ptog[pi]=t[gi]['track_id']
                        matched.append({'frame_id':f,'gt_id':t[gi]['track_id'],'pred_id':p[pi]['track_id'],'iou':float(sim[gi,pi])})
                for pi,row in enumerate(p):
                    trackrows[row['track_id']].append(row)
                    # Oracle per-frame relabeling is an unattainable diagnostic bound.
                    oracle[f].append({**row,'track_id':ptog.get(pi,100000+row['track_id'])})
                d=[{'bbox':r[:4],'score':r[4]} for r in dc[vid][f]]; ds=m.similarities(t,d)
                dh=set()
                if ds.size:
                    rr,cc=linear_sum_assignment(-(ds>=.5).astype(float)*1000-ds)
                    for gi,di in zip(rr,cc):
                        if ds[gi,di]<.5: continue
                        detector_hits+=1; dh.add(gi); unique_best_scores.append(d[di]['score'])
                detector_unmatched_gt+=len(t)-len(dh)
            rows=[]; majority={}
            for tid,seq in trackrows.items():
                hits=counts[tid]; length=len(seq); total=sum(hits.values()); gid,nhits=hits.most_common(1)[0] if hits else (None,0)
                majority[tid]=gid
                rows.append({'pred_id':tid,'frames':length,'start':seq[0]['frame_id'],'end':seq[-1]['frame_id'],
                    'majority_GT':gid,'matched':total,'majority_hits':nhits,'matched_purity':nhits/total if total else None,
                    'GT_distribution':dict(hits),'first_bbox':seq[0]['bbox'],'last_bbox':seq[-1]['bbox']})
            targets=[]
            for gid in sorted({r['track_id'] for seq in truth.values() for r in seq}):
                tids=sorted((r for r in rows if r['majority_GT']==gid),key=lambda r:r['start'])
                targets.append({'gt_id':gid,'GT_boxes':sum(r['track_id']==gid for seq in truth.values() for r in seq),
                    'majority_fragments':len(tids),'pred_ids':[r['pred_id'] for r in tids],
                    'largest_fragment_hits':max([r['majority_hits'] for r in tids] or [0]),'fragment_hits_sum':sum(r['majority_hits'] for r in tids)})
                for prev,next_ in zip(tids,tids[1:]):
                    gap=next_['start']-prev['end']; ab=np.asarray(prev['last_bbox']); bb=np.asarray(next_['first_bbox']); h=(ab[3]-ab[1]+bb[3]-bb[1])/2
                    distance=float(np.linalg.norm((ab[:2]+ab[2:]-bb[:2]-bb[2:])/2)/max(h,1))
                    links.append({'video_id':vid,'GT':gid,'from':prev['pred_id'],'to':next_['pred_id'],'gap':gap,'normalized_center_distance':distance,
                        'from_hits':prev['majority_hits'],'to_hits':next_['majority_hits']})
            bound=m.data_for(truth,oracle,n); oracle_cr[vid]=clear.eval_sequence(bound); oracle_ir[vid]=ident.eval_sequence(bound)
            report[vid]={'CLEAR':cr[vid],'Identity':ir[vid],'filtered_detector_one_to_one_hits':detector_hits,'filtered_detector_FN':detector_unmatched_gt,
                'filtered_detector_recall':detector_hits/data['num_gt_dets'],'matched_score_quantiles':np.quantile(unique_best_scores,[0,.1,.25,.5,.75,.9,1]).tolist(),
                'pred_ids':len(rows),'GT_ids':len(targets),'matched_pairs':len(matched),'majority_hits_sum':sum(r['majority_hits'] for r in rows),
                'mixed_tracks_at_least10_hits_each_two_GT':sum(sum(x>=10 for x in counts[r['pred_id']].values())>=2 for r in rows),
                'pure_tracks_90pct_of_matched':sum((r['matched_purity'] or 0)>=.9 for r in rows),'tracks':rows,'GT_fragments':targets,
                'oracle_perframe_relabel_BOUND_NOT_ALGORITHM':{'CLEAR':oracle_cr[vid],'Identity':oracle_ir[vid]}}
            print('audit',vid,'IDF1',ir[vid]['IDF1'],'det recall',report[vid]['filtered_detector_recall'],'track ids',len(rows),flush=True)
        summary={'real':{'CLEAR':clear.combine_sequences(cr),'Identity':ident.combine_sequences(ir)},
            'oracle_perframe_relabel_BOUND_NOT_ALGORITHM':{'CLEAR':clear.combine_sequences(oracle_cr),'Identity':ident.combine_sequences(oracle_ir)},
            'filtered_detector_hits':sum(r['filtered_detector_one_to_one_hits'] for r in report.values()),'filtered_detector_FN':sum(r['filtered_detector_FN'] for r in report.values()),
            'pred_ids':sum(r['pred_ids'] for r in report.values()),'GT_ids':sum(r['GT_ids'] for r in report.values()),
            'majority_hits_sum':sum(r['majority_hits_sum'] for r in report.values()),
            'mixed_tracks_at_least10_hits_each_two_GT':sum(r['mixed_tracks_at_least10_hits_each_two_GT'] for r in report.values()),
            'pure_tracks_90pct_of_matched':sum(r['pure_tracks_90pct_of_matched'] for r in report.values()),
            'scope':'dev diagnostic; GT oracles never used at inference or selected as candidate; no holdout access',
            'hashes':{str(p):sha(p) for p in [a.input/'manifest.json',a.input/'gt.jsonl',a.pred,a.cache,pathlib.Path(__file__)]}}
        save(a.output/'summary.json',summary); save(a.output/'videos.json',report); save(a.output/'fragment_gap_examples.json',links)
        print(json.dumps(m.plain(summary),ensure_ascii=False,indent=2),flush=True); proc['exit_code']=0
    except BaseException: proc['exit_code']=1; raise
    finally: proc['finished_at']=datetime.datetime.now().astimezone().isoformat(); save(a.output/'process.json',proc)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for n in ['input','pred','cache','trackeval','output']: ap.add_argument('--'+n,type=pathlib.Path,required=True)
    main(ap.parse_args())
