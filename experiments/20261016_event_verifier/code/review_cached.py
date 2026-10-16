"""Verify complete parent replay and collect label-free candidate bookkeeping."""
import sys,json
from common import ROOT,EXP,TASK,read,dump,sha,now

def main():
    output=EXP/'runs/cache_replay_v001'
    output.mkdir(parents=True,exist_ok=False);state=dict(status='running',started_at=now(),completed=0)
    dump(output/'run_status.json',state)
    try:
        sys.path.insert(0,str(TASK))
        from participant.event_verifier_v001.book import replay,candidate_book
        from participant.event_verifier_v001.features import make_features,NAMES
        import numpy as np
        base=ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A';rows=[];allpred=[]
        for p in sorted((base/'diagnostics').glob('*_events.json')):
            d=read(p);vid=p.name.removesuffix('_events.json');final=replay(d);book=candidate_book(d)
            features=make_features(d,d['processed_frames']);assert features.shape==(d['processed_frames'],len(NAMES))
            assert not features[-1,3],'No invented final ch1 ball observation'
            for event in final:allpred.append(dict(video_id=vid,**event))
            dump(output/(vid+'_book.json'),book)
            np.save(output/(vid+'_features.npy'),features,allow_pickle=False)
            rows.append(dict(video_id=vid,source_sha256=sha(p),frames=len(features),candidates=len(book),final=len(final)))
            state['completed']=len(rows);dump(output/'run_status.json',state)
        actual=[json.loads(line) for line in (base/'predictions.jsonl').read_text(encoding='utf-8').splitlines()]
        assert allpred==actual,'Complete replay differs from saved predictions/order'
        dump(EXP/'analysis/cache_replay.json',dict(status='ok',videos=len(rows),frames=sum(r['frames'] for r in rows),
            candidate_count=sum(r['candidates'] for r in rows),final_count=sum(r['final'] for r in rows),
            predictions_semantically_exact=True,features=NAMES,input_prediction_sha256=sha(base/'predictions.jsonl'),
            scoring='No new scoring or GT access; public-development diagnostics only',rows=rows))
        state.update(status='ok',exit_code=0,finished_at=now())
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        dump(output/'run_status.json',state);(output/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
