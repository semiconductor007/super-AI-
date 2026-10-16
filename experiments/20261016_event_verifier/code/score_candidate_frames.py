"""Export label-free development candidate-frame scores using the fixed pilot seed.

This is an offline wiring check, not a coordinate selector or production policy.
"""
import json,sys
from collections import Counter
from common import EXP,TASK,read,dump,sha,check_lock,now

def score_frames(x,model,mean,std,names):
    import numpy as np,torch
    flags=('b0_candidate','e03_candidate','z_candidate','parent_selected')
    mask=np.any(x[:,[names.index(n) for n in flags]]!=0,axis=1)
    with torch.no_grad():p=torch.softmax(model((torch.from_numpy(x)-mean)/std),-1).numpy()
    return [dict(frame=int(f),landing_probability_given_contact=float(p[f,1]),
                 predicted_class=int(p[f].argmax()),
                 sources={n:bool(x[f,names.index(n)]) for n in flags}) for f in np.flatnonzero(mask)]

def main():
    import numpy as np,torch
    torch.set_num_threads(2);torch.backends.mkldnn.enabled=False
    sys.path.insert(0,str(TASK))
    from participant.event_verifier_v001.models import create
    from participant.event_verifier_v001.features import NAMES
    check_lock();out=EXP/'runs/candidate_frame_wiring_v001';out.mkdir(exist_ok=False)
    state=dict(status='running',started_at=now(),confirmation_features_opened=0,official_scoring=False)
    dump(out/'run_status.json',state)
    try:
        pilot=EXP/'runs/pilot_v001_pilot';cache=EXP/'runs/pilot_v001_features'
        checkpoint=pilot/'temporal_best.pth';expected=read(pilot/'comparison.json')['arms']['temporal']['checkpoint_sha256']
        assert sha(checkpoint)==expected
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert ck['seed']==20261016 and ck['protocol_sha256']==sha(EXP/'protocol.json')
        model=create('temporal',ck['features']);model.load_state_dict(ck['model_state_dict']);model.eval()
        index=read(cache/'index.json');assert index['features']==NAMES and index['status']=='ok'
        split=read(EXP/'analysis/split.json');rows=[];loaded=[]
        # Do not pass annotation events or unknown masks to the scoring function.
        for entry in index['segments']:
            if entry['video_id'] not in split['development']:continue
            path=cache/entry['path'];assert sha(path)==entry['sha256']
            with np.load(path,allow_pickle=False) as z:x=z['features'].copy()
            for r in score_frames(x,model,ck['mean'],ck['std'],NAMES):
                rows.append(dict(video_id=entry['video_id'],segment_id=entry['segment_id'],
                    canonical_frame=r['frame']+entry['canonical_offset'],**r))
            loaded.append(entry['segment_id'])
        stream=out/'candidate_scores.jsonl'
        stream.write_bytes(''.join(json.dumps(r)+'\n' for r in rows).encode())
        # Compare scores only after export; this previous report has contact labels.
        previous=read(EXP/'analysis/pilot_dev_v002_20261016.json')
        lookup={(r['segment_id'],r['frame']):r for r in rows};max_error=0.
        for r in previous['candidate_rows']:
            found=lookup[(r['segment_id'],r['frame'])]
            err=abs(found['landing_probability_given_contact']-r['landing_probability_given_contact']['temporal'])
            max_error=max(max_error,err);assert err<=1e-7
        selected=[r for r in rows if r['sources']['parent_selected']]
        coverage=dict(candidate_frames=len(rows),parent_selected_frames=len(selected),
            videos=len({r['video_id'] for r in rows}),loaded_segments=len(loaded),
            sources=dict(Counter(n for r in rows for n,b in r['sources'].items() if b)))
        receipt=dict(created_at=now(),scope='Development-only label-free frame scorer; outputs unchanged',
            checkpoint_sha256=expected,seed=20261016,checkpoint_epoch=ck['epoch'],
            script_sha256=sha(__file__),cache_index_sha256=sha(cache/'index.json'),
            score_stream_sha256=sha(stream),coverage=coverage,loaded_development_segments=loaded,
            confirmation_features_opened=0,matched_previous_labeled_candidate_frames=len(previous['candidate_rows']),
            max_score_error=max_error,official_score=None,full_inference_fps=None,
            production_policy_selected=False,coordinates_available=False,
            limitation='NPZ flags merge all coordinate hypotheses at the same frame. Raw per-coordinate candidate books remain on server; no event deletion/addition or ranking is implemented.',
            next_required_asset='runs/pilot_v001_features/features/*_candidates.json on server; retrieve in a future necessary server batch')
        dump(out/'receipt.json',receipt)
        state.update(status='ok',exit_code=0,finished_at=now())
        print(json.dumps(dict(coverage=coverage,compared=len(previous['candidate_rows']),max_error=max_error)))
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        dump(out/'run_status.json',state);(out/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
