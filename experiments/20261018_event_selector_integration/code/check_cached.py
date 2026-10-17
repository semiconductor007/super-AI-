"""Verify integration parity, seal one public replay, then apply the frozen scorer."""
import hashlib
import importlib.util
import json
import sys
from collections import defaultdict
from pathlib import Path
from datetime import datetime, timezone, timedelta

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
OLD=ROOT/'experiments/20261016_event_verifier'
VERSION=EXP/'versions/v001'
TASK=VERSION/'participant/pingpang'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def stream(p):return [json.loads(line) for line in p.read_text(encoding='utf8').splitlines()]
def point(p):return {k:p[k] for k in ('frame_id','x','y')}


def main():
    import numpy as np
    import torch
    out=EXP/'runs/cached_v001';out.mkdir(parents=True,exist_ok=False)
    state=dict(status='running',started_at=now(),stage='immutable_source_and_integration_parity')
    dump(out/'run_status.json',state)
    try:
        frozen=read(EXP/'analysis/build_receipt.json')
        for rel,v in frozen['files'].items():assert sha(VERSION/rel)==v['sha256'],rel
        sys.path.insert(0,str(TASK))
        from participant.contact_pair_v001.runtime import Head
        from participant.contact_pair_v001.features import make_features
        from participant.contact_pair_v001.book import candidate_book
        # Match the complete parent process budget; no global MKLDNN changes.
        torch.set_num_threads(4)
        mkldnn_before=torch.backends.mkldnn.enabled
        head=Head()
        cache=OLD/'runs/pilot_v001_features'
        index=read(cache/'index.json');split=read(OLD/'analysis/split.json')
        parent=defaultdict(list)
        for p in stream(cache/'predictions.jsonl'):parent[p['video_id']].append(p)
        parity={}
        for role,reference in [('development','pair_selection_v003'),('confirmation','confirmation_selection_v001')]:
            entries=[r for r in index['segments'] if r['video_id'] in split[role]]
            records=(read(OLD/'analysis/development_books_v001/manifest.json')['records']
                     if role=='development' else read(OLD/'runs/confirmation_assets_v001/assets.json')['records'])
            geometry=defaultdict(dict)
            if role=='development':
                for p in read(OLD/'analysis/pair_support_v001.json')['pairs']:
                    q=p['new']['event'];geometry[p['segment_id']][(q['frame_id'],q['x'],q['y'])]=p['new']['e06_spatial_keep']
            actual=[];substitutions=0
            for r in entries:
                seg=r['segment_id'];path=cache/r['path'];assert sha(path)==r['sha256']
                with np.load(path,allow_pickle=False) as z:x=z['features'].copy()
                if role=='development':
                    path=cache/'features'/(seg+'_candidates.json')
                    # Manifest already seals every recovered original ledger.
                    identity=records[seg]
                    expected=identity.get('sha256',identity.get('ledger_sha256'))
                    if expected is not None:assert sha(path)==expected
                    book=read(path);spatial=geometry[seg]
                else:
                    record=records[seg];book=record['book']
                    spatial={(p['event']['frame_id'],p['event']['x'],p['event']['y']):p['kept'] for p in record['e06_geometry']}
                final,diag=head.select_cached(book,x,spatial,[point(p) for p in parent[seg]])
                actual.extend(dict(video_id=seg,**p) for p in final)
                substitutions+=len(diag['changes'])
            expected=stream(OLD/'runs'/reference/'predictions.jsonl')
            assert actual==expected,role+' production head/selector differs from frozen experiment'
            parity[role]=dict(segments=len(entries),outputs=len(actual),substitutions=substitutions,exact=True)
        assert torch.backends.mkldnn.enabled==mkldnn_before
        dump(out/'integration_parity.json',dict(roles=parity,torch_threads=4,
             parent_thread_budget_preserved=True,mkldnn_flags_restored=True,annotation_inputs_to_head=False))
        state['stage']='one_fixed_public_cached_replay';dump(out/'run_status.json',state)
        source=ROOT/'experiments/20261016_gap_speed/runs/full_v001/V2_A'
        inputs={p.name:dict(sha256=sha(p),bytes=p.stat().st_size) for p in sorted((source/'diagnostics').glob('*_events.json'))}
        assert len(inputs)==15
        dump(out/'input_manifest.json',dict(source=str(source),files=inputs,
             parent_predictions_sha256=sha(source/'predictions.jsonl'),build_receipt_sha256=sha(EXP/'analysis/build_receipt.json'),sealed_at=now()))
        parent=defaultdict(list)
        for p in stream(source/'predictions.jsonl'):parent[p['video_id']].append(p)
        predictions=[];changes=[];checks=[]
        for name,identity in inputs.items():
            path=source/'diagnostics'/name;assert sha(path)==identity['sha256'];d=read(path);vid=name.removesuffix('_events.json')
            n=d['processed_frames'];original=[point(p) for p in parent[vid]]
            assert original==d['z_gap_v001']['final_output']
            x=make_features(d,n)
            saved=OLD/'runs/cache_replay_v001'/(vid+'_features.npy')
            assert np.array_equal(x,np.load(saved,allow_pickle=False)),vid+' feature mismatch'
            final,diag=head.apply(d,n,1920,1080,25.,original)
            assert len(final)==len(original)
            predictions.extend(dict(video_id=vid,**p) for p in final)
            changes.extend(dict(video_id=vid,**c) for c in diag['changes'])
            checks.append(dict(video_id=vid,frames=n,outputs=len(final),substitutions=len(diag['changes']),features_exact=True))
        prediction_path=out/'predictions.jsonl'
        prediction_path.write_bytes(''.join(json.dumps(p,allow_nan=False)+'\n' for p in predictions).encode())
        dump(out/'decisions.json',changes)
        dump(out/'selection_receipt.json',dict(sealed_at=now(),predictions_sha256=sha(prediction_path),
             decisions_sha256=sha(out/'decisions.json'),changes=len(changes),videos=checks,
             parameters_changed_from_confirmation=False,new_training=0,full_inference_fps=None,
             timing='Cache replay only; no full video FPS claim'))
        # No public label or scorer import until output bytes have been sealed.
        state['stage']='fixed_public_regression_after_seal';dump(out/'run_status.json',state)
        scorer_path=ROOT/'experiments/20261017_gap_v002_submission/code/frozen_scorer.py'
        spec=importlib.util.spec_from_file_location('unchanged_public_scorer',scorer_path)
        scorer=importlib.util.module_from_spec(spec);spec.loader.exec_module(scorer)
        data=ROOT/'participant/pingpang/public_data'
        reports={}
        for name,pred in [('parent',source/'predictions.jsonl'),('candidate',prediction_path)]:
            r=scorer.evaluate(data/'manifest.json',data/'gt_public.jsonl',pred,source/'run_status.json')
            reports[name]=dict(accuracy_out_of_75=r['scores']['accuracy_out_of_75'],
                aggregate_event_metrics=r['aggregate_event_metrics'],per_angle=r['per_angle'],inputs=r['inputs'])
        dump(out/'public_regression.json',dict(evaluated_at=now(),arms=reports,changed_events=len(changes),
            scorer_sha256=sha(scorer_path),candidate_full_fps=None,candidate_total_score=None,
            note='Cached event accuracy only; inherited parent timing is not candidate FPS/total score',
            no_parameter_selection_from_public=True,official_hidden_score=None))
        state.update(status='ok',exit_code=0,finished_at=now())
        print(json.dumps(dict(parity=parity,changed_events=len(changes),arms=reports),ensure_ascii=False))
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        dump(out/'run_status.json',state)
        (out/'exit_code.txt').write_text(str(state['exit_code'])+'\n')


if __name__=='__main__':main()
