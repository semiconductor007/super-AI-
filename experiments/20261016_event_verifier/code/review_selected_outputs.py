"""Join fixed development frame scores to exact parent output coordinates.

Shadow metadata only: no event selection, timing change, or coordinate regression.
"""
import json
from common import EXP,read,dump,sha,now,check_lock

def main():
    check_lock();out=EXP/'runs/selected_output_wiring_v001';out.mkdir(exist_ok=False)
    state=dict(status='running',started_at=now())
    dump(out/'run_status.json',state)
    try:
        scored=EXP/'runs/candidate_frame_wiring_v001';source=EXP/'runs/pilot_v001_features/predictions.jsonl'
        receipt=read(scored/'receipt.json');score_path=scored/'candidate_scores.jsonl'
        assert receipt['seed']==20261016 and sha(score_path)==receipt['score_stream_sha256']
        scores=[json.loads(s) for s in score_path.read_text(encoding='utf-8').splitlines()]
        lookup={(r['segment_id'],r['frame']):r for r in scores}
        assert len(lookup)==len(scores)
        segments=set(receipt['loaded_development_segments'])
        original=[];joined=[]
        with source.open(encoding='utf-8') as stream:
            for line in stream:
                event=json.loads(line)
                if event['video_id'] not in segments:continue
                r=lookup[(event['video_id'],event['frame_id'])]
                assert r['sources']['parent_selected']
                original.append(event)
                joined.append(dict(parent_event=event,canonical_frame=r['canonical_frame'],
                    conditional_landing_score=r['landing_probability_given_contact'],
                    score_scope='Given a contact, class evidence only; no veto or coordinate prediction',
                    sources=r['sources']))
        expected={(r['segment_id'],r['frame']) for r in scores if r['sources']['parent_selected']}
        actual={(r['video_id'],r['frame_id']) for r in original}
        assert len(original)==len(actual) and actual==expected
        assert [r['parent_event'] for r in joined]==original
        target=out/'scored_parent_events.jsonl'
        target.write_bytes(''.join(json.dumps(r)+'\n' for r in joined).encode())
        assert [json.loads(s)['parent_event'] for s in target.read_text(encoding='utf-8').splitlines()]==original
        dump(out/'receipt.json',dict(created_at=now(),scope='Development shadow wiring; not a new submission',
            parent_event_count=len(original),exact_coordinate_and_order_preservation=True,
            candidate_score_stream_sha256=sha(score_path),parent_prediction_stream_sha256=sha(source),
            shadow_stream_sha256=sha(target),script_sha256=sha(__file__),
            unchanged_source_lock_sha256=sha(EXP/'analysis/source_lock.json'),
            confirmation_feature_files_opened=0,events_added=0,events_deleted=0,coordinates_changed=0,
            candidate_coordinate_ledger_still_required=True,official_score=None,full_inference_fps=None))
        state.update(status='ok',exit_code=0,finished_at=now());print({'joined_events':len(original),'coordinates_and_order':'exact'})
    except BaseException as ex:
        state.update(status='failed',exit_code=1,error=repr(ex),finished_at=now());raise
    finally:
        dump(out/'run_status.json',state);(out/'exit_code.txt').write_bytes((str(state['exit_code'])+'\n').encode())

if __name__=='__main__':main()
