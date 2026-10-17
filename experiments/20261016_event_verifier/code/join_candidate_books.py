"""Verify fetched development ledgers and attach frozen conditional class scores.

No GT reads, model forward, event selection, coordinate regression or submission.
"""
import io
import json
import math
import tarfile
from collections import Counter
from pathlib import PurePosixPath
from common import EXP, read, dump, sha, now, check_lock


def main():
    check_lock()
    out = EXP / 'runs/candidate_coordinate_wiring_v001'
    out.mkdir(exist_ok=False)
    state = dict(status='running', started_at=now())
    dump(out / 'run_status.json', state)
    try:
        receipt = read(EXP / 'analysis/development_books_v001/receipt.json')
        archive = EXP / 'delivery/development_candidate_books_v001.tar.gz'
        assert sha(archive) == receipt['sha256']
        assert archive.stat().st_size == receipt['bytes']
        request_path = EXP / 'analysis/development_book_request.json'
        request = read(request_path)
        with tarfile.open(archive, 'r:gz') as tar:
            members = tar.getmembers()
            assert len({m.name for m in members}) == len(members)
            content = {}
            for m in members:
                p = PurePosixPath(m.name)
                assert m.isfile() and not p.is_absolute() and '..' not in p.parts
                assert '\\' not in m.name
                content[m.name] = tar.extractfile(m).read()
        manifest_key = 'analysis/development_books_v001/manifest.json'
        manifest = json.loads(content[manifest_key])
        assert manifest['request_sha256'] == sha(request_path)
        assert manifest['cache_index_sha256'] == request['cache_index_sha256']
        assert manifest['confirmation_books_opened'] == 0
        assert set(manifest['records']) == set(request['segments'])
        assert set(content) == {manifest_key} | {r['path'] for r in manifest['records'].values()}
        import hashlib
        for r in manifest['records'].values():
            data = content[r['path']]
            assert len(data) == r['bytes']
            assert hashlib.sha256(data).hexdigest() == r['sha256']
        # Refuse conflicting local assets. Equal bytes make verification restartable.
        for name, data in content.items():
            p = EXP / name
            if p.exists():
                assert p.read_bytes() == data, name
            else:
                p.parent.mkdir(parents=True, exist_ok=True)
                with p.open('xb') as stream:
                    stream.write(data)
        scored = EXP / 'runs/candidate_frame_wiring_v001'
        score_receipt = read(scored / 'receipt.json')
        score_path = scored / 'candidate_scores.jsonl'
        assert sha(score_path) == score_receipt['score_stream_sha256']
        assert score_receipt['seed'] == 20261016
        scores = [json.loads(s) for s in score_path.read_text(encoding='utf8').splitlines()]
        lookup = {(s['segment_id'], s['frame']): s for s in scores}
        assert len(lookup) == len(scores)
        assert set(score_receipt['loaded_development_segments']) == set(manifest['records'])
        joined = []
        seen_frames = set()
        stages = Counter()
        for segment in request['segments']:
            r = manifest['records'][segment]
            book = json.loads(content[r['path']])
            assert len(book) == r['hypotheses']
            for event in book:
                assert type(event['frame_id']) is int
                assert all(math.isfinite(event[k]) for k in ('x', 'y'))
                key = (segment, event['frame_id'])
                s = lookup[key]
                assert ('final' in event['stages']) == s['sources']['parent_selected']
                stages.update(event['stages'])
                seen_frames.add(key)
                joined.append(dict(segment_id=segment, candidate=event,
                    canonical_frame=s['canonical_frame'],
                    conditional_landing_score=s['landing_probability_given_contact'],
                    score_scope='Class evidence given contact; not existence or coordinate confidence'))
        assert seen_frames == set(lookup)
        assert len(joined) == receipt['hypotheses']
        parent_path = EXP / 'runs/pilot_v001_features/predictions.jsonl'
        segments = set(manifest['records'])
        parent = [json.loads(s) for s in parent_path.read_text(encoding='utf8').splitlines()
                  if json.loads(s)['video_id'] in segments]
        selected = {(r['segment_id'], r['candidate']['frame_id'],
                     r['candidate']['x'], r['candidate']['y'])
                    for r in joined if 'final' in r['candidate']['stages']}
        expected = {(p['video_id'], p['frame_id'], p['x'], p['y']) for p in parent}
        assert selected == expected and len(parent) == len(selected)
        stream_path = out / 'scored_coordinate_candidates.jsonl'
        stream_path.write_bytes(''.join(json.dumps(r, allow_nan=False) + '\n' for r in joined).encode())
        gaps = Counter()
        parent_frames = {}
        for p in parent:
            parent_frames.setdefault(p['video_id'], []).append(p['frame_id'])
        for r in joined:
            if 'final' in r['candidate']['stages']:
                continue
            frames = parent_frames.get(r['segment_id'], [])
            gap = min((abs(r['candidate']['frame_id'] - f) for f in frames), default=None)
            gaps['no_parent' if gap is None else 'under_10_frames' if gap < 10 else 'at_least_10_frames'] += 1
        dump(out / 'receipt.json', dict(created_at=now(), script_sha256=sha(__file__),
            scope='Exact development candidate coordinates and frozen first-seed class evidence',
            archive_sha256=sha(archive), score_stream_sha256=sha(score_path),
            joined_stream_sha256=sha(stream_path), books=len(manifest['records']),
            candidate_coordinates=len(joined), scored_frames=len(lookup),
            parent_events=len(parent), parent_coordinate_identity_exact=True,
            stages=dict(stages), unselected_distance_counts=dict(gaps),
            events_added=0, events_deleted=0, coordinates_changed=0,
            annotation_files_opened=0, confirmation_feature_files_opened=0,
            model_forwards=0, training_runs=0, official_score=None, full_inference_fps=None))
        state.update(status='ok', exit_code=0, finished_at=now())
        print(dict(status='ok', books=len(manifest['records']), hypotheses=len(joined),
                   exact_parent_events=len(parent), unselected_distance_counts=dict(gaps)))
    except BaseException as ex:
        state.update(status='failed', exit_code=1, finished_at=now(), error=repr(ex))
        raise
    finally:
        dump(out / 'run_status.json', state)
        (out / 'exit_code.txt').write_bytes((str(state['exit_code']) + '\n').encode())


if __name__ == '__main__':
    main()
