"""Seal the corrected selector and confirmation access before opening features."""
from common import EXP, read, dump, sha, now, check_lock


def main():
    check_lock()
    output = EXP / 'analysis/confirmation_protocol_v001.json'
    request_path = EXP / 'analysis/confirmation_request_v001.json'
    if output.exists() or request_path.exists():
        raise FileExistsError('Confirmation already frozen')
    previous_path = EXP / 'analysis/pair_selection_protocol_v002.json'
    previous = read(previous_path)
    result_path = EXP / 'runs/pair_selection_v003/development_evaluation.json'
    assert read(result_path)['proceed_to_confirmation']
    index_path = EXP / 'runs/pilot_v001_features/index.json'
    split_path = EXP / 'analysis/split.json'
    entries = [r for r in read(index_path)['segments'] if r['video_id'] in read(split_path)['confirmation']]
    request = dict(frozen_at=now(), role='confirmation', cache_index_sha256=sha(index_path),
                   split_sha256=sha(split_path),
                   segments=[r['segment_id'] for r in entries],
                   videos=sorted({r['video_id'] for r in entries}),
                   scope='Frozen internal confirmation coordinate ledgers and original E06 spatial checks; no labels')
    dump(request_path, request)
    dump(output, dict(frozen_at=now(), role='confirmation', seed=previous['seed'],
        checkpoint_epoch=previous['checkpoint_epoch'], checkpoint_sha256=previous['checkpoint_sha256'],
        module_relative_path=previous['module_relative_path'], module_sha256=previous['module_sha256'],
        config=previous['config'],
        previous_protocol_sha256=sha(previous_path), development_result_sha256=sha(result_path),
        request_sha256=sha(request_path), cache_index_sha256=sha(index_path), split_sha256=sha(split_path),
        scope='One-shot grouped internal confirmation; historical source/model exposure prevents a wholly unseen-test claim',
        guard_checks='Same frozen confidence, context, source, geometry, uniqueness and separation conditions',
        evaluation=previous['evaluation'],
        prohibition='No checkpoint, threshold, source or guard selection from confirmation; failure retains parent'))
    print(dict(protocol_sha256=sha(output), segments=len(entries), videos=len(request['videos'])))


if __name__ == '__main__':
    main()
