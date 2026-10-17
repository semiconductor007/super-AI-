"""Collect fixed-role ledgers and actual E06 geometry without reading labels."""
import importlib.util
import sys
from common import EXP, TASK, read, dump, sha, now, check_lock


def main():
    check_lock()
    request_path = EXP / 'analysis/confirmation_request_v001.json'
    request = read(request_path)
    assert request['role'] == 'confirmation'
    index_path = EXP / 'runs/pilot_v001_features/index.json'
    split_path = EXP / 'analysis/split.json'
    assert sha(index_path) == request['cache_index_sha256']
    assert sha(split_path) == request['split_sha256']
    entries = [r for r in read(index_path)['segments'] if r['video_id'] in read(split_path)['confirmation']]
    assert [r['segment_id'] for r in entries] == request['segments']
    retained = read(EXP / 'analysis/pilot_v001_collection/retained_server_diagnostics.json')['files']
    source = TASK / 'participant/e06_v001/prior.py'
    spec = importlib.util.spec_from_file_location('confirmation_e06_prior', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    sys.path.insert(0, str(TASK))
    from participant.event_verifier_v001.book import candidate_book
    records = {}
    for r in entries:
        name = r['segment_id']
        path = EXP / ('runs/pilot_v001_features/diagnostics/' + name + '_events.json')
        assert sha(path) == retained[path.relative_to(EXP).as_posix()]['sha256']
        book_path = EXP / ('runs/pilot_v001_features/features/' + name + '_candidates.json')
        d = read(path)
        book = read(book_path)
        assert book == candidate_book(d)
        cfg = module.Config(**d['e06_config']) if d.get('e06_config') else module.Config()
        kept, decisions = module.select(book, d['e06']['prior'], cfg)
        geometry = [dict(event={k: row['event'][k] for k in ('frame_id', 'x', 'y')},
                         kept=row['kept'], reason=row['reason']) for row in decisions['decisions']]
        records[name] = dict(book=book, e06_geometry=geometry,
                             ledger_sha256=sha(book_path), diagnostic_sha256=sha(path),
                             prior_usable=d['e06']['prior']['usable'])
    out = EXP / 'runs/confirmation_assets_v001'
    out.mkdir(exist_ok=False)
    dump(out / 'assets.json', dict(collected_at=now(), role='confirmation',
        request_sha256=sha(request_path), records=records, annotation_values_used=False))
    dump(out / 'receipt.json', dict(collected_at=now(), assets_sha256=sha(out / 'assets.json'),
        bytes=(out / 'assets.json').stat().st_size, request_sha256=sha(request_path),
        script_sha256=sha(__file__), books=len(records),
        hypotheses=sum(len(r['book']) for r in records.values()),
        annotation_values_used=False, model_forwards=0, training_runs=0))
    print(read(out / 'receipt.json'))


if __name__ == '__main__':
    main()
