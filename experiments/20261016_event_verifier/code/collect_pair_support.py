"""Read verified cached geometry for fixed model-disagreement pairs; no inference."""
import importlib.util
import sys
from common import EXP, TASK, read, dump, sha, now, check_lock


def main():
    check_lock()
    request_path = EXP / 'analysis/pair_support_request_v001.json'
    request = read(request_path)
    index_path = EXP / 'runs/pilot_v001_features/index.json'
    assert sha(index_path) == request['cache_index_sha256']
    index = {r['segment_id']: r for r in read(index_path)['segments']}
    split = read(EXP / 'analysis/split.json')
    retained = read(EXP / 'analysis/pilot_v001_collection/retained_server_diagnostics.json')['files']
    source = TASK / 'participant/e06_v001/prior.py'
    spec = importlib.util.spec_from_file_location('fixed_e06_prior', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    rows = []
    for pair in request['pairs']:
        segment = pair['segment_id']
        assert index[segment]['video_id'] in split['development']
        path = EXP / ('runs/pilot_v001_features/diagnostics/' + segment + '_events.json')
        relative = path.relative_to(EXP).as_posix()
        assert sha(path) == retained[relative]['sha256']
        d = read(path)
        cfg = module.Config(**d['e06_config']) if d.get('e06_config') else module.Config()
        prior = d['e06']['prior']
        def ident(p):
            return p['frame_id'], p['x'], p['y']
        def contains(events, p):
            return any(ident(q) == ident(p) for q in events)
        result = dict(segment_id=segment, diagnostic_sha256=sha(path),
                      prior_usable=prior['usable'], prior_reason=prior['reason'],
                      prior_bounds=prior['bounds'])
        for name in ('old', 'new'):
            event = {k: pair[name][k] for k in ('frame_id', 'x', 'y')}
            kept, details = module.select([event], prior, cfg)
            stage = dict(e03_candidate=contains(d['e03']['candidates'], event),
                         combined_before_e06=contains(d['combined_before_filter'], event),
                         combo_after_e06=contains(d['combo_final_original'], event),
                         current_2d=contains(d['automatic_z']['current_2d'], event),
                         z_selected=contains(d['automatic_z']['events'], event),
                         final=contains(d['z_gap_v001']['final_output'], event))
            result[name] = dict(event=event, e06_spatial_keep=bool(kept),
                                e06_decision=details['decisions'][0], cached_stages=stage)
        rows.append(result)
    out = EXP / 'analysis/pair_support_v001.json'
    if out.exists():
        raise FileExistsError(out)
    dump(out, dict(collected_at=now(), request_sha256=sha(request_path),
                   scope='Cached fixed E06 geometry and historical membership; no revised selection rule',
                   script_sha256=sha(__file__), prior_source_sha256=sha(source),
                   confirmation_diagnostics_opened=0, model_forwards=0,
                   pairs=rows))
    print(dict(path=str(out), sha256=sha(out), pairs=len(rows)))


if __name__ == '__main__':
    main()
