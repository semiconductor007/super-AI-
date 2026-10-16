"""Recompute downloaded sealed predictions, without rerunning or changing inference."""
import argparse, datetime, hashlib, json, os, pathlib, sys
import standard_metrics as m


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    state = {'pid': os.getpid(), 'command': [sys.executable, *sys.argv], 'started_at': now(), 'status': 'running'}
    try:
        manifest = read(a.input / 'manifest.json')
        assert manifest['name'] == 'basketball-internal-holdout'
        expected = read(a.raw / 'comparison.json')
        sealed = read(a.raw / 'predictions_sealed_before_GT.json')
        assert sealed['all_6_complete'] and not sealed['GT_content_parsed']
        protocol = read(a.raw / 'protocol.json')['frozen_protocol']
        # The transfer rewrites only manifest video paths to videos/<filename>.
        assert hashlib.sha256((a.input / 'manifest.json').read_bytes()).hexdigest() == protocol['original_holdout_manifest_sha256']
        assert hashlib.sha256((a.input / 'gt.jsonl').read_bytes()).hexdigest() == protocol['input_hashes']['gt.jsonl']
        CLEAR, Identity = m.setup(a.trackeval)
        clear = CLEAR({'THRESHOLD': .5, 'PRINT_CONFIG': False})
        identity = Identity({'THRESHOLD': .5, 'PRINT_CONFIG': False})
        m.check_adapter(clear, identity)
        truth = m.group(m.rows(a.input / 'gt.jsonl')); results = {}
        for label in ['B0', 'D1_A', 'D1_L2']:
            path = a.raw / (label + '_1/predictions.jsonl')
            assert hashlib.sha256(path.read_bytes()).hexdigest() == sealed['trials'][label + '_1']['prediction_sha256']
            predictions = m.group(m.rows(path)); cr = {}; ir = {}
            for video in manifest['videos']:
                vid = video['video_id']; data = m.data_for(truth[vid], predictions[vid], video['n_frames'])
                cr[vid] = clear.eval_sequence(data); ir[vid] = identity.eval_sequence(data)
                assert m.plain(cr[vid]) == expected[label]['videos'][vid]['CLEAR']
                assert m.plain(ir[vid]) == expected[label]['videos'][vid]['Identity']
            results[label] = {'CLEAR': m.plain(clear.combine_sequences(cr)),
                              'Identity': m.plain(identity.combine_sequences(ir))}
            assert results[label]['CLEAR'] == expected[label]['CLEAR']
            assert results[label]['Identity'] == expected[label]['Identity']
        (a.output / 'verification.json').write_text(json.dumps({
            'all_3_variants_8_videos_all_metrics_exactly_match_original': True,
            'frames_per_variant': 6000, 'metrics': results, 'inference_rerun': False,
            'not_a_new_independent_test': True}, ensure_ascii=False, indent=2), encoding='utf-8')
        state.update(status='completed', exit_code=0)
    except BaseException as error:
        state.update(status='failed', exit_code=1, error=repr(error)); raise
    finally:
        state['finished_at'] = now()
        (a.output / 'process.json').write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
    print('All 24 sequence scores and all three aggregate metric dictionaries match exactly', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['raw', 'input', 'trackeval', 'output']:
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    main(parser.parse_args())
