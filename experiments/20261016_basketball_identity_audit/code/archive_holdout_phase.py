"""Archive verified original holdout receipts, keeping bulk predictions outside Git."""
import argparse, hashlib, json, pathlib, re, shutil, datetime


def read(p):
    return json.loads(p.read_text(encoding='utf-8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main(a):
    raw = a.source / 'GPU_holdout_v1'
    assert read(a.source / 'download_verification.json')['all_member_SHA_exact']
    state = read(raw / 'process.json')
    assert state['completed'] == 6
    known_summary_failure = state['status'] == 'failed' and state['exit_code'] == 1 and state.get('error') == "TypeError('Object of type bool_ is not JSON serializable')"
    assert known_summary_failure or (state['status'] == 'completed' and state['exit_code'] == 0)
    sealed = read(raw / 'predictions_sealed_before_GT.json')
    assert sealed['all_6_complete'] and not sealed['GT_content_parsed']
    assert sealed['runtime_and_inputs_unchanged']
    post = read(a.source / 'postflight.json')
    assert not post['GPU_compute_apps'] and not post['our_batch_pid_alive']
    assert not post['frozen_hash_mismatches'] and not post['original_framework_mismatches']
    assert all(row['exit_code'] == 0 for row in post['integrity'].values())
    a.output.mkdir(parents=True, exist_ok=False)
    assets = []
    for label in ['B0', 'D1_A', 'D1_L2']:
        first, second = [sealed['trials'][label + '_' + str(i)] for i in [1, 2]]
        assert first['prediction_sha256'] == second['prediction_sha256']
        assert first['engine_hashes'] == second['engine_hashes']
        for i in [1, 2]:
            trial = raw / (label + '_' + str(i)); status = read(trial / 'run_status.json')
            assert read(trial / 'process.json')['exit_code'] == 0
            assert status['status'] == 'ok' and status['totals']['frames'] == 6000
            assert status['totals']['cpu_fallback'] == 0
            assert status['validation']['n_errors'] == status['validation']['n_warnings'] == 0
            assert status['timing']['engine_build_sec'] == 0
            assert status['solution_info']['backend'].startswith('tensorrt')
            if label == 'D1_L2':
                assert status['solution_info']['embedding_providers'][0] == 'CUDAExecutionProvider'
            pred = trial / 'predictions.jsonl'
            assert sha(pred) == sealed['trials'][trial.name]['prediction_sha256']
            assets.append({'path': str(pred), 'bytes': pred.stat().st_size, 'sha256': sha(pred)})
    assert sealed['trials']['D1_A_1']['engine_hashes'] == sealed['trials']['D1_L2_1']['engine_hashes']
    records = []
    for p in a.source.rglob('*'):
        if not p.is_file() or p.suffix not in ['.json', '.txt', '.log']:
            continue
        target = a.output / p.relative_to(a.source)
        target.parent.mkdir(parents=True, exist_ok=True)
        if p.suffix in ['.txt', '.log']:
            if p.suffix == '.log':
                target = target.with_name(target.stem + '_console.txt')
            content = re.sub(r'\x1b\[[0-?]*[ -/]*[@-~]', '', p.read_text(encoding='utf-8', errors='replace'))
            target.write_text('\n'.join(line.rstrip() for line in content.splitlines()).rstrip() + '\n',
                              encoding='utf-8', newline='\n')
        else:
            shutil.copyfile(p, target)
        records.append({'source': str(p), 'raw_sha256': sha(p),
                        'archived': str(target.relative_to(a.output)), 'archived_sha256': sha(target)})
    save(a.output / 'asset_locations.json', assets)
    save(a.output / 'archive_manifest.json', records)
    comparison = read(raw / 'comparison.json')
    candidate, baseline = comparison['D1_L2'], comparison['B0']
    checks = {'IDF1_ge_60': candidate['Identity']['IDF1'] >= .6,
        'MOTA_ge_60': candidate['CLEAR']['MOTA'] >= .6,
        'FN_lt_B0': candidate['CLEAR']['CLR_FN'] < baseline['CLEAR']['CLR_FN'],
        'FP_lt_B0': candidate['CLEAR']['CLR_FP'] < baseline['CLEAR']['CLR_FP'],
        'IDSW_lt_B0': candidate['CLEAR']['IDSW'] < baseline['CLEAR']['IDSW'],
        'both_GPU_full_FPS_ge_50': all(sealed['trials'][f'D1_L2_{i}']['performance']['infer_fps'] >= 50 for i in [1, 2]),
        'no_game_IDF1_or_MOTA_regression_over_5pp': all(candidate['games'][g][metric][key] >= baseline['games'][g][metric][key] - .05
            for g in candidate['games'] for metric, key in [('Identity', 'IDF1'), ('CLEAR', 'MOTA')])}
    verification = {'acceptance_checks': checks, 'all_checks_passed': all(checks.values()),
        'same_variant_repeat_predictions_exact': True, 'D1_variants_same_engine': True,
        'all_predictions_before_GT_parse': True, 'full_model_inference_frames': 36000,
        'holdout_used': True, 'not_official_hidden_score': True,
        'original_batch_status': state, 'known_summary_serialization_failure': known_summary_failure,
        'recovery': 'Native Python values from already sealed comparison JSON; original process/logs unchanged; no inference or parameter rerun',
        'at': datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()}
    save(a.output / 'verification_recovered.json', verification)
    save(a.output / 'verification_receipt.json', {
        'all_6_official_runs_6000_frames': True, 'all_36000_frames_real_model_inference': True,
        'all_same_variant_repeat_predictions_exact': True, 'D1_variants_same_engine': True,
        'all_predictions_sealed_before_GT_parse': True, 'GPU_empty_after_completion': True,
        'all_pre_registered_checks_passed': verification['all_checks_passed'],
        'not_official_hidden_score': True, 'bulk_predictions': assets})
    print(json.dumps({'small_records': len(records), 'bulk_predictions': len(assets),
                      'all_checks_passed': verification['all_checks_passed']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    for name in ['source', 'output']:
        parser.add_argument('--' + name, type=pathlib.Path, required=True)
    main(parser.parse_args())
