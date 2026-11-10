"""Produce a small shareable receipt from the fixed temporal experiment runs."""
from pathlib import Path
import json
import hashlib

EXP = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    fit = EXP / 'runs/fit_v001'
    replay = EXP / 'runs/replay_v001'
    summary = read(replay / 'summary.json')
    fit_status = read(fit / 'run_status.json')
    replay_status = read(replay / 'run_status.json')
    assert fit_status['completed'] and replay_status['completed']
    out = {key: summary[key] for key in
        ('development_videos','augmented_candidates','control_frame_pts_xy_exact','comparisons','strict_missed_dense_gate')}
    out.update(fits=20, epochs_per_fit=80, fit_wall_seconds=fit_status['seconds'],
        replay_seconds=replay_status['seconds'], protocol_sha256=sha(EXP / 'protocol_v001.json'),
        source_held_out=True, protected33_used=False, public15_used=False, external130_used=False,
        final154_used=False, training_source_sha256=read(fit / 'frozen_inputs.json')['source_sha256'],
        source_changes={}, folds=[])
    for name in ('strict','40ms'):
        control = {row['camera_family']: row for row in read(replay / 'CHANNEL_TABLE' / f'{name}.json')['per_camera_family']}
        out['source_changes'][name] = {}
        for arm in ('pool_control','temporal_attention'):
            rows = read(replay / arm / f'{name}.json')['per_camera_family']
            changes = [dict(source=row['camera_family'], tp=row['tp'], fp=row['fp'], fn=row['fn'], f1=row['f1'],
                         delta_f1=row['f1']-control[row['camera_family']]['f1'],
                         delta_tp=row['tp']-control[row['camera_family']]['tp'],
                         delta_fp=row['fp']-control[row['camera_family']]['fp']) for row in rows]
            out['source_changes'][name][arm] = dict(by_source=changes,
                mean_f1=sum(row['f1'] for row in rows)/len(rows),
                improved=sum(row['delta_f1']>1e-12 for row in changes),
                declined=sum(row['delta_f1']<-1e-12 for row in changes))
    for fid in range(10):
        receipt = read(fit / f'fold_{fid:02d}.json')
        receipt.pop('epochs')
        out['folds'].append(receipt)
    path = EXP / 'analysis/result_v001.json'
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')
    print(json.dumps({key:out[key] for key in ('fit_wall_seconds','replay_seconds','comparisons')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
