"""Inventory DS handoff assets only; no imports of project/model code or reruns."""
import ast
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path

ROOT = Path('D:/mCloudDownload')
OUT = ROOT / 'experiments/20261020_ds_generalization_intake/analysis'


def load(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def identity(p):
    return dict(path=p.relative_to(ROOT).as_posix(), bytes=p.stat().st_size,
                mtime=p.stat().st_mtime, sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    target = OUT / 'material_index.json'
    if target.exists():
        raise FileExistsError('Keep the existing intake; use a separate inventory file for an update')
    start = datetime.now().astimezone().isoformat()
    archive = ROOT / 'deepseek_audit/experiments'
    original = ROOT / 'deepseek_audit/20261020_pingpang_idea_review'
    all_files = [p for p in archive.rglob('*') if p.is_file() and '__pycache__' not in p.parts]
    copies = []
    for p in all_files:
        if p.parent.name not in ('code', 'analysis'):
            continue
        other = original / p.parent.name / p.name
        if other.is_file():
            copies.append(dict(archive=p.relative_to(ROOT).as_posix(),
                               original=other.relative_to(ROOT).as_posix(),
                               identical=hashlib.sha256(p.read_bytes()).digest() == hashlib.sha256(other.read_bytes()).digest()))
    verifier = ROOT / 'experiments/20261016_event_verifier'
    index_path = verifier / 'runs/pilot_v001_features/index.json'
    split_path = verifier / 'analysis/split.json'
    prepared_path = verifier / 'prepared/dataset.json'
    index, split, prepared = map(load, (index_path, split_path, prepared_path))
    features = []
    for s in index['segments']:
        p = index_path.parent / s['path']
        row = identity(p)
        row['matches_index'] = row['sha256'] == s['sha256']
        features.append(row)
    role_counts = {r: sum(len(f['video_ids']) for f in families) for r, families in split['families'].items()}
    config_path = archive / '20261020_3d_fallback_gate/candidate/participant/pingpang/participant/contact_fallback_v001/config.json'
    config = load(config_path)
    weight = config_path.parent.parent / 'weights/contact_fallback_v001.npz'
    feature_source = ROOT / 'experiments/20261018_p3_compact_diagnostics/versions/v001/participant/pingpang/participant/contact_pair_v001/features.py'
    tree = ast.parse(feature_source.read_text('utf8'))
    names = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'NAMES' for t in n.targets))
    dependencies = [index_path, split_path, prepared_path, ROOT / '04_训练集事件标注_154段.json',
                    original / '实验记录.md', original / '复盘_研究路径.md',
                    original / 'code/k1_coverage_gap.py', original / 'code/k2_coverage_fixed.py',
                    original / 'code/k3_offset_check.py', original / 'code/j2_cross_source_check.py',
                    feature_source, ROOT / 'participant/pingpang/run.py',
                    ROOT / 'experiments/20261002_table_roi/实验记录.md',
                    ROOT / 'experiments/20261020_pipeline_combination_audit/analysis/audit_summary.json']
    result = dict(
        scope='Intake identity checks only; reported numerical effects have not been re-evaluated in this intake',
        started_at=start, finished_at=datetime.now().astimezone().isoformat(),
        archived_files=[identity(p) for p in sorted(all_files)],
        archive_original_comparisons=copies,
        dependencies=[identity(p) for p in dependencies],
        feature_files=features,
        assets=dict(videos=index['videos'], segments=len(index['segments']),
                    canonical_frames=sum(s['frames'] for s in index['segments']), feature_names=index['features'],
                    normalization=prepared['normalization'], split_videos=role_counts,
                    resolution_videos={str(k):v for k,v in Counter((v['width'],v['height']) for v in prepared['videos']).items()},
                    fallback_weight_matches_config=identity(weight)['sha256'] == config['checkpoint_sha256'],
                    z_known_index_in_current_runtime=names.index('z_known'),
                    z_known_index_in_fallback=config['z_known_feature_index'],
                    old_audit_confirmation_eligible_landings=125,
                    ds_reported_confirmation_eligible_landings=126),
        archived_machine_run_records=[p.relative_to(ROOT).as_posix() for p in all_files if p.suffix == '.log' or p.name in ('run_status.json','exit_code.txt')],
        training_runs=0, model_forwards=0, full_video_inference_runs=0, ssh_calls=0,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    with target.open('w', encoding='utf8', newline='\n') as f:
        json.dump(result,f,ensure_ascii=False,indent=2)
        f.write('\n')
    print(json.dumps(dict(archived_files=len(all_files), compared_copies=len(copies),
        different_copies=[p for p in copies if not p['identical']],
        feature_files=len(features), feature_hash_failures=sum(not r['matches_index'] for r in features),
        assets=result['assets'], machine_records=result['archived_machine_run_records']),ensure_ascii=True,indent=2))


if __name__ == '__main__':
    main()
