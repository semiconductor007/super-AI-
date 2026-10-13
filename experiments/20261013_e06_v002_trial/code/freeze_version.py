"""Archive the completed failed feasibility prototype, never rewrite history."""
from datetime import datetime,timezone,timedelta
import hashlib
import json
from pathlib import Path

exp=Path(__file__).resolve().parents[1];version=exp/'versions/v002'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[p for p in version.rglob('*') if p.is_file() and not p.is_symlink()
       and '__pycache__' not in p.parts and p.suffix not in ('.onnx','.mp4','.pyc','.pth','.pt','.engine')
       and p.name!='source_manifest.json']
payload=dict(frozen_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
    frozen_stage='after training-image feasibility and fixed safety checks, before any public event scoring',
    status='not_adopted_geometry_acceptance_failed',
    algorithm_parent='original participant.solution:Solution',
    git_parent='98ed2332083ab2c2cccad05cd6049b8716862ae6',
    protocol_sha256=sha(exp/'protocol.json'),
    version_sources={p.relative_to(version).as_posix():sha(p) for p in sorted(paths)},
    auxiliary_sources={p.relative_to(exp).as_posix():sha(p) for p in sorted((exp/'code').glob('*.py'))},
    weights=dict(ball_sha256='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543',
                 table_sha256='484f310ef1a6774680492cac24885d155696242a46271376904d94ee76cdc04f',
                 table_source='/mnt/storage/experiments/20261002_table_roi/weights/table_best.pth',
                 expected_private_path='participant/pingpang/participant/weights/e06/table_epoch4.pth',
                 actual_weight_loading_tested=False),binary_assets_in_git=False)
with (version/'source_manifest.json').open('x',encoding='utf8') as f:
    json.dump(payload,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(frozen=True,source_files=len(paths),protocol_sha256=payload['protocol_sha256'])))
