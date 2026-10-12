"""Freeze a completed version before evaluation, without reading GT outcomes."""
import hashlib
import json
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

exp=Path(__file__).resolve().parents[1]
version=exp/'versions/v001'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
paths=[p for p in version.rglob('*') if p.is_file() and not p.is_symlink()
       and '__pycache__' not in p.parts and p.suffix not in ('.onnx','.mp4','.pyc')
       and p.name!='source_manifest.json']
payload=dict(frozen_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
    algorithm_parent='original participant.solution:Solution',git_parent='8f435fd18cc95501de2f29d69ef8a9e4654195ad',
    protocol_sha256=sha(exp/'protocol.json'),version_sources={p.relative_to(version).as_posix():sha(p) for p in sorted(paths)},
    auxiliary_sources={p.relative_to(exp).as_posix():sha(p) for p in sorted((exp/'code').glob('*.py'))},
    external_weight=dict(path='participant/pingpang/participant/weights/ball.onnx',
        sha256='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'),
    binary_assets_in_git=False)
with (version/'source_manifest.json').open('x',encoding='utf8') as f:
    json.dump(payload,f,ensure_ascii=False,indent=2);f.write('\n')
print(json.dumps(dict(frozen=True,source_files=len(paths),protocol_sha256=payload['protocol_sha256'])))
