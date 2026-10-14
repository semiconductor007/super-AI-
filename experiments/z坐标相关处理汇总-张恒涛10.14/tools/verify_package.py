#!/usr/bin/env python3
"""Check delivered file hashes and relative Markdown links; no external dependencies."""
import hashlib
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]

def main():
    manifest = json.loads((ROOT / 'PACKAGE_MANIFEST.json').read_text(encoding='utf-8'))
    errors = []
    for item in manifest['files']:
        path = ROOT / item['path']
        if not path.is_file():
            errors.append('Missing: ' + item['path'])
        elif hashlib.sha256(path.read_bytes()).hexdigest() != item['sha256']:
            errors.append('Changed: ' + item['path'])
    links = 0
    for path in ROOT.rglob('*.md'):
        content = re.sub(r'```.*?```', '', path.read_text(encoding='utf-8'), flags=re.S)
        for match in re.finditer(r'!?\[[^\]]*\]\(([^)]+)\)', content):
            target = match.group(1)
            if target.startswith(('http://', 'https://', 'mailto:', '#')):
                continue
            target = unquote(target.split('#', 1)[0]).strip('<>')
            if not (path.parent / target).exists():
                errors.append('Broken link: ' + str(path.relative_to(ROOT)) + ' -> ' + target)
            links += 1
    files = [p for p in ROOT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p.name != '.DS_Store']
    if len(files) > 100:
        errors.append(f'Browser batch exceeds 100 files: {len(files)}')
    for p in files:
        if p.stat().st_size > 25 * 1024 * 1024:
            errors.append('Browser file exceeds 25 MiB: ' + str(p.relative_to(ROOT)))
    if errors:
        print('\n'.join(errors))
        return 1
    print(f'PASS: {len(manifest["files"])} file hashes, {links} relative links; '
          f'{len(files)} files; largest {max(p.stat().st_size for p in files)} bytes.')
    return 0

if __name__ == '__main__':
    sys.exit(main())
