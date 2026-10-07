"""Fetch one external test sample and inspect metadata without running models."""
import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from collections import Counter
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

EXP = Path(__file__).resolve().parents[1]


def now():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(2**20), b''):
            h.update(b)
    return h.hexdigest()


def dump(p, v):
    p.write_text(json.dumps(v, ensure_ascii=False, indent=2) + '\n', encoding='utf-8', newline='\n')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--metadata-only', action='store_true')
    a = ap.parse_args()
    if not a.run.replace('_', '').isalnum():
        raise ValueError('Invalid run ID')
    out = EXP / 'runs' / a.run
    out.mkdir(parents=True, exist_ok=False)
    data = a.root / 'datasets/openttgames/test_2'
    data.mkdir(parents=True, exist_ok=True)
    started, timer = now(), time.perf_counter()
    acquisitions = []
    dump(out / 'run_status.json', dict(status='running', started_at=started))

    def fetch(url, filename, expected_bytes=None):
        target = data / filename
        if target.exists():
            if expected_bytes is None or target.stat().st_size != expected_bytes:
                raise FileExistsError('Existing file lacks the expected byte identity: ' + str(target))
            acquisitions.append(dict(url=url, path=str(target), reused=True, bytes=target.stat().st_size, sha256=sha(target)))
            return target
        partial = target.with_suffix(target.suffix + '.partial')
        req = urllib.request.Request(url, headers={'User-Agent': 'competition-data-audit'})
        with urllib.request.urlopen(req, timeout=60) as response, partial.open('xb') as f:
            count = 0
            for block in iter(lambda: response.read(2**20), b''):
                count += f.write(block)
                if count % (32 * 2**20) == 0:
                    print(filename, count, 'bytes', flush=True)
            if expected_bytes is not None and count != expected_bytes:
                raise ValueError('Download size differs from inspected server header')
        partial.rename(target)
        acquisitions.append(dict(url=url, path=str(target), reused=False, bytes=count, sha256=sha(target)))
        return target

    try:
        archive = fetch('https://lab.osai.ai/datasets/openttgames/data/test_2.zip', 'test_2.zip', 897976)
        markup = {}
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.endswith('.json'):
                    v = json.loads(z.read(name))
                    markup[name] = dict(entries=len(v), type=type(v).__name__,
                                        first_items=list(v.items())[:2] if isinstance(v, dict) else v[:2])
                    if isinstance(v, dict) and all(isinstance(value, str) for value in v.values()):
                        markup[name]['labels'] = dict(Counter(v.values()))
        receipt = dict(selection='Smallest publisher-listed test video (test_2, 225118372 bytes), selected before model predictions; not selected by score',
                       scope='External-source feasibility, not proof of no pretrained overlap or competition generalization',
                       acquisitions=acquisitions, markup=markup,
                       native_fps_documented=120, required_competition_fps=25,
                       frames_and_coordinates_compatible_without_conversion=False,
                       primary_sources=['https://lab.osai.ai/', 'https://github.com/cogsys-tuebingen/blurball'],
                       pretrained_overlap='UNKNOWN', label_coverage_unverified=True,
                       licence='CC BY-NC-SA 4.0; local research validation only, no submission asset adoption')
        if not a.metadata_only:
            video = fetch('https://lab.osai.ai/datasets/openttgames/data/test_2.mp4', 'test_2.mp4', 225118372)
            import av
            with av.open(str(video)) as container:
                stream = container.streams.video[0]
                samples = []
                for i, f in enumerate(container.decode(stream)):
                    samples.append(dict(index=i, pts=f.pts, seconds=float(f.pts * f.time_base), width=f.width, height=f.height))
                    if i >= 11:
                        break
                receipt['video_probe'] = dict(width=stream.width, height=stream.height,
                                               average_rate=str(stream.average_rate), frames=stream.frames,
                                               duration_seconds=float(stream.duration * stream.time_base),
                                               time_base=str(stream.time_base), first_frames=samples)
        dump(out / 'probe.json', receipt)
        dump(out / 'run_status.json', dict(status='ok', exit_code=0, started_at=started,
                                          finished_at=now(), elapsed_seconds=time.perf_counter() - timer,
                                          metadata_only=a.metadata_only, probe_sha256=sha(out / 'probe.json'),
                                          gpu_runs=0, training_runs=0, server_connected=False))
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
    except Exception as exc:
        dump(out / 'run_status.json', dict(status='failed', exit_code=1, started_at=started,
                                          finished_at=now(), error=repr(exc), acquisitions=acquisitions))
        raise


if __name__ == '__main__':
    main()
