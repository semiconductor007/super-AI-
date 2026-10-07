"""Resample a complete external test video; preserve explicit frame/GT provenance."""
import argparse
import hashlib
import json
import time
import zipfile
from fractions import Fraction
from pathlib import Path
from datetime import datetime
from zoneinfo import ZoneInfo

EXP = Path(__file__).resolve().parents[1]
VID = 'opentt_test2_25fps'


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


def half_up(value):
    return (2 * value.numerator + value.denominator) // (2 * value.denominator)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--run', required=True)
    a = ap.parse_args()
    if not a.run.replace('_', '').isalnum():
        raise ValueError('Invalid run ID')
    run = EXP / 'runs' / a.run
    run.mkdir(parents=True, exist_ok=False)
    started, timer = now(), time.perf_counter()
    dump(run / 'run_status.json', dict(status='running', started_at=started))
    data = a.root / 'datasets/openttgames/test_2'
    prepared = data / 'prepared25_v1'
    try:
        import av
        if sha(data / 'test_2.mp4') != '91df783ab4d26bf350faffaefabe9fb6c172584dfd053a866729b11cc3261c43':
            raise ValueError('Original external video changed')
        if sha(data / 'test_2.zip') != 'c692014ca9074d331700385e4c0b5e0bd32968123bf001fe8b1c9b2e64ac142d':
            raise ValueError('Original external markup changed')
        prepared.mkdir(exist_ok=False)
        (prepared / 'videos').mkdir()
        dest = prepared / 'videos' / (VID + '.mp4')
        chosen = {half_up(Fraction(k * 120, 25)): k for k in range(750)}
        mapping, received = [], 0
        with av.open(str(data / 'test_2.mp4')) as source, av.open(str(dest), 'w') as target:
            native = source.streams.video[0]
            if native.average_rate != 120 or native.frames != 3600 or (native.width, native.height) != (1920, 1080):
                raise ValueError('Native metadata differs from frozen probe')
            native.thread_count = 4
            stream = target.add_stream('libx264', rate=25)
            stream.width, stream.height, stream.pix_fmt = 1920, 1080, 'yuv420p'
            stream.options = {'crf': '16', 'preset': 'fast'}
            stream.codec_context.thread_count = 4
            for fid, frame in enumerate(source.decode(native)):
                received += 1
                if frame.pts is None or Fraction(frame.pts) * frame.time_base != Fraction(fid, 120):
                    raise ValueError('Native timestamp grid changed')
                if fid not in chosen:
                    continue
                k = chosen[fid]
                mapping.append(dict(frame_id=k, seconds=k / 25, source_frame_id=fid,
                                    source_seconds=fid / 120, sample_offset_seconds=float(Fraction(fid, 120) - Fraction(k, 25))))
                frame.pts, frame.time_base = k, Fraction(1, 25)
                for packet in stream.encode(frame):
                    target.mux(packet)
            for packet in stream.encode():
                target.mux(packet)
        if received != 3600 or len(mapping) != 750:
            raise ValueError('Resampling did not process the complete video')
        verified = 0
        with av.open(str(dest)) as check:
            s = check.streams.video[0]
            if s.average_rate != 25 or (s.width, s.height) != (1920, 1080):
                raise ValueError('Prepared stream metadata invalid')
            for k, frame in enumerate(check.decode(s)):
                if Fraction(frame.pts) * frame.time_base != Fraction(k, 25):
                    raise ValueError('Prepared timestamp/frame mismatch')
                verified += 1
        if verified != 750:
            raise ValueError('Prepared full decode frame count invalid')
        with zipfile.ZipFile(data / 'test_2.zip') as z:
            events = json.loads(z.read('events_markup.json'))
            ball = json.loads(z.read('ball_markup.json'))
        gt, lineage = [], []
        for f, kind in sorted(events.items(), key=lambda kv: int(kv[0])):
            if kind != 'bounce':
                continue
            native_fid = int(f)
            target_fid = half_up(Fraction(native_fid * 25, 120))
            pos = ball.get(f)
            if not pos or not 0 <= pos['x'] < 1920 or not 0 <= pos['y'] < 1080 or not 0 <= target_fid < 750:
                raise ValueError('No valid exact-event position or mapped frame; do not interpolate GT')
            gt.append(dict(video_id=VID, frame_id=target_fid, x=pos['x'], y=pos['y'], valid=True))
            lineage.append(dict(native_frame_id=native_fid, native_seconds=native_fid / 120,
                                target_frame_id=target_fid, target_seconds=target_fid / 25,
                                temporal_quantization_seconds=float(Fraction(target_fid, 25) - Fraction(native_fid, 120)),
                                position_source='Original ball_markup at native annotated bounce frame; coordinates unchanged'))
        if len(gt) != 28 or len({r['frame_id'] for r in gt}) != len(gt):
            raise ValueError('Bounce annotation count/collisions differ')
        (prepared / 'landings.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in gt), encoding='utf-8', newline='\n')
        dump(prepared / 'frame_map.json', mapping)
        dump(prepared / 'gt_lineage.json', lineage)
        dump(prepared / 'manifest.json', dict(name='openttgames_test2_external25_v1', videos=[
            dict(video_id=VID, path='videos/' + VID + '.mp4', angle='external_side_view',
                 fps=25, width=1920, height=1080, n_frames=750, n_valid_landings=28)]))
        receipt = dict(source_video_sha256=sha(data / 'test_2.mp4'), source_markup_sha256=sha(data / 'test_2.zip'),
                       original_frames=received, prepared_frames_verified=verified, annotated_bounces=len(gt),
                       prepared_hashes={str(p.relative_to(a.root)).replace('\\', '/'): sha(p) for p in sorted(prepared.rglob('*')) if p.is_file()},
                       source_frame_sampling='Nearest native timestamp on full 25 FPS grid; ties later, independent of labels/predictions',
                       encoder='libx264 yuv420p CRF16 preset fast; no audio; pixels re-encoded, not byte-identical',
                       max_sample_offset_seconds=max(abs(r['sample_offset_seconds']) for r in mapping),
                       max_gt_quantization_seconds=max(abs(r['temporal_quantization_seconds']) for r in lineage),
                       evaluation_scope='External paired comparison against supplied annotations, not official score or proven clean pretraining holdout',
                       annotation_completeness_assumption='Use publisher events as supplied; unmarked bounces remain a possible GT error; ball coordinates are aided annotations.',
                       angle_is_not_official_category=True, label_interpolation=False,
                       model_predictions_seen=False, GPU_runs=0, training_runs=0)
        dump(run / 'preparation.json', receipt)
        dump(run / 'run_status.json', dict(status='ok', exit_code=0, started_at=started, finished_at=now(),
                                          elapsed_seconds=time.perf_counter() - timer, preparation_sha256=sha(run / 'preparation.json')))
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
    except Exception as exc:
        dump(run / 'run_status.json', dict(status='failed', exit_code=1, started_at=started, finished_at=now(), error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
