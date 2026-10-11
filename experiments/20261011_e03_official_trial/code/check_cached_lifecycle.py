"""Check actual S/R lifecycle against all 15 recorded detector streams.

No model preparation or image inference. The unavailable OpenCV detector import
is replaced with an unusable stub, then recorded observations are injected.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import types
import zipfile


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def lines(p):
    return [json.loads(s) for s in p.read_text(encoding='utf-8-sig').splitlines() if s.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data-root', type=Path, required=True)
    ap.add_argument('--code-root', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    args = ap.parse_args()
    root, code = args.data_root, args.code_root
    sys.path.insert(0, str(code/'participant/pingpang'))
    stub = types.ModuleType('participant.ball_detector')
    def unusable(*a, **k):
        raise AssertionError('Real detector preparation is not tested locally')
    stub.BallDetector = unusable
    sys.modules['participant.ball_detector'] = stub
    from participant.solution_e03 import Solution as S
    from participant.solution_e03_r import Solution as R
    from core.types import VideoMeta
    manifest = read(root/'participant/pingpang/public_data/manifest.json')['videos']
    results = []
    for arm, cls in [('S', S), ('R', R)]:
        candidate = cls()
        expected_path = root/f'experiments/20261011_e03_official_trial/runs/{arm.lower()}_fixed3/E03_{arm}/predictions.jsonl'
        expected = lines(expected_path)
        result = []
        for entry in manifest:
            vid = entry['video_id']
            track = lines(root/f'experiments/20261008_detector_foundation/runs/full_v2/official_with_ours_public/diagnostics/{vid}_track.jsonl')
            class RecordedDetector:
                def reset(self):
                    self.calls = 0
                def detect(self, frame, width, height):
                    fid = self.calls
                    self.calls += 1
                    if fid == 0:
                        return dict(x=20, y=20, conf=1)  # discard negative prefill
                    p = track[fid-1]
                    return dict(x=p['x'], y=p['y'], conf=p['confidence']) if p['visible'] else None
            candidate.det = RecordedDetector()
            meta = VideoMeta.from_entry(entry)
            candidate.reset(meta)
            for fid in range(meta.n_frames):
                assert candidate.process_frame(None, dict(frame_id=fid, width=meta.width,
                    height=meta.height, pts=None)) == []
            output = candidate.finish_video(meta)
            assert candidate.det.calls == meta.n_frames
            assert candidate.finish_video(meta) == []
            result.extend(dict(video_id=vid, frame_id=p.frame_id, x=p.x, y=p.y) for p in output)
        assert result == expected, arm
        results.append(dict(variant=arm, videos=len(manifest), processing_frames=sum(m['n_frames'] for m in manifest),
            predictions=len(result), exact_expected=True, expected_sha256=sha(expected_path)))
    old = root/'experiments/20261011_e03_official_trial/runs/s_fixed3/E03_S/predictions.jsonl'
    regression = root/'experiments/20261011_e03_official_trial/runs/s_unchanged_after_r/E03_S/predictions.jsonl'
    assert old.read_bytes() == regression.read_bytes()
    protected = []
    with zipfile.ZipFile(root/'participant.zip') as z:
        for tree_name, tree in [('local', root), ('git_mirror', code)]:
            for task in ('pingpang', 'basketball'):
                task_root = tree/'participant'/task
                integrity = task_root/'.integrity.json'
                for rel, expected_hash in read(integrity)['protected'].items():
                    p = task_root/rel
                    assert sha(p) == expected_hash, (tree_name, task, rel)
                    assert p.read_bytes() == z.read(f'participant/{task}/{rel}'), (tree_name, task, rel)
                    protected.append(dict(tree=tree_name, task=task, path=rel, sha256=expected_hash))
                for rel in ('participant/solution.py', 'participant/ball_detector.py', '.integrity.json'):
                    p = task_root/rel
                    # Basketball has its own detector module names; only check existing originals.
                    if p.is_file():
                        assert p.read_bytes() == z.read(f'participant/{task}/{rel}'), (tree_name, task, rel)
                # Large original weights are verified if available; none are loaded.
                if task == 'pingpang':
                    weight = task_root/'participant/weights/ball.onnx'
                    if weight.is_file():
                        assert sha(weight) == 'a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
        for tree in (root, code):
            p = tree/'participant/run_all.sh'
            assert p.read_bytes() == z.read('participant/run_all.sh')
    report = dict(status='ok', lifecycle=results, S_output_unchanged_after_R=True,
        opencv_import_stub_used=True, prepare_tested=False, new_inference=False,
        protected_files=protected, protected_file_checks=len(protected), run_all_original=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
        f.write('\n')
    print(json.dumps({k:v for k,v in report.items() if k != 'protected_files'}, ensure_ascii=False))


if __name__ == '__main__':
    main()
