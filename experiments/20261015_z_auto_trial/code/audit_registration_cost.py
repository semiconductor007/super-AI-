"""Bounded CPU-only cost audit; no candidate edits, GT, or model forward.

Samples first/middle/last eligible nonreference frame of each supported video.
Calls frozen v004 fit_frame unchanged, timing its two matcher calls by delegation.
Local single-thread timings are not server timings or full inference FPS.
"""
import argparse
import hashlib
import importlib.util
import json
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p, x): p.write_text(json.dumps(x, ensure_ascii=False, indent=2)+'\n', encoding='utf-8')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workspace', required=True, type=Path)
    ap.add_argument('--run-id', required=True)
    a = ap.parse_args()
    e = a.workspace/'experiments/20261015_z_auto_trial'
    run = e/'runs'/a.run_id
    run.mkdir(parents=True, exist_ok=False)
    state = dict(status='running', started_at=datetime.now(timezone(timedelta(hours=8))).isoformat())
    dump(run/'run_status.json', state)
    try:
        import cv2
        import numpy as np
        cv2.setNumThreads(1)
        version = e/'versions/v004'
        manifest = read(version/'source_manifest.json')
        for rel, digest in manifest['sources'].items():
            assert sha(version/rel) == digest, rel
        module_path = version/'participant/pingpang/participant/z_auto_v001/motion_math.py'
        spec = importlib.util.spec_from_file_location('frozen_motion', module_path)
        motion = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(motion)
        cfg = read(module_path.with_name('motion_config.json'))
        identities = read(a.workspace/'experiments/20261014_z_combo_audit/analysis/video_identity_resolved.json')
        result = dict(scope='Local CPU audit only; sampled serial calls, not server or full FPS',
                      opencv=cv2.__version__, cv_threads=cv2.getNumThreads(), workers=1,
                      event_GT_read=False, protected_154_read=False, model_forward_count=0,
                      server_access=False, source_manifest_sha256=sha(version/'source_manifest.json'),
                      sample_rule='First, middle, last eligible nonreference frame per supported video',
                      script_sha256=sha(Path(__file__)), videos=[])

        class TimedMatcher:
            def __init__(self):
                self.inner = cv2.BFMatcher(cv2.NORM_L2)
                self.forward_sec = self.reverse_sec = 0.
                self.ratio_unique_reference_count = 0

            def knnMatch(self, *args, **kwargs):
                t = time.perf_counter()
                rows = self.inner.knnMatch(*args, **kwargs)
                self.forward_sec = time.perf_counter()-t
                self.ratio_unique_reference_count = len({p[0].trainIdx for p in rows
                    if len(p)==2 and p[0].distance < .75*p[1].distance})
                return rows

            def match(self, *args, **kwargs):
                t = time.perf_counter()
                rows = self.inner.match(*args, **kwargs)
                self.reverse_sec = time.perf_counter()-t
                return rows

        def sift(): return cv2.SIFT_create(nfeatures=2500, contrastThreshold=.02, edgeThreshold=10, sigma=1.6)

        for identity in identities:
            vid = identity['video_id']
            diagpath = e/'runs/full_v002/Fusion/diagnostics'/f'{vid}_events.json'
            d = read(diagpath)
            z = d['automatic_z']
            ref = z['reference_frame']
            if ref is None: continue
            video = Path(identity['path'])
            assert sha(video) == identity['expected_sha256']
            eligible = sorted({r['observed_frame_id'] for r in d['raw_detections']
                if not r['center_is_padding'] and r['observed_frame_id']>=0
                and r['detection'] is not None and r['detection']['conf']>=.75})
            pool = [f for f in eligible if f!=ref]
            selected = sorted({pool[0], pool[len(pool)//2], pool[-1]})
            needed = set(selected)|{ref}
            cap = cv2.VideoCapture(str(video))
            gray = {}; index = 0
            while True:
                ok, bgr = cap.read()
                if not ok: break
                if index in needed:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    gray[index] = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (960, 540))
                index += 1
            cap.release()
            assert needed == set(gray)
            xy = next(r['keypoints_xy'] for r in z['reference_review'] if r['frame_id']==ref)
            corners = np.asarray(xy)[[0,1,4,5]]
            centroid = corners.mean(0)
            lo = np.maximum(corners.min(0)-[250,180],[0,100])
            hi = np.minimum(corners.max(0)+[250,180],[1920,980])
            mask = np.zeros((540,960),np.uint8)
            low = np.floor(lo/2).astype(int); high = np.ceil(hi/2).astype(int)
            mask[low[1]:high[1], low[0]:high[0]]=255
            t = time.perf_counter(); detector = sift(); create_sec = time.perf_counter()-t
            t = time.perf_counter(); kp,des = detector.detectAndCompute(gray[ref],mask); ref_sec = time.perf_counter()-t
            # Upper-bound support before registration: dropping points cannot create support.
            times = np.arange(index)/z['actual_container_fps']; support_union = set()
            for f in eligible:
                ff = [g for g in eligible if abs(times[g]-times[f])<=.16+1e-9]
                if len(ff)>=5 and ff.index(f)>=2 and len(ff)-ff.index(f)-1>=2:
                    support_union.update(ff)
            old_saved = {r['frame_id']: r for r in read(e/'runs/accel_motion_v001'/f'{vid}_registration.json')['new']}
            rows = []
            for f in selected:
                cv2.setRNGSeed(cfg['seed']+f)
                t = time.perf_counter(); detector = sift(); object_sec = time.perf_counter()-t
                t = time.perf_counter(); ckp,cdes = detector.detectAndCompute(gray[f],mask); features_sec = time.perf_counter()-t
                matcher = TimedMatcher()
                t = time.perf_counter(); fitted = motion.fit_frame(ckp,cdes,kp,des,centroid,cfg,matcher); fit_sec = time.perf_counter()-t
                saved = dict(old_saved[f]); saved.pop('frame_id')
                assert fitted == saved, (vid,f,'changed sampled registration')
                rows.append(dict(frame_id=f, features=len(ckp), reference_features=len(kp),
                    sift_create_sec=object_sec, features_sec=features_sec, fit_total_sec=fit_sec,
                    forward_match_sec=matcher.forward_sec, reverse_match_sec=matcher.reverse_sec,
                    fit_other_sec=fit_sec-matcher.forward_sec-matcher.reverse_sec,
                    ratio_unique_reference_count=matcher.ratio_unique_reference_count,
                    saved_local_registration_exact=True))
            result['videos'].append(dict(video_id=vid, input_sha256=identity['expected_sha256'],
                diagnostic_sha256=sha(diagpath), reference_frame=ref, reference_features=len(kp),
                reference_sift_create_sec=create_sec, reference_features_sec=ref_sec,
                eligible_registration_frames=len(set(eligible)|{ref}),
                upper_support_registration_frames=len(support_union|{ref}),
                sample_frames=selected, samples=rows))
            print(json.dumps(result['videos'][-1]), flush=True)
        samples = [r for v in result['videos'] for r in v['samples']]
        keys = ['sift_create_sec','features_sec','forward_match_sec','reverse_match_sec','fit_other_sec']
        result['sample_stage_sums_sec'] = {k:sum(r[k] for r in samples) for k in keys}
        result['sample_count'] = len(samples)
        result['reference_queries_total'] = sum(r['reference_features'] for r in samples)
        result['reference_queries_used_after_ratio'] = sum(r['ratio_unique_reference_count'] for r in samples)
        result['eligible_frames_total'] = sum(v['eligible_registration_frames'] for v in result['videos'])
        result['upper_support_frames_total'] = sum(v['upper_support_registration_frames'] for v in result['videos'])
        result['limitations'] = ['30 frames selected by time, not all descriptors profiled',
            'Local OpenCV 4.10.0 serial; server 4.11.0 with 16 workers',
            'No thread waiting or actual server stage speedup measured',
            'No candidate implementation or new end-to-end benchmark']
        dump(run/'result.json', result)
        dump(e/'analysis'/f'{a.run_id}.json', result)
        state.update(status='ok', exit_code=0)
    except BaseException as ex:
        state.update(status='failed', exit_code=1, error=f'{type(ex).__name__}: {ex}')
        raise
    finally:
        state['finished_at'] = datetime.now(timezone(timedelta(hours=8))).isoformat()
        dump(run/'run_status.json', state)
        (run/'exit_code.txt').write_text(str(state['exit_code'])+'\n', encoding='utf-8')


if __name__=='__main__': main()
