"""Bounded cached integration checks; no model inference, fitting or scoring."""
import ast
from collections import defaultdict
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace

if sys.version_info[:2] == (3, 13):
    sys.path.append('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/event-pilot-deps')
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
INNER = EXP / 'versions/v001/participant/pingpang/participant'
BASE = ROOT / 'experiments/20261107_masked_gap_decision/runs/packet_v001/bundle/version/participant/pingpang'
POSE = ROOT / 'experiments/20261107_pose_event_evidence'
EXT = POSE / 'runs/missing_pose_evaluation_v001'
DENSE = ROOT / 'experiments/20261105_coverage_aware_events/runs/dataset_v001'
RESERVOIR = ROOT / 'experiments/20261103_dual_path_rebuild/runs/reservoir_v001/runtime'
INPUT = POSE / 'runs/missing_pose_preparation_v001/inputs_v001.json'
PARENT = ROOT / 'experiments/20261107_masked_gap_decision/runs/lofo_v001/predictions.json'
EXPECTED = ROOT / 'experiments/20261107_gap_coordinate_frontend/runs/pose_gap_v001/predictions.json'
PROBE = ROOT / 'experiments/20261103_pose_evidence_probe/code/pose_probe.py'
PY313 = 'C:/Users/user/AppData/Local/Programs/Python/Python313/python.exe'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def rows(path):
    with Path(path).open(encoding='utf-8-sig') as stream:
        return [json.loads(line) for line in stream if line.strip()]


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def key(row):
    return row.get('clip_id', row.get('video_id')), row.get('native_frame_id', row.get('native_frame'))


def defaults(path):
    tree = ast.parse(Path(path).read_text(encoding='utf-8-sig'))
    assignment = next(node for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'CONSTRUCTOR_DEFAULTS' for t in node.targets))
    return {kw.arg: ast.literal_eval(kw.value) for kw in assignment.value.keywords}


def rgb_check():
    spec = importlib.util.spec_from_file_location('pose_visual_check', INNER / 'pose_gap_v001/visual.py')
    visual = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(visual)
    manifest = read(INPUT)
    selected = sorted(manifest['candidates'], key=lambda c: (c['video_id'], c['native_frame_id']))[:3]
    grouped = defaultdict(list)
    for row in selected:
        grouped[row['video_id']].append(row)
    videos = {v['video_id']: v for v in manifest['videos']}
    checks = []
    for vid, candidates in grouped.items():
        video = videos[vid]
        media = ROOT / video['media_path']
        assert sha(media) == video['media_sha256']
        wanted = {r['native_frame_id']: r for r in candidates}
        metrics = dict(decoded_frames=0, decode_rgb_seconds=0.)
        for frame_id, rgb in visual.candidate_frames(media, video, wanted, metrics):
            row = wanted[frame_id]
            actual = hashlib.sha256(rgb.tobytes(order='C')).hexdigest()
            assert actual == row['rgb_sha256']
            assert video['pts_seconds'][frame_id] == row['pts_seconds']
            assert rgb.shape == (row['height'], row['width'], 3)
            checks.append(dict(video_id=vid, frame_id=frame_id, pts_seconds=row['pts_seconds'],
                               rgb_sha256=actual, cached_rgb_equal=True))
        assert metrics['decoded_frames'] == max(wanted) + 1
    metrics = dict(decoded_frames=0, decode_rgb_seconds=0.)
    assert list(visual.candidate_frames('nonexistent-no-open.mp4', {}, [], metrics)) == []
    assert metrics['decoded_frames'] == 0
    print(json.dumps(dict(passed=True, frames=checks, empty_no_decode=True,
                         rgb_backend='CPU PyAV RGB24; not NVDEC equivalence'), ensure_ascii=False))


def main():
    sys.path.insert(0, str(BASE))
    package = importlib.import_module('participant')
    package.__path__.insert(0, str(INNER))
    runtime = importlib.import_module('participant.pose_gap_v001.runtime')
    masked = importlib.import_module('participant.masked_gap_v001.runtime')
    original_build = runtime.build_inputs
    inputs_manifest = read(INPUT)
    allowed = set(inputs_manifest['allowed_video_ids'])
    assert len(allowed) == 121
    videos = {v['clip_id']: v for v in read(RESERVOIR / 'videos.json')['clips']}
    assert set(videos) == allowed
    pool = rows(DENSE / 'index.jsonl')
    arrays = np.load(DENSE / 'features.npz')
    summary = arrays['summary']
    pool_by_video = defaultdict(list)
    for c in pool:
        assert c['video_id'] in allowed
        pool_by_video[c['video_id']].append(c)
    by_key = {key(c): c for c in pool}
    # One real video checks the adapter against the original pure feature builder.
    vid = sorted(allowed)[0]
    observations = [o for o in rows(RESERVOIR / 'observations.jsonl') if o['video_id'] == vid]
    originals = [o for o in rows(RESERVOIR / 'candidates.jsonl') if o['video_id'] == vid]
    reference = original_build(videos[vid], observations, originals)
    built = []
    def counted(*args):
        result = original_build(*args)
        built.append(result)
        return result
    class FeatureReceiver:
        def predict_from_inputs(self, video, obs, *args):
            assert args[0] == reference[0] and args[3:] == reference[3:]
            np.testing.assert_array_equal(args[1], reference[1])
            np.testing.assert_array_equal(args[2], reference[2])
            return dict(events=[])
    runtime.build_inputs = counted
    shared = runtime.SharedDenseInputs(FeatureReceiver()).predict(videos[vid], observations, originals)
    assert len(built) == 1 and shared['pose_summary44'] is built[0][2]
    for c, value in zip(reference[0], reference[2]):
        np.testing.assert_array_equal(value, summary[by_key[key(c)]['row_index']])
    adapter_result = dict(video_id=vid, candidates=len(reference[0]), build_calls=1,
                          exact_reference=True, exact_saved_summary44=True, shared_same_array=True)

    index = read(EXT / 'extended_pose_index.json')
    probabilities = np.load(EXT / 'trajectory_pose_combined_probabilities.npy')
    valid = np.load(EXT / 'has_valid_pose.npy')
    index_key = {key(r): i for i, r in enumerate(index)}
    persons = {r['candidate_id']: r['persons'] for r in rows(POSE / 'runs/dataset_v001/persons.jsonl')}
    extra_path = POSE / 'runs/server_missing_pose_v001/extracted/runs/probe_v001/pose_outputs.jsonl'
    for row in rows(extra_path):
        raw = row['raw']
        persons[row['candidate_id']] = [dict(person_index=i, box_xyxy=box, label=raw['labels'][i],
            score=raw['scores'][i], keypoints=raw['keypoints'][i], keypoint_scores=raw['keypoints_scores'][i])
            for i, box in enumerate(raw['boxes'])]
    parent = read(PARENT)
    expected = read(EXPECTED)
    grouped = defaultdict(list)
    for event in parent:
        assert event['clip_id'] in allowed
        grouped[event['clip_id']].append(event)
    gap_ids = {e['candidate_id'] for e in parent if key(e) not in index_key}
    assert len(parent) == 799 and len(gap_ids) == 36
    state = dict(build_calls=0, visual_calls=0, head_calls=0, reads=0, phase=None)
    def cached_build(video, obs, originals, external=()):
        state['build_calls'] += 1
        p = pool_by_video[video['clip_id']]
        rr = [c['row_index'] for c in p]
        return p, arrays['sequence'][rr], summary[rr], [], {}
    class CachedDense:
        def predict_from_inputs(self, video, obs, p, seq, z, windows, diag):
            state['phase'] = 'dense'
            events = [e for e in grouped[video['clip_id']] if e['candidate_id'] not in gap_ids]
            return dict(events=events, candidates=p)
    class CachedHead:
        def predict(self, z, rr, people):
            assert state['phase'] == 'gap_complete'
            state['head_calls'] += 1
            r = rr[0]
            i = index_key[key(r)]
            np.testing.assert_array_equal(z[0], summary[by_key[key(r)]['row_index']])
            if state.get('empty_pose_case'):
                assert people == [[]]
                return dict(probabilities=np.array([[.01,.98,.01]]),has_pose=np.array([False]),reject=np.array([False]))
            assert people[0] == persons[index[i]['candidate_id']]
            return dict(probabilities=probabilities[i:i+1], has_pose=valid[i:i+1],
                        reject=valid[i:i+1] & (probabilities[i:i+1, 1] > .5))
    class CachedVisual:
        def predict(self, rgb):
            state['visual_calls'] += 1
            if state.get('empty_pose_case'):
                return []
            i = int(rgb[0, 0, 0]) + 256 * int(rgb[0, 0, 1])
            return persons[index[i]['candidate_id']]
    def cached_frames(path, video, wanted, metrics):
        for frame_id in sorted(wanted):
            state['reads'] += 1
            i = index_key[video['clip_id'], frame_id]
            yield frame_id, np.array([[[i % 256, i // 256, 0]]], dtype=np.uint8)
    def cached_apply(video, obs, old):
        assert state['phase'] == 'dense'
        state['phase'] = 'gap_complete'
        return dict(events=list(grouped[video['clip_id']]), receipt=dict(timing_seconds={}))
    owner = SimpleNamespace(context=SimpleNamespace(input_dir='unused'), video_meta=SimpleNamespace(path='unused'))
    runtime.build_inputs = cached_build
    tests = EXP / 'tests'
    tests.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='cached_runtime_', dir=tests) as temporary:
        assert Path(temporary).resolve().parent == tests.resolve()
        gap = masked.Runtime(dict(classes=['table_contact','racket_hit','background']), base=CachedDense())
        gap.apply = cached_apply
        integrated = runtime.Runtime(gap, CachedHead(), CachedVisual(), owner, temporary, frame_reader=cached_frames)
        outputs = []
        for video_id in sorted(allowed):
            outputs.extend(integrated.predict(videos[video_id], [], [])['events'])
        assert sorted(outputs, key=key) == sorted(expected, key=key)
        assert [e for e in outputs if e['candidate_id'] in gap_ids] == [e for e in parent if e['candidate_id'] in gap_ids]
        assert state['build_calls'] == 121 and state['head_calls'] == state['visual_calls'] == state['reads'] == 763
        frozen_state = dict(state)
        a, b = sorted(allowed)[:2]
        aa = integrated.predict(videos[a], [], [])['events']
        integrated.predict(videos[b], [], [])
        assert integrated.predict(videos[a], [], [])['events'] == aa
        empty = next(v for v in sorted(allowed) if not grouped[v])
        before = dict(state)
        assert integrated.predict(videos[empty], [], [])['events'] == []
        assert all(state[k] == before[k] for k in ['reads','head_calls','visual_calls'])
        state['empty_pose_case'] = True
        assert integrated.predict(videos[a], [], [])['events'] == grouped[a]
        state.pop('empty_pose_case')
    runtime.build_inputs = original_build
    old_keys = {key(e) for e in parent if e['candidate_id'] not in gap_ids}
    old_indices = [index_key[k] for k in old_keys]
    background = [i for i in old_indices if valid[i] and int(probabilities[i].argmax()) == 2]
    no_pose = [i for i in old_indices if not valid[i]]
    remaining = {key(e) for e in outputs}
    assert all(key(index[i]) in remaining for i in background + no_pose)
    # Verify actual gap admission is not repeated after a subsequent old-point rejection.
    saved = masked.propose, masked.extract, masked.classify
    candidate = dict(candidate_id='synthetic:gap', frame_id=2, pts_seconds=.08,
                     left_frame=0,right_frame=3,x=1.,y=1.)
    masked.propose = lambda v,o: dict(candidates=[candidate],gaps=[dict(left_frame=0,right_frame=3,
        left_support_frames=[],right_support_frames=[])],counts={})
    masked.extract = lambda *args: [0.]
    masked.classify = lambda *args: (np.array([[2.,0.,0.]]), np.array([[.8,.1,.1]]))
    try:
        conflict = masked.Runtime(dict(classes=['table_contact','racket_hit','background'])).apply(
            dict(clip_id='synthetic',pts_seconds=[0.,.04,.08,.12]),[],
            [dict(candidate_id='synthetic:old',frame_id=1,pts_seconds=.04)])
        assert conflict['receipt']['rejected'][0]['reason'] == 'minimum_interval_conflict'
        assert conflict['receipt']['accepted_ids'] == []
        assert [e for e in conflict['events'] if e['candidate_id'] != 'synthetic:old'] == []
    finally:
        masked.propose, masked.extract, masked.classify = saved
    new_visual = INNER / 'pose_gap_v001/visual.py'
    assert defaults(new_visual) == defaults(PROBE)
    source = new_visual.read_text(encoding='utf-8')
    for fragment in ['norm_layer=FrozenBatchNorm2d','overwrite_eps(self.model, 0.0)',
                     'num_classes=2, num_keypoints=17','weights_only=True','strict=True',
                     '.permute(2, 0, 1)','dtype=torch.float32).div_(255.)','self.model([tensor])[0]']:
        assert fragment in source
    solution = (INNER / 'pose_gap_v001/solution.py').read_text(encoding='utf-8')
    tree = ast.parse(solution)
    methods = [n.name for c in tree.body if isinstance(c, ast.ClassDef) for n in c.body if isinstance(n, ast.FunctionDef)]
    assert methods == ['prepare']
    process = subprocess.run([PY313, '-X','utf8','-B',str(Path(__file__)),'--rgb-only'], capture_output=True,text=True,encoding='utf-8')
    assert process.returncode == 0, process.stderr
    rgb = json.loads(process.stdout)
    sources = [Path(__file__), INNER / 'pose_gap_v001/runtime.py',new_visual,INNER / 'pose_gap_v001/solution.py',PROBE,
               INPUT,PARENT,EXPECTED,DENSE/'features.npz',DENSE/'index.jsonl',RESERVOIR/'videos.json',
               RESERVOIR/'observations.jsonl',RESERVOIR/'candidates.jsonl',EXT/'extended_pose_index.json',
               EXT/'trajectory_pose_combined_probabilities.npy',EXT/'has_valid_pose.npy',
               POSE/'runs/dataset_v001/persons.jsonl',extra_path]
    report = dict(schema='pose_gap_runtime_checks.v1',passed=True, adapter=adapter_result,
        cached_integration=dict(videos=121,parent_events=799,original_events=763,rejected=43,output_events=756,
            exact_frozen_output_all_fields=True,gap_events=36,gap_all_fields_unchanged=True,
            background_kept=len(background),invalid_pose_kept=len(no_pose),gap_before_pose=True,
            synthetic_empty_pose_all_parent_events_kept=True,
            no_readmission_after_pose=True,aba_same_events=True,empty_video=empty,empty_no_decode_or_model_calls=True,
            calls_first_pass=frozen_state),
        visual_source=dict(constructor_defaults_exact=True,default_count=len(defaults(PROBE)),
                           frozen_bn_and_eps_zero_source=True,preprocessing_source=True),
        native_rgb=rgb,lifecycle=dict(inherits_parent_reset_finish=True,per_video_cache_replaced=True),
        boundaries=dict(real_model_forwards=0,training=0,scoring=0,ssh=0,confirmation33_read=False,
                        fake_head_uses_frozen_oof=True,real_cuda_visual_validation='not performed',
                        rgb_equivalence='three cached CPU RGB frames only; not arbitrary decoder equivalence'),
        input_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p) for p in sources},
        source_sha256={str(p.relative_to(ROOT)).replace('\\','/'):sha(p)
                       for p in sorted((INNER/'pose_gap_v001').glob('*.py'))})
    destination = EXP / 'analysis/runtime_checks_v001.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('input_sha256','source_sha256')},ensure_ascii=False))


if __name__ == '__main__':
    if '--rgb-only' in sys.argv:
        rgb_check()
    else:
        main()
