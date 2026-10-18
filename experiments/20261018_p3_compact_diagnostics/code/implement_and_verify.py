"""Build the isolated P3 snapshot and verify only its serialization change."""
import ast
import copy
from dataclasses import dataclass
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from types import SimpleNamespace
from zoneinfo import ZoneInfo

EXP = Path(__file__).resolve().parents[1]
PROJECT = EXP.parents[1]
PARENT = PROJECT / 'experiments/20261018_p1_runtime_intake'
REL = 'participant/pingpang/participant/contact_pair_v001/solution.py'


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes((json.dumps(obj, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))


def frozen_function(path, name, scope):
    node = next(n for n in ast.parse(path.read_text(encoding='utf-8')).body if getattr(n, 'name', None) == name)
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), 'exec'), scope)
    return scope[name]


def main():
    started = datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    oldroot = PARENT / 'versions/v001'
    manifest = json.loads((PARENT / 'analysis/runtime_manifest.json').read_text())['files']
    for name, expected in manifest.items():
        assert digest(oldroot / name) == expected, name
    newroot = EXP / 'versions/v001'
    if newroot.exists():
        raise FileExistsError('Use a new version directory; never overwrite an existing experiment')
    shutil.copytree(oldroot, newroot)
    old = (oldroot / REL).read_bytes()
    before = b'json.dumps(scalar(self.event_diagnostics), indent=2)'
    after = b"json.dumps(scalar(self.event_diagnostics), separators=(',', ':'))"
    assert old.count(before) == 1
    (newroot / REL).write_bytes(old.replace(before, after))
    changed = []
    newmanifest = {}
    assert {p.relative_to(newroot).as_posix() for p in newroot.rglob('*') if p.is_file()} == set(manifest)
    for name, expected in manifest.items():
        path = newroot / name
        newmanifest[name] = digest(path)
        if newmanifest[name] != expected:
            changed.append(name)
        if path.suffix == '.py':
            compile(path.read_bytes(), name, 'exec')
    assert changed == [REL]
    old_ast = ast.parse(old)
    new_ast = ast.parse((newroot / REL).read_bytes())
    candidates = [n for n in ast.walk(new_ast) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                  and n.func.attr == 'dumps' and any(k.arg == 'separators' for k in n.keywords)]
    assert len(candidates) == 1
    candidates[0].keywords = [ast.keyword(arg='indent', value=ast.Constant(value=2))]
    assert ast.dump(old_ast) == ast.dump(new_ast), 'Unexpected AST changes'
    protected = 0
    for task in ('pingpang', 'basketball'):
        taskroot = newroot / 'participant' / task
        for name, rec in json.loads((taskroot / '.integrity.json').read_text())['protected'].items():
            assert digest(taskroot / name.replace('\\', '/')) == (rec if isinstance(rec, str) else rec['sha256'])
            protected += 1
    assets = json.loads((PARENT / 'EXTERNAL_ASSETS.json').read_text())
    for asset in assets['assets']:
        path = EXP / asset['target']
        assert digest(path) == asset['sha256'] and path.stat().st_size == asset['bytes']
        asset['source_candidates'] = ['experiments/20261018_p1_runtime_intake/' + asset['target']] + asset['source_candidates']
    save(EXP / 'EXTERNAL_ASSETS.json', assets)
    save(EXP / 'analysis/runtime_manifest.json', dict(files=newmanifest))

    src = oldroot / 'participant/pingpang'
    landing = frozen_function(src / 'core/types.py', 'Landing', dict(dataclass=dataclass))
    scalar_scope = {}
    scalar = frozen_function(src / 'participant/z_auto_v001/engine.py', 'scalar', scalar_scope)
    archive = PROJECT / '20261018_乒乓球完整交付包/02_提速实验与运行证据/服务器全部原始证据.tar.gz'
    assert digest(archive) == '05304f36832b03eb25a487c42c1e29502cb440f16254db478554d3deea885983'
    runsroot = EXP / 'runs/fixed_output_v001'
    counts = dict(videos=0, pretty_bytes=0, compact_bytes=0, returned_landings=0)

    class Clock:
        def __init__(self):
            self.value = 0
        def perf_counter(self):
            self.value += 0.125
            return self.value

    class Parent:
        def finish_video(self, meta):
            assert self.output is None
            self.finished = True
            return [landing(**p) for p in self.expected['original_output']]

    class Head:
        def __init__(self, expected):
            self.expected = expected
        def apply(self, diagnostics, n_frames, width, height, fps, parent):
            assert parent == self.expected['original_output']
            assert 'contact_pair_v001' not in diagnostics
            return copy.deepcopy(self.expected['final_output']), copy.deepcopy(self.expected)

    def run(path, data, output):
        scope = dict(json=json, time=Clock(), Landing=landing, scalar=scalar, Parent=Parent)
        cls = frozen_function(path, 'Solution', scope)
        obj = cls.__new__(cls)
        obj.finished = False
        obj.output = output
        obj.expected = data['contact_pair_v001']
        obj.event_diagnostics = copy.deepcopy(data)
        obj.event_diagnostics.pop('contact_pair_v001')
        obj.contact_head = Head(obj.expected)
        obj.actual_fps = 25.0
        obj.video_wall_started = 0.0
        obj.runtime_metrics = {}
        meta = SimpleNamespace(video_id=data['video_id'] if 'video_id' in data else 'unused',
                               fps=25, width=1920, height=1080, n_frames=data['processed_frames'])
        meta.video_id = getattr(run, 'video_id', meta.video_id)
        values = [p.to_dict() for p in obj.finish_video(meta)]
        assert obj.output is output
        state = json.dumps(obj.event_diagnostics)
        assert obj.finish_video(meta) == []
        return values, state, obj.runtime_metrics

    with tarfile.open(archive) as tar:
        names = sorted(n for n in tar.getnames() if n.startswith('runs/P1/control_A/diagnostics/') and n.endswith('_events.json'))
        assert len(names) == 15
        for name in names:
            data = json.loads(tar.extractfile(name).read())
            vid = Path(name).name.removesuffix('_events.json')
            run.video_id = vid
            dirs = [runsroot / 'parent' / vid, runsroot / 'compact' / vid]
            results = []
            for root, dest in zip((oldroot, newroot), dirs):
                dest.mkdir(parents=True, exist_ok=False)
                results.append(run(root / REL, data, dest))
            assert results[0] == results[1], vid
            oldfiles = {p.name for p in dirs[0].iterdir()}
            assert oldfiles == {p.name for p in dirs[1].iterdir()} == {vid+'_events.json', vid+'_performance.json'}
            pretty = (dirs[0] / (vid+'_events.json')).read_text(encoding='utf-8')
            compact = (dirs[1] / (vid+'_events.json')).read_text(encoding='utf-8')
            assert json.dumps(json.loads(compact), indent=2)+'\n' == pretty
            assert (dirs[0] / (vid+'_performance.json')).read_bytes() == (dirs[1] / (vid+'_performance.json')).read_bytes()
            for root in (oldroot, newroot):
                assert run(root / REL, data, None)[:2] == results[0][:2]
            counts['videos'] += 1
            counts['pretty_bytes'] += len(pretty.encode('utf8'))
            counts['compact_bytes'] += len(compact.encode('utf8'))
            counts['returned_landings'] += len(results[0][0])
    # JSON spelling/ordering edge cases, including the original allow_nan=True behavior.
    edges = [None, {}, [], {'中文':'换行\n引号"与反斜杠\\', 'numbers':[0, -0.0, 1.0, 1e-30], 'bool':True},
             {'nonfinite':[float('nan'), float('inf'), -float('inf')]}]
    for obj in edges:
        pretty = json.dumps(scalar(obj), indent=2)+'\n'
        compact = json.dumps(scalar(obj), separators=(',', ':'))+'\n'
        assert json.dumps(json.loads(compact), indent=2)+'\n' == pretty
    receipt = dict(status='passed', started_at=started, finished_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
                   parent_commit='f5f21c1b076324bad0403e8dc88ae2099d371142',
                   entry='participant.contact_position_v001.solution:Solution',
                   runtime_files=len(newmanifest), changed_files=changed,
                   official_protected_files=protected, assets_unchanged=len(assets['assets']),
                   actual_finish_method_executed=True, upstream_and_head='Frozen saved outputs; no models executed',
                   deterministic_test_clock=True, exact_returned_landings=True, exact_memory_diagnostics=True,
                   exact_performance_files_under_fixed_clock=True, repeat_finish_and_no_output_passed=True,
                   format_edges=len(edges), **counts, new_model_forwards=0, ssh_connections=0,
                   full_inference_fps_measured=False, new_public_score_measured=False)
    save(EXP / 'analysis/verification.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == '__main__':
    main()
