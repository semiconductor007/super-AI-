"""Run the release from an isolated official-source copy with no experiment imports."""
import argparse, datetime, hashlib, json, pathlib, shutil, subprocess, tarfile, time


def now():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    stage = a.output / 'isolated'; stage.mkdir()
    with tarfile.open(a.archive, 'r:gz') as archive:
        manifest = json.load(archive.extractfile('manifest.json'))
        for name, digest in manifest['required_original_source_receipt']['expected_framework_hashes'].items():
            if not name.startswith('participant/basketball/'):
                continue
            source = a.repo / name; raw = source.read_bytes()
            assert hashlib.sha256(raw).hexdigest() == digest, name
            target = stage / name; target.parent.mkdir(parents=True, exist_ok=True); target.write_bytes(raw)
        for member in archive.getmembers():
            target = (stage / member.name).resolve()
            assert member.isfile() and target.is_relative_to(stage.resolve()) and not target.exists()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(archive.extractfile(member).read())
        for row in manifest['files']:
            raw = (stage / row['path']).read_bytes()
            assert len(raw) == row['bytes'] and hashlib.sha256(raw).hexdigest() == row['sha256']
    program = r'''
import sys,pathlib,json,av,numpy as np
root=pathlib.Path(sys.argv[1]);sys.path.insert(0,str(root/'participant/basketball'))
from core.types import RunContext,VideoMeta
from participant.bb_tracklet_link_v1.solution import Solution
video=pathlib.Path(sys.argv[2]); output=root/'smoke_output';output.mkdir()
solution=Solution();context=RunContext(str(root/'empty_input'),str(output),'cpu');solution.prepare(context)
with av.open(str(video)) as container:
 stream=container.streams.video[0]; fps=float(stream.average_rate)
 meta=VideoMeta('release_smoke',str(video),'smoke','main',fps,stream.width,stream.height,40)
 solution.reset(meta)
 count=0
 for frame in container.decode(stream):
  rgb=frame.to_ndarray(format='rgb24'); tracks=solution.process_frame(rgb,{'frame_id':count,'video_id':meta.video_id})
  assert tracks==[];count+=1
  if count==40:break
 assert count==40
 rows=solution.finish_video(meta);assert rows and solution.finish_video(meta)==[]
 assert all(0<=r.frame_id<40 and r.track_id>0 and np.isfinite(r.bbox).all() for r in rows)
 debug=solution.last_link_debug
 solution.reset(meta);assert not solution.buffer and not solution.flushed
for name,module in sys.modules.copy().items():
 if name=='participant' or name.startswith('participant.'):
  path=getattr(module,'__file__',None)
  if path:assert pathlib.Path(path).resolve().is_relative_to(root.resolve()),(name,path)
 assert 'experiments' not in str(getattr(module,'__file__','')).replace('\\','/').split('/')
result={'actual_model_frames':40,'emitted_rows':len(rows),'second_finish_empty':True,'reset_fresh':True,
 'all_participant_imports_from_isolated_release':True,'no_experiment_imports':True,'solution_info':context.info,'flush_debug':debug}
(root/'smoke_verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
'''
    command = [str(a.python), '-I', '-c', program, str(stage), str(a.video)]
    start = now(); elapsed = time.perf_counter()
    with (a.output / 'stdout_console.txt').open('w', encoding='utf-8') as stdout, (a.output / 'stderr_console.txt').open('w', encoding='utf-8') as stderr:
        child = subprocess.Popen(command, cwd=stage, stdout=stdout, stderr=stderr)
        code = child.wait()
    receipt = {'command': command, 'pid': child.pid, 'started_at': start, 'finished_at': now(),
               'wall_sec': time.perf_counter() - elapsed, 'exit_code': code,
               'archive_sha256': hashlib.sha256(a.archive.read_bytes()).hexdigest()}
    (a.output / 'process.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
    assert code == 0, 'Preserve failed release smoke and inspect stderr'
    shutil.copyfile(stage / 'smoke_verification.json', a.output / 'verification.json')
    print(json.dumps({'exit_code': code, 'archive_SHA_verified': True, 'actual_model_frames': 40}))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for name in ['repo', 'archive', 'output', 'python', 'video']:
        p.add_argument('--' + name, type=pathlib.Path, required=True)
    main(p.parse_args())
