"""Frozen ROI-track capture and ninety full-frame drift checks; no training."""
from __future__ import annotations
import argparse
from collections import Counter, defaultdict, deque
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
import traceback
import zipfile

CODE = Path(__file__).resolve().parent
EXP, ROOT = CODE.parent, CODE.parents[2]
OLD = ROOT/'experiments/20261110_selective_ball_recheck'
OLD_BUNDLE = OLD/'runs/packet_v001/bundle'
OLD_RESULTS = OLD/'runs/server_full_runtime_v001/collection_20261110T064933550689Z/extracted/runs/probe_v001/diagnostic'
FIXED = dict(server_base='/mnt/storage/experiments/20261110_roi_track_rebuild/server_batches/probe_v001',
    timeout_seconds=0, verify_command=['python','-B','code/track_packet.py','--bundle-root','.'],
    execute_command=['python','-u','-B','bundle/code/track_packet.py','--bundle-root','bundle','--output','runs/probe_v001'],
    status_paths=['runs/probe_v001/batch_receipt.json'])


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


api = module('track_existing_batch', (CODE if (CODE/'run_external130_batch.py').exists() else OLD_BUNDLE/'code')/'run_external130_batch.py')
p = module('track_original_probe', (CODE if (CODE/'probe_gpu.py').exists() else OLD_BUNDLE/'code')/'probe_gpu.py')
require = p.require


def copy(source, target):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def inspect(bundle, workspace=None):
    api.verify_payload(bundle)
    contract = api.read(bundle/'runtime_contract.json')
    api.exact(bundle/'plan.json', contract['track_plan_sha256'])
    plan = api.read(bundle/'plan.json')
    require(plan['schema'] == 'roi_track_probe.v1', 'Unexpected track plan')
    videos = {v['clip_id']:v for v in plan['videos']}
    require(len(videos) == len(plan['videos']) and set(videos) <= set(contract['development_video_ids']),
            'Only development121 media are permitted')
    cases = plan['cases']
    counts = Counter(c['kind'] for c in cases)
    require(set(counts) == {'full_check','roi_track'} and counts['full_check'] == 90 and 0 < counts['roi_track'] <= 2022
            and len({c['case_id'] for c in cases}) == len(cases), 'Unexpected ROI/full-check budget')
    previous = api.read(bundle/'previous_full_checks.json')
    for case in cases:
        video, center = videos[case['video_id']], case['center_frame']
        require(case['frames'] == [center-1,center,center+1] and 0 < center < video['frame_count']-1,
                'Expected three real adjacent frames')
        arm = 'roi' if case['kind'] == 'roi_track' else 'full'
        require(case['arms'] == [arm], 'Only one frozen arm per case is allowed')
        if arm == 'roi':
            x0,y0,x1,y1 = case['crop_xyxy']
            require(all(type(x) is int for x in case['crop_xyxy'])
                    and 0 <= x0 < x1 <= video['width'] and 0 <= y0 < y1 <= video['height']
                    and x1-x0 == video['width']//2 and y1-y0 == video['height']//2,
                    'Expected the same fixed half-image crop for all three frames')
        else:
            require(case['case_id'] in previous and previous[case['case_id']]['frames'] == case['frames']
                    and previous[case['case_id']]['video_id'] == case['video_id'], 'Old90 check identity differs')
    project = Path(workspace)/'participant/pingpang' if workspace else Path(contract['server_project'])
    for name,digest in contract['official_runtime_sha256'].items():
        api.exact(api.contained(project,name),digest)
    api.exact(bundle/'code/probe_component_decoder.py',contract['component_decoder_sha256'])
    if workspace is None:
        for name in ('engine','onnx'):
            api.exact(contract[name]['server_path'],contract[name]['sha256'])
    for video in videos.values():
        pts = video['pts_seconds']
        require(len(pts) == video['frame_count'] and all(math.isfinite(t) for t in pts)
                and all(a < b for a,b in zip(pts,pts[1:])), 'Invalid native PTS')
        media = Path(video['local_path']) if workspace else api.contained(contract['server_input_root'],video['path'])
        api.exact(media,video['media_sha256'])
    return plan,contract,previous


def prepare(packet, plan_path):
    require(packet.is_relative_to(EXP/'runs') and not packet.exists(),'Use a fresh packet directory')
    bundle = packet/'bundle'
    bundle.mkdir(parents=True)
    copy(plan_path,bundle/'plan.json')
    contract = api.read(OLD_BUNDLE/'runtime_contract.json')
    contract['track_plan_sha256'] = api.sha(plan_path)
    contract['previous_results_sha256'] = api.sha(OLD_RESULTS/'probe_results.jsonl')
    api.exact(OLD_RESULTS/'probe_results.jsonl',api.read(OLD_RESULTS/'summary.json')['result_sha256'])
    previous = {}
    for line in (OLD_RESULTS/'probe_results.jsonl').read_text(encoding='utf-8').splitlines():
        row = json.loads(line)
        previous[row['case_id']] = dict(video_id=row['video_id'],frames=row['frames'],
            full=row['arms']['full'],raw_rgb_sha256=row['raw_rgb_sha256'])
    require(len(previous) == 90,'Expected the original ninety completed full checks')
    api.save(bundle/'previous_full_checks.json',previous)
    api.save(bundle/'runtime_contract.json',contract)
    for name in ('run_external130_batch.py','public_heads_batch.py','probe_gpu.py','probe_component_decoder.py'):
        copy(OLD_BUNDLE/'code'/name,bundle/'code'/name)
    copy(Path(__file__),bundle/'code/track_packet.py')
    if (EXP/'protocol_v001.json').exists():
        copy(EXP/'protocol_v001.json',bundle/'protocol_v001.json')
    files = [dict(path=f.relative_to(bundle).as_posix(),bytes=f.stat().st_size,sha256=api.sha(f))
             for f in sorted(bundle.rglob('*')) if f.is_file()]
    api.save(bundle/'PAYLOAD_MANIFEST.json',dict(labels_included=False,files=files))
    inspect(bundle,ROOT)
    archive = packet/'roi_track_probe_v001.zip'
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as stream:
        for name in [r['path'] for r in files]+['PAYLOAD_MANIFEST.json']:
            stream.write(bundle/name,name)
    api.save(packet/'job.json',dict(FIXED,archive_local_path=archive.relative_to(ROOT).as_posix(),
        archive_bytes=archive.stat().st_size,archive_sha256=api.sha(archive)))
    print(json.dumps(dict(packet=str(packet),bytes=archive.stat().st_size,sha256=api.sha(archive),
                         network_calls=0,model_calls=0)),flush=True)


def capture_case(case, video, frames, detector, infer, decode, previous):
    arm = case['arms'][0]
    crop = case['crop_xyxy'] if arm == 'roi' else None
    if crop:
        x0,y0,x1,y1 = crop
        width,height,offset = x1-x0,y1-y0,(x0,y0)
    else:
        width,height,offset = video['width'],video['height'],(0,0)
    tick = time.perf_counter()
    value = p.make_input(frames,detector._normalize,crop)
    prepare_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    heat = infer(value)
    infer_seconds = time.perf_counter()-tick
    tick = time.perf_counter()
    channels = p.decode_channels(heat,decode,width,height,offset,case['frames'],video['pts_seconds'],5)
    result = dict(case_id=case['case_id'],segment_id=case.get('segment_id'),kind=case['kind'],
        video_id=case['video_id'],center_frame=case['center_frame'],frames=case['frames'],crop_xyxy=case['crop_xyxy'],
        frame_pts_seconds=[video['pts_seconds'][i] for i in case['frames']],
        arms={arm:dict(center=channels[1]['all_pixel'],reliable=channels[1]['reliable'],channels=channels,
            input_sha256=hashlib.sha256(value.tobytes()).hexdigest(),model_calls=1,
            seconds=dict(prepare=prepare_seconds,infer=infer_seconds,diagnostic_decode=time.perf_counter()-tick))})
    if arm == 'full':
        old = previous[case['case_id']]
        result['full_vs_previous_run'] = p.compare_points(channels[1]['all_pixel'],old['full']['center'])
        result['input_matches_previous_run'] = result['arms']['full']['input_sha256'] == old['full']['input_sha256']
        result['rgb_matches_previous_run'] = [hashlib.sha256(f.tobytes()).hexdigest() for f in frames] == old['raw_rgb_sha256']
        result['channels_match_previous_run'] = channels == old['full']['channels']
        result['full_vs_cached_ch1'] = p.compare_points(channels[1]['all_pixel'],case['base_ch1'])
    return result


def run_capture(bundle,output,plan,contract,previous):
    import av
    import cv2
    import numpy as np
    import torch
    project = Path(contract['server_project'])
    sys.path.insert(0,str(project))
    from core.trt import TrtModel
    detector = p.module('track_official_detector',project/'participant/ball_detector.py').BallDetector
    decode = p.module('track_component_decoder',bundle/'code/probe_component_decoder.py').decode
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    tick = time.perf_counter()
    model = TrtModel(contract['engine']['server_path'])
    require(model.input_shape == (1,9,288,512) and model.output_shape == (1,3,288,512),'Unexpected model shape')
    model.infer(p.make_input([np.zeros((288,512,3),np.uint8)]*3,detector._normalize))
    preparation_seconds = time.perf_counter()-tick
    reports,checks = [],[]
    calls = 0
    with (output/'probe_results.jsonl').open('x',encoding='utf-8') as out:
        passes = [(phase,video) for phase in ('full_check','roi_track') for video in plan['videos']
                  if any(c['kind'] == phase and c['video_id'] == video['clip_id'] for c in plan['cases'])]
        for phase,video in passes:
            if phase == 'roi_track':
                require(len(checks) == 90, 'All ninety drift checks must pass before ROI inference')
            cases = [c for c in plan['cases'] if c['video_id'] == video['clip_id'] and c['kind'] == phase]
            by_end = defaultdict(list)
            for case in cases:
                by_end[case['center_frame']+1].append(case)
            needed = {i for case in cases for i in case['frames']}
            recent = deque(maxlen=3)
            count = emitted = rgb_count = 0
            seconds = Counter()
            tick_video = time.perf_counter()
            with av.open(str(api.contained(contract['server_input_root'],video['path']))) as container:
                iterator = iter(container.decode(container.streams.video[0]))
                while True:
                    tick = time.perf_counter()
                    try:
                        frame = next(iterator)
                    except StopIteration:
                        break
                    seconds['decode'] += time.perf_counter()-tick
                    require(count < video['frame_count'] and frame.pts is not None and frame.time_base is not None
                            and abs(float(frame.pts*frame.time_base)-video['pts_seconds'][count]) <= 1e-8
                            and (frame.width,frame.height) == (video['width'],video['height']),'Native PTS/shape differs')
                    if count in needed:
                        tick = time.perf_counter()
                        recent.append((count,frame.to_ndarray(format='rgb24')))
                        rgb_count += 1
                        seconds['rgb_conversion'] += time.perf_counter()-tick
                    for case in by_end.get(count,[]):
                        require([i for i,_ in recent] == case['frames'],'Three-frame pixel mapping differs')
                        result = capture_case(case,video,[f for _,f in recent],detector,model.infer,decode,previous)
                        result['plan_sha256'] = contract['track_plan_sha256']
                        for arm in result['arms'].values():
                            seconds.update(arm['seconds'])
                        out.write(json.dumps(result,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n')
                        emitted += 1
                        calls += 1
                        if case['kind'] == 'full_check':
                            checks.append({k:v for k,v in result.items() if k in
                                ('case_id','video_id','full_vs_previous_run','input_matches_previous_run','rgb_matches_previous_run','channels_match_previous_run')})
                            require(result['input_matches_previous_run'] and result['rgb_matches_previous_run']
                                    and result['channels_match_previous_run'], 'Full-frame drift: ' + case['case_id'])
                    count += 1
            require(count == video['frame_count'] and emitted == len(cases),'Incomplete video/cases')
            out.flush()
            reports.append(dict(phase=phase,video_id=video['clip_id'],native_frames_decoded=count,rgb_frames=rgb_count,
                cases=emitted,seconds=dict(seconds),wall_seconds=time.perf_counter()-tick_video))
            print(json.dumps(dict(video_passes=len(reports),cases=calls)),flush=True)
    require(calls == len(plan['cases']) and len(checks) == 90,'Capture call count differs')
    api.save(output/'summary.json',dict(schema='roi_track_probe_result.v1',completed=True,cases=calls,videos=len(plan['videos']),
        model_calls=calls,warmup_calls=1,training_runs=0,labels_read=False,official_fps=None,
        plan_sha256=contract['track_plan_sha256'],engine=contract['engine'],onnx=contract['onnx'],
        preparation_seconds=preparation_seconds,result_sha256=api.sha(output/'probe_results.jsonl'),
        full_check_drift_passed=True,full_checks_passed=90,full_checks=checks,per_video=reports))


def execute(bundle,output):
    plan,contract,previous = inspect(bundle)
    if output is None:
        print('Frozen ROI-track plan, old90 controls, same engine and media verified; no forward',flush=True)
        return
    require(sys.platform == 'linux','Neural forwards require the authorized server')
    output.mkdir(parents=True,exist_ok=False)
    helper,start = api.helper_module(),time.perf_counter()
    env = api.environment_for(contract['environment'])
    project = Path(contract['server_project']).parent
    receipt = dict(completed=False,exit_code=1,pid=os.getpid(),started_utc=datetime.now(timezone.utc).isoformat(),
        plan_sha256=contract['track_plan_sha256'],engine_sha256=contract['engine']['sha256'],preflight={})
    api.save(output/'batch_receipt.json',receipt)
    try:
        checks = [('gpu_inventory',['nvidia-smi','-L']),('gpu_busy',['nvidia-smi','--id=0',
            '--query-compute-apps=pid,process_name','--format=csv,noheader'])]
        for task in ('pingpang','basketball'):
            for script,args in (('integrity.py',['--verify']),('scripts/check_env.py',[])):
                checks.append((task+'_'+Path(script).stem,[sys.executable,'-B',str(project/task/script),*args]))
        for name,command in checks:
            log = output/(name+'.log')
            result = helper.command(command,log,120,env,cwd=project)
            receipt['preflight'][name] = result
            require(not result['exit_code'] and not result['stop_reason'],'Preflight failed: '+name)
            if name == 'gpu_busy':
                require(log.read_text().strip() in ('','No running processes found'),'GPU0 is occupied')
        os.environ.clear()
        os.environ.update(env)
        run_capture(bundle,output,plan,contract,previous)
        api.verify_payload(bundle)
        receipt.update(completed=True,exit_code=0,files={name:api.sha(output/name)
                       for name in ('probe_results.jsonl','summary.json')})
    except BaseException:
        receipt['error'] = traceback.format_exc()
        raise
    finally:
        receipt.update(ended_utc=datetime.now(timezone.utc).isoformat(),wall_seconds=time.perf_counter()-start)
        api.save(output/'batch_receipt.json',receipt)
        (output/'batch.exit_code.txt').write_text(str(receipt['exit_code'])+'\n',encoding='ascii')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--prepare',type=Path)
    ap.add_argument('--plan',type=Path,default=EXP/'runs/plan_v001/plan.json')
    ap.add_argument('--bundle-root',type=Path)
    ap.add_argument('--local-workspace',type=Path)
    ap.add_argument('--output',type=Path)
    args,remaining = ap.parse_known_args()
    if args.prepare:
        prepare(args.prepare.resolve(),args.plan.resolve())
    elif args.bundle_root:
        if args.local_workspace:
            require(args.output is None,'Local verification cannot run neural inference')
            inspect(args.bundle_root.resolve(),args.local_workspace.resolve())
            print('Local packet/media verification passed; no model/network calls',flush=True)
        else:
            execute(args.bundle_root.resolve(),args.output.resolve() if args.output else None)
    else:
        path = ROOT/'experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py'
        api.exact(path,'a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059')
        transport = module('track_existing_transport',path)
        transport.EXP,transport.ROOT,transport.FIXED = EXP,ROOT,FIXED
        sys.argv = [sys.argv[0],*remaining]
        transport.main()


if __name__ == '__main__':
    main()
