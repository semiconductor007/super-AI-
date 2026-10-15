"""Isolated ORT denormal test on actual RGB crops; does not change frozen regression."""
import argparse, datetime, hashlib, json, os, pathlib, sys, time
import av, cv2, numpy as np, onnxruntime as ort

def main(a):
    a.output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(1)
    sys.path.insert(0, str(a.task_root.resolve()))
    from participant.bb_reid_v1.embedder import Embedder
    v = json.loads((a.input/'manifest.json').read_text(encoding='utf-8'))['videos'][0]
    selected = {0, 100, 600}
    rows = {}
    with a.cache.open(encoding='utf-8') as f:
        for frame_id in range(max(selected)+1):
            r = json.loads(f.readline())
            if frame_id in selected:
                assert r['video_id'] == v['video_id'] and r['frame_id'] == frame_id
                rows[frame_id] = r
    frames = {}
    with av.open(str((a.input/v['path']).resolve())) as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i in selected: frames[i] = frame.to_ndarray(format='rgb24')
            if i == max(selected): break
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.add_session_config_entry('session.set_denormal_as_zero', str(a.denormal))
    model = Embedder.__new__(Embedder)
    model.session = ort.InferenceSession(str(a.model), sess_options=options, providers=['CPUExecutionProvider'])
    model.mean = np.asarray([.485,.456,.406],np.float32).reshape(1,3,1,1)
    model.std = np.asarray([.229,.224,.225],np.float32).reshape(1,3,1,1)
    out = {}; arrays = {}
    for frame_id in sorted(selected):
        r = rows[frame_id]
        dets = np.asarray(r['detections'], dtype=r['dtype']).reshape(-1,5)
        model.extract(frames[frame_id], dets)
        times = []
        for repeat in range(3):
            start = time.perf_counter()
            value = model.extract(frames[frame_id], dets)
            times.append(time.perf_counter()-start)
            arrays[f'f{frame_id}_r{repeat}'] = value
        out[str(frame_id)] = {'detections':len(dets),'times':times,'median':float(np.median(times))}
    np.savez(a.output/'features.npz', **arrays)
    report = {'pid':os.getpid(),'at':datetime.datetime.now().astimezone().isoformat(),
        'denormal_as_zero':a.denormal,'ORT':ort.__version__,'model_sha256':hashlib.sha256(a.model.read_bytes()).hexdigest(),
        'source':'https://github.com/microsoft/onnxruntime/blob/v1.18.1/include/onnxruntime/core/session/onnxruntime_session_options_config_keys.h',
        'scope':'3 selected real frames, 3 repeats, not full inference FPS; concurrent fixed regression is live', 'frames':out}
    (a.output/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for n in ['task-root','input','cache','model','output']: p.add_argument('--'+n,type=pathlib.Path,required=True)
    p.add_argument('--denormal',type=int,choices=[0,1],required=True)
    main(p.parse_args())
