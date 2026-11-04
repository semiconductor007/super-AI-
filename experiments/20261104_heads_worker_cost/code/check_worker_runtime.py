"""Fixed-head equivalence and bounded worker lifecycle checks, no labels or scoring."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import shutil

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
VERSION = EXP / "versions/heads_worker_v001"
PINGPANG = VERSION / "participant/pingpang"
OLD = WORK / "experiments/20261103_heads_runtime_and_3d"
sys.path.insert(0, str(PINGPANG))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def alive(pid):
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel.OpenProcess.restype = wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes = [wintypes.HANDLE]
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return ctypes.get_last_error() != 87
        try:
            code = wintypes.DWORD()
            if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)):
                raise ctypes.WinError(ctypes.get_last_error())
            return code.value == 259
        finally:
            kernel.CloseHandle(handle)
    path = Path(f"/proc/{pid}/stat")
    try:
        return path.read_text().rsplit(") ", 1)[1].split()[0] != "Z"
    except FileNotFoundError:
        return False


def wait_gone(pid):
    deadline = time.perf_counter()+5.
    while alive(pid) and time.perf_counter() < deadline:
        time.sleep(.05)
    assert not alive(pid), f"Worker {pid} remains alive"


FAKE = '''import argparse,json,os,pathlib,sys,time
p=argparse.ArgumentParser();p.add_argument('--weights');p.add_argument('--mode');p.add_argument('--identity');a=p.parse_args()
mode=pathlib.Path(__file__).stem
proc=pathlib.Path('/proc/self/stat');ticks=int(proc.read_text().rsplit(') ',1)[1].split()[19]) if proc.is_file() else None
def send(x): print(json.dumps(x),flush=True)
if mode=='startup_fail': send(dict(kind='error',error='injected startup failure'));sys.exit(1)
send(dict(kind='ready',pid=os.getpid(),worker_identity=a.identity,proc_start_ticks=ticks,threads=2,cpu_only=True,info=dict(synthetic=True),startup_seconds=0.,interop_threads=1))
if mode=='crash': os._exit(7)
if mode.startswith('hang'): time.sleep(120)
for line in sys.stdin:
 r=json.loads(line)
 if mode=='wrong_id': send(dict(kind='result',id=r['id']+1,scores={},forward_seconds=0.))
 else: send(dict(kind='result',id=r['id'],scores=dict(joint_delete=False),forward_seconds=0.))
'''


def faults(output, doc):
    from participant.heads_worker_v001.client import WorkerHeads
    fake = output / "fixtures"
    fake.mkdir()
    for mode in ("startup_fail", "crash", "hang", "hang_large", "wrong_id", "echo"):
        (fake/(mode+".py")).write_text(FAKE, encoding="utf-8")
    feature = dict(sequence_2d=[[.12345678901234567]*23 for _ in range(15)], summary_2d=[.2]*27)
    for mode in ("startup_fail", "crash", "hang", "hang_large", "wrong_id"):
        started = time.perf_counter()
        failed = False
        child = None
        try:
            child = WorkerHeads("unused", "joint", output/mode/"stderr.log", startup_timeout=3.,
                                response_timeout=.4, worker_script=fake/(mode+".py"))
            value = feature if mode != "hang_large" else dict(sequence_2d=[[.12345678901234567]*23 for _ in range(220)],summary_2d=[.2]*27)
            child(value)
        except (RuntimeError, TimeoutError, BrokenPipeError):
            failed = True
        finally:
            if child:
                child.close()
        assert failed
        receipt = json.loads((output/mode/"lifecycle.json").read_text(encoding="utf-8"))
        wait_gone(receipt["pid"])
        assert receipt["closed"] and not receipt["reader_alive"] and not receipt["writer_alive"]
        assert time.perf_counter()-started < 12.
        doc["faults"].append(dict(mode=mode, elapsed_seconds=time.perf_counter()-started, receipt=receipt,
                                 scope="transport-only oversized synthetic shape, no model" if mode=="hang_large" else "synthetic worker"))
    # Separate process termination exercises true atexit and pipe EOF, not a mocked call.
    harness = fake / "parent.py"
    harness.write_text("import sys,os,json\nfrom pathlib import Path\nsys.path.insert(0,"+repr(str(PINGPANG))+")\n"
        "from participant.heads_worker_v001.client import WorkerHeads\n"
        "c=WorkerHeads('unused','joint',Path(sys.argv[2])/'stderr.log',worker_script=Path(sys.argv[3]))\n"
        "print(json.dumps(dict(pid=c.process.pid)),flush=True)\n"
        "if sys.argv[1]=='exception': raise RuntimeError('injected parent exception')\n"
        "if sys.argv[1]=='hard_exit': os._exit(11)\n", encoding="utf-8")
    for mode in ("normal", "exception", "hard_exit"):
        proc = subprocess.run([sys.executable, "-B", str(harness), mode, str(output/("parent_"+mode)), str(fake/"echo.py")],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=15.)
        (output/("parent_"+mode+".log")).write_bytes(proc.stderr)
        pid = json.loads(proc.stdout.decode().strip())["pid"]
        wait_gone(pid)
        assert proc.returncode == {"normal":0,"exception":1,"hard_exit":11}[mode]
        if mode != "hard_exit":
            receipt=json.loads((output/("parent_"+mode)/"lifecycle.json").read_text(encoding="utf-8"))
            assert receipt["closed"] and receipt["exit_code"]==0
        doc["parent_exits"].append(dict(mode=mode, parent_exit=proc.returncode, child_pid=pid, child_gone=True))


def equivalence(output, doc):
    import numpy as np
    import torch
    from participant.heads_runtime_v001.loader import CPUHeads
    from participant.heads_worker_v001.client import WorkerHeads
    features_path = WORK/"experiments/20261103_native_dual_evidence/runs/features_2d_v001/features_2d.npz"
    index_path = features_path.parent/"metadata/candidate_index.jsonl"
    membership_path = WORK/"experiments/20261103_dual_path_rebuild/runs/reservoir_v001/metadata/candidate_membership.jsonl"
    for path, expected in ((features_path,"cf46a903bcedfc9ba508930fae9a4a30070899fd0353fd15fa73b39ee44534d3"),
        (index_path,"e8c115a31d0425037c47ee9cf8e301c4d3094e186e62137f3c9c0f4fba31eeea"),
        (membership_path,"3ef94f5a1a1861d7136afda50fba032cba6f19ebae5b252a54894df93390ac5f")):
        assert sha(path)==expected
    indices = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines()]
    membership = [json.loads(line) for line in membership_path.read_text(encoding="utf-8").splitlines()]
    parents = {row["candidate_id"] for row in membership if row["p1_parent_member"]}
    rows = [r["row_index"] for r in indices if r["candidate_id"] in parents]
    assert len(rows)==799 and len(parents)==799
    data = np.load(features_path, allow_pickle=False)
    features = [dict(sequence_2d=data["sequence_2d"][i].tolist(), summary_2d=data["summary_2d"][i].tolist()) for i in rows]
    before = (torch.get_num_threads(),torch.get_num_interop_threads())
    reference = CPUHeads(OLD/"weights/final_v001", "joint")
    worker = WorkerHeads(VERSION/"participant/pingpang/participant/weights/heads_final_v001", "joint", output/"real_worker/stderr.log")
    max_difference = 0.
    reference_time = worker_time = 0.
    try:
        for feature in features:
            start = time.perf_counter(); left = reference(feature); reference_time += time.perf_counter()-start
            start = time.perf_counter(); right = worker(feature); worker_time += time.perf_counter()-start
            doc["real_head_forwards"] += 4
            for key in ("tcn_scores", "mlp_scores"):
                max_difference = max(max_difference, float(np.max(np.abs(np.array(left[key])-right[key]))))
                assert np.allclose(left[key], right[key], atol=1e-7, rtol=1e-6)
            for key in ("tcn_delete", "mlp_delete", "joint_delete"):
                assert left[key] is right[key]
            assert before == (torch.get_num_threads(),torch.get_num_interop_threads())
        doc["equivalence"] = dict(rows=799, max_probability_difference=max_difference, flags_exact=True,
            atol=1e-7, rtol=1e-6, reference_forward_seconds=reference_time, worker_roundtrip_seconds=worker_time,
            worker_startup_and_load_seconds=worker.info["worker"]["startup_and_load_seconds"],
            parent_threads=before, worker=worker.receipt())
    finally:
        pid = worker.process.pid
        worker.close()
        wait_gone(pid)
    doc["equivalence"]["close"] = json.loads((output/"real_worker/lifecycle.json").read_text(encoding="utf-8"))
    assert doc["equivalence"]["close"]["exit_code"] == 0


def stream_lifecycle(output, doc):
    from core.types import RunContext, VideoMeta
    import participant.p1_entry as parent_module
    import participant.heads_worker_v001.solution as new_module
    from participant.heads_runtime_v001.solution import JointSolution as Reference
    ys = [20.,22.,25.,31.,37.,45.,50.,46.,40.,34.,29.,25.,21.,22.,25.,31.,40.,47.,52.,46.,40.,30.,24.,20.]
    class Detector:
        def __init__(self): self.reset()
        def reset(self): self.i=0
        def detect(self, frame, width, height):
            i=self.i; self.i+=1
            return dict(x=50.,y=ys[max(0,i-1)],conf=.9)
    original = parent_module.prepare_detector
    parent_module.prepare_detector = lambda owner,context:setattr(owner,"det",Detector())
    new = new_module.JointWorkerSolution()
    try:
        reference = Reference()
        reference.prepare(RunContext("unused",str(output/"lifecycle_reference"),"cpu"))
        new.prepare(RunContext("unused",str(output/"lifecycle_worker"),"cpu"))
        pid = new.heads.process.pid
        for vid in ("synthetic_a","synthetic_b"):
            meta = VideoMeta(vid,"unused","unused",25,200,100,len(ys))
            reference.reset(meta);new.reset(meta)
            left,right=[],[]
            for fid in range(len(ys)):
                frame=dict(frame_id=fid,pts=8.+fid*.04,width=200,height=100,video_id=vid)
                a=reference.process_frame(None,frame);b=new.process_frame(None,frame)
                assert [x.to_dict() for x in a]==[x.to_dict() for x in b]
                left.extend(a);right.extend(b)
            a=reference.finish_video(meta);b=new.finish_video(meta)
            assert [x.to_dict() for x in a]==[x.to_dict() for x in b]
            left.extend(a);right.extend(b)
            assert reference.last_emit==new.last_emit and reference.emission_history==new.emission_history
            assert reference.head_stream.decisions==new.head_stream.decisions
            assert new.heads.process.pid==pid and new.head_stream.closed
        assert new.heads.requests==4
        doc["real_head_forwards"] += 16
        doc["stream_lifecycle"] = dict(videos=2,parent_centers=4,worker= new.heads.receipt(),
            releases_equal_each_native_frame=True, decisions_equal=True, cooldown_equal=True, one_worker=True)
        # Re-entry before the prior video finishes closes the same child and fails loudly.
        new.reset(meta)
        failed=False
        try:new.reset(meta)
        except ValueError:failed=True
        assert failed and new.heads.closed
        wait_gone(pid)
        doc["stream_lifecycle"]["incomplete_video_reset_closes_worker"] = True
    finally:
        new.close()
        parent_module.prepare_detector=original


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--output",type=Path,required=True);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    started=time.perf_counter()
    doc=dict(schema="heads_worker_checks.v1",passed=False,started_utc=datetime.now(timezone.utc).isoformat(),python=sys.executable,
        training_runs=0,scoring_runs=0,gpu_calls=0,labels_read=False,real_head_forwards=0,faults=[],parent_exits=[])
    manifest=VERSION/"runtime_manifest.json"
    doc["runtime_manifest_sha256"]=sha(manifest)
    doc["checker_sha256"]=sha(Path(__file__))
    doc["weight_manifest_sha256"]=sha(VERSION/"participant/pingpang/participant/weights/heads_final_v001/manifest.json")
    doc["source_sha256"]={p.relative_to(EXP).as_posix():sha(p) for p in sorted((VERSION/"participant/pingpang/participant/heads_worker_v001").glob("*.py"))}
    (args.output/"source").mkdir()
    for relative in doc["source_sha256"]:
        shutil.copyfile(EXP/relative,args.output/"source"/Path(relative).name)
    shutil.copyfile(__file__,args.output/"source/check_worker_runtime.py")
    shutil.copyfile(manifest,args.output/"source/runtime_manifest.json")
    try:
        for row in json.loads(manifest.read_text())["files"]:
            assert sha(VERSION/"participant"/row["path"])==row["sha256"]
        faults(args.output,doc)
        equivalence(args.output,doc)
        stream_lifecycle(args.output,doc)
        assert sha(manifest)==doc["runtime_manifest_sha256"]
        doc["passed"]=True
    except BaseException as error:
        doc.update(error=str(error),traceback=traceback.format_exc())
    doc.update(elapsed_seconds=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat())
    (args.output/"receipt.json").write_text(json.dumps(doc,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(doc,ensure_ascii=False,indent=2))
    return 0 if doc["passed"] else 1


if __name__=="__main__":
    raise SystemExit(main())
