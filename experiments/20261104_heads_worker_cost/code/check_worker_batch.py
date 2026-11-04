"""Local CPU/file checks for ABBA gates, cleanup ownership and delta assembly; zero models."""
import argparse
import ast
import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import shutil
import traceback
import zipfile

EXP = Path(__file__).resolve().parents[1]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reject(call):
    try:
        call()
    except (ValueError, RuntimeError, FileExistsError):
        return
    raise AssertionError("Expected rejection")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--output", required=True, type=Path)
    args = ap.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    result = dict(completed=False, model_calls=0, GT_read=False, network_calls=0, checks=[])
    batch = load(EXP / "code/worker_cost_batch.py", "checked_worker_batch")
    transport = load(EXP / "code/worker_cost_transport.py", "checked_worker_transport")
    try:
        paths = [EXP / "code" / name for name in ("worker_cost_batch.py", "worker_cost_transport.py", "prepare_worker_packet.py", "check_worker_batch.py")]
        for path in paths:
            ast.parse(path.read_text(encoding="utf-8"))
            (out / "source").mkdir(exist_ok=True)
            shutil.copyfile(path, out / "source" / path.name)
        result["checks"].append("four_source_AST_and_snapshots")
        previous, assembler = transport.helpers()
        old_source = EXP.parents[1] / "experiments/20261103_heads_runtime_and_3d/runs/runtime_public_payload_v001/fresh_unpack"
        old_helper = batch.load_module(old_source / "code/public_heads_batch.py", "check_previous_public_helper")
        old_protocol, index = old_helper.verify_assets(old_source)
        original = EXP.parents[1] / "experiments/20261103_heads_runtime_and_3d/runs/server_public_v001/collection_20261103T072513288231Z/extracted/runs/public_heads_v001/JOINT"
        copied = out / "prior_public_JOINT_readonly_copy"
        copied.mkdir()
        for name in ("run_status.json", "predictions.jsonl"):
            shutil.copyfile(original / name, copied / name)
        shutil.copytree(original / "heads_runtime", copied / "heads_runtime")
        docs, validation = batch.inspect_head_run(copied, old_helper, index, old_protocol)
        assert validation["verified"] and validation["parent_events"] == 113
        result["prior_readonly_reconstruction"] = validation
        result["checks"].append("prior_public15_113_parent_events_full_features_and_delete_ledger_no_model_or_GT")
        assert batch.compare_documents(docs, copy.deepcopy(docs))["equivalent"]
        changed = copy.deepcopy(docs)
        changed[0]["decisions"][0]["released_at_input_frame"] += 1
        reject(lambda: batch.compare_documents(docs, changed))
        changed = copy.deepcopy(docs)
        changed[0]["decisions"][0]["scores"]["joint_delete"] = not changed[0]["decisions"][0]["scores"]["joint_delete"]
        reject(lambda: batch.compare_documents(docs, changed))
        changed = copy.deepcopy(docs)
        changed[0]["decisions"][0]["scores"]["tcn_scores"][0] += 1e-3
        reject(lambda: batch.compare_documents(docs, changed))
        changed = copy.deepcopy(docs)
        changed[0]["decisions"][0]["scores"]["tcn_scores"][0] += 1e-8
        assert batch.compare_documents(docs, changed)["equivalent"]
        result["checks"].append("exact_release_and_flags_probability_tolerance_accept_reject")
        worker_folder = out / "worker_fixture"
        (worker_folder / "heads_worker").mkdir(parents=True)
        identity = dict(pid=7654321, proc_start_ticks=1234, worker_identity="a" * 32)
        counts = dict(intra=16, interop=16)
        worker_docs = copy.deepcopy(docs)
        count = 0
        for document in worker_docs:
            count += len(document["decisions"])
            document["worker_receipt"] = dict(**identity, requests=count, starts=1, threads=2, cpu_only=True,
                alive=True, closed=False, exit_code=None, parent_thread_counts=counts,
                elapsed_forward_seconds=count * .001, ipc_roundtrip_seconds=count * .002)
        life = dict(**identity, started=True, closed=True, exit_code=0, requests=count,
                    close_seconds=.01, reader_alive=False, writer_alive=False,
                    child_close=dict(kind="closed", pid=identity["pid"], worker_identity=identity["worker_identity"],
                                     requests=count, process_cpu_seconds=.2))
        batch.save(worker_folder / "heads_worker/lifecycle.json", life)
        status = dict(solution_info=dict(heads_runtime=dict(worker=dict(**identity, starts=1, threads=2,
                      cpu_only=True, synchronous=True, parent_threads_before=counts, parent_threads_after=counts))))
        original_proc, original_kill = batch.proc_identity, batch.os.kill
        signals = []
        try:
            batch.proc_identity = lambda pid: None
            batch.os.kill = lambda pid, signal: signals.append((pid, signal))
            assert batch.inspect_worker_cleanup(worker_folder, worker_docs, status, 555, True, True)["normal_close_verified"]
            broken = copy.deepcopy(status)
            broken["solution_info"]["heads_runtime"]["worker"]["parent_threads_after"] = dict(intra=2, interop=16)
            assert not batch.inspect_worker_cleanup(worker_folder, worker_docs, broken, 555, True, True)["normal_close_verified"]
            batch.proc_identity = lambda pid: dict(pid=pid, state="S", process_group=999, proc_start_ticks=9876, cmdline=["unrelated"])
            reused = batch.inspect_worker_cleanup(worker_folder, worker_docs, status, 555, True, True)
            assert reused["normal_close_verified"] and reused["pid_reused_by_other_process_not_signalled"] and not signals
            batch.proc_identity = lambda pid: dict(pid=pid, state="S", process_group=999, proc_start_ticks=1234, cmdline=["unrelated"])
            forged = batch.inspect_worker_cleanup(worker_folder, worker_docs, status, 555, True, False)
            assert forged["errors"] and not signals
            states = [dict(pid=identity["pid"], state="S", process_group=555, proc_start_ticks=1234,
                           cmdline=["python", "/exact/worker.py", "--identity", "a" * 32])] * 2
            batch.proc_identity = lambda pid: states.pop(0) if states else None
            owned = batch.inspect_worker_cleanup(worker_folder, [], {}, 555, True, False)
            assert len(signals) == 1 and owned["actions"] and owned["errors"] and owned["identity_after_cleanup"] is None
        finally:
            batch.proc_identity, batch.os.kill = original_proc, original_kill
        result["checks"].append("normal_close_threads_pid_reuse_forgery_and_failed_arm_owned_cleanup_without_real_signals")
        source, target = out / "tiny_old", out / "tiny_new"
        source.mkdir(); target.mkdir()
        (source / "existing.bin").write_bytes(b"unchanged")
        old_rows = [dict(path="existing.bin", bytes=9, sha256=batch.sha(source / "existing.bin"))]
        batch.save(source / "PAYLOAD_MANIFEST.json", dict(files=old_rows))
        uploaded = b"new small helper"
        rows = [dict(path="copy.bin", bytes=9, sha256=old_rows[0]["sha256"]),
                dict(path="code/new.py", bytes=len(uploaded), sha256=hashlib.sha256(uploaded).hexdigest())]
        manifest = json.dumps(dict(files=rows)).encode()
        archive = out / "tiny_delta.zip"
        with zipfile.ZipFile(archive, "x") as z:
            z.writestr("PAYLOAD_MANIFEST.json", manifest)
            z.writestr("code/new.py", uploaded)
        spec = dict(old_manifest_sha256=batch.sha(source / "PAYLOAD_MANIFEST.json"),
                    new_manifest_sha256=hashlib.sha256(manifest).hexdigest(), delta_bytes=archive.stat().st_size,
                    delta_sha256=batch.sha(archive), reuse=[dict(**rows[0], source_path="existing.bin")], upload=[rows[1]])
        assembled = assembler.assemble(spec, source, target, archive)
        assert assembled["reconstructed"] and batch.sha(source / "existing.bin") == old_rows[0]["sha256"]
        reject(lambda: assembler.assemble(spec, source, target, archive))
        result["checks"].append("sealed_delta_reconstruction_and_existing_target_rejection")
        result["completed"] = True
    except BaseException as error:
        result.update(error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
        raise
    finally:
        batch.save(out / "receipt.json", result)
        print(json.dumps(dict(completed=result["completed"], checks=len(result["checks"]), model_calls=0, output=str(out))))


if __name__ == "__main__":
    main()
