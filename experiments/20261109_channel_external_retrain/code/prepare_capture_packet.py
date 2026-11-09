"""Package only capture code and sealed references to the existing server assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


CODE = Path(__file__).resolve().parent
WORKSPACE = CODE.parents[2]
PREVIOUS = WORKSPACE / "experiments/20261109_external130_fixed_comparison"
SOURCE_PLAN_SHA = "248da21f32d22d084af20afa822ab09ec7f78b04451bc80dfecf61aed527a425"
LOCAL_RUNTIME = "experiments/20261108_branch_consolidation/runs/packet_v001/bundle/version/participant"
SERVER_BASE = "/mnt/storage/experiments/20261109_channel_external_retrain/server_batches/capture_v001"
JOB = dict(server_base=SERVER_BASE, timeout_seconds=1500,
           verify_command=["python", "-B", "code/run_capture_batch.py", "--bundle-root", ".",
                           "--output", "../deploy_plan_only"],
           execute_command=["python", "-u", "-B", "bundle/code/run_capture_batch.py", "--bundle-root", "bundle",
                            "--output", "runs/capture_v001", "--execute"],
           status_paths=["runs/capture_v001/batch_receipt.json"])


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output.resolve()
    if not output.is_relative_to(CODE.parent / "runs"):
        parser.error("Output must be a new directory inside the experiment runs directory")
    source = PREVIOUS / "data/runtime_plan_v001.json"
    if sha(source) != SOURCE_PLAN_SHA:
        raise ValueError("Frozen external130 plan differs")
    old_plan = json.loads(source.read_text(encoding="utf-8"))
    arm = next(arm for arm in old_plan["arms"] if arm["name"] == "CHANNEL_TABLE")
    arm = dict(arm, local_runtime=LOCAL_RUNTIME)
    bundle = output / "bundle"
    output.mkdir(parents=True, exist_ok=False)
    (bundle / "code").mkdir(parents=True)
    sources = [CODE / "capture_solution.py", CODE / "run_capture_batch.py",
               PREVIOUS / "code/run_external130_batch.py",
               PREVIOUS / "runs/packet_v001/bundle/code/public_heads_batch.py"]
    for path in sources:
        shutil.copyfile(path, bundle / "code" / path.name)
    plan_path = bundle / "capture_plan.json"
    save(plan_path, dict(schema="external130_capture_plan.v1", arm=arm, data=old_plan["data"],
                         engine=old_plan["engine"], source_plan_sha256=SOURCE_PLAN_SHA,
                         entrypoint="participant.channel_external_capture_v001:Solution"))
    files = sorted(p for p in bundle.rglob("*") if p.is_file())
    rows = [dict(path=p.relative_to(bundle).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in files]
    payload = bundle / "PAYLOAD_MANIFEST.json"
    save(payload, dict(schema="external130_capture_payload.v1", files=rows,
                      capture_plan_sha256=sha(plan_path), labels_included=False))
    archive = output / "external130_capture_v001.zip"
    with zipfile.ZipFile(archive, "x", zipfile.ZIP_DEFLATED) as stream:
        for p in files + [payload]:
            stream.write(p, p.relative_to(bundle).as_posix())
    save(output / "job.json", dict(JOB, archive_local_path=archive.relative_to(WORKSPACE).as_posix(),
                                   archive_bytes=archive.stat().st_size, archive_sha256=sha(archive)))
    print(f"Sealed {len(files) + 1} files, {archive.stat().st_size} bytes, {sha(archive)}")


if __name__ == "__main__":
    main()
