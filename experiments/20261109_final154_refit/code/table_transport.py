"""Use the existing transport for the sealed table job and retrieve its one checkpoint."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

from refit_table import EXP, ROOT, TABLE_JOB, sha


PREVIOUS = ROOT / "experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py"
PREVIOUS_SHA = "a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059"


def fetch_checkpoint(transport, client, name, cfg):
    fit_root = cfg["execute_command"][cfg["execute_command"].index("--output") + 1]
    transport.safe(fit_root)
    checkpoint = fit_root + "/model_final.pth"
    parent = EXP / "runs" / ("server_" + name + "_v001")
    destination = max(p for p in parent.glob("collection_*") if p.is_dir())
    receipt = json.loads(next(destination.glob("collection_*.json")).read_text(encoding="utf-8"))
    if receipt["launcher_exit_code"] != 0:
        return
    rows = [r for r in receipt["excluded"] if r["path"] == checkpoint]
    if len(rows) != 1:
        raise ValueError("Expected exactly the completed full154 table checkpoint")
    row = rows[0]
    run = destination / "extracted" / fit_root
    fit = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    if (fit["state"] != "complete" or fit["complete_epochs"] != 12
            or fit["model"]["sha256"] != row["sha256"] or fit["model"]["bytes"] != row["bytes"]
            or metadata["weights_sha256"] != row["sha256"]):
        raise ValueError("Table checkpoint does not match the sealed fit and runtime metadata")
    path = destination / "extracted" / checkpoint
    partial = path.with_suffix(".pth.partial")
    if path.exists() or partial.exists():
        raise FileExistsError(path)
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(120)
        sftp.get(cfg["server_base"] + "/" + checkpoint, str(partial))
    if partial.stat().st_size != row["bytes"] or transport.sha(partial) != row["sha256"]:
        raise ValueError("Downloaded table checkpoint identity differs")
    partial.rename(path)
    summary = dict(path=str(path), sha256=row["sha256"], bytes=row["bytes"], metadata=str(run / "metadata.json"))
    transport.save(destination / "model_collection.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--packet", type=Path, default=EXP / "runs/table_prepare_v001")
    args, _ = parser.parse_known_args()
    cfg = json.loads((args.packet / "job.json").read_text(encoding="utf-8"))
    if sha(PREVIOUS) != PREVIOUS_SHA:
        raise ValueError("Existing runtime transport changed")
    spec = importlib.util.spec_from_file_location("existing_table_transport", PREVIOUS)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.ROOT, previous.EXP = ROOT, EXP
    previous.FIXED = {key: cfg[key] for key in TABLE_JOB}
    old_helper = previous.helper

    def helper():
        transport = old_helper()
        collect_evidence = transport.collect
        deploy_archive = transport.deploy
        dependency = cfg.get("extra_packet_local_path")
        extra_cfg = None
        if dependency:
            extra_packet = (ROOT / dependency).resolve()
            if extra_packet != (EXP / "runs/table_prepare_v001").resolve():
                raise ValueError("Expected the sealed table extra-image packet")
            selected = previous.FIXED
            try:
                previous.FIXED = TABLE_JOB
                extra_cfg, _ = previous.configuration(extra_packet, transport)
            finally:
                previous.FIXED = selected

        def deploy(client, name, selected_cfg):
            if extra_cfg is not None:
                code = """from pathlib import Path
import hashlib,json,subprocess,zipfile
b=Path(BASE)
if b.exists():
 p=b/'payload.zip'
 assert p.stat().st_size==SIZE and hashlib.sha256(p.read_bytes()).hexdigest()==SHA
 with zipfile.ZipFile(p) as z: manifest=z.read('PAYLOAD_MANIFEST.json')
 assert (b/'bundle/PAYLOAD_MANIFEST.json').read_bytes()==manifest
 for row in json.loads(manifest)['files']:
  f=b/'bundle'/row['path'];assert f.stat().st_size==row['bytes'] and hashlib.sha256(f.read_bytes()).hexdigest()==row['sha256'],row['path']
 verify=subprocess.run(VERIFY,cwd=b/'bundle',capture_output=True,text=True,timeout=180)
 result=dict(exit_code=verify.returncode,stdout=verify.stdout,stderr=verify.stderr)
 with (b/('dependency_reverify_'+str(__import__('time').time_ns())+'.json')).open('x') as f:json.dump(result,f)
 assert verify.returncode==0,result
print(json.dumps(dict(exists=b.exists())))
""".replace("Path(BASE)", "Path(" + repr(extra_cfg["server_base"]) + ")").replace("SIZE", str(extra_cfg["archive_bytes"])).replace("SHA", repr(extra_cfg["archive_sha256"])).replace("VERIFY", repr(extra_cfg["verify_command"]))
                state = transport.remote(client, "table_extra", "dependency_check", code)
                if not state["exists"]:
                    deploy_archive(client, "table_extra", extra_cfg)
            deploy_archive(client, name, selected_cfg)

        def collect(client, name, cfg):
            collect_evidence(client, name, cfg)
            fetch_checkpoint(transport, client, name, cfg)

        transport.collect = collect
        transport.deploy = deploy
        return transport

    previous.helper = helper
    if not any(value == "--packet" or value.startswith("--packet=") for value in sys.argv[1:]):
        sys.argv.extend(["--packet", str(args.packet)])
    previous.main()


if __name__ == "__main__":
    main()
