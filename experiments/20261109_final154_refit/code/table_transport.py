"""Use the existing transport for the sealed table job and retrieve its one checkpoint."""
import importlib.util
import json

from refit_table import EXP, FIT_ROOT, ROOT, TABLE_JOB, sha


PREVIOUS = ROOT / "experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py"
PREVIOUS_SHA = "a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059"
CHECKPOINT = FIT_ROOT + "/model_final.pth"


def fetch_checkpoint(transport, client, name, cfg):
    parent = EXP / "runs" / ("server_" + name + "_v001")
    destination = max(p for p in parent.glob("collection_*") if p.is_dir())
    receipt = json.loads(next(destination.glob("collection_*.json")).read_text(encoding="utf-8"))
    if receipt["launcher_exit_code"] != 0:
        return
    rows = [r for r in receipt["excluded"] if r["path"] == CHECKPOINT]
    if len(rows) != 1:
        raise ValueError("Expected exactly the completed full154 table checkpoint")
    row = rows[0]
    run = destination / "extracted" / FIT_ROOT
    fit = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
    metadata = json.loads((run / "metadata.json").read_text(encoding="utf-8"))
    if (fit["state"] != "complete" or fit["complete_epochs"] != 12
            or fit["model"]["sha256"] != row["sha256"] or fit["model"]["bytes"] != row["bytes"]
            or metadata["weights_sha256"] != row["sha256"]):
        raise ValueError("Table checkpoint does not match the sealed fit and runtime metadata")
    path = destination / "extracted" / CHECKPOINT
    partial = path.with_suffix(".pth.partial")
    if path.exists() or partial.exists():
        raise FileExistsError(path)
    with client.open_sftp() as sftp:
        sftp.get_channel().settimeout(120)
        sftp.get(cfg["server_base"] + "/" + CHECKPOINT, str(partial))
    if partial.stat().st_size != row["bytes"] or transport.sha(partial) != row["sha256"]:
        raise ValueError("Downloaded table checkpoint identity differs")
    partial.rename(path)
    summary = dict(path=str(path), sha256=row["sha256"], bytes=row["bytes"], metadata=str(run / "metadata.json"))
    transport.save(destination / "model_collection.json", summary)
    print(json.dumps(summary), flush=True)


def main():
    if sha(PREVIOUS) != PREVIOUS_SHA:
        raise ValueError("Existing runtime transport changed")
    spec = importlib.util.spec_from_file_location("existing_table_transport", PREVIOUS)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.ROOT, previous.EXP, previous.FIXED = ROOT, EXP, TABLE_JOB
    old_helper = previous.helper

    def helper():
        transport = old_helper()
        collect_evidence = transport.collect

        def collect(client, name, cfg):
            collect_evidence(client, name, cfg)
            fetch_checkpoint(transport, client, name, cfg)

        transport.collect = collect
        return transport

    previous.helper = helper
    previous.main()


if __name__ == "__main__":
    main()
