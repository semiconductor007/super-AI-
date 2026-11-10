"""One-time repair of the sealed 121 table training assets; no training or deletion."""
import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import json
from pathlib import Path
import shlex
import sys
import zipfile


EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PACKET = ROOT / "experiments/20261108_table_prior_potential/runs/packet_v001"
REMOTE = "/mnt/storage/experiments/20261108_table_prior_potential/server_batches/training_v001/bundle"
ARCHIVE_SHA = "54203b0f66999d85b06294e691be7b186b79bd66b7901e369f85a0c852b5bdfa"


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def local_assets():
    bundle = PACKET / "bundle"
    archive = PACKET / "table_training_v001.zip"
    assert sha(archive) == ARCHIVE_SHA, "Original table archive changed"
    with zipfile.ZipFile(archive) as z:
        manifest = z.read("PAYLOAD_MANIFEST.json")
    assert (bundle / "PAYLOAD_MANIFEST.json").read_bytes() == manifest
    inventory = {r["path"]: r for r in json.loads(manifest)["files"]}
    for name in ("training_plan.json", "data/samples.json"):
        assert sha(bundle / name) == inventory[name]["sha256"], name
    plan = json.loads((bundle / "training_plan.json").read_text(encoding="utf-8"))
    data = json.loads((bundle / plan["data_manifest"]["path"]).read_text(encoding="utf-8"))
    assert plan["image_path_base"] == "bundle_root" and len(data["training_rows"]) == 484
    names = {r["image"]["path"] for r in data["training_rows"]}
    assert len(names) == 484 and all(n.startswith("data/images/") for n in names)
    names.update(("training_plan.json", plan["data_manifest"]["path"], plan["initialization"]["path"]))
    assets = [inventory[n] for n in sorted(names)]
    assets.append(dict(path="PAYLOAD_MANIFEST.json", bytes=len(manifest),
                       sha256=hashlib.sha256(manifest).hexdigest()))
    for row in assets:
        p = bundle / row["path"]
        assert p.resolve().is_relative_to(bundle.resolve()) and p.is_file()
        assert p.stat().st_size == row["bytes"] and sha(p) == row["sha256"], row["path"]
    return assets


def remote(client, code):
    command = "source /mnt/storage/competition_setup/env.sh\npython -B -"
    stdin, out, err = client.exec_command("bash -lc " + shlex.quote(command), timeout=180)
    stdin.write(code)
    stdin.channel.shutdown_write()
    stdout, stderr = out.read().decode("utf-8", "replace"), err.read().decode("utf-8", "replace")
    rc = out.channel.recv_exit_status()
    if rc:
        raise RuntimeError(f"Remote asset check/repair failed ({rc}): {stderr[-4000:]} {stdout[-2000:]}")
    return json.loads(stdout.strip().splitlines()[-1])


def save(path, doc):
    with path.open("x", encoding="utf-8") as f:
        json.dump(doc, f, ensure_ascii=False, indent=2)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Only validate the original local assets")
    args = parser.parse_args()
    assets = local_assets()
    if args.check:
        print(json.dumps(dict(local_assets=len(assets), images=484, archive_sha256=ARCHIVE_SHA,
                              network_calls=0, training_runs=0)), flush=True)
        return
    sys.path.insert(0, str(Path.home() / "AppData/Local/Temp/codex-github-ssh-20261002"))
    import paramiko
    client = paramiko.SSHClient()
    known = Path.home() / ".ssh/known_hosts"
    assert known.is_file(), "Existing trusted known_hosts required"
    client.load_system_host_keys(str(known))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    token = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    folder = EXP / "runs/table_base_asset_repair_v001" / token
    folder.mkdir(parents=True, exist_ok=False)
    password = getpass.getpass("SSH password (memory only, not logged): ")
    try:
        client.connect("183.222.230.12", port=58340, username="root", password=password,
                       allow_agent=False, look_for_keys=False, timeout=25, auth_timeout=25)
        password = None
        client.get_transport().set_keepalive(30)
        preamble = "from pathlib import Path\nimport hashlib,json\nb=Path(" + repr(REMOTE) + ")\n"
        scanned = remote(client, preamble + """bad=[]
for r in ASSETS:
 p=b/r['path'];assert p.resolve().is_relative_to(b.resolve()) and not p.is_symlink(),r['path']
 actual=dict(bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest()) if p.is_file() else None
 if actual is None or actual['bytes']!=r['bytes'] or actual['sha256']!=r['sha256']:
  bad.append(dict(**r,observed=actual))
print(json.dumps(dict(checked=len(ASSETS),changed=bad)))
""".replace("ASSETS", repr(assets)))
        save(folder / "scan.json", dict(server_base=REMOTE, source_archive_sha256=ARCHIVE_SHA, **scanned))
        print(json.dumps(dict(scan_path=str(folder / "scan.json"), **scanned), ensure_ascii=False), flush=True)
        changed = scanned["changed"]
        if not changed:
            return
        repair = [dict(r, temporary=r["path"] + ".repair_" + token + ".partial",
                       backup=r["path"] + ".before_repair_" + token) for r in changed]
        remote(client, preamble + """for r in REPAIR:
 p=b/r['temporary'];assert p.resolve().is_relative_to(b.resolve()) and not p.exists()
 p.parent.mkdir(parents=True,exist_ok=True)
print(json.dumps(dict(prepared=len(REPAIR))))
""".replace("REPAIR", repr(repair)))
        with client.open_sftp() as sftp:
            sftp.get_channel().settimeout(120)
            for r in repair:
                sftp.put(str(PACKET / "bundle" / r["path"]), REMOTE + "/" + r["temporary"])
        result = remote(client, preamble + """done=[]
for r in REPAIR:
 p=b/r['path'];tmp=b/r['temporary'];backup=b/r['backup']
 assert tmp.stat().st_size==r['bytes'] and hashlib.sha256(tmp.read_bytes()).hexdigest()==r['sha256']
 if r['observed'] is not None:
  assert not backup.exists() and p.stat().st_size==r['observed']['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['observed']['sha256']
  p.rename(backup)
 else:assert not p.exists()
 tmp.rename(p)
 assert p.stat().st_size==r['bytes'] and hashlib.sha256(p.read_bytes()).hexdigest()==r['sha256']
 done.append(dict(path=r['path'],sha256=r['sha256'],bytes=r['bytes'],backup=r['backup'] if r['observed'] is not None else None))
print(json.dumps(dict(repaired=done,training_runs=0)))
""".replace("REPAIR", repr(repair)))
        save(folder / "repair.json", result)
        print(json.dumps(dict(receipt=str(folder / "repair.json"), **result), ensure_ascii=False), flush=True)
    finally:
        password = None
        client.close()


if __name__ == "__main__":
    main()
