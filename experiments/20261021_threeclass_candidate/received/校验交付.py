"""Read-only SHA verification for the handoff and its two evidence archives."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import tarfile
import zipfile

ROOT = Path(__file__).resolve().parent


def check(data, item):
    if len(data) != item["bytes"] or hashlib.sha256(data).hexdigest() != item["sha256"]:
        raise ValueError("Hash mismatch: " + item["path"])


def safe(path):
    p = PurePosixPath(path)
    if p.is_absolute() or ".." in p.parts:
        raise ValueError("Unsafe manifest path")
    return p


def main():
    manifest = json.loads((ROOT / "交付清单.json").read_text("utf-8"))
    for item in manifest["files"]:
        check((ROOT / str(safe(item["path"]))).read_bytes(), item)
    with zipfile.ZipFile(ROOT / "本地实验原始证据.zip") as z:
        bad = z.testzip()
        if bad:
            raise ValueError("Bad ZIP member: " + bad)
        local = json.loads(z.read("本地证据清单.json"))
        for item in local["files"]:
            check(z.read(str(safe(item["path"]))), item)
    with tarfile.open(ROOT / "原始服务器证据.tar.gz", "r:gz") as t:
        names = {m.name.removeprefix("./"): m for m in t.getmembers() if m.isfile()}
        server = json.load(t.extractfile(names["server_evidence_manifest.json"]))
        for item in server["files"]:
            check(t.extractfile(names[str(safe(item["path"]))]).read(), item)
    print(json.dumps(dict(
        status="passed", delivery_files=len(manifest["files"]) + 1,
        local_evidence_files=len(local["files"]), server_evidence_files=len(server["files"]),
        note="Read-only file identity checks. No training/inference/network; original model ZIP separately required."
    ), ensure_ascii=False))


if __name__ == "__main__":
    main()
