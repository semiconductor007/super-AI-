"""Acquire one official COCO_V1 asset locally; never loads or runs a model."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = "https://download.pytorch.org/models/keypointrcnn_resnet50_fpn_coco-fc266e95.pth"
SOURCE_URLS = {
    "keypoint_rcnn.py": "https://raw.githubusercontent.com/pytorch/vision/v0.16.2/torchvision/models/detection/keypoint_rcnn.py",
    "backbone_utils.py": "https://raw.githubusercontent.com/pytorch/vision/v0.16.2/torchvision/models/detection/backbone_utils.py",
    "_meta.py": "https://raw.githubusercontent.com/pytorch/vision/v0.16.2/torchvision/models/_meta.py",
}


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download(url, target):
    if target.exists():
        raise FileExistsError(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    with urllib.request.urlopen(url, timeout=60) as response, part.open("xb") as f:
        expected = response.headers.get("Content-Length")
        total = 0
        while chunk := response.read(1024 * 1024):
            f.write(chunk)
            total += len(chunk)
        if expected and total != int(expected):
            raise ValueError("Incomplete HTTP response")
    part.rename(target)
    return {"path": target.relative_to(ROOT).as_posix(), "url": url,
            "bytes": target.stat().st_size, "sha256": sha(target)}


def main():
    receipt_path = ROOT / "analysis/model_acquisition_v001.json"
    if receipt_path.exists():
        raise FileExistsError(receipt_path)
    sources = [download(url, ROOT / "cache/official_torchvision_0_16_2" / name)
               for name, url in SOURCE_URLS.items()]
    model = download(URL, ROOT / "weights" / URL.rsplit("/", 1)[1])
    if not model["sha256"].startswith("fc266e95"):
        raise ValueError("Official filename hash prefix mismatch; do not use asset")
    receipt = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "model_identity": "torchvision KeypointRCNN_ResNet50_FPN_Weights.COCO_V1",
        "model": model, "official_sources": sources,
        "official_filename_sha256_prefix_verified": True,
        "source_version_is_audited_reference_not_verified_server_version": True,
        "pretraining_data": "Official COCO_V1; overlap with competition data is not independently established",
        "model_loaded": False, "model_forward_calls": 0,
        "script_sha256": sha(Path(__file__)),
    }
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    with receipt_path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(receipt, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps(receipt, ensure_ascii=False))


if __name__ == "__main__":
    main()
