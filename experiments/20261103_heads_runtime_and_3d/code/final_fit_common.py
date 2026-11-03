"""Hash-bound access to the already validated dataset and training implementation."""
from __future__ import annotations
import hashlib
import importlib
import json
from pathlib import Path
import sys
import numpy as np

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROTOCOL = EXP / "data/final_fit_protocol_v001.json"
SEAL = EXP / "analysis/final_source_manifest_v002.json"
DATASET = ROOT / "experiments/20261103_robust_table_and_heads/runs/head_dataset_v001"
DATASET_SHA = "a06ea03754e840c263af722390cd8fddb664c41336f7fe3220e9a1ee2d84a96b"
OLD = ROOT / "experiments/20261103_robust_table_and_heads"
OLD_PROTOCOL = OLD / "data/head_training_protocol_v001.json"
OLD_PROTOCOL_SHA = "3d5ca284176a1c9f652e09da9aeeaf3f1f08bfc4ea4cd5bff29faa908153b033"
WEIGHTS = EXP / "weights/final_v001"
UPSTREAM = {
    "code/train_2d_heads.py": "186650e60a0ff947a29c49cb2d95c7b7ae64696463f619136fdd5f8f1fb39f6b",
    "code/build_head_dataset.py": "65306f7886667a3eb85bfc53a9fb73f6d10a141beb8a960412dcb32d00de477d",
    "data/head_training_protocol_v001.json": OLD_PROTOCOL_SHA,
}
OLD_PACKAGE = OLD / "versions/heads_2d_v001/participant/pingpang/participant/candidate_heads_2d_v001"
RUNTIME_SHA = {"models.py": "dfcd7f3aa8267347aae2afba248b3e095193af89ec1fb493fa77e8e1c7961e97",
    "normalization.py": "5a94aab218bd94aa8b4852bd89ffd0af755e739122ccda280a8a5770ef39ae2c",
    "inference.py": "5fb76f7ee3e70a198ca528627cae3f2b9ac448cbce05389ce001d88929859bdb",
    "features.py": "8868301ca0f88f84699007bab2120eeb0dad10e7af74f07d797365ce3eab3159",
    "__init__.py": "64031138d3b298168ca10c6dd365506622af18c499249070ff9ef67a52dccaa9"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def own_sources():
    return [PROTOCOL, *(EXP / "code" / n for n in ("final_fit_common.py", "train_final_heads.py", "check_final_fit.py"))]


def validate_protocol(protocol, old):
    require(protocol["model_fits"] == 2 and protocol["model_order"] == ["tcn", "mlp"], "Exactly two final fits required")
    require(protocol["source_dataset"]["manifest_sha256"] == DATASET_SHA and
            protocol["source_training_protocol"]["sha256"] == OLD_PROTOCOL_SHA, "Frozen source identities differ")
    require(protocol["source_dataset"]["candidates"] == 921 and protocol["source_dataset"]["allowed_video_count"] == 121 and
            protocol["source_dataset"]["protected33_content_allowed"] is False and
            protocol["source_dataset"]["public15_training_allowed"] is False, "Final training authorization differs")
    require(protocol["optimizer"] == old["optimizer"], "Optimizer changed after OOF selection")
    for key in ("seed", "seed_reset_each_fit", "epochs", "batch_size", "shuffle", "checkpoint", "early_stopping",
                "validation_checkpoint_selection", "parameter_search", "device", "torch_version", "torch_threads",
                "torch_interop_threads", "maximum_seconds_per_fit"):
        require(protocol["training"][key] == old["training"][key], "Frozen training parameter differs: "+key)
    for key in ("statistics_dtype", "prediction_dtype", "ddof", "std_floor", "below_floor_scale", "empty_channel",
                "normalize_channels_with_validity_mask_index", "all_other_channels", "invalid_continuous_values_after_transform"):
        require(protocol["normalization"][key] == old["normalization"][key], "Frozen normalization differs: "+key)
    require(protocol["training"]["final_full121_fit"] is True and protocol["interval_nll_used"] is False,
            "Final-fit task semantics differ")
    require(protocol["execution"]["per_fit_hard_timeout_seconds"] == 120 and
            protocol["execution"]["whole_execution_timeout_seconds"] == 300 and protocol["execution"]["automatic_retries"] == 0,
            "Final-fit execution budget differs")
    for kind, rows, counts in (("tcn", 641, [472, 169]), ("mlp", 758, [472, 169, 117])):
        pop = protocol["training_populations"][kind]
        require(pop["rows"] == rows and pop["class_counts"] == counts and pop["labels"] == list(range(len(counts))), "Final population changed")


def verify_sources(*, sealed=True):
    for name, expected in UPSTREAM.items():
        require(sha(OLD / name) == expected, "Validated training source changed: "+name)
    for name, expected in RUNTIME_SHA.items():
        require(sha(OLD_PACKAGE / name) == expected, "Validated runtime method changed: "+name)
    require(sha(DATASET / "manifest.json") == DATASET_SHA, "Fixed921 dataset manifest changed")
    protocol = load(PROTOCOL)
    validate_protocol(protocol, load(OLD_PROTOCOL))
    if sealed:
        seal = load(SEAL)
        require(seal["optimizer_updates"] == 0 and seal["protocol_sha256"] == sha(PROTOCOL), "Preparation seal differs")
        for row in seal["source_files"]:
            require(sha(EXP / row["path"]) == row["sha256"], "Final preparation source changed")
        require({r["path"] for r in seal["source_files"]} == {p.relative_to(EXP).as_posix() for p in own_sources()}, "Incomplete final source seal")
        receipt = load(EXP / seal["check_receipt"])
        require(sha(EXP / seal["check_receipt"]) == seal["check_receipt_sha256"] and receipt["passed"] is True and
                receipt["optimizer_updates"] == 0, "Final synthetic checks do not match seal")
        require(receipt["source_sha256"] == {p.relative_to(EXP).as_posix(): sha(p) for p in own_sources()}, "Synthetic checks/source mismatch")
    return protocol


def candidate_scope(index, y, folds):
    allowed = set(folds[0]["train_video_ids"]) | set(folds[0]["held_out_video_ids"])
    represented = {r["video_id"] for r in index}
    require(len(index) == len(y) == 921 and len(allowed) == 121 and represented <= allowed,
            "Allowed121/921 population differs")
    # The fixed source pool has121 videos; its921 candidates represent119 of them.
    # Zero-candidate videos remain in the authorized input pool, not fabricated rows.
    return {"authorized_input_videos": len(allowed), "candidate_videos": len(represented),
            "zero_candidate_input_videos": len(allowed-represented)}


def load_inputs(*, sealed=True):
    protocol = verify_sources(sealed=sealed)
    # Import training helpers only after their known hashes and runtime dependencies match.
    sys.path.insert(0, str(OLD / "code"))
    trainer = importlib.import_module("train_2d_heads")
    require(Path(trainer.__file__).resolve() == (OLD / "code/train_2d_heads.py").resolve(), "Unexpected training module resolution")
    xs, y, index, folds = trainer.inputs(DATASET)
    candidate_scope(index, y, folds)
    populations = {kind: np.flatnonzero((y >= 0) & (y < classes)) for kind, classes in (("tcn", 2), ("mlp", 3))}
    for kind, rows in populations.items():
        expected = protocol["training_populations"][kind]
        require(len(rows) == expected["rows"] and np.bincount(y[rows], minlength=len(expected["class_counts"])).tolist() == expected["class_counts"], "Final training class population differs")
    require(int((y == -1).sum()) == 163, "Excluded centers changed")
    return trainer, protocol, xs, y, index, populations


def fresh_run_path(path):
    path = path.resolve()
    require(path.parent == (EXP / "runs").resolve() and path.name.startswith("final"), "Use this experiment's runs/final* output only")
    require(not path.exists(), "Preserve prior final-fit/plan run")
    return path
