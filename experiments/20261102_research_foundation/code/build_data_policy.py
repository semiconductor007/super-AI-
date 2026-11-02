"""Materialize authorized roles from historical split metadata, never from scores."""
import argparse
import hashlib
import json
from pathlib import Path

SOURCE_SHA256 = "917dac17a08c0fac41ed4ed9c2f6159be34fb1bcd7cebb54bd9d4c955a396957"


def write_new(path, value):
    encoded = (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    if path.exists() and path.read_bytes() != encoded:
        raise ValueError(f"Refuse to overwrite differing policy: {path}")
    if not path.exists():
        path.write_bytes(encoded)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    source_bytes = args.split.read_bytes()
    digest = hashlib.sha256(source_bytes).hexdigest()
    if digest != SOURCE_SHA256:
        raise ValueError("Historical split SHA256 differs")
    source = json.loads(source_bytes)
    roles = {key: source[key] for key in ("train", "development", "confirmation")}
    for key, expected in (("train", 88), ("development", 33), ("confirmation", 33)):
        if len(roles[key]) != expected or len(set(roles[key])) != expected:
            raise ValueError(f"Invalid {key} count or duplicate IDs")
    union = set().union(*(set(value) for value in roles.values()))
    if len(union) != 154:
        raise ValueError("Historical roles overlap")
    development = sorted(roles["train"] + roles["development"])
    protected = sorted(roles["confirmation"])
    families = {}
    seen_groups = set()
    for role, ids in roles.items():
        members = []
        for item in source["families"][role]:
            name = item["family"]
            if name in seen_groups:
                raise ValueError("Source family spans historical roles")
            seen_groups.add(name)
            members.extend(item["video_ids"])
            families[name] = {"source_role": role, "groups": item["groups"],
                              "video_ids": sorted(item["video_ids"])}
        if len(members) != len(ids) or set(members) != set(ids):
            raise ValueError("Family membership differs from split")
    provenance = {"source_split": "experiments/20261016_event_verifier/analysis/split.json",
                  "source_split_sha256": digest,
                  "effective_date": "2026-11-02", "schema_version": 1}
    args.output.mkdir(parents=True, exist_ok=True)
    write_new(args.output / "development_videos.json", {
        **provenance, "role": "development", "count": 121, "video_ids": development,
        "original_roles": {key: sorted(roles[key]) for key in ("train", "development")},
        "families": {key: value for key, value in families.items()
                     if value["source_role"] != "confirmation"},
        "independence": "Camera-view families are approximate groups, not proven independent matches.",
        "usage": "Rules and candidate selection allowed; fit and validate learned models using a prespecified group split inside these 121."})
    write_new(args.output / "protected_videos.json", {
        **provenance, "role": "evaluation_only", "count": 33, "video_ids": protected,
        "families": {key: value for key, value in families.items()
                     if value["source_role"] == "confirmation"},
        "includes_all_derivatives": True,
        "prior_exposure": True,
        "usage": "No development use of videos, labels, features, predictions or errors. Frozen-candidate evaluation requires a separately scheduled user-authorized run."})
    write_new(args.output / "data_policy.json", {
        **provenance, "authorization": "User approved retaining original confirmation33 for evaluation, returning all remaining data to development, and instructed stage1 to begin.",
        "development": {"manifest": "development_videos.json", "count": 121},
        "evaluation_only": {"manifest": "protected_videos.json", "count": 33},
        "official_public": {"count": 15, "role": "exposed_development_reference",
                            "independent_test": False, "sole_selection_criterion": False},
        "historical_split_unchanged": True,
        "supersedes": ["20261021: development33+confirmation33 evaluation-only",
                       "20261026: official public15 algorithm-development freeze"],
        "mixed_artifact_rule": "Filter by source ID before inspecting label/prediction/error contents. Aggregates including confirmation33 remain protected.",
        "full154_training_authorized": False,
        "sampling_rule": "Select source coverage from IDs/family metadata before results; never select evaluation roles by candidate scores."})
    receipt = {"status": "passed", "source_sha256": digest,
               "development": len(development), "evaluation_only": len(protected),
               "overlap": len(set(development) & set(protected)),
               "union": len(union),
               "development_families": sum(v["source_role"] != "confirmation" for v in families.values()),
               "protected_families": sum(v["source_role"] == "confirmation" for v in families.values()),
               "label_or_prediction_analysis": False,
               "files": {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in sorted(args.output.glob("*.json"))
                         if path.name in {"development_videos.json", "protected_videos.json", "data_policy.json"}}}
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        write_new(args.receipt, receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
