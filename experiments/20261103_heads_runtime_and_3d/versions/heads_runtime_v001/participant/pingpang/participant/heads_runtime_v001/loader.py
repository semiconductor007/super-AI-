"""Strict final-checkpoint CPU loading; never fit normalization or load old heads."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import time


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@contextmanager
def cpu_threads(torch):
    previous = torch.get_num_threads()
    try:
        if previous != 2:
            torch.set_num_threads(2)
        yield
    finally:
        if torch.get_num_threads() != previous:
            torch.set_num_threads(previous)


class CPUHeads:
    def __init__(self, weights_root, mode):
        if mode not in ("joint", "tcn"):
            raise ValueError("Unknown head mode")
        started = time.perf_counter()
        import torch
        from ..candidate_heads_2d_v001.models import TemporalContactHead, ThreeClassMLP
        if torch.__version__.split("+")[0] != "2.1.2":
            raise RuntimeError("Frozen CPU head execution requires torch 2.1.2; no upgrade")
        self.torch, self.mode = torch, mode
        root = Path(weights_root).resolve()
        manifest_path = root / "manifest.json"
        manifest_sha = sha(manifest_path)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if (manifest["schema"] != "heads_final_runtime_weights.v1" or manifest["epoch"] != 80 or
                manifest["seed"] != 20261103 or manifest["old_weights_loaded"] is not False):
            raise ValueError("Final weight manifest contract differs")
        self.models, self.statistics, self.assets = {}, {}, []
        for kind in (("tcn", "mlp") if mode == "joint" else ("tcn",)):
            spec = manifest["models"][kind]
            classes = ["table_contact", "racket_hit"] + (["background"] if kind == "mlp" else [])
            dimension = 23 if kind == "tcn" else 27
            if spec["classes"] != classes or spec["input_dim"] != dimension:
                raise ValueError("Class order/input dimension differs")
            paths = {}
            for item in ("model", "normalization"):
                relative = f"{kind}/" + ("model.pt" if item == "model" else "normalization.json")
                if spec[item + "_path"] != relative:
                    raise ValueError("Weight path differs from fixed layout")
                path = root / relative
                if path.is_symlink() or sha(path) != spec[item + "_sha256"]:
                    raise ValueError("Weight/norm asset SHA differs")
                paths[item] = path
            statistics = json.loads(paths["normalization"].read_text(encoding="utf-8"))
            with cpu_threads(torch):
                checkpoint = torch.load(paths["model"], map_location="cpu", weights_only=True)
                if (checkpoint["kind"] != kind or list(checkpoint["classes"]) != classes or
                        checkpoint["input_dim"] != dimension or checkpoint["epoch"] != 80 or
                        checkpoint["seed"] != 20261103 or checkpoint["old_weights_loaded"] is not False or
                        checkpoint["protocol_sha256"] != manifest["training_protocol_sha256"] or
                        checkpoint["source_training_protocol_sha256"] != manifest["source_training_protocol_sha256"] or
                        checkpoint["final_fit_protocol_sha256"] != manifest["training_protocol_sha256"] or
                        checkpoint["normalization"] != statistics):
                    raise ValueError("Checkpoint identity/normalization contract differs")
                model = TemporalContactHead(dimension) if kind == "tcn" else ThreeClassMLP(dimension)
                model.load_state_dict(checkpoint["state_dict"], strict=True)
                model.eval()
                if any(not torch.isfinite(tensor).all() for tensor in model.state_dict().values()):
                    raise ValueError("Non-finite checkpoint tensor")
            self.models[kind], self.statistics[kind] = model, statistics
            for item, path in paths.items():
                if sha(path) != spec[item + "_sha256"]:
                    raise ValueError("Weight asset changed while loading")
                self.assets.append(dict(kind=kind, asset=item, sha256=spec[item + "_sha256"]))
        if sha(manifest_path) != manifest_sha:
            raise ValueError("Weight manifest changed while loading")
        self.info = dict(mode=mode, device="cpu", torch_version=torch.__version__,
            torch_threads_during_heads=2, interop_threads_unchanged=True,
            manifest_sha256=manifest_sha, assets=self.assets, preparation_seconds=time.perf_counter()-started)

    def __call__(self, feature):
        from ..candidate_heads_2d_v001.inference import predict_scores, deletion_flags
        with cpu_threads(self.torch):
            t = predict_scores(self.models["tcn"], self.statistics["tcn"], [feature["sequence_2d"]], "tcn")
            if self.mode == "tcn":
                return dict(tcn_scores=t[0].tolist(), tcn_delete=bool(t[0, 1] > t[0, 0]))
            m = predict_scores(self.models["mlp"], self.statistics["mlp"], [feature["summary_2d"]], "mlp")
            flags = deletion_flags(t, m)
            return dict(tcn_scores=t[0].tolist(), mlp_scores=m[0].tolist(),
                        **{key: bool(value[0]) for key, value in flags.items()})
