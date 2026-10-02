"""Replace only checkpoint preparation; reuse the frozen inference lifecycle."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path

import cv2
import torch

from participant.blurball_solution import Solution as FrozenSolution
from participant.blurball_runtime.inference import BlurBallPredictor, BlurBallStream
from participant.bounce_events import BounceConfig

FROZEN_CONFIG = {
    "device": "cuda:0", "threshold": 0.7, "step": 1, "batch_size": 4,
    "amp": True,
}


class Solution(FrozenSolution):
    """Inherited reset/process_frame/finish_video preserve prior experiment logic."""

    def prepare(self, context):
        checkpoint = Path(os.environ["BLURBALL_EVAL_CHECKPOINT"]).resolve(strict=True)
        provenance_path = Path(os.environ["BLURBALL_EVAL_PROVENANCE"]).resolve(strict=True)
        provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
        checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if checkpoint_hash != provenance["checkpoint_sha256"]:
            raise ValueError("Checkpoint hash differs from the audited training provenance")
        for field in ("public_validation_gt_used_for_training", "public_validation_gt_used_for_selection"):
            if provenance.get(field) is not False:
                raise ValueError(f"Provenance must explicitly declare {field}=false")
        epoch = provenance.get("checkpoint_selection", {}).get("selected_epoch")
        if not isinstance(epoch, int) or isinstance(epoch, bool) or epoch < 1:
            raise ValueError("A trained evaluation requires checkpoint epoch >= 1")
        self.mode = os.environ["BLURBALL_EVAL_BOUNCE_MODE"]
        if self.mode not in ("robust", "official"):
            raise ValueError("Evaluation mode must be robust or official")
        self.config = {**FROZEN_CONFIG, "bounce_mode": self.mode,
                       "weights": str(checkpoint), "weights_sha256": checkpoint_hash,
                       "selection_basis": "Frozen pretrained experiment configuration; only the trained checkpoint changes."}
        self.bounce_config = BounceConfig(mode=self.mode)
        torch.set_num_threads(4)
        cv2.setNumThreads(1)
        torch.backends.cudnn.benchmark = True
        self.predictor = BlurBallPredictor(checkpoint, device=self.config["device"],
                                          threshold=self.config["threshold"], amp=self.config["amp"])
        if self.predictor.checkpoint_metadata.get("epoch") != epoch:
            raise ValueError("Checkpoint epoch metadata does not match audited selected_epoch")
        self.predictor.warmup(self.config["batch_size"])
        self.output = Path(context.output_dir) / "diagnostics"
        self.output.mkdir(parents=True, exist_ok=True)
        self.stream = BlurBallStream(self.predictor, step=self.config["step"],
                                     batch_size=self.config["batch_size"])
        context.info.update(
            backend="blurball_trained_pytorch_fp16", config=self.config,
            bounce_config=asdict(self.bounce_config),
            upstream_commit="2f0f5496f7ba4b5b1a36790749935121b2ce972d",
            checkpoint=self.predictor.checkpoint_metadata,
            checkpoint_sha256=checkpoint_hash,
            training_provenance=str(provenance_path),
            training_provenance_sha256=hashlib.sha256(provenance_path.read_bytes()).hexdigest(),
            lifecycle_reused_from="participant.blurball_solution.Solution",
        )
        (self.output / "effective_config.json").write_text(
            json.dumps(context.info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
