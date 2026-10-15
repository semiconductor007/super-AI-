"""Only replace G1's state threshold; keep per-frame A updates and image scores."""
import hashlib, json
from pathlib import Path
from ..bb_scene_gate_v1.solution import Solution as G1Solution
from ..bb_scene_gate_v1.forest import GateState

class Solution(G1Solution):
    def prepare(self,context):
        super().prepare(context)
        root=Path(__file__).resolve().parent.parent
        self.safe_policy=json.loads((root/'configs/bb_scene_gate_safe_v1.json').read_text(encoding='utf-8'))
        assert hashlib.sha256((root/'weights/scene_gate_v1.npz').read_bytes()).hexdigest()==self.safe_policy['image_model_sha256']
        assert 0<=self.safe_policy['threshold']<=self.gate_model.close_threshold
        assert self.safe_policy['close_after']==self.gate_model.close_after==3
        context.info.update(scene_gate=self.safe_policy['runtime_label'],scene_gate_threshold=self.safe_policy['threshold'])
    def reset(self,video_meta):
        super().reset(video_meta)
        self.gate_state=GateState(self.safe_policy['threshold'],self.safe_policy['close_after'])
