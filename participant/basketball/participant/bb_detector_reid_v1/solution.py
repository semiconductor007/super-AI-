"""Compose the independently packaged D1 and R2 models without loading the original detector."""
import hashlib,json
from pathlib import Path
from ..bb_detector_finetuned_v1.solution import Solution as D1Solution
from ..bb_reid_v1.solution import Solution as R1Solution
from ..bb_reid_v1.embedder import Embedder

class Solution(R1Solution):
    def prepare(self,context):
        D1Solution.prepare(self,context)
        directory=Path(__file__).resolve().parent.parent
        card=json.loads((directory/'bb_reid_finetuned_v1/model_card.json').read_text(encoding='utf-8'))
        weight=directory/card['weight']
        if card['completed_epochs']!=20 or hashlib.sha256(weight.read_bytes()).hexdigest()!=card['weight_sha256']:
            raise ValueError('R2 embedding does not match the completed-training model card')
        self.embedder=Embedder(weight)
        context.info.update(tracker='D1_detector_R2_appearance_fixed_R1_association',
            ReID_weight_sha256=card['weight_sha256'],ReID_selected_epoch=card['selected_epoch'],
            ReID_backend=self.embedder.session.get_providers()[0])
