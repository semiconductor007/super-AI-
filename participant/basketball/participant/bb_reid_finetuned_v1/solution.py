"""Same R1 association and lifecycle, with an independently packaged trained embedding."""
import hashlib,json
from pathlib import Path
from ..bb_low_recovery_v1.solution import Solution as ASolution
from ..bb_reid_v1.solution import Solution as R1Solution
from ..bb_reid_v1.embedder import Embedder

class Solution(R1Solution):
    def prepare(self,context):
        directory=Path(__file__).resolve().parent
        card=json.loads((directory/'model_card.json').read_text(encoding='utf-8'))
        if card['status']=='awaiting_finished_training':
            raise RuntimeError('Finish the fixed training and package its validated ONNX before using this candidate')
        path=directory.parent/card['weight']
        if hashlib.sha256(path.read_bytes()).hexdigest()!=card['weight_sha256']:
            raise ValueError('Trained ReID weight does not match model_card.json')
        ASolution.prepare(self,context)
        self.embedder=Embedder(path)
        context.info.update(tracker='A_high_score_OSNet_basketball_v1',ReID_backend=self.embedder.session.get_providers()[0],
            ReID_weight_sha256=card['weight_sha256'],ReID_selected_epoch=card['selected_epoch'])
