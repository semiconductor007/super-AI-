"""One original model pass; endpoint decoding then fixed E03/E06 algorithms."""
import json
from pathlib import Path
from ..e03_e06_v001.solution import Solution as ComboSolution
from .detector import TipDetector

ROOT=Path(__file__).resolve().parent

class Solution(ComboSolution):
    def __init__(self):
        super().__init__()
        self.tip_config=json.loads((ROOT/'config.json').read_text(encoding='utf-8'))

    def prepare(self,context):
        super().prepare(context)
        self.det=TipDetector(self.det,self.tip_config)
        context.info.update(tip_config=self.tip_config,tip_module=str(Path(__file__).resolve()),
                            tip_rule='single component; incoming direction; fallback to original center',
                            tip_external_experiment_dependencies=False)

    def finish_video(self,meta):
        already=self.finished
        output=super().finish_video(meta)
        if not already and self.output is not None:
            p=self.output/f'{meta.video_id}_tip.json'
            p.write_text(json.dumps(dict(config=self.tip_config,raw_detections=self.det.raw_detections,
                                         decisions=self.det.decisions),indent=2)+'\n',encoding='utf-8')
        return output
