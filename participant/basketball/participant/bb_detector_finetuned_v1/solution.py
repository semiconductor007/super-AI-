"""Change only detector weights; preserve the A lifecycle and association rules."""
import hashlib,json
from pathlib import Path
import numpy as np
from ..bb_low_recovery_v1.solution import Solution as ASolution
from ..player_detector import PlayerDetector

class Solution(ASolution):
    def prepare(self,context):
        directory=Path(__file__).resolve().parent
        card=json.loads((directory/'model_card.json').read_text(encoding='utf-8'))
        weight=directory.parent/card['weight']
        if card['completed_epochs']!=20 or hashlib.sha256(weight.read_bytes()).hexdigest()!=card['weight_sha256']:
            raise ValueError('D1 detector does not match the completed-training model card')
        config=directory.parent/'configs/bb_low_recovery_v1.json'
        if hashlib.sha256(config.read_bytes()).hexdigest()!=card['tracking_config_sha256']:
            raise ValueError('D1 requires the fixed A tracking configuration')
        self.config=json.loads(config.read_text(encoding='utf-8'))
        try:
            from core.trt import load_or_build
            name,shape=self._onnx_input_meta(weight)
            model,how=load_or_build(weight,Path(context.output_dir)/'trt_cache',input_name=name,shape=shape,log=print)
            infer=model.infer; backend='tensorrt_'+how
        except Exception as error:
            print('[D1] TensorRT unavailable ('+type(error).__name__+'); using ONNX Runtime')
            import onnxruntime as ort
            options=ort.SessionOptions(); options.intra_op_num_threads=4
            providers=['CUDAExecutionProvider','CPUExecutionProvider'] if 'CUDAExecutionProvider' in ort.get_available_providers() else ['CPUExecutionProvider']
            session=ort.InferenceSession(str(weight),sess_options=options,providers=providers)
            name=session.get_inputs()[0].name
            infer=lambda value:session.run(None,{name:value})[0]
            backend='onnxruntime_'+session.get_providers()[0].removesuffix('ExecutionProvider').lower()
        self.det=PlayerDetector(infer,classes=[0],layout='e2e')
        self.det.detect(np.zeros((720,1280,3),np.uint8))
        context.info.update(backend=backend,tracker='A_with_D1_detector',detector_weight_sha256=card['weight_sha256'],
            tracker_config=self.config,detector_completed_epochs=20)
