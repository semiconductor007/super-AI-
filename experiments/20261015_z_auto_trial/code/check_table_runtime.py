"""One real table forward checks independent model/dependency packaging."""
import sys,json
from pathlib import Path
W=Path(sys.argv[1]);E=Path(__file__).resolve().parents[1];V=E/'versions/v001'
sys.path.insert(0,'C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/z-keypoints-deps');sys.path.insert(0,str(V/'participant/pingpang'))
import cv2,numpy as np,torch
from participant.z_auto_v001.models import TableModel
from participant.z_auto_v001.quality import quality
torch.set_num_threads(4);torch.manual_seed(20261014);model=TableModel('cpu')
data=json.loads((W/'experiments/20261014_z_table_keypoints/runs/public_reference_combined_v001/all_results.json').read_text(encoding='utf-8'));expected=next(r for r in data['cases'] if r['image_id']=='v000095_f0110');cap=cv2.VideoCapture(expected['source']['input_path'])
for f in range(111):ok,bgr=cap.read()
cap.release();assert ok;rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB);xy,visible,peaks=model.infer(rgb);delta=float(np.max(abs(xy-np.array(expected['keypoints_xy']))));assert delta<1e-6;assert visible.tolist()==[bool(x) for x in expected['visibility']];assert quality(xy,visible,1920,1080)==expected['geometry']
import einops,omegaconf,tomesd,yaml
report=dict(real_table_forwards=1,case=expected['image_id'],max_keypoint_difference=delta,quality_exact=True,checkpoint_strict_load=True,dependency_modules={m.__name__:m.__file__ for m in [einops,omegaconf,tomesd,yaml]},full_inference_FPS=None,event_scoring=False)
(E/'analysis/table_runtime_packaging.json').write_text(json.dumps(report,indent=2)+'\n',encoding='utf-8');print(json.dumps(report))
