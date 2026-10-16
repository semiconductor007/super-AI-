"""Keep v001; create v002 to independently measure exact input preparation."""
import shutil
from pathlib import Path

E=Path(__file__).resolve().parents[1]
target=E/'versions/v002'
assert not target.exists()
shutil.copytree(E/'versions/v001',target)
R=target/'participant/pingpang/participant/z_auto_v001'
text=(R/'models.py').read_text(encoding='utf-8')
old="  h,w=rgb.shape[:2];x=(cv2.resize(rgb,self.resolution)/255.-[.485,.456,.406])/[.229,.224,.225];x=torch.from_numpy(np.ascontiguousarray(x.transpose(2,0,1))).float()[None].to(self.device)"
new="  from .preprocess import prepare_table_tensor\n  x,self._preprocess_buffer=prepare_table_tensor(rgb,self.resolution,getattr(self,'_preprocess_buffer',None));x=x.to(self.device)"
assert text.count(old)==1
(R/'models.py').write_text(text.replace(old,new),encoding='utf-8',newline='\n')
print('Created v002; network inputs must pass exact comparison before adoption')
