"""Independent exact V002 clone with only the added fixed-format admission removed."""
import difflib,hashlib,json,stat,zipfile
from datetime import datetime,timezone,timedelta
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];EXP=Path(__file__).resolve().parents[1]
PARENT=ROOT/'experiments/20261016_gap_v002_delivery/delivery/gap_v002_85.17_20261016.zip'
TARGET=EXP/'versions/v001';CHANGED='participant/pingpang/participant/e06_v001/solution.py'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def dump(p,d):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(d,ensure_ascii=False,indent=2)+'\n').encode())
def main():
    parent_sha='59a54aafbb2d8d945384a3c9eac7f08a1052b5dd8eae6e10353c278b9bd16c9b'
    assert sha(PARENT)==parent_sha and not TARGET.exists()
    with zipfile.ZipFile(PARENT) as z:
        for i in z.infolist():
            if i.is_dir():continue
            rel=Path(i.filename).relative_to('gap_v002_20261016');assert '..' not in rel.parts
            assert not stat.S_ISLNK(i.external_attr>>16)
            p=TARGET/rel;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(z.read(i))
    parent=json.loads((TARGET/'PACKAGE_MANIFEST.json').read_text(encoding='utf8'))['files']
    for rel,row in parent.items():assert sha(TARGET/rel)==row['sha256'],rel
    p=TARGET/CHANGED;before=p.read_bytes();nl=b'\r\n' if b'\r\n' in before else b'\n'
    block=nl.join([b'        if (meta.fps,meta.width,meta.height)!=(25,1920,1080):',
                   b"            raise ValueError('v001 requires 25fps 1920x1080')",b''])
    assert before.count(block)==1
    replacement=nl.join([b'        # Accept metadata from the official runner; its FPS may be rounded.',
                          b'        # A near-25fps stream must not be rejected by a fixed-format gate.',b''])
    p.write_bytes(before.replace(block,replacement))
    changed=[]
    for rel,row in parent.items():
        if rel.startswith('participant/') and sha(TARGET/rel)!=row['sha256']:changed.append(rel)
    assert changed==[CHANGED]
    patch=''.join(difflib.unified_diff(before.decode().splitlines(True),p.read_text(encoding='utf8').splitlines(True),fromfile='frozen_v002/'+CHANGED,tofile='fps_compat_v001/'+CHANGED))
    (EXP/'analysis').mkdir(exist_ok=True);(EXP/'analysis/runtime.patch').write_bytes(patch.encode())
    provenance=dict(created_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),version='gap_v002_fps_compat_v001',
        parent_zip_sha256=parent_sha,runtime_changed=changed,
        change='Remove participant-added exact (25fps,1920x1080) admission exception; all subsequent algorithms unchanged',
        fixed_timing_config=False,video_resampling=False,diagnostic_output_changed=False,official_core_changed=False,
        protected_framework_and_weights='Byte-identical to frozen parent',
        public_score=None,full_inference_fps=None,official_submission=False,
        limitation='No GPU or actual hidden evaluation yet; no claim of accuracy for other spatial resolutions')
    dump(TARGET/'provenance.json',provenance)
    (TARGET/'部署与提交说明.md').write_bytes(('''# V002帧率兼容修复候选

父版本为原85.17交付包。仅删除内层e06_v001/solution.py中固定25fps/1920x1080的拒绝运行检查。
不修改官方core类型转换、解码器、运行器或完整性清单；不重采样，不改模型/阈值/时间计算，不关闭诊断。
原85.17包保持；本候选尚无GPU验收、FPS或官方成绩，不把父分数当作本候选实测。
实际工程仍需在系统盘真实/participant内。默认入口participant.solution:Solution，篮球为官方参考。
部署前保留当前已通过官方工程，核对本包manifest/权重/框架，再完成官方检查、联合自测与实际帧率微偏视频测试。
本包不含公开视频/GT，须按官方方式另行提供输入；不得改保护框架来通过检查。
''').encode())
    files={}
    for p in sorted(TARGET.rglob('*')):
        if p.is_file() and p.name not in ('PACKAGE_MANIFEST.json','SHA256SUMS') and '__pycache__' not in p.parts:
            files[p.relative_to(TARGET).as_posix()]=dict(bytes=p.stat().st_size,sha256=sha(p))
    dump(TARGET/'PACKAGE_MANIFEST.json',dict(version=provenance['version'],files=files,parent_zip_sha256=parent_sha))
    (TARGET/'SHA256SUMS').write_bytes(''.join(v['sha256']+'  '+k+'\n' for k,v in files.items()).encode())
    dump(EXP/'analysis/build_receipt.json',dict(**provenance,parent_registered_files_verified=len(parent),registered_files=len(files),runtime_diff_sha256=sha(EXP/'analysis/runtime.patch')))
    print(json.dumps(dict(changed=changed,registered_files=len(files),parent_unchanged=sha(PARENT)==parent_sha)))
if __name__=='__main__':main()
