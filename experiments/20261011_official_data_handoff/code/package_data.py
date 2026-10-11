"""Package original official ping-pong datasets for teammate handoff.

Training archive is copied byte-for-byte. Public validation payloads come only
from the original participant.zip; UTF-8 filenames are recovered without
changing file contents. No prior predictions or team labels are included.
"""
from pathlib import Path, PurePosixPath
from datetime import datetime
from zoneinfo import ZoneInfo
import hashlib
import json
import shutil
import zipfile

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
OUT=ROOT/'官方乒乓球数据_20261011'

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):
            digest.update(block)
    return digest.hexdigest()

def decode_name(info):
    return info.filename if info.flag_bits & 0x800 else info.filename.encode('cp437').decode('utf8')

def write(path, obj):
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf8')

def main():
    started=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()
    sources={
        'pp_train_data.zip':'c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17',
        'participant.zip':'93fa695d27596f085131756073669a5c255486a935e2c7b94ef7719270126052'}
    for name,expected in sources.items():
        assert sha(ROOT/name)==expected, f'Original source identity changed: {name}'
    OUT.mkdir(exist_ok=False)
    with zipfile.ZipFile(ROOT/'pp_train_data.zip') as z:
        assert z.testzip() is None
        names=[decode_name(i) for i in z.infolist() if not i.is_dir()]
        train_videos=[n for n in names if n.lower().endswith('.mp4')]
        train_annotations=[n for n in names if n.lower().endswith('.json')]
        assert len(train_videos)==len(train_annotations)==154
        assert {PurePosixPath(n).parent.name+'/'+PurePosixPath(n).stem for n in train_videos} == {
            PurePosixPath(n).parent.name+'/'+PurePosixPath(n).stem for n in train_annotations}
    training=OUT/'01_官方原版训练集_154段.zip'
    shutil.copyfile(ROOT/'pp_train_data.zip',training)
    assert sha(training)==sources['pp_train_data.zip']
    validation=OUT/'02_官方原版公开验证集_15段.zip'
    prefix='participant/pingpang/public_data/'
    payload=[]
    with zipfile.ZipFile(ROOT/'participant.zip') as src, zipfile.ZipFile(validation,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1) as dst:
        selected=[(i,decode_name(i)) for i in src.infolist() if not i.is_dir() and decode_name(i).startswith(prefix)]
        assert len(selected)==17
        contents={name[len(prefix):]:src.read(info) for info,name in selected}
        manifest=json.loads(contents['manifest.json'])
        video_names={n for n in contents if n.lower().endswith('.mp4')}
        assert len(manifest['videos'])==len(video_names)==15
        assert {v['path'] for v in manifest['videos']}==video_names
        for rel,data in sorted(contents.items()):
            arcname='public_data/'+rel
            assert not PurePosixPath(arcname).is_absolute() and '..' not in PurePosixPath(arcname).parts
            dst.writestr(arcname,data)
            payload.append(dict(path=arcname,bytes=len(data),sha256=hashlib.sha256(data).hexdigest()))
    with zipfile.ZipFile(validation) as z:
        assert z.testzip() is None
        for row in payload:
            assert hashlib.sha256(z.read(row['path'])).hexdigest()==row['sha256']
    notes='''# 发给队友前先读

这是官方乒乓球数据，不包含我们的旧标注、模型预测、外部视频或实验结果。

## 两个包里是什么

- 01_官方原版训练集_154段.zip：与下载的 pp_train_data.zip 字节完全相同。解压后 pp_train_data/rallies_videos/ 是154段原视频；pp_train_data/annotations/ 是对应的官方球、球台和人物框标注。官方框标注不是触台帧、触台点或击球帧的事件标签，这些需要另外标。
- 02_官方原版公开验证集_15段.zip：从原始 participant.zip 提取乒乓球 public_data/，包含15段原视频、manifest.json 和 gt_public.jsonl（官方触台答案）。视频和JSON内容逐文件保持原样；ZIP中的中文文件名恢复为正常UTF-8编码，与manifest里的路径一致。

分别解压到两个目录即可。训练集视频的分辨率和帧率不全相同，要按每个原视频的实际尺寸和时间戳标注，不能统一套25fps或1920×1080。公开验证集由manifest给出25fps、1920×1080和0基帧号。

## 给标注agent的交接说明

请标出全视频中的触台和击球事件，保留原视频相对路径、0基帧号/帧区间，以及坐标所用的原始分辨率。触台发生在两帧之间或被遮挡时，保留区间、坐标不确定性和判断依据，不能强行写成确定单帧、确定坐标。触台瞬间的位置与附近输入帧里的球心可能不同，要记录依据。

第一轮先交一个视频的完整样例，让团队确认事件定义和JSON格式，再处理其余视频。新增标注另存目录，保留官方原件。

公开验证集已有官方触台答案，后续用于检查标注和本地评价；不要把它混进训练数据。若要独立标注该集，先只读videos和manifest，完成并保存草稿后再对照gt_public.jsonl，并记录是否参考过官方答案。这个公开集此前已参与我们算法开发，不能再称为全新未见测试集。

最终回传新增标注JSON和少量疑点说明即可；原视频无需重复发回。文件清单.json记录原包和验证集各文件哈希，便于核对来源。
'''
    (OUT/'先读我.md').write_text(notes,encoding='utf8')
    receipt=dict(started_at=started,ended_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        location='D:/mCloudDownload (local Windows)',server_access=False,training_runs=0,inference_runs=0,
        source_archives=sources,delivery_directory=str(OUT),
        archives=[dict(name=p.name,bytes=p.stat().st_size,sha256=sha(p)) for p in (training,validation)],
        training=dict(videos=154,annotation_files=154,video_paths=sorted(train_videos),annotation_paths=sorted(train_annotations),archive_byte_identical=True),
        public_validation=dict(videos=15,file_count=17,files=payload,all_payload_bytes_identical=True,zip_crc_verified=True),
        copied_old_team_labels=False,copied_model_predictions=False)
    write(OUT/'文件清单.json',receipt)
    (EXP/'analysis').mkdir(exist_ok=True)
    write(EXP/'analysis/delivery_receipt.json',receipt)
    (EXP/'交接说明.md').write_text(notes,encoding='utf8')
    print(json.dumps({k:receipt[k] for k in ('started_at','ended_at','archives')},ensure_ascii=False,indent=2))

if __name__=='__main__':main()
