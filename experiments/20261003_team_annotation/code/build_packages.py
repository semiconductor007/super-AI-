"""Create five self-contained local annotation packages without changing originals."""
import argparse
import concurrent.futures
import hashlib
import importlib.util
import io
import json
import shutil
import time
import zipfile
from pathlib import Path

import av
from PIL import Image

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
LETTERS='ABCDE'

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8',newline='\n')

def assign(rows):
    # Constrained longest-processing-time distribution by original frame count.
    capacities=[31,31,31,31,30];bins=[[] for _ in LETTERS];totals=[0]*5
    first=next(r for r in rows if r['clip_id']=='00__00_001')
    bins[0].append(first);totals[0]=first['decoded_frames']
    for row in sorted((r for r in rows if r is not first),key=lambda r:(-r['decoded_frames'],r['clip_id'])):
        i=min((i for i in range(5) if len(bins[i])<capacities[i]),key=lambda i:(totals[i],len(bins[i]),i))
        bins[i].append(row);totals[i]+=row['decoded_frames']
    for items in bins:items.sort(key=lambda r:r['clip_id'])
    return bins

def package_doc(owner,reviewer,count):
    return f'''# 第 {owner} 份：{owner} 标注 → {reviewer} 复核

本包有 {count} 段训练视频。先把本份字母分配给实际队员。用电脑 Chrome 或 Edge。

## 打开

1. 完整解压压缩包，不要在压缩包预览中直接打开页面。
2. 双击 `开始标注.html`。不需要安装软件、联网或开启租用服务器。
3. 填写实际姓名／队内昵称，选择“初次标注”。视频下拉列表可切换片段。
4. 展开“完整观看原视频”先通看回合，再用左右箭头逐帧确认。空格播放／暂停；B 触台、R 击球、U 不确定，输入框内快捷键不生效。

## 标什么

- 整段每一次清楚的球拍碰球记“击球”，球碰桌面记“触台”，不只标最后得分的一拍。
- 飞行、清楚的碰网、落地、没有碰球的挥拍不标；不凭运动拐点臆造接触。
- 确定触台／击球但发生在两帧之间：停在较早的帧，勾选“两帧之间”，只记一条。
- 接触是否发生或类型看不清才记“不确定”。不确定区间不能盖住已标的确定事件。
- 本轮不要求坐标，保留“触台位置看不清”。已有球框只辅助找球，不是触台答案。
- 看完并标完本段，勾选整段初标完成。每次结束都导出 JSON，未完成片段保持草稿。

## 交接与复核

1. {owner} 把本压缩包和导出的 `{owner}_初标_*.json` 发给 {reviewer}。保留原初标文件。
2. {reviewer} 解压同一字母的包，打开页面，导入初标 JSON。导入会询问是否已备份当前草稿。
3. 填写复核者自己的姓名，保持“复核队友”。先完整看视频，再检查已有记录和漏标。
4. 点击记录可以修改；遗漏可以新增。页面保留初标事件快照，不把复核者名字替换成标注者。
5. 有疑点保留“不确定”，不要为了完成强行猜测。完成本段后勾选第二人复核完成。
6. 导出 `{owner}_复核_*.json`，连同初标 JSON 交给负责汇总的队友。不要把整个图片包当作标注结果。

## 保存与注意

浏览器自动草稿只用于方便恢复，不等于已经交付。换浏览器、电脑或解压位置后可能看不到草稿；以导出的 JSON 为准，用“导入”继续。
两个人不要同时编辑同一份 JSON；先初标后复核。页面不自动合并不同人的草稿。
第 A 份的 00__00_001 已带此前人工初标 18 条，仍待第二人复核，末段未上桌不新增触台。不要重标旧记录。
本分工不是机器学习训练／验证划分。确认来源、争议与时间区间后才准备训练，不承诺标完一定提分。
如果原视频因浏览器编码不支持无法播放，逐帧图片仍可用。原视频和图片必须与页面保持原目录结构。
'''

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path,default=ROOT/'pp_train_data.zip')
    p.add_argument('--output',type=Path,default=ROOT/'团队标注_20261003')
    p.add_argument('--workers',type=int,default=4)
    args=p.parse_args();start=time.time()
    if args.output.exists():raise FileExistsError('Delivery directory already exists; choose a new output')
    invpath=ROOT/'experiments/20261003_event_pilot/analysis/dataset_inventory.json'
    invraw=invpath.read_bytes();inv=json.loads(invraw);invsha=hashlib.sha256(invraw).hexdigest()
    archive_sha=digest(args.archive)
    if archive_sha!='c2cb0443bf1c84d41d455dc569c6be8cc419a1127580db11291d21b45f3ffe17':raise ValueError('Training archive fingerprint changed')
    rows=inv['clips'];assert len(rows)==154 and sum(r['decoded_frames'] for r in rows)==23690
    groups=assign(rows);args.output.mkdir(parents=True)
    spec=importlib.util.spec_from_file_location('proposals',EXP/'code/propose_review_windows.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    received=json.loads((ROOT/'experiments/20261003_event_pilot/labels/event-labels-20261003-1790961929461.json').read_text(encoding='utf-8'))
    results=[]
    for i,items in enumerate(groups):
        owner=LETTERS[i];reviewer=LETTERS[(i+1)%5];pack=args.output/f'{owner}_标注包';pack.mkdir()
        html=(EXP/'code/team_index.html').read_text(encoding='utf-8')
        html=html.replace('首批6段只是试用样例，先完成一段即可。',f'本包为第{owner}份，共{len(items)}段，由{owner}初标、{reviewer}复核。每次结束请导出JSON。')
        html=html.replace('<title>触台与击球逐帧标注</title>',f'<title>第{owner}份 · 触台与击球标注</title>')
        (pack/'开始标注.html').write_text(html,encoding='utf-8',newline='\n')
        shutil.copyfile(EXP/'code/team_workflow.js',pack/'team_workflow.js')
        (pack/'使用说明.md').write_text(package_doc(owner,reviewer,len(items)),encoding='utf-8',newline='\n')
        dump(pack/'视频清单.json',[{k:v for k,v in r.items() if k!='timestamps_seconds'} for r in items])
        # Each worker reads its own archive and writes only its own unique clip folder.
        def prepare(row):
            cid=row['clip_id'];(pack/'frames'/cid).mkdir(parents=True)
            with zipfile.ZipFile(args.archive) as z:
                video=z.read(row['video_path'].removeprefix('datasets/'))
                annbytes=z.read(row['annotation_path'].removeprefix('datasets/'))
            assert hashlib.sha256(video).hexdigest()==row['video_sha256']
            assert hashlib.sha256(annbytes).hexdigest()==row['annotation_sha256']
            ann=json.loads(annbytes);centers={}
            for f in ann['frames']:
                boxes=[b for a in f.get('annotations',[]) if a.get('label')=='ball' for b in a.get('bbox_xyxy',[])]
                if len(boxes)==1:
                    b=boxes[0];centers[int(f['frame_id'])]=[(b[0]+b[2])/2*row['width']/row['label_width'],(b[1]+b[3])/2*row['height']/row['label_height']]
            (pack/'videos').mkdir(exist_ok=True);(pack/'videos'/f'{cid}.mp4').write_bytes(video)
            frames=[]
            with av.open(io.BytesIO(video)) as container:
                stream=container.streams.video[0];stream.thread_count=1
                for fid,frame in enumerate(container.decode(stream)):
                    ts=float(frame.pts*frame.time_base);assert abs(ts-row['timestamps_seconds'][fid])<1e-8
                    image=frame.to_image();ratio=min(1.,1280/image.width)
                    if ratio!=1:image=image.resize((round(image.width*ratio),round(image.height*ratio)),Image.Resampling.LANCZOS)
                    imagepath=f'frames/{cid}/{fid:06d}.jpg';image.save(pack/imagepath,quality=90)
                    frames.append(dict(frame_id=fid,timestamp=ts,image=imagepath,ball_center=centers.get(fid)))
                assert len(frames)==row['decoded_frames']
                codec=stream.codec_context.name
            print(f'{owner}: {cid} {len(frames)} frames',flush=True)
            return dict(clip_id=cid,group=row['group'],width=row['width'],height=row['height'],video_sha256=row['video_sha256'],annotation_sha256=row['annotation_sha256'],fps_rational=row['fps_rational'],source_match_id=None,event_split='UNASSIGNED',frames=frames,video=f'videos/{cid}.mp4',video_time_origin=frames[0]['timestamp'],video_codec=codec)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:clips=list(pool.map(prepare,items))
        package_id=f'20261003_team_{owner}_v1'
        payload=dict(schema_version=1,package_id=package_id,inventory_sha256=invsha,assignment=dict(owner=owner,reviewer=reviewer),initial_labels='FIRST_CLIP_PRIMARY_ONLY' if i==0 else 'NONE',split_status='UNASSIGNED; human workload allocation is not a model evaluation split',clips=clips)
        (pack/'data.js').write_text('window.PILOT_DATA = '+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8',newline='\n')
        proposals=dict(package_id=package_id,inventory_sha256=invsha,source='Official ball boxes; proposals are not event labels',generates_training_labels=False,config=module.CONFIG,clips=[dict(clip_id=c['clip_id'],windows=module.propose(c['frames'],c['width'],c['height'])) for c in clips])
        (pack/'proposals.js').write_text('window.REVIEW_PROPOSALS = '+json.dumps(proposals,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8',newline='\n')
        seed=dict(reviewer=received['reviewer'],clips=[c for c in received['clips'] if c['clip_id']=='00__00_001']) if i==0 else None
        (pack/'seed.js').write_text('window.TEAM_SEED = '+json.dumps(seed,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8',newline='\n')
        if i==0:shutil.copyfile(ROOT/'experiments/20261003_event_pilot/labels/event-labels-20261003-1790961929461.json',pack/'此前首段初标原文件.json')
        results.append(dict(owner=owner,reviewer=reviewer,package_id=package_id,clips=len(items),frames=sum(r['decoded_frames'] for r in items),duration_seconds=round(sum(r['timestamps_seconds'][-1]-r['timestamps_seconds'][0] for r in items),3),clip_ids=[r['clip_id'] for r in items],groups=sorted({r['group'] for r in items}),codecs=sorted({c['video_codec'] for c in clips}),path=pack.name))
        print(f'{owner} ready; {len(items)} clips',flush=True)
    manifest=dict(schema_version=1,archive_sha256=archive_sha,inventory_sha256=invsha,assignments=results,model_split='UNASSIGNED',server_used=False,frames_resized_to_max_width=1280,jpeg_quality=90,original_videos_unchanged=True,prior_first_clip_labels_preserved=True)
    dump(args.output/'分工清单.json',manifest);dump(EXP/'analysis/assignments.json',manifest)
    lines=['# 五人标注分工\n','完整解压自己的包，双击“开始标注.html”。无需安装、联网或租用服务器。\n','| 队员 | 初标包 | 复核谁 | 视频数 | 原始帧数 | 视频累计秒数 |','|---|---|---|---:|---:|---:|']
    for i,r in enumerate(results):lines.append(f"| {r['owner']} | {r['owner']}_标注包.zip | {LETTERS[(i-1)%5]} | {r['clips']} | {r['frames']} | {r['duration_seconds']:.1f} |")
    lines+=['\nA→B→C→D→E→A 交接复核。先确定字母对应实际队员。每份包的内容互不重复，合计154段、23690帧。','按帧数均衡并限制每人30～31段；场景组不是已确认的比赛来源，本分工不用于训练／验证划分。','建议先每人2～3段校准标准和计时，再按团队决定推进。不会自动限制后续标注。','每次结束必须导出JSON。初标者交接“对应字母的包＋初标JSON”；复核者导入后填写自己的姓名，最终交付初标和复核两个JSON。','A包首段已有18条初标，保留原文件及页面初始标注，只需继续第二人复核。','浏览器草稿不自动同步；换电脑时以导出的JSON交接。多个JSON不能自动合并。','不需要坐标；所有清楚的触台／击球都标，两帧间记一次。不确定保留不确定。标注规则详见每包“使用说明.md”。','包内视频累计只有约12分钟，但反复逐帧标注与复核需要更多时间，尚未测量人工总耗时。']
    (args.output/'先读我_分工与交接.md').write_text('\n'.join(lines)+'\n',encoding='utf-8',newline='\n')
    print(f'Decode completed in {time.time()-start:.1f}s',flush=True)

if __name__=='__main__':main()
