"""Build an offline original-frame pilot package; labels remain unreviewed."""
import argparse
import hashlib
import json
from pathlib import Path

import av
from PIL import Image

ROOT=Path(__file__).resolve().parents[3]
EXP=ROOT/'experiments/20261003_event_pilot'
# Scene diversity for tooling/label feasibility only, not a train/test split.
GROUPS=['00','03','11','13','17','23']


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--media-root',type=Path,default=ROOT)
    args=parser.parse_args()
    inventory=json.loads((EXP/'analysis/dataset_inventory.json').read_text())
    pack=EXP/'annotation_package';pack.mkdir(parents=True,exist_ok=True)
    assert not (pack/'data.js').exists(), 'Completed package is immutable'
    clips=[]
    for group in GROUPS:
        row=next(c for c in inventory['clips'] if c['group']==group)
        ann=json.loads((args.media_root/row['annotation_path']).read_text())
        centers={}
        for frame in ann['frames']:
            boxes=[b for a in frame.get('annotations',[]) if a.get('label')=='ball' for b in a.get('bbox_xyxy',[])]
            if len(boxes)==1:
                b=boxes[0]
                centers[int(frame['frame_id'])]=[(b[0]+b[2])/2*row['width']/row['label_width'],(b[1]+b[3])/2*row['height']/row['label_height']]
        frames=[]; dest=pack/'frames'/row['clip_id'];dest.mkdir(parents=True,exist_ok=True)
        video=args.media_root/row['video_path']
        assert hashlib.sha256(video.read_bytes()).hexdigest()==row['video_sha256']
        assert hashlib.sha256((args.media_root/row['annotation_path']).read_bytes()).hexdigest()==row['annotation_sha256']
        with av.open(str(video)) as container:
            stream=container.streams.video[0];stream.thread_count=2
            for i,frame in enumerate(container.decode(stream)):
                assert abs(float(frame.pts*frame.time_base)-row['timestamps_seconds'][i])<1e-8
                image=frame.to_image()
                # The original dataset is unchanged. Every original frame has one image.
                ratio=min(1.,1280/image.width)
                if ratio!=1:image=image.resize((round(image.width*ratio),round(image.height*ratio)),Image.Resampling.LANCZOS)
                relative=f"frames/{row['clip_id']}/{i:06d}.jpg"
                image.save(pack/relative,quality=93)
                frames.append(dict(frame_id=i,timestamp=row['timestamps_seconds'][i],image=relative,ball_center=centers.get(i)))
        assert len(frames)==row['decoded_frames']
        clips.append(dict(clip_id=row['clip_id'],group=group,width=row['width'],height=row['height'],
                          video_sha256=row['video_sha256'],annotation_sha256=row['annotation_sha256'],
                          fps_rational=row['fps_rational'],source_match_id=None,event_split='UNASSIGNED',frames=frames))
        print(f"prepared {row['clip_id']}: {len(frames)} original frames",flush=True)
    payload=dict(schema_version=1,package_id='20261003_event_pilot_v1',
                 inventory_sha256=hashlib.sha256((EXP/'analysis/dataset_inventory.json').read_bytes()).hexdigest(),
                 initial_labels='NONE',split_status='UNASSIGNED; pilot package is not a frozen validation set',clips=clips)
    (pack/'data.js').write_text('window.PILOT_DATA = '+json.dumps(payload,ensure_ascii=False,separators=(',',':'))+';\n',encoding='utf-8')
    summary=dict(clips=[dict(clip_id=c['clip_id'],frames=len(c['frames']),duration_seconds=c['frames'][-1]['timestamp']-c['frames'][0]['timestamp']) for c in clips],
                 total_frames=sum(len(c['frames']) for c in clips),training_labels=0,reviewed_clips=0,
                 initial_event_annotations=0,video_files_modified=False)
    (EXP/'analysis/annotation_package_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
