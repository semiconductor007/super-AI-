"""Freeze six deterministic training-source clips before any model output is read."""
import argparse,hashlib,json,pathlib,zipfile
import av
from PIL import Image,ImageDraw


def sha(raw):return hashlib.sha256(raw).hexdigest()


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);rows=[];previews=[]
    with zipfile.ZipFile(a.training) as archive:
        annotations=sorted(n for n in archive.namelist() if n.endswith('.json') and '/annotations/' in n)
        for group in ['00','04','08','12','16','20']:
            name=next(n for n in annotations if '/annotations/'+group+'/' in n)
            raw=archive.read(name);data=json.loads(raw);video_name='pp_train_data/'+data['video_path']
            video=archive.read(video_name);vp=a.output/'videos'/group/pathlib.Path(video_name).name;vp.parent.mkdir(parents=True,exist_ok=True);vp.write_bytes(video)
            ap=a.output/'annotations'/group/pathlib.Path(name).name;ap.parent.mkdir(parents=True,exist_ok=True);ap.write_bytes(raw)
            with av.open(str(vp)) as container:
                stream=container.streams.video[0];first=next(container.decode(stream));rgb=first.to_ndarray(format='rgb24')
                metadata={'width':stream.width,'height':stream.height,'container_fps':float(stream.average_rate),
                          'header_frames':stream.frames,'time_base':str(stream.time_base),'first_pts':first.pts}
            assert metadata['width']==data['frame_width'] and metadata['height']==data['frame_height']
            box_rows=[f for f in data['frames'] if any(x.get('label')=='ball' and x.get('bbox_xyxy') for x in f['annotations'])]
            rows.append({'video_id':data['video_id'],'group':group,'video':str(vp.resolve()),'annotation':str(ap.resolve()),
                'video_zip_member':video_name,'annotation_zip_member':name,'video_sha256':sha(video),'annotation_sha256':sha(raw),
                'video_bytes':len(video),'num_frames':data['num_frames'],'ball_annotated_frames':len(box_rows),'metadata':metadata,
                'view':'unreviewed; no official angle field'})
            im=Image.fromarray(rgb);im.thumbnail((480,270));tile=Image.new('RGB',(480,300),'white');tile.paste(im,(0,25));ImageDraw.Draw(tile).text((8,5),group+' / '+data['video_id'],fill='black');previews.append(tile)
    with zipfile.ZipFile(a.official) as archive:
        raw=archive.read('participant/pingpang/participant/weights/ball.onnx')
    assert sha(raw)=='a5a467f134ae7e2fc5679e395dca9af12b6dfcc65cee51e633c465beb0c61543'
    weight=a.output/'ball.onnx';weight.write_bytes(raw)
    canvas=Image.new('RGB',(1440,600),'white')
    for i,tile in enumerate(previews):canvas.paste(tile,((i%3)*480,(i//3)*300))
    canvas.save(a.output/'source_views.png')
    manifest={'selection':'Groups00/04/08/12/16/20, lexicographically first annotation in each; full clips, no model-dependent selection',
        'training_archive_sha256':sha(a.training.read_bytes()),'official_archive_sha256':sha(a.official.read_bytes()),
        'baseline_commit':'ef148397bb4aa445f49b1ff1269a0bf7a0c3529a','weight':str(weight.resolve()),'weight_sha256':sha(raw),
        'frozen_before_model_output':True,'training':0,'public_used':False,'videos':rows}
    (a.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'videos':len(rows),'frames':sum(r['num_frames'] for r in rows),'groups':[r['group'] for r in rows],
                      'weight_sha256':sha(raw)},ensure_ascii=False))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['training','official','output']:p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
