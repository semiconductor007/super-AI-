"""Fixed numeric first-six source previews via ZIP ranges; video bytes only."""
import argparse,hashlib,json,re,struct,sys,zlib
from pathlib import Path
from datetime import datetime,timezone,timedelta
from fractions import Fraction
from probe_latte_zip import get_range

def stamp(): return datetime.now(timezone(timedelta(hours=8))).isoformat()
def sha(b): return hashlib.sha256(b).hexdigest()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--workspace',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--av-deps',type=Path,required=True);a=ap.parse_args()
    sys.path.insert(0,str(a.av_deps));import av
    from PIL import Image,ImageDraw
    a.output.mkdir(exist_ok=False)
    exp=a.workspace/'experiments/20261014_release_confirmation_prep';directory=exp/'runs/latte_release_directory_v002'
    items=json.loads((directory/'entries.json').read_text());groups={}
    for entry in items:
        m=re.fullmatch(r'release_data/match(\d+)/match\d+_(\d+)/match\d+_\d+\.mp4',entry['path'])
        if m: groups.setdefault(int(m[1]),[]).append((int(m[2]),entry))
    chosen=[{'match_id':mid,**min(groups[mid],key=lambda pair:pair[0])[1]} for mid in sorted(groups)[:6]]
    lock={'selected_at':stamp(),'selection_rule':'lowest six numeric match IDs, each lowest numeric rally ID; before video inspection/predictions','directory_sha256':sha((directory/'central_directory.bin').read_bytes()),'matching_source_count':len(groups),'selected':chosen,'model_outputs_used':False,'derived_labels_used':False,'formal_confirmation_selected':False}
    raw=(json.dumps(lock,indent=2)+'\n').encode();(a.output/'selection_lock.json').write_bytes(raw)
    url=json.loads((directory/'receipt.json').read_text())['url'];rows=[]
    for item in chosen:
        row=dict(item,started_at=stamp())
        try:
            if item['bytes']>12*1024*1024 or item['compressed_bytes']>12*1024*1024:raise RuntimeError('Preview size limit exceeded')
            if item['flags']&1: raise RuntimeError('Encrypted member unsupported')
            start=item['local_header_offset'];h=get_range(url,start,start+29)
            f=struct.unpack('<4s5H3L2H',h)
            if f[0]!=b'PK\x03\x04' or f[3]!=item['method']: raise RuntimeError('Local header mismatch')
            names=get_range(url,start+30,start+29+f[9]+f[10]);expected=names[:f[9]].decode('utf-8' if item['flags']&2048 else 'cp437')
            if expected!=item['path']:raise RuntimeError('Member name mismatch')
            payload_start=start+30+f[9]+f[10];payload=get_range(url,payload_start,payload_start+item['compressed_bytes']-1)
            if item['method']==8: video=zlib.decompress(payload,-15)
            elif item['method']==0:video=payload
            else:raise RuntimeError('Unsupported compression')
            if len(video)!=item['bytes'] or zlib.crc32(video)&0xffffffff!=item['crc32']:raise RuntimeError('Video size/CRC mismatch')
            video_path=a.output/f"match{item['match_id']}.mp4";video_path.write_bytes(video)
            with av.open(str(video_path)) as container:
                stream=container.streams.video[0];frames=0;first_pts=None;last_pts=None;snapshots=[]
                for frame in container.decode(stream):
                    t=float(frame.pts*frame.time_base) if frame.pts is not None else None
                    if frames==0:first_pts=t
                    last_pts=t
                    if frames in (0,25,50):
                        im=frame.to_image();im.thumbnail((640,360));image_path=a.output/f"match{item['match_id']}_{frames:04d}.jpg";im.save(image_path,quality=90);snapshots.append({'frame':frames,'path':image_path.name,'image':im.copy()})
                    frames+=1
                row.update(status='downloaded_and_decoded',video_sha256=sha(video),width=stream.codec_context.width,height=stream.codec_context.height,average_rate=str(stream.average_rate),decoded_frames=frames,first_pts=first_pts,last_pts=last_pts,container_duration_seconds=container.duration/av.time_base if container.duration is not None else None,snapshot_paths=[x['path'] for x in snapshots])
            row['snapshots']=snapshots
        except Exception as error:row.update(status='failed',error=str(error))
        row['finished_at']=stamp();rows.append(row)
    overview=Image.new('RGB',(1920,len(rows)*400),'#181818');draw=ImageDraw.Draw(overview)
    for y,row in enumerate(rows):
        draw.text((10,y*400+5),f"match{row['match_id']} {row.get('width')}x{row.get('height')} fps={row.get('average_rate')} duration={row.get('container_duration_seconds')}",fill='white')
        for col,x in enumerate(row.pop('snapshots',[])):overview.paste(x['image'],(col*640,y*400+35))
    overview.save(a.output/'overview.jpg',quality=90)
    receipt={'selection_sha256':sha(raw),'finished_at':stamp(),'records':rows,'model_forward_runs':0,'derived_labels_read':False,'formal_confirmation_qualified':False}
    (a.output/'receipt.json').write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(receipt))
if __name__=='__main__':main()
