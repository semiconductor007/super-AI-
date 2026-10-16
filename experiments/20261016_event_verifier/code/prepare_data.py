"""Prepare real-time mappings and weak event bags without detector inference."""
import bisect,hashlib,io,json,math,zipfile,struct,zlib
from collections import Counter
from common import ROOT,EXP,SOURCE,ARCHIVE,INVENTORY,verified_inputs,dump,sha,now

def canonical_mapping(times,fps=25):
    t0=times[0];relative=[t-t0 for t in times]
    if any(b<=a for a,b in zip(relative,relative[1:])):raise ValueError('Non-monotonic decoded PTS')
    rows=[]
    for f in range(int(math.floor(relative[-1]*fps+1e-7))+1):
        t=f/fps;j=bisect.bisect_left(relative,t)
        choices=[k for k in (j-1,j) if 0<=k<len(relative)]
        k=min(choices,key=lambda k:(abs(relative[k]-t),k))
        distance=abs(relative[k]-t);valid=distance<=.5/fps+1e-7
        rows.append(dict(frame_id=f,time_sec=t,native_frame_id=k,native_time_sec=relative[k],
                         distance_sec=distance,valid=valid))
    segments=[]
    for r in rows:
        if not r['valid']:continue
        if not segments or r['frame_id']!=segments[-1][-1]+1:segments.append([])
        segments[-1].append(r['frame_id'])
    return rows,segments

def main():
    out=EXP/'prepared/dataset.json'
    if out.exists():raise FileExistsError(out)
    labels,inventory=verified_inputs();records=[];summary=Counter();mismatches=[];scene=[]
    # PyAV is only used to build a small camera/contact-free scene sheet.
    import av,numpy as np
    with zipfile.ZipFile(ARCHIVE) as z:
        members=set(z.namelist())
        for v in labels:
            r=inventory[v['source_sha256']];vid=v['video_id'];group=v['video_path'].split('/')[-2]
            if v['video_path'] not in members:raise ValueError(vid)
            content=z.read(v['video_path'])
            if hashlib.sha256(content).hexdigest()!=v['source_sha256']:raise ValueError('Video mismatch '+vid)
            times=r['timestamps_seconds'];mapping,segments=canonical_mapping(times)
            events=[]
            for e in v['events']:
                a,b=e['frame_interval'];ta,tb=times[a]-times[0],times[b]-times[0]
                stated=e.get('relative_timestamp_interval_seconds')
                if stated is not None and max(abs(stated[0]-ta),abs(stated[1]-tb))>1e-5:
                    mismatches.append(dict(video_id=vid,event_id=e['event_id'],stated=stated,from_original_frame_PTS=[ta,tb]))
                # A target cell represents +/-20ms around a real 25Hz sampling instant.
                # Preserve temporal uncertainty, never replace a bag by its midpoint.
                frames=[q['frame_id'] for q in mapping if q['valid'] and ta-1e-9<=q['time_sec']+.02 and q['time_sec']-.02<=tb+1e-9]
                eligible=e['event_existence_confidence']=='high' and not e['needs_event_review'] and e['phase']!='post_rally'
                events.append(dict(event_id=e['event_id'],kind=e['event_type'],native_interval=[a,b],time_interval=[ta,tb],
                    canonical_frames=frames,label_eligible=eligible,has_sampling_support=bool(frames),phase=e['phase'],
                    confidence=e['event_existence_confidence'],needs_review=e['needs_event_review']))
                summary['events']+=1;summary['eligible_events']+=eligible;summary['events_without_sampling_support']+=not frames
            unknown=[]
            for e in events:
                if not e['label_eligible']:unknown.extend(e['canonical_frames'])
            for e in v.get('other_contacts_and_uncertainties',[]):
                if 'frame_interval' not in e:continue
                a,b=e['frame_interval'];ta,tb=times[a]-times[0],times[b]-times[0]
                unknown.extend(q['frame_id'] for q in mapping if q['valid'] and ta-.02-1e-9<=q['time_sec']<=tb+.02+1e-9)
            records.append(dict(video_id=vid,group=group,video_path=v['video_path'],video_sha256=v['source_sha256'],
                width=v['frame_width'],height=v['frame_height'],native_frames=v['num_frames'],native_times=times,
                native_average_rate=r['fps_rational'],mapping=mapping,continuous_segments=segments,events=events,
                unknown_frames=sorted(set(unknown)),background_supervision='none',source_match_id='UNVERIFIED',
                previous_detector_selection=r.get('detector_selection_split')))
            summary['canonical_frames']+=len(mapping);summary['invalid_sampling_frames']+=sum(not q['valid'] for q in mapping)
            summary['segments']+=len(segments)
            if group not in [q['group'] for q in scene]:
                samples=[];wanted={0,len(times)//2,len(times)-1}
                with av.open(io.BytesIO(content)) as container:
                    st=container.streams.video[0];st.thread_count=2
                    for f,frame in enumerate(container.decode(st)):
                        if f in wanted:
                            samples.append(frame.reformat(width=256,height=144,format='rgb24').to_ndarray())
                tile=np.full((166,768,3),22,dtype=np.uint8)
                digits=['111101101101111','010110010010111','111001111100111','111001111001111','101101111001001','111100111001111','111100111101111','111001001001001','111101111101111','111101111001111']
                for k,c in enumerate(group):
                    bits=np.array([int(b) for b in digits[int(c)]],dtype=np.uint8).reshape(5,3)
                    tile[1:21,4+k*16:16+k*16]=np.repeat(np.repeat(bits,4,0),4,1)[:,:,None]*255
                for k,im in enumerate(samples):tile[22:166,k*256:(k+1)*256]=im
                scene.append(dict(group=group,image=tile))
            print(vid,len(records),154,flush=True)
    atlas=np.full((math.ceil(len(scene)/2)*166,1536,3),38,dtype=np.uint8)
    for i,row in enumerate(scene):atlas[(i//2)*166:(i//2+1)*166,(i%2)*768:(i%2+1)*768]=row['image']
    path=EXP/'analysis/group_scene_sheet.png';path.parent.mkdir(parents=True,exist_ok=True)
    def chunk(k,v):return struct.pack('!I',len(v))+k+v+struct.pack('!I',zlib.crc32(k+v)&0xffffffff)
    scan=b''.join(b'\0'+row.tobytes() for row in atlas)
    path.write_bytes(b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('!2I5B',atlas.shape[1],atlas.shape[0],8,2,0,0,0))+chunk(b'IDAT',zlib.compress(scan))+chunk(b'IEND',b''))
    dump(out,dict(created_at=now(),labels_sha256=sha(SOURCE),archive_sha256=sha(ARCHIVE),inventory_sha256=sha(INVENTORY),
        normalization=dict(fps=25,width=1920,height=1080,frame_choice='closest original PTS, earlier tie',maximum_time_error_sec=.02,
            gaps='split continuous segments; no held image across an unsampled gap',event_bags='25Hz sample cells intersect native PTS interval'),
        summary=dict(summary),source_timestamp_discrepancies=mismatches,videos=records))
    dump(EXP/'analysis/data_preparation.json',dict(status='ok',summary=dict(summary),source_timestamp_discrepancies=len(mismatches),
        dataset_sha256=sha(out),scene_sheet_sha256=sha(path),visual_label_accuracy='not verified',negative_background_labels_created=0))

if __name__=='__main__':main()
