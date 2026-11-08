"""Read-only intake of external media; no model, labels, resampling or SSH."""
from collections import Counter,defaultdict
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
INPUT=ROOT/'队友收集的外部集_格式处理完了'
sys.path.append(str(Path.home()/'AppData/Local/Temp/codex-github-ssh-20261002/event-pilot-deps'))
import av
import numpy as np

def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()

def main():
    output=EXP/'runs/media_v001';output.mkdir(parents=True,exist_ok=False)
    raw=json.loads((INPUT/'manifest.json').read_text(encoding='utf-8-sig'))
    rows=raw['videos'];start=time.perf_counter();results=[];thumbs=[];thumb_ids=[]
    status=dict(started_utc=datetime.now(timezone.utc).isoformat(),input=str(INPUT),manifest_sha256=sha(INPUT/'manifest.json'),
        videos=len(rows),completed=False,model_forwards=0,training=0,scoring=0,ssh=False,
        native_decode_library='PyAV '+av.__version__)
    for number,row in enumerate(rows,1):
        path=(INPUT/row['path']).resolve()
        assert path.is_relative_to(INPUT.resolve()) and path.is_file()
        result=dict(video_id=row['video_id'],path=row['path'],media_sha256=sha(path),bytes=path.stat().st_size)
        pts=[];dims=set();corrupt=0;thumb=None
        try:
            with av.open(str(path)) as c:
                s=c.streams.video[0];s.thread_count=2
                result.update(codec=s.codec_context.name,pixel_format=s.codec_context.format.name,
                    average_rate=str(s.average_rate),container_metadata=dict(c.metadata),stream_metadata=dict(s.metadata),
                    sample_aspect_ratio=str(s.sample_aspect_ratio))
                for i,frame in enumerate(c.decode(s)):
                    dims.add((frame.width,frame.height));corrupt+=int(frame.is_corrupt)
                    pts.append(None if frame.pts is None or frame.time_base is None else float(frame.pts*frame.time_base))
                    # Materialize every native RGB frame as in the official CPU decoder.
                    rgb=frame.to_ndarray(format='rgb24')
                    assert rgb.shape==(row['height'],row['width'],3) and rgb.dtype==np.uint8
                    if i==row['n_frames']//2:
                        thumb=frame.reformat(width=320,height=180).to_ndarray(format='rgb24')
                valid=all(x is not None for x in pts)
                deltas=[b-a for a,b in zip(pts,pts[1:])] if valid else []
                result.update(decoded_frames=len(pts),dimensions=sorted(dims),corrupt_frames=corrupt,
                    pts_seconds=pts,pts_strictly_increasing=valid and all(x>0 for x in deltas),
                    median_delta_seconds=statistics.median(deltas) if deltas else None,
                    duration_seconds=None if not valid or not pts else pts[-1]-pts[0]+(statistics.median(deltas) if deltas else 0),
                    matches_declared_fps=bool(deltas) and max(abs(x-1/row['fps']) for x in deltas)<1e-7,
                    frame_count_matches=len(pts)==row['n_frames'],size_matches=dims=={(row['width'],row['height'])})
                result['passed']=result['frame_count_matches'] and result['size_matches'] and not corrupt and result['pts_strictly_increasing']
        except Exception as e: result.update(passed=False,error=repr(e))
        results.append(result)
        if thumb is not None:thumbs.append(thumb);thumb_ids.append(row['video_id'])
        if number%20==0:print(f'decoded {number}/{len(rows)}',flush=True)
    duplicates=defaultdict(list)
    for r in results:duplicates[r['media_sha256']].append(r['video_id'])
    status.update(completed=True,finished_utc=datetime.now(timezone.utc).isoformat(),seconds=time.perf_counter()-start,
        total_decoded_frames=sum(r.get('decoded_frames',0) for r in results),total_bytes=sum(r['bytes'] for r in results),
        passed_videos=sum(r['passed'] for r in results),exact_duplicate_groups=[v for v in duplicates.values() if len(v)>1],
        unique_byte_streams=len(duplicates),angle_counts=dict(Counter(r['angle'] for r in rows)),
        declared_fps_counts=dict(Counter(r['fps'] for r in rows)),actual_codec_counts=dict(Counter(r.get('codec') for r in results)),
        declared_fps_matches=sum(r.get('matches_declared_fps',False) for r in results),
        source_script_sha256=sha(Path(__file__)),videos_detail=results)
    assert status['manifest_sha256']==sha(INPUT/'manifest.json')
    (output/'report.json').write_text(json.dumps(status,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    np.savez_compressed(output/'midframe_thumbnails.npz',images=np.stack(thumbs),video_ids=np.asarray(thumb_ids))
    print(json.dumps({k:v for k,v in status.items() if k!='videos_detail'},ensure_ascii=False),flush=True)

if __name__=='__main__': main()
