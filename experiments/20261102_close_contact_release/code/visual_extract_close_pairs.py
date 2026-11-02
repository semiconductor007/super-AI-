"""Extract preselected diagnostic native frames, without inference or label edits.

Uses existing PyAV/numpy. PNG writing and contact-sheet captions use only the
standard library so no environment package installation is needed.
"""
import hashlib
import json
import math
import struct
import sys
import zlib
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, r"C:\Users\user\AppData\Local\Temp\codex-github-ssh-20261002\event-pilot-deps")
import av
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
FOUND = ROOT / "experiments/20261102_research_foundation"
NATIVE = FOUND / "cache/native121"
SOURCE = ROOT / "experiments/20261102_p1_time_selection/runs/selection_audit_close_events_v001/adjacent_qualified_landing_pairs.json"
OUT = EXP / "runs/visual_close_pairs_v001"
IDS = ("00_005", "14_007", "15_001", "16_001")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def png(path, rgb):
    h, w, channels = rgb.shape
    assert channels == 3
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xffffffff)
    data = b"".join(b"\0" + row.tobytes() for row in rgb)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)) + chunk(b"IDAT", zlib.compress(data, 6)) + chunk(b"IEND", b""))


FONT = {
    "0": [14,17,19,21,25,17,14], "1": [4,12,4,4,4,4,14],
    "2": [14,17,1,2,4,8,31], "3": [30,1,1,14,1,1,30],
    "4": [2,6,10,18,31,2,2], "5": [31,16,16,30,1,1,30],
    "6": [14,16,16,30,17,17,14], "7": [31,1,2,4,8,8,8],
    "8": [14,17,17,14,17,17,14], "9": [14,17,17,15,1,1,14],
    "F": [31,16,16,30,16,16,16], "P": [30,17,17,30,16,16,16],
    "T": [31,4,4,4,4,4,4], "S": [15,16,16,14,1,1,30],
    "=": [0,31,0,31,0,0,0], ".": [0,0,0,0,0,12,12],
    "_": [0,0,0,0,0,0,31], " ": [0]*7,
}


def caption(canvas, message, x, y, scale=2):
    for char in message:
        for row, bits in enumerate(FONT[char]):
            for col in range(5):
                if bits & (1 << (4-col)):
                    canvas[y+row*scale:y+(row+1)*scale, x+col*scale:x+(col+1)*scale] = 255
        x += 6*scale


def sheets(vid, frames, output, pts, crop=None, prefix="overview"):
    output.mkdir(parents=True, exist_ok=True)
    paths = []
    items = list(frames.items())
    for page in range(math.ceil(len(items)/6)):
        group = items[page*6:(page+1)*6]
        views = []
        for fid, rgb in group:
            if crop:
                x0,y0,x1,y1 = crop
                rgb = rgb[y0:y1,x0:x1]
            else:
                rgb = rgb[::2,::2]
            views.append((fid,rgb))
        cellw = max(a.shape[1] for _,a in views)
        cellh = max(a.shape[0] for _,a in views)+28
        canvas = np.zeros((cellh*math.ceil(len(views)/2),cellw*2,3),dtype=np.uint8)
        for i,(fid,rgb) in enumerate(views):
            x,y=(i%2)*cellw,(i//2)*cellh
            caption(canvas,f"{vid} F={fid} PTS={pts[fid]:.6f}",x+6,y+5)
            canvas[y+28:y+28+rgb.shape[0],x:x+rgb.shape[1]]=rgb
        path=output/f"{prefix}_{page+1:02d}.png"
        png(path,canvas)
        paths.append(str(path.relative_to(EXP)))
    return paths


def main():
    if OUT.exists():
        raise RuntimeError("Preserve existing visual run; choose a new run ID")
    devpath=FOUND/"data/development_videos.json"
    protectedpath=FOUND/"data/protected_videos.json"
    dev=set(json.loads(devpath.read_text(encoding="utf-8"))["video_ids"])
    protected=set(json.loads(protectedpath.read_text(encoding="utf-8"))["video_ids"])
    assert set(IDS) <= dev and not set(IDS)&protected
    indexpath=NATIVE/"native_index.json"
    assert sha(indexpath)=="68fdfaf741f397bea7d181a1ffaba49d015ddfefeadea9dcd0fdaa9fca67cd81"
    index={x["source_video_id"]:x for x in json.loads(indexpath.read_text(encoding="utf-8"))["clips"]}
    rows=json.loads(SOURCE.read_text(encoding="utf-8"))
    pairs=[r for r in rows if r["video_id"] in IDS and r["left"]["source_phase"]==r["right"]["source_phase"]=="rally" and r["maximum_possible_frame_gap"]<10]
    assert len(pairs)==4 and {p["video_id"] for p in pairs}==set(IDS)
    OUT.mkdir(parents=True)
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"task":"/root/release_visual_check", "purpose":"Four preselected diagnostic close pairs, not scoring or GT creation", "argv":sys.argv,"python":sys.version,"av_version":av.__version__,"numpy_version":np.__version__,"source_sha256":{"pair_json":sha(SOURCE),"native_index":sha(indexpath),"development_ids":sha(devpath),"protected_ids":sha(protectedpath),"script":sha(Path(__file__))},"protected_media_opened":0,"model_runs":0,"training_runs":0,"frame_convention":"Zero-based presentation-order native decode; actual frame PTS; no lag correction, FPS conversion or resampling","cases":[]}
    for pair in pairs:
        vid=pair["video_id"]
        meta=index[vid]
        media=NATIVE/meta["path"]
        media_sha=sha(media)
        assert media_sha==meta["media_sha256"]
        low=max(0,pair["left"]["native_interval"][0]-4)
        high=min(meta["frame_count"]-1,pair["right"]["native_interval"][1]+4)
        frames={}
        pts=[]
        frame_data=[]
        caseout=OUT/vid
        (caseout/"frames").mkdir(parents=True)
        with av.open(str(media)) as container:
            for fid,frame in enumerate(container.decode(video=0)):
                actual=float(frame.pts*frame.time_base)
                pts.append(actual)
                assert abs(actual-meta["pts_seconds"][fid])<1e-9
                assert (frame.width,frame.height)==(meta["width"],meta["height"])
                if low<=fid<=high:
                    rgb=frame.to_ndarray(format="rgb24")
                    frames[fid]=rgb
                    path=caseout/"frames"/f"{fid:04d}.png"
                    png(path,rgb)
                    frame_data.append({"native_frame_id":fid,"pts":frame.pts,"time_base":str(frame.time_base),"pts_seconds":actual,"path":str(path.relative_to(EXP)),"sha256":sha(path)})
        assert len(pts)==meta["frame_count"]
        pages=sheets(vid,frames,caseout,pts)
        result["cases"].append({"video_id":vid,"source_pair":pair,"source_media_path":str(media),"source_media_sha256":media_sha,"decoded_frame_count":len(pts),"frame_dimensions":[meta["width"],meta["height"]],"extracted_interval":[low,high],"frames":frame_data,"overview_sheets":pages})
    (OUT/"frame_mapping.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (OUT/"run_status.json").write_text(json.dumps({"status":"extraction_complete_pending_visual_review","exit_code":0,"model_runs":0,"training_runs":0,"cases":len(result["cases"]),"frame_count":sum(len(c["frames"]) for c in result["cases"])},indent=2)+"\n",encoding="utf-8")
    print(json.dumps({"run":str(OUT),"cases":[{"video_id":c["video_id"],"extracted_interval":c["extracted_interval"],"sheets":c["overview_sheets"]} for c in result["cases"]]},indent=2))


if __name__=="__main__":
    main()
