"""Native-pixel table/player contact sheets; rectangles chosen from raw overviews."""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from visual_extract_close_pairs import EXP, OUT, av, sha, sheets

RECTS = {
    "00_005": [400, 180, 820, 520],
    "14_007": [450, 140, 840, 520],
    "15_001": [450, 120, 860, 520],
    "16_001": [350, 290, 980, 530],
}


def main():
    target=OUT/"crop_mapping.json"
    if target.exists():
        raise RuntimeError("Preserve existing crop mapping")
    source=OUT/"frame_mapping.json"
    mapping=json.loads(source.read_text(encoding="utf-8"))
    result={"created_utc":datetime.now(timezone.utc).isoformat(),"argv":sys.argv,"script_sha256":sha(Path(__file__)),"source_mapping_sha256":sha(source),"method":"Native RGB pixels cropped to a manually chosen table/player rectangle; no super-resolution, interpolation, detector, or annotation overlay", "cases":[]}
    for case in mapping["cases"]:
        media=Path(case["source_media_path"])
        assert sha(media)==case["source_media_sha256"]
        selected={x["native_frame_id"]:x for x in case["frames"]}
        frames={}
        pts={}
        with av.open(str(media)) as container:
            for fid,frame in enumerate(container.decode(video=0)):
                if fid in selected:
                    assert abs(float(frame.pts*frame.time_base)-selected[fid]["pts_seconds"])<1e-9
                    frames[fid]=frame.to_ndarray(format="rgb24")
                    pts[fid]=selected[fid]["pts_seconds"]
        vid=case["video_id"]
        paths=sheets(vid,frames,OUT/vid,pts,crop=RECTS[vid],prefix="crop")
        result["cases"].append({"video_id":vid,"crop_xyxy":RECTS[vid],"images":[{"path":p,"sha256":sha(EXP/p)} for p in paths]})
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(target)


if __name__=="__main__":
    main()
