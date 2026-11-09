"""Build anonymous evidence for choosing between saved ball components."""
import argparse
from collections import defaultdict
import hashlib
import json
from math import hypot
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
PROBE = ROOT / "experiments/20261107_pose_gap_runtime"
CACHE = (PROBE / "runs/server_full_runtime_v001/collection_20261107T130024049993Z"
         / "extracted/runs/runtime_and_channels_v001/ball_channels/window_channels.jsonl")
FONT = "C:/Windows/Fonts/arial.ttf"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def lines(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def distance(a, b):
    return hypot(a["x"]-b["x"], a["y"]-b["y"])


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def candidates_for(points, original):
    """Keep exact source points in the ledger, cluster the display only."""
    clusters = []
    for point in ([original] if original else []) + sorted(
            points, key=lambda row: (-row["conf"], row["input_frame"], row["channel"], row["component_id"])):
        match = next((cluster for cluster in clusters if distance(point, cluster["point"]) <= 3), None)
        if match is not None:
            match["members"].append(point)
        else:
            clusters.append(dict(point=point, members=[point]))
    clusters.sort(key=lambda cluster: (cluster["point"]["x"], cluster["point"]["y"]))
    for index, cluster in enumerate(clusters, 1):
        cluster["id"] = str(index)
    return clusters


def crop(src, point, radius, scale):
    x, y = round(point["x"]), round(point["y"])
    chip = src.crop((x-radius, y-radius, x+radius, y+radius))
    return chip.resize((2*radius*scale, 2*radius*scale), Image.Resampling.NEAREST)


def render_page(out, run, review_id, panels, decoded, page):
    # Split tall sheets so the ball remains visible at the native review scale.
    scale, side, gap = 3, 64*3, 5
    columns = max(len(row["clusters"]) for row in panels)
    width = 96 + min(7, columns) * (side + gap)
    height = 40 + sum(((len(row["clusters"])+6)//7)*(side+28) for row in panels)
    canvas = Image.new("RGB", (width, height), "#f5f7fb")
    draw = ImageDraw.Draw(canvas)
    title = ImageFont.truetype(FONT, 20)
    small = ImageFont.truetype(FONT, 15)
    draw.text((12, 8), f"{review_id}  |  Component evidence {page}", fill="black", font=title)
    top = 40
    for row in panels:
        src = Image.open(run/decoded[review_id, row["frame_id"]]["path"]).convert("RGB")
        draw.text((6, top+14), f"P{row['panel']:02d}\n{row['relative_seconds']:+.3f}s", fill="black", font=small)
        for i, cluster in enumerate(row["clusters"]):
            x = 96 + (i % 7)*(side+gap)
            y = top + (i // 7)*(side+28)
            p = cluster["point"]
            canvas.paste(crop(src, p, 32, scale), (x, y+22))
            draw.text((x+3, y+2), f"P{row['panel']:02d}:{cluster['id']}", fill="black", font=small)
            # Corner marks leave the actual ball pixels unobscured.
            center_x, center_y = x+side//2, y+22+side//2
            for sign_x in (-1, 1):
                for sign_y in (-1, 1):
                    xx, yy = center_x+sign_x*13, center_y+sign_y*13
                    draw.line((xx, yy, xx+sign_x*8, yy), fill="#42eae4", width=2)
                    draw.line((xx, yy, xx, yy+sign_y*8), fill="#42eae4", width=2)
        top += ((len(row["clusters"])+6)//7)*(side+28)
    canvas.save(out/f"{review_id}_options_{page:02d}.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    run = args.run
    plan = read(run/"secret/render_plan.json")
    seal = read(run/"secret/input_seal.json")
    decoded = {(r["review_id"], r["frame_id"]): r for r in read(run/"secret/decode_receipt.json")["frames"]}
    expected = read(PROBE/"analysis/ball_channels_result_v001.json")["input_sha256"][CACHE.name]
    assert hashlib.sha256(CACHE.read_bytes()).hexdigest() == expected
    wanted = {(item["clip_id"], fid): pts for item in plan
              for fid, pts in zip(item["frame_ids"], item["pts_seconds"])}
    components = defaultdict(list)
    for window in lines(CACHE):
        vid = window["video_id"]
        for channel in window["channels"]:
            key = vid, channel["native_frame"]
            if channel["is_padding"] or key not in wanted:
                continue
            assert abs(channel["native_pts_seconds"] - wanted[key]) < 1e-8
            for p in channel["components"]:
                components[key].append(dict(p, origin="component",
                                            channel=channel["channel"], input_frame=window["input_frame"]))
    originals = {}
    obs = Path(seal["inputs"]["observations"]["path"])
    for row in lines(obs):
        key = row["video_id"], row["native_frame"]
        if key in wanted and not row["center_is_padding"]:
            assert abs(row["native_pts_seconds"] - wanted[key]) < 1e-8
            originals[key] = dict(row["detection"], origin="original") if row["detection"] else None
    evidence = {}
    report = []
    for item in plan:
        review_id = item["review_id"]
        panels = []
        for i, (fid, rel) in enumerate(zip(item["frame_ids"], item["relative_seconds"]), 1):
            key = item["clip_id"], fid
            clusters = candidates_for(components[key], originals.get(key))
            panels.append(dict(panel=i, frame_id=fid, relative_seconds=rel,
                               original_row_present=key in originals, clusters=clusters))
        # Review all clearly distinct alternatives or a saved point on a
        # missing/low-confidence frame. Near-identical points stay in the ledger.
        display = [row for row in panels if len(row["clusters"]) > 1 or (
            row["clusters"] and all(p["origin"] != "original" or p["conf"] < .75
                                    for p in row["clusters"][0]["members"]))]
        evidence[review_id] = dict(video_id=item["clip_id"], panels=panels)
        out = run/"component_review"/review_id
        out.mkdir(parents=True, exist_ok=False)
        for page, index in enumerate(range(0, len(display), 5), 1):
            render_page(out, run, review_id, display[index:index+5], decoded, page)
        report.append(dict(review_id=review_id, displayed_panels=[r["panel"] for r in display]))
    dump(run/"secret/component_ledger.json", evidence)
    dump(run/"component_review/index.json", report)
    print(json.dumps(dict(cases=len(report), cases_with_options=sum(bool(r["displayed_panels"]) for r in report),
                          displayed_panels=sum(len(r["displayed_panels"]) for r in report),
                          cache_sha256=expected)))


if __name__ == "__main__":
    main()
