"""Reuse locked blind observations and render small native ball point evidence."""
import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
OLD = EXP.parent / "20261109_trajectory_attribution" / "runs"
SAMPLE = OLD / "sample_v001"
FONT = "C:/Windows/Fonts/arial.ttf"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def render(out, case, panels, decoded, original):
    # The larger patch is unmarked; the inset locates the original ch1 point.
    width, height = 256, 294
    image = Image.new("RGB", (3 * width, 42 + ceil(len(panels) / 3) * height), "white")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype(FONT, 18)
    small = ImageFont.truetype(FONT, 15)
    draw.text((8, 9), f"{case['review_id']}  |  Raw frames and original ball observation", font=font, fill="black")
    near = {frame: row for frame, row in original.items() if row is not None}
    for index, (panel, fid) in enumerate(panels):
        photo = Image.open(SAMPLE / decoded[case["review_id"], fid]["path"]).convert("RGB")
        detection = original.get(fid)
        center = detection or (near[min(near, key=lambda f: abs(f-fid))] if near else
                               dict(x=photo.width/2, y=photo.height/2))
        x, y = round(center["x"]), round(center["y"])
        left, top = width*(index % 3), 42+height*(index//3)
        mark = " [focus]" if fid == case["dense_best_frame"] else ""
        draw.text((left+8, top+3), f"P{panel:02d}{mark}", font=font, fill="black")
        src = photo.crop((x-120, y-68, x+120, y+68))
        image.paste(src, (left+8, top+27))
        chip = photo.crop((x-20, y-20, x+20, y+20)).resize((120, 120), Image.Resampling.NEAREST)
        image.paste(chip, (left+66, top+167))
        if detection:
            cx, cy = left+126, top+227
            for sx in (-1, 1):
                for sy in (-1, 1):
                    a, b = cx+sx*9, cy+sy*9
                    draw.line((a, b, a+sx*8, b), fill="#05ffee", width=2)
                    draw.line((a, b, a, b+sy*8), fill="#05ffee", width=2)
        else:
            draw.text((left+7, top+168), "Missing", font=small, fill="black")
    image.save(out / (case["review_id"]+".png"))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    sample = {item["review_id"]: item for item in read(SAMPLE/"secret/sample48.json")}
    plan = {item["review_id"]: item for item in read(SAMPLE/"secret/render_plan.json")}
    decoded = {(row["review_id"], row["frame_id"]): row for row in
               read(SAMPLE/"secret/decode_receipt.json")["frames"]}
    ledger = read(SAMPLE/"secret/component_ledger.json")
    paired = read(OLD/"replay_visual_v001/paired_attribution.json")
    baseline = {r["review_id"]: r for r in paired["baseline"]}
    recovered = {r["review_id"] for r in paired["variants"] if r["recovered"]}
    reviews = [row for g in range(1, 4) for row in read(SAMPLE/f"reviews/group{g}_visual.json")]
    cases = []
    for row in reviews:
        key = row["review_id"]
        source = sample[key]
        if source["category"] != "fn" or row["event"] != "table_contact" or not row["event_panels"]:
            continue
        frames = plan[key]["frame_ids"]
        visible = [frames[n-1] for n in row["event_panels"]]
        lo, hi = baseline[key]["interval"]
        if min(visible) > hi or max(visible) < lo:
            continue
        trace = baseline[key]["trace"]
        matching_nearby = [f for f in trace["nearby_final_frames"]
                           if f in (lo-1, hi+1) and min(visible) <= f <= max(visible)]
        if key in recovered:
            category = "previously_restored"
        elif trace["dense_best"] is None:
            category = "no_candidate"
        elif matching_nearby:
            category = "adjacent_and_in_visual_interval"
        else:
            category = "unexplained_no_visual_match"
        best = trace["dense_best"]
        case = dict(review_id=key, video_id=source["clip_id"], source=source["source"],
                    reference_interval=[lo, hi], visual_interval=[min(visible), max(visible)],
                    adjacent_final_frames=matching_nearby, category=category,
                    dense_best_frame=best[0] if best else None)
        cases.append(case)
        if category in ("previously_restored", "no_candidate"):
            continue
        target = case["dense_best_frame"]
        original = {}
        for panel in ledger[key]["panels"]:
            original[panel["frame_id"]] = next((p for c in panel["clusters"] for p in c["members"]
                                                if p["origin"] == "original"), None)
        panels = [(index, fid) for index, fid in enumerate(frames, 1) if target-2 <= fid <= target+2]
        case["rendered_panel_frames"] = panels
        render(out, case, panels, decoded, original)
    counts = Counter(r["category"] for r in cases)
    assert len(cases) == 11 and sum(c["dense_best_frame"] is not None and
                                  c["category"] != "previously_restored" for c in cases) == 8
    write(out/"case_index.json", dict(counts=counts, cases=cases))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
