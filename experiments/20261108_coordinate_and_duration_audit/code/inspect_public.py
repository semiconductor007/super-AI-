"""Inspect fixed public predictions and original GT-frame images; no model run."""
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OUT = EXP / 'runs/inspection_v001'
SUMMARY = ROOT / 'experiments/20261108_branch_consolidation/runs/public_summary_v001'
MEDIA = ROOT / 'experiments/20261103_public15_baseline_prepare/cache/public15'
SCORER = ROOT / 'experiments/20261103_public15_baseline/code/frozen_scorer.py'
CASES = [('v000001', 23), ('v000075', 49), ('v000085', 65), ('v000094', 79), ('v000095', 95)]


def read(p):
    return json.loads(p.read_text(encoding='utf-8-sig'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    OUT.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('frozen_public_scorer', SCORER)
    scorer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(scorer)
    report = dict(started_utc=datetime.now(timezone.utc).isoformat(),
                  scope='Fixed public15 prediction diagnostic; no training, inference or protected33.',
                  method='Maximum valid-GT matching with +/-1 frame, then the same with 50px. No time-only FP/F1 is claimed.',
                  case_selection='One 0-degree reference and four largest minimum XY errors among time-eligible MASKED events.',
                  model_runs=0, training_runs=0, protected33_used=False,
                  input_sha256={str(SCORER.relative_to(ROOT)): sha(SCORER)}, arms={}, images=[])
    for arm in ['MASKED_TABLE_A', 'CHANNEL_TABLE_A']:
        source = SUMMARY / (arm + '_public_score.json')
        score = read(source)
        paths = {k: Path(v['path']) for k, v in score['inputs'].items()}
        for key, p in paths.items():
            assert sha(p) == score['inputs'][key]['sha256']
            report['input_sha256'][str(p.relative_to(ROOT))] = sha(p)
        report['input_sha256'][str(source.relative_to(ROOT))] = sha(source)
        meta = {v['video_id']: v for v in read(paths['manifest'])['videos']}
        gt = scorer.load_events(paths['ground_truth'], meta, ground_truth=True)
        pred = scorer.load_events(paths['predictions'], meta)
        totals = dict(time_only_tp=0, joint_tp=0)
        details = []
        for vid in meta:
            valid = [g for g in gt[vid] if g['valid']]
            adj = [[i for i, g in enumerate(valid) if abs(p['frame_id']-g['frame_id']) <= 1] for p in pred[vid]]
            totals['time_only_tp'] += len(scorer.maximum_matching(adj, len(valid)))
            totals['joint_tp'] += scorer.score_events(pred[vid], gt[vid])['tp']
            for g in valid:
                eligible = [p for p in pred[vid] if abs(p['frame_id']-g['frame_id']) <= 1]
                closest = min(eligible, key=lambda p: math.hypot(p['x']-g['x'], p['y']-g['y'])) if eligible else None
                details.append(dict(video_id=vid, gt=g, closest_time_eligible=closest,
                    distance_px=math.hypot(closest['x']-g['x'], closest['y']-g['y']) if closest else None))
        assert totals['joint_tp'] == score['aggregate_event_metrics']['tp']
        totals['xy_removed_valid_matches'] = totals['time_only_tp']-totals['joint_tp']
        report['arms'][arm] = dict(**totals, details=details)

    font = ImageFont.truetype('C:/Windows/Fonts/segoeui.ttf', 19)
    indexed = read(ROOT / 'experiments/20261103_public15_baseline_prepare/data/public15_native_index_v001.json')
    native = {v['video_id']: v for v in indexed['clips']}
    details = report['arms']['MASKED_TABLE_A']['details']
    for vid, center in CASES:
        row = next(r for r in details if r['video_id'] == vid and r['gt']['frame_id'] == center)
        g, p = row['gt'], row['closest_time_eligible']
        video = MEDIA / meta[vid]['path']
        assert sha(video) == native[vid]['media_sha256']
        cap = cv2.VideoCapture(str(video))
        frames = {}
        try:
            for f in range(center+3):
                ok, frame = cap.read()
                assert ok, (vid, f)
                if f >= center-2:
                    frames[f] = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        finally:
            cap.release()
        x0 = max(0, min(int(g['x'])-120, meta[vid]['width']-240))
        y0 = max(0, min(int(g['y'])-90, meta[vid]['height']-180))
        roi = (x0, y0, x0+240, y0+180)
        sheet = Image.new('RGB', (1000, 5*400+55), (245,245,245))
        draw = ImageDraw.Draw(sheet)
        draw.text((10,8), f'{vid} | raw pixels left; GT green cross right; prediction red on emitted frame only', font=font, fill='black')
        for i,(f, im) in enumerate(frames.items()):
            y = 55+i*400
            crop = im.crop(roi).resize((480,360), Image.Resampling.NEAREST)
            draw.text((10,y), f'frame {f}'+('  OFFICIAL GT FRAME' if f == center else ''), font=font, fill='black')
            sheet.paste(crop, (10,y+30))
            marked = crop.copy(); d = ImageDraw.Draw(marked)
            gx,gy = (g['x']-x0)*2,(g['y']-y0)*2
            d.line((gx-10,gy,gx+10,gy),fill=(0,255,0),width=2)
            d.line((gx,gy-10,gx,gy+10),fill=(0,255,0),width=2)
            if p and p['frame_id'] == f:
                px,py = (p['x']-x0)*2,(p['y']-y0)*2
                d.ellipse((px-10,py-10,px+10,py+10),outline=(255,0,0),width=2)
            sheet.paste(marked, (510,y+30))
            im.save(OUT/f'{vid}_{f}_original.png')
        target=OUT/f'{vid}_{center}_sheet.png'; sheet.save(target)
        report['images'].append(dict(video_id=vid,gt_frame=center,roi=roi,gt=g,prediction=p,
            source_sha256=sha(video),sheet=str(target.relative_to(ROOT)),sheet_sha256=sha(target),
            decoding='Sequential CPU decode from frame0; native frame index; display crops 2x nearest only.'))
    report['finished_utc']=datetime.now(timezone.utc).isoformat()
    (OUT/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({a:{k:v for k,v in r.items() if k!='details'} for a,r in report['arms'].items()}))


if __name__ == '__main__':
    main()
