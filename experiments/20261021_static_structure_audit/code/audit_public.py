"""One frozen DS arm, public-only audit; no parameter selection or internal data reads."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parents[1] / 'analysis'
OUT.mkdir(exist_ok=True)
SRC = ROOT / 'deepseek_audit/experiments/20261021_45degree_weakness'
DATA = SRC / 'data/runs/full_v001/threeclass'
PUB = ROOT / 'participant/pingpang/public_data'
SCORER = ROOT / 'experiments/20261021_threeclass_candidate/received/code/frozen_scorer.py'
spec = importlib.util.spec_from_file_location('frozen_scorer', SCORER)
fs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fs)
source = SRC / 'code/a6_cluster_core.py'
tree = ast.parse(source.read_text(encoding='utf-8-sig'))
function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'structure_points')
namespace = {'np': np}
exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), namespace)
ds_clusters = namespace['structure_points']

def read_jsonl(p):
    result = {}
    for line in p.read_text(encoding='utf-8-sig').splitlines():
        if line.strip():
            r = json.loads(line)
            result.setdefault(r['video_id'], []).append(r)
    return result

def components(P):
    unused = set(range(len(P)))
    result = []
    while unused:
        seed = min(unused)
        unused.remove(seed)
        stack, group = [seed], []
        while stack:
            j = stack.pop()
            group.append(j)
            near = [k for k in unused if np.linalg.norm(P[k] - P[j]) <= 3.0]
            for k in near:
                unused.remove(k)
                stack.append(k)
        if len(group) >= 5:
            result.append(sorted(group))
    return result

def score_all(events, manifest, gt):
    counts = {}
    for v in manifest:
        s = fs.score_events(events.get(v['video_id'], []), gt.get(v['video_id'], []))
        q = counts.setdefault(v['angle'], [0, 0, 0])
        for i, key in enumerate(('tp', 'fp', 'fn')):
            q[i] += s[key]
    return {'accuracy_points': sum(25*2*t/(2*t+f+n) for t,f,n in counts.values()), 'angle_tp_fp_fn': counts}

manifest = json.loads((PUB / 'manifest.json').read_text(encoding='utf-8-sig'))['videos']
gt = read_jsonl(PUB / 'gt_public.jsonl')
preds = read_jsonl(DATA / 'predictions.jsonl')
identity_paths = [SCORER, source, PUB/'manifest.json', PUB/'gt_public.jsonl', DATA/'predictions.jsonl']
report = {'scope': 'public 15 videos only; DS fixed conf=.75, linkage=3, K=5, event_radius=20; no sweep',
          'clusters': [], 'deleted_events': [], 'baseline': score_all(preds, manifest, gt)}
kept = {}
for v in manifest:
    vid = v['video_id']
    dp = DATA / f'diagnostics/{vid}_events.json'
    identity_paths.append(dp)
    d = json.loads(dp.read_text(encoding='utf-8-sig'))
    rows = [r for r in d['raw_detections'] if not r['center_is_padding'] and r['detection'] and r['detection']['conf'] >= .75]
    P = np.array([[r['detection']['x'],r['detection']['y']] for r in rows]).reshape(-1,2)
    sp = ds_clusters(P,3.0,5)
    groups = components(P)
    assert len(groups)==len(sp)
    for index, indices in enumerate(groups):
        pts = P[indices]
        center = pts.mean(0)
        assert np.allclose(center, sp[index], rtol=0, atol=1e-9)
        frames = sorted({int(rows[i]['observed_frame_id']) for i in indices})
        runs = []
        for frame in frames:
            if runs and frame == runs[-1][-1]+1:
                runs[-1].append(frame)
            else:
                runs.append([frame])
        report['clusters'].append({'video_id':vid, 'centroid':center.tolist(), 'members':len(indices),
          'frames':frames,'consecutive_runs':[[a[0],a[-1]] for a in runs], 'longest_run':max(map(len,runs)),
          'diameter_px':float(np.linalg.norm(pts[:,None]-pts[None,:],axis=2).max()),
          'max_radius_px':float(np.linalg.norm(pts-center,axis=1).max())})
    result = fs.score_events(preds.get(vid,[]),gt.get(vid,[]))
    labels = {m['prediction_line']:'TP' for m in result['matches']}
    labels.update({i:'FP' for i in result['fp_prediction_lines']})
    labels.update({i:'ignored' for i in result['ignored_prediction_lines']})
    kept[vid]=[]
    for i,p in enumerate(preds.get(vid,[]),1):
        distance = float(np.linalg.norm(sp - [p['x'],p['y']],axis=1).min()) if len(sp) else None
        if distance is not None and distance<=20:
            report['deleted_events'].append({'video_id':vid, 'frame':p['frame_id'], 'x':p['x'],'y':p['y'],
              'original_label':labels[i],'distance_to_centroid':distance})
        else:
            kept[vid].append(p)
report['ds_replay'] = score_all(kept,manifest,gt)
P = np.column_stack([np.arange(25)*2.0,np.zeros(25)])
sp=ds_clusters(P,3.0,5)
report['synthetic_counterexample']={'moving_path_points':P.tolist(),'centroids':sp.tolist(),
 'diameter_px':48, 'true_event_at_middle_would_be_deleted':bool(np.linalg.norm(sp-[24,0],axis=1).min()<=20),
 'meaning':'Every frame moves 2px; single linkage still declares the moving track static. A structural counterexample, not measured video prevalence.'}
report['input_sha256']={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in identity_paths}
(OUT/'public_audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8', newline='\n')
print(json.dumps({k:v for k,v in report.items() if k not in ('input_sha256','synthetic_counterexample')},ensure_ascii=False,indent=2))

if '--frames' in sys.argv:
    import cv2
    from PIL import Image, ImageDraw
    v=next(v for v in manifest if v['video_id']=='v000085')
    path=PUB/v['path']
    if not path.is_file():
        path=ROOT/'deepseek_audit/20261020_pingpang_idea_review/data/public_videos/public_data'/v['path']
    if not path.is_file():
        raise FileNotFoundError(path)
    (OUT/'visual_source.json').write_text(json.dumps({'path':str(path.relative_to(ROOT)),
      'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'frames':[0,73,85,103,105,138,165,169,182,192]},ensure_ascii=False,indent=2)+'\n',encoding='utf-8', newline='\n')
    cap=cv2.VideoCapture(str(path))
    selected=[0,73,85,103,105,138,165,169,182,192]
    sheet=Image.new('RGB',(960, len(selected)*220),'white')
    draw=ImageDraw.Draw(sheet)
    for row,f in enumerate(selected):
        cap.set(cv2.CAP_PROP_POS_FRAMES,f)
        ok,bgr=cap.read()
        if not ok: raise RuntimeError(f'Cannot decode frame {f}')
        im=Image.fromarray(cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB))
        preview=im.resize((384,216))
        sheet.paste(preview,(0,row*220))
        for col,(cx,cy) in enumerate([(876,579),(983,451)]):
            crop=im.crop((cx-48,cy-48,cx+48,cy+48)).resize((192,192))
            cd=ImageDraw.Draw(crop)
            cd.ellipse((92,92,100,100),outline='red',width=1)
            sheet.paste(crop,(400+col*220,row*220+22))
            draw.text((400+col*220,row*220+4),f'frame {f}, ({cx},{cy})',fill='black')
    cap.release()
    sheet.save(OUT/'v85_static_positions.jpg')
    print('Contact sheet:',OUT/'v85_static_positions.jpg')
