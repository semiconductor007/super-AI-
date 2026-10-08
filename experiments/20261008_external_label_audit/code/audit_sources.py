"""Read-only label coverage and fixed visual samples; no inference or score repair."""
import argparse
import hashlib
import json
import math
import zipfile
from collections import Counter
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
EXP = Path(__file__).resolve().parents[1]
ARMS = ('official_native', 'trained_with_ours', 'official_with_ours')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]


def native_images(path, frames):
    import av
    found = {}
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.thread_count = 4
        container.seek(int(Fraction(min(frames), 120) / stream.time_base), stream=stream)
        for frame in container.decode(stream):
            fid = round(Fraction(frame.pts) * frame.time_base * 120)
            if fid in frames:
                found[fid] = frame.to_image()
            if fid >= max(frames):
                break
    assert set(found) == set(frames), (path, frames, found.keys())
    return found


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='audit_v1')
    args = parser.parse_args()
    out = EXP / 'runs' / args.run
    out.mkdir(parents=True, exist_ok=False)
    from PIL import Image, ImageDraw
    foundation = ROOT / 'experiments/20261008_detector_foundation/runs/full_v2'
    predictions = {arm: read_jsonl(foundation / (arm + '_external') / 'predictions.jsonl') for arm in ARMS}
    comparison = json.loads((foundation / 'comparison.json').read_text(encoding='utf-8'))
    rows, samples = [], []
    for test in (1, 3, 4, 5, 6, 7):
        data = ROOT / f'datasets/openttgames/test_{test}'
        markup = data / f'test_{test}.zip'
        with zipfile.ZipFile(markup) as archive:
            events = json.loads(archive.read('events_markup.json'))
            ball = json.loads(archive.read('ball_markup.json'))
        event_frames = sorted(map(int, events))
        ball_frames = set(map(int, ball))
        longest = max(zip(event_frames, event_frames[1:]), key=lambda pair: pair[1]-pair[0])
        # Native ball labels are only available near supplied event examples.
        groups = []
        for frame in sorted(ball_frames):
            if not groups or frame > groups[-1][-1]+1:
                groups.append([frame])
            else:
                groups[-1].append(frame)
        video_id = f'opentt_test{test}_25fps'
        mapping = json.loads((data/'prepared25_batch_v1/frame_map.json').read_text(encoding='utf-8'))
        gt = read_jsonl(data/'prepared25_batch_v1/landings.jsonl')
        lineage = json.loads((data/'prepared25_batch_v1/gt_lineage.json').read_text(encoding='utf-8'))
        bounces = sorted(int(frame) for frame,label in events.items() if label == 'bounce')
        assert [g['native_frame_id'] for g in lineage] == bounces
        for record, g in zip(lineage, gt):
            native = record['native_frame_id']
            expected = math.floor(Fraction(native*25,120)+Fraction(1,2))
            assert g['frame_id'] == expected
            if g['valid']:
                assert (g['x'],g['y']) == (ball[str(native)]['x'],ball[str(native)]['y'])
        counts = {}
        for arm in ARMS:
            pred = [p for p in predictions[arm] if p['video_id'] == video_id]
            scored = next(r for r in comparison['arms'][arm]['external']['by_video'] if r['video_id']==video_id)
            fp_lines = set(scored['primary_known_coordinate_gt']['fp_prediction_lines'])
            # _line is global within the output JSONL, not per video.
            pred_with_lines = [(line,p) for line,p in enumerate(predictions[arm],1) if p['video_id']==video_id]
            assert len(pred_with_lines)==len(pred)
            fp = [(line,p) for line,p in pred_with_lines if line in fp_lines]
            assert len(fp)==scored['primary_known_coordinate_gt']['fp']
            far = [(line,p) for line,p in fp if min(abs(p['frame_id']/25-f/120) for f in event_frames)>1]
            counts[arm] = dict(predictions=len(pred),unmatched=len(fp),
                unmatched_more_than_1sec_from_any_supplied_event=len(far),
                unmatched_inside_longest_label_gap=sum(longest[0]/120+1 < p['frame_id']/25 < longest[1]/120-1 for _,p in fp),
                unmatched_far_lines=[line for line,p in far])
        rows.append(dict(test_id=test,video_id=video_id,event_counts=dict(Counter(events.values())),
            duration_sec=len(mapping)/25,ball_labelled_frames=len(ball_frames),native_frames=len(mapping)*120//25,
            ball_coverage_fraction=len(ball_frames)/(len(mapping)*120/25),
            labelled_ball_runs=[[group[0],group[-1]] for group in groups],
            longest_no_event_label_gap_native=list(longest),
            longest_no_event_label_gap_seconds=[f/120 for f in longest],counts=counts,
            mapping_and_native_coordinates_checked=True,markup_sha256=sha(markup)))
        # Fixed selection: test1/test4 largest gaps, four equally spaced prediction ranks.
        # Selected to look for counterexamples to completeness, not estimate an error rate.
        if test not in (1,4):
            continue
        eligible=[p for p in predictions['official_with_ours'] if p['video_id']==video_id
                  and longest[0]/120+1 < p['frame_id']/25 < longest[1]/120-1]
        for number,q in enumerate((0,.33,.67,1),1):
            pred=eligible[round((len(eligible)-1)*q)]
            fid=pred['frame_id'];native=mapping[fid]['source_frame_id']
            frame_ids=[native+delta for delta in (-16,-12,-8,-4,0,4,8,12,16)]
            images=native_images(data/f'test_{test}.mp4',frame_ids)
            x,y=round(pred['x']),round(pred['y'])
            sheet=Image.new('RGB',(1320,924),'white');draw=ImageDraw.Draw(sheet)
            draw.text((12,8),f'test{test} target frame{fid} time{fid/25:.2f}s predicted({x},{y}); no author event label in this gap',fill='black')
            for j,k in enumerate(frame_ids):
                ox=(j%3)*440;oy=40+(j//3)*294
                image=images[k].crop((x-220,y-130,x+220,y+130))
                sheet.paste(image,(ox,oy+24))
                draw.text((ox+10,oy+5),f'native frame{k} | {k/120:.4f}s | delta{k-native:+d}',fill='black')
            stem=f'test{test}_sample{number}_f{fid}'
            sheet.save(out/(stem+'_sequence.jpg'),quality=95)
            images[native].save(out/(stem+'_context.jpg'),quality=95)
            samples.append(dict(test_id=test,video_id=video_id,prediction=pred,native_center_frame=native,
                native_frames=frame_ids,sequence=str((out/(stem+'_sequence.jpg')).relative_to(ROOT)),
                context=str((out/(stem+'_context.jpg')).relative_to(ROOT)),
                no_author_event_labels_in_native_interval=list(longest),human_visual_adjudication='PENDING'))
    result=dict(meaning='Audit evidence, not corrected F1. Absence of source labels does not prove absence of a bounce.',
        original_scores_preserved=True,model_changes=False,GPU_runs=0,rows=rows,samples=samples,
        sample_selection='Largest no-event-label gaps in test1/test4, eligible hybrid predictions >1sec from gap edges, ranks0/33/67/100percent; not a random precision estimate.',
        helper_sha256=sha(Path(__file__)),comparison_sha256=sha(foundation/'comparison.json'))
    (out/'coverage_and_samples.json').write_bytes((json.dumps(result,ensure_ascii=False,indent=2)+'\n').encode('utf-8'))
    print(json.dumps(dict(samples=len(samples),counts={arm:sum(r['counts'][arm]['unmatched_more_than_1sec_from_any_supplied_event'] for r in rows) for arm in ARMS})))


if __name__=='__main__':
    main()
