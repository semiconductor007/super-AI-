"""Explain fixed selector output changes from sealed 121 results only."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

EXP = Path(__file__).resolve().parents[1]
RUN = EXP / 'runs/replay_v001'


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    input_names = ['nomination_receipts.json', 'CHANNEL_TABLE/predictions_by_video.json',
                   'TOLERANCE_LOCATION/predictions_by_video.json', 'strict_differences.json']
    inputs = {name:read(RUN / name) for name in input_names}
    control = {r['video_id']:{e['frame_id']:e for e in r['events']}
               for r in inputs[input_names[1]]}
    candidate = {r['video_id']:{e['frame_id']:e for e in r['events']}
                 for r in inputs[input_names[2]]}
    new_fp = {(p['clip_id'], p['frame_id']) for p in inputs['strict_differences.json']['new_fp_predictions']}
    if set(control) != set(candidate) or len(control) != 121:
        raise ValueError('Expected the sealed 121 prediction pair')
    split_rows = []
    for video in inputs['nomination_receipts.json']:
        vid = video['video_id']
        groups = defaultdict(set)
        for change in video['changes']:
            groups[change['original_frame']].add(change['chosen_frame'])
        for original, choices in groups.items():
            if len(choices) < 2:
                continue
            both = choices <= candidate[vid].keys()
            split_rows.append(dict(video_id=vid, original_frame=original, new_choices=sorted(choices),
                original_was_final_output=original in control[vid], both_choices_are_final=both,
                final_separation_seconds=(candidate[vid][max(choices)]['pts_seconds']-
                    candidate[vid][min(choices)]['pts_seconds']) if both else None,
                newly_false_positive_choices=[f for f in sorted(choices) if (vid, f) in new_fp]))
    output_fp = {(r['video_id'], f) for r in split_rows if r['both_choices_are_final']
                 for f in r['newly_false_positive_choices']}
    report = dict(
        scope='Post-hoc mechanism description, no new predictions, fits, scoring, parameters or external data',
        source_sha256={name:sha(RUN/name) for name in input_names},
        code_sha256=sha(Path(__file__)),
        split_original_nomination_frames=len(split_rows),
        split_videos=len({r['video_id'] for r in split_rows}),
        split_frames_with_both_choices_final=sum(r['both_choices_are_final'] for r in split_rows),
        old_final_frames_with_both_choices_final=sum(r['original_was_final_output'] and r['both_choices_are_final']
                                                   for r in split_rows),
        distinct_added_fp_among_these_final_choices=len(output_fp),
        output_counts={stage:{key:sum(r[stage][key] for r in inputs['nomination_receipts.json'])
                              for key in ('before', 'after')}
                       for stage in ('window_output', 'union_output', 'final_output')},
        interpretation='Overlapping windows formerly choosing the same peak can now nominate its opposite neighbours. Some both survive the unchanged final separation rule. These counts document a decision interaction, not visual causes of every FP.',
        details=split_rows)
    output = EXP / 'analysis/nomination_split_v001.json'
    if output.exists():
        raise ValueError('Do not overwrite prior analysis')
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({k:v for k,v in report.items() if k not in ('details','source_sha256')},ensure_ascii=False))


if __name__ == '__main__':
    main()
