"""Read-only annotation/archive audit. No model training, public-event GT, or GPU."""
import csv
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path, PurePosixPath
import zipfile

ARCHIVE = Path('/Users/zhanghengtao/Downloads/pp_train_data.zip')
OUT = Path(__file__).resolve().parent


def numeric(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def stats(values):
    values = sorted(values)
    if not values:
        return None
    return {'count': len(values), 'min': values[0], 'max': values[-1],
            'mean': sum(values) / len(values), 'median': values[len(values) // 2]}


def hash_stream(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b''):
        h.update(chunk)
    return h.hexdigest()


def main():
    schemas = {name: Counter() for name in ('top_level', 'frame', 'annotation')}
    nested_keys = Counter()
    def walk(value):
        if isinstance(value, dict):
            nested_keys.update(value.keys())
            for item in value.values(): walk(item)
        elif isinstance(value, list):
            for item in value: walk(item)
    anomalies, clips, fingerprints = [], [], []
    counts = Counter()
    label_boxes, label_entries, label_frames = Counter(), Counter(), Counter()
    frame_box_hist = defaultdict(Counter)
    label_widths, label_heights = defaultdict(list), defaultdict(list)
    groups = defaultdict(list)
    resolutions = Counter()
    all_ids = []
    with zipfile.ZipFile(ARCHIVE) as archive:
        names = archive.namelist()
        duplicate_archive_paths = [n for n, count in Counter(names).items() if count > 1]
        json_names = sorted(n for n in names if n.endswith('.json'))
        video_names = sorted(n for n in names if n.endswith('.mp4'))
        unmatched_video_paths = set(video_names)
        for name in json_names:
            doc = json.loads(archive.read(name))
            walk(doc)
            schemas['top_level'].update(doc.keys())
            vid = doc.get('video_id')
            all_ids.append(vid)
            group = PurePosixPath(name).parent.name
            groups[group].append(vid)
            w, h = doc.get('frame_width'), doc.get('frame_height')
            resolutions[f'{w}x{h}'] += 1
            frames = doc.get('frames', [])
            frame_ids = [f.get('frame_id') for f in frames]
            missing = sorted(set(range(doc['num_frames'])) - set(frame_ids))
            duplicates = {str(fid): n for fid, n in Counter(frame_ids).items() if n > 1}
            out_of_range = [fid for fid in frame_ids if not isinstance(fid, int) or not 0 <= fid < doc['num_frames']]
            if missing or duplicates or out_of_range or len(frames) != doc['num_frames']:
                anomalies.append({'video_id': vid, 'kind': 'frame_ids', 'missing': missing,
                                  'duplicates': duplicates, 'out_of_range': out_of_range,
                                  'rows': len(frames), 'declared': doc['num_frames']})
            video_path = 'pp_train_data/' + doc['video_path']
            if video_path not in names:
                anomalies.append({'video_id': vid, 'kind': 'missing_video', 'path': video_path})
            unmatched_video_paths.discard(video_path)
            clip_counts = Counter()
            for frame in frames:
                schemas['frame'].update(frame.keys())
                counts['frames'] += 1
                if not frame.get('annotations'):
                    counts['empty_annotations_frames'] += 1
                labels_here, boxes_here = Counter(), Counter()
                for ann in frame.get('annotations', []):
                    schemas['annotation'].update(ann.keys())
                    label = ann.get('label', '<missing>')
                    labels_here[label] += 1
                    label_entries[label] += 1
                    boxes = ann.get('bbox_xyxy', [])
                    if not isinstance(boxes, list):
                        anomalies.append({'video_id': vid, 'frame_id': frame['frame_id'], 'label': label, 'kind': 'bbox_container_type'})
                        continue
                    for box_index, box in enumerate(boxes):
                        record = {'video_id': vid, 'frame_id': frame['frame_id'], 'label': label, 'box_index': box_index, 'box': box}
                        boxes_here[label] += 1
                        label_boxes[label] += 1
                        if not isinstance(box, list) or len(box) != 4 or not all(numeric(n) for n in box):
                            anomalies.append({**record, 'kind': 'bbox_shape_or_nonfinite'})
                            continue
                        x1, y1, x2, y2 = box
                        label_widths[label].append(x2 - x1)
                        label_heights[label].append(y2 - y1)
                        if x2 <= x1 or y2 <= y1:
                            anomalies.append({**record, 'kind': 'bbox_nonpositive_area'})
                        if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                            anomalies.append({**record, 'kind': 'bbox_outside_declared_image'})
                        if not (0 <= (x1+x2)/2 < w and 0 <= (y1+y2)/2 < h):
                            anomalies.append({**record, 'kind': 'bbox_center_outside_declared_image'})
                for label in ('ball', 'table', 'player', 'referee'):
                    frame_box_hist[label][boxes_here[label]] += 1
                    if labels_here[label]: label_frames[label] += 1
                    if labels_here[label] > 1:
                        anomalies.append({'video_id': vid, 'frame_id': frame['frame_id'], 'label': label, 'kind': 'repeated_annotation_label'})
                nball = boxes_here['ball']
                if nball == 0: clip_counts['no_ball_frames'] += 1
                elif nball == 1: clip_counts['single_ball_frames'] += 1
                else: clip_counts['multiple_ball_frames'] += 1
            counts.update(clip_counts)
            clips.append({'video_id': vid, 'group_id': group, 'annotation_path': name,
                          'video_path': video_path, 'annotation_width': w, 'annotation_height': h,
                          'declared_frames': doc['num_frames'], 'annotation_rows': len(frames),
                          'frame_ids_sorted': frame_ids == sorted(frame_ids),
                          'frame_ids_complete_unique': not (missing or duplicates or out_of_range),
                          **dict(clip_counts)})
        for name in video_names:
            with archive.open(name) as stream:
                digest = hash_stream(stream)
            fingerprints.append({'zip_path': name, 'size': archive.getinfo(name).file_size, 'sha256': digest})
    groups_by_hash = defaultdict(list)
    for record in fingerprints: groups_by_hash[record['sha256']].append(record['zip_path'])
    counts.setdefault('multiple_ball_frames', 0)
    report = {
        'archive': str(ARCHIVE), 'archive_size': ARCHIVE.stat().st_size,
        'annotation_files': len(clips), 'video_files': len(fingerprints),
        'duplicate_archive_paths': duplicate_archive_paths,
        'duplicate_video_ids': {str(v): n for v,n in Counter(all_ids).items() if n > 1},
        'unreferenced_video_paths': sorted(unmatched_video_paths),
        'field_occurrences': {level: dict(counter) for level, counter in schemas.items()},
        'all_recursive_key_occurrences': dict(nested_keys),
        'annotation_label_entry_counts': dict(label_entries), 'annotation_box_counts': dict(label_boxes),
        'frames_with_label_entry': dict(label_frames),
        'per_frame_box_count_histograms': {k: dict(v) for k,v in frame_box_hist.items()},
        'bbox_width_stats': {k: stats(v) for k,v in label_widths.items()},
        'bbox_height_stats': {k: stats(v) for k,v in label_heights.items()},
        'declared_resolution_counts': dict(resolutions), 'totals': dict(counts),
        'groups': {g: {'n_clips': len(ids), 'video_ids': sorted(ids),
                       'n_frames': sum(c['annotation_rows'] for c in clips if c['group_id'] == g)}
                   for g,ids in sorted(groups.items())},
        'event_annotation_conclusion': 'All 154 files contain only video/frame metadata and bbox annotations with labels player/referee/table/ball. No explicit contact/bounce/landing event, visibility, occlusion, track ID, angle or blur annotation fields exist. Ball boxes are localization labels, not contact-event truth.',
        'anomaly_counts': dict(Counter(a['kind'] for a in anomalies)), 'anomalies': anomalies,
        'byte_identical_training_video_groups': [paths for paths in groups_by_hash.values() if len(paths) > 1],
        'clips': clips,
    }
    group_ids = sorted(groups)
    rank = sorted(group_ids, key=lambda g: hashlib.sha256(('20260929:' + g).encode()).hexdigest())
    val_groups = sorted(rank[:max(1, round(len(group_ids)*0.2))])
    train_groups = sorted(set(group_ids) - set(val_groups))
    split = {
        'status': 'PROPOSED ONLY; grouping provenance and cross-group source overlap need independent verification.',
        'method': 'Group directory is the minimum split unit. Sort groups by SHA256("20260929:"+group_id), hold out first round(20% of groups). No public labels or validation scores used.',
        'validation_groups': val_groups, 'training_groups': train_groups,
        'validation_video_ids': sorted(c['video_id'] for c in clips if c['group_id'] in val_groups),
        'training_video_ids': sorted(c['video_id'] for c in clips if c['group_id'] in train_groups),
        'validation_frames': sum(c['annotation_rows'] for c in clips if c['group_id'] in val_groups),
        'training_frames': sum(c['annotation_rows'] for c in clips if c['group_id'] in train_groups),
        'limitation': 'Numeric group names are not documented match IDs. Holding a whole group prevents within-group adjacent-rally leakage, but cannot guarantee separate groups are from different matches or nonoverlapping source broadcasts.',
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT/'annotation_audit.json').write_text(json.dumps(report, ensure_ascii=False, indent=2))
    (OUT/'training_video_sha256.json').write_text(json.dumps(fingerprints, ensure_ascii=False, indent=2))
    (OUT/'proposed_group_split.json').write_text(json.dumps(split, ensure_ascii=False, indent=2))
    fields = ['video_id','group_id','annotation_width','annotation_height','declared_frames','annotation_rows',
              'no_ball_frames','single_ball_frames','multiple_ball_frames','frame_ids_sorted','frame_ids_complete_unique','video_path']
    with (OUT/'clips.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(clips)
    print(json.dumps({k:report[k] for k in ('annotation_files','video_files','field_occurrences','annotation_label_entry_counts',
                      'annotation_box_counts','per_frame_box_count_histograms','declared_resolution_counts','totals','anomaly_counts')}, ensure_ascii=False,indent=2))
    print(json.dumps({'n_groups':len(groups),'proposed_validation_groups':val_groups,
                      'training_frames':split['training_frames'],'validation_frames':split['validation_frames']},ensure_ascii=False))


if __name__ == '__main__': main()
