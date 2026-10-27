"""Restore only the teammate's preselected allowed15; retain original MP4 bytes."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

import cv2


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes((json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode('utf8'))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--team-intake', type=Path, required=True)
    a = p.parse_args()
    exp = a.workspace/'experiments/20261026_pipeline_generalization_refactor'
    verified = json.loads((exp/'analysis/source_verification.json').read_text())
    selection_path = a.team_intake/'linked_sources/frozen_selection.json'
    allowed_path = a.team_intake/'linked_sources/train88_camera_group_split.json'
    assert sha(selection_path) == verified['selected_training15_sha256']
    assert sha(allowed_path) == verified['allowed88_sha256']
    allowed = set(json.loads(allowed_path.read_text())['allowed_video_ids'])
    selected = json.loads(selection_path.read_text())['videos']
    protected = json.loads((a.workspace/'experiments/20261021_evaluation_freeze/protected_videos.json').read_text())
    forbidden = set(protected['original_development']+protected['original_confirmation'])
    assert len(selected) == 15 and {r['video_id'] for r in selected} <= allowed and not allowed & forbidden
    target = exp/'cache/native15'
    (target/'videos').mkdir(parents=True, exist_ok=True)
    manifest, mapping = [], []
    # List ZIP members freely, but open payloads only after allowed-ID checks.
    with zipfile.ZipFile(a.workspace/'pp_train_data.zip') as z:
        for r in selected:
            assert r['video_id'] in allowed and r['video_id'] not in forbidden
            dst = target/r['file']
            assert dst.parent == target/'videos'
            if not dst.exists():
                with z.open(r['source_member']) as source, dst.open('xb') as output:
                    shutil.copyfileobj(source,output)
            assert sha(dst) == r['source_sha256'], r['video_id']
            cap = cv2.VideoCapture(str(dst))
            assert cap.isOpened()
            fps, count = cap.get(cv2.CAP_PROP_FPS), cap.get(cv2.CAP_PROP_FRAME_COUNT)
            width, height = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
            cap.release()
            assert fps > 0 and count == r['native_frames']
            assert [width,height] == [r['native_width'],r['native_height']]
            manifest.append(dict(video_id=r['clip_id'],path=r['file'],angle='unknown',
                fps=int(round(fps)),width=int(width),height=int(height),n_frames=int(count)))
            mapping.append(dict(clip_id=r['clip_id'],source_video_id=r['video_id'],family=r['family'],
                path=r['file'],sha256=r['source_sha256'],bytes=dst.stat().st_size,
                native_width=int(width),native_height=int(height),native_frames=int(count),
                container_average_fps=fps,manifest_integer_fps=int(round(fps)),
                pts_seconds=r['native_times_sec']))
    save(target/'manifest.json',dict(videos=manifest))
    save(target/'source_map.json',dict(videos=mapping,labels_in_runtime_input=False,
        frame_clock_policy='integer manifest FPS is nearest integer of container average; no resampling'))
    # Evaluation metadata stays outside the runtime input directory.
    evaluation = exp/'cache/team_evaluation'
    evaluation.mkdir(parents=True,exist_ok=True)
    for source, name in [(a.team_intake/'current/evaluation/evaluate.py','evaluate.py'),
                         (a.team_intake/'current/evaluation/results/labels_frozen_for_evaluation.json','labels.json'),
                         (a.team_intake/'current/runtime/blind_index.json','blind_index.json'),
                         (selection_path,'frozen_selection.json')]:
        dst = evaluation/name
        if dst.exists():
            assert sha(dst) == sha(source)
        else:
            shutil.copyfile(source,dst)
    receipt = dict(schema='g1_native15_input.v1',scope='15 preselected videos from allowed88, not public15',
        clips=len(manifest),frames=sum(r['n_frames'] for r in manifest),
        video_bytes=sum(r['bytes'] for r in mapping),
        manifest_sha256=sha(target/'manifest.json'),source_map_sha256=sha(target/'source_map.json'),
        files=[{k:r[k] for k in ('clip_id','source_video_id','family','path','sha256','bytes','native_frames',
                                'container_average_fps','manifest_integer_fps')} for r in mapping],
        evaluation_files={r.name:sha(r) for r in sorted(evaluation.iterdir()) if r.is_file()},
        input_video_transcoding=False,frames_decoded_locally=False,model_execution=False,
        protected66_payloads_opened=False,public15_opened=False)
    save(exp/'analysis/native15_input_receipt.json',receipt)
    print(json.dumps({k:receipt[k] for k in ('clips','frames','video_bytes','input_video_transcoding')}))


if __name__ == '__main__':
    main()
