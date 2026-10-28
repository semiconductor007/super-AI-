"""Build a separate G2 from sealed G1; never edit the parent or official core."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile


G1_SHA = '88165a9c48a61890a80cc503cba3db39d6d0ddc4598d6c63416eb439c8264248'
DELIVERY_SHA = '62e40485fbd1569aeeaf4387c834fcadbed386a1f891b8dc71f5809713a5cb75'
TIME_SOURCE = 'official_p1/project/participant/native_time.py'
ENTRY = 'participant.generalization_time_v001.solution:Solution'

SOLUTION = '''"""G2: native PTS for E03/E05 only; other clocks and all heads stay frozen."""
import json
import time

from ..generalization_geometry_v001.solution import Solution as GeometrySolution
from ..z_auto_v001.engine import scalar
from .native_time import NativeTime


class Solution(GeometrySolution):
    def _close_time_pipeline(self):
        pipeline = getattr(self, 'pipeline', None)
        if pipeline is not None:
            pipeline.close()

    def prepare(self, context):
        self.time2d_context = context
        super().prepare(context)
        context.info.update(generalization_time_version='v001',
            native_pts_consumers=['E03', 'E05'],
            other_clocks='unchanged legacy average-fps or frame policies',
            frozen_head_formulas_unchanged=True,
            frozen_head_input_values_may_change=True,
            g2_gpu_decoder_frame_mapping_verified=False)

    def reset(self, meta):
        try:
            super().reset(meta)
            self.time2d_clock = NativeTime(getattr(self, 'time2d_context', None), meta)
        except BaseException:
            self._close_time_pipeline()
            raise

    def process_frame(self, rgb, frame_meta):
        try:
            # Resolve INPUT fid here. E03 already maps previous_time to physical
            # fid-1, matching the original detector's middle temporal channel.
            # Lazy source indexing is inside official solution_sec timing.
            pts = self.time2d_clock.resolve(frame_meta)
            return super().process_frame(rgb, dict(frame_meta, pts=pts))
        except BaseException:
            # Index failures happen before the parent's existing cleanup scope.
            self._close_time_pipeline()
            raise

    def finish_video(self, meta):
        if self.finished:
            return []
        try:
            if len(self.time2d_clock.values) != meta.n_frames:
                raise ValueError('Native 2D clock input count differs from finish metadata')
            output = self.output
            try:
                self.output = None
                result = super().finish_video(meta)
            finally:
                self.output = output
            contract = dict(version='v001', **self.time2d_clock.receipt(),
                input_pts_origin_preserved=True,
                observation_alignment='previous input PTS belongs to physical fid-1',
                native_pts_consumers=['E03', 'E05'],
                legacy_clock_consumers=['B0 frame gap', 'E06 duration/sampling',
                    'Z', 'joint/plane/gap', 'contact heads', 'static revisit'],
                all_chain_clock_unified=False,
                head_formulas_weights_and_thresholds_unchanged=True,
                head_input_values_may_change=True,
                gpu_decoder_frame_mapping_verified=False)
            self.event_diagnostics['generalization_time_v001'] = contract
            self.runtime_metrics['g2_native_pts_index_sec'] = contract['pts_index_seconds']
            if self.trace_enabled:
                self.g1_trace['time_contract'] = contract
            if self.output is not None:
                writing_started = time.perf_counter()
                # Same optional participant diagnostics, never the official
                # predictions schema. Keep the inherited compact JSON format.
                (self.output / f'{meta.video_id}_events.json').write_text(
                    json.dumps(scalar(self.event_diagnostics), separators=(',', ':'))+'\\n',
                    encoding='utf8')
                if self.trace_enabled:
                    (self.output / f'{meta.video_id}_event_trace.json').write_text(
                        json.dumps(scalar(self.g1_trace), separators=(',', ':'))+'\\n',
                        encoding='utf8')
                self.runtime_metrics['g2_participant_diagnostic_write_sec'] = (
                    time.perf_counter()-writing_started)
                self.runtime_metrics['video_elapsed_before_performance_write_sec'] = (
                    time.perf_counter()-self.video_wall_started)
                (self.output / f'{meta.video_id}_performance.json').write_text(
                    json.dumps(self.runtime_metrics, indent=2)+'\\n', encoding='utf8')
            return result
        except BaseException:
            self._close_time_pipeline()
            raise
'''


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n', encoding='utf8', newline='\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--workspace', type=Path, required=True)
    a = p.parse_args()
    workspace = a.workspace.resolve()
    exp = workspace/'experiments/20261026_pipeline_generalization_refactor'
    protocol = exp/'analysis/g2_protocol_v001.json'
    assert protocol.is_file(), 'Freeze the finite protocol before creating G2'
    manifest = exp/'runtime_manifest_g1.json'
    assert sha(manifest) == G1_SHA
    parent = exp/'versions/v001/participant'
    target = exp/'versions/v002/participant'
    if target.parent.exists():
        raise SystemExit('G2 version directory exists; refusing to overwrite')
    rows = json.loads(manifest.read_text(encoding='utf8'))['files']
    assert len(rows) == 162
    for row in rows:
        assert sha(parent/row['path']) == row['sha256'], row['path']
    delivery = workspace/'20261027_共同研发起点_v002/01_代码与原始结果.zip'
    assert sha(delivery) == DELIVERY_SHA
    with zipfile.ZipFile(delivery) as z:
        package = json.loads(z.read('shared_start_v002/PACKAGE_MANIFEST.json'))
        native_time = z.read('shared_start_v002/'+TIME_SOURCE)
        source = next(r for r in package['files'] if r['path'] == TIME_SOURCE)
        assert hashlib.sha256(native_time).hexdigest() == source['sha256']
    for row in rows:
        dst = target/row['path']
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(parent/row['path'], dst)
    runtime = target/'pingpang/participant/generalization_time_v001'
    runtime.mkdir()
    (runtime/'__init__.py').write_text('"""Explicit native-PTS 2D experiment entry."""\n', encoding='utf8', newline='\n')
    (runtime/'native_time.py').write_bytes(native_time)
    (runtime/'solution.py').write_text(SOLUTION, encoding='utf8', newline='\n')
    shim = target/'basketball/participant/generalization_time_v001'
    shim.mkdir()
    (shim/'__init__.py').write_text('"""Basketball keeps the official reference implementation."""\n', encoding='utf8', newline='\n')
    (shim/'solution.py').write_text('from participant.solution import Solution\n', encoding='utf8', newline='\n')
    save(target.parent/'parent_manifest.json', dict(parent_manifest_sha256=G1_SHA,
        parent_files=rows, copied_assets=len(rows), added_runtime_files=5,
        entry=ENTRY, protocol_sha256=sha(protocol),
        reused_native_time=dict(archive_sha256=DELIVERY_SHA, member=TIME_SOURCE,
            sha256=source['sha256'], copied_byte_identically=True)))
    print(json.dumps(dict(parent_assets=len(rows), added_runtime_files=5,
        entry=ENTRY, target=str(target), parent_sources_modified=0)))


if __name__ == '__main__':
    main()
