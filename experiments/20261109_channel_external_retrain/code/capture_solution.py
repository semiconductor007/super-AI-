"""Capture the frozen CHANNEL input at EOF through the unchanged official runner."""
import json
from pathlib import Path

from .channel_adaptation_v001.solution import Solution as ChannelSolution
from .event_expert_fusion_v001.solution import media_sha256


class Solution(ChannelSolution):
    def finish_video(self, video_meta):
        try:
            candidates = self.finish_capture(video_meta)
            path = Path(self.context.input_dir) / video_meta.path
            video = dict(clip_id=video_meta.video_id, width=video_meta.width,
                         height=video_meta.height, frame_count=video_meta.n_frames,
                         media_sha256=media_sha256(path),
                         pts_seconds=[self.native_pts[i] for i in range(video_meta.n_frames)])
            capture = dict(video=video, observations=self.observations, candidates=candidates,
                           channels=self.channel_detector.native_records(video))
            folder = Path(self.context.output_dir) / "captures"
            folder.mkdir(exist_ok=True)
            path = folder / (video_meta.video_id + ".json")
            if path.exists():
                raise FileExistsError(path)
            staged = path.with_suffix(".json.partial")
            with staged.open("x", encoding="utf-8") as stream:
                json.dump(capture, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                stream.write("\n")
            staged.rename(path)
            return []
        finally:
            self.observations.clear()
            self.qualifying_candidates.clear()
            self.parent_events.clear()
            self.channel_detector.rows.clear()
            self.channel_detector.last_heat = None
