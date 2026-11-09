"""Explicit candidate based on the frozen CHANNEL plus table chain."""
from pathlib import Path

from participant.event_expert_fusion_v001.solution import media_sha256
from participant.table_guard_v001.channel_solution import Solution as ChannelTable

from .runtime import Runtime


FRAME_MEMORY_LIMIT = 1536 * 1024 * 1024


class Solution(ChannelTable):
    def prepare(self, context):
        super().prepare(context)
        self.visual_frames = []
        checkpoint = Path(__file__).resolve().parents[1] / 'weights/channel_visual_shortlist_v001/model.pt'
        self.event_runtime = Runtime(self.event_runtime, self.visual_frames, checkpoint)
        context.info['channel_visual_shortlist'] = dict(
            model_sha256=media_sha256(checkpoint), frame_memory_limit_bytes=FRAME_MEMORY_LIMIT,
            visual_weight=0.5, retains_existing_decoder_rgb=True)

    def reset(self, video_meta):
        self.visual_frames.clear()
        self.retain_visual_frames = video_meta.width * video_meta.height * 3 * video_meta.n_frames <= FRAME_MEMORY_LIMIT
        super().reset(video_meta)

    def process_frame(self, frame_rgb, frame_meta):
        try:
            result = super().process_frame(frame_rgb, frame_meta)
            if self.retain_visual_frames:
                # Official decode yields a distinct RGB array for each frame.
                self.visual_frames.append(frame_rgb)
            return result
        except Exception:
            self.visual_frames.clear()
            raise

    def finish_video(self, video_meta):
        try:
            return super().finish_video(video_meta)
        finally:
            self.visual_frames.clear()
