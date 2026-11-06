"""Same spatial decisions with bounded CPU conversion and lighter diagnostics."""
from ..event_expert_fusion_v001.solution import Solution as ParentSolution
from ..reference_native_evidence_v001.evidence import extract_video


def decoded_frames(path, *, codec_threads=2, reformat_threads=1):
    """Keep CPU RGB24/native PTS; reuse one swscale context for this video.

    Codec threading and RGB conversion threading are separate controls. This
    fixed candidate needs PyAV's explicit reformatter threads API; an absent
    API is a concrete error, never an implicit alternative conversion path.
    """
    import av
    converter = av.video.reformatter.VideoReformatter()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = codec_threads
        stream.codec_context.thread_type = "AUTO"
        for frame_id, frame in enumerate(container.decode(stream)):
            if frame.pts is None or frame.time_base is None or frame.is_corrupt:
                raise ValueError("Missing timestamp or corrupt native RGB frame")
            rgb = converter.reformat(frame, format="rgb24", threads=reformat_threads).to_ndarray()
            yield dict(frame_id=frame_id, pts_seconds=float(frame.pts * frame.time_base), rgb=rgb)


class Solution(ParentSolution):
    """Preserve original capture, weights, spatial evidence and event selection."""
    def _extract_spatial_evidence(self, video, observations, centers, path):
        frames = decoded_frames(path, codec_threads=2, reformat_threads=1)
        try:
            result = extract_video(meta=dict(video_id=video["clip_id"],
                **{k: video[k] for k in ("width", "height", "frame_count", "media_sha256")}),
                native_pts=video["pts_seconds"], observations=observations, candidates=centers,
                frames=frames, models=self.spatial_models, reference_policy="repair",
                pixel_audit=False, validate_json=False, registration_workers=2)
            result["resource_policy"].update(cpu_rgb_codec_threads=2,
                cpu_rgb_codec_thread_type="AUTO", cpu_rgb_reformat_threads=1,
                reformatter_scope="one per video", image_source="original input PyAV CPU RGB24")
            return result
        finally:
            frames.close()
