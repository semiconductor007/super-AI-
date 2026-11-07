"""Native sequential target RGB with a fixed four-thread FRAME decoder."""
import time

THREAD_TYPE = "FRAME"
THREAD_COUNT = 4


def candidate_frames(path, video, wanted, metrics):
    """Keep native order/PTS and one yielded RGB; no application prefetch queue."""
    import av
    wanted = set(wanted)
    if not wanted:
        return
    if min(wanted) < 0 or max(wanted) >= video["frame_count"]:
        raise ValueError("Pose frame outside native video")
    seen = set()
    tick = time.perf_counter()
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_type = THREAD_TYPE
        stream.codec_context.thread_count = THREAD_COUNT
        metrics.update(decode_thread_type=THREAD_TYPE, decode_thread_count_requested=THREAD_COUNT,
                       application_prefetch_frames=0, full_video_rgb_cache=False)
        for frame_id, frame in enumerate(container.decode(stream)):
            metrics["decoded_frames"] += 1
            metrics["decode_thread_count_effective"] = stream.codec_context.thread_count
            if (frame_id >= video["frame_count"] or frame.pts is None or frame.time_base is None
                    or frame.is_corrupt or abs(float(frame.pts * frame.time_base)
                        - video["pts_seconds"][frame_id]) > 1e-9):
                raise ValueError("Pose/native timestamp mismatch")
            if (frame.width, frame.height) != (video["width"], video["height"]):
                raise ValueError("Pose/native image dimensions differ")
            if frame_id in wanted:
                rgb = frame.to_ndarray(format="rgb24")
                metrics["decode_rgb_seconds"] += time.perf_counter() - tick
                seen.add(frame_id)
                yield frame_id, rgb
                del rgb
                tick = time.perf_counter()  # Exclude caller's pose and head work.
                if seen == wanted:
                    break
    metrics["decode_rgb_seconds"] += time.perf_counter() - tick
    if seen != wanted:
        raise ValueError("Native input ended before a requested pose frame")
