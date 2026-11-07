"""One PyAV owner prefetches target RGB while the caller runs unchanged models."""
import queue
import threading
import time

THREAD_TYPE = "FRAME"
THREAD_COUNT = 4
QUEUE_CAPACITY = 1


def candidate_frames(path, video, wanted, metrics):
    """Yield native frames in order; one pending target, never an entire video."""
    wanted = set(wanted)
    metrics.update(decode_thread_type=THREAD_TYPE, decode_thread_count_requested=THREAD_COUNT,
                   application_prefetch_frames=QUEUE_CAPACITY, application_rgb_frames_bound=3,
                   full_video_rgb_cache=False, producer_decode_seconds=0.,
                   producer_queue_wait_seconds=0., consumer_wait_seconds=0., join_seconds=0.,
                   decode_rgb_seconds_semantics="producer_work_seconds_not_wall",
                   producer_started=False, producer_joined=True)
    if not wanted:
        return
    if min(wanted) < 0 or max(wanted) >= video["frame_count"]:
        raise ValueError("Pose frame outside native video")
    pending = queue.Queue(maxsize=QUEUE_CAPACITY)
    cancel, done = threading.Event(), threading.Event()
    end = object()
    errors = []
    produced = dict(decoded_frames=0, decode_rgb_seconds=0., producer_queue_wait_seconds=0.)

    def send(item):
        tick = time.perf_counter()
        try:
            while not cancel.is_set():
                try:
                    pending.put(item, timeout=.05)
                    return True
                except queue.Full:
                    pass
            return False
        finally:
            produced["producer_queue_wait_seconds"] += time.perf_counter()-tick

    def produce():
        tick = time.perf_counter()
        try:
            import av
            seen = set()
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                stream.codec_context.thread_type = THREAD_TYPE
                stream.codec_context.thread_count = THREAD_COUNT
                for frame_id, frame in enumerate(container.decode(stream)):
                    if cancel.is_set():
                        break
                    produced["decoded_frames"] += 1
                    produced["decode_thread_count_effective"] = stream.codec_context.thread_count
                    if (frame_id >= video["frame_count"] or frame.pts is None or frame.time_base is None
                            or frame.is_corrupt or abs(float(frame.pts*frame.time_base)
                                - video["pts_seconds"][frame_id]) > 1e-9):
                        raise ValueError("Pose/native timestamp mismatch")
                    if (frame.width, frame.height) != (video["width"], video["height"]):
                        raise ValueError("Pose/native image dimensions differ")
                    if frame_id in wanted:
                        rgb = frame.to_ndarray(format="rgb24")
                        produced["decode_rgb_seconds"] += time.perf_counter()-tick
                        sent = send((frame_id, rgb))
                        tick = time.perf_counter()
                        del rgb
                        if not sent:
                            break
                        seen.add(frame_id)
                        if seen == wanted:
                            break
                if not cancel.is_set() and seen != wanted:
                    raise ValueError("Native input ended before a requested pose frame")
        except BaseException as error:
            errors.append(error)
        finally:
            produced["decode_rgb_seconds"] += time.perf_counter()-tick
            send(end)
            done.set()

    worker = threading.Thread(target=produce, name="pose-overlap-reader")
    worker.start()
    metrics.update(producer_started=True, producer_joined=False)
    try:
        while True:
            tick = time.perf_counter()
            try:
                item = pending.get(timeout=.05)
            except queue.Empty:
                metrics["consumer_wait_seconds"] += time.perf_counter()-tick
                if done.is_set():
                    break
                continue
            metrics["consumer_wait_seconds"] += time.perf_counter()-tick
            if item is end:
                break
            yield item
            del item
        if errors:
            raise errors[0]
    finally:
        cancel.set()
        tick = time.perf_counter()
        worker.join()
        metrics["join_seconds"] += time.perf_counter()-tick
        metrics.update(produced, producer_decode_seconds=produced["decode_rgb_seconds"],
                       producer_joined=not worker.is_alive())
