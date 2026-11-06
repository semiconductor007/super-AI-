"""Dense/window 2D plus streaming native 3D, with one official RGB stream."""
import json
import os
from pathlib import Path
import time

from core.types import Landing
from ..dense_context_v001.union_solution import Solution as DenseUnionSolution
from ..event_expert_fusion_v001.solution import media_sha256
from .perception import StreamingEvidence
from .fusion import fuse_result


def native_observation(row):
    if row["native_frame"] is None or row["detection"] is None:
        return None
    d = row["detection"]
    return dict(frame_id=row["native_frame"], pts_seconds=row["native_pts_seconds"],
                x=d["x"], y=d["y"], conf=d["conf"])


class Solution(DenseUnionSolution):
    mode = "streaming_3d"

    def prepare(self, context):
        super().prepare(context)
        import cv2
        from .models import PublicModels
        weights = Path(__file__).resolve().parents[1] / "weights/public"
        self.spatial_models = PublicModels(table_weights=weights / "table_keypoints_b2.pt",
            lifting_weights=weights / "uplifting_ours.pt", device="cuda:0", batch_size=16)
        self.registration_workers = int(os.environ.get("STREAM3D_WORKERS", "16"))
        if not 1 <= self.registration_workers <= 16:
            raise ValueError("STREAM3D_WORKERS must be between 1 and 16")
        cv2.setNumThreads(1)
        self.spatial_stream = None
        parent_info = context.info.pop("dense_context_union")
        context.info[self.mode] = dict(parent_info, decision_mode=self.mode,
            table_model_loaded=True, lifting_model_loaded=True,
            public_models=self.spatial_models.receipt(),
            registration_workers=self.registration_workers, reference_policy="repair",
            spatial_rgb="Official RGB frame at its native index; shared with 2D",
            spatial_redecode=False, pts_index_decode="Unchanged parent native-time indexing",
            fusion="Selected 2D plus reliable independent 3D; final 80ms conflict selection",
            implementation_source="20261021 static z_auto streaming execution; native geometry adapter")

    def reset(self, video_meta):
        if getattr(self, "spatial_stream", None) is not None:
            self.spatial_stream.close()
        super().reset(video_meta)
        self.spatial_models.reset_video_counters()
        self.spatial_stream = None

    def _start_spatial(self):
        # The official entry has pts=None, so its unchanged parent has already
        # indexed the real file at input zero. Explicit-PTS callers also need
        # that complete clock for time windows; never extrapolate from FPS.
        if self.time_source.file_pts is None:
            self.time_source._index_actual_video()
        meta = self.video_meta
        identity = dict(video_id=meta.video_id, width=meta.width, height=meta.height,
            frame_count=meta.n_frames,
            media_sha256=media_sha256(Path(self.context.input_dir) / meta.path))
        self.spatial_stream = StreamingEvidence(self.spatial_models, identity,
            self.time_source.file_pts, workers=self.registration_workers, reference_policy="repair")

    def process_frame(self, frame_rgb, frame_meta):
        try:
            events = super().process_frame(frame_rgb, frame_meta)
            if self.spatial_stream is None:
                self._start_spatial()
            self.spatial_stream.add_frame(frame_meta["frame_id"], frame_rgb,
                                          native_observation(self.observations[-1]))
            return events
        except Exception as error:
            if self.spatial_stream is not None:
                self.spatial_stream.close()
            self._write_error("process_frame", error)
            raise

    def _write_json(self, name, value):
        folder = Path(self.context.output_dir) / self.mode
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (self.video_meta.video_id + name)).write_text(
            json.dumps(value, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    def _write_error(self, stage, error):
        self._write_json(".json", dict(video_id=self.video_meta.video_id, status="error",
            failure_stage=stage, error=dict(type=type(error).__name__, message=str(error)),
            spatial_failure=getattr(self.spatial_stream, "failure", None), spatial_redecode=False))

    def finish_video(self, video_meta):
        try:
            originals = self.finish_capture(video_meta)
            video = dict(clip_id=video_meta.video_id, width=video_meta.width, height=video_meta.height,
                frame_count=video_meta.n_frames,
                pts_seconds=[self.native_pts[f] for f in range(video_meta.n_frames)])
            # Keep the validated 2D function intact; CPU decisions may overlap
            # the last outstanding registration tasks.
            two_d = self.event_runtime.predict(video, self.observations, originals)
            observations = [value for row in self.observations
                            if (value := native_observation(row)) is not None]
            if self.spatial_stream is None:
                raise ValueError("No official RGB frames reached the spatial branch")
            started = time.perf_counter()
            evidence = self.spatial_stream.finish(observations)
            spatial_finish_seconds = time.perf_counter() - started
            started = time.perf_counter()
            result = fuse_result(two_d, evidence, minimum_separation_seconds=.08)
            fusion_seconds = time.perf_counter() - started
            events = [Landing(frame_id=e["frame_id"], x=e["x"], y=e["y"]) for e in result["events"]]
            self._write_json("_evidence.json", evidence)
            self._write_json(".json", dict(video_id=video_meta.video_id, decision_mode=self.mode,
                status="ok", frame_count=video_meta.n_frames, native_clock=self.time_source.receipt(),
                raw_observations=len(self.observations), precooldown_candidates=len(originals),
                full_candidates=len(two_d["candidates"]), selected_events=len(events),
                two_d_events=two_d["events"], three_d_events=result["three_d_events"],
                three_d_diagnostics=result["three_d_diagnostics"],
                fusion_diagnostics=result["fusion_diagnostics"], selected=result["events"],
                public_models=self.spatial_models.receipt(), reference=evidence["reference"],
                spatial_timing_seconds=evidence["timing_seconds"],
                spatial_resources=evidence["resource_policy"], spatial_redecode=False,
                event_decision_seconds=two_d["decision_seconds"],
                spatial_finish_seconds=spatial_finish_seconds, fusion_seconds=fusion_seconds,
                video_wall_seconds=time.perf_counter() - self.video_started,
                cost_scope="Official full inference includes streaming table/registration and EOF lifting; overlapped component times are not additive"))
            return events
        except Exception as error:
            self._write_error("finish_video", error)
            raise
        finally:
            if self.spatial_stream is not None:
                self.spatial_stream.close()
            self.observations.clear()
            self.qualifying_candidates.clear()
            self.parent_events.clear()
