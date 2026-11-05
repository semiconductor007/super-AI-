"""Run the unchanged dense/window decision, then collect current-frame tables."""
import json
from pathlib import Path
import time

from core.types import Landing
from ..dense_context_v001.union_solution import Solution as DenseUnionSolution
from .evidence import FrameCache, collect_evidence
from .models import TableModel


class Solution(DenseUnionSolution):
    mode = "current_frame_table"

    def prepare(self, context):
        super().prepare(context)
        weights = Path(__file__).resolve().parents[1] / "weights/public/table_keypoints_b2.pt"
        self.table_model = TableModel(weights, device="cuda:0")
        self.frame_cache = None
        parent_info = context.info.pop("dense_context_union")
        context.info[self.mode] = dict(parent_info, decision_mode=self.mode, table_model_loaded=True,
            table_asset=self.table_model.receipt()["table_sha256"], table_model=self.table_model.receipt(),
            batch_size=4, event_output_policy="Unchanged original dense/window final events",
            table_target_policy="Deduplicated selected dense/window branch frames before final union",
            table_rgb="Official runner RGB cached at the matching native observation frame",
            registration_calls=0, lifting_model_calls=0, spatial_redecode=False)

    def reset(self, video_meta):
        if getattr(self, "frame_cache", None) is not None:
            self.frame_cache.clear()
        super().reset(video_meta)
        self.table_model.reset_video_counters()
        self.frame_cache = FrameCache(video_meta, self.table_model.resolution)

    def process_frame(self, frame_rgb, frame_meta):
        try:
            events = super().process_frame(frame_rgb, frame_meta)
            fid = frame_meta["frame_id"]
            self.frame_cache.capture(frame_rgb, fid, self.native_pts[fid], self.observations[-1])
            return events
        except Exception as error:
            self._write_error("process_frame", error)
            self.frame_cache.clear()
            raise

    def _write_receipt(self, receipt):
        folder = Path(self.context.output_dir) / self.mode
        folder.mkdir(parents=True, exist_ok=True)
        (folder / (self.video_meta.video_id + ".json")).write_text(
            json.dumps(receipt, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")

    def _write_error(self, stage, error):
        self._write_receipt(dict(video_id=self.video_meta.video_id, decision_mode=self.mode,
            status="error", failure_stage=stage, error=dict(type=type(error).__name__, message=str(error)),
            capture=self.frame_cache.receipt(), table_model=self.table_model.receipt(),
            lifting_model_calls=0, registration_calls=0, spatial_redecode=False))

    def finish_video(self, video_meta):
        try:
            originals = self.finish_capture(video_meta)
            if self.frame_cache.seen != video_meta.n_frames:
                raise ValueError("Incomplete official RGB capture")
            video = dict(clip_id=video_meta.video_id, width=video_meta.width, height=video_meta.height,
                         frame_count=video_meta.n_frames,
                         pts_seconds=[self.native_pts[f] for f in range(video_meta.n_frames)])
            result = self.event_runtime.predict(video, self.observations, originals)
            parent_signature = [(event["frame_id"], event["pts_seconds"], event["x"], event["y"])
                                for event in result["events"]]
            started = time.perf_counter()
            evidence = collect_evidence(self.frame_cache, self.table_model, result["dense_events"],
                                        result["window_events"], result["events"])
            table_seconds = time.perf_counter()-started
            after_signature = [(event["frame_id"], event["pts_seconds"], event["x"], event["y"])
                               for event in result["events"]]
            if parent_signature != after_signature:
                raise AssertionError("Table evidence changed an original event")
            events = [Landing(frame_id=event["frame_id"], x=event["x"], y=event["y"])
                      for event in result["events"]]
            model = self.table_model.receipt()
            usable = sum(row["status"] == "available" for row in evidence["table_evidence"])
            receipt = dict(video_id=video_meta.video_id, decision_mode=self.mode, status="ok",
                frame_count=video_meta.n_frames, native_clock=self.time_source.receipt(),
                raw_observations=len(self.observations), precooldown_candidates=len(originals),
                parent_outputs=len(self.parent_events), full_candidates=len(result["candidates"]),
                windows=len(result["windows"]), old_window_candidates=len(result["old_window_candidates"]),
                old_windows=len(result["old_windows"]), dense_selected_events=len(result["dense_events"]),
                window_selected_events=len(result["window_events"]), selected_events=len(events),
                build_inputs_calls=result["build_inputs_calls"], event_decision_seconds=result["decision_seconds"],
                video_wall_seconds=time.perf_counter()-self.video_started,
                table_model_calls=model["counts"]["model_attempts"],
                table_model_completed_calls=model["counts"]["model_completed"],
                table_frames_attempted=model["counts"]["frames_attempted"],
                table_frames_completed=model["counts"]["frames_completed"],
                table_usable_frames=usable, table_unavailable_frames=len(evidence["table_evidence"])-usable,
                requested_table_frames=evidence["requested_table_frames"],
                requested_table_frame_count=len(evidence["requested_table_frames"]),
                table_evidence=evidence["table_evidence"], table_model=model,
                capture=self.frame_cache.receipt(),
                capture_timing_seconds=dict(resize=self.frame_cache.resize_seconds, copy=self.frame_cache.copy_seconds),
                table_timing_seconds=dict(model["timing_seconds"], geometry=evidence["geometry_seconds"],
                                          collection_total=table_seconds),
                parent_merged_events=[dict(frame_id=f, pts_seconds=t, x=x, y=y) for f, t, x, y in parent_signature],
                events_unchanged=True, lifting_model_calls=0, registration_calls=0, spatial_redecode=False,
                cost_scope="Whole video with cached official RGB and table-only selected-frame evidence; official runner determines full inference FPS")
            self._write_receipt(receipt)
            return events
        except Exception as error:
            self._write_error("finish_video", error)
            raise
        finally:
            self.frame_cache.clear()
            self.observations.clear()
            self.qualifying_candidates.clear()
            self.parent_events.clear()
