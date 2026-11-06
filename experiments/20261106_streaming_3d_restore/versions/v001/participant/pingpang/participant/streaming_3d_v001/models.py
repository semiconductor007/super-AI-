"""Keep the public model implementation; expose per-video runtime counters."""
from ..reference_native_evidence_v001.models import PublicModels as NativeModels


class PublicModels(NativeModels):
    def reset_video_counters(self):
        self._counts = {key: 0 for key in self._counts}
        self._seconds = {key: 0. for key in self._seconds}
