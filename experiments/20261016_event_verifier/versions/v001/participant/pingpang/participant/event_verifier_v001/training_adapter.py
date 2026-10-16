"""Offline-only adapter for explicit 25Hz/1080p sampling, never production default."""
from ..z_gap_v001.solution import Solution as ParentSolution
from ..z_auto_v001.streaming import VideoPipeline

class Solution(ParentSolution):
    requested_motion_workers=8
    def reset(self,meta):
        if (meta.fps,meta.width,meta.height)!=(25,1920,1080):raise ValueError('Canonical inputs required')
        root=self.input_root
        try:
            del self.input_root
            super().reset(meta)
        finally:self.input_root=root
        # The caller supplies decoded/resized native images on a known 25Hz grid.
        # The original file's average frame rate must not replace that grid.
        self.pipeline.close();self.actual_fps=25.
        self.pipeline=VideoPipeline(self.engine.table,meta,self.engine.config,self.engine.workers,True)
