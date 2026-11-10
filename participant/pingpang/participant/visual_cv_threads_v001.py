"""Use one OpenCV thread for the existing visual pipeline."""

from .visual_calibration_v001.solution import Solution as VisualSolution


class Solution(VisualSolution):
    def prepare(self, context):
        import cv2

        previous = cv2.getNumThreads()
        cv2.setNumThreads(1)
        super().prepare(context)
        context.info['opencv_thread_limit'] = {'previous': previous, 'active': cv2.getNumThreads()}
