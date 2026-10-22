"""Real selector scheduling/lifecycle checks with bounded fake CPU forwards."""
import json
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"versions/v001/participant/pingpang"))
from participant.z_auto_v001.streaming import ReferenceSelection
from participant.e07_async_reference_v001.streaming import AsyncReferenceSelection, AsyncVideoPipeline


class Table:
    def __init__(self, usable, fail=False):
        self.usable, self.fail = usable, fail
        self.calls, self.live, self.maximum = [], 0, 0

    def infer_reference(self, image):
        self.live += 1
        self.maximum = max(self.maximum, self.live)
        try:
            time.sleep(.001)
            if self.fail:
                raise ValueError("intentional table failure")
            self.calls.append(image)
            return dict(geometry=dict(usable=image == self.usable))
        finally:
            self.live -= 1


def main():
    checks = []
    for n in (1, 2, 3, 116, 211):
        order = list(dict.fromkeys([n//2, n//4, 3*n//4, 0, n-1]))
        for usable in [*order, None]:
            meta = SimpleNamespace(n_frames=n)
            old_table, new_table = Table(usable), Table(usable)
            old, new = ReferenceSelection(old_table, meta), AsyncReferenceSelection(new_table, meta)
            refs = {}
            try:
                for f in range(n):
                    if f in order:
                        refs[f] = f
                    old.advance(refs, f)
                    new.advance(refs, f)
                new.drain(refs, n-1)
                assert old.review == new.review and old.chosen == new.chosen
                assert old_table.calls == new_table.calls
                assert new_table.maximum == 1 and new.pending is None
                checks.append(dict(n=n, usable=usable, passed=True))
            finally:
                new.close()
    meta = SimpleNamespace(n_frames=1)
    broken = AsyncReferenceSelection(Table(0, fail=True), meta)
    try:
        broken.advance({0: 0}, 0)
        broken.drain({0: 0}, 0)
    except ValueError as exc:
        assert str(exc) == "intentional table failure"
    else:
        raise AssertionError("Worker exception not propagated")
    finally:
        broken.close()
    checks.append(dict(case="worker_error_propagates_and_joins", passed=True))
    abandoned = AsyncReferenceSelection(Table(0), meta)
    abandoned.advance({0: 0}, 0)
    abandoned.close()
    abandoned.close()
    assert abandoned.pending is None
    checks.append(dict(case="decoder_abandon_reset_close_idempotent", passed=True))
    pipeline = AsyncVideoPipeline(Table(0), meta, {}, 1, False)
    try:
        pipeline.advance([None], {0: 0}, [], 0)
        result = pipeline.finish([None], {0: 0}, [])
        assert result['chosen']['frame_id'] == 0
        assert result['registration'] == []
        assert result['stream_metrics']['e07_threads_joined']
    finally:
        pipeline.close()
    checks.append(dict(case="finish_without_registration_joins", passed=True))
    assert not any(t.name == 'e07_table_reference' for t in threading.enumerate())
    result = dict(status="passed", scope="fake CPU table outputs; not GPU numerical/FPS proof",
                  checks=checks, check_count=len(checks), e07_threads_left=0)
    path = ROOT/"analysis/lifecycle_checks.json"
    if path.exists():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2)+"\n", encoding="utf8", newline="\n")
    print(json.dumps({"status": "passed", "checks": len(checks)}))


if __name__ == "__main__":
    main()
