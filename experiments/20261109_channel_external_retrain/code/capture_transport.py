"""Run the existing SSH transfer lifecycle for the isolated capture job."""
import hashlib
import importlib.util

from prepare_capture_packet import CODE, JOB, WORKSPACE


def main():
    path = WORKSPACE / "experiments/20261105_coverage_aware_events/code/dense_runtime_transport.py"
    digest = "a5e934a41b48f2f79d9d133a5d5342be357962db6e6c20c85d9a08ae9ab6e059"
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Existing transport changed")
    spec = importlib.util.spec_from_file_location("external130_capture_transport", path)
    previous = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(previous)
    previous.EXP, previous.ROOT, previous.FIXED = CODE.parent, WORKSPACE, JOB
    return previous.main()


if __name__ == "__main__":
    main()
