"""Use the frozen diagnostic probe, fail before an unexpected engine build.

The benchmark harness alone installs this guard. No official source file or
successful cached-engine computation changes; a cache miss aborts this batch.
"""
import argparse
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--project", required=True, type=Path)
    args, _ = parser.parse_known_args()
    sys.path.insert(0, str(args.project.resolve()))
    import core.trt as trt_helpers
    import baseline_inference_probe
    original = trt_helpers.build_engine
    def blocked_build(*args, **kwargs):
        raise RuntimeError("This fixed-engine comparison forbids engine rebuild; stop and inspect cache compatibility")
    trt_helpers.build_engine = blocked_build
    try:
        return baseline_inference_probe.main()
    finally:
        trt_helpers.build_engine = original


if __name__ == "__main__":
    raise SystemExit(main())
