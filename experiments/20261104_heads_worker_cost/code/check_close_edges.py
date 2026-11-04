"""Pure fake-worker close edges; no model imports, inference, training or score."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import time
from unittest.mock import patch

from check_worker_runtime import EXP, PINGPANG, sha, wait_gone
sys.path.insert(0, str(PINGPANG))
from participant.heads_worker_v001.client import WorkerHeads


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument("--output",required=True,type=Path);args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    fixture=EXP/"runs/worker_checks_v002/fixtures/echo.py"
    fixture_sha=sha(fixture)
    doc=dict(schema="worker_close_edges.v1",started_utc=datetime.now(timezone.utc).isoformat(),
        fixture_sha256=fixture_sha,python=sys.executable,model_calls=0,training_runs=0,scoring_runs=0,passed=False,tests=[])
    started=time.perf_counter()
    c=WorkerHeads("unused","joint",args.output/"destructor/stderr.log",worker_script=fixture)
    pid=c.process.pid
    c.__del__()
    wait_gone(pid)
    assert c.closed and c.stderr.closed and not c.reader.is_alive() and not c.writer.is_alive()
    doc["tests"].append(dict(name="explicit_destructor_method_reaps_child",pid=pid,exit_code=c.exit_code))
    c=WorkerHeads("unused","joint",args.output/"write_failure/stderr.log",worker_script=fixture)
    pid=c.process.pid
    original=Path.open
    def fail_write(path,mode="r",*rest,**kwargs):
        if path==c.lifecycle_path and mode=="w":
            raise PermissionError("injected lifecycle record write failure")
        return original(path,mode,*rest,**kwargs)
    failed=False
    try:
        with patch.object(Path,"open",fail_write):
            c.close()
    except PermissionError:
        failed=True
    wait_gone(pid)
    assert failed and c.closed and c.stderr.closed and not c.reader.is_alive() and not c.writer.is_alive()
    doc["tests"].append(dict(name="lifecycle_write_failure_surfaces_after_resources_closed",pid=pid,exit_code=c.exit_code,
                             receipt_remains_started_because_write_was_injected_to_fail=True))
    doc.update(passed=True,elapsed_seconds=time.perf_counter()-started,finished_utc=datetime.now(timezone.utc).isoformat(),
               client_sha256=sha(PINGPANG/"participant/heads_worker_v001/client.py"),checker_sha256=sha(Path(__file__)))
    (args.output/"receipt.json").write_text(json.dumps(doc,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(doc,indent=2))


if __name__=="__main__":main()
