"""Reuse the previously successful pose transport; no connection in --check."""
from pathlib import Path
import hashlib
import importlib.util
import json
import sys

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
PREVIOUS=ROOT/'experiments/20261103_pose_evidence_probe/code/server_transport.py'


def main():
    receipt=json.loads((EXP/'analysis/missing_packet_v001.json').read_text(encoding='utf-8'))
    assert hashlib.sha256(PREVIOUS.read_bytes()).hexdigest()==receipt['reused_transport_sha256']
    archive=EXP/receipt['archive']
    h=hashlib.sha256()
    with archive.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    assert h.hexdigest()==receipt['archive_sha256']
    if sys.argv[1:]==['--check']:
        print(json.dumps(dict(archive_verified=True,server_base=receipt['server_base'],network_calls=0)))
        return 0
    if sys.argv[1:]: raise ValueError('Only --check or interactive execution is supported')
    spec=importlib.util.spec_from_file_location('existing_pose_transport',PREVIOUS)
    previous=importlib.util.module_from_spec(spec); spec.loader.exec_module(previous)
    previous.EXP=EXP
    previous.LOCAL=EXP/'runs/server_missing_pose_v001'
    previous.BASE=receipt['server_base']
    previous.ZIP_SHA=receipt['archive_sha256']
    # The idle SSH connection was dropped between polls; match the existing
    # full-runtime client's keepalive without changing the frozen GPU payload.
    class KeepaliveClient(previous.paramiko.SSHClient):
        def connect(self, *args, **kwargs):
            super().connect(*args, **kwargs)
            self.get_transport().set_keepalive(30)
    previous.paramiko.SSHClient=KeepaliveClient
    return previous.main()


if __name__=='__main__': raise SystemExit(main())
