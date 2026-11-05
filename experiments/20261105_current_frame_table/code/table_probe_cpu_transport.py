"""Upload one CPU-decode runner; reuse the existing bundle and transport helpers."""
import argparse
import ast
import getpass
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

EXP=Path(__file__).resolve().parents[1]
ROOT=EXP.parents[1]
RUNNER=EXP/"code/server_table_probe_cpu.py"
RUNNER_SHA="ef211d1c6f6015d501fb6eb43cd80265cb0196851e164b4ff570309872adb342"
OLD_BASE="/mnt/storage/experiments/20261105_current_frame_table/server_batches/probe10_v001"
CFG=dict(server_base="/mnt/storage/experiments/20261105_current_frame_table/server_batches/probe10_cpu_v001",
    execute_command=["python","-u","-B","server_table_probe_cpu.py","--bundle-root","bundle","--output","runs/probe10_cpu_v001","--execute"],
    status_paths=["runs/probe10_cpu_v001/batch_receipt.json"],timeout_seconds=1200)
NAME="table_probe_cpu"


def helper():
    path=EXP/"code/table_probe_transport.py"
    spec=importlib.util.spec_from_file_location("table_probe_existing_transport",path)
    wrapper=importlib.util.module_from_spec(spec);spec.loader.exec_module(wrapper)
    return wrapper.helper()


def deploy(client,transport):
    code="""from pathlib import Path
import json
base=Path(NEW_BASE);old=Path(OLD_BASE)/'bundle'
assert old.is_dir() and (old/'PAYLOAD_MANIFEST.json').is_file()
base.mkdir(parents=True,exist_ok=False)
(base/'bundle').symlink_to(old,target_is_directory=True)
print(json.dumps(dict(new_base=str(base),bundle_source=str(old),media_uploaded=False)))
""".replace("NEW_BASE",repr(CFG["server_base"])).replace("OLD_BASE",repr(OLD_BASE))
    print(json.dumps(transport.remote(client,NAME,"prepare_small_upload",code)),flush=True)
    with client.open_sftp() as sftp:
        sftp.put(str(RUNNER),CFG["server_base"]+"/server_table_probe_cpu.py")
    code="""from pathlib import Path
import json,hashlib,subprocess,sys
base=Path(NEW_BASE);runner=base/'server_table_probe_cpu.py'
assert hashlib.sha256(runner.read_bytes()).hexdigest()==RUNNER_SHA
cmd=[sys.executable,'-B',str(runner),'--bundle-root',str(base/'bundle'),'--output',str(base/'deploy_plan_only')]
p=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
doc=dict(exit_code=p.returncode,command=cmd,stdout=p.stdout,stderr=p.stderr,source_sha256=RUNNER_SHA,model_calls=0)
(base/'deploy_verify.json').write_text(json.dumps(doc,indent=2)+'\\n')
assert p.returncode==0,p.stderr
print(json.dumps(doc))
""".replace("NEW_BASE",repr(CFG["server_base"])).replace("RUNNER_SHA",repr(RUNNER_SHA))
    print(json.dumps(transport.remote(client,NAME,"verify_cpu_plan",code,timeout=240)),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check",action="store_true")
    args=parser.parse_args()
    if hashlib.sha256(RUNNER.read_bytes()).hexdigest()!=RUNNER_SHA:
        raise ValueError("Prepared CPU runner changed")
    transport=helper()
    if args.check:
        ast.parse(Path(__file__).read_text(encoding="utf-8"));ast.parse(RUNNER.read_text(encoding="utf-8"))
        print(json.dumps(dict(prepared=True,runner_sha256=RUNNER_SHA,job=CFG,network_calls=0,model_calls=0)))
        return
    sys.path.insert(0,str(Path.home()/"AppData/Local/Temp/codex-github-ssh-20261002"))
    import paramiko
    client=paramiko.SSHClient();known=Path.home()/".ssh/known_hosts"
    if not known.is_file():raise ValueError("Existing trusted known_hosts required")
    client.load_system_host_keys(str(known));client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password=getpass.getpass("SSH password (memory only, not logged): ")
    try:
        client.connect("183.222.230.12",port=58340,username="root",password=password,
            allow_agent=False,look_for_keys=False,timeout=25,auth_timeout=25)
        password=None;client.get_transport().set_keepalive(30)
        print("CONNECTED. Commands: preflight, deploy, launch, poll, collect, close",flush=True)
        for line in sys.stdin:
            action=line.strip()
            if action=="close":break
            try:
                if action=="deploy":deploy(client,transport)
                elif action in {"preflight","launch","poll","collect"}:getattr(transport,action)(client,NAME,CFG)
                else:raise ValueError("Unknown CPU probe action")
            except Exception as error:
                print(json.dumps(dict(error_type=type(error).__name__,error=str(error))),flush=True)
            print("READY",flush=True)
    finally:
        password=None;client.close()


if __name__=="__main__":
    main()
