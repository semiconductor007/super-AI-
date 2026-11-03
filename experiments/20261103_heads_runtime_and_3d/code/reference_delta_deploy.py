"""Exact SHA-based reference deployment only. Never launches a model or job."""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import getpass
import hashlib
import inspect
import json
from pathlib import Path, PurePosixPath
import shlex
import shutil
import stat
import subprocess
import sys
import contextlib
import time
import zipfile

EXP = Path(__file__).resolve().parents[1]
WORK = EXP.parents[1]
OLD_LOCAL = WORK / "experiments/20261103_native_dual_evidence/runs/plan_packet_v001/fresh_unpack"
NEW_LOCAL = EXP / "runs/reference_packet_v001/fresh_unpack"
FULL_ARCHIVE = EXP / "runs/reference_packet_v001/reference_runtime_v001.zip"
SPEC_PATH = EXP / "data/reference_delta_spec_v001.json"
DELTA_PATH = EXP / "cache/reference_delta_v001.zip"
OLD_ROOT = "/mnt/storage/experiments/20261103_native_dual_evidence/server_batches/smoke_v001"
NEW_ROOT = "/mnt/storage/experiments/20261103_heads_runtime_and_3d/server_batches/reference_v001"
OLD_MANIFEST_SHA = "34fcb422395534ffdca0b7e238b9197de97edf439513e5396d0945e51f920c32"
NEW_MANIFEST_SHA = "0d8257d8f8fcb00dfcb2e891a13c06fa1d064e8fbbbac4c063b33db69a38ecbe"
FULL_ARCHIVE_SHA = "ce355b6d24856775a8b602c14b28aa35f098b7936d7e6ec7dcb3e4a62c23f1db"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def save_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def safe_name(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("Unsafe relative member")
    p = PurePosixPath(name)
    if p.is_absolute() or ".." in p.parts or str(p) != name or name in (".", ""):
        raise ValueError("Unsafe relative member")
    return p


def contained(root, name):
    rel = safe_name(name)
    root = Path(root).absolute()
    # Reject symlinks in the root, parents, and any member component.
    for p in (root, *root.parents):
        if p.is_symlink():
            raise ValueError("Symlink root/ancestor forbidden")
    target = root.joinpath(*rel.parts)
    p = root
    for part in rel.parts:
        p = p / part
        if p.is_symlink():
            raise ValueError("Symlink payload member/ancestor forbidden")
    if not target.resolve().is_relative_to(root.resolve()):
        raise ValueError("Payload escapes root")
    return target


def exact(path, row):
    p = Path(path)
    if not p.is_file() or p.is_symlink() or p.stat().st_size != row["bytes"] or sha(p) != row["sha256"]:
        raise ValueError("Missing/changed asset: " + str(path))


def rows_of(manifest):
    rows = {}
    for r in manifest["files"]:
        safe_name(r["path"])
        if r["path"] in rows or type(r["bytes"]) is not int or r["bytes"] < 0:
            raise ValueError("Duplicate/invalid manifest member")
        if len(r["sha256"]) != 64 or any(c not in "0123456789abcdef" for c in r["sha256"]):
            raise ValueError("Invalid SHA256")
        rows[r["path"]] = {k:r[k] for k in ("path","bytes","sha256")}
    return rows


def check_mapping(spec, old_doc, new_doc):
    old, new = rows_of(old_doc), rows_of(new_doc)
    reused, uploaded = spec["reuse"], spec["upload"]
    all_destinations = [r["path"] for r in reused + uploaded]
    if len(set(all_destinations)) != len(all_destinations) or set(all_destinations) != set(new):
        raise ValueError("Delta/reuse does not exactly partition new manifest")
    for r in reused + uploaded:
        if {k:r[k] for k in ("path","bytes","sha256")} != new[r["path"]]:
            raise ValueError("Mapping differs from sealed new member")
    for r in reused:
        safe_name(r["source_path"])
        if r["source_path"] not in old or any(old[r["source_path"]][k] != r[k] for k in ("bytes","sha256")):
            raise ValueError("Reused source is not an exact old-manifest member")
    return old, new


def validate_fixed_spec(spec):
    if (spec["schema"] != "reference_delta_deploy.v1" or spec["old_server_root"] != OLD_ROOT or
            spec["new_server_root"] != NEW_ROOT or spec["old_manifest_sha256"] != OLD_MANIFEST_SHA or
            spec["new_manifest_sha256"] != NEW_MANIFEST_SHA or spec["full_archive_sha256"] != FULL_ARCHIVE_SHA or
            spec["full_archive_bytes"] != 161433673 or spec["new_member_count"] != 89 or
            spec["verify_command"] != ["python","-B","code/reference_bundle.py","--verify","."]):
        raise ValueError("Fixed deployment scope/identity differs")


def assemble(spec, old_root, new_base, delta):
    """Pure filesystem assembler, also exercised with tiny synthetic roots."""
    old_root, new_base, delta = Path(old_root), Path(new_base), Path(delta)
    old_manifest = contained(old_root, "PAYLOAD_MANIFEST.json")
    if sha(old_manifest) != spec["old_manifest_sha256"]:
        raise ValueError("Old server payload manifest identity differs")
    old_doc = json.loads(old_manifest.read_text(encoding="utf-8"))
    exact(delta, {"bytes":spec["delta_bytes"], "sha256":spec["delta_sha256"]})
    bundle = contained(new_base,"bundle")
    if bundle.exists():
        raise FileExistsError("Preserve existing bundle")
    with zipfile.ZipFile(delta) as z:
        names = z.namelist()
        wanted = {r["path"] for r in spec["upload"]} | {"PAYLOAD_MANIFEST.json"}
        if len(names) != len(set(names)) or set(names) != wanted or z.testzip() is not None:
            raise ValueError("Delta ZIP inventory/CRC differs")
        manifest_blob = z.read("PAYLOAD_MANIFEST.json")
        if hashlib.sha256(manifest_blob).hexdigest() != spec["new_manifest_sha256"]:
            raise ValueError("New payload manifest bytes differ")
        old, new = check_mapping(spec, old_doc, json.loads(manifest_blob))
        for name in names:
            safe_name(name)
            if stat.S_IFMT(z.getinfo(name).external_attr >> 16) not in (0,stat.S_IFREG):
                raise ValueError("Nonregular archive member")
            if name != "PAYLOAD_MANIFEST.json":
                blob = z.read(name)
                if len(blob) != new[name]["bytes"] or hashlib.sha256(blob).hexdigest() != new[name]["sha256"]:
                    raise ValueError("Delta member content differs")
        # Validate all sources before creating the bundle, then verify again
        # immediately before and after each independent copy2.
        for row in spec["reuse"]:
            exact(contained(old_root,row["source_path"]),row)
        bundle.mkdir(exist_ok=False)
        for row in spec["reuse"]:
            source = contained(old_root,row["source_path"])
            target = contained(bundle,row["path"])
            exact(source,row)
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists(): raise FileExistsError("Refuse to replace existing target")
            shutil.copy2(source,target)
            exact(source,row); exact(target,row)
        for name in names:
            target = contained(bundle,name)
            target.parent.mkdir(parents=True,exist_ok=True)
            with target.open("xb") as f: f.write(z.read(name))
    actual = {p.relative_to(bundle).as_posix() for p in bundle.rglob("*") if p.is_file() or p.is_symlink()}
    if actual != set(new) | {"PAYLOAD_MANIFEST.json"}:
        raise ValueError("Reconstructed bundle has extra/missing members")
    for row in new.values(): exact(contained(bundle,row["path"]),row)
    if sha(old_manifest) != spec["old_manifest_sha256"] or sha(bundle/"PAYLOAD_MANIFEST.json") != spec["new_manifest_sha256"]:
        raise ValueError("Manifest changed during reconstruction")
    return dict(reconstructed=True,members=len(new),copied_files=len(spec["reuse"]),
                uploaded_files=len(spec["upload"]),new_manifest_sha256=spec["new_manifest_sha256"])


def server_prepare(spec):
    validate_fixed_spec(spec)
    old = Path(OLD_ROOT)
    old_manifest = contained(old,"PAYLOAD_MANIFEST.json")
    if sha(old_manifest) != spec["old_manifest_sha256"]:
        raise ValueError("Server old manifest SHA differs")
    old_rows = rows_of(json.loads(old_manifest.read_text(encoding="utf-8")))
    for row in spec["reuse"]:
        if row["source_path"] not in old_rows or any(old_rows[row["source_path"]][k] != row[k] for k in ("bytes","sha256")):
            raise ValueError("Old source row differs")
        exact(contained(old,row["source_path"]),row)
    base = contained(Path(NEW_ROOT).parent,Path(NEW_ROOT).name)
    base.mkdir(exist_ok=False)  # Exclusive new root; no resume/overwrite path.
    save_new(base/"DELTA_DEPLOY_IDENTITY.json",spec)
    return dict(prepared=True,reused_sources_verified=len(spec["reuse"]),server_base=str(base))


def server_deploy(spec):
    validate_fixed_spec(spec)
    base = contained(Path(NEW_ROOT).parent,Path(NEW_ROOT).name)
    if json.loads((base/"DELTA_DEPLOY_IDENTITY.json").read_text(encoding="utf-8")) != spec:
        raise ValueError("Exclusive deployment identity differs")
    receipt = dict(exit_code=1,stdout="",stderr="",deployment_method="verified_sha_delta_copy2",
                   old_manifest_sha256=spec["old_manifest_sha256"],new_manifest_sha256=spec["new_manifest_sha256"],
                   full_sealed_archive_sha256=spec["full_archive_sha256"],delta_sha256=spec["delta_sha256"],model_calls=0)
    try:
        result = assemble(spec,Path(OLD_ROOT),base,base/"reference_delta.zip")
        verified = subprocess.run(spec["verify_command"],cwd=base/"bundle",capture_output=True,text=True,timeout=180)
        receipt.update(result,exit_code=verified.returncode,stdout=verified.stdout,stderr=verified.stderr)
        if verified.returncode: raise RuntimeError("Frozen reference bundle verifier failed")
        # Do not rely only on the verifier's return code; keep exact full manifest.
        for row in rows_of(json.loads((base/"bundle/PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))).values():
            exact(contained(base/"bundle",row["path"]),row)
    except BaseException as error:
        receipt.update(exit_code=1,error=type(error).__name__+": "+str(error))
        raise
    finally:
        save_new(base/"deploy_verify.json",receipt)
    return receipt


def prepare():
    if SPEC_PATH.exists() or DELTA_PATH.exists():
        raise FileExistsError("Delta preparation already exists; preserve it")
    if sha(FULL_ARCHIVE) != FULL_ARCHIVE_SHA or FULL_ARCHIVE.stat().st_size != 161433673:
        raise ValueError("Sealed original reference ZIP differs")
    if sha(OLD_LOCAL/"PAYLOAD_MANIFEST.json") != OLD_MANIFEST_SHA or sha(NEW_LOCAL/"PAYLOAD_MANIFEST.json") != NEW_MANIFEST_SHA:
        raise ValueError("Local old/new manifest differs")
    old_doc=json.loads((OLD_LOCAL/"PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    new_doc=json.loads((NEW_LOCAL/"PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    old,new=rows_of(old_doc),rows_of(new_doc)
    by_hash={}
    for row in old.values(): by_hash.setdefault((row["bytes"],row["sha256"]),[]).append(row["path"])
    reused,uploaded=[],[]
    for row in new.values():
        exact(contained(NEW_LOCAL,row["path"]),row)
        matches=by_hash.get((row["bytes"],row["sha256"]),[])
        if matches:
            source=row["path"] if row["path"] in matches else sorted(matches)[0]
            exact(contained(OLD_LOCAL,source),row)
            reused.append(dict(row,source_path=source))
        else: uploaded.append(row)
    DELTA_PATH.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(DELTA_PATH,"x",zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for row in uploaded: z.write(NEW_LOCAL/row["path"],row["path"])
        z.write(NEW_LOCAL/"PAYLOAD_MANIFEST.json","PAYLOAD_MANIFEST.json")
    spec=dict(schema="reference_delta_deploy.v1",old_server_root=OLD_ROOT,new_server_root=NEW_ROOT,
        old_manifest_sha256=OLD_MANIFEST_SHA,new_manifest_sha256=NEW_MANIFEST_SHA,new_member_count=len(new),
        full_archive_sha256=FULL_ARCHIVE_SHA,full_archive_bytes=FULL_ARCHIVE.stat().st_size,
        delta_local_path=DELTA_PATH.relative_to(WORK).as_posix(),delta_sha256=sha(DELTA_PATH),delta_bytes=DELTA_PATH.stat().st_size,
        reuse=reused,upload=uploaded,verify_command=["python","-B","code/reference_bundle.py","--verify","."],
        deployment_only=True,automatic_model_launch=False,old_payload_writes=False,overwrite_existing_root=False)
    validate_fixed_spec(spec);check_mapping(spec,old_doc,new_doc)
    save_new(SPEC_PATH,spec)
    return spec


def local_check():
    spec=json.loads(SPEC_PATH.read_text(encoding="utf-8"));validate_fixed_spec(spec)
    exact(DELTA_PATH,{"bytes":spec["delta_bytes"],"sha256":spec["delta_sha256"]})
    if sha(FULL_ARCHIVE)!=FULL_ARCHIVE_SHA or sha(OLD_LOCAL/"PAYLOAD_MANIFEST.json")!=OLD_MANIFEST_SHA or sha(NEW_LOCAL/"PAYLOAD_MANIFEST.json")!=NEW_MANIFEST_SHA:
        raise ValueError("Local sealed source changed")
    old_doc=json.loads((OLD_LOCAL/"PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    new_doc=json.loads((NEW_LOCAL/"PAYLOAD_MANIFEST.json").read_text(encoding="utf-8"))
    _,new=check_mapping(spec,old_doc,new_doc)
    for row in spec["reuse"]: exact(contained(OLD_LOCAL,row["source_path"]),row)
    with zipfile.ZipFile(DELTA_PATH) as z:
        if z.testzip() is not None or set(z.namelist())!={r["path"] for r in spec["upload"]}|{"PAYLOAD_MANIFEST.json"}:
            raise ValueError("Delta ZIP differs")
        if hashlib.sha256(z.read("PAYLOAD_MANIFEST.json")).hexdigest()!=NEW_MANIFEST_SHA:raise ValueError("Manifest changed")
        for row in spec["upload"]:
            blob=z.read(row["path"])
            if len(blob)!=row["bytes"] or hashlib.sha256(blob).hexdigest()!=row["sha256"]:raise ValueError("Changed delta member")
    return spec


def remote_program(action,spec):
    functions=(sha,save_new,safe_name,contained,exact,rows_of,check_mapping,validate_fixed_spec,assemble,server_prepare,server_deploy)
    imports="from pathlib import Path,PurePosixPath\nimport hashlib,json,shutil,stat,subprocess,zipfile\n"
    constants="\n".join(k+"="+repr(globals()[k]) for k in ("OLD_ROOT","NEW_ROOT","OLD_MANIFEST_SHA","NEW_MANIFEST_SHA","FULL_ARCHIVE_SHA"))
    source=imports+constants+"\n\n"+"\n\n".join(inspect.getsource(f) for f in functions)
    return source+"\nprint(json.dumps("+("server_prepare" if action=="prepare" else "server_deploy")+"("+repr(spec)+")))\n"


def journal(name,value):
    stamp=datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    save_new(EXP/"analysis"/("runtime_delta_"+name+"_"+stamp+".json"),value)


def execute():
    spec=local_check()
    sys.path.insert(0,str(Path.home()/"AppData/Local/Temp/codex-github-ssh-20261002"))
    import paramiko
    known=Path.home()/".ssh/known_hosts"
    if not known.is_file():raise ValueError("Existing known_hosts required")
    client=paramiko.SSHClient();client.load_system_host_keys(str(known));client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password=getpass.getpass("SSH password (memory only, not logged): ")
    try:
        client.connect("183.222.230.12",port=58340,username="root",password=password,allow_agent=False,look_for_keys=False,timeout=25,auth_timeout=25)
        password=None;client.get_transport().set_keepalive(30)
        def remote(action):
            code=remote_program(action,spec)
            script="source /mnt/storage/competition_setup/env.sh\ncd /mnt/storage\npython -B - <<'DELTA_REFERENCE_PY'\n"+code+"\nDELTA_REFERENCE_PY\n"
            _,out,err=client.exec_command("bash -lc "+shlex.quote(script),timeout=300)
            stdout,stderr=out.read().decode("utf-8","replace"),err.read().decode("utf-8","replace")
            rc=out.channel.recv_exit_status();journal(action,dict(exit_code=rc,stdout=stdout,stderr=stderr,script_sha256=hashlib.sha256(code.encode()).hexdigest()))
            if rc:raise RuntimeError(action+" failed; evidence preserved: "+stderr[-1200:])
            print(stdout,flush=True)
        remote("prepare")
        with client.open_sftp() as sftp, DELTA_PATH.open("rb") as source:
            sftp.get_channel().settimeout(120)
            with sftp.open(NEW_ROOT+"/reference_delta.zip","wx") as target:
                target.set_pipelined(True)
                for block in iter(lambda:source.read(1048576),b""):target.write(block)
                target.flush()
        remote("deploy")
    finally:
        password=None;client.close()


def synthetic_checks():
    passed=[]
    for name in ("../bad","/absolute","a\\b","a/../b","a//b","a:bad",""):
        try:safe_name(name)
        except ValueError:pass
        else:raise AssertionError("Accepted unsafe name")
    passed.append("unsafe_paths_rejected")
    fixture=EXP/"analysis"/("runtime_delta_fixture_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    with contextlib.nullcontext(fixture) as tmp:
        root=Path(tmp);root.mkdir(parents=True,exist_ok=False)
        old=root/"old";old.mkdir();base=root/"new";base.mkdir()
        blob=b"shared asset";(old/"a").write_bytes(blob)
        row=dict(path="a",bytes=len(blob),sha256=hashlib.sha256(blob).hexdigest())
        old_doc=dict(files=[row]);save_new(old/"PAYLOAD_MANIFEST.json",old_doc)
        new_row=dict(row,path="renamed/b");extra=b"new small source"
        delta_row=dict(path="code/new.py",bytes=len(extra),sha256=hashlib.sha256(extra).hexdigest())
        new_doc=dict(files=[new_row,delta_row]);manifest=(json.dumps(new_doc)+"\n").encode()
        archive=root/"delta.zip"
        with zipfile.ZipFile(archive,"x") as z:z.writestr("code/new.py",extra);z.writestr("PAYLOAD_MANIFEST.json",manifest)
        spec=dict(old_manifest_sha256=sha(old/"PAYLOAD_MANIFEST.json"),new_manifest_sha256=hashlib.sha256(manifest).hexdigest(),
                  delta_bytes=archive.stat().st_size,delta_sha256=sha(archive),reuse=[dict(new_row,source_path="a")],upload=[delta_row])
        assert assemble(spec,old,base,archive)["members"]==2
        assert (base/"bundle/renamed/b").read_bytes()==blob and (old/"a").read_bytes()==blob
        passed.append("renamed_exact_sha_copy_and_delta_assembly_source_unchanged")
        try:assemble(spec,old,base,archive)
        except FileExistsError:pass
        else:raise AssertionError("Existing bundle accepted")
        passed.append("existing_bundle_never_overwritten")
        (old/"a").write_bytes(b"corruption")
        bad=root/"bad";bad.mkdir()
        try:assemble(spec,old,bad,archive)
        except ValueError:pass
        else:raise AssertionError("Changed reused source accepted")
        assert not (bad/"bundle").exists()
        passed.append("changed_old_source_rejected_before_bundle_creation")
    return passed


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--prepare",action="store_true");group.add_argument("--check",action="store_true");group.add_argument("--deploy",action="store_true")
    args=ap.parse_args()
    if args.deploy:execute();return
    started=time.perf_counter()
    spec=prepare() if args.prepare else local_check()
    tests=synthetic_checks()
    import ast
    ast.parse(Path(__file__).read_text(encoding="utf-8"))
    for action in ("prepare","deploy"):ast.parse(remote_program(action,spec))
    result=dict(passed=True,tests=tests,tests_run=len(tests),remote_programs_ast_valid=True,
        new_members=spec["new_member_count"],reused_members=len(spec["reuse"]),uploaded_members=len(spec["upload"]),
        reused_bytes=sum(r["bytes"] for r in spec["reuse"]),delta_bytes=spec["delta_bytes"],delta_sha256=spec["delta_sha256"],
        spec_sha256=sha(SPEC_PATH),source_sha256=sha(__file__),full_original_archive_sha256=FULL_ARCHIVE_SHA,
        server_connections=0,model_calls=0,old_assets_modified=False,elapsed_seconds=time.perf_counter()-started)
    journal("local_check",result);print(json.dumps(result,indent=2))


if __name__=="__main__":main()
