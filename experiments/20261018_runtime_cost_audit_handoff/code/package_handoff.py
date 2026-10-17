"""Build and verify an offline audit handoff without credentials or old GPU work."""
import hashlib
import json
import subprocess
import zipfile
from datetime import datetime, timezone, timedelta
from pathlib import Path, PurePosixPath

ROOT=Path(__file__).resolve().parents[3]
EXP=Path(__file__).resolve().parents[1]
CURRENT=ROOT/'experiments/20261018_event_selector_integration'
OLD=ROOT/'experiments/20261016_event_verifier'
VERSION=CURRENT/'versions/v001'
REPO=Path('C:/Users/user/AppData/Local/Temp/codex-github-ssh-20261002/annotation-interval-20261003')
COMMIT='ef148397bb4aa445f49b1ff1269a0bf7a0c3529a'
BRANCH='contact-pair-runtime-20261018'
EVIDENCE_SHA='46f3668a8e4c9dc4be4d9724e281404cdad2d3ce812e164c346fcf439eb5b5cf'
HEAD_PATH='participant/pingpang/participant/weights/contact_pair_v001/temporal_best.pth'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text(encoding='utf8'))
def dump(p,v):p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode())
def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()


def main():
    archive=EXP/'delivery/乒乓球链路审计交接包_20261018.zip'
    if archive.exists():raise FileExistsError(archive)
    remote=subprocess.check_output(['git','ls-remote','origin','refs/heads/'+BRANCH],cwd=REPO,text=True).split()
    assert remote[0]==COMMIT,'Candidate branch moved; inspect and preserve the agreed exact commit'
    build=read(CURRENT/'analysis/build_receipt.json')
    assets=read(CURRENT/'EXTERNAL_ASSETS.json')
    excluded={str(PurePosixPath(a['target']).relative_to('versions/v001')) for a in assets['assets']}
    assert len(excluded)==7 and HEAD_PATH in excluded
    files=build['files'];assert len(files)==141
    for rel,row in files.items():
        p=VERSION/rel
        assert p.is_file() and sha(p)==row['sha256'] and p.stat().st_size==row['bytes'],rel
    # Verify supplied source bytes against the pinned Git tree, not merely the
    # caller's current directory or a branch tip that could change later.
    prefix='experiments/20261018_event_selector_integration/versions/v001/'
    git_tree=subprocess.check_output(['git','ls-tree','-r','-z',COMMIT,'--',prefix],cwd=REPO).split(b'\0')
    git_blobs={}
    for row in git_tree:
        if not row:continue
        meta,path=row.split(b'\t',1);mode,kind,oid=meta.decode().split()
        assert kind=='blob' and mode in ('100644','100755')
        git_blobs[path.decode()[len(prefix):]]=oid
    expected_sources=set(files)-excluded
    assert set(git_blobs)==expected_sources,(len(git_blobs),len(expected_sources))
    for rel,oid in git_blobs.items():
        actual=subprocess.check_output(['git','hash-object','--no-filters',str(VERSION/rel)],cwd=REPO,text=True).strip()
        assert actual==oid,rel
    evidence=CURRENT/'delivery/full_v001_results.tar.gz'
    assert sha(evidence)==EVIDENCE_SHA and evidence.stat().st_size==2136927
    evidence_receipt=read(CURRENT/'analysis/full_evidence_receipt.json')
    assert evidence_receipt['sha256']==EVIDENCE_SHA
    scores=read(CURRENT/'runs/full_v001/public_scores.json')
    baseline=dict(created_at=now(),repo='https://github.com/semiconductor007/super-AI-',
        candidate_branch=BRANCH,candidate_commit=COMMIT,
        candidate_commit_url='https://github.com/semiconductor007/super-AI-/commit/'+COMMIT,
        source_tree='experiments/20261018_event_selector_integration/versions/v001/participant',
        candidate_entry='participant.contact_pair_v001.solution:Solution',
        parent_entry_same_tree='participant.solution:Solution',default_entry_is_candidate=False,
        runtime_files_registered=141,runtime_sources_in_package=len(expected_sources),
        included_head=dict(path='候选源码/'+HEAD_PATH,bytes=files[HEAD_PATH]['bytes'],sha256=files[HEAD_PATH]['sha256']),
        original_external_assets_not_included=len(excluded)-1,
        source_manifest_sha256=sha(CURRENT/'analysis/build_receipt.json'),
        runtime_evidence=dict(path='运行证据/full_v001_results.tar.gz',sha256=EVIDENCE_SHA,bytes=evidence.stat().st_size,
                              members=117,payload_files_verified=116),
        candidate_public_scores=scores['runs']['candidate_full']['scores'],
        candidate_full_fps=scores['runs']['candidate_full']['performance']['primary_fps'],
        parent_public_scores=scores['runs']['parent_full']['scores'],
        parent_full_fps=scores['runs']['parent_full']['performance']['primary_fps'],
        model_postprocess_sec_15_videos=scores['head_total_postprocess_sec'],
        official_hidden_score=None,public_data_previously_used_in_development=True,
        internal_confirmation_already_opened=True,
        submission_line=dict(branch='fix-fps-acceptance-20261017',commit='51bf5df23b893ae505da193ba0663b0aeca667d8',
                             contains_contact_head=False,modify_or_deploy_authorized=False),
        server_roles=dict(research_port=58340,captain_submission_port=58299,credentials_in_package=False,
                          no_server_contact_in_handoff=True,keep_instances_powered_on_per_user=True),
        requested_work=['Read-only actual critical-path and cost audit',
                        'Algorithm component value and downstream dependency audit',
                        'Existing implementation optimization opportunities and semantic equivalence checks',
                        'At most 2-3 prioritized bounded verification experiments'],
        preferred_audit_setting='GPT-6 Astra high; model choice does not replace experimental verification',
        runtime_default_and_upload_package_unchanged=True)
    dump(EXP/'BASELINE.json',baseline)
    members={}
    def add(name,path):
        safe=PurePosixPath(name)
        assert not safe.is_absolute() and '..' not in safe.parts and name not in members
        members[name]=path.read_bytes()
    for name in ('交接任务书.md','给Agent的开工提示词.md','BASELINE.json'):
        add(name,EXP/name)
    # The AGENTS content is tied to the candidate commit; do not inherit a
    # later checkout's changes into the teammate's operating contract silently.
    members['AGENTS_候选提交快照.md']=subprocess.check_output(['git','show',COMMIT+':AGENTS.md'],cwd=REPO)
    for rel in sorted(expected_sources|{HEAD_PATH}):add('候选源码/'+rel,VERSION/rel)
    for name,source in {
        'README_当前候选.md':CURRENT/'README.md',
        '候选实验记录.md':CURRENT/'实验记录.md',
        'EXTERNAL_ASSETS.json':CURRENT/'EXTERNAL_ASSETS.json',
        'runtime_build_receipt.json':CURRENT/'analysis/build_receipt.json',
        'confirmation_protocol_v001.json':OLD/'analysis/confirmation_protocol_v001.json',
        'contact_model_training_protocol.json':OLD/'protocol.json',
        'source_lock_training.json':OLD/'analysis/source_lock.json',
        '原研究方向审计.md':ROOT/'experiments/20261016_gap_direction_audit/实验记录.md',
        '包构建脚本.py':Path(__file__)
    }.items():add('参考/'+name,source)
    for name,source in {
        'full_v001_results.tar.gz':evidence,
        'full_evidence_receipt.json':CURRENT/'analysis/full_evidence_receipt.json',
        'public_scores.json':CURRENT/'runs/full_v001/public_scores.json',
        'confirmation_evaluation.json':OLD/'runs/confirmation_selection_v001/confirmation_evaluation.json',
        'integration_parity.json':CURRENT/'runs/cached_v001/integration_parity.json',
        'comparison.json':CURRENT/'runs/full_v001/comparison.json',
        'full_run_status.json':CURRENT/'runs/full_v001/run_status.json',
        'full_postflight.json':CURRENT/'analysis/full_postflight.json'
    }.items():add('运行证据/'+name,source)
    for p in sorted((CURRENT/'runs/full_v001/candidate/diagnostics').glob('*_performance.json')):
        add('运行证据/候选逐视频计时/'+p.name,p)
    assert len([n for n in members if n.startswith('运行证据/候选逐视频计时/')])==15
    manifest=dict(created_at=now(),candidate_commit=COMMIT,files={name:dict(bytes=len(data),sha256=hashlib.sha256(data).hexdigest())
                  for name,data in sorted(members.items())},self_excluded='MANIFEST.json')
    members['MANIFEST.json']=(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n').encode()
    archive.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
        for name,data in members.items():z.writestr(name,data)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None and len(z.infolist())==len(members)
        assert set(z.namelist())==set(members)
        stored=json.loads(z.read('MANIFEST.json'))
        for name,row in stored['files'].items():
            b=z.read(name);assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256'],name
    receipt=dict(completed_at=now(),archive_relative_path=archive.relative_to(EXP).as_posix(),
        bytes=archive.stat().st_size,sha256=sha(archive),members=len(members),member_sha_verification=True,
        candidate_commit=COMMIT,candidate_source_files_git_blob_verified=len(git_blobs),
        candidate_runtime_files_original_sha_verified=len(files),included_new_head=True,
        original_large_assets_included=False,original_videos_or_gt_included=False,
        original_runtime_evidence_included=True,new_model_forwards=0,server_access=False,
        note='Local handoff archive only; not an official competition submission image')
    dump(EXP/'analysis/package_receipt.json',receipt)
    print(json.dumps(receipt,ensure_ascii=False))


if __name__=='__main__':main()
