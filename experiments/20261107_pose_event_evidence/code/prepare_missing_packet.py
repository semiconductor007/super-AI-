"""Seal the existing pose probe for the 263 still-uncovered parent outputs."""
from pathlib import Path
import hashlib
import importlib.util
import json
import zipfile

EXP = Path(__file__).resolve().parents[1]
ROOT = EXP.parents[1]
OLD = ROOT/'experiments/20261103_pose_evidence_probe'
BASE = '/mnt/storage/experiments/20261107_pose_event_evidence/server_batches/missing_pose_v001'
NATIVE = '/mnt/storage/experiments/20261102_research_foundation/server_batches/native121_v001/research_foundation/input/native121'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''): h.update(b)
    return h.hexdigest()


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')


def main():
    manifest_path=EXP/'runs/missing_pose_preparation_v001/inputs_v001.json'
    manifest=read(manifest_path)
    assert manifest['candidate_count']==263 and len(manifest['smoke_candidate_ids'])==10
    source=OLD/'code/pose_probe.py'
    assert sha(source)=='3d3a2d029ae10e17ab0966eab1500211a6205b4ddc6a680c859e0aa3797451f7'
    content=source.read_text(encoding='utf-8').replace('EXPECTED_CANDIDATES = 921','EXPECTED_CANDIDATES = 263').replace('Expected exactly 921 unique completed calls','Expected exactly 263 unique completed calls')
    probe=EXP/'code/pose_probe.py'; probe.write_text(content,encoding='utf-8')
    spec=importlib.util.spec_from_file_location('missing_pose_probe_check',probe)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.validate_manifest(manifest)
    manifest_sha=sha(manifest_path)
    launcher=(OLD/'code/launch_probe_server_v002.sh').read_text(encoding='utf-8')
    launcher=launcher.replace('/mnt/storage/experiments/20261103_pose_evidence_probe/server_batches/',
                              '/mnt/storage/experiments/20261107_pose_event_evidence/server_batches/')
    launcher=launcher.replace('68caa3269537b5f8e12cdd69fc4b254735b5538054e0b7ef53a142f1997145d4',manifest_sha)
    launch_path=EXP/'code/launch_probe_server_v002.sh'; launch_path.write_text(launcher,encoding='utf-8',newline='\n')
    fits=read(EXP/'runs/lofo_v001/report.json')['fits']
    frozen={f'{r["arm"]}/{r["fold_id"]:02d}':r['model_sha256'] for r in fits}
    protocol=dict(candidate_count=263,source_groups=10,diagnostic_only=True,new_training_fits=0,
                  reuse_existing_pose_rows=921,missing_parent_outputs_only=True,
                  pose_model_sha256=module.FROZEN_WEIGHT_SHA256,
                  frozen_classifier_weights=frozen,gate='same-frame valid pose and p_hit>0.5',
                  no_threshold_or_normalization_refit=True,contains_labels=False)
    protocol_path=EXP/'analysis/missing_pose_protocol_v001.json'; save(protocol_path,protocol)
    runbook=EXP/'code/server_runbook.txt'
    runbook.write_text(f'''Task: extract pose once for the 263 fixed uncovered outputs; no fitting or scoring on server.
Local preparation is complete; connect only after user starts the server.
Read /mnt/storage/AGENTS.md and STATUS.md, inspect existing jobs/GPU and preserve shared files.
BASE={BASE}
NATIVE={NATIVE}
Use code/missing_pose_transport.py: preflight, deploy, launch, poll, collect, quit.
The original transport checks archive identity, uploads an isolated current-rules snapshot,
and runs code/launch_probe_server_v002.sh persistently with logs/PID/exit code.
Fixed torch2.1.2/torchvision0.16.2; official integrity/environment checks precede the probe.
The package carries the existing COCO_V1 weight; original video data is referenced in place.
Exactly 10 smoke+253 remaining calls, no extra warmup. Native PTS/RGB validation stays unchanged.
Collect all logs/status/raw pose outputs and verify SHA; remind user to stop the instance.
Budget: 10-15 minutes estimated including upload and prechecks; this is not full-inference FPS.
After collection, apply the twenty already-frozen source-held-out classifiers locally.
Do not add these 263 selected frames to this round's training or normalization data.
''',encoding='utf-8')
    mapping={
        'code/pose_probe.py':probe,'code/check_payload.py':OLD/'code/check_payload.py',
        'code/launch_probe.sh':launch_path,'code/server_runbook.txt':runbook,
        'data/inputs_v001.json':manifest_path,'analysis/pose_protocol_v001.json':protocol_path,
        'analysis/input_receipt_v001.json':EXP/'analysis/missing_pose_preparation_v001.json',
        'analysis/model_acquisition_v001.json':OLD/'analysis/model_acquisition_v001.json',
        'analysis/environment_execution_v001.json':OLD/'analysis/environment_execution_v001.json',
        'weights/keypointrcnn_resnet50_fpn_coco-fc266e95.pth':OLD/'weights/keypointrcnn_resnet50_fpn_coco-fc266e95.pth'}
    rows=[dict(path=name,bytes=p.stat().st_size,sha256=sha(p)) for name,p in mapping.items()]
    payload=dict(files=rows,candidate_count=263,contains_labels=False,contains_protected_video_content=False,
                 diagnostic_only=True,native_media_external=True)
    target=EXP/'cache/pose_payload_v001.zip'; target.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(target,'x',zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for name,path in mapping.items(): z.write(path,name)
        z.writestr('PAYLOAD_MANIFEST.json',json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
    with zipfile.ZipFile(target) as z:
        assert len(z.namelist())==11 and z.testzip() is None
        for row in rows:
            b=z.read(row['path']); assert len(b)==row['bytes'] and hashlib.sha256(b).hexdigest()==row['sha256']
    receipt=dict(archive='cache/pose_payload_v001.zip',archive_sha256=sha(target),archive_bytes=target.stat().st_size,
                 server_base=BASE,manifest_sha256=manifest_sha,probe_sha256=sha(probe),
                 original_probe_sha256=sha(source),probe_changes=['Fixed count 921->263','Count text 921->263'],
                 launcher_sha256=sha(launch_path),files=rows,crc_verified=True,all_member_sha_verified=True,
                 source_sha256=sha(Path(__file__)),
                 reused_transport_sha256=sha(OLD/'code/server_transport.py'),
                 transport_wrapper_sha256=sha(EXP/'code/missing_pose_transport.py'),server_connected=False)
    save(EXP/'analysis/missing_packet_v001.json',receipt)
    print(json.dumps({k:v for k,v in receipt.items() if k!='files'}))


if __name__=='__main__': main()
