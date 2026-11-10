"""Fixed captain deployment/selftest; --check is local, --connect is explicitly remote."""
from __future__ import annotations
import argparse
import getpass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import sys
import time
import traceback
import zipfile

EXP = Path(__file__).resolve().parents[1]
PACKAGE = EXP/'runs/joint_package_v002'
ZIP_NAME = 'visual154_basketball_c01_joint_v002.zip'
ZIP_SHA = '146ab5a42635c0cbdb6b25877c3a45981918a3d0c84b83af3abfd5f61fe06267'
MANIFEST_SHA = 'c576c17b94cf1622bf97a8e27f75b0858c48150fb7dc26429a6982b06b80ed49'
STAGE = Path('/root/joint-final-20261110-v002')
CONTROL = STAGE/'control'
RUN = STAGE/'runs/selftest_v001'
PYTHON = '/opt/conda/envs/conda_env/bin/python3'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')


def manifest(path):
    require(sha(path) == MANIFEST_SHA, 'Fixed joint manifest differs')
    return read(path)


def verify_archive(archive, doc):
    require(sha(archive) == ZIP_SHA, 'Fixed complete joint ZIP differs')
    indexed = {r['path']:r for r in doc['files']}
    with zipfile.ZipFile(archive) as z:
        require(len(z.namelist()) == len(indexed) == len(doc['files']) and set(z.namelist()) == set(indexed), 'Archive inventory differs')
        for name,row in indexed.items():
            posix = PurePosixPath(name)
            require(not posix.is_absolute() and '..' not in posix.parts and '\\' not in name, 'Unsafe archive member')
            data = z.read(name)
            require(len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256'], 'Archive member differs: '+name)


def env():
    result = dict(os.environ)
    for key in list(result):
        if key in ('SOLUTION','DECODER','TIMEOUT_SEC','PYTHONPATH') or key.startswith(('PINGPANG_','BB_','CONTACT_','TABLE_','VISUAL_')):
            del result[key]
    result.update(CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='8', OPENBLAS_NUM_THREADS='8', MKL_NUM_THREADS='8', PYTHONDONTWRITEBYTECODE='1')
    result['LD_LIBRARY_PATH'] = '/opt/conda/envs/conda_env/lib/python3.10/site-packages/torch/lib'+(':'+result['LD_LIBRARY_PATH'] if result.get('LD_LIBRARY_PATH') else '')
    return result


def command(cmd, log, cwd=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('w', encoding='utf-8') as stream:
        value = subprocess.run(cmd, cwd=cwd, env=env(), stdout=stream, stderr=subprocess.STDOUT)
    require(value.returncode == 0, 'Command failed: '+str(log))


def idle():
    value = subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'], text=True)
    require(not value.strip(), 'Existing GPU task; preserve current project')


def verify_tree(doc, deployed=False):
    for row in doc['files']:
        path = (Path('/') if deployed and row['path'].startswith('participant/') else STAGE/'payload')/row['path']
        require(path.is_file() and path.stat().st_size == row['bytes'] and sha(path) == row['sha256'], 'Deployed member differs: '+str(path))


def preflight():
    require(Path('/participant').is_dir() and not Path('/participant').is_symlink(), 'Captain /participant must be a real directory')
    idle()
    evidence = STAGE/'preflight'
    evidence.mkdir(exist_ok=True)
    documents = {}
    for folder in ('/mnt/storage','/participant','/root'):
        for name in ('AGENTS.md','STATUS.md'):
            source = Path(folder)/name
            if source.is_file():
                dest = evidence/(folder.strip('/').replace('/','_')+'_'+name)
                shutil.copyfile(source, dest)
                content = source.read_text(encoding='utf-8', errors='replace')
                documents[str(source)] = dict(sha256=sha(source), evidence=str(dest),
                    content=content if name == 'AGENTS.md' else '\n'.join(content.splitlines()[:8]))
    for task in ('pingpang','basketball'):
        for script,args in [('integrity.py',['--verify']),('scripts/check_env.py',[])]:
            command([PYTHON,'-B',str(Path('/participant')/task/script),*args], evidence/(task+'_'+Path(script).stem+'.log'), '/participant')
    result = dict(passed=True, documents=documents, current_defaults={t:sha(Path('/participant')/t/'participant/solution.py') for t in ('pingpang','basketball')},
        gpu_inventory=subprocess.check_output(['nvidia-smi','-L'], text=True), participant_real=True)
    save(STAGE/'preflight.json', result)
    return result


def deploy():
    require(read(STAGE/'preflight.json')['passed'], 'Run preflight first')
    idle()
    require(Path('/participant').is_dir() and not Path('/participant').is_symlink(), 'Unexpected /participant')
    require(not (STAGE/'previous_participant').exists() and not (STAGE/'payload').exists(), 'Deployment already staged; do not overwrite')
    doc = manifest(CONTROL/'manifest.json')
    verify_archive(STAGE/ZIP_NAME, doc)
    with zipfile.ZipFile(STAGE/ZIP_NAME) as z:
        z.extractall(STAGE/'payload')
    verify_tree(doc)
    source = STAGE/'payload/participant'
    for task,statement in [('pingpang','from participant.solution import Solution as D; from participant.visual_calibration_v001.solution import Solution as V; assert D is V'),
        ('basketball','from participant.solution import Solution as D; from participant.bb_cluster_link_v1.solution import Solution as C; from participant.bb_tracklet_link_v1.solution import Solution as L; assert D is C and issubclass(C,L)')]:
        for script,args in [('integrity.py',['--verify']),('scripts/check_env.py',[])]:
            command([PYTHON,'-B',str(source/task/script),*args], STAGE/'checks'/(task+'_'+Path(script).stem+'.log'), source)
        command([PYTHON,'-B','-c',statement], STAGE/'checks'/(task+'_default_import.log'), source/task)
    for path in [source/'run_all.sh', *source.glob('*/run.sh')]:
        path.chmod(path.stat().st_mode | 0o111)
    idle()
    old = Path('/participant')
    old.rename(STAGE/'previous_participant')
    try:
        source.rename(old)
    except BaseException:
        if not old.exists():
            (STAGE/'previous_participant').rename(old)
        raise
    verify_tree(doc, deployed=True)
    result = dict(deployed=True, archive_sha256=ZIP_SHA, manifest_sha256=MANIFEST_SHA,
        backup=str(STAGE/'previous_participant'), old_channel_stage_untouched=True, files_verified=len(doc['files']))
    save(STAGE/'deployment.json', result)
    return result


def run_selftest():
    warm = RUN.name == 'selftest_warm_v002'
    result = dict(completed=False, exit_code=1, stage='running_original_run_all', pid=os.getpid(), started=time.time(), cold_cache_allowed=not warm)
    save(RUN/'receipt.json', result)
    try:
        doc = manifest(CONTROL/'manifest.json')
        verify_tree(doc, deployed=True)
        idle()
        inputs = RUN/'input'
        inputs.mkdir()
        for task in ('pingpang','basketball'):
            (inputs/task).symlink_to('/participant/'+task+'/public_data', target_is_directory=True)
            if warm:
                shutil.copytree(STAGE/'runs/selftest_v001/output'/task/'trt_cache', RUN/'output'/task/'trt_cache')
        command(['/participant/run_all.sh',str(inputs),str(RUN/'output')], RUN/'console.log', '/participant')
        result['tasks'] = {}
        for task, count, frames in [('pingpang',15,2109),('basketball',2,1500)]:
            folder = RUN/'output'/task
            status = read(folder/'run_status.json')
            expected = read(Path('/participant')/task/'public_data/manifest.json')['videos']
            require(status['status'] == 'ok' and len(status['videos']) == count and status['validation']['n_errors'] == 0
                and status['validation']['n_warnings'] == 0 and status['totals']['cpu_fallback'] == 0
                and status['performance']['total_frames'] == frames
                and [(v['video_id'],v['frames']) for v in status['videos']] == [(v['video_id'],v['n_frames']) for v in expected]
                and all(v['status'] == 'ok' and not v.get('cpu_fallback') for v in status['videos'])
                and status['solution_info']['backend'] in ('tensorrt_built','tensorrt_cached'), 'Incomplete or changed-backend '+task)
            info = status['solution_info']
            if warm:
                require(info['backend'] == 'tensorrt_cached' and status['timing']['engine_build_sec'] == 0, 'Warm run rebuilt engine')
            if task == 'pingpang':
                seal = doc['deployment_seal']
                require(all(info['visual_calibration'][k] == seal[k] for k in ('model_sha256','calibration_sha256','recipe_id','a','training_videos','calibration_videos')), 'Loaded visual identity differs')
            else:
                require(info['tracker'] == 'D1_L2_GAP3_chain_consolidation_v1' and info['embedding_providers'][0] == 'CUDAExecutionProvider', 'Basketball candidate/provider differs')
                for key,name in [('detector_weight_sha256','player_basketball_D1.onnx'),('embedding_weight_sha256','osnet_x0_25_basketball_v1.onnx')]:
                    require(info[key] == sha(Path('/participant/basketball/participant/weights')/name), 'Basketball weight identity differs')
            result['tasks'][task] = dict(files={n:sha(folder/n) for n in ('predictions.jsonl','run_status.json')},
                performance=status['performance'], timing=status['timing'], solution_info=info)
        verify_tree(doc, deployed=True)
        result.update(completed=True, exit_code=0, stage='complete')
    except BaseException:
        result.update(stage='failed', error=traceback.format_exc())
        raise
    finally:
        result['ended'] = time.time()
        save(RUN/'receipt.json', result)
        (RUN/'exit_code.txt').write_text(str(result['exit_code'])+'\n', encoding='ascii')


def remote(action):
    require(sys.platform == 'linux' and Path(__file__).resolve() == CONTROL/'captain_deploy.py', 'Unexpected remote script path')
    if action == 'preflight':
        return preflight()
    if action == 'deploy':
        return deploy()
    if action == 'launch':
        require(read(STAGE/'deployment.json')['deployed'], 'Deploy first')
        idle()
        RUN.mkdir(parents=True, exist_ok=False)
        with (RUN/'launcher.log').open('w') as log:
            proc = subprocess.Popen([PYTHON,'-u','-B',str(__file__),'--remote','run', *(['--warm'] if RUN.name == 'selftest_warm_v002' else [])], stdout=log, stderr=subprocess.STDOUT, env=env(), start_new_session=True)
        (RUN/'launcher.pid').write_text(str(proc.pid)+'\n', encoding='ascii')
        return dict(launched=True, pid=proc.pid, poll_seconds=300)
    if action == 'run':
        run_selftest()
        return dict(completed=True)
    if action == 'poll':
        value = read(RUN/'receipt.json') if (RUN/'receipt.json').exists() else dict(stage='not_started')
        value.pop('tasks', None)
        value['console_tail'] = (RUN/'console.log').read_text(encoding='utf-8', errors='replace').splitlines()[-12:] if (RUN/'console.log').exists() else []
        return value
    require(action == 'collect' and (RUN/'exit_code.txt').is_file(), 'Wait for the selftest to finish before collecting')
    collection_path = STAGE/('collection_warm.json' if RUN.name == 'selftest_warm_v002' else 'collection.json')
    if collection_path.is_file():
        existing = read(collection_path)
        require(sha(Path(existing['archive'])) == existing['sha256'], 'Existing evidence archive differs')
        return existing
    sources = [p for directory in (STAGE/'preflight', STAGE/'checks', RUN) for p in directory.rglob('*')
               if p.is_file() and not p.is_symlink() and p.suffix in {'.json','.jsonl','.txt','.log','.pid','.md'} and p.stat().st_size < 50000000]
    sources += [STAGE/'preflight.json', STAGE/'deployment.json', CONTROL/'manifest.json']
    rows = [dict(path=p.relative_to(STAGE).as_posix(), bytes=p.stat().st_size, sha256=sha(p)) for p in sorted(set(sources))]
    archive = STAGE/('captain_warm_selftest_evidence.zip' if RUN.name == 'selftest_warm_v002' else 'captain_selftest_evidence.zip')
    require(not archive.exists(), 'Evidence archive already exists; download the existing archive')
    with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED) as z:
        for row in rows:
            z.write(STAGE/row['path'],row['path'])
    value = dict(files=rows, archive=str(archive), bytes=archive.stat().st_size, sha256=sha(archive),
        gpu_after=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,process_name','--format=csv,noheader'],text=True))
    save(collection_path, value)
    return value


def connect():
    sys.path.insert(0,str(Path.home()/'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home()/'.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass('Captain SSH password (memory only): ')
    try:
        client.connect('183.222.230.12',port=58299,username='root',password=password,allow_agent=False,look_for_keys=False,timeout=25,auth_timeout=25)
        password = None
        client.get_transport().set_keepalive(30)
        def ssh(cmd):
            _,out,err = client.exec_command(cmd)
            text = out.read().decode('utf-8','replace')
            errors = err.read().decode('utf-8','replace')
            require(out.channel.recv_exit_status() == 0, errors or text)
            return text
        ssh('mkdir -p '+shlex.quote(CONTROL.as_posix()))
        with client.open_sftp() as sftp:
            for source,name in [(Path(__file__),'captain_deploy.py'),(PACKAGE/'manifest.json','manifest.json')]:
                sftp.put(str(source),(CONTROL/name).as_posix())
        print('CONNECTED captain 58299. Commands: preflight deploy launch poll collect close. Poll every 300 seconds.',flush=True)
        for line in sys.stdin:
            action = line.strip()
            if action == 'close':
                break
            try:
                require(action in {'preflight','deploy','launch','poll','collect'}, 'Unknown action')
                if action == 'deploy':
                    with client.open_sftp() as sftp:
                        sftp.put(str(PACKAGE/ZIP_NAME),(STAGE/(ZIP_NAME+'.partial')).as_posix())
                        sftp.rename((STAGE/(ZIP_NAME+'.partial')).as_posix(),(STAGE/ZIP_NAME).as_posix())
                value = json.loads(ssh(shlex.join([PYTHON,'-B',(CONTROL/'captain_deploy.py').as_posix(),'--remote',action, *(['--warm'] if RUN.name == 'selftest_warm_v002' else [])])))
                print(json.dumps(value,ensure_ascii=False),flush=True)
                if action == 'collect':
                    destination = EXP/'runs'/('captain_collection_'+time.strftime('%Y%m%d_%H%M%S'))
                    destination.mkdir(parents=True,exist_ok=False)
                    archive = destination/'captain_selftest_evidence.zip'
                    with client.open_sftp() as sftp:
                        sftp.get(value['archive'],str(archive))
                    require(archive.stat().st_size == value['bytes'] and sha(archive) == value['sha256'], 'Downloaded evidence differs')
                    with zipfile.ZipFile(archive) as z:
                        require(set(z.namelist()) == {r['path'] for r in value['files']}, 'Evidence inventory differs')
                        for row in value['files']:
                            data = z.read(row['path'])
                            require(len(data) == row['bytes'] and hashlib.sha256(data).hexdigest() == row['sha256'], 'Evidence member differs')
                        z.extractall(destination/'extracted')
                    save(destination/'collection.json',value)
                    print(json.dumps(dict(local_collection=str(destination),all_hashes_verified=True)),flush=True)
            except Exception as error:
                print(json.dumps(dict(error_type=type(error).__name__,error=str(error)),ensure_ascii=False),flush=True)
            print('READY',flush=True)
    finally:
        password = None
        client.close()


def main():
    global RUN
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--connect',action='store_true')
    parser.add_argument('--warm',action='store_true')
    parser.add_argument('--remote',choices=['preflight','deploy','launch','poll','collect','run'])
    args = parser.parse_args()
    if args.warm:
        RUN = STAGE/'runs/selftest_warm_v002'
    if args.remote:
        print(json.dumps(remote(args.remote),ensure_ascii=False),flush=True)
        return
    verify_archive(PACKAGE/ZIP_NAME,manifest(PACKAGE/'manifest.json'))
    if args.connect:
        connect()
    else:
        print(json.dumps(dict(local_package_verified=True,archive_sha256=ZIP_SHA,network_calls=0,model_runs=0)))


if __name__ == '__main__':
    main()
