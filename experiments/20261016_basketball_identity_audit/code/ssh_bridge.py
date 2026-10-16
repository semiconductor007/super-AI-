"""Interactive SSH transport; password enters stdin once and is never logged or saved."""
import argparse,base64,getpass,hashlib,json,pathlib,posixpath,sys

def emit(value):
    print(json.dumps(value,ensure_ascii=False),flush=True)

def main(a):
    sys.path.insert(0,str(a.libraries))
    import paramiko
    client=paramiko.SSHClient(); client.load_system_host_keys()
    a.known_hosts.parent.mkdir(parents=True,exist_ok=True)
    if a.known_hosts.exists(): client.load_host_keys(str(a.known_hosts))
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    emit({'password_stdin_required':True,'host':a.host,'port':a.port})
    password=getpass.getpass('SSH password: ') if sys.stdin.isatty() else sys.stdin.readline().rstrip('\r\n')
    if not password: raise RuntimeError('Password stdin closed; use an interactive terminal')
    try:
        client.connect(a.host,port=a.port,username=a.user,password=password,
            timeout=20,auth_timeout=20,banner_timeout=20,look_for_keys=False,allow_agent=False)
    finally:
        password=None
    client.save_host_keys(str(a.known_hosts)); transport=client.get_transport(); transport.set_keepalive(20)
    key=transport.get_remote_server_key()
    emit({'connected':True,'host_key_type':key.get_name(),
        'host_key_sha256':base64.b64encode(hashlib.sha256(key.asbytes()).digest()).decode().rstrip('=')})
    for line in sys.stdin:
        if not line.strip(): continue
        try:
            request=json.loads(line); action=request['action']
            if action=='close': break
            if action=='exec':
                _,out,err=client.exec_command(request['command'],timeout=request.get('timeout',55))
                stdout=out.read().decode('utf-8',errors='replace'); stderr=err.read().decode('utf-8',errors='replace')
                emit({'exit_code':out.channel.recv_exit_status(),'stdout':stdout,'stderr':stderr})
            elif action=='upload':
                results=[]
                with client.open_sftp() as sftp:
                    for entry in request['files']:
                        local=pathlib.Path(entry['local']); remote=entry['remote']
                        digest=hashlib.sha256(local.read_bytes()).hexdigest()
                        assert not entry.get('sha256') or entry['sha256']==digest,'Local source changed'
                        parts=posixpath.dirname(remote).split('/'); current='/'
                        for part in parts:
                            if not part: continue
                            current=posixpath.join(current,part)
                            try: sftp.stat(current)
                            except FileNotFoundError: sftp.mkdir(current)
                        exists=False
                        try:
                            with sftp.open(remote,'rb') as old:
                                existing=hashlib.sha256(old.read()).hexdigest()
                            assert existing==digest,'Keep different existing remote file: '+remote
                            exists=True
                        except FileNotFoundError: pass
                        if not exists:
                            sftp.put(str(local),remote)
                            with sftp.open(remote,'rb') as check: assert hashlib.sha256(check.read()).hexdigest()==digest
                        results.append({'remote':remote,'sha256':digest,'bytes':local.stat().st_size,'already_identical':exists})
                emit({'uploaded':results})
            elif action=='download':
                results=[]
                with client.open_sftp() as sftp:
                    for entry in request['files']:
                        local=pathlib.Path(entry['local']); local.parent.mkdir(parents=True,exist_ok=True)
                        assert not local.exists(),'Keep an existing local download'
                        sftp.get(entry['remote'],str(local)); digest=hashlib.sha256(local.read_bytes()).hexdigest()
                        assert not entry.get('sha256') or digest==entry['sha256'],'Downloaded hash differs'
                        results.append({'local':str(local),'bytes':local.stat().st_size,'sha256':digest})
                emit({'downloaded':results})
            else: raise ValueError('Unsupported action')
        except Exception as error: emit({'error':type(error).__name__,'message':str(error)})
    client.close()

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ['host','user']: p.add_argument('--'+name,required=True)
    p.add_argument('--port',type=int,required=True)
    for name in ['libraries','known-hosts']: p.add_argument('--'+name,type=pathlib.Path,required=True)
    main(p.parse_args())
