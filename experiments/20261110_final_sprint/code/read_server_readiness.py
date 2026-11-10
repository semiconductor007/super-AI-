"""Read existing instance instructions/resources; credentials stay in memory."""
import argparse
from datetime import datetime, timezone
import getpass
import json
from pathlib import Path
import sys


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--port', required=True, type=int, choices=[58340, 58299])
    p.add_argument('--output', required=True, type=Path)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    sys.path.insert(0, str(Path.home() / 'AppData/Local/Temp/codex-github-ssh-20261002'))
    import paramiko
    client = paramiko.SSHClient()
    client.load_system_host_keys(str(Path.home() / '.ssh/known_hosts'))
    client.set_missing_host_key_policy(paramiko.RejectPolicy())
    password = getpass.getpass('SSH password (memory only): ')
    try:
        client.connect('183.222.230.12', port=a.port, username='root', password=password,
                       look_for_keys=False, allow_agent=False, timeout=25, auth_timeout=25)
        password = None
        with client.open_sftp() as sftp:
            for name in ('AGENTS.md', 'STATUS.md'):
                try:
                    with sftp.open('/mnt/storage/' + name, 'rb') as stream:
                        data = stream.read()
                    (a.output / name).write_bytes(data)
                except FileNotFoundError:
                    print('/mnt/storage/' + name + ' absent', flush=True)
        command = ("cd /mnt/storage && pwd && "
            "nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv,noheader && "
            "nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader && "
            "df -h /mnt/storage / && "
            "ls -ld /participant /mnt/storage/participant /mnt/storage/competition_setup/env.sh "
            "/mnt/storage/experiments/20261108_table_prior_potential/server_batches/training_v001/bundle "
            "/mnt/storage/experiments/20261109_visual_external_gate/server_batches/external_v002/staged_media 2>&1")
        _, stdout, stderr = client.exec_command(command, timeout=60)
        out, err = stdout.read().decode(), stderr.read().decode()
        code = stdout.channel.recv_exit_status()
        (a.output / 'resources.log').write_text(out + err, encoding='utf-8')
        (a.output / 'receipt.json').write_text(json.dumps(dict(port=a.port, exit_code=code,
            checked_utc=datetime.now(timezone.utc).isoformat(), read_only=True), indent=2), encoding='utf-8')
        print(out + err, flush=True)
    finally:
        password = None
        client.close()


if __name__ == '__main__':
    main()
